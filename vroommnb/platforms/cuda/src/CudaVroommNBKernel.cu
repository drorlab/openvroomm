// CUDA implementation of VroommNonbondedForce: direct-space LJ + Coulomb (erfc or a long-range-kernel polynomial) over a cell
// sort of the atoms, with exceptions, optional smooth-PME reciprocal space and alchemical terms. It reads OpenMM's posq
// in its internal atom order and adds into OpenMM's fixed-point force buffer.
//
// Pipeline of one evaluation (execute(); each path is captured as one CUDA graph per energy flag unless VROOMMNB_GRAPH=0):
//   1. sort        binAtoms -> cub scan -> scatterAtoms -> chunks (16 atoms of one xy column)         kernels/sort.cuh
//   2. pair search either
//        tl2 (default below 1.1 nm, enqueueTl2): outer lists at cutoff + skin built on a frozen sort
//        (buildTileLists), inner lists pruned from them (pruneTiles), per-step positions in the frozen
//        order (clGather / tl2Gather, which also decides on the device when to rebuild or prune)       kernels/tilelists.cuh
//      or fused (enqueue): the per-step search inside the pair kernel
//   3. pair kernel pairKernel2 (tl2 lists or fused search; <= 64 LJ types) or pairKernelSub (> 64)   kernels/pair.cuh
//   4. exceptions  exceptionKernel: undo the pair kernel's excluded pairs, add exception terms       kernels/exceptions.cuh
//   5. mesh        on a parallel graph branch (pmeStream) from the sort on: spreadCharges -> cuFFT ->
//                  convolve -> cuFFT -> gatherForces (CudaVroommNBReciprocal.cu)                       kernels/mesh.cuh
//   6. alchemical  soft-core and intramolecular LJ of the alchemical group (CudaVroommNBAlchemical.cu) kernels/alchemical.cuh
//   then flushSorted adds the sorted-order force buffer into OpenMM's, and the mesh branch is joined.
// Shared helpers (Params, force accumulation, images): kernels/common.cuh; LJ terms: kernels/terms.cuh.
// Kernels are launched from the host .cu file that includes their header, and each header with kernels is included by one
// host file only (no -rdc; a second include would compile a second copy).
#include "CudaVroommNBKernel.hpp"
#include "FastLMIProbe.h"
#include "vroommnb/internal/LJCap.h"
#include "CudaContext.h"
#include "OpenMM.h"
#include "openmm/common/ContextSelector.h"
#include <cub/device/device_scan.cuh>
#include <climits>
#include "kernels/common.cuh"
#include "kernels/sort.cuh"
#include "kernels/terms.cuh"
#include "kernels/tilelists.cuh"
#include "kernels/pair.cuh"
#include "kernels/exceptions.cuh"

CudaCalcVroommNonbondedForceKernel::~CudaCalcVroommNonbondedForceKernel() {
    freeGrid();
    for (void* p : {(void*) dCharge, (void*) dType, (void*) dAB, (void*) dAB12, (void*) dLJCap, (void*) dWrapped, (void*) dKey, (void*) dSPos, (void*) dSType,
                    (void*) dSF, (void*) dSInt, (void*) dEnergy, (void*) dExPairs, (void*) dExCP, (void*) dExLJ, (void*) dInvSorted,
                    (void*) dOff, (void*) dCPos, (void*) dListOverflow, (void*) dRefP, (void*) dRefB, (void*) dPart, (void*) dCtl,
                    (void*) dGrid, (void*) dGridC, (void*) dPref, (void*) dModX, (void*) dModY, (void*) dModZ, (void*) dTableH,
                    (void*) dGroupRef, (void*) dSlotOf, (void*) dSoftType, (void*) dAInt, (void*) dAType, (void*) dIntraType,
                    (void*) dInT, (void*) dExFlag, (void*) dIntraExcl, (void*) dSoftEx, (void*) dSoftTab, (void*) dIntraAB,
                    (void*) dAPos, (void*) dSoftLam, (void*) dAU, (void*) dCentre, (void*) dAlchCtl, (void*) dLPos, (void*) dLInfo,
                    (void*) dHybTab, (void*) dHybFlags, (void*) dOffIndex, (void*) dOffStart, (void*) dOffParam, (void*) dOffScale,
                    (void*) dOffBase, (void*) dSpillHdr, (void*) dSpillEnt})
        if (p) cudaFree(p);
    if (hSpillFlag) cudaFreeHost((void*) hSpillFlag);
    for (auto& g : graphExec) if (g) cudaGraphExecDestroy(g);
    if (captureStream) cudaStreamDestroy(captureStream);
    if (plansMade) { cufftDestroy(planR2C); cufftDestroy(planC2R); }
    if (pmeStream) { cudaEventDestroy(sortedEvent); cudaEventDestroy(pmeDoneEvent); cudaStreamDestroy(pmeStream); }
}

void CudaCalcVroommNonbondedForceKernel::createCaptureStream() {
    CKC(cudaStreamCreateWithFlags(&captureStream, cudaStreamNonBlocking));
}

void CudaCalcVroommNonbondedForceKernel::instantiate(cudaGraphExec_t* exec, cudaGraph_t graph) {
    CKC(cudaGraphInstantiateWithFlags(exec, graph, 0));
}

void CudaCalcVroommNonbondedForceKernel::freeGrid() {
    // captured graphs hold these buffers' addresses: never reuse one across a reallocation (a later key match by
    // chance, e.g. a rejected barostat move restoring the box, would launch it on freed memory)
    for (auto& g : graphExec) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (void* p : {(void*) dCount, (void*) dKeyStart, (void*) dRank, (void*) dColChunks, (void*) dColChunkStart,
                    (void*) dChunk, (void*) dChunkCol, dScan, (void*) dOuterList, (void*) dOuterCnt, (void*) dInnerList, (void*) dInnerCnt,
                    (void*) dTileBox, (void*) dSpillHdr, (void*) dSpillEnt})
        if (p) cudaFree(p);
    dCount = dKeyStart = dRank = dColChunks = dColChunkStart = dChunkCol = dOuterList = dOuterCnt = dInnerList = dInnerCnt = nullptr;
    dSpillHdr = nullptr; dSpillEnt = nullptr;
    dTileBox = nullptr;
    dChunk = nullptr; dScan = nullptr;
}

void CudaCalcVroommNonbondedForceKernel::initialize(const OpenMM::System& system, const VroommNonbondedForce& force) {
    OpenMM::ContextSelector selector(cu);
    if (cu.getUseDoublePrecision())
        throw OpenMM::OpenMMException("VroommNonbondedForce supports single and mixed precision only");
    n = system.getNumParticles();
    if (n >= (1 << SHIFT_BITS))   // list entries pack a sorted index into SHIFT_BITS bits (kernels/common.cuh)
        throw OpenMM::OpenMMException("VroommNonbondedForce: at most " + std::to_string((1 << SHIFT_BITS) - 1) + " particles");
    if (force.getNumParticles() != n)
        throw OpenMM::OpenMMException("VroommNonbondedForce must have exactly one entry per particle");
    cutoff = force.getCutoffDistance();
    switchDistance = force.getSwitchingDistance();
    switchMode = force.getSwitchMode();
    if (switchMode == VroommNonbondedForce::FORCE && (force.usesSoftcore() || force.usesIntraLJ() || force.usesHybridSoftcore()))
        throw OpenMM::OpenMMException("VroommNonbondedForce: force switching is not supported with soft-core, intramolecular or hybrid LJ");
    alpha = force.getEwaldAlpha();
    columnWidth = force.getColumnWidth();
    if (columnWidth <= 0)   // automatic: at short cutoffs, columns as wide as the cutoff (3x3 stencil) beat 0.6 nm by 2-10%
        columnWidth = cutoff <= 0.8 + 1e-6 ? max(0.6, cutoff) : 0.6;
    if (const char* e = getenv("VROOMMNB_COLUMN_WIDTH")) columnWidth = atof(e);   // tuning override
    nt = force.getNumTypes();
    if (nt > VroommNonbondedForce::MAX_TYPES)
        throw OpenMM::OpenMMException("VroommNonbondedForce supports at most " + to_string(VroommNonbondedForce::MAX_TYPES) + " LJ types");
    vector<float> q(n);
    vector<int> type(n);
    for (int i = 0; i < n; i++) {
        double c; int t;
        force.getParticleParameters(i, c, t);
        if (t < 0 || t >= nt) throw OpenMM::OpenMMException("VroommNonbondedForce: particle type out of range");
        q[i] = (float) c; type[i] = t;
    }
    vector<float2> ab(nt * nt);
    for (int t = 0; t < nt * nt; t++) ab[t] = make_float2((float) force.getTableA()[t], (float) force.getTableB()[t]);
    nEx = force.getNumExclusions();
    {
        vector<int2> pr(nEx); vector<float> cpf(nEx); vector<float2> lj(nEx);
        for (int k = 0; k < nEx; k++) {
            int a, b; force.getExclusionParticles(k, a, b);
            if (a < 0 || a >= n || b < 0 || b >= n)
                throw OpenMM::OpenMMException("VroommNonbondedForce: exception " + to_string(k) + " has a particle index out of range ("
                                              + to_string(a) + ", " + to_string(b) + "; " + to_string(n) + " particles)");
            pr[k] = make_int2(a, b); cpf[k] = (float) force.getExceptionChargeProd(k);
            double A, B; force.getExceptionLJ(k, A, B);
            lj[k] = make_float2((float) A, (float) B);
        }
        dExPairs = devAlloc<int2>(nEx); dExCP = devAlloc<float>(nEx); dExLJ = devAlloc<float2>(nEx); dInvSorted = devAlloc<int>(n);
        if (nEx) {
            CKC(cudaMemcpy(dExPairs, pr.data(), sizeof(int2) * nEx, cudaMemcpyHostToDevice));
            CKC(cudaMemcpy(dExCP, cpf.data(), sizeof(float) * nEx, cudaMemcpyHostToDevice));
            CKC(cudaMemcpy(dExLJ, lj.data(), sizeof(float2) * nEx, cudaMemcpyHostToDevice));
        }
        dispersionCoefficient = force.getDispersionCoefficient();
    }
    dCharge = devAlloc<float>(n); dType = devAlloc<int>(n); dAB = devAlloc<float2>(ab.size());
    dWrapped = devAlloc<float4>(n); dKey = devAlloc<int>(n); dSPos = devAlloc<float4>(n);
    dSF = devAlloc<float>(3 * (size_t) cu.getPaddedNumAtoms());
    CKC(cudaMemset(dSF, 0, sizeof(float) * 3 * (size_t) cu.getPaddedNumAtoms()));
    dSType = devAlloc<int>(n); dSInt = devAlloc<int>(n); dEnergy = devAlloc<double>(1);
    CKC(cudaMemcpy(dCharge, q.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
    CKC(cudaMemcpy(dType, type.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
    CKC(cudaMemcpy(dAB, ab.data(), sizeof(float2) * ab.size(), cudaMemcpyHostToDevice));
    {   // pairKernel2's force-scaled copy, held in shared memory by the kernel
        vector<float2> ab12(ab.size());
        for (size_t t = 0; t < ab.size(); t++) ab12[t] = make_float2(12.f * ab[t].x, 6.f * ab[t].y);
        dAB12 = devAlloc<float2>(ab12.size());
        CKC(cudaMemcpy(dAB12, ab12.data(), sizeof(float2) * ab12.size(), cudaMemcpyHostToDevice));
    }
    {   // the LJ cap point of each type pair (terms.cuh ljCap), from the double-precision table
        vector<float2> cap(ab.size());
        for (size_t t = 0; t < ab.size(); t++) {
            double s1, e1;
            VroommNB::internal::ljCapPoint(force.getTableA()[t], force.getTableB()[t], cutoff, switchDistance, switchMode == VroommNonbondedForce::FORCE, s1, e1);
            cap[t] = make_float2((float) s1, (float) e1);
        }
        dLJCap = devAlloc<float2>(cap.size());
        CKC(cudaMemcpy(dLJCap, cap.data(), sizeof(float2) * cap.size(), cudaMemcpyHostToDevice));
    }
    if (const char* e = getenv("VROOMMNB_GRAPH")) useGraphs = atoi(e) != 0;
    // Pair-kernel work units: split each i chunk's stencil over several warps until there are
    // ~50 warps per SM, at most 3. Measured with pairKernel2 (L4, A100): split 1 was
    // fastest or within 0.4% for 67k-218k atoms, the old target of 140 (tuned for an earlier pair kernel) cost 3-8%
    // where it chose 2-3; 50 keeps splitting only on very large GPUs (e.g. RTX PRO 6000, 188 SMs) for ~70k atoms.
    const double sms = cu.getNumThreadBlocks() / 6.0;   // OpenMM uses 6 blocks per SM
    split = max(1, min(3, (int) lround(50.0 * sms / max(1, n / IC))));
    if (const char* e = getenv("VROOMMNB_SPLIT")) split = max(1, atoi(e));
    if (const char* e = getenv("VROOMMNB_SUBCHUNK")) subChunkMode = atoi(e) != 0;
    subChunks = subChunkMode == 1 || (subChunkMode == -1 && nt > 64);
    // pairKernel2 holds the LJ table in shared memory (at most 64 types: 32 KB); pairKernelSub reads it from global
    // memory, so only MAX_TYPES limits it
    if (nt > 64 && !subChunks)
        throw OpenMM::OpenMMException("VroommNonbondedForce: more than 64 LJ types needs the sub-chunk kernel (VROOMMNB_SUBCHUNK unset)");
    if (!subChunks && sizeof(float2) * (size_t) nt * nt > SHARED_MEM_LIMIT)
        throw OpenMM::OpenMMException("VroommNonbondedForce: too many LJ types for the shared-memory table (" + to_string(nt) + " types)");
    // Pair algorithm: two-level tile lists (tl2, the default) or the per-step search (fused; also the fallback for
    // more than 64 LJ types). Triclinic boxes use either one, with triRanges' image search.
    // Guaranteed lists pay off below ~1.1 nm (MD -2 to -8% at 0.7-0.9 nm); at 1.2 nm the per-step search is as fast or
    // faster (AMBER +3%, CHARMM 0%), so it stays the default there.
    tl2Algo = !subChunks && cutoff < 1.1;
    // the force's pair-list settings (setPairListParameters), then the environment variables, which override them
    const int mode = force.getPairListMode();
    if (mode == VroommNonbondedForce::Guaranteed || mode == VroommNonbondedForce::FixedInterval) tl2Algo = !subChunks;
    if (mode == VroommNonbondedForce::PerStep) tl2Algo = false;
    tl2Safe = mode != VroommNonbondedForce::FixedInterval;
    if (mode != VroommNonbondedForce::Automatic) {
        listSkin = force.getPairListSkin(); listEvery = force.getPairListRebuildEvery();
        pruneSkin = force.getPairListPruneBuffer(); pruneEvery = force.getPairListPruneEvery();
    }
    if (const char* e = getenv("VROOMMNB_ALGO")) {
        if (string(e) == "fused") tl2Algo = false;
        else if (string(e) == "tl2") tl2Algo = !subChunks;
        else throw OpenMM::OpenMMException("VroommNonbondedForce: VROOMMNB_ALGO must be tl2 or fused");
    }
    // tl2: outer lists at cutoff + VROOMMNB_SKIN, inner lists at cutoff + VROOMMNB_PRUNE_SKIN; guaranteed mode (default)
    // refreshes each when a pair could have closed its skin; VROOMMNB_TL2_SAFE=0 uses fixed intervals instead
    // (VROOMMNB_NLIST_EVERY, VROOMMNB_PRUNE_EVERY steps), which can miss pairs entering the cutoff
    if (const char* e = getenv("VROOMMNB_NLIST_EVERY")) listEvery = max(1, atoi(e));
    if (const char* e = getenv("VROOMMNB_SKIN")) listSkin = atof(e);
    if (const char* e = getenv("VROOMMNB_PRUNE_EVERY")) pruneEvery = max(1, atoi(e));
    if (const char* e = getenv("VROOMMNB_PRUNE_SKIN")) pruneSkin = atof(e);
    // the merged values (force settings, then the environment) must pass setPairListParameters's checks
    if (!(std::isfinite(listSkin) && std::isfinite(pruneSkin) && pruneSkin > 0 && pruneSkin <= listSkin && listEvery >= 1 &&
          pruneEvery >= 1 && pruneEvery <= listEvery))
        throw OpenMM::OpenMMException("VroommNonbondedForce: pair lists need 0 < pruneBuffer <= skin and 1 <= pruneEvery <= rebuildEvery "
                                      "(skin " + to_string(listSkin) + ", rebuild every " + to_string(listEvery) + ", prune buffer " +
                                      to_string(pruneSkin) + ", prune every " + to_string(pruneEvery) +
                                      "; VROOMMNB_SKIN / NLIST_EVERY / PRUNE_SKIN / PRUNE_EVERY override the force's settings)");
    fixedPruneSkin = pruneSkin;
    setupTemperature = force.getPairListTemperature(); setupStepSize = force.getPairListStepSize();
    if (const char* e = getenv("VROOMMNB_TILE_CAP")) tileCapScale = atof(e);   // tile-list capacity, multiple of the box-filter estimate
    // finite and positive: growTileLists doubles this until the lists fit (0, a negative or NaN would never grow them)
    if (!(std::isfinite(tileCapScale) && tileCapScale > 0))
        throw OpenMM::OpenMMException("VroommNonbondedForce: VROOMMNB_TILE_CAP must be a finite number > 0 (got " + to_string(tileCapScale) + ")");
    if (const char* e = getenv("VROOMMNB_TL2_SAFE")) tl2Safe = atoi(e) != 0;
    if (const char* e = getenv("VROOMMNB_JUMP")) jumpEnv = atoi(e);   // -1 (default): by integrator; 0: never; 1: always
    if (const char* e = getenv("VROOMMNB_JUMP_FRAC")) jumpFrac = atof(e);
    if (!(std::isfinite(jumpFrac) && jumpFrac > 0))
        throw OpenMM::OpenMMException("VroommNonbondedForce: VROOMMNB_JUMP_FRAC must be a finite number > 0 (got " + to_string(jumpFrac) + ")");
    if (tl2Algo) cu.addReorderListener(new ReorderFlag(&listForceRebuild));   // box changes: setupGrid forces a rebuild
    setupGroupLists(system, force);
    initAlchemical(force);
    longRange = force.usesLongRangeKernel();
    recip = force.usesReciprocalSpace();
    if (recip && !longRange)
        throw OpenMM::OpenMMException("VroommNonbondedForce: setReciprocalSpace() requires setLongRangeKernel()");
    if (longRange) {
        if (force.getEnergyPoly().size() > POLY_TERMS || force.getForcePoly().size() > POLY_TERMS)
            throw OpenMM::OpenMMException("VroommNonbondedForce: long-range polynomials are limited to " + to_string(POLY_TERMS) + " terms in this build");
        energyPoly.assign(POLY_TERMS, 0.f); forcePoly.assign(POLY_TERMS, 0.f);
        for (size_t t = 0; t < force.getEnergyPoly().size(); t++) energyPoly[t] = (float) force.getEnergyPoly()[t];
        for (size_t t = 0; t < force.getForcePoly().size(); t++) forcePoly[t] = (float) force.getForcePoly()[t];
        u0 = force.getU0(); m2 = force.getM2();
    }
    if (recip) initReciprocal(force);
}

void CudaCalcVroommNonbondedForceKernel::setCharges(const vector<double>& charges, const vector<double>& chargeProds) {
    // no list rebuild: the lists hold atoms, not charges; every step's gather (clGather / tl2Gather) copies the current
    // charges into the positions the pair kernel, the exceptions and the mesh read
    OpenMM::ContextSelector selector(cu);
    if ((int) charges.size() != n || (int) chargeProds.size() != nEx) throw OpenMM::OpenMMException("VroommNonbondedForce: wrong number of charges");
    vector<float> cpf(nEx);
    for (int k = 0; k < nEx; k++) cpf[k] = (float) chargeProds[k];
    if (nEx) CKC(cudaMemcpy(dExCP, cpf.data(), sizeof(float) * nEx, cudaMemcpyHostToDevice));
    vector<float> q(n);
    sumQ = sumQ2 = 0;
    for (int i = 0; i < n; i++) { q[i] = (float) charges[i]; sumQ += charges[i]; sumQ2 += charges[i] * charges[i]; }
    CKC(cudaMemcpy(dCharge, q.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
    if (recip && recipBox[0] > 0) {
        const double V = recipBox[0] * recipBox[4] * recipBox[8];
        energyOffset = -0.5 * ONE_4PI_EPS0 * sumQ2 * u0 - ONE_4PI_EPS0 * sumQ * sumQ * M_PI * cutoff * cutoff * m2 / V;
    }
}

void CudaCalcVroommNonbondedForceKernel::setupGrid(const double box9[9]) {
    if (tl2Algo) listForceRebuild = true;   // a box change invalidates the frozen image offsets and the lists
    const double box[3] = {box9[0], box9[4], box9[8]};   // the brick the atoms are wrapped into
    if (min(box[0], min(box[1], box[2])) < 3 * cutoff)
        throw OpenMM::OpenMMException("VroommNonbondedForce: the box must be at least three cutoffs wide in every direction");
    // triclinic boxes: pairKernel2 and tl2 search images with triRanges (pairKernelSub, the > 64-type fallback, always does)
    triclinic = box9[3] != 0 || box9[6] != 0 || box9[7] != 0;
    const int nx = max(5, (int) floor(box[0] / columnWidth)), ny = max(5, (int) floor(box[1] / columnWidth));
    const int nz = (int) ceil(box[2] / ZBIN_WIDTH);
    const double hx = box[0] / nx, hy = box[1] / ny;
    // strict lists are exact for any outer skin: where the column grid cannot hold the stencil at the configured skin
    // (boxes a little over three cutoffs), use the largest skin that fits, down to the inner buffer + 0.05 nm. Fixed
    // intervals were chosen for their skin, so those keep it (accelerate() falls back to strict lists when it cannot fit).
    // A barostat can shrink the box below what fixed intervals were chosen for: that force then switches to strict
    // lists (exact at any skin, with the strict inner buffer) for the rest of the run, instead of failing.
    const bool rectSearch = !triclinic && !subChunks;   // only the rectangular search reads the stencil
    if (tl2Algo && !tl2Safe && rectSearch) {
        const double r0 = cutoff + listSkin;
        const int R0 = (int) ceil(r0 / min(hx, hy));
        int cells = 0;
        for (int dy = 0; dy <= R0; dy++) for (int dx = -R0; dx <= R0; dx++) {
            if (dy == 0 && dx <= 0) continue;
            const double gx = max(0, abs(dx) - 1) * hx, gy = max(0, abs(dy) - 1) * hy;
            if (gx * gx + gy * gy < r0 * r0) cells++;
        }
        if (cells > 32 || 2 * R0 + 1 > min(nx, ny)) {
            fprintf(stderr, "VroommNonbondedForce: the box (%.3f x %.3f nm) is too small for the fixed-interval pair lists' "
                            "%.3f nm skin; switching to strict pair lists for the rest of this run\n", box[0], box[1], listSkin);
            tl2Safe = true;
            pruneSkin = fixedPruneSkin = max(fixedPruneSkin, STRICT_PRUNE_SKIN);
            if (listSkin < pruneSkin) listSkin = pruneSkin;
            unsteppedRun = 0;
            for (auto& ge : graphExec) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        }
    }
    if (tl2Algo && tl2Safe) {
        const double maxSkin = ((min(nx, ny) - 1) / 2) * min(hx, hy) - cutoff - 1e-6;
        if (listSkin > maxSkin && maxSkin >= pruneSkin + 0.05) listSkin = maxSkin;
    }
    const double reach = cutoff + (tl2Algo ? listSkin : 0.0);   // tl2: the outer list's radius
    const int R = (int) ceil(reach / min(hx, hy));
    vector<int> st = {0, 0};
    for (int dy = 0; dy <= R; dy++) for (int dx = -R; dx <= R; dx++) {
        if (dy == 0 && dx <= 0) continue;
        const double gx = max(0, abs(dx) - 1) * hx, gy = max(0, abs(dy) - 1) * hy;
        if (gx * gx + gy * gy < reach * reach) { st.push_back(dx); st.push_back(dy); }
    }
    // the rectangular stencil is read only by the rectangular, non-sub-chunk searches (triclinic boxes and the sub-chunk
    // kernel walk images themselves), so only those reject a grid that cannot hold it
    if ((st.size() > 2 * 32 || 2 * R + 1 > min(nx, ny)) && rectSearch)
        throw OpenMM::OpenMMException("VroommNonbondedForce: box too small for the column grid at this cutoff and list skin");
    if ((size_t) nx * ny * nz > (size_t) INT_MAX / 2)
        throw OpenMM::OpenMMException("VroommNonbondedForce: column grid too large");
    stencil = st;
    for (int d = 0; d < 9; d++) gridBox[d] = box9[d];   // only after the checks: a rejected box is not taken as set up
    // a barostat step usually keeps the column and z-bin counts: keep the buffers then
    if (dScan != nullptr && nx == ncx && ny == ncy && nz == nzb)
        return;
    if (dScan != nullptr && nx * ny <= capCol && nx * ny * nz <= capKeys && n / IC + nx * ny + 1 <= capChunks) {
        size_t a = 0, b = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, a, dCount, dKeyStart, nx * ny * nz + 1);
        cub::DeviceScan::ExclusiveSum(nullptr, b, dColChunks, dColChunkStart, nx * ny + 1);
        if (max(a, b) <= scanBytes) {   // counts changed but fit: same buffers (dCount stays zero beyond use)
            ncx = nx; ncy = ny; nzb = nz; ncol = ncx * ncy; maxChunks = n / IC + ncol + 1;
            return;
        }
    }
    freeGrid();
    ncx = nx; ncy = ny; nzb = nz;
    ncol = ncx * ncy;
    // headroom for a barostat: up to ~6% larger box per axis before reallocating
    const int capX = (int) floor(box[0] * 1.06 / columnWidth) + 1, capY = (int) floor(box[1] * 1.06 / columnWidth) + 1;
    const int capZ = (int) ceil(box[2] * 1.06 / ZBIN_WIDTH) + 1;
    capCol = max(ncol, capX * capY); capKeys = max(ncol * nzb, capCol * capZ);
    const int nkeys = capKeys;   // allocation size
    maxChunks = n / IC + ncol + 1;
    capChunks = n / IC + capCol + 1;
    if (tl2Algo) {
        if (!dOff) { dOff = devAlloc<float4>(n); dCPos = devAlloc<float4>(n); dListOverflow = devAlloc<int>(1); }
        if (!dRefP) {
            dRefP = devAlloc<float4>(n); dRefB = devAlloc<float4>(n); dPart = devAlloc<float4>((n + 255) / 256); dCtl = devAlloc<int>(16);
            CKC(cudaMemset(dCtl, 0, 16 * sizeof(int)));
        }
        listForceRebuild = true;
    }
    dCount = devAlloc<int>(nkeys + 1); dKeyStart = devAlloc<int>(nkeys + 1); dRank = devAlloc<int>(n);   // per-atom ranks
    dTileBox = devAlloc<int>(12 * (size_t) nkeys);   // mesh tile bounds, spread -> gather (at most one tile per key)
    CKC(cudaMemset(dCount, 0, sizeof(int) * (nkeys + 1)));   // binAtoms needs zero counts; each step's scatter re-zeroes them
    dColChunks = devAlloc<int>(capCol + 1); dColChunkStart = devAlloc<int>(capCol + 1);
    dChunk = devAlloc<int2>(capChunks); dChunkCol = devAlloc<int>(capChunks);
    if (tl2Algo) {   // per-warp candidate lists: 2x a box-filter bound on a chunk's half-shell candidates
        const double rho = n / (box[0] * box[1] * box[2]), w = columnWidth, hz = IC / (rho * w * w);
        const double rl = cutoff + listSkin;
        const double est = 0.5 * rho * (w + 2 * rl) * (w + 2 * rl) * (hz + 2 * rl);
        tileEst = est;
        tileCap = ((int) (tileCapScale * est) + 64 + 31) & ~31;
        const size_t warps = (size_t) capChunks * split + WARPS;
        dOuterList = devAlloc<int>(warps * tileCap); dOuterCnt = devAlloc<int>(warps);
        CKC(cudaMemset(dOuterCnt, 0, sizeof(int) * warps));
        dInnerList = devAlloc<int>(warps * tileCap); dInnerCnt = devAlloc<int>(warps);
        CKC(cudaMemset(dInnerCnt, 0, sizeof(int) * warps));
        allocSpill();
    }
    size_t a = 0, b = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, a, dCount, dKeyStart, nkeys + 1);
    cub::DeviceScan::ExclusiveSum(nullptr, b, dColChunks, dColChunkStart, capCol + 1);
    scanBytes = max(a, b);
    CKC(cudaMalloc(&dScan, scanBytes));
}

namespace {
// Sets a mode flag for a scope and restores it on any exit (exceptions included).
struct ModeGuard {
    bool& ref; bool saved;
    ModeGuard(bool& r, bool value) : ref(r), saved(r) { ref = value; }
    ~ModeGuard() { ref = saved; }
};
// Ends and discards a stream capture left open by an exception (active is cleared once the capture is ended normally).
struct CaptureGuard {
    cudaStream_t stream; bool active = true;
    explicit CaptureGuard(cudaStream_t s) : stream(s) {}
    ~CaptureGuard() {
        if (!active) return;
        cudaGraph_t g = nullptr;
        if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();
    }
};
// Owns a captured cudaGraph_t and destroys it on any exit (a throwing instantiate included).
struct GraphHolder {
    cudaGraph_t graph = nullptr;
    GraphHolder() = default;
    GraphHolder(const GraphHolder&) = delete;
    GraphHolder& operator=(const GraphHolder&) = delete;
    ~GraphHolder() { if (graph) cudaGraphDestroy(graph); }
};
}

// The spill buffer of the in-graph rebuilds (see SpillBuf): SPILL_FRAC of the lists' total capacity, in tiles of 32, and the
// host-mapped flag its overflow raises (read at the start of each evaluation, no sync).
void CudaCalcVroommNonbondedForceKernel::allocSpill() {
    const size_t warps = (size_t) capChunks * split + WARPS;
    spillCap = (int) std::min<size_t>((size_t) INT_MAX / 64, std::max<size_t>(256, (size_t) (SPILL_FRAC * warps * tileCap / 32)));
    dSpillHdr = devAlloc<int2>(spillCap); dSpillEnt = devAlloc<int>((size_t) spillCap * 32);
    if (!hSpillFlag) {
        CKC(cudaHostAlloc((void**) &hSpillFlag, sizeof(int), cudaHostAllocMapped));
        *hSpillFlag = 0;
        CKC(cudaHostGetDevicePointer((void**) &dSpillFlag, (void*) hSpillFlag, 0));
        int dev = 0, sms = 0;
        CKC(cudaGetDevice(&dev));
        CKC(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        spillBlocks = std::max(4, sms);
    }
    CKC(cudaMemset(dCtl + 8, 0, sizeof(int)));
}

// Twice the per-warp list capacity (both levels); the CUDA graphs hold the old buffers, so they are rebuilt.
void CudaCalcVroommNonbondedForceKernel::growTileLists() {
    tileCapScale *= 2;
    tileCap = ((int) (tileCapScale * tileEst) + 64 + 31) & ~31;
    const size_t warps = (size_t) capChunks * split + WARPS;
    CKC(cudaFree(dOuterList)); CKC(cudaFree(dInnerList)); CKC(cudaFree(dSpillHdr)); CKC(cudaFree(dSpillEnt));
    dSpillHdr = nullptr; dSpillEnt = nullptr;
    if (hSpillFlag) *hSpillFlag = 0;   // after the free (which waits for every kernel): no late write follows
    dOuterList = devAlloc<int>(warps * tileCap); dInnerList = devAlloc<int>(warps * tileCap);
    CKC(cudaMemset(dOuterCnt, 0, sizeof(int) * warps)); CKC(cudaMemset(dInnerCnt, 0, sizeof(int) * warps));
    allocSpill();
    for (auto& ge : graphExec) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
    listForceRebuild = true;
}

// VROOMMNB_DEBUG_SYNC=1: synchronize and check the context's stream around each phase, reporting the step and phase of the
// first failure (a fault surfaces at the next host sync, long after the kernel that caused it).
static void debugSync(cudaStream_t stream, const char* phase, long long step) {
    static const bool on = getenv("VROOMMNB_DEBUG_SYNC") != nullptr;
    if (!on) return;
    cudaError_t e = cudaStreamSynchronize(stream);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "VroommNonbondedForce DEBUG_SYNC: %s at step %lld: %s\n", phase, step, cudaGetErrorString(e)); fflush(stderr);
        throw OpenMM::OpenMMException(std::string("VroommNonbondedForce DEBUG_SYNC: ") + phase + ": " + cudaGetErrorString(e));
    }
}

double CudaCalcVroommNonbondedForceKernel::execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) {
    OpenMM::ContextSelector selector(cu);
    OpenMM::Vec3 va, vb, vc;
    cu.getPeriodicBoxVectors(va, vb, vc);
    const double b9[9] = {va[0], va[1], va[2], vb[0], vb[1], vb[2], vc[0], vc[1], vc[2]};
    const double b[3] = {b9[0], b9[4], b9[8]};
    if (dScan == nullptr || memcmp(b9, gridBox, sizeof(b9)) != 0)
        setupGrid(b9);
    if (recip && memcmp(b9, recipBox, sizeof(b9)) != 0)
        setupReciprocal(b9);
    Params P{};
    P.n = n; P.padded = cu.getPaddedNumAtoms(); P.nt = nt; P.ncx = ncx; P.ncy = ncy; P.nzb = nzb; P.ncol = ncol;
    // only the rectangular search reads the stencil, and setupGrid rejects one that does not fit P.stencil there; the
    // triclinic and sub-chunk searches never read it, but a long cutoff can give them more cells than P.stencil holds
    const size_t nst = min(stencil.size(), sizeof(P.stencil) / sizeof(P.stencil[0]));
    P.nstencil = (int) nst / 2;
    memcpy(P.stencil, stencil.data(), nst * sizeof(int));
    for (int d = 0; d < 3; d++) P.L[d] = (float) b[d];
    P.bx = (float) b9[3]; P.cx = (float) b9[6]; P.cy = (float) b9[7];
    P.hx = (float) (b[0] / ncx); P.hy = (float) (b[1] / ncy); P.dz = (float) (b[2] / nzb);
    P.rc2 = (float) (cutoff * cutoff); P.rs = (float) switchDistance; P.invSwW = cutoff > switchDistance ? (float) (1.0 / (cutoff - switchDistance)) : 0.f;   // no switch: t = 0
    if (switchMode == VroommNonbondedForce::FORCE && cutoff > switchDistance) {   // CHARMM force switching: constants (ljTermT)
        const double on = switchDistance, off = cutoff;
        P.fsw = 1; P.invSwW = 0.f;   // the potential switch is off
        P.fk12 = (float) (pow(on * off, -6.0)); P.fk6 = (float) (pow(on * off, -3.0));
        P.fc12 = (float) (pow(off, 6.0) / (pow(off, 6.0) - pow(on, 6.0))); P.fc6 = (float) (pow(off, 3.0) / (pow(off, 3.0) - pow(on, 3.0)));
        P.fo6 = (float) pow(off, -6.0); P.fo3 = (float) pow(off, -3.0);
    }
    P.alpha = (float) alpha; P.k = (float) ONE_4PI_EPS0;
    P.twoOverRc2 = (float) (2.0 / (cutoff * cutoff));
    P.split = split; P.tri = triclinic ? 1 : 0;
    P.ljCap = dLJCap;
    P.longRange = longRange ? 1 : 0;
    P.u0 = (float) (longRange ? u0 : 1.1283791670955126 * alpha);   // 2/sqrt(pi) alpha: erf(alpha r)/r at r = 0
    for (int t = 0; t < POLY_TERMS && longRange; t++) { P.pe[t] = energyPoly[t]; P.pf[t] = forcePoly[t]; }

    cudaStream_t stream = (cudaStream_t) cu.getCurrentStream();
    const float4* posq = (const float4*) cu.getPosq().getDevicePointer();
    const int* atomIndex = (const int*) cu.getAtomIndexArray().getDevicePointer();
    unsigned long long* forceBuf = (unsigned long long*) cu.getLongForceBuffer().getDevicePointer();
    double offset = 0.0;
    if (tl2Algo) {
        const long long step = cu.getStepCount();
        debugSync(stream, "before (OpenMM/FastLMI work of the previous step)", step);
        if (hSpillFlag && *(volatile int*) hSpillFlag) {   // the device's spill buffer overflowed (may lag the evaluation that did it)
            fprintf(stderr, "VroommNonbondedForce: tile-list spill buffer overflow on an in-graph rebuild (noticed at step %lld); "
                            "lists enlarged and rebuilt. Raise VROOMMNB_TILE_CAP to avoid it.\n", step);
            growTileLists();   // clears the flag
            CKC(cudaMemsetAsync(dCtl + 4, 0, sizeof(int), stream));
            listForceRebuild = true;
        }
        // fixed intervals count integrator steps. An evaluation without a step since the last one (the minimizer,
        // getState, or a Context that is never stepped, such as ATMForce's inner contexts) may see arbitrary positions:
        // it uses the strict lists' displacement trigger instead (the device rebuilds / prunes only if atoms moved
        // far enough), which is exact and, when positions barely moved, as cheap as strict lists
        // Positions replaced from outside (setPositions, setState, loadCheckpoint) look like ordinary integration to a
        // fixed-interval schedule. FastLMI's integrator counts them (OpenMM calls its stateChanged), and such an
        // evaluation takes the displacement trigger below. With any other integrator the fixed-interval lists run a jump
        // detector instead: an atom that moved more than jumpFrac * prune buffer since the previous evaluation, which no
        // integrator step can do, rebuilds the lists on the device. Strict lists need neither.
        // A step count that moves backwards (setStepCount, a checkpoint of an earlier step) restarts the schedule.
        bool replaced = false, jump = false;
        if (!tl2Safe) {
            unsigned long long pv = 0;
            const bool counted = VroommNBCuda::fastlmiPositionsVersion(context.getIntegrator(), pv);
            if (counted) {
                replaced = positionsVersion != (long long) pv && positionsVersion >= 0;
                positionsVersion = (long long) pv;
            }
            else positionsVersion = -1;   // another integrator: a later switch back to FastLMI compares with nothing
            jump = jumpEnv < 0 ? !counted : jumpEnv > 0;
        }
        // Fixed lists were chosen for a temperature and step size (the force's setPairListConditions); a FastLMI integrator
        // hotter or stepping longer (REMD's setTemperature, annealing, setStepSize) outruns their buffer. Then this
        // evaluation uses the strict lists' trigger (as for an unstepped one), with the strict inner buffer; the fixed
        // schedule returns, after a rebuild, when the conditions do. Host reads only.
        bool outranNow = false;
        if (!tl2Safe && setupTemperature > 0 && setupStepSize > 0) {
            double T = 0, dt = 0;
            if (VroommNBCuda::fastlmiConditions(context.getIntegrator(), T, dt))
                outranNow = T > setupTemperature * (1 + 1e-3) || dt > setupStepSize * (1 + 1e-6);
            if (outranNow && !outrunWarned) {
                outrunWarned = true;
                fprintf(stderr, "VroommNonbondedForce: the integrator (%.2f K, %.5f ps step) is hotter or steps longer than the "
                                "fixed-interval pair lists were chosen for (%.2f K, %.5f ps); using strict pair lists (exact, slower) "
                                "until it is not. For replica exchange or annealing, pass list_temperature= (the hottest state) "
                                "to accelerate().\n", T, dt, setupTemperature, setupStepSize);
            }
        }
        if (outranNow != outrun) { outrun = outranNow; listForceRebuild = true; }
        if (step < lastEvalStep) listForceRebuild = true;
        // Replaced positions are an arbitrary state: a few atoms dropped into others (a jump, setState, a loaded checkpoint)
        // feel enormous forces and move far faster than the fixed lists' buffers assume, for a while after the replacement.
        // The trigger evaluation that notices them is exact, but the fixed schedule that follows is not: it would miss the
        // pairs those atoms form. So the strict trigger stays on until the schedule's rebuild interval has passed.
        if (replaced) settleUntil = step + listEvery;
        else if (step < lastEvalStep && settleUntil > lastEvalStep) settleUntil += step - lastEvalStep;   // a rewind keeps the steps still to settle
        const bool settling = !tl2Safe && step < settleUntil;
        const bool unstepped = !tl2Safe && (step == lastEvalStep || replaced || settling);
        lastEvalStep = step;
        // A context evaluated again and again without steps (ATMForce's inner contexts, the minimizer) runs on that
        // trigger, which re-prunes whenever an atom may have crossed half the inner buffer: with a fixed-interval
        // force's small buffer (often 0.02-0.05 nm) that is nearly every evaluation. From the second unstepped
        // evaluation in a row it uses the strict lists' inner buffer; the force's own buffer returns with the next step.
        unsteppedRun = unstepped ? unsteppedRun + 1 : 0;
        if (!tl2Safe) {
            const double want = unsteppedRun >= 2 || outrun ? max(fixedPruneSkin, STRICT_PRUNE_SKIN) : fixedPruneSkin;
            if (want != pruneSkin) {
                pruneSkin = want; listForceRebuild = true;
                for (auto& ge : graphExec) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
            }
        }
        const bool safe = tl2Safe || unstepped || outrun;   // strict-list trigger: the device decides after the first build
        const bool jumpOn = jump && !safe;   // fixed schedule plus the jump detector
        if ((safe || jumpOn) && (includeEnergy || step - tl2CheckedStep >= 50)) {   // sticky device overflow flag; occasional sync
            tl2CheckedStep = step;
            int c[16];
            CKC(cudaMemcpyAsync(c, dCtl, sizeof(c), cudaMemcpyDeviceToHost, stream));
            CKC(cudaStreamSynchronize(stream));
            if (c[4] > 0) {
                // an in-graph rebuild overflowed a warp's list (a local density far above the estimate): those warps
                // missed pairs since that rebuild. Enlarge the lists and rebuild now rather than end the run.
                fprintf(stderr, "VroommNonbondedForce: tile-list overflow on an in-graph rebuild (detected at step %lld); "
                                "lists enlarged and rebuilt. Raise VROOMMNB_TILE_CAP to avoid it.\n", step);
                growTileLists();
                CKC(cudaMemsetAsync(dCtl + 4, 0, sizeof(int), stream));
                listForceRebuild = true;
            }
            if (getenv("VROOMMNB_TL2_STATS")) { printf("tl2 step %lld: rebuilds %d prunes %d spill tiles %d (capacity %d, list cap %d)\n", step, c[5], c[6], c[8], spillCap, tileCap); fflush(stdout); }
        }
        const bool rebuild = listForceRebuild || listBuiltStep < 0 || (!safe && step - listBuiltStep >= listEvery);
        if (rebuild) { listBuiltStep = step; listForceRebuild = false; }
        const bool prune = rebuild || (!safe && step - prunedStep >= pruneEvery);
        if (prune) prunedStep = step;
        if (useGraphs) {
            // list rebuilds and fixed-interval prunes run eagerly; the per-step part (with the guaranteed mode's
            // triggers) is one CUDA graph per energy flag
            if (rebuild || prune) {
                try {
                    enqueueTl2(&P, stream, posq, atomIndex, forceBuf, includeEnergy, (rebuild ? TL2_REBUILD : 0) | (prune ? TL2_PRUNE : 0) | (jumpOn ? TL2_JUMP : 0));
                    debugSync(stream, "eager rebuild/prune", step);
                }
                catch (...) { listForceRebuild = true; throw; }   // a failed build leaves no list to trust
            }
            const int g = (includeEnergy ? 1 : 0) + (safe && !tl2Safe ? 2 : 0) + (jumpOn ? 4 : 0);   // +2: a fixed-interval force's trigger graph; +4: with the jump detector
            ModeGuard mode(tl2Safe, safe);   // enqueueTl2 reads the mode; restored on any exit
            const void* key[5] = {posq, atomIndex, forceBuf, dCPos, dInnerList};
            if (graphExec[g] == nullptr || memcmp(key, graphKeyTl2[g], sizeof(key)) != 0 || memcmp(b9, graphBox[g], sizeof(b9)) != 0) {
                if (graphExec[g]) { cudaGraphExecDestroy(graphExec[g]); graphExec[g] = nullptr; }
                if (captureStream == nullptr) createCaptureStream();
                CKC(cudaStreamBeginCapture(captureStream, cudaStreamCaptureModeThreadLocal));
                GraphHolder graph;
                {
                    CaptureGuard capture(captureStream);   // ends (and discards) the capture if enqueueTl2 throws
                    ModeGuard inCap(inCapture, true);
                    enqueueTl2(&P, captureStream, posq, atomIndex, forceBuf, includeEnergy, TL2_STEP | (jumpOn ? TL2_JUMP : 0));
                    capture.active = false;
                }
                CKC(cudaStreamEndCapture(captureStream, &graph.graph));
                instantiate(&graphExec[g], graph.graph);
                memcpy(graphKeyTl2[g], key, sizeof(key)); memcpy(graphBox[g], b9, sizeof(b9));
            }
            CKC(cudaGraphLaunch(graphExec[g], stream));
            debugSync(stream, "per-step graph", step);
            offset = includeEnergy ? energyOffset : 0.0;
        }
        else {
            ModeGuard mode(tl2Safe, safe);
            try {
                offset = enqueueTl2(&P, stream, posq, atomIndex, forceBuf, includeEnergy,
                                    (rebuild ? TL2_REBUILD : 0) | TL2_STEP | (prune ? TL2_PRUNE : 0) | (jumpOn ? TL2_JUMP : 0));
            }
            catch (...) { listForceRebuild = true; throw; }
        }
    }
    else if (useGraphs) {
        // The whole sequence (~20 launches incl. cuFFT and cub) as one CUDA graph per energy flag,
        // re-captured when the box or a buffer address changes. Parameters are by value; charges
        // and positions are read from device memory, so they may change between launches.
        const int g = includeEnergy ? 1 : 0;
        const void* key[3] = {posq, atomIndex, forceBuf};
        if (graphExec[g] == nullptr || memcmp(key, graphKey[g], sizeof(key)) != 0 || memcmp(b9, graphBox[g], sizeof(b9)) != 0) {
            if (captureStream == nullptr) createCaptureStream();
            CKC(cudaStreamBeginCapture(captureStream, cudaStreamCaptureModeThreadLocal));
            GraphHolder graph;   // destroyed on any exit, including a throwing instantiate
            {
                CaptureGuard capture(captureStream);   // ends (and discards) the capture if enqueue throws
                ModeGuard inCap(inCapture, true);
                enqueue(&P, captureStream, posq, atomIndex, forceBuf, includeEnergy);
                capture.active = false;
            }
            CKC(cudaStreamEndCapture(captureStream, &graph.graph));
            bool updated = false;
            if (graphExec[g]) {   // same topology, new parameters (box, grid counts): update in place
                cudaGraphExecUpdateResultInfo info;
                updated = cudaGraphExecUpdate(graphExec[g], graph.graph, &info) == cudaSuccess;
                if (!updated) { cudaGetLastError(); cudaGraphExecDestroy(graphExec[g]); graphExec[g] = nullptr; }
            }
            if (!updated) instantiate(&graphExec[g], graph.graph);
            memcpy(graphKey[g], key, sizeof(key)); memcpy(graphBox[g], b9, sizeof(b9));
        }
        CKC(cudaGraphLaunch(graphExec[g], stream));
        offset = includeEnergy ? energyOffset : 0.0;
    }
    else
        offset = enqueue(&P, stream, posq, atomIndex, forceBuf, includeEnergy);
    CKC(cudaGetLastError());
    if (!includeEnergy)
        return 0.0;
    double e;
    CKC(cudaMemcpyAsync(&e, dEnergy, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CKC(cudaStreamSynchronize(stream));
#ifdef CP_COUNT_PAIRS
    return e;   // check build: the number of pairs the pair kernel computed
#else
    return e + offset + dispersionCoefficient / (b[0] * b[1] * b[2]);
#endif
}

// Two-level tile lists (the default; tl2*). phases, any combination of: TL2_REBUILD (sort, chunks, image offsets, outer
// lists), TL2_PRUNE (inner lists), TL2_STEP (positions, the guaranteed mode's in-graph triggers, PME beside, tiles,
// exceptions, force flush), in that order.
double CudaCalcVroommNonbondedForceKernel::enqueueTl2(const void* params, cudaStream_t stream, const float4* posq, const int* atomIndex,
                                               unsigned long long* forceBuf, bool includeEnergy, int phases) {
    const Params& P = *(const Params*) params;
    const int nkeys = ncol * nzb;
    const int TB = 256, gN = (n + TB - 1) / TB, gC = (ncol + 1 + TB - 1) / TB;
    const int wb = (maxChunks * split + WARPS - 1) / WARPS;   // one warp per (chunk, part)
    const int* numCh = dColChunkStart + ncol;
    Params PB = P;   // the outer lists' search radius
    const float rl = (float) (cutoff + listSkin), ri = (float) (cutoff + pruneSkin);
    PB.rc2 = rl * rl;
    const SpillBuf spill{dSpillHdr, dSpillEnt, dCtl + 8, spillCap, (volatile int*) dSpillFlag};
    if (phases & TL2_REBUILD) {   // frozen sorted order and chunks until the next rebuild
        CKC(cudaMemsetAsync(dCount, 0, sizeof(int) * (nkeys + 1), stream));
        binAtoms<<<gN, TB, 0, stream>>>(P, posq, atomIndex, dCharge, dWrapped, dKey, dCount, dRank);
        size_t bytes = scanBytes;
        cub::DeviceScan::ExclusiveSum(dScan, bytes, dCount, dKeyStart, nkeys + 1, stream);
        scatterAtoms<<<gN, TB, 0, stream>>>(P, dKey, dWrapped, atomIndex, dType, dKeyStart, dRank, dSPos, dSType, dSInt, dInvSorted,
                                            dCount, nkeys + 1);   // counts left zero for in-graph rebuilds
        countChunks<<<gC, TB, 0, stream>>>(P, dKeyStart, dColChunks);
        bytes = scanBytes;
        cub::DeviceScan::ExclusiveSum(dScan, bytes, dColChunks, dColChunkStart, ncol + 1, stream);
        fillChunks<<<(maxChunks + TB - 1) / TB, TB, 0, stream>>>(P, dKeyStart, dColChunkStart, dChunk, dChunkCol, maxChunks);
        tl2Refresh<<<gN, TB, 0, stream>>>(P, posq, dSPos, dSInt, atomIndex, dCharge, dOff, dCPos, dRefB, nullptr);
        CKC(cudaMemsetAsync(dCtl + 8, 0, sizeof(int), stream));   // eager builds retry on overflow: no spill tiles
        for (;;) {   // an overflowing warp: enlarge the lists and build again (the result is exact either way)
            CKC(cudaMemsetAsync(dListOverflow, 0, sizeof(int), stream));
            buildTileLists<<<wb, 32 * WARPS, 0, stream>>>(PB, dChunk, dChunkCol, numCh, dKeyStart, dSPos, dOuterList, dOuterCnt, tileCap, dListOverflow);
            int over = 0;
            CKC(cudaMemcpyAsync(&over, dListOverflow, sizeof(int), cudaMemcpyDeviceToHost, stream));
            CKC(cudaStreamSynchronize(stream));
            if (over == 0) break;
            if (tileCapScale >= 64)
                throw OpenMM::OpenMMException("VroommNonbondedForce: tile-list overflow (" + to_string(over) + " warps > " + to_string(tileCap) + ") even at 32x the estimate");
            growTileLists();
        }
    }
    if (phases & TL2_PRUNE) {   // inner lists from the outer ones at the current positions
        if ((phases & TL2_JUMP) && !(phases & TL2_REBUILD)) {   // this gather replaces the positions the step's detector compares with
            const float thr = (float) (jumpFrac * pruneSkin);
            jumpDetect<false, true><<<gN, 256, 0, stream>>>(P, posq, dSInt, atomIndex, dCharge, dOff, dCPos, dCtl, thr * thr);
        }
        clGather<<<gN, TB, 0, stream>>>(P, posq, dSInt, atomIndex, dCharge, dOff, dCPos);
        pruneTiles<<<wb, 32 * WARPS, 0, stream>>>(P, ri * ri, dChunk, numCh, dCPos, dOuterList, dOuterCnt, tileCap, dInnerList, dInnerCnt, nullptr, dRefP);
    }
    if (!(phases & TL2_STEP)) return 0.0;
    if (tl2Safe || (phases & TL2_JUMP)) {   // rebuild / prune only when the two largest displacements could have closed a skin
        if (tl2Safe)
            tl2Gather<<<gN, 256, 0, stream>>>(P, posq, dSInt, atomIndex, dCharge, dOff, dCPos, dRefP, dRefB, dPart, dCtl,
                                              (float) pruneSkin, (float) listSkin);
        else {   // fixed schedule: any atom farther than jumpFrac * prune buffer from its position at the previous evaluation rebuilds now
            const float thr = (float) (jumpFrac * pruneSkin);
            jumpDetect<true, false><<<gN, 256, 0, stream>>>(P, posq, dSInt, atomIndex, dCharge, dOff, dCPos, dCtl, thr * thr);   // also the gather
        }
        const int* doBuild = dCtl + 1;
        binAtoms<<<gN, TB, 0, stream>>>(P, posq, atomIndex, dCharge, dWrapped, dKey, dCount, dRank, doBuild);
        scanBuildChunks<<<1, CHUNK_TB, 0, stream>>>(P, nkeys + 1, dCount, dKeyStart, dColChunkStart, dChunk, dChunkCol, doBuild);
        scatterAtoms<<<gN, TB, 0, stream>>>(P, dKey, dWrapped, atomIndex, dType, dKeyStart, dRank, dSPos, dSType, dSInt,
                                            dInvSorted, dCount, nkeys + 1, doBuild);
        tl2Refresh<<<gN, TB, 0, stream>>>(P, posq, dSPos, dSInt, atomIndex, dCharge, dOff, dCPos, dRefB, doBuild);
        buildTileLists<<<wb, 32 * WARPS, 0, stream>>>(PB, dChunk, dChunkCol, numCh, dKeyStart, dSPos, dOuterList, dOuterCnt, tileCap, dCtl + 4, doBuild,
                                                  spill);
        pruneTiles<<<wb, 32 * WARPS, 0, stream>>>(P, ri * ri, dChunk, numCh, dCPos, dOuterList, dOuterCnt, tileCap, dInnerList, dInnerCnt, dCtl, dRefP);
    }
    else
        clGather<<<gN, TB, 0, stream>>>(P, posq, dSInt, atomIndex, dCharge, dOff, dCPos);
    if (includeEnergy)
        CKC(cudaMemsetAsync(dEnergy, 0, sizeof(double), stream));
    double offset = 0.0;
    const bool pmeBeside = recip && overlapPme && (!inCapture || overlapInGraph);
    if (pmeBeside) {
        CKC(cudaEventRecord(sortedEvent, stream));
        CKC(cudaStreamWaitEvent(pmeStream, sortedEvent, 0));
        pmePos = dCPos;
        offset = executeReciprocal(includeEnergy, pmeStream);
        pmePos = nullptr;
        CKC(cudaEventRecord(pmeDoneEvent, pmeStream));
    }
    {   // tiles over the inner lists, current positions in the frozen order
        const size_t abSmem = sizeof(float2) * (size_t) P.nt * P.nt;
#define LAUNCH_TL2(E, L, S) pairKernel2<E, L, S, true><<<wb + spillBlocks, 32 * WARPS, abSmem, stream>>>(P, dChunk, dChunkCol, numCh, dKeyStart, dCPos, \
            dSType, dSInt, dAB12, forceBuf, dSF, dEnergy, dInnerList, dInnerCnt, tileCap, spill, wb)
        const int sw = P.fsw ? 2 : P.invSwW > 0.f ? 1 : 0;   // LJ switch kernel variant (terms.cuh): none, potential, force
#define LAUNCH_TL2S(E, L) do { if (sw == 1) LAUNCH_TL2(E, L, 1); else if (sw == 2) LAUNCH_TL2(E, L, 2); else LAUNCH_TL2(E, L, 0); } while (0)
        if (includeEnergy) { if (longRange) LAUNCH_TL2S(true, true); else LAUNCH_TL2S(true, false); }
        else { if (longRange) LAUNCH_TL2S(false, true); else LAUNCH_TL2S(false, false); }
#undef LAUNCH_TL2S
#undef LAUNCH_TL2
    }
    if (nEx) {
        if (includeEnergy) exceptionKernel<true><<<(nEx + 127) / 128, 128, 0, stream>>>(P, nEx, dExPairs, dExCP, dExLJ, dInvSorted, dCPos, posq, dSType, dSInt, dAB, forceBuf, dEnergy);
        else exceptionKernel<false><<<(nEx + 127) / 128, 128, 0, stream>>>(P, nEx, dExPairs, dExCP, dExLJ, dInvSorted, dCPos, posq, dSType, dSInt, dAB, forceBuf, dEnergy);
    }
    enqueueAlchemical(params, stream, posq, atomIndex, forceBuf, includeEnergy);
    flushSorted<<<gN, TB, 0, stream>>>(n, P.padded, dSF, dSInt, forceBuf);
    if (pmeBeside)
        CKC(cudaStreamWaitEvent(stream, pmeDoneEvent, 0));
    else if (recip) {
        pmePos = dCPos;
        offset = executeReciprocal(includeEnergy, stream);
        pmePos = nullptr;
    }
    return offset;
}

// The per-step search (VROOMMNB_ALGO=fused, at 1.1 nm and above, and the fallback for > 64 LJ types): sort, chunks, PME
// beside, the fused pair kernel (pairKernel2) or the sub-chunk kernel, exceptions, force flush.
double CudaCalcVroommNonbondedForceKernel::enqueue(const void* params, cudaStream_t stream, const float4* posq, const int* atomIndex,
                                            unsigned long long* forceBuf, bool includeEnergy) {
    const Params& P = *(const Params*) params;
    const int nkeys = ncol * nzb;
    const int TB = 256, gN = (n + TB - 1) / TB, gC = (ncol + 1 + TB - 1) / TB;
    CKC(cudaMemsetAsync(dCount, 0, sizeof(int) * (nkeys + 1), stream));
    binAtoms<<<gN, TB, 0, stream>>>(P, posq, atomIndex, dCharge, dWrapped, dKey, dCount, dRank);
    size_t bytes = scanBytes;
    cub::DeviceScan::ExclusiveSum(dScan, bytes, dCount, dKeyStart, nkeys + 1, stream);
    scatterAtoms<<<gN, TB, 0, stream>>>(P, dKey, dWrapped, atomIndex, dType, dKeyStart, dRank, dSPos, dSType, dSInt,
                                        dInvSorted, dCount, 0);
    countChunks<<<gC, TB, 0, stream>>>(P, dKeyStart, dColChunks);
    bytes = scanBytes;
    cub::DeviceScan::ExclusiveSum(dScan, bytes, dColChunks, dColChunkStart, ncol + 1, stream);
    fillChunks<<<(maxChunks + TB - 1) / TB, TB, 0, stream>>>(P, dKeyStart, dColChunkStart, dChunk, dChunkCol, maxChunks);
    const int blocks = (maxChunks * split + WARPS - 1) / WARPS;
    const int* numChunks = dColChunkStart + ncol;
    if (includeEnergy)
        CKC(cudaMemsetAsync(dEnergy, 0, sizeof(double), stream));
    double offset = 0.0;
    if (recip && overlapPme && (!inCapture || overlapInGraph)) {
        CKC(cudaEventRecord(sortedEvent, stream));
        CKC(cudaStreamWaitEvent(pmeStream, sortedEvent, 0));
        offset = executeReciprocal(includeEnergy, pmeStream);
        CKC(cudaEventRecord(pmeDoneEvent, pmeStream));
    }
    if (subChunks) {   // writes OpenMM's force buffer directly
#define LAUNCH_SUB(E, L) pairKernelSub<E, L><<<blocks, 32 * WARPS, 0, stream>>>(P, dChunk, dChunkCol, numChunks, dKeyStart, dSPos, dSType, dSInt, dAB, forceBuf, dEnergy)
        if (includeEnergy) { if (longRange) LAUNCH_SUB(true, true); else LAUNCH_SUB(true, false); }
        else { if (longRange) LAUNCH_SUB(false, true); else LAUNCH_SUB(false, false); }
#undef LAUNCH_SUB
    }
    else {
        const size_t abSmem = sizeof(float2) * (size_t) P.nt * P.nt;
#define LAUNCH_2T(E, L, S, T) pairKernel2<E, L, S, false, T><<<blocks, 32 * WARPS, abSmem, stream>>>(P, dChunk, dChunkCol, numChunks, \
                                dKeyStart, dSPos, dSType, dSInt, dAB12, forceBuf, dSF, dEnergy, nullptr, nullptr, 0)
#define LAUNCH_2(E, L) do { if (P.fsw) { if (P.tri) LAUNCH_2T(E, L, 2, true); else LAUNCH_2T(E, L, 2, false); } \
                            else if (P.invSwW > 0.f) { if (P.tri) LAUNCH_2T(E, L, 1, true); else LAUNCH_2T(E, L, 1, false); } \
                            else { if (P.tri) LAUNCH_2T(E, L, 0, true); else LAUNCH_2T(E, L, 0, false); } } while (0)
        if (includeEnergy) { if (longRange) LAUNCH_2(true, true); else LAUNCH_2(true, false); }
        else { if (longRange) LAUNCH_2(false, true); else LAUNCH_2(false, false); }
#undef LAUNCH_2
#undef LAUNCH_2T
    }
    if (nEx) {
        if (includeEnergy) exceptionKernel<true><<<(nEx + 127) / 128, 128, 0, stream>>>(P, nEx, dExPairs, dExCP, dExLJ, dInvSorted, dSPos, posq, dSType, dSInt, dAB, forceBuf, dEnergy);
        else exceptionKernel<false><<<(nEx + 127) / 128, 128, 0, stream>>>(P, nEx, dExPairs, dExCP, dExLJ, dInvSorted, dSPos, posq, dSType, dSInt, dAB, forceBuf, dEnergy);
    }
    enqueueAlchemical(params, stream, posq, atomIndex, forceBuf, includeEnergy);
    if (!subChunks) flushSorted<<<gN, TB, 0, stream>>>(n, P.padded, dSF, dSInt, forceBuf);
    if (recip && overlapPme && (!inCapture || overlapInGraph))
        CKC(cudaStreamWaitEvent(stream, pmeDoneEvent, 0));
    else if (recip)
        offset = executeReciprocal(includeEnergy, stream);
    return offset;
}
