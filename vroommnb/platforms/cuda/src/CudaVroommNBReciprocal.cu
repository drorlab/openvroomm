// VroommNonbondedForce reciprocal space (setReciprocalSpace): setup, the influence function and the per-evaluation mesh
// sequence (spread, FFT, convolve, inverse FFT, gather). Kernels: kernels/mesh.cuh.
#include "CudaVroommNBKernel.hpp"
#include <climits>
#include "CudaContext.h"
#include "kernels/common.cuh"
#include "kernels/mesh.cuh"

// Reciprocal space (setReciprocalSpace): grid buffers, mesh-kernel shared-memory limits, cuFFT plans, the PME stream.
void CudaCalcVroommNonbondedForceKernel::initReciprocal(const VroommNonbondedForce& force) {
    force.getReciprocalGrid(gx, gy, gz, order);
    // gridCoords clamps fractional positions to [-2n + 8, 3n - 8] (a guard against non-finite positions); that range holds
    // every real position of a reduced box only from 11 points per side on (a box this small is refused anyway)
    if (min(gx, min(gy, gz)) < 11)
        throw OpenMM::OpenMMException("VroommNonbondedForce: the CUDA mesh needs at least 11 points per side");
    if ((size_t) gx * gy * gz > (size_t) INT_MAX)
        throw OpenMM::OpenMMException("VroommNonbondedForce: mesh too large");
    influence = force.getReciprocalInfluence();
    if (const char* e = getenv("VROOMMNB_PME_SLAB")) slabWidth = atof(e);
    if (const char* e = getenv("VROOMMNB_MESH_V")) meshVariant = atoi(e);
    if (const char* e = getenv("VROOMMNB_MESH_TBS")) meshTBS = atoi(e);
    if (const char* e = getenv("VROOMMNB_MESH_AUTOSLAB")) meshAutoSlab = atoi(e) != 0;
    if (const char* e = getenv("VROOMMNB_MESH_CG")) meshCG = min(2, max(1, atoi(e)));
    if (const char* e = getenv("VROOMMNB_MESH_TBG")) meshTBG = atoi(e);
    // tuning overrides: whole warps only (the tile loops stride by warps), and a positive slab width
    for (int* tb : {&meshTBS, &meshTBG})
        if (*tb < 32 || *tb > 1024 || *tb % 32 != 0)
            throw OpenMM::OpenMMException("VroommNonbondedForce: VROOMMNB_MESH_TBS / VROOMMNB_MESH_TBG must be a multiple of 32 in [32, 1024]");
    if (!(slabWidth > 0))
        throw OpenMM::OpenMMException("VroommNonbondedForce: VROOMMNB_PME_SLAB must be positive");
    dk = force.getReciprocalDk();
    tableH = force.getReciprocalH();
    sumQ = sumQ2 = 0;
    for (int i = 0; i < n; i++) { double c; int t; force.getParticleParameters(i, c, t); sumQ += c; sumQ2 += c * c; }
    const int nzh = gz / 2 + 1;
    dGrid = devAlloc<float>((size_t) gx * gy * gz);
    dGridC = devAlloc<cufftComplex>((size_t) gx * gy * nzh);
    dPref = devAlloc<float>((size_t) gx * gy * nzh);
    // allow PME tiles up to the device's opt-in shared-memory limit, minus each kernel's static
    // shared memory (the tile bounds)
    int dev, optin = SHARED_MEM_LIMIT;
    CKC(cudaGetDevice(&dev));
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    maxTileBytes = optin;
    const void* tileKernels[6] = {(const void*) spreadCharges<4>, (const void*) spreadCharges<5>, (const void*) spreadCharges<6>,
                                  (const void*) gatherForces<4>, (const void*) gatherForces<5>, (const void*) gatherForces<6>};
    for (const void* kfn : tileKernels) {
        cudaFuncAttributes attr;
        CKC(cudaFuncGetAttributes(&attr, kfn));
        maxTileBytes = min(maxTileBytes, optin - (int) attr.sharedSizeBytes);
    }
    for (const void* kfn : tileKernels)
        CKC(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, maxTileBytes));
    CKF(cufftPlan3d(&planR2C, gx, gy, gz, CUFFT_R2C));
    CKF(cufftPlan3d(&planC2R, gx, gy, gz, CUFFT_C2R));
    plansMade = true;
    // VROOMMNB_PME_OVERLAP: 0 = mesh on the main stream; 1 (default) = beside the pair kernel, also inside CUDA graphs;
    // 2 = beside it only in eager launches (see overlapInGraph in CudaVroommNBKernel.hpp: for many processes time-sliced on one GPU)
    if (const char* e = getenv("VROOMMNB_PME_OVERLAP")) { overlapPme = atoi(e) != 0; overlapInGraph = atoi(e) == 1; }
    if (overlapPme) {   // reciprocal space runs beside the pair kernel
        int lo, hi;
        CKC(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CKC(cudaStreamCreateWithPriority(&pmeStream, cudaStreamNonBlocking, hi));
        CKC(cudaEventCreateWithFlags(&sortedEvent, cudaEventDisableTiming));
        CKC(cudaEventCreateWithFlags(&pmeDoneEvent, cudaEventDisableTiming));
    }
}

// Influence function G(k) = ONE_4PI_EPS0/(2V) * 4 pi/k^2 * H(k) / (Dx Dy Dz) on the half spectrum,
// D = |b(m)|^2 (influence 0) or the position-averaged stencil power (1), plus the constant self and
// neutralizing-background energies.
void CudaCalcVroommNonbondedForceKernel::setupReciprocal(const double box[9]) {
    for (int d = 0; d < 9; d++) recipBox[d] = box[d];
    auto moduli = [&](int ng) { return influence == 1 ? bsplinePower(ng, order) : bsplineModuli(ng, order); };
    if (dModX == nullptr) {   // the moduli depend only on the grid and the order: once
        const vector<double> mx = moduli(gx), my = moduli(gy), mz = moduli(gz);
        dModX = devAlloc<double>(gx); dModY = devAlloc<double>(gy); dModZ = devAlloc<double>(gz); dTableH = devAlloc<double>(tableH.size());
        CKC(cudaMemcpy(dModX, mx.data(), sizeof(double) * gx, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dModY, my.data(), sizeof(double) * gy, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dModZ, mz.data(), sizeof(double) * gz, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dTableH, tableH.data(), sizeof(double) * tableH.size(), cudaMemcpyHostToDevice));
    }
    InfluenceArgs A{};
    inverseBox(box, A.R);
    A.V = box[0] * box[4] * box[8]; A.dk = dk; A.kTable = dk * (tableH.size() - 1);
    A.gx = gx; A.gy = gy; A.gz = gz; A.nzh = gz / 2 + 1; A.nH = (int) tableH.size();
    const int total = gx * gy * A.nzh;
    // on OpenMM's stream, before this evaluation forks: ordered after the previous step's convolve
    buildInfluence<<<(total + 255) / 256, 256, 0, (cudaStream_t) cu.getCurrentStream()>>>(A, dModX, dModY, dModZ, dTableH, dPref);
    CKC(cudaGetLastError());
    energyOffset = -0.5 * ONE_4PI_EPS0 * sumQ2 * u0 - ONE_4PI_EPS0 * sumQ * sumQ * M_PI * cutoff * cutoff * m2 / A.V;
}

double CudaCalcVroommNonbondedForceKernel::executeReciprocal(bool includeEnergy, cudaStream_t stream) {
    unsigned long long* forceBuf = (unsigned long long*) cu.getLongForceBuffer().getDevicePointer();
    PmeParams Q{};
    Q.n = n; Q.padded = cu.getPaddedNumAtoms(); Q.gx = gx; Q.gy = gy; Q.gz = gz;
    double R[6];
    inverseBox(recipBox, R);
    for (int d = 0; d < 6; d++) Q.R[d] = (float) R[d];
    const int TBS = meshTBS, TBG = meshTBG, nzh = gz / 2 + 1, total = gx * gy * nzh;
    PmeTile T{};
    T.nzb = nzb;
    T.variant = meshVariant;
    T.cg = meshCG; T.ncx = ncx; T.ncy = ncy; T.ngx = (ncx + meshCG - 1) / meshCG;
    const int ngy = (ncy + meshCG - 1) / meshCG;
    const double ax = recipBox[0], bxv = recipBox[3], by = recipBox[4], cxv = recipBox[6], cy = recipBox[7], cz = recipBox[8];
    const double slack = tl2Algo ? listSkin : 0.0;   // tl2: atoms drift up to ~skin/2 from their frozen cells between rebuilds
    const double hx = meshCG * ax / ncx + slack, hy = meshCG * by / ncy + slack, dzb = cz / nzb;
    T.slabBins = max(1, (int) round(slabWidth / dzb)); T.nslab = (nzb + T.slabBins - 1) / T.slabBins;
    // a tile's atoms: x within hx, y within hy, z within the slab -> fractional extents
    // ds3 = slab/cz, ds2 = (hy + |cy| ds3)/by, ds1 = (hx + |bx| ds2 + |cx| ds3)/ax; + ORDER-1 + rounding
    // tilted boxes widen the tiles: a slab of height dz shifts the footprint by |cx| dz/cz and |cy| dz/cz in x and y.
    // VROOMMNB_MESH_AUTOSLAB (default on): pick the slab (at most slabWidth) with the fewest footprint points per
    // z bin, i.e. per atom, plus a fixed per-tile cost; in rectangular boxes that is always the widest slab.
    auto tilePoints = [&](int bins) {
        const double ds3 = (bins * dzb + slack) / cz, ds2 = (hy + fabs(cy) * ds3) / by, ds1 = (hx + fabs(bxv) * ds2 + fabs(cxv) * ds3) / ax;
        return (long long) ((int) ceil(ds1 * gx) + order + 1) * ((int) ceil(ds2 * gy) + order + 1) * ((int) ceil(ds3 * gz) + order + 1);
    };
    if (meshAutoSlab && (bxv != 0 || cxv != 0 || cy != 0)) {
        int best = T.slabBins;
        double bestCost = 1e300;
        for (int b = T.slabBins; b >= 1; b--) {
            const long long pts = tilePoints(b);
            if (pts * (long long) sizeof(float) > maxTileBytes) continue;
            const double cost = (pts + 512.0) / b;   // 512: per-tile overhead (bounds pass, launch, tables) in points
            if (cost < bestCost) { bestCost = cost; best = b; }
        }
        T.slabBins = best;
    }
    // otherwise halve the slab until a tile fits in shared memory; tiles that still exceed it (very tilted boxes)
    // take the global-memory path in the kernels
    for (;;) {
        T.nslab = (nzb + T.slabBins - 1) / T.slabBins;
        const double ds3 = (T.slabBins * dzb + slack) / cz, ds2 = (hy + fabs(cy) * ds3) / by, ds1 = (hx + fabs(bxv) * ds2 + fabs(cxv) * ds3) / ax;
        T.maxSize = ((int) ceil(ds1 * gx) + order + 1) * ((int) ceil(ds2 * gy) + order + 1) * ((int) ceil(ds3 * gz) + order + 1);
        if (T.maxSize * (int) sizeof(float) <= maxTileBytes || T.slabBins == 1) break;
        T.slabBins = max(1, T.slabBins / 2);
    }
    T.maxSize = min(T.maxSize, maxTileBytes / (int) sizeof(float));
    const int tiles = T.ngx * ngy * T.nslab;
    const size_t smem = sizeof(float) * T.maxSize;
    CKC(cudaMemsetAsync(dGrid, 0, sizeof(float) * (size_t) gx * gy * gz, stream));
    const float4* tpos = pmePos ? pmePos : dSPos;
    if (order == 4) spreadCharges<4><<<tiles, TBS, smem, stream>>>(Q, T, dKeyStart, tpos, dGrid, dTileBox);
    else if (order == 5) spreadCharges<5><<<tiles, TBS, smem, stream>>>(Q, T, dKeyStart, tpos, dGrid, dTileBox);
    else spreadCharges<6><<<tiles, TBS, smem, stream>>>(Q, T, dKeyStart, tpos, dGrid, dTileBox);
    CKF(cufftSetStream(planR2C, stream)); CKF(cufftSetStream(planC2R, stream));
    CKF(cufftExecR2C(planR2C, dGrid, dGridC));
    if (includeEnergy) convolve<true><<<(total + 255) / 256, 256, 0, stream>>>(total, nzh, gz, dPref, dGridC, dEnergy);
    else convolve<false><<<(total + 255) / 256, 256, 0, stream>>>(total, nzh, gz, dPref, dGridC, dEnergy);
    CKF(cufftExecC2R(planC2R, dGridC, dGrid));
    if (order == 4) gatherForces<4><<<tiles, TBG, smem, stream>>>(Q, T, dKeyStart, tpos, dSInt, dGrid, forceBuf, dTileBox);
    else if (order == 5) gatherForces<5><<<tiles, TBG, smem, stream>>>(Q, T, dKeyStart, tpos, dSInt, dGrid, forceBuf, dTileBox);
    else gatherForces<6><<<tiles, TBG, smem, stream>>>(Q, T, dKeyStart, tpos, dSInt, dGrid, forceBuf, dTileBox);
    return includeEnergy ? energyOffset : 0.0;
}

