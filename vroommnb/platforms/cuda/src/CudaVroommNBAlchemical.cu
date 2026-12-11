// VroommNonbondedForce alchemical parts: soft-core LJ, intramolecular LJ (setSoftcore / setIntraLJ), the hybrid-topology
// soft-core (setHybridSoftcore) and the neighbour-list
// flag for interaction-group forces left in OpenMM. Kernels: kernels/alchemical.cuh.
#include "CudaVroommNBKernel.hpp"
#include "CudaContext.h"
#include "OpenMM.h"
#include "openmm/common/ContextSelector.h"
#include "kernels/common.cuh"
#include "kernels/alchemical.cuh"
#include <map>

// OpenMM gives an interaction-group CustomNonbondedForce a neighbour list only when the context's NonbondedUtilities
// uses a cutoff (CommonCalcCustomNonbondedForceKernel::execute), and rebuilds that list when NonbondedUtilities'
// rebuild flag is set (its sortBoxData sets it). Once the conversion has removed the NonbondedForce, nothing registers
// with NonbondedUtilities, so such forces (alchemical soft-core, intramolecular LJ) evaluate every group tile on every
// step. If they are the only other nonbonded forces, register an empty cutoff interaction (no kernel source and no
// OpenMM neighbour list, so nothing extra runs) and set the flag ourselves: before each evaluation, when an atom moved
// more than half the group lists' padding since their last rebuild, or after a reorder or box change. Exact by the same
// rule as stock. Side effect: OpenMM now also reorders atoms every 250 steps, as it does in stock systems.
void CudaCalcVroommNonbondedForceKernel::setupGroupLists(const OpenMM::System& system, const VroommNonbondedForce& force) {
    if (getenv("VROOMMNB_GROUP_LISTS") && atoi(getenv("VROOMMNB_GROUP_LISTS")) == 0) return;
    if (cu.getNumContexts() > 1) return;
    double minPad = 1e30;
    bool any = false;
    for (int f = 0; f < system.getNumForces(); f++) {
        const OpenMM::Force& F = system.getForce(f);
        if (&F == (const OpenMM::Force*) &force) continue;
        if (auto* cn = dynamic_cast<const OpenMM::CustomNonbondedForce*>(&F)) {
            if (cn->getNumInteractionGroups() == 0) return;   // registers with NonbondedUtilities itself
            if (cn->getNonbondedMethod() == OpenMM::CustomNonbondedForce::NoCutoff) continue;   // no list either way
            const double c = cn->getCutoffDistance();
            minPad = min(minPad, cu.getNonbondedUtilities().padCutoff(c) - c);
            any = true;
            continue;
        }
        // anything that might register with NonbondedUtilities (NonbondedForce, GB, AMOEBA, ...): leave it to OpenMM
        const bool known = dynamic_cast<const OpenMM::HarmonicBondForce*>(&F) || dynamic_cast<const OpenMM::HarmonicAngleForce*>(&F) ||
            dynamic_cast<const OpenMM::PeriodicTorsionForce*>(&F) || dynamic_cast<const OpenMM::RBTorsionForce*>(&F) ||
            dynamic_cast<const OpenMM::CMAPTorsionForce*>(&F) || dynamic_cast<const OpenMM::CustomBondForce*>(&F) ||
            dynamic_cast<const OpenMM::CustomAngleForce*>(&F) || dynamic_cast<const OpenMM::CustomTorsionForce*>(&F) ||
            dynamic_cast<const OpenMM::CustomCompoundBondForce*>(&F) || dynamic_cast<const OpenMM::CustomCentroidBondForce*>(&F) ||
            dynamic_cast<const OpenMM::CustomExternalForce*>(&F) || dynamic_cast<const OpenMM::CMMotionRemover*>(&F) ||
            dynamic_cast<const OpenMM::MonteCarloBarostat*>(&F) || dynamic_cast<const OpenMM::MonteCarloAnisotropicBarostat*>(&F) ||
            dynamic_cast<const OpenMM::MonteCarloMembraneBarostat*>(&F) || dynamic_cast<const OpenMM::MonteCarloFlexibleBarostat*>(&F) ||
            dynamic_cast<const VroommNonbondedForce*>(&F);
        if (!known) return;
    }
    if (!any || minPad <= 0) return;
    cu.getNonbondedUtilities().addInteraction(true, true, false, cutoff, vector<vector<int> >(), "", force.getForceGroup(), false, false);
    groupHalfPad2 = (float) (0.25 * minPad * minPad);
    dGroupRef = devAlloc<float4>(cu.getPaddedNumAtoms());
    groupLists = true;
    cu.addPreComputation(new GroupListFlag(*this));
    cu.addReorderListener(new ReorderFlag(&groupForceRebuild));
}

void CudaCalcVroommNonbondedForceKernel::updateGroupListFlag() {
    OpenMM::ContextSelector selector(cu);
    cudaStream_t stream = (cudaStream_t) cu.getCurrentStream();
    int* flag = (int*) cu.getNonbondedUtilities().getRebuildNeighborList().getDevicePointer();
    const float4* posq = (const float4*) cu.getPosq().getDevicePointer();
    OpenMM::Vec3 va, vb, vc;
    cu.getPeriodicBoxVectors(va, vb, vc);
    const double b9[9] = {va[0], va[1], va[2], vb[0], vb[1], vb[2], vc[0], vc[1], vc[2]};
    if (memcmp(b9, groupBox, sizeof(b9)) != 0) { memcpy(groupBox, b9, sizeof(b9)); groupForceRebuild = true; }
    const int na = cu.getNumAtoms(), blocks = (na + 255) / 256;
    CKC(cudaMemsetAsync(flag, 0, sizeof(int), stream));
    if (groupForceRebuild) {
        if (cuMemsetD32Async((CUdeviceptr) flag, 1u, 1, (CUstream) stream) != CUDA_SUCCESS)
            throw OpenMM::OpenMMException("VroommNonbondedForce: cuMemsetD32Async failed");
        groupForceRebuild = false;
    }
    else groupListCheck<<<blocks, 256, 0, stream>>>(na, posq, dGroupRef, groupHalfPad2, flag);
    groupListRefresh<<<blocks, 256, 0, stream>>>(na, posq, dGroupRef, flag);
}

void CudaCalcVroommNonbondedForceKernel::initAlchemical(const VroommNonbondedForce& force) {
    alchSoft = force.usesSoftcore(); alchIntra = force.usesIntraLJ(); alchHyb = force.usesHybridSoftcore();
    if (!alchSoft && !alchIntra && !alchHyb) return;
    const vector<int>& S = force.getAlchemicalGroup();
    nS = (int) S.size();
    if (nS == 0 || nS > MAX_ALCH)
        throw OpenMM::OpenMMException("VroommNonbondedForce: the alchemical group must have 1 to " + to_string(MAX_ALCH) + " particles");
    // indices are checked here, not when added: particles may be added after the groups and exclusions
    auto checkIndex = [&](int i, const char* what) {
        if (i < 0 || i >= n)
            throw OpenMM::OpenMMException(string("VroommNonbondedForce: ") + what + " has a particle index out of range (" + to_string(i)
                                          + "; " + to_string(n) + " particles)");
    };
    vector<int> slotOf(n, -1);
    for (int s = 0; s < nS; s++) { checkIndex(S[s], "the alchemical group"); slotOf[S[s]] = s; }
    dSlotOf = devAlloc<int>(n); dAPos = devAlloc<float4>(nS); dAInt = devAlloc<int>(nS); dSoftLam = devAlloc<float>(4);
    CKC(cudaMemcpy(dSlotOf, slotOf.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
    auto swInv = [&](double rs) { return cutoff > rs ? (float) (1.0 / (cutoff - rs)) : 0.f; };
    if (alchSoft) {
        ntS = force.getSoftcoreNumTypes();
        const vector<int>& t = force.getSoftcoreTypes();
        if ((int) t.size() != n) throw OpenMM::OpenMMException("VroommNonbondedForce: the soft-core types must have one entry per particle");
        vector<unsigned char> inT(n, 0), exFlag(n, 0);
        for (int j : force.getSoftcoreEnvironment()) { checkIndex(j, "the soft-core environment"); inT[j] = 1; }
        vector<float2> tab(ntS * ntS);
        for (int k = 0; k < ntS * ntS; k++) {
            const double s6 = force.getSoftcoreSigma6()[k], eps = force.getSoftcoreEpsilon()[k];
            tab[k] = eps > 0 && s6 > 0 ? make_float2((float) (1.0 / s6), (float) (4 * eps)) : make_float2(0.f, 0.f);
        }
        vector<int> aType(nS);
        for (int s = 0; s < nS; s++) aType[s] = t[S[s]];
        vector<int2> ex;
        for (auto& pr : force.getSoftcoreExclusions()) {   // only (S, T) pairs matter
            int a = pr.first, j = pr.second;
            checkIndex(a, "a soft-core exclusion"); checkIndex(j, "a soft-core exclusion");
            if (slotOf[a] < 0) swap(a, j);
            if (slotOf[a] < 0 || !inT[j]) continue;
            ex.push_back(make_int2(j, slotOf[a])); exFlag[j] = 1;
        }
        nSoftEx = (int) ex.size();
        dInT = devAlloc<unsigned char>(n); dExFlag = devAlloc<unsigned char>(n); dSoftType = devAlloc<int>(n);
        dAU = devAlloc<float4>(nS); dCentre = devAlloc<float4>(1); dAlchCtl = devAlloc<int>(2);
        dLPos = devAlloc<float4>(n); dLInfo = devAlloc<int4>(n);
        dSoftTab = devAlloc<float2>(tab.size()); dAType = devAlloc<int>(nS); dSoftEx = devAlloc<int2>(nSoftEx);
        CKC(cudaMemcpy(dInT, inT.data(), n, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dExFlag, exFlag.data(), n, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dSoftType, t.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dSoftTab, tab.data(), sizeof(float2) * tab.size(), cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dAType, aType.data(), sizeof(int) * nS, cudaMemcpyHostToDevice));
        if (nSoftEx) CKC(cudaMemcpy(dSoftEx, ex.data(), sizeof(int2) * nSoftEx, cudaMemcpyHostToDevice));
        softRs = (float) force.getSoftcoreSwitchingDistance(); softInvSwW = swInv(force.getSoftcoreSwitchingDistance());
        double lam = 1, alph = force.getSoftcoreAlpha();
        for (int p = 0; p < force.getNumGlobalParameters(); p++) {
            if (force.getGlobalParameterName(p) == force.getSoftcoreLambdaParameter()) lam = force.getGlobalParameterDefaultValue(p);
            if (force.getGlobalParameterName(p) == force.getSoftcoreAlphaParameter()) alph = force.getGlobalParameterDefaultValue(p);
        }
        setSoftcoreValues(lam, alph);
    }
    if (alchHyb) {
        // types, environment flags and (S, T) exclusions as for setSoftcore; (S, S) exclusions as a mask over slot pairs
        ntS = force.getHybridNumTypes();
        hybGapsys = force.getHybridForm() == VroommNonbondedForce::HybridGapsys;
        if ((size_t) nS * sizeof(float4) + sizeof(float) * (size_t) ((3 * nS + 3) & ~3) + sizeof(float4) * (size_t) ntS > SHARED_MEM_LIMIT)
            throw OpenMM::OpenMMException("VroommNonbondedForce: too many hybrid soft-core types for the group size");
        const vector<int>& t = force.getHybridTypes();
        vector<unsigned char> inT(n, 0), exFlag(n, 0);
        for (int j : force.getSoftcoreEnvironment()) { checkIndex(j, "the hybrid soft-core environment"); inT[j] = 1; }
        vector<float4> tab(ntS);
        for (int k = 0; k < ntS; k++)
            tab[k] = make_float4((float) force.getHybridSigmaA()[k], (float) sqrt(force.getHybridEpsilonA()[k]),
                                 (float) force.getHybridSigmaB()[k], (float) sqrt(force.getHybridEpsilonB()[k]));
        vector<int> aType(nS);
        for (int s = 0; s < nS; s++) aType[s] = t[S[s]];
        vector<int2> ex;
        vector<unsigned char> excl((size_t) nS * nS, 0);
        for (auto& pr : force.getHybridExclusions()) {
            int a = pr.first, j = pr.second;
            checkIndex(a, "a hybrid soft-core exclusion"); checkIndex(j, "a hybrid soft-core exclusion");
            if (slotOf[a] >= 0 && slotOf[j] >= 0) { excl[(size_t) slotOf[a] * nS + slotOf[j]] = excl[(size_t) slotOf[j] * nS + slotOf[a]] = 1; continue; }
            if (slotOf[a] < 0) swap(a, j);
            if (slotOf[a] < 0 || !inT[j]) continue;
            ex.push_back(make_int2(j, slotOf[a])); exFlag[j] = 1;
        }
        nSoftEx = (int) ex.size();
        dInT = devAlloc<unsigned char>(n); dExFlag = devAlloc<unsigned char>(n); dSoftType = devAlloc<int>(n);
        dAU = devAlloc<float4>(nS); dCentre = devAlloc<float4>(1); dAlchCtl = devAlloc<int>(2);
        dLPos = devAlloc<float4>(n); dLInfo = devAlloc<int4>(n);
        dHybTab = devAlloc<float4>(ntS); dHybFlags = devAlloc<int>(ntS); dAType = devAlloc<int>(nS); dSoftEx = devAlloc<int2>(nSoftEx);
        dIntraExcl = devAlloc<unsigned char>(excl.size());
        CKC(cudaMemcpy(dInT, inT.data(), n, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dExFlag, exFlag.data(), n, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dSoftType, t.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dHybTab, tab.data(), sizeof(float4) * ntS, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dHybFlags, force.getHybridFlags().data(), sizeof(int) * ntS, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dAType, aType.data(), sizeof(int) * nS, cudaMemcpyHostToDevice));
        if (nSoftEx) CKC(cudaMemcpy(dSoftEx, ex.data(), sizeof(int2) * nSoftEx, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dIntraExcl, excl.data(), excl.size(), cudaMemcpyHostToDevice));
        softRs = (float) force.getHybridSwitchingDistance(); softInvSwW = swInv(force.getHybridSwitchingDistance());
        double lam[3] = {0, 0, 0}, alph = force.getHybridAlpha();
        for (int p = 0; p < force.getNumGlobalParameters(); p++) {
            for (int k = 0; k < 3; k++)
                if (force.getGlobalParameterName(p) == force.getHybridLambdaParameter(k)) lam[k] = force.getGlobalParameterDefaultValue(p);
            if (force.getGlobalParameterName(p) == force.getHybridAlphaParameter()) alph = force.getGlobalParameterDefaultValue(p);
        }
        setHybridValues(lam[0], lam[1], lam[2], alph);
    }
    if (alchIntra) {
        ntI = force.getIntraNumTypes();
        if ((int) force.getIntraTypes().size() != n)
            throw OpenMM::OpenMMException("VroommNonbondedForce: the intramolecular LJ types must have one entry per particle");
        vector<int> iType(nS);
        for (int s = 0; s < nS; s++) iType[s] = force.getIntraTypes()[S[s]];
        vector<float2> ab(ntI * ntI);
        for (int k = 0; k < ntI * ntI; k++) ab[k] = make_float2((float) force.getIntraA()[k], (float) force.getIntraB()[k]);
        vector<unsigned char> excl((size_t) nS * nS, 0);
        for (auto& pr : force.getIntraExclusions()) {
            checkIndex(pr.first, "an intramolecular exclusion"); checkIndex(pr.second, "an intramolecular exclusion");
            const int a = slotOf[pr.first], b = slotOf[pr.second];
            if (a < 0 || b < 0) continue;
            excl[(size_t) a * nS + b] = excl[(size_t) b * nS + a] = 1;
        }
        dIntraType = devAlloc<int>(nS); dIntraAB = devAlloc<float2>(ab.size()); dIntraExcl = devAlloc<unsigned char>(excl.size());
        CKC(cudaMemcpy(dIntraType, iType.data(), sizeof(int) * nS, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dIntraAB, ab.data(), sizeof(float2) * ab.size(), cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dIntraExcl, excl.data(), excl.size(), cudaMemcpyHostToDevice));
        intraRs = (float) force.getIntraSwitchingDistance(); intraInvSwW = swInv(force.getIntraSwitchingDistance());
    }
}

void CudaCalcVroommNonbondedForceKernel::setSoftcoreValues(double lambda, double alpha) {
    if (!alchSoft) return;
    OpenMM::ContextSelector selector(cu);
    // a one-thread kernel with the values by value: ordered before the next evaluation, no synchronous upload
    setFloat4<<<1, 1, 0, (cudaStream_t) cu.getCurrentStream()>>>(dSoftLam, make_float4((float) lambda, (float) alpha, 0.f, 0.f));
    CKC(cudaGetLastError());
}

bool CudaCalcVroommNonbondedForceKernel::setChargeOffsetTables(const VroommNonbondedForce& force) {
    if (force.getNumGlobalParameters() > MAX_OFFSET_PARAMS) return false;
    OpenMM::ContextSelector selector(cu);
    map<int, vector<pair<int, double>>> byAtom, byExc;
    for (int k = 0; k < force.getNumParticleParameterOffsets(); k++) {
        int p, i; double sc; force.getParticleParameterOffset(k, p, i, sc);
        byAtom[i].emplace_back(p, sc);
    }
    for (int k = 0; k < force.getNumExceptionParameterOffsets(); k++) {
        int p, e; double sc; force.getExceptionParameterOffset(k, p, e, sc);
        byExc[e].emplace_back(p, sc);
    }
    vector<int> index;
    offStart.assign(1, 0); offParam.clear(); offScale.clear(); offBase.clear();
    restSumQ = restSumQ2 = 0;
    for (int i = 0; i < force.getNumParticles(); i++) {
        double q; int t; force.getParticleParameters(i, q, t);
        if (!byAtom.count(i)) { restSumQ += q; restSumQ2 += q * q; }
    }
    auto add = [&](int idx, double base, const vector<pair<int, double>>& offs) {
        index.push_back(idx); offBase.push_back(base);
        for (auto& o : offs) { offParam.push_back(o.first); offScale.push_back(o.second); }
        offStart.push_back((int) offParam.size());
    };
    for (auto& a : byAtom) { double q; int t; force.getParticleParameters(a.first, q, t); add(a.first, q, a.second); }
    for (auto& e : byExc) add(e.first, force.getExceptionChargeProd(e.first), e.second);
    nOffA = (int) byAtom.size(); nOffE = (int) byExc.size();
    for (void* p : {(void*) dOffIndex, (void*) dOffStart, (void*) dOffParam, (void*) dOffScale, (void*) dOffBase}) if (p) cudaFree(p);
    const int nTot = nOffA + nOffE;
    dOffIndex = devAlloc<int>(nTot); dOffStart = devAlloc<int>(nTot + 1); dOffParam = devAlloc<int>(offParam.size());
    dOffScale = devAlloc<double>(offScale.size()); dOffBase = devAlloc<double>(nTot);
    if (nTot) {
        CKC(cudaMemcpy(dOffIndex, index.data(), sizeof(int) * nTot, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dOffStart, offStart.data(), sizeof(int) * (nTot + 1), cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dOffBase, offBase.data(), sizeof(double) * nTot, cudaMemcpyHostToDevice));
    }
    if (!offParam.empty()) {
        CKC(cudaMemcpy(dOffParam, offParam.data(), sizeof(int) * offParam.size(), cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dOffScale, offScale.data(), sizeof(double) * offScale.size(), cudaMemcpyHostToDevice));
    }
    return true;
}

void CudaCalcVroommNonbondedForceKernel::setChargeParameterValues(const vector<double>& values) {
    OpenMM::ContextSelector selector(cu);
    OffsetValues v{};
    for (size_t p = 0; p < values.size() && p < (size_t) MAX_OFFSET_PARAMS; p++) v.v[p] = values[p];
    // the totals the self / background energies need, from the same sums the device computes
    sumQ = restSumQ; sumQ2 = restSumQ2;
    for (int t = 0; t < nOffA; t++) {
        double q = offBase[t];
        for (int k = offStart[t]; k < offStart[t + 1]; k++) q += offScale[k] * v.v[offParam[k]];
        sumQ += q; sumQ2 += q * q;
    }
    if (recip && recipBox[0] > 0) {
        const double V = recipBox[0] * recipBox[4] * recipBox[8];
        energyOffset = -0.5 * ONE_4PI_EPS0 * sumQ2 * u0 - ONE_4PI_EPS0 * sumQ * sumQ * M_PI * cutoff * cutoff * m2 / V;
    }
    const int nTot = nOffA + nOffE;
    if (nTot == 0) return;
    applyChargeOffsets<<<(nTot + 127) / 128, 128, 0, (cudaStream_t) cu.getCurrentStream()>>>(nOffA, nOffE, dOffIndex, dOffStart, dOffParam,
                                                                                          dOffScale, dOffBase, v, dCharge, dExCP);
    CKC(cudaGetLastError());
}

void CudaCalcVroommNonbondedForceKernel::setHybridValues(double lambdaCore, double lambdaInsert, double lambdaDelete, double alpha) {
    if (!alchHyb) return;
    OpenMM::ContextSelector selector(cu);
    setFloat4<<<1, 1, 0, (cudaStream_t) cu.getCurrentStream()>>>(dSoftLam, make_float4((float) lambdaCore, (float) lambdaInsert,
                                                                                      (float) lambdaDelete, (float) alpha));
    CKC(cudaGetLastError());
}

void CudaCalcVroommNonbondedForceKernel::enqueueAlchemical(const void* params, cudaStream_t stream, const float4* posq, const int* atomIndex,
                                                    unsigned long long* forceBuf, bool includeEnergy) {
    if (!alchSoft && !alchIntra && !alchHyb) return;
    const Params& P = *(const Params*) params;
    SoftParams S{};
    S.n = n; S.padded = P.padded; S.nS = nS; S.ntS = ntS; S.ntI = ntI; S.nSoftEx = nSoftEx;
    for (int d = 0; d < 3; d++) S.L[d] = P.L[d];
    S.bx = P.bx; S.cx = P.cx; S.cy = P.cy; S.rc2 = P.rc2; S.rc = sqrtf(P.rc2);
    S.rs = softRs; S.invSwW = softInvSwW; S.irs = intraRs; S.iinvSwW = intraInvSwW;
    S.halfMin = 0.5f * fminf(P.L[0], fminf(P.L[1], P.L[2]));
    const int gN = (n + 255) / 256;
    alchGather<<<gN, 256, 0, stream>>>(n, posq, atomIndex, dSlotOf, dAPos, dAInt);
    if (alchSoft) {
        alchCenter<<<1, 256, 0, stream>>>(S, dAPos, dAType, dAU, dCentre, dAlchCtl);
        alchCompact<<<gN, 256, 0, stream>>>(S, posq, atomIndex, dInT, dExFlag, dSoftType, dCentre, dAlchCtl, dLPos, dLInfo);
        // shared: the group, its forces, and the soft-core table when it fits (SHARED_MEM_LIMIT, no opt-in)
        size_t smem = (size_t) nS * sizeof(float4) + sizeof(float) * (size_t) ((3 * nS + 3) & ~3);
        const size_t tabBytes = sizeof(float2) * (size_t) ntS * ntS;
        S.tabShared = smem + tabBytes <= SHARED_MEM_LIMIT ? 1 : 0;
        if (S.tabShared) smem += tabBytes;
        const int nChunks = (nS + 31) / 32, blocks = (int) (((size_t) (n + 31) / 32 * nChunks + 7) / 8);
        if (includeEnergy) softcoreKernel<true><<<blocks, 256, smem, stream>>>(S, dSoftTab, dAU, dAInt, dLPos, dLInfo, dAlchCtl, dSoftEx, dSoftLam, forceBuf, dEnergy);
        else softcoreKernel<false><<<blocks, 256, smem, stream>>>(S, dSoftTab, dAU, dAInt, dLPos, dLInfo, dAlchCtl, dSoftEx, dSoftLam, forceBuf, dEnergy);
    }
    if (alchHyb) {
        alchCenter<<<1, 256, 0, stream>>>(S, dAPos, dAType, dAU, dCentre, dAlchCtl);
        alchCompact<<<gN, 256, 0, stream>>>(S, posq, atomIndex, dInT, dExFlag, dSoftType, dCentre, dAlchCtl, dLPos, dLInfo);
        const size_t smem = (size_t) nS * sizeof(float4) + sizeof(float) * (size_t) ((3 * nS + 3) & ~3) + sizeof(float4) * (size_t) ntS;
        const int nChunks = (nS + 31) / 32, blocks = (int) (((size_t) (n + 31) / 32 * nChunks + 7) / 8);
        const int gp = (nS * nS + 255) / 256;
        if (hybGapsys) {
            if (includeEnergy) hybridKernel<true, true><<<blocks, 256, smem, stream>>>(S, dHybTab, dHybFlags, dAU, dAInt, dLPos, dLInfo, dAlchCtl, dSoftEx, dSoftLam, forceBuf, dEnergy);
            else hybridKernel<false, true><<<blocks, 256, smem, stream>>>(S, dHybTab, dHybFlags, dAU, dAInt, dLPos, dLInfo, dAlchCtl, dSoftEx, dSoftLam, forceBuf, dEnergy);
            if (includeEnergy) hybridIntraKernel<true, true><<<gp, 256, 0, stream>>>(S, dAPos, dAInt, dAType, dHybTab, dHybFlags, dIntraExcl, dSoftLam, forceBuf, dEnergy);
            else hybridIntraKernel<false, true><<<gp, 256, 0, stream>>>(S, dAPos, dAInt, dAType, dHybTab, dHybFlags, dIntraExcl, dSoftLam, forceBuf, dEnergy);
        }
        else {
            if (includeEnergy) hybridKernel<true, false><<<blocks, 256, smem, stream>>>(S, dHybTab, dHybFlags, dAU, dAInt, dLPos, dLInfo, dAlchCtl, dSoftEx, dSoftLam, forceBuf, dEnergy);
            else hybridKernel<false, false><<<blocks, 256, smem, stream>>>(S, dHybTab, dHybFlags, dAU, dAInt, dLPos, dLInfo, dAlchCtl, dSoftEx, dSoftLam, forceBuf, dEnergy);
            if (includeEnergy) hybridIntraKernel<true, false><<<gp, 256, 0, stream>>>(S, dAPos, dAInt, dAType, dHybTab, dHybFlags, dIntraExcl, dSoftLam, forceBuf, dEnergy);
            else hybridIntraKernel<false, false><<<gp, 256, 0, stream>>>(S, dAPos, dAInt, dAType, dHybTab, dHybFlags, dIntraExcl, dSoftLam, forceBuf, dEnergy);
        }
    }
    if (alchIntra) {
        const int gp = (nS * nS + 255) / 256;
        if (includeEnergy) intraKernel<true><<<gp, 256, 0, stream>>>(S, dAPos, dAInt, dIntraType, dIntraAB, dIntraExcl, forceBuf, dEnergy);
        else intraKernel<false><<<gp, 256, 0, stream>>>(S, dAPos, dAInt, dIntraType, dIntraAB, dIntraExcl, forceBuf, dEnergy);
    }
}

