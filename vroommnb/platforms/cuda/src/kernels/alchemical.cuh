// Alchemical kernels: soft-core LJ between the alchemical group and its environment (alchGather, alchCenter,
// alchCompact, softcoreKernel), the group's intramolecular LJ (intraKernel), the hybrid-topology soft-core (alchCompact,
// hybridKernel, hybridIntraKernel), and the interaction-group neighbour-list flag (groupListCheck / groupListRefresh).
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_ALCHEMICAL_CUH_
#define VROOMMNB_KERNELS_ALCHEMICAL_CUH_

#include "common.cuh"

namespace {

// Alchemical group kernels (VroommNonbondedForce::setSoftcore / setIntraLJ). They read OpenMM's posq in its internal order and
// add straight into its fixed-point force buffer, independently of the cell sort.
const int MAX_ALCH = 1024;
struct SoftParams {
    int n, padded, nS, ntS, ntI, nSoftEx, tabShared;
    float L[3], bx, cx, cy, rc2, rc, rs, invSwW, irs, iinvSwW, halfMin;
};
// minimum image in OpenMM's reduced triclinic form (rectangular: bx = cx = cy = 0); valid for |d| < half the box
__device__ __forceinline__ float3 minImage(const SoftParams& S, float3 d) {
    float k = rintf(d.z / S.L[2]); d.x -= k * S.cx; d.y -= k * S.cy; d.z -= k * S.L[2];
    k = rintf(d.y / S.L[1]); d.x -= k * S.bx; d.y -= k * S.L[1];
    k = rintf(d.x / S.L[0]); d.x -= k * S.L[0];
    return d;
}
// OpenMM's switch on [rs, rc]: e0 and fr0 = -(dE0/dr)/r in, switched values out
__device__ __forceinline__ void applySwitch(float rs, float invSwW, float r2, float& e0, float& fr0) {
    if (invSwW <= 0.f) return;
    const float r = sqrtf(r2);
    if (r <= rs) return;   // below the switch: sw = 1, dsw = 0 (and no division by r at r = 0)
    const float t = (r - rs) * invSwW;
    const float sw = 1.f + t * t * t * (-10.f + t * (15.f - 6.f * t));
    const float dsw = t * t * (-30.f + t * (60.f - 30.f * t)) * invSwW;
    fr0 = fr0 * sw - e0 * dsw / r;
    e0 *= sw;
}
__device__ __forceinline__ float warpSum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

// the group's atoms in slot order (slotOf: System index -> slot or -1)
__global__ void alchGather(int n, const float4* __restrict__ posq, const int* __restrict__ atomIndex, const int* __restrict__ slotOf,
                           float4* __restrict__ aPos, int* __restrict__ aInt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = slotOf[atomIndex[i]];
    if (s >= 0) { aPos[s] = posq[i]; aInt[s] = i; }
}

// Soft-core LJ between the group S and the environment T, in three launches:
//  alchCenter: the group's positions unwrapped around slot 0 (type in .w), its bounding sphere grown by the cutoff;
//  alchCompact: every T atom inside that sphere (all T atoms if the sphere is not smaller than half the box) appended
//    to a list, moved to its image nearest the sphere's centre (so pairs need no minimum-image step), with its type and
//    flags. Atoms near the group are then contiguous in the list whatever OpenMM's atom order is;
//  softcoreKernel: 32 x 32 tiles over the list. Each warp takes 32 list atoms j and, for each chunk of 32 group atoms
//    (one per lane, accumulating its force in registers), rotates the j atoms through the warp. The group's forces go
//    through shared memory, one add per block. tab[ta * ntS + tj] = (1/sigma6, 4 eps).
// ctl[0]: list length, ctl[1]: 1 if culled (no minimum image needed); centre: the sphere (.w = reach^2 or -1).
__global__ void alchCenter(SoftParams S, const float4* __restrict__ aPos, const int* __restrict__ aType, float4* __restrict__ aU,
                           float4* __restrict__ centre, int* __restrict__ ctl) {
    __shared__ float red[4][256];
    const float4 p0 = aPos[0];
    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int a = threadIdx.x; a < S.nS; a += blockDim.x) {
        const float4 p = aPos[a];
        const float3 d = minImage(S, make_float3(p.x - p0.x, p.y - p0.y, p.z - p0.z));
        const float4 u = make_float4(p0.x + d.x, p0.y + d.y, p0.z + d.z, __int_as_float(aType[a]));
        aU[a] = u; sx += u.x; sy += u.y; sz += u.z;
    }
    red[0][threadIdx.x] = sx; red[1][threadIdx.x] = sy; red[2][threadIdx.x] = sz;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) for (int c = 0; c < 3; c++) red[c][threadIdx.x] += red[c][threadIdx.x + o];
        __syncthreads();
    }
    const float cx = red[0][0] / S.nS, cy = red[1][0] / S.nS, cz = red[2][0] / S.nS;
    float R2 = 0.f;
    for (int a = threadIdx.x; a < S.nS; a += blockDim.x) {
        const float4 u = aU[a];
        const float dx = u.x - cx, dy = u.y - cy, dz = u.z - cz;
        R2 = fmaxf(R2, dx * dx + dy * dy + dz * dz);
    }
    red[3][threadIdx.x] = R2;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) red[3][threadIdx.x] = fmaxf(red[3][threadIdx.x], red[3][threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float reach = sqrtf(red[3][0]) + S.rc;
        const bool cull = reach < S.halfMin;
        centre[0] = make_float4(cx, cy, cz, cull ? reach * reach : -1.f);
        ctl[0] = 0; ctl[1] = cull ? 1 : 0;
    }
}

__global__ void alchCompact(SoftParams S, const float4* __restrict__ posq, const int* __restrict__ atomIndex,
                            const unsigned char* __restrict__ inT, const unsigned char* __restrict__ exFlag,
                            const int* __restrict__ softType, const float4* __restrict__ centre, int* __restrict__ ctl,
                            float4* __restrict__ lPos, int4* __restrict__ lInfo) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    bool keep = false;
    int o = 0;
    float3 p = make_float3(0.f, 0.f, 0.f);
    if (j < S.n) {
        o = atomIndex[j];
        if (inT[o]) {
            const float4 q = posq[j];
            p = make_float3(q.x, q.y, q.z);
            const float4 c = centre[0];
            if (c.w > 0.f) {
                const float3 d = minImage(S, make_float3(p.x - c.x, p.y - c.y, p.z - c.z));
                keep = d.x * d.x + d.y * d.y + d.z * d.z < c.w;
                p = make_float3(c.x + d.x, c.y + d.y, c.z + d.z);
            }
            else keep = true;
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (!mask) return;
    int base = 0;
    if (lane == 0) base = atomicAdd(&ctl[0], __popc(mask));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (keep) {
        const int k = base + __popc(mask & ((1u << lane) - 1u));
        lPos[k] = make_float4(p.x, p.y, p.z, __int_as_float(softType[o]));
        lInfo[k] = make_int4(j, o, exFlag[o] ? 1 : 0, 0);
    }
}

template<bool ENERGY>
__global__ void __launch_bounds__(256) softcoreKernel(SoftParams S, const float2* __restrict__ tab, const float4* __restrict__ aU,
        const int* __restrict__ aInt, const float4* __restrict__ lPos, const int4* __restrict__ lInfo, const int* __restrict__ ctl,
        const int2* __restrict__ ex, const float* __restrict__ lam, unsigned long long* __restrict__ force, double* __restrict__ energy) {
    // one warp per (tile of 32 list atoms, chunk of 32 group atoms); dynamic shared memory: the group (nS float4), its
    // block-summed forces (3 nS floats) and, if S.tabShared, the soft-core table (ntS^2 float2)
    extern __shared__ float4 smem[];
    float4* sA = smem;
    float* sF = (float*) (sA + S.nS);
    float2* sT = (float2*) (sF + ((3 * S.nS + 3) & ~3));   // 16-byte aligned (an odd nS would misalign the float2 table)
    const int count = ctl[0], nChunks = (S.nS + 31) / 32, warpsPerBlock = blockDim.x / 32;
    const int w = blockIdx.x * warpsPerBlock + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if ((blockIdx.x * warpsPerBlock / nChunks) * 32 >= count) return;   // the whole block: nothing in its range
    const bool cull = ctl[1] != 0;
    for (int a = threadIdx.x; a < S.nS; a += blockDim.x) { sA[a] = aU[a]; sF[a] = sF[a + S.nS] = sF[a + 2 * S.nS] = 0.f; }
    if (S.tabShared) for (int t = threadIdx.x; t < S.ntS * S.ntS; t += blockDim.x) sT[t] = tab[t];
    __syncthreads();
    const float2* T = S.tabShared ? sT : tab;
    const float lambda = lam[0], aL = lam[1] * (1.f - lambda);
    const int tile = w / nChunks, a = (w - tile * nChunks) * 32 + lane, k = tile * 32 + lane;
    const bool active = k < count, hasA = a < S.nS;
    float3 pj = make_float3(0.f, 0.f, 0.f);
    int tj0 = 0, fl0 = 0, o = 0, j = 0;
    if (active) {
        const float4 q = lPos[k]; const int4 info = lInfo[k];
        pj = make_float3(q.x, q.y, q.z); tj0 = __float_as_int(q.w); j = info.x; o = info.y; fl0 = 1 | (info.z ? 2 : 0);
    }
    float e = 0.f;
    float3 fq = make_float3(0.f, 0.f, 0.f);
    if (__any_sync(0xffffffffu, active) && __any_sync(0xffffffffu, hasA)) {
        const float4 pa = hasA ? sA[a] : make_float4(1e30f, 1e30f, 1e30f, 0.f);
        const int ta = hasA ? __float_as_int(pa.w) : 0;
        float3 fa = make_float3(0.f, 0.f, 0.f);
        float3 q = pj;   // the rotating j: position, type, flags, System index, and its force (fq)
        int tq = tj0, fl = fl0, oq = o;
        for (int step = 0; step < 32; step++) {
            float3 d = make_float3(pa.x - q.x, pa.y - q.y, pa.z - q.z);   // j -> a
            if (!cull) d = minImage(S, d);
            const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
            bool in = hasA && (fl & 1) && r2 < S.rc2;
            if (in && (fl & 2))
                for (int x = 0; x < S.nSoftEx; x++) if (ex[x].x == oq && ex[x].y == a) in = false;
            const float2 c = in ? T[ta * S.ntS + tq] : make_float2(0.f, 0.f);
            if (in && c.y != 0.f) {   // eps = 0: no interaction (and x = 0 at lambda 1)
                const float r4 = r2 * r2, x = r4 * r2 * c.x + aL, ix = 1.f / x;
                float e0 = lambda * c.y * (ix * ix - ix);
                float fr = -lambda * c.y * ix * ix * (1.f - 2.f * ix) * 6.f * r4 * c.x;   // -(dE/dr)/r
                applySwitch(S.rs, S.invSwW, r2, e0, fr);
                if (ENERGY) e += e0;
                fa.x += fr * d.x; fa.y += fr * d.y; fa.z += fr * d.z;
                fq.x -= fr * d.x; fq.y -= fr * d.y; fq.z -= fr * d.z;
            }
            const int src = (lane + 1) & 31;
            q.x = __shfl_sync(0xffffffffu, q.x, src); q.y = __shfl_sync(0xffffffffu, q.y, src); q.z = __shfl_sync(0xffffffffu, q.z, src);
            fq.x = __shfl_sync(0xffffffffu, fq.x, src); fq.y = __shfl_sync(0xffffffffu, fq.y, src); fq.z = __shfl_sync(0xffffffffu, fq.z, src);
            tq = __shfl_sync(0xffffffffu, tq, src); fl = __shfl_sync(0xffffffffu, fl, src); oq = __shfl_sync(0xffffffffu, oq, src);
        }
        // after 32 rotations every lane holds its own j (and that j's force from this chunk) again
        if (hasA && (fa.x != 0.f || fa.y != 0.f || fa.z != 0.f)) {
            atomicAdd(&sF[a], fa.x); atomicAdd(&sF[a + S.nS], fa.y); atomicAdd(&sF[a + 2 * S.nS], fa.z);
        }
    }
    if (active && (fq.x != 0.f || fq.y != 0.f || fq.z != 0.f)) addFixed(force, j, S.padded, fq);
    __syncthreads();
    for (int b = threadIdx.x; b < S.nS; b += blockDim.x)
        if (sF[b] != 0.f || sF[b + S.nS] != 0.f || sF[b + 2 * S.nS] != 0.f)
            addFixed(force, aInt[b], S.padded, make_float3(sF[b], sF[b + S.nS], sF[b + 2 * S.nS]));
    if (ENERGY) {
        e = warpSum(e);
        if (lane == 0 && e != 0.f) atomicAdd(energy, (double) e);
    }
}

// Full LJ between the group's own pairs a < b (not excluded): one thread per (a, b).
template<bool ENERGY>
__global__ void intraKernel(SoftParams S, const float4* __restrict__ aPos, const int* __restrict__ aInt, const int* __restrict__ iType,
                            const float2* __restrict__ iAB, const unsigned char* __restrict__ iExcl, unsigned long long* __restrict__ force,
                            double* __restrict__ energy) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = p / S.nS, b = p - a * S.nS;
    float e = 0.f;
    if (p < S.nS * S.nS && a < b && !iExcl[p]) {
        const float4 pa = aPos[a], pb = aPos[b];
        const float3 d = minImage(S, make_float3(pa.x - pb.x, pa.y - pb.y, pa.z - pb.z));   // b -> a
        const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (r2 < S.rc2) {
            const float2 c = iAB[iType[a] * S.ntI + iType[b]];
            const float invR2 = 1.f / r2, invR6 = invR2 * invR2 * invR2;
            float e0 = (c.x * invR6 - c.y) * invR6, fr = (12.f * c.x * invR6 - 6.f * c.y) * invR6 * invR2;
            applySwitch(S.irs, S.iinvSwW, r2, e0, fr);
            const float3 fa = make_float3(fr * d.x, fr * d.y, fr * d.z);
            addFixed(force, aInt[a], S.padded, fa);
            addFixed(force, aInt[b], S.padded, make_float3(-fa.x, -fa.y, -fa.z));
            e = e0;
        }
    }
    if (ENERGY) {
        e = warpSum(e);
        if ((threadIdx.x & 31) == 0 && e != 0.f) atomicAdd(energy, (double) e);
    }
}

// Hybrid-topology soft-core (VroommNonbondedForce::setHybridSoftcore: OpenFE's HybridTopologyFactory sterics force).
// tab[t] = (sigmaA, sqrt(epsilonA), sigmaB, sqrt(epsilonB)) per soft-core type, flags[t]: 1 unique old, 2 unique new.
// lam = (lambda core, insert, delete, alpha). A pair's class depends on the union of its flags; per class:
//   ls = lambda_s, rf = r_LJ / sigma (Gapsys; 0: no quadratic branch), fq, uc: F = eps fq / r_LJ and U_cut = eps uc
//   at y = (sigma/r_LJ)^6 = 1/rf^6, aL = alpha lambda_a (Beutler).
struct HybCls { float ls, rf, fq, uc, aL; };
template<bool GAPSYS>
__device__ __forceinline__ HybCls hybridClass(int fl, const float* __restrict__ lam) {
    const float o = (fl & 1) ? 1.f : 0.f, w = (fl & 2) ? 1.f : 0.f, c = fl ? 0.f : 1.f;
    HybCls k;
    k.ls = c * lam[0] + w * lam[1] + o * lam[2];
    const float la = w * (1.f - lam[1]) + o * lam[2];
    k.rf = 0.f; k.fq = 0.f; k.uc = 0.f; k.aL = lam[3] * la;
    if (GAPSYS && la > 0.f) {
        k.rf = lam[3] * powf(26.f / 7.f * la, 1.f / 6.f);
        const float rf2 = k.rf * k.rf, y = 1.f / (rf2 * rf2 * rf2);
        k.fq = 4.f * (12.f * y * y - 6.f * y); k.uc = 4.f * y * (y - 1.f);
    }
    return k;
}
// One pair: pa, pj the two particles' tab entries; e0 and fr = -(dE/dr)/r (unswitched). False: eps = 0, no interaction.
template<bool GAPSYS>
__device__ __forceinline__ bool hybridPair(const HybCls& k, float4 pa, float4 pj, float r2, float& e0, float& fr) {
    const float eps = (1.f - k.ls) * pa.y * pj.y + k.ls * pa.w * pj.w;
    if (eps == 0.f) return false;
    const float sig = 0.5f * ((1.f - k.ls) * (pa.x + pj.x) + k.ls * (pa.z + pj.z));
    if (GAPSYS) {
        const float rlj = sig * k.rf;
        if (r2 < rlj * rlj) {   // quadratic branch below r_LJ (rf = 0: never)
            const float r = sqrtf(r2), d = r - rlj, F = eps * k.fq / rlj;
            e0 = F * (0.5f * d * d - d) + eps * k.uc;
            fr = F * (1.f - d) / r;
        }
        else {
            const float s2 = sig * sig / r2, x = s2 * s2 * s2;
            e0 = 4.f * eps * x * (x - 1.f);
            fr = 4.f * eps * (12.f * x * x - 6.f * x) / r2;
        }
    }
    else {   // x = 1/(alpha lambda_a + (r/sigma)^6)
        const float s2 = sig * sig, is6 = 1.f / (s2 * s2 * s2), r4 = r2 * r2, x = 1.f / (k.aL + r4 * r2 * is6);
        e0 = 4.f * eps * x * (x - 1.f);
        fr = 24.f * eps * (2.f * x - 1.f) * x * x * r4 * is6;
    }
    return true;
}

// The group's pairs with the environment: softcoreKernel's tiles (one warp per 32 list atoms x 32 group atoms) with the
// hybrid pair term. Dynamic shared memory: the group (nS float4), its forces (3 nS floats), the type table (ntS float4).
template<bool ENERGY, bool GAPSYS>
__global__ void __launch_bounds__(256) hybridKernel(SoftParams S, const float4* __restrict__ tab, const int* __restrict__ tflags,
        const float4* __restrict__ aU, const int* __restrict__ aInt, const float4* __restrict__ lPos, const int4* __restrict__ lInfo,
        const int* __restrict__ ctl, const int2* __restrict__ ex, const float* __restrict__ lam, unsigned long long* __restrict__ force,
        double* __restrict__ energy) {
    extern __shared__ float4 smem[];
    float4* sA = smem;
    float* sF = (float*) (sA + S.nS);
    float4* sT = (float4*) (sF + ((3 * S.nS + 3) & ~3));
    const int count = ctl[0], nChunks = (S.nS + 31) / 32, warpsPerBlock = blockDim.x / 32;
    const int w = blockIdx.x * warpsPerBlock + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if ((blockIdx.x * warpsPerBlock / nChunks) * 32 >= count) return;
    const bool cull = ctl[1] != 0;
    for (int a = threadIdx.x; a < S.nS; a += blockDim.x) { sA[a] = aU[a]; sF[a] = sF[a + S.nS] = sF[a + 2 * S.nS] = 0.f; }
    for (int t = threadIdx.x; t < S.ntS; t += blockDim.x) sT[t] = tab[t];
    __syncthreads();
    const int tile = w / nChunks, a = (w - tile * nChunks) * 32 + lane, k = tile * 32 + lane;
    const bool active = k < count, hasA = a < S.nS;
    float3 pj = make_float3(0.f, 0.f, 0.f);
    int tj0 = 0, fl0 = 0, o = 0, j = 0;
    if (active) {
        const float4 q = lPos[k]; const int4 info = lInfo[k];
        pj = make_float3(q.x, q.y, q.z); tj0 = __float_as_int(q.w); j = info.x; o = info.y; fl0 = 1 | (info.z ? 2 : 0);
    }
    float e = 0.f;
    float3 fq = make_float3(0.f, 0.f, 0.f);
    if (__any_sync(0xffffffffu, active) && __any_sync(0xffffffffu, hasA)) {
        const float4 pa = hasA ? sA[a] : make_float4(1e30f, 1e30f, 1e30f, 0.f);
        const int ta = hasA ? __float_as_int(pa.w) : 0;
        const float4 Pa = sT[ta];
        const HybCls cls = hybridClass<GAPSYS>(tflags[ta], lam);   // environment particles have flags 0
        float3 fa = make_float3(0.f, 0.f, 0.f);
        float3 q = pj;
        int tq = tj0, fl = fl0, oq = o;
        for (int step = 0; step < 32; step++) {
            float3 d = make_float3(pa.x - q.x, pa.y - q.y, pa.z - q.z);   // j -> a
            if (!cull) d = minImage(S, d);
            const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
            bool in = hasA && (fl & 1) && r2 < S.rc2;
            if (in && (fl & 2))
                for (int x = 0; x < S.nSoftEx; x++) if (ex[x].x == oq && ex[x].y == a) in = false;
            float e0, fr;
            if (in && hybridPair<GAPSYS>(cls, Pa, sT[tq], r2, e0, fr)) {
                applySwitch(S.rs, S.invSwW, r2, e0, fr);
                if (ENERGY) e += e0;
                fa.x += fr * d.x; fa.y += fr * d.y; fa.z += fr * d.z;
                fq.x -= fr * d.x; fq.y -= fr * d.y; fq.z -= fr * d.z;
            }
            const int src = (lane + 1) & 31;
            q.x = __shfl_sync(0xffffffffu, q.x, src); q.y = __shfl_sync(0xffffffffu, q.y, src); q.z = __shfl_sync(0xffffffffu, q.z, src);
            fq.x = __shfl_sync(0xffffffffu, fq.x, src); fq.y = __shfl_sync(0xffffffffu, fq.y, src); fq.z = __shfl_sync(0xffffffffu, fq.z, src);
            tq = __shfl_sync(0xffffffffu, tq, src); fl = __shfl_sync(0xffffffffu, fl, src); oq = __shfl_sync(0xffffffffu, oq, src);
        }
        if (hasA && (fa.x != 0.f || fa.y != 0.f || fa.z != 0.f)) {
            atomicAdd(&sF[a], fa.x); atomicAdd(&sF[a + S.nS], fa.y); atomicAdd(&sF[a + 2 * S.nS], fa.z);
        }
    }
    if (active && (fq.x != 0.f || fq.y != 0.f || fq.z != 0.f)) addFixed(force, j, S.padded, fq);
    __syncthreads();
    for (int b = threadIdx.x; b < S.nS; b += blockDim.x)
        if (sF[b] != 0.f || sF[b + S.nS] != 0.f || sF[b + 2 * S.nS] != 0.f)
            addFixed(force, aInt[b], S.padded, make_float3(sF[b], sF[b + S.nS], sF[b + 2 * S.nS]));
    if (ENERGY) {
        e = warpSum(e);
        if (lane == 0 && e != 0.f) atomicAdd(energy, (double) e);
    }
}

// The group's own pairs a < b that are not excluded (iExcl), with the hybrid pair term: one thread per (a, b).
template<bool ENERGY, bool GAPSYS>
__global__ void hybridIntraKernel(SoftParams S, const float4* __restrict__ aPos, const int* __restrict__ aInt, const int* __restrict__ aType,
                                  const float4* __restrict__ tab, const int* __restrict__ tflags, const unsigned char* __restrict__ iExcl,
                                  const float* __restrict__ lam, unsigned long long* __restrict__ force, double* __restrict__ energy) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = p / S.nS, b = p - a * S.nS;
    float e = 0.f;
    if (p < S.nS * S.nS && a < b && !iExcl[p]) {
        const float4 pa = aPos[a], pb = aPos[b];
        const float3 d = minImage(S, make_float3(pa.x - pb.x, pa.y - pb.y, pa.z - pb.z));   // b -> a
        const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
        const int ta = aType[a], tb = aType[b];
        float e0, fr;
        if (r2 < S.rc2 && hybridPair<GAPSYS>(hybridClass<GAPSYS>(tflags[ta] | tflags[tb], lam), tab[ta], tab[tb], r2, e0, fr)) {
            applySwitch(S.rs, S.invSwW, r2, e0, fr);
            const float3 fa = make_float3(fr * d.x, fr * d.y, fr * d.z);
            addFixed(force, aInt[a], S.padded, fa);
            addFixed(force, aInt[b], S.padded, make_float3(-fa.x, -fa.y, -fa.z));
            e = e0;
        }
    }
    if (ENERGY) {
        e = warpSum(e);
        if ((threadIdx.x & 31) == 0 && e != 0.f) atomicAdd(energy, (double) e);
    }
}

// Charge offsets on the device (setChargeOffsetTables / setChargeParameterValues): entry t < nA is particle atom[t],
// entry nA + u an exception; value = base + sum over its offsets [start, start+1) of scale * v[param].
const int MAX_OFFSET_PARAMS = 32;
__global__ void setFloat4(float* __restrict__ dst, float4 v) { dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w; }
struct OffsetValues { double v[MAX_OFFSET_PARAMS]; };
__global__ void applyChargeOffsets(int nA, int nE, const int* __restrict__ index, const int* __restrict__ start,
                                   const int* __restrict__ param, const double* __restrict__ scale, const double* __restrict__ base,
                                   OffsetValues vals, float* __restrict__ charge, float* __restrict__ exCP) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nA + nE) return;
    double q = base[t];
    for (int k = start[t]; k < start[t + 1]; k++) q += scale[k] * vals.v[param[k]];
    if (t < nA) charge[index[t]] = (float) q;
    else exCP[index[t]] = (float) q;
}

// Group neighbour lists of interaction-group CustomNonbondedForces (setupGroupLists): flag[0] = 1 when an atom moved
// more than half the lists' padding since their last rebuild (the stock sortBoxData rule, per atom slot), then the
// reference positions are refreshed on rebuild steps.
__global__ void groupListCheck(int n, const float4* __restrict__ posq, const float4* __restrict__ ref, float halfPad2,
                               int* __restrict__ flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = posq[i], r = ref[i];
    const float dx = p.x - r.x, dy = p.y - r.y, dz = p.z - r.z;
    if (!(dx * dx + dy * dy + dz * dz <= halfPad2)) *flag = 1;   // also on NaN
}
__global__ void groupListRefresh(int n, const float4* __restrict__ posq, float4* __restrict__ ref, const int* __restrict__ flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && *flag) ref[i] = posq[i];
}

} // namespace

#endif
