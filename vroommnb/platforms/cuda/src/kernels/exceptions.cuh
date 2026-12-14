// The exception kernel: per excluded pair, cancels what the pair kernel added and adds the exception's Coulomb and LJ.
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_EXCEPTIONS_CUH_
#define VROOMMNB_KERNELS_EXCEPTIONS_CUH_

#include "common.cuh"
#include "terms.cuh"

namespace {

// The long-range part L(r) the reciprocal space holds for a pair (u_lr, 1/r beyond the cutoff, with the prolate split;
// erf(alpha r)/r with the erfc split) and (dL/dr)/r, as the Reference kernel's longRangePart; r2 > 0
__device__ __forceinline__ void longRangePart(const Params& P, float r2, float& L, float& dLr) {
    const float invR = rsqrtf(r2), invR2 = invR * invR;
    if (P.longRange) {
        if (r2 >= P.rc2) { L = invR; dLr = -invR * invR2; return; }
        const float y = fmaf(r2, P.twoOverRc2, -1.f);
        float ue = P.pe[POLY_TERMS - 1], uf = P.pf[POLY_TERMS - 1];
#pragma unroll
        for (int t = POLY_TERMS - 2; t >= 0; t--) { ue = fmaf(ue, y, P.pe[t]); uf = fmaf(uf, y, P.pf[t]); }
        L = ue; dLr = uf;
    }
    else {
        const float r = r2 * invR;
        L = erff(P.alpha * r) * invR;
        dLr = (TWO_OVER_SQRT_PI * P.alpha * __expf(-P.alpha * P.alpha * r2) - L) * invR2;
    }
}

// One thread per exception (excluded pair, chargeProd cp). The pair kernel has no exclusion test: it added
// qq (1/r - u) + capped LJ for every excluded pair within the cutoff, and the right total is cp/r - qq u, so this
// adds KE (cp - qq)/r - (the same capped LJ); the long-range part u (polynomial or erf) drops out. Plus the
// exception's own LJ (never cut off or switched), at the raw (nonperiodic) separation.
template<bool ENERGY>
__global__ void exceptionKernel(Params P, int nEx, const int2* __restrict__ pairs, const float* __restrict__ chargeProd,
                                const float2* __restrict__ exceptionLJ,
                                const int* __restrict__ invSorted, const float4* __restrict__ sPos, const float4* __restrict__ posq,
                                const int* __restrict__ sType, const int* __restrict__ sInt, const float2* __restrict__ abTable,
                                unsigned long long* __restrict__ force, double* __restrict__ energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (k < nEx) {
        const int2 ab = pairs[k];
        const int sa = invSorted[ab.x], sb = invSorted[ab.y];
        const float4 pa = sPos[sa], pb = sPos[sb];
        // the pair kernel's image: minimum image of the sorted (wrapped) positions
        float dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z;
        float m = rintf(dz / P.L[2]); dx -= m * P.cx; dy -= m * P.cy; dz -= m * P.L[2];   // c, b, a (OpenMM's order)
        m = rintf(dy / P.L[1]); dx -= m * P.bx; dy -= m * P.L[1];
        dx -= P.L[0] * rintf(dx / P.L[0]);
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float qq = pa.w * pb.w, cp = chargeProd[k];
        const float2 lj = exceptionLJ[k];   // exception LJ (A, B): never cut off or switched
        // the exception's own terms use the raw coordinates, as NonbondedForce's nonperiodic exceptions: the same vector
        // for a pair in one (whole) molecule, but not for a pair farther apart than half the box
        const int ia = sInt[sa], ib = sInt[sb];
        const float4 qa = posq[ia], qb = posq[ib];
        const float ex = qa.x - qb.x, ey = qa.y - qb.y, ez = qa.z - qb.z, er2 = ex * ex + ey * ey + ez * ez;
        if (r2 == 0.f && er2 == 0.f && cp == 0.f && lj.x == 0.f && lj.y == 0.f) {   // coincident pure exclusion (e.g. dummy
#ifndef CP_COUNT_PAIRS                                                          // sites): the pair kernels skip r2 = 0,
            if (ENERGY) e = -P.k * qq * P.u0;                                        // the total is -qq u(0), no force
#endif
        }
        else {
            // cancel what the pair kernel added at the minimum image: qq/r (its u drops out with the mesh's) + capped LJ
            float en = 0.f, fr = 0.f;
            if (r2 > 0.f) {
                const float invR = rsqrtf(r2), r = r2 * invR, invR2 = invR * invR;
                if (r2 >= P.rc2 && !P.longRange) {   // erfc split beyond the cutoff: the pair kernel added nothing, and
                    const float er = erff(P.alpha * r);   // the mesh holds qq erf(alpha r)/r (not qq/r) for this pair
                    en = -P.k * qq * er * invR;
                    fr = (-P.k * qq) * (er * invR - TWO_OVER_SQRT_PI * P.alpha * __expf(-P.alpha * P.alpha * r2)) * invR2;
                }
                else {
                    en = -P.k * qq * invR;
                    fr = en * invR2;
                }
                if (r2 < P.rc2) {
                    float elj, flj;
                    const int t = sType[sa] * P.nt + sType[sb];
                    ljTerm<ENERGY>(P, __ldg(&abTable[t]), t, r, invR, invR2, elj, flj);
                    en -= elj; fr -= flj;
                }
            }
            // a pair whose raw separation is another image than the minimum one (farther apart than half the box): the
            // reciprocal space's part for it is removed at the raw separation, as OpenMM's nonperiodic exceptions do (stock
            // subtracts erf(alpha r)/r there), not at the minimum image the pair kernel used: + qq L(r_min) - qq L(r_raw)
            float efrL = 0.f;
            if (fabsf(ex - dx) + fabsf(ey - dy) + fabsf(ez - dz) > 1e-2f) {   // image shifts are box vectors, >= 3 cutoffs
                float Lm, dLm, Lr, dLr;
                if (r2 > 0.f) longRangePart(P, r2, Lm, dLm);
                else { Lm = P.u0; dLm = 0.f; }   // coincident images: L(0) = u_lr(0), or 2 alpha/sqrt(pi) with erfc
                longRangePart(P, er2, Lr, dLr);
                en += P.k * qq * (Lm - Lr);
                fr -= P.k * qq * dLm;
                efrL = P.k * qq * dLr;
            }
            // the exception: cp/r and its LJ at the raw separation
            const float einvR = rsqrtf(er2), einvR2 = einvR * einvR;
            float een = P.k * cp * einvR, efr = een * einvR2;
            if (lj.x != 0.f || lj.y != 0.f) {
                const float invR6 = einvR2 * einvR2 * einvR2;
                een += (lj.x * invR6 - lj.y) * invR6;
                efr += (12.f * lj.x * invR6 - 6.f * lj.y) * invR6 * einvR2;
            }
            if (cp == 0.f && lj.x == 0.f && lj.y == 0.f) { een = 0.f; efr = 0.f; }   // pure exclusion: no own terms (any r)
            efr += efrL;
            const float3 f = make_float3(fr * dx + efr * ex, fr * dy + efr * ey, fr * dz + efr * ez);
            addFixed(force, sInt[sa], P.padded, f); addFixed(force, sInt[sb], P.padded, make_float3(-f.x, -f.y, -f.z));
#ifndef CP_COUNT_PAIRS
            if (ENERGY) e = en + een;
#endif
        }
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
    }
}

} // namespace

#endif
