// The exception kernel: per excluded pair, cancels what the pair kernel added and adds the exception's Coulomb and LJ.
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_EXCEPTIONS_CUH_
#define VROOMMNB_KERNELS_EXCEPTIONS_CUH_

#include "common.cuh"
#include "terms.cuh"

namespace {

// One thread per exception (excluded pair, chargeProd cp). The pair kernel has no exclusion test: it added
// qq (1/r - u) + capped LJ for every excluded pair within the cutoff, and the right total is cp/r - qq u, so this
// adds KE (cp - qq)/r - (the same capped LJ); the long-range part u (polynomial or erf) drops out. Plus the
// exception's own LJ (never cut off or switched).
template<bool ENERGY>
__global__ void exceptionKernel(Params P, int nEx, const int2* __restrict__ pairs, const float* __restrict__ chargeProd,
                                const float2* __restrict__ exceptionLJ,
                                const int* __restrict__ invSorted, const float4* __restrict__ sPos, const int* __restrict__ sType,
                                const int* __restrict__ sInt, const float2* __restrict__ abTable,
                                unsigned long long* __restrict__ force, double* __restrict__ energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (k < nEx) {
        const int2 ab = pairs[k];
        const int sa = invSorted[ab.x], sb = invSorted[ab.y];
        const float4 pa = sPos[sa], pb = sPos[sb];
        float dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z;
        float m = rintf(dz / P.L[2]); dx -= m * P.cx; dy -= m * P.cy; dz -= m * P.L[2];   // c, b, a (OpenMM's order)
        m = rintf(dy / P.L[1]); dx -= m * P.bx; dy -= m * P.L[1];
        dx -= P.L[0] * rintf(dx / P.L[0]);
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float invR = rsqrtf(r2), r = r2 * invR, invR2 = invR * invR;
        const float qq = pa.w * pb.w, cp = chargeProd[k];
        float en = P.k * (cp - qq) * invR;
        float fr = en * invR2;
        if (r2 < P.rc2) {
            float elj, flj;
            ljTerm(P, __ldg(&abTable[sType[sa] * P.nt + sType[sb]]), r, invR, invR2, elj, flj);
            en -= elj; fr -= flj;
        }
        const float2 lj = exceptionLJ[k];   // exception LJ (A, B): never cut off or switched
        if (lj.x != 0.f || lj.y != 0.f) {
            const float invR6 = invR2 * invR2 * invR2;
            en += (lj.x * invR6 - lj.y) * invR6;
            fr += (12.f * lj.x * invR6 - 6.f * lj.y) * invR6 * invR2;
        }
        const float3 f = make_float3(fr * dx, fr * dy, fr * dz);
        addFixed(force, sInt[sa], P.padded, f); addFixed(force, sInt[sb], P.padded, make_float3(-f.x, -f.y, -f.z));
#ifndef CP_COUNT_PAIRS
        if (ENERGY) e = en;
#endif
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
    }
}

} // namespace

#endif
