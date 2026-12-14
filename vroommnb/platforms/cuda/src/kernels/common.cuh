// Shared by every VroommNonbondedForce kernel file: constants, the per-step parameter blocks (Params, PmeParams), warp
// reductions, fixed-point force accumulation, periodic-image helpers, error macros and device allocation.
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_COMMON_CUH_
#define VROOMMNB_KERNELS_COMMON_CUH_

#include "../CudaVroommNBKernel.hpp"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace VroommNB;
using namespace std;

namespace {

const int WARPS = 4;
// z-bin height of the cell sort (nm): with 0.6 nm columns about two atoms per bin at water density, so a chunk's z
// range and the pair search's z windows are resolved to a fraction of an atom spacing
const double ZBIN_WIDTH = 0.05;
const int SHIFT_BITS = 26;             // ring entry: 26-bit sorted index, 6-bit image code (45 images)
#ifndef CP_IC
#define CP_IC 16
#endif
const int IC = CP_IC;                // i-chunk size: each warp holds the chunk 32/IC times (16 or 8)
const float FIXED_SCALE = 4294967296.0f;
const int POLY_TERMS = VroommNonbondedForce::MAX_POLY_TERMS;   // long-range kernel polynomials (degree 7 in y = 2 r^2/rc^2 - 1)
constexpr double ONE_4PI_EPS0 = 138.935456;

struct Params {
    int n, padded, nt, ncx, ncy, nzb, ncol, nstencil;
    // Box: a = (L0, 0, 0), b = (bx, L1, 0), c = (cx, cy, L2) -- OpenMM's reduced triclinic form
    // (bx = cx = cy = 0: rectangular). Atoms are wrapped into the brick [0,L0) x [0,L1) x [0,L2),
    // whose translations by lattice vectors tile space; every image is an axis-aligned shift.
    float L[3], bx, cx, cy, hx, hy, dz, rc2, rs, invSwW, alpha, k, twoOverRc2;
    int split;            // warps per i chunk, each taking every split-th stencil column
    int longRange;        // 1: prolate (compact) split, 0: erfc split
    float u0;             // the reciprocal part at r = 0: u_lr(0), or 2 alpha / sqrt(pi) (erfc split)
    // CHARMM force switching (fsw = 1; rs = on): per-term constants of Steinbach & Brooks, see ljTermT
    int fsw;
    float fk12, fk6, fc12, fc6, fo6, fo3;   // on^-6 off^-6, on^-3 off^-3, off^6/(off^6-on^6), off^3/(off^3-on^3), off^-6, off^-3
    int tri;              // triclinic box: the pair search enumerates images (triRanges), not the rectangular stencil
    const float2* ljCap;  // per type pair: the LJ cap point (r1^2, E(r1)), for the energy of capped pairs (terms.cuh ljCap)
    float pe[POLY_TERMS], pf[POLY_TERMS];
    int stencil[2 * 32];
};

// 0 < r2 < rc2 as one compare instead of two (the pair kernels skip r2 = 0, coincident sites, which the exception kernel
// handles): for r2 >= 0 (a sum of squares; NaN fails too) the float's bit pattern orders like its value, so r2 - 1 as an
// unsigned integer is below rc2's bits - 1 exactly when 0 < r2 < rc2, and r2 = 0 wraps to the top. A separate r2 > 0
// test cost the hot loop 1.6%.
__device__ __forceinline__ unsigned int rcLimit(const Params& P) { return __float_as_uint(P.rc2) - 1u; }
__device__ __forceinline__ bool inRange(float r2, unsigned int limit) { return __float_as_uint(r2) - 1u < limit; }

struct PmeParams {
    int n, padded, gx, gy, gz;
    float R[6];   // fractional coordinates s = H^-1 p: s1 = R0 x + R1 y + R2 z, s2 = R3 y + R4 z, s3 = R5 z
};

#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw OpenMM::OpenMMException(string("VroommNonbondedForce CUDA error: ") + cudaGetErrorString(e_) + " (" #x ", line " + to_string(__LINE__) + ")"); } while (0)

__device__ __forceinline__ float warpMin(float v) { for (int o = 16; o; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float warpMax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ void addFixed(unsigned long long* f, int idx, int stride, float3 v) {
    atomicAdd(&f[idx],              (unsigned long long) (long long) (v.x * FIXED_SCALE));
    atomicAdd(&f[idx + stride],     (unsigned long long) (long long) (v.y * FIXED_SCALE));
    atomicAdd(&f[idx + 2 * stride], (unsigned long long) (long long) (v.z * FIXED_SCALE));
}
// pairKernel2's float force buffer in sorted order (dSF, flushed by flushSorted): adjacent sorted atoms share cache
// lines, so a tile's 32 j atoms touch a few sectors instead of 32 scattered 64-bit fixed-point atomics
__device__ __forceinline__ void addSorted(float* f, int s, int stride, float3 v) {
    atomicAdd(&f[s], v.x); atomicAdd(&f[s + stride], v.y); atomicAdd(&f[s + 2 * stride], v.z);
}
__device__ __forceinline__ int zbinOf(const Params& P, float z) { return min(max((int) floorf(z / P.dz), 0), P.nzb - 1); }
// lattice translation ix a + iy b + iz c
__device__ __forceinline__ float3 imageShift(const Params& P, int ix, int iy, int iz) {
    return make_float3(ix * P.L[0] + iy * P.bx + iz * P.cx, iy * P.L[1] + iz * P.cy, iz * P.L[2]);
}
// image code: ix in [-2, 2] (x windows can reach two cells over in tilted boxes), iy, iz in [-1, 1]
__device__ __forceinline__ unsigned int imageCode(int ix, int iy, int iz) { return (unsigned int) ((ix + 2) + 5 * (iy + 1) + 15 * (iz + 1)); }
__device__ __forceinline__ float3 decodeShift(const Params& P, int code) {
    return imageShift(P, code % 5 - 2, (code / 5) % 3 - 1, code / 15 - 1);
}

#define CKF(x) do { cufftResult r_ = (x); if (r_ != CUFFT_SUCCESS) \
    throw OpenMM::OpenMMException("VroommNonbondedForce cuFFT error " + to_string((int) r_)); } while (0)

template<class T> T* devAlloc(size_t count) {
    void* p = nullptr;
    CKC(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)));
    return (T*) p;
}

} // namespace

#endif
