// The cell sort: atoms binned into xy columns x 0.05 nm z bins (binAtoms), scattered into sorted order (scatterAtoms),
// and the per-column 16-atom chunks (countChunks / fillChunks, or scanBuildChunks for tl2's in-graph rebuilds).
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_SORT_CUH_
#define VROOMMNB_KERNELS_SORT_CUH_

#include "common.cuh"
#include <cub/block/block_scan.cuh>

namespace {

__global__ void binAtoms(Params P, const float4* __restrict__ posq, const int* __restrict__ atomIndex,
                         const float* __restrict__ charge, float4* __restrict__ wrapped, int* __restrict__ key,
                         int* __restrict__ count, int* __restrict__ rank, const int* __restrict__ cond = nullptr) {
    if (cond && !*cond) return;   // tl2 guaranteed mode: only on device-triggered rebuild steps
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // OpenMM internal index
    if (i >= P.n) return;
    const float4 p = posq[i];
    // wrap into the brick: c, then b, then a; every correction (including the rounding guards)
    // is a full lattice vector, so the wrapped atom is always an exact periodic image
    float x = p.x, y = p.y, z = p.z;
    float m = floorf(z / P.L[2]); x -= m * P.cx; y -= m * P.cy; z -= m * P.L[2];
    if (z >= P.L[2]) { z -= P.L[2]; x -= P.cx; y -= P.cy; }
    if (z < 0.f) { z += P.L[2]; x += P.cx; y += P.cy; }
    m = floorf(y / P.L[1]); x -= m * P.bx; y -= m * P.L[1];
    if (y >= P.L[1]) { y -= P.L[1]; x -= P.bx; }
    if (y < 0.f) { y += P.L[1]; x += P.bx; }
    x -= floorf(x / P.L[0]) * P.L[0];
    if (x >= P.L[0]) x -= P.L[0];
    if (x < 0.f) x += P.L[0];
    // clamped so that a non-finite position cannot index outside the grid (OpenMM reports the NaN)
    const int cx = min(max((int) (x / P.hx), 0), P.ncx - 1), cy = min(max((int) (y / P.hy), 0), P.ncy - 1);
    const int k = (cy * P.ncx + cx) * P.nzb + min(max((int) (z / P.dz), 0), P.nzb - 1);
    key[i] = k;
    wrapped[i] = make_float4(x, y, z, charge[atomIndex[i]]);
    rank[i] = atomicAdd(&count[k], 1);   // slot within the bin; the scatter needs no second atomic pass
}

__global__ void scatterAtoms(Params P, const int* __restrict__ key, const float4* __restrict__ wrapped,
                             const int* __restrict__ atomIndex, const int* __restrict__ type, const int* __restrict__ keyStart,
                             const int* __restrict__ rank, float4* __restrict__ sPos, int* __restrict__ sType,
                             int* __restrict__ sInt, int* __restrict__ invSorted, int* __restrict__ count, int nCount, const int* __restrict__ cond = nullptr) {
    if (cond && !*cond) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // the bin counts were consumed by the scan: zero them for the next step's binAtoms (saves a memset)
    for (int j = i; j < nCount; j += gridDim.x * blockDim.x) count[j] = 0;
    if (i >= P.n) return;
    const int s = keyStart[key[i]] + rank[i], o = atomIndex[i];
    sPos[s] = wrapped[i]; sType[s] = type[o]; sInt[s] = i; invSorted[o] = s;
}

__global__ void countChunks(Params P, const int* __restrict__ keyStart, int* __restrict__ colChunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c > P.ncol) return;
    colChunks[c] = c == P.ncol ? 0 : (keyStart[(c + 1) * P.nzb] - keyStart[c * P.nzb] + IC - 1) / IC;
}

// One thread per chunk; its column is found by binary search over the per-column chunk offsets.
__global__ void fillChunks(Params P, const int* __restrict__ keyStart, const int* __restrict__ colChunkStart,
                           int2* __restrict__ chunk, int* __restrict__ chunkCol, int maxChunks) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= maxChunks || k >= colChunkStart[P.ncol]) return;
    int lo = 0, hi = P.ncol;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (colChunkStart[mid] <= k) lo = mid; else hi = mid; }
    const int a = keyStart[lo * P.nzb] + (k - colChunkStart[lo]) * IC;
    chunk[k] = make_int2(a, min(a + IC, keyStart[(lo + 1) * P.nzb]));
    chunkCol[k] = lo;
}

// countChunks + scan + fillChunks in one single-block launch: each thread takes one column, the
// block scan gives its first chunk, and the thread writes that column's chunks itself.
const int CHUNK_TB = 1024, CHUNK_COLS = 2048;   // columns handled per pass (shared memory)
__device__ __forceinline__ void buildChunksBlock(const Params& P, const int* __restrict__ keyStart, int* __restrict__ colChunkStart,
                                                 int2* __restrict__ chunk, int* __restrict__ chunkCol) {
    typedef cub::BlockScan<int, CHUNK_TB> Scan;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int sStart[CHUNK_COLS + 1], sAtom[CHUNK_COLS + 1];
    int carry = 0;
    for (int base = 0; base < P.ncol; base += CHUNK_COLS) {
        const int nc = min(CHUNK_COLS, P.ncol - base);
        int cnt[2], off[2], tot;
        for (int q = 0; q < 2; q++) {
            const int c = base + 2 * threadIdx.x + q;
            cnt[q] = c < base + nc ? (keyStart[(c + 1) * P.nzb] - keyStart[c * P.nzb] + IC - 1) / IC : 0;
        }
        Scan(tmp).ExclusiveSum(cnt, off, tot);
        for (int q = 0; q < 2; q++) {
            const int l = 2 * threadIdx.x + q;
            if (l < nc) { sStart[l] = carry + off[q]; sAtom[l] = keyStart[(base + l) * P.nzb]; colChunkStart[base + l] = carry + off[q]; }
        }
        if (threadIdx.x == 0) { sStart[nc] = carry + tot; sAtom[nc] = keyStart[(base + nc) * P.nzb]; }
        __syncthreads();
        for (int k = carry + threadIdx.x; k < carry + tot; k += CHUNK_TB) {
            int lo = 0, hi = nc;
            while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (sStart[mid] <= k) lo = mid; else hi = mid; }
            const int a = sAtom[lo] + (k - sStart[lo]) * IC;
            chunk[k] = make_int2(a, min(a + IC, sAtom[lo + 1]));
            chunkCol[k] = base + lo;
        }
        carry += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) colChunkStart[P.ncol] = carry;
}
// The bin-count scan (keyStart) and the chunks in one single-block launch: tl2's in-graph rebuild, where it
// exits at once on the (most) steps without one.
__global__ void __launch_bounds__(CHUNK_TB) scanBuildChunks(Params P, int nk, const int* __restrict__ count, int* __restrict__ keyStart,
                                                            int* __restrict__ colChunkStart, int2* __restrict__ chunk, int* __restrict__ chunkCol,
                                                            const int* __restrict__ cond = nullptr) {
    if (cond && !*cond) return;
    typedef cub::BlockScan<int, CHUNK_TB> Scan;
    __shared__ typename Scan::TempStorage tmp;
    int carry = 0;
    for (int base = 0; base < nk; base += 4 * CHUNK_TB) {
        int v[4], o[4], tot;
#pragma unroll
        for (int q = 0; q < 4; q++) { const int k = base + 4 * threadIdx.x + q; v[q] = k < nk ? count[k] : 0; }
        Scan(tmp).ExclusiveSum(v, o, tot);
#pragma unroll
        for (int q = 0; q < 4; q++) { const int k = base + 4 * threadIdx.x + q; if (k < nk) keyStart[k] = carry + o[q]; }
        carry += tot;
        __syncthreads();
    }
    buildChunksBlock(P, keyStart, colChunkStart, chunk, chunkCol);   // reads keyStart written above by this block
}

} // namespace

#endif
