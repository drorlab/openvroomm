// Smooth PME for the long-range kernel: B-splines, tiled charge spreading (spreadCharges), the convolution, tiled
// force gathering (gatherForces), the influence function (buildInfluence) and its host-side B-spline moduli.
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_MESH_CUH_
#define VROOMMNB_KERNELS_MESH_CUH_

#include "common.cuh"
#include <cufft.h>
#include <vector>

namespace {

// ---- smooth PME for the long-range kernel ----------------------------------------------------
// B-spline weights in OpenMM's ordering: weight j belongs to grid point base - (ORDER-1) + j.
template<int ORDER, bool DERIV>
__device__ __forceinline__ void bspline(float w, float* data, float* ddata) {
    data[ORDER - 1] = 0.f; data[1] = w; data[0] = 1.f - w;
#pragma unroll
    for (int k = 3; k < ORDER; k++) {
        const float div = 1.f / (k - 1);
        data[k - 1] = div * w * data[k - 2];
#pragma unroll
        for (int j = 1; j < k - 1; j++) data[k - j - 1] = div * ((w + j) * data[k - j - 2] + (k - j - w) * data[k - j - 1]);
        data[0] = div * (1.f - w) * data[0];
    }
    if (DERIV) {
        ddata[0] = -data[0];
#pragma unroll
        for (int j = 1; j < ORDER; j++) ddata[j] = data[j - 1] - data[j];
    }
    const float div = 1.f / (ORDER - 1);
    data[ORDER - 1] = div * w * data[ORDER - 2];
#pragma unroll
    for (int j = 1; j < ORDER - 1; j++) data[ORDER - j - 1] = div * ((w + j) * data[ORDER - j - 2] + (ORDER - j - w) * data[ORDER - j - 1]);
    data[0] = div * (1.f - w) * data[0];
}

// Grid coordinates u = n s with s = H^-1 p, from brick-wrapped positions (VroommNB sort): s3 in
// [0, 1), s1 and s2 may leave [0, 1) in tilted boxes. Not wrapped, so a tile's atoms stay
// contiguous on the grid; the tile load/flush wraps grid indices.
__device__ __forceinline__ void gridCoords(const PmeParams& P, float4 p, int* base, float* w) {
    const float u[3] = {(P.R[0] * p.x + P.R[1] * p.y + P.R[2] * p.z) * P.gx, (P.R[3] * p.y + P.R[4] * p.z) * P.gy,
                        P.R[5] * p.z * P.gz};
    const int n[3] = {P.gx, P.gy, P.gz};
    // clamped to [-2n + 8, 3n - 8] so that an exploding or non-finite position cannot index outside the grid: the
    // footprint then stays in wrapIndex's [-2n, 3n). Brick-wrapped positions of reduced boxes have s in (-1.25, 2.25)
    // (and tl2's drift is a skin), inside the clamp for grids of 11+ points; OpenMM reports the NaN.
    for (int d = 0; d < 3; d++) {
        const float v = fminf(fmaxf(u[d], -2.f * n[d] + 8.f), 3.f * n[d] - 8.f);
        base[d] = (int) floorf(v); w[d] = v - base[d];
    }
}

// Spreading and gathering work on the VroommNB sort: one block per (xy column, z slab) of sorted
// atoms. The block's B-spline footprint (from its atoms' min/max grid base) is held in shared
// memory as 32-bit fixed point (shared-memory float atomicAdd is a CAS loop before sm_90; integer
// add is native), then flushed to the global float grid.
struct PmeTile {
    int nzb, slabBins, nslab, maxSize;
    int cg, ngx, ncx, ncy;   // a tile is cg x cg columns (VROOMMNB_MESH_CG) by one z slab; ngx column groups along x
    // VROOMMNB_MESH_V bits: 1 = incremental tile walk with wrapped offset tables (else per-point div/mod + wrap),
    // 2 = gather reuses the tile bounds spreading stored, 4 = gather's halo load keeps several global loads in flight
    int variant;
};
const float TILE_SCALE = 4194304.0f;   // 2^22: +-512 e per grid point, 2.4e-7 e resolution

// grid indices lie in [-2n, 3n) (unwrapped coordinates of tilted boxes): conditional adds instead of a modulo
__device__ __forceinline__ int wrapIndex(int g, int n) {
    if (g < 0) g += n;
    if (g < 0) g += n;
    if (g >= n) g -= n;
    if (g >= n) g -= n;
    return g;
}

const int TILE_AXIS_MAX = 128;   // tile walk tables (variant 1); tiles with a longer axis use the old indexing

// Wrapped global offsets of a tile's x, y and z grid lines, for the incremental tile walk below.
__device__ __forceinline__ void tileTables(const PmeParams& P, const int* org, const int* ext, int* xo, int* yo, int* zo) {
    for (int i = threadIdx.x; i < ext[0]; i += blockDim.x) xo[i] = wrapIndex(org[0] + i, P.gx) * P.gy * P.gz;
    for (int i = threadIdx.x; i < ext[1]; i += blockDim.x) yo[i] = wrapIndex(org[1] + i, P.gy) * P.gz;
    for (int i = threadIdx.x; i < ext[2]; i += blockDim.x) zo[i] = wrapIndex(org[2] + i, P.gz);
}

// Visits tile points t = threadIdx.x, +blockDim.x, ... with their global grid index, carrying (ix, iy, iz) along
// instead of dividing t by the runtime extents at every point.
template<typename F>
__device__ __forceinline__ void tileWalk(const int* ext, const int* xo, const int* yo, const int* zo, F body) {
    const int EY = ext[1], EZ = ext[2], size = ext[0] * EY * EZ;
    int iz = threadIdx.x % EZ, r = threadIdx.x / EZ, iy = r % EY, ix = r / EY;
    const int sz = blockDim.x % EZ, r2 = blockDim.x / EZ, sy = r2 % EY, sx = r2 / EY;
    for (int t = threadIdx.x; t < size; t += blockDim.x) {
        body(t, xo[ix] + yo[iy] + zo[iz]);
        iz += sz; int c = iz >= EZ; if (c) iz -= EZ;
        iy += sy + c; c = iy >= EY; if (c) iy -= EY;
        ix += sx + c;
    }
}

// The gather's halo load: like tileWalk, but each thread issues U global loads before storing any of them.
template<int U>
__device__ __forceinline__ void tileLoadBatched(const int* ext, const int* xo, const int* yo, const int* zo,
                                                const float* __restrict__ phi, float* tile) {
    const int EY = ext[1], EZ = ext[2], size = ext[0] * EY * EZ;
    int iz = threadIdx.x % EZ, r = threadIdx.x / EZ, iy = r % EY, ix = r / EY;
    const int sz = blockDim.x % EZ, r2 = blockDim.x / EZ, sy = r2 % EY, sx = r2 / EY;
    for (int t0 = threadIdx.x; t0 < size; t0 += U * blockDim.x) {
        int g[U];
        float v[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            g[u] = -1;
            if (t0 + u * (int) blockDim.x < size) g[u] = xo[ix] + yo[iy] + zo[iz];
            iz += sz; int c = iz >= EZ; if (c) iz -= EZ;
            iy += sy + c; c = iy >= EY; if (c) iy -= EY;
            ix += sx + c;
        }
#pragma unroll
        for (int u = 0; u < U; u++) v[u] = g[u] >= 0 ? __ldg(phi + g[u]) : 0.f;
#pragma unroll
        for (int u = 0; u < U; u++) if (g[u] >= 0) tile[t0 + u * blockDim.x] = v[u];
    }
}

// A tile's atoms: up to 4 contiguous ranges of the VroommNB sort (one per column of the group, this slab's z bins).
struct TileAtoms { int start[4], count[4], total; };
__device__ __forceinline__ TileAtoms tileAtoms(const PmeTile& T, const int* __restrict__ keyStart) {
    TileAtoms A;
    A.total = 0;
    const int g = blockIdx.x / T.nslab, slab = blockIdx.x % T.nslab, gxi = g % T.ngx, gyi = g / T.ngx;
    const int z0 = slab * T.slabBins, z1 = min((slab + 1) * T.slabBins, T.nzb);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int dx = k & 1, dy = k >> 1, cx = gxi * T.cg + dx, cy = gyi * T.cg + dy;
        int a = 0, b = 0;
        if (dx < T.cg && dy < T.cg && cx < T.ncx && cy < T.ncy) {
            const int col = cy * T.ncx + cx;
            a = keyStart[col * T.nzb + z0]; b = keyStart[col * T.nzb + z1];
        }
        A.start[k] = a; A.count[k] = b - a; A.total += b - a;
    }
    return A;
}
__device__ __forceinline__ int tileAtom(const TileAtoms& A, int j) {
#pragma unroll
    for (int k = 0; k < 4; k++) { if (j < A.count[k]) return A.start[k] + j; j -= A.count[k]; }
    return 0;
}

template<int ORDER>
__device__ __forceinline__ int tileBounds(const PmeParams& P, const PmeTile& T, const float4* __restrict__ sPos,
                                           const TileAtoms& A, int* org, int* ext) {
    __shared__ int lo[3], hi[3];
    if (A.total == 0) return 0;
    if (threadIdx.x < 3) { lo[threadIdx.x] = 1 << 30; hi[threadIdx.x] = -(1 << 30); }
    __syncthreads();
    int l[3] = {1 << 30, 1 << 30, 1 << 30}, h[3] = {-(1 << 30), -(1 << 30), -(1 << 30)};
    for (int j = threadIdx.x; j < A.total; j += blockDim.x) {
        const int s = tileAtom(A, j);
        int b[3]; float wd[3];
        gridCoords(P, sPos[s], b, wd);
        for (int d = 0; d < 3; d++) { l[d] = min(l[d], b[d]); h[d] = max(h[d], b[d]); }
    }
    for (int d = 0; d < 3; d++) { atomicMin(&lo[d], l[d]); atomicMax(&hi[d], h[d]); }
    __syncthreads();
    for (int d = 0; d < 3; d++) { org[d] = lo[d] - (ORDER - 1); ext[d] = hi[d] - lo[d] + ORDER; }
    return ext[0] * ext[1] * ext[2] <= T.maxSize ? 1 : 2;   // 2: tile too big, use global memory (not expected)
}

template<int ORDER>
__global__ void spreadCharges(PmeParams P, PmeTile T, const int* __restrict__ keyStart, const float4* __restrict__ sPos,
                              float* __restrict__ grid, int* __restrict__ tileBox) {
    extern __shared__ int tileFixed[];
    int org[3], ext[3];
    const TileAtoms A = tileAtoms(T, keyStart);
    const int mode = tileBounds<ORDER>(P, T, sPos, A, org, ext);
    if ((T.variant & 2) && threadIdx.x == 0) {   // for gatherForces: same positions, same tiles
        int* b = tileBox + 12 * blockIdx.x;
        b[0] = mode;
        if (mode) for (int d = 0; d < 3; d++) { b[3 + d] = org[d]; b[6 + d] = ext[d]; }
    }
    if (mode == 0) return;
    const bool shared = mode == 1;
    const int size = ext[0] * ext[1] * ext[2], EY = ext[1], EZ = ext[2];
    __shared__ int xo[TILE_AXIS_MAX], yo[TILE_AXIS_MAX], zo[TILE_AXIS_MAX];
    const bool walk = (T.variant & 1) && max(ext[0], max(EY, EZ)) <= TILE_AXIS_MAX;
    if (shared) for (int t = threadIdx.x; t < size; t += blockDim.x) tileFixed[t] = 0;
    if (shared && walk) tileTables(P, org, ext, xo, yo, zo);
    __syncthreads();
    // thread per atom; the lanes of a warp take atoms ~N/32 apart in the (z-sorted) order, so they
    // rarely share a base grid point -- the only way their shared-memory atomics can collide
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    const int N = A.total, stride = (N + 31) / 32;
    for (int q = warp; q < stride; q += nwarps) {
        const int j = lane * stride + q;
        if (j >= N) continue;
        const float4 p = sPos[tileAtom(A, j)];
        if (p.w == 0.f) continue;
        int bb[3]; float ww[3];
        gridCoords(P, p, bb, ww);
        const int bx = bb[0], by = bb[1], bz = bb[2];
        const float wx = ww[0], wy = ww[1], wz = ww[2];
        float tx[ORDER], ty[ORDER], tz[ORDER];
        bspline<ORDER, false>(wx, tx, nullptr); bspline<ORDER, false>(wy, ty, nullptr); bspline<ORDER, false>(wz, tz, nullptr);
        const int lx = bx - (ORDER - 1) - org[0], ly = by - (ORDER - 1) - org[1], lz = bz - (ORDER - 1) - org[2];
#pragma unroll
        for (int a = 0; a < ORDER; a++) {
            const float qa = p.w * tx[a];
#pragma unroll
            for (int b = 0; b < ORDER; b++) {
                const float qab = qa * ty[b];
                if (shared) {
                    int* row = tileFixed + ((lx + a) * EY + ly + b) * EZ + lz;
                    const float qs = qab * TILE_SCALE;
#pragma unroll
                    for (int c = 0; c < ORDER; c++) atomicAdd(row + c, __float2int_rn(qs * tz[c]));
                }
                else {
                    const int gx = wrapIndex(bx - (ORDER - 1) + a, P.gx), gy = wrapIndex(by - (ORDER - 1) + b, P.gy);
                    for (int c = 0; c < ORDER; c++)
                        atomicAdd(grid + ((size_t) gx * P.gy + gy) * P.gz + wrapIndex(bz - (ORDER - 1) + c, P.gz), qab * tz[c]);
                }
            }
        }
    }
    __syncthreads();
    if (!shared) return;
    if (walk) {
        tileWalk(ext, xo, yo, zo, [&](int t, int g) {
            const int iv = tileFixed[t];
            if (iv != 0) atomicAdd(grid + g, iv * (1.0f / TILE_SCALE));
        });
        return;
    }
    for (int t = threadIdx.x; t < size; t += blockDim.x) {
        const int iv = tileFixed[t];
        if (iv == 0) continue;
        const float v = iv * (1.0f / TILE_SCALE);
        const int iz = t % EZ, iy = (t / EZ) % EY, ix = t / (EZ * EY);
        const int gx = wrapIndex(org[0] + ix, P.gx), gy = wrapIndex(org[1] + iy, P.gy), gz = wrapIndex(org[2] + iz, P.gz);
        atomicAdd(grid + ((size_t) gx * P.gy + gy) * P.gz + gz, v);
    }
}

// Multiplies the half spectrum by 2 G(k) so the inverse transform yields dE/dQ on the grid;
// E = sum over the full spectrum of G |S|^2 (half-spectrum planes counted twice).
template<bool ENERGY>
__global__ void convolve(int total, int nzh, int gz, const float* __restrict__ pref, cufftComplex* __restrict__ data,
                         double* __restrict__ energy) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (t < total) {
        const float g = pref[t];
        cufftComplex c = data[t];
        if (ENERGY) {
            const int mz = t % nzh;
            const float wgt = (mz == 0 || (gz % 2 == 0 && mz == gz / 2)) ? 1.f : 2.f;
#ifndef CP_COUNT_PAIRS
            e = (double) (wgt * g * (c.x * c.x + c.y * c.y));
#endif
        }
        c.x *= 2.f * g; c.y *= 2.f * g;
        data[t] = c;
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e);
    }
}

template<int ORDER>
__global__ void gatherForces(PmeParams P, PmeTile T, const int* __restrict__ keyStart, const float4* __restrict__ sPos,
                             const int* __restrict__ sInt, const float* __restrict__ phi, unsigned long long* __restrict__ force,
                             const int* __restrict__ tileBox) {
    extern __shared__ float tileGrid[];
    int org[3], ext[3], mode;
    const TileAtoms A = tileAtoms(T, keyStart);
    if (T.variant & 2) {
        const int* b = tileBox + 12 * blockIdx.x;
        mode = b[0];
        if (mode) for (int d = 0; d < 3; d++) { org[d] = b[3 + d]; ext[d] = b[6 + d]; }
    }
    else mode = tileBounds<ORDER>(P, T, sPos, A, org, ext);
    if (mode == 0) return;
    if (mode == 2) {   // global fallback: a full-grid "tile" read with wrapped indices below
        org[0] = org[1] = org[2] = 0; ext[0] = P.gx; ext[1] = P.gy; ext[2] = P.gz;
    }
    const float* __restrict__ src = mode == 1 ? tileGrid : phi;
    const int size = ext[0] * ext[1] * ext[2], EY = ext[1], EZ = ext[2];
    __shared__ int xo[TILE_AXIS_MAX], yo[TILE_AXIS_MAX], zo[TILE_AXIS_MAX];
    const bool walk = mode == 1 && (T.variant & 1) && max(ext[0], max(EY, EZ)) <= TILE_AXIS_MAX;
    if (walk) {
        tileTables(P, org, ext, xo, yo, zo);
        __syncthreads();
        if (T.variant & 4) tileLoadBatched<4>(ext, xo, yo, zo, phi, tileGrid);
        else tileWalk(ext, xo, yo, zo, [&](int t, int g) { tileGrid[t] = phi[g]; });
    }
    for (int t = threadIdx.x; t < size && mode == 1 && !walk; t += blockDim.x) {
        const int iz = t % EZ, iy = (t / EZ) % EY, ix = t / (EZ * EY);
        const int gx = wrapIndex(org[0] + ix, P.gx), gy = wrapIndex(org[1] + iy, P.gy), gz = wrapIndex(org[2] + iz, P.gz);
        tileGrid[t] = phi[((size_t) gx * P.gy + gy) * P.gz + gz];
    }
    __syncthreads();
    for (int j = threadIdx.x; j < A.total; j += blockDim.x) {
        const int s = tileAtom(A, j);
        const float4 p = sPos[s];
        if (p.w == 0.f) continue;
        int bb[3]; float ww[3];
        gridCoords(P, p, bb, ww);
        const int bx = bb[0], by = bb[1], bz = bb[2];
        const float wx = ww[0], wy = ww[1], wz = ww[2];
        float tx[ORDER], ty[ORDER], tz[ORDER], dx[ORDER], dy[ORDER], dz[ORDER];
        bspline<ORDER, true>(wx, tx, dx); bspline<ORDER, true>(wy, ty, dy); bspline<ORDER, true>(wz, tz, dz);
        const int lx = bx - (ORDER - 1) - org[0], ly = by - (ORDER - 1) - org[1], lz = bz - (ORDER - 1) - org[2];
        float fx = 0, fy = 0, fz = 0;
#pragma unroll
        for (int a = 0; a < ORDER; a++) {
#pragma unroll
            for (int b = 0; b < ORDER; b++) {
                float sv = 0, sz = 0;
                if (mode == 1) {
                    const float* row = src + ((lx + a) * EY + ly + b) * EZ + lz;
#pragma unroll
                    for (int c = 0; c < ORDER; c++) { const float v = row[c]; sv += v * tz[c]; sz += v * dz[c]; }
                }
                else {
                    const int gx = wrapIndex(bx - (ORDER - 1) + a, P.gx), gy = wrapIndex(by - (ORDER - 1) + b, P.gy);
#pragma unroll
                    for (int c = 0; c < ORDER; c++) {
                        const float v = src[((size_t) gx * P.gy + gy) * P.gz + wrapIndex(bz - (ORDER - 1) + c, P.gz)];
                        sv += v * tz[c]; sz += v * dz[c];
                    }
                }
                fx += dx[a] * ty[b] * sv; fy += tx[a] * dy[b] * sv; fz += tx[a] * ty[b] * sz;
            }
        }
        // F = -q sum_d (dE/du_d) n_d grad s_d,  grad s1 = (R0, R1, R2), grad s2 = (0, R3, R4), grad s3 = (0, 0, R5)
        const float g1 = fx * P.gx, g2 = fy * P.gy, g3 = fz * P.gz;
        addFixed(force, sInt[s], P.padded, make_float3(-p.w * g1 * P.R[0], -p.w * (g1 * P.R[1] + g2 * P.R[3]),
                                                       -p.w * (g1 * P.R[2] + g2 * P.R[4] + g3 * P.R[5])));
    }
}

// B-spline weights of the given order at fractional offset 0, in OpenMM's ordering: data[j] = M_order(order-1-j).
vector<double> bsplineAtZero(int order) {
    vector<double> data(order, 0.0);
    data[1] = 0; data[0] = 1;
    for (int k = 3; k < order; k++) {
        const double div = 1.0 / (k - 1);
        data[k - 1] = 0;
        for (int j = 1; j < k - 1; j++) data[k - j - 1] = div * (j * data[k - j - 2] + (k - j) * data[k - j - 1]);
        data[0] = div * data[0];
    }
    const double div = 1.0 / (order - 1);
    data[order - 1] = 0;
    for (int j = 1; j < order - 1; j++) data[order - j - 1] = div * (j * data[order - j - 2] + (order - j) * data[order - j - 1]);
    data[0] = div * data[0];
    return data;
}

// |b(m)|^2 for one dimension (Essmann); zeros (odd orders at Nyquist) replaced by the neighbours' mean.
vector<double> bsplineModuli(int n, int order) {
    const vector<double> data = bsplineAtZero(order);
    vector<double> mod(n);
    for (int m = 0; m < n; m++) {
        double sr = 0, si = 0;
        for (int j = 0; j < order; j++) { const double a = 2 * M_PI * m * j / n; sr += data[j] * cos(a); si += data[j] * sin(a); }
        mod[m] = sr * sr + si * si;
    }
    vector<double> fixed = mod;
    for (int m = 0; m < n; m++) if (mod[m] < 1e-7) fixed[m] = 0.5 * (mod[(m - 1 + n) % n] + mod[(m + 1) % n]);
    return fixed;
}

// The stencil power averaged over the fractional position w in [0, 1) of a particle in its cell,
// D(m) = <|sum_j M_p(w + j) e^(2 pi i m j/n)|^2>_w. The average of two shifted B-splines' product is
// their autocorrelation M_2p, so D(m) = sum_d M_2p(p + d) cos(2 pi m d/n), d = -(p-1)..p-1
// (= sum_a sinc^2p(pi (m/n + a)) > 0, odd orders included).
vector<double> bsplinePower(int n, int order) {
    const vector<double> data = bsplineAtZero(2 * order);   // data[j] = M_2p(2p-1-j)
    vector<double> mod(n);
    for (int m = 0; m < n; m++) {
        double s = 0;
        for (int j = 0; j < 2 * order - 1; j++) s += data[j] * cos(2 * M_PI * m * (order - 1 - j) / n);
        mod[m] = s;
    }
    return mod;
}

// box[9] = a, b, c (reduced form: a = (ax,0,0), b = (bx,by,0), c = (cx,cy,cz)); R = rows of H^-1:
// s1 = R0 x + R1 y + R2 z, s2 = R3 y + R4 z, s3 = R5 z
void inverseBox(const double* box, double* R) {
    const double ax = box[0], bx = box[3], by = box[4], cx = box[6], cy = box[7], cz = box[8];
    R[0] = 1 / ax; R[1] = -bx / (ax * by); R[2] = (bx * cy - cx * by) / (ax * by * cz);
    R[3] = 1 / by; R[4] = -cy / (by * cz); R[5] = 1 / cz;
}

// The influence function on the GPU, in double precision.
struct InfluenceArgs { double R[6], V, dk, kTable; int gx, gy, gz, nzh, nH; };
__global__ void buildInfluence(InfluenceArgs A, const double* __restrict__ bx, const double* __restrict__ by,
                               const double* __restrict__ bz, const double* __restrict__ tableH, float* __restrict__ pref) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= A.gx * A.gy * A.nzh) return;
    const int mz = t % A.nzh, my = (t / A.nzh) % A.gy, mx = t / (A.nzh * A.gy);
    const double m1 = mx <= A.gx / 2 ? mx : mx - A.gx, m2 = my <= A.gy / 2 ? my : my - A.gy, m3 = mz;
    const double kx = 2 * M_PI * m1 * A.R[0], ky = 2 * M_PI * (m1 * A.R[1] + m2 * A.R[3]), kz = 2 * M_PI * (m1 * A.R[2] + m2 * A.R[4] + m3 * A.R[5]);
    const double k2 = kx * kx + ky * ky + kz * kz, k = sqrt(k2);
    double g = 0;
    if (k2 > 0 && k < A.kTable) {
        const double u = k / A.dk;
        const int a = min((int) u, A.nH - 2);
        const double H = tableH[a] + (u - a) * (tableH[a + 1] - tableH[a]);
        g = ONE_4PI_EPS0 / (2 * A.V) * 4 * M_PI / k2 * H / (bx[mx] * by[my] * bz[mz]);
    }
    pref[t] = (float) g;
}

} // namespace

#endif
