// Pair search and tl2 tile lists: triclinic image ranges (triRanges), outer lists (buildTileLists), inner lists
// (pruneTiles), per-step positions in the frozen order (clGather, tl2Gather with the guaranteed-mode triggers), and
// the post-sort refresh (tl2Refresh).
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_TILELISTS_CUH_
#define VROOMMNB_KERNELS_TILELISTS_CUH_

#include "common.cuh"

namespace {

// Pair search for triclinic boxes (pairKernelSub's traversal, shared by pairKernel2 and buildTileLists): every image
// ix a + iy b + iz c of every column within reach (sqrt(P.rc2)) of the chunk box, keeping columns with an index >= col
// and, in the chunk's own column, atoms sorted after the chunk (chEnd), so each pair is found once, from the lower column
// / sorted index. The chunk's own atoms at the zero shift are left to the caller; at a nonzero shift (a sparse chunk can
// span the box) they are included for the images on one side, (iz, iy, ix) > 0 lexicographically, so each wrapped pair
// inside the chunk is found once: (i, j, s) and (j, i, s) are the two distinct images +-s. f(js, je, ix, iy, iz) gets each sorted-index range; the
// column visits are dealt round-robin to the chunk's split parts. All warp-uniform.
template<class F>
__device__ __forceinline__ void triRanges(const Params& P, int col, int chStart, int chEnd, int part, float xmin, float xmax, float ymin, float ymax,
                                          float zmin, float zmax, const int* __restrict__ keyStart, F&& f) {
    const float rc = sqrtf(P.rc2);
    int visit = 0;
    for (int iz = -1; iz <= 1; iz++) {
        const float Sz = iz * P.L[2];
        if (zmax + rc - Sz < 0.f || zmin - rc - Sz >= P.L[2]) continue;
        for (int iy = -1; iy <= 1; iy++) {
            const float Sy = iy * P.L[1] + iz * P.cy, Sx = iy * P.bx + iz * P.cx;
            const float ylo = ymin - rc - Sy, yhi = ymax + rc - Sy;
            if (yhi < 0.f || ylo >= P.L[1]) continue;
            const int jy0 = max(0, (int) floorf(ylo / P.hy)), jy1 = min(P.ncy - 1, (int) floorf(yhi / P.hy));
            for (int jy = jy0; jy <= jy1; jy++) {
                const float clo = jy * P.hy + Sy, chi = clo + P.hy;
                const float gy = fmaxf(0.f, fmaxf(clo - ymax, ymin - chi));
                if (gy * gy >= P.rc2) continue;
                const float xr = sqrtf(P.rc2 - gy * gy), xlo = xmin - xr - Sx, xhi = xmax + xr - Sx;
                const int ix1 = (int) floorf(xhi / P.L[0]);
                for (int ix = (int) floorf(xlo / P.L[0]); ix <= ix1; ix++) {
                    const int jx0 = max(0, (int) floorf((xlo - ix * P.L[0]) / P.hx));
                    const int jx1 = min(P.ncx - 1, (int) floorf((xhi - ix * P.L[0]) / P.hx));
                    for (int jx = jx0; jx <= jx1; jx++) {
                        const int jcol = jy * P.ncx + jx;
                        if (jcol < col) continue;
                        const float xl = jx * P.hx + ix * P.L[0] + Sx, xh = xl + P.hx;
                        const float gx = fmaxf(0.f, fmaxf(xl - xmax, xmin - xh));
                        const float g2 = gx * gx + gy * gy;
                        if (g2 >= P.rc2) continue;
                        if (visit++ % P.split != part) continue;
                        const float zr = sqrtf(P.rc2 - g2), zl = zmin - zr - Sz, zh = zmax + zr - Sz;
                        if (zh < 0.f || zl >= P.L[2]) continue;
                        const int colStart = keyStart[jcol * P.nzb], colEnd = keyStart[(jcol + 1) * P.nzb];
                        int js = zl <= 0.f ? colStart : keyStart[jcol * P.nzb + zbinOf(P, zl)];
                        const int je = zh >= P.L[2] ? colEnd : keyStart[jcol * P.nzb + zbinOf(P, zh) + 1];
                        if (jcol == col) js = max(js, (iz > 0 || (iz == 0 && (iy > 0 || (iy == 0 && ix > 0)))) ? chStart : chEnd);
                        if (je > js) f(js, je, ix, iy, iz);
                    }
                }
            }
        }
    }
}

// Spill buffer for in-graph rebuilds (the host cannot retry them): tiles of a warp's list beyond its capacity go here, one
// spill tile (up to 32 entries of one chunk) per overflowing 32-candidate batch: hdr[t] = (chunk, entries), ent[32 t ..].
// pairKernel2's extra blocks process them. cnt (reset with each in-graph rebuild's decision) counts the tiles asked for;
// past cap the tiles are lost and the sticky overflow counter and the host-mapped flag are raised.
struct SpillBuf { int2* hdr = nullptr; int* ent = nullptr; int* cnt = nullptr; int cap = 0; volatile int* hostFlag = nullptr; };

// One 32-candidate batch of a warp's list (all lanes): the kept entries (ballot m) go to out[cnt ..) below the capacity
// tCap, the rest to the spill buffer; cnt advances by all of them.
__device__ __forceinline__ void listAppend(bool keep, unsigned int m, unsigned int below, int lane, int& cnt, int* out, int tCap,
                                           int packed, const SpillBuf& sp, int w, int* overflow) {
    const int n = __popc(m);
    if (keep) { const int q = cnt + __popc(m & below); if (q < tCap) out[q] = packed; }
    if (sp.hdr && cnt + n > tCap) {
        const int first = max(tCap - cnt, 0);   // batch rank of the first entry that does not fit
        int t = lane == 0 ? atomicAdd(sp.cnt, 1) : 0;
        t = __shfl_sync(0xffffffffu, t, 0);
        if (t < sp.cap) {
            if (keep) { const int r = __popc(m & below); if (r >= first) sp.ent[(size_t) t * 32 + r - first] = packed; }
            if (lane == 0) sp.hdr[t] = make_int2(w, n - first);
        }
        else if (lane == 0) { if (overflow) atomicAdd(overflow, 1); if (sp.hostFlag) *sp.hostFlag = 1; }
    }
    cnt += n;
}

// Tile-list candidates (tl2's outer lists): pairKernel2's traversal (its stencil, z ranges, periodic wraps, box filter;
// part 0 starts with the chunk's own atoms 1..), built latency-first: lane k takes stencil entry part + k * split and
// computes its (up to three) ranges with independent loads, then the warp streams each range slot's concatenation 32
// atoms at a time (segment of each element by binary search over the lane-held prefix sums).
__global__ void __launch_bounds__(32 * WARPS) buildTileLists(Params P, const int2* __restrict__ chunk, const int* __restrict__ chunkCol,
        const int* __restrict__ numChunks, const int* __restrict__ keyStart, const float4* __restrict__ sPos,
        int* __restrict__ tList, int* __restrict__ tCnt, int tCap, int* __restrict__ overflow = nullptr, const int* __restrict__ cond = nullptr,
        SpillBuf sp = SpillBuf()) {
    if (cond && !*cond) return;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int wg = blockIdx.x * WARPS + wib, w = wg / P.split, part = wg - w * P.split;
    if (w >= *numChunks) return;
    const int2 ch = chunk[w];
    const bool vi = lane < IC && ch.x + lane < ch.y;
    const float4 pi = vi ? sPos[ch.x + lane] : make_float4(0, 0, 0, 0);
    const float xmin = warpMin(vi ? pi.x : 1e30f), xmax = warpMax(vi ? pi.x : -1e30f);
    const float ymin = warpMin(vi ? pi.y : 1e30f), ymax = warpMax(vi ? pi.y : -1e30f);
    const float zmin = warpMin(vi ? pi.z : 1e30f), zmax = warpMax(vi ? pi.z : -1e30f);
    const int col = chunkCol[w], cx = col % P.ncx, cy = col / P.ncx;
    if (P.tri) {   // triclinic: one range at a time, warp-serial (rebuilds only); part 0 starts with the chunk's own atoms
        int* out = tList + (size_t) wg * tCap;
        int cnt = 0;
        const unsigned int below = (1u << lane) - 1u;
        auto add = [&](int js, int je, int ix, int iy, int iz) {
            const float3 sh = imageShift(P, ix, iy, iz);
            const unsigned int code = imageCode(ix, iy, iz) << SHIFT_BITS;
            for (int t0 = js; t0 < je; t0 += 32) {
                const int j = t0 + lane;
                bool keep = false;
                if (j < je) {
                    const float4 pj = sPos[j];
                    const float gx = fmaxf(0.f, fmaxf(xmin - (pj.x + sh.x), (pj.x + sh.x) - xmax));
                    const float gy = fmaxf(0.f, fmaxf(ymin - (pj.y + sh.y), (pj.y + sh.y) - ymax));
                    const float gz = fmaxf(0.f, fmaxf(zmin - (pj.z + sh.z), (pj.z + sh.z) - zmax));
                    keep = gx * gx + gy * gy + gz * gz < P.rc2;
                }
                const unsigned int m = __ballot_sync(0xffffffffu, keep);
                listAppend(keep, m, below, lane, cnt, out, tCap, (int) (code | (unsigned int) j), sp, w, overflow);
            }
        };
        if (part == 0) add(ch.x + 1, ch.y, 0, 0, 0);
        triRanges(P, col, ch.x, ch.y, part, xmin, xmax, ymin, ymax, zmin, zmax, keyStart, add);
        if (lane == 0) { tCnt[wg] = cnt <= tCap ? cnt : sp.hdr ? tCap : -1; if (!sp.hdr && overflow && cnt > tCap) atomicAdd(overflow, 1); }
        return;
    }
    int sa[3] = {0, 0, 0}, sl[3] = {0, 0, 0};
    unsigned int sc[3] = {0, 0, 0};
    const int s = part + lane * P.split;
    if (s < P.nstencil) {
        const int dx = P.stencil[2 * s], dy = P.stencil[2 * s + 1];
        int jx = cx + dx, jy = cy + dy, ix = 0, iy = 0;
        if (jx < 0) { jx += P.ncx; ix = -1; } else if (jx >= P.ncx) { jx -= P.ncx; ix = 1; }
        if (jy < 0) { jy += P.ncy; iy = -1; } else if (jy >= P.ncy) { jy -= P.ncy; iy = 1; }
        const bool self = (dx == 0 && dy == 0);
        float zReach = sqrtf(P.rc2);
        bool use = true;
        if (!self) {
            float lo = jx * P.hx + ix * P.L[0], hi = lo + P.hx, gx = fmaxf(0.f, fmaxf(lo - xmax, xmin - hi));
            lo = jy * P.hy + iy * P.L[1]; hi = lo + P.hy; float gy = fmaxf(0.f, fmaxf(lo - ymax, ymin - hi));
            const float g2 = gx * gx + gy * gy;
            use = g2 < P.rc2;
            zReach = sqrtf(fmaxf(P.rc2 - g2, 0.f));
        }
        if (use) {
            const int jcol = jy * P.ncx + jx, colStart = keyStart[jcol * P.nzb], colEnd = keyStart[(jcol + 1) * P.nzb];
            const float zlo = zmin - zReach, zhi = zmax + zReach;
            const int a = self ? ch.x : keyStart[jcol * P.nzb + zbinOf(P, fmaxf(zlo, 0.f))];
            const int b = (zhi >= P.L[2]) ? colEnd : keyStart[jcol * P.nzb + zbinOf(P, zhi) + 1];
            if (self) { sa[0] = ch.x + 1; sl[0] = max(0, b - ch.x - 1); sc[0] = imageCode(0, 0, 0); }
            else if (b > a) { sa[0] = a; sl[0] = b - a; sc[0] = imageCode(ix, iy, 0); }
            if (zlo < 0) {
                const int a2 = keyStart[jcol * P.nzb + zbinOf(P, zlo + P.L[2])];
                if (colEnd > a2) { sa[1] = a2; sl[1] = colEnd - a2; sc[1] = imageCode(ix, iy, -1); }
            }
            if (!self && zhi >= P.L[2]) {
                const int b3 = keyStart[jcol * P.nzb + zbinOf(P, zhi - P.L[2]) + 1];
                if (b3 > colStart) { sa[2] = colStart; sl[2] = b3 - colStart; sc[2] = imageCode(ix, iy, 1); }
            }
        }
    }
    int* out = tList + (size_t) wg * tCap;
    int cnt = 0;
    const unsigned int below = (1u << lane) - 1u;
#pragma unroll
    for (int slot = 0; slot < 3; slot++) {
        const float3 sh = decodeShift(P, (int) sc[slot]);
        int incl = sl[slot];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
        const int total = __shfl_sync(0xffffffffu, incl, 31);
        for (int base = 0; base < total; base += 32) {
            const int e = base + lane;
            int lo = 0;   // first lane whose inclusive prefix exceeds e
#pragma unroll
            for (int step = 16; step; step >>= 1) { const int v = __shfl_sync(0xffffffffu, incl, lo + step - 1); if (v <= e) lo += step; }
            const int ga = __shfl_sync(0xffffffffu, sa[slot], lo), gl = __shfl_sync(0xffffffffu, sl[slot], lo), gi = __shfl_sync(0xffffffffu, incl, lo);
            const unsigned int gc = __shfl_sync(0xffffffffu, sc[slot], lo);
            const float tx = __shfl_sync(0xffffffffu, sh.x, lo), ty = __shfl_sync(0xffffffffu, sh.y, lo), tz = __shfl_sync(0xffffffffu, sh.z, lo);
            bool keep = false;
            int j = 0;
            if (e < total) {
                j = ga + e - (gi - gl);
                const float4 pj = sPos[j];
                const float gx = fmaxf(0.f, fmaxf(xmin - (pj.x + tx), (pj.x + tx) - xmax));
                const float gy = fmaxf(0.f, fmaxf(ymin - (pj.y + ty), (pj.y + ty) - ymax));
                const float gz = fmaxf(0.f, fmaxf(zmin - (pj.z + tz), (pj.z + tz) - zmax));
                keep = gx * gx + gy * gy + gz * gz < P.rc2;
            }
            const unsigned int m = __ballot_sync(0xffffffffu, keep);
            listAppend(keep, m, below, lane, cnt, out, tCap, (int) ((gc << SHIFT_BITS) | (unsigned int) j), sp, w, overflow);
        }
    }
    if (lane == 0) { tCnt[wg] = cnt <= tCap ? cnt : sp.hdr ? tCap : -1; if (!sp.hdr && overflow && cnt > tCap) atomicAdd(overflow, 1); }
}

// Two-level tile lists (VROOMMNB_ALGO=tl2): the outer list (buildTileLists at cutoff + skin, positions frozen in sorted
// order between rebuilds) re-tested at the current positions: an entry stays if any chunk atom is within rin of it. The
// first selfN entries (the chunk's own atoms, which lead part 0's first tile) are always kept, in order.
__global__ void __launch_bounds__(32 * WARPS) pruneTiles(Params P, float rin2, const int2* __restrict__ chunk,
        const int* __restrict__ numChunks, const float4* __restrict__ pos, const int* __restrict__ oList,
        const int* __restrict__ oCnt, int tCap, int* __restrict__ iList, int* __restrict__ iCnt,
        const int* __restrict__ ctl = nullptr, float4* __restrict__ refP = nullptr) {
    if (ctl && !(ctl[0] | ctl[1])) return;   // guaranteed mode: prune only when a pair could have closed the inner skin
    __shared__ float4 sI[WARPS][IC];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int wg = blockIdx.x * WARPS + wib, w = wg / P.split, part = wg - w * P.split;
    if (w >= *numChunks) return;
    const int2 ch = chunk[w];
    const int nI = ch.y - ch.x;
    if (lane < IC) sI[wib][lane] = lane < nI ? pos[ch.x + lane] : make_float4(1e30f, 1e30f, 1e30f, 0);
    if (refP && part == 0 && lane < nI) refP[ch.x + lane] = pos[ch.x + lane];
    __syncwarp();
    const int cnt = oCnt[wg], selfN = part == 0 ? nI - 1 : 0;
    const int* in = oList + (size_t) wg * tCap;
    int* out = iList + (size_t) wg * tCap;
    const unsigned int below = (1u << lane) - 1u;
    int kept = 0;
    for (int t0 = 0; t0 < cnt; t0 += 32) {
        const int e = t0 + lane;
        bool keep = false;
        unsigned int packed = 0;
        if (e < cnt) {
            packed = (unsigned int) in[e];
            if (e < selfN) keep = true;
            else {
                const float3 sh = decodeShift(P, (int) (packed >> SHIFT_BITS));
                float4 pj = pos[packed & ((1u << SHIFT_BITS) - 1)];
                pj.x += sh.x; pj.y += sh.y; pj.z += sh.z;
                float m = 1e30f;
#pragma unroll
                for (int k = 0; k < IC; k++) {
                    const float4 pi = sI[wib][k];
                    const float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                    m = fminf(m, dx * dx + dy * dy + dz * dz);
                }
                keep = m < rin2;
            }
        }
        const unsigned int b = __ballot_sync(0xffffffffu, keep);
        if (keep) out[kept + __popc(b & below)] = (int) packed;
        kept += __popc(b);
    }
    if (lane == 0) iCnt[wg] = kept;
}

// per step: positions in the frozen sorted order, consistent with the build's images
__global__ void clGather(Params P, const float4* __restrict__ posq, const int* __restrict__ sInt, const int* __restrict__ atomIndex,
                         const float* __restrict__ charge, const float4* __restrict__ off, float4* __restrict__ cpos) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= P.n) return;
    const int i = sInt[s];
    const float4 p = posq[i], o = off[s];
    cpos[s] = make_float4(p.x + o.x, p.y + o.y, p.z + o.z, charge[atomIndex[i]]);
}

// tl2 guaranteed mode. ctl: [0] prune now, [1] rebuild now, [2] rebuild requested by the host, [3] block counter,
// [4] sticky list overflow, [5] rebuilds, [6] prunes (statistics), [7] jump flag, [8] spill tiles (reset by a rebuild's decision).
__device__ __forceinline__ void top2(float& a1, float& a2, float b1, float b2) {
    const float hi = fmaxf(a1, b1), lo = fmaxf(fminf(a1, b1), fmaxf(a2, b2)); a1 = hi; a2 = lo;
}
__device__ __forceinline__ void top2Warp(float& a1, float& a2) {
    for (int o = 16; o; o >>= 1) top2(a1, a2, __shfl_xor_sync(0xffffffffu, a1, o), __shfl_xor_sync(0xffffffffu, a2, o));
}
// Positions in the frozen order (as clGather), each atom's displacement since the last prune and the last rebuild;
// the two largest of each decide this step: a pair outside a list built with skin s can only come within the cutoff
// once two atoms have together moved more than s. The last block to finish sets the flags.
__global__ void __launch_bounds__(256) tl2Gather(Params P, const float4* __restrict__ posq, const int* __restrict__ sInt,
        const int* __restrict__ atomIndex, const float* __restrict__ charge, const float4* __restrict__ off, float4* __restrict__ cpos,
        const float4* __restrict__ refP, const float4* __restrict__ refB, float4* __restrict__ part, int* __restrict__ ctl,
        float skinIn, float skinOut) {
    __shared__ float4 wv[8];
    __shared__ bool last;
    const int s = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    float a1 = 0.f, a2 = 0.f, b1 = 0.f, b2 = 0.f;
    if (s < P.n) {
        const int i = sInt[s];
        const float4 p = posq[i], o = off[s];
        const float4 c = make_float4(p.x + o.x, p.y + o.y, p.z + o.z, charge[atomIndex[i]]);
        cpos[s] = c;
        const float4 rp = refP[s], rb = refB[s];
        a1 = sqrtf((c.x - rp.x) * (c.x - rp.x) + (c.y - rp.y) * (c.y - rp.y) + (c.z - rp.z) * (c.z - rp.z));
        b1 = sqrtf((c.x - rb.x) * (c.x - rb.x) + (c.y - rb.y) * (c.y - rb.y) + (c.z - rb.z) * (c.z - rb.z));
    }
    top2Warp(a1, a2); top2Warp(b1, b2);
    if (lane == 0) wv[wi] = make_float4(a1, a2, b1, b2);
    __syncthreads();
    if (threadIdx.x == 0) {
        float4 r = wv[0];
        for (int k = 1; k < (int) (blockDim.x >> 5); k++) { top2(r.x, r.y, wv[k].x, wv[k].y); top2(r.z, r.w, wv[k].z, wv[k].w); }
        part[blockIdx.x] = r;
        __threadfence();
        last = atomicAdd(&ctl[3], 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    a1 = a2 = b1 = b2 = 0.f;
    for (int k = threadIdx.x; k < (int) gridDim.x; k += blockDim.x) {
        const float4 r = __ldcg(&part[k]);
        top2(a1, a2, r.x, r.y); top2(b1, b2, r.z, r.w);
    }
    top2Warp(a1, a2); top2Warp(b1, b2);
    if (lane == 0) wv[wi] = make_float4(a1, a2, b1, b2);
    __syncthreads();
    if (threadIdx.x == 0) {
        float4 r = wv[0];
        for (int k = 1; k < (int) (blockDim.x >> 5); k++) { top2(r.x, r.y, wv[k].x, wv[k].y); top2(r.z, r.w, wv[k].z, wv[k].w); }
        const int build = (r.z + r.w > skinOut) || ctl[2];
        const int prune = r.x + r.y > skinIn;
        ctl[1] = build; ctl[0] = prune; ctl[2] = 0; ctl[3] = 0;
        if (build) ctl[8] = 0;   // spill tiles of the lists being replaced
        ctl[5] += build; ctl[6] += prune | build;
    }
}


// Jump detector for fixed-interval lists (prototype). One test per evaluation: an atom whose position differs from the
// previous evaluation's (the gathered cpos, still in the buffer) by more than thr moved farther than any integrator step
// can move it: positions were replaced from outside, so the device rebuilds (ctl[1]) and prunes (ctl[0]) this step, as in
// the strict mode. FUSED: also the gather of clGather (overwrites cpos); otherwise run before clGather. The last block to
// finish decides. STICKY: only records a jump in ctl[2] (a rebuild request the next non-sticky run acts on).
template <bool FUSED, bool STICKY>
__global__ void __launch_bounds__(256) jumpDetect(Params P, const float4* __restrict__ posq, const int* __restrict__ sInt,
        const int* __restrict__ atomIndex, const float* __restrict__ charge, const float4* __restrict__ off, float4* __restrict__ cpos,
        int* __restrict__ ctl, float thr2) {
    __shared__ bool last;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    int bad = 0;
    if (s < P.n) {
        const int i = sInt[s];
        const float4 p = posq[i], o = off[s], rb = cpos[s];
        const float4 c = make_float4(p.x + o.x, p.y + o.y, p.z + o.z, charge[atomIndex[i]]);
        if (FUSED) cpos[s] = c;
        const float dx = c.x - rb.x, dy = c.y - rb.y, dz = c.z - rb.z;
        bad = !(dx * dx + dy * dy + dz * dz <= thr2);   // a NaN counts as a jump
    }
    const int any = __syncthreads_or(bad);
    if (threadIdx.x == 0) {
        if (any) atomicOr(&ctl[7], 1);
        __threadfence();
        last = atomicAdd(&ctl[3], 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x) return;
    __threadfence();
    const int jump = atomicExch(&ctl[7], 0);
    if (STICKY) { ctl[2] |= jump; ctl[3] = 0; return; }   // before a scheduled prune (its gather overwrites cpos): leave the decision to the step's trigger
    const int build = jump || ctl[2];
    ctl[1] = build; ctl[0] = build; ctl[2] = 0; ctl[3] = 0;
    if (build) ctl[8] = 0;   // spill tiles of the lists being replaced
    ctl[5] += build; ctl[6] += build;
}

// After a sort (rebuild): image offsets, the reference positions of the rebuild, and this step's positions in the new order.
__global__ void tl2Refresh(Params P, const float4* __restrict__ posq, const float4* __restrict__ sPos, const int* __restrict__ sInt,
        const int* __restrict__ atomIndex, const float* __restrict__ charge, float4* __restrict__ off, float4* __restrict__ cpos,
        float4* __restrict__ refB, const int* __restrict__ cond) {
    if (cond && !*cond) return;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= P.n) return;
    const int i = sInt[s];
    const float4 a = sPos[s], b = posq[i];
    off[s] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, 0.f);
    const float4 c = make_float4(a.x, a.y, a.z, charge[atomIndex[i]]);
    cpos[s] = c; refB[s] = c;
}

} // namespace

#endif
