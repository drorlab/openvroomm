// The pair kernels: pairKernel2 (per-step search or tl2 inner lists; LJ table in shared memory, <= 64 types),
// pairKernelSub (two 8-atom sub-chunks, global-memory LJ table, > 64 types), and flushSorted (sorted-order force
// buffer -> OpenMM's fixed-point buffer).
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_PAIR_CUH_
#define VROOMMNB_KERNELS_PAIR_CUH_

#include "common.cuh"
#include "terms.cuh"
#include "tilelists.cuh"

namespace {

#ifndef CP_MINBLOCKS
#define CP_MINBLOCKS 1
#endif


// adds the sorted buffer into OpenMM's fixed-point buffer and zeroes it for the next evaluation
__global__ void flushSorted(int n, int stride, float* __restrict__ sf, const int* __restrict__ sInt, unsigned long long* __restrict__ force) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const float3 v = make_float3(sf[s], sf[s + stride], sf[s + 2 * stride]);
    sf[s] = 0.f; sf[s + stride] = 0.f; sf[s + 2 * stride] = 0.f;
    addFixed(force, sInt[s], stride, v);
}
// The pair kernel. A warp per (16-atom chunk, stencil part): lane q of a G = IC/NI lane group holds i atoms q, q + G of
// the chunk and one of a tile's 32 j atoms; j atoms rotate within the group, so each rotation (4 position + 1 type + 3
// j-force shuffles) serves NI pairs. LIST = false: the per-step search (candidates within the cutoff of the chunk box,
// queued in a ring and computed 32 at a time); LIST = true: tl2's inner list tList[wg * tCap ...] (tCnt[wg] entries).
// Either way the chunk's own atoms 1.. lead part 0's first tile, whose diagonal test counts each pair once.
// TRI: the per-step search over triRanges' images (triclinic boxes); a template flag so the rectangular kernels carry no
// trace of it (a runtime branch cost the receptor's per-step search 5%).
// SPILL (LIST only, a compile-time property so that the main path carries no trace of it): the warps of the extra blocks past
// mainBlocks, which process the spill tiles of the in-graph rebuilds (SpillBuf) instead of a list: tile k of the buffer
// is one 32-j tile of chunk hdr[k].x with hdr[k].y entries, warp-strided over the tiles.
template<bool ENERGY, bool LR, int SWM, bool LIST, bool TRI, bool SPILL>
__device__ __forceinline__ void pairKernel2Body(Params P,
        const int2* __restrict__ chunk, const int* __restrict__ chunkCol, const int* __restrict__ numChunks,
        const int* __restrict__ keyStart, const float4* __restrict__ sPos, const int* __restrict__ sType,
        const int* __restrict__ sInt, const float2* __restrict__ abTable,
        unsigned long long* __restrict__ force, float* __restrict__ sforce, double* __restrict__ energy,
        int* __restrict__ tList, int* __restrict__ tCnt, int tCap, const SpillBuf& sp, int mainBlocks) {
    constexpr int NI = 2, G = IC / NI;
    __shared__ int ring[WARPS][64];
    // abTable is the force-scaled LJ table (12 C12, 6 C6), copied to shared memory (dynamic, nt^2 float2): a 32-bit
    // shared load per pair instead of 64-bit address arithmetic and a global load
    extern __shared__ float2 sAB[];
    int nSpill = 0;
    if (SPILL) { nSpill = min(*sp.cnt, sp.cap); if (nSpill == 0) return; }   // none: exit before any work
    for (int t = threadIdx.x; t < P.nt * P.nt; t += blockDim.x) sAB[t] = abTable[t];
    __syncthreads();
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    // one work item per warp, except for a spill block's warps (a loop over the spill tiles)
    int item = SPILL ? ((int) blockIdx.x - mainBlocks) * WARPS + wib : blockIdx.x * WARPS + wib;
    const int itemStride = SPILL ? ((int) gridDim.x - mainBlocks) * WARPS : 1;
    for (;; item += itemStride) {
    int wg = item, w = 0, part = 0, spillCnt = 0;
    if (SPILL) {
        if (item >= nSpill) return;
        const int2 hd = sp.hdr[item];
        w = hd.x; spillCnt = hd.y;
    }
    else { w = wg / P.split; part = wg - w * P.split; }
    if (w >= *numChunks) { if (SPILL) continue; return; }
    const int2 ch = chunk[w];
    const int q = lane & (G - 1), grp = lane & ~(G - 1);
    float4 pa[NI]; const float2* row[NI]; bool va[NI]; float3 fa[NI];
    float bxl = 1e30f, bxh = -1e30f, byl = 1e30f, byh = -1e30f, bzl = 1e30f, bzh = -1e30f;
#pragma unroll
    for (int m = 0; m < NI; m++) {
        const int ia = ch.x + q + G * m;
        va[m] = ia < ch.y;
        pa[m] = va[m] ? sPos[ia] : make_float4(0, 0, 0, 0);
        row[m] = sAB + (va[m] ? sType[ia] : 0) * P.nt;
        fa[m] = make_float3(0, 0, 0);
        if (va[m]) { bxl = fminf(bxl, pa[m].x); bxh = fmaxf(bxh, pa[m].x); byl = fminf(byl, pa[m].y); byh = fmaxf(byh, pa[m].y); bzl = fminf(bzl, pa[m].z); bzh = fmaxf(bzh, pa[m].z); }
    }
    const float zmin = warpMin(bzl), zmax = warpMax(bzh), xmin = warpMin(bxl), xmax = warpMax(bxh), ymin = warpMin(byl), ymax = warpMax(byh);
    const int col = chunkCol[w], cx = col % P.ncx, cy = col / P.ncx;
    // energy: pairs add to a float tile sum, which tile() folds into the double once per tile (a double add per pair is
    // slow on GPUs with 1/64-rate FP64, and energies are computed on every step by e.g. ATMForce and MC barostats)
    double e = 0;
    float et = 0;
    const unsigned int rcBits = rcLimit(P);
    // one pair: i = pi (row), j = pr; adds to fi and fj
    auto pair = [&](const float4& pi, const float2* __restrict__ row, bool ok, const float4& pr, int tr,
                    float3& fi, float& fjx, float& fjy, float& fjz) {
        const float ddx = pi.x - pr.x, ddy = pi.y - pr.y, ddz = pi.z - pr.z;
        const float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
        if (ok && inRange(r2, rcBits)) {   // 0 < r2 < rc2 (r2 = 0: coincident sites, handled by exceptions.cuh when excluded)
            const float invR = rsqrtf(r2), r = r2 * invR, invR2 = invR * invR;
            float elj, flj;
            ljTermScaled<SWM, ENERGY>(P, row[tr], (int) (row - sAB) + tr, r, invR, invR2, elj, flj);
            const float qq = P.k * pi.w * pr.w;
            float ec, fr;
            if (LR) {
                const float y = fmaf(r2, P.twoOverRc2, -1.f);
                float ue = P.pe[POLY_TERMS - 1], uf = P.pf[POLY_TERMS - 1];
#pragma unroll
                for (int t = POLY_TERMS - 2; t >= 0; t--) { ue = fmaf(ue, y, P.pe[t]); uf = fmaf(uf, y, P.pf[t]); }
                ec = qq * (invR - ue);
                fr = flj + qq * (invR * invR2 + uf);
            }
            else {
                const float ar = P.alpha * r;
                const float ex = __expf(-ar * ar);
                const float tt = __fdividef(1.f, 1.f + ERFC_P * ar);
                const float erfcAr = (ERFC_A1 + (ERFC_A2 + (ERFC_A3 + (ERFC_A4 + ERFC_A5 * tt) * tt) * tt) * tt) * tt * ex;   // A&S 7.1.26
                ec = qq * erfcAr * invR;
                fr = flj + (ec + qq * TWO_OVER_SQRT_PI * P.alpha * ex) * invR2;
            }
            fi.x += fr * ddx; fi.y += fr * ddy; fi.z += fr * ddz;
            fjx -= fr * ddx; fjy -= fr * ddy; fjz -= fr * ddz;
#ifdef CP_COUNT_PAIRS
            if (ENERGY) et += 1.f;   // check build: the pair energy is the number of pairs computed (exact in float per tile)
#else
            if (ENERGY) et += elj + ec;
#endif
        }
    };
    // jIdxS: this lane's j (slot lane). diag: the first tile of part 0, led by the chunk's atoms 1..: slot l = chunk
    // atom l + 1 for l < selfSlots, and pair (i, slot l) counts when l + selfOff > i (each pair once).
    int selfSlots = 32, selfOff = 0, selfPend = 0;
    auto tile = [&](float4 pr, int tr, int jIdxS, bool jValid, bool diag) {
        float fjx = 0, fjy = 0, fjz = 0;
        const int src = grp | ((q + 1) & (G - 1));
        for (int kk = 0; kk < G; kk++) {
            const int jl = grp + ((q + kk) & (G - 1));   // chunk slot of the j atom held now (diag tiles)
#pragma unroll
            for (int m = 0; m < NI; m++)
                pair(pa[m], row[m], va[m] && (!diag || jl >= selfSlots || jl + selfOff > q + G * m), pr, tr, fa[m], fjx, fjy, fjz);
            pr.x = __shfl_sync(0xffffffffu, pr.x, src); pr.y = __shfl_sync(0xffffffffu, pr.y, src);
            pr.z = __shfl_sync(0xffffffffu, pr.z, src); pr.w = __shfl_sync(0xffffffffu, pr.w, src);
            tr = __shfl_sync(0xffffffffu, tr, src);
            fjx = __shfl_sync(0xffffffffu, fjx, src); fjy = __shfl_sync(0xffffffffu, fjy, src);
            fjz = __shfl_sync(0xffffffffu, fjz, src);
        }
        if (jValid) {
            if (sforce) addSorted(sforce, jIdxS, P.padded, make_float3(fjx, fjy, fjz));
            else addFixed(force, sInt[jIdxS], P.padded, make_float3(fjx, fjy, fjz));
        }
        if (ENERGY) { e += et; et = 0; }
    };
    int head = 0, tail = 0;
    // a tile of the ring's next n entries
    auto flush = [&](int n) {
        const bool v = lane < n;
        float4 pr = make_float4(1e30f, 1e30f, 1e30f, 0);
        int tr = 0, ji = 0;
        if (v) {
            const unsigned int packed = (unsigned int) ring[wib][(head + lane) & 63];
            ji = (int) (packed & ((1u << SHIFT_BITS) - 1));
            pr = sPos[ji];
            const float3 sh = decodeShift(P, (int) (packed >> SHIFT_BITS));
            pr.x += sh.x; pr.y += sh.y; pr.z += sh.z;
            tr = sType[ji];
        }
        __syncwarp();
        const bool selfTile = selfPend > 0;   // the first tile of the chunk
        if (selfTile) { selfSlots = selfPend; selfOff = 1; selfPend = 0; }
        if (selfTile) tile(pr, tr, ji, v, true);   // two inlined copies: the common one has no diagonal test
        else tile(pr, tr, ji, v, false);
        head += n;
    };
    auto candidates = [&](int js, int je, int ix, int iy, int iz) {
        const float3 sh = imageShift(P, ix, iy, iz);
        const unsigned int code = imageCode(ix, iy, iz) << SHIFT_BITS;
        for (int t0 = js; t0 < je; t0 += 32) {
            const int jIdx = t0 + lane;
            bool keep = jIdx < je;
            if (keep) {
                const float4 pj = sPos[jIdx];
                const float gx = fmaxf(0.f, fmaxf(xmin - (pj.x + sh.x), (pj.x + sh.x) - xmax));
                const float gy = fmaxf(0.f, fmaxf(ymin - (pj.y + sh.y), (pj.y + sh.y) - ymax));
                const float gz = fmaxf(0.f, fmaxf(zmin - (pj.z + sh.z), (pj.z + sh.z) - zmax));
                keep = gx * gx + gy * gy + gz * gz < P.rc2;
            }
            const unsigned int below = (1u << lane) - 1u;
            const unsigned int m = __ballot_sync(0xffffffffu, keep);
            if (keep) ring[wib][(tail + __popc(m & below)) & 63] = (int) (code | (unsigned int) jIdx);
            tail += __popc(m);
            __syncwarp();
            if (tail - head >= 32) flush(32);
        }
    };
    if (!LIST && TRI) {   // triclinic: the chunk's own atoms 1.. first (the diagonal tile), then every image's columns
        if (part == 0) { selfPend = ch.y - ch.x - 1; candidates(ch.x + 1, ch.y, 0, 0, 0); }
        triRanges(P, col, ch.x, ch.y, part, xmin, xmax, ymin, ymax, zmin, zmax, keyStart, candidates);
        if (tail > head) flush(tail - head);
    }
    else if (!LIST) {
    for (int s = part; s < P.nstencil; s += P.split) {
        const int dx = P.stencil[2 * s], dy = P.stencil[2 * s + 1];
        int jx = cx + dx, jy = cy + dy, ix = 0, iy = 0;
        if (jx < 0) { jx += P.ncx; ix = -1; } else if (jx >= P.ncx) { jx -= P.ncx; ix = 1; }
        if (jy < 0) { jy += P.ncy; iy = -1; } else if (jy >= P.ncy) { jy -= P.ncy; iy = 1; }
        const bool self = (dx == 0 && dy == 0);
        float zReach = sqrtf(P.rc2);
        if (!self) {
            float lo = jx * P.hx + ix * P.L[0], hi = lo + P.hx, gx = fmaxf(0.f, fmaxf(lo - xmax, xmin - hi));
            lo = jy * P.hy + iy * P.L[1]; hi = lo + P.hy; float gy = fmaxf(0.f, fmaxf(lo - ymax, ymin - hi));
            const float g2 = gx * gx + gy * gy;
            if (g2 >= P.rc2) continue;
            zReach = sqrtf(P.rc2 - g2);
        }
        const int jcol = jy * P.ncx + jx, colStart = keyStart[jcol * P.nzb], colEnd = keyStart[(jcol + 1) * P.nzb];
        const float zlo = zmin - zReach, zhi = zmax + zReach;
        const int a = self ? ch.x : keyStart[jcol * P.nzb + zbinOf(P, fmaxf(zlo, 0.f))];
        const int b = (zhi >= P.L[2]) ? colEnd : keyStart[jcol * P.nzb + zbinOf(P, zhi) + 1];
        if (self) {   // the chunk's atoms 1.. first in the (empty) ring, then the rest of the column
            selfPend = ch.y - ch.x - 1;
            candidates(ch.x + 1, b, 0, 0, 0);
        }
        else if (b > a) candidates(a, b, ix, iy, 0);
        if (zlo < 0) {
            const int a2 = keyStart[jcol * P.nzb + zbinOf(P, zlo + P.L[2])];
            if (colEnd > a2) candidates(a2, colEnd, ix, iy, -1);
        }
        if (!self && zhi >= P.L[2]) {
            const int b3 = keyStart[jcol * P.nzb + zbinOf(P, zhi - P.L[2]) + 1];
            if (b3 > colStart) candidates(colStart, b3, ix, iy, 1);
        }
    }
    if (tail > head) flush(tail - head);
    }
    else {   // the list in tiles of 32; part 0's starts with the chunk's own atoms 1..
        const int cnt = SPILL ? spillCnt : tCnt[wg], selfN = part == 0 && !SPILL ? ch.y - ch.x - 1 : 0;
        const int* lst = SPILL ? sp.ent + (size_t) item * 32 : tList + (size_t) wg * tCap;
        for (int t0 = 0; t0 < cnt; t0 += 32) {
            const bool v = t0 + lane < cnt;
            float4 pr = make_float4(1e30f, 1e30f, 1e30f, 0);
            int tr = 0, ji = 0;
            if (v) {
                const unsigned int packed = (unsigned int) lst[t0 + lane];
                ji = (int) (packed & ((1u << SHIFT_BITS) - 1));
                pr = sPos[ji];
                const float3 sh = decodeShift(P, (int) (packed >> SHIFT_BITS));
                pr.x += sh.x; pr.y += sh.y; pr.z += sh.z;
                tr = sType[ji];
            }
            if (t0 == 0 && selfN > 0) { selfSlots = selfN; selfOff = 1; tile(pr, tr, ji, v, true); }
            else tile(pr, tr, ji, v, false);
        }
    }
#pragma unroll
    for (int m = 0; m < NI; m++) {
        for (int o = G; o < 32; o <<= 1) {
            fa[m].x += __shfl_xor_sync(0xffffffffu, fa[m].x, o); fa[m].y += __shfl_xor_sync(0xffffffffu, fa[m].y, o);
            fa[m].z += __shfl_xor_sync(0xffffffffu, fa[m].z, o);
        }
        const int ia = ch.x + q + G * m;
        if (grp == 0 && va[m]) { if (sforce) addSorted(sforce, ia, P.padded, fa[m]); else addFixed(force, sInt[ia], P.padded, fa[m]); }
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) atomicAdd(energy, e);
    }
    if (!SPILL) break;
    }
}

template<bool ENERGY, bool LR, int SWM, bool LIST, bool TRI = false>
__global__ void __launch_bounds__(32 * WARPS, CP_MINBLOCKS) pairKernel2(Params P,
        const int2* __restrict__ chunk, const int* __restrict__ chunkCol, const int* __restrict__ numChunks,
        const int* __restrict__ keyStart, const float4* __restrict__ sPos, const int* __restrict__ sType,
        const int* __restrict__ sInt, const float2* __restrict__ abTable,
        unsigned long long* __restrict__ force, float* __restrict__ sforce, double* __restrict__ energy,
        int* __restrict__ tList, int* __restrict__ tCnt, int tCap,
        SpillBuf sp = SpillBuf(), int mainBlocks = 0) {
    if (LIST && sp.hdr && (int) blockIdx.x >= mainBlocks)
        pairKernel2Body<ENERGY, LR, SWM, LIST, TRI, LIST>(P, chunk, chunkCol, numChunks, keyStart, sPos, sType, sInt, abTable, force, sforce,
                                                          energy, tList, tCnt, tCap, sp, mainBlocks);
    else
        pairKernel2Body<ENERGY, LR, SWM, LIST, TRI, false>(P, chunk, chunkCol, numChunks, keyStart, sPos, sType, sInt, abTable, force, sforce,
                                                           energy, tList, tCnt, tCap, sp, mainBlocks);
}

// Sub-chunk variant (more than 64 LJ types, or VROOMMNB_SUBCHUNK=1): the 16-atom chunk is two 8-atom sub-chunks, one per
// half warp (each held twice, by two 8-lane groups). One stencil traversal serves both: every
// candidate j is tested against each sub-chunk's bounding box and queued per sub-chunk, so the
// tighter 8-atom boxes waste fewer pair tests than one 16-atom box, without the doubled
// traversal of 8-atom chunks. Tiles: each 8-lane group pairs its 8 i with 8 of the half's 16 j,
// rotating j within the group (8 iterations, 32 pair tests per iteration as before).
__device__ __forceinline__ float halfMin(float v) { for (int o = 8; o; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float halfMax(float v) { for (int o = 8; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }

template<bool ENERGY, bool LR>
__global__ void __launch_bounds__(32 * WARPS, CP_MINBLOCKS) pairKernelSub(Params P,
        const int2* __restrict__ chunk, const int* __restrict__ chunkCol, const int* __restrict__ numChunks,
        const int* __restrict__ keyStart, const float4* __restrict__ sPos, const int* __restrict__ sType,
        const int* __restrict__ sInt, const float2* __restrict__ abTable,
        unsigned long long* __restrict__ force, double* __restrict__ energy) {
    __shared__ int ring[WARPS][2][64];
    __shared__ float sbox[WARPS][2][6];   // per sub-chunk: min x, y, z, max x, y, z
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int wg = blockIdx.x * WARPS + wib, w = wg / P.split, part = wg - w * P.split;
    if (w >= *numChunks) return;
    const int2 ch = chunk[w];
    const int sub = lane >> 4, il = lane & 7, copy = (lane >> 3) & 1;
    const int iIdx = ch.x + 8 * sub + il;
    const bool iValid = iIdx < ch.y;
    const float4 pi = iValid ? sPos[iIdx] : make_float4(0, 0, 0, 0);
    const int ti = iValid ? sType[iIdx] : 0;
    const float2* __restrict__ abRow = abTable + ti * P.nt;
    {   // sub-chunk boxes by half-warp reductions, kept in shared memory (registers are the limit)
        const float v[6] = {halfMin(iValid ? pi.x : 1e30f), halfMin(iValid ? pi.y : 1e30f), halfMin(iValid ? pi.z : 1e30f),
                            halfMax(iValid ? pi.x : -1e30f), halfMax(iValid ? pi.y : -1e30f), halfMax(iValid ? pi.z : -1e30f)};
        if ((lane & 15) == 0) for (int d = 0; d < 6; d++) sbox[wib][sub][d] = v[d];
        __syncwarp();
    }
    const float* __restrict__ A = sbox[wib][0];
    const float* __restrict__ B = sbox[wib][1];
    const float zmin = fminf(A[2], B[2]), zmax = fmaxf(A[5], B[5]);
    const int col = chunkCol[w], cx = col % P.ncx, cy = col / P.ncx;
    float3 fi = make_float3(0, 0, 0);
    double e = 0;   // energy: a float sum per tile, folded in once per tile (as in pairKernel2)

    auto tile = [&](float4 pr, int tr, int jIdxS, bool jValid, bool diag) {
        float fjx = 0, fjy = 0, fjz = 0, et = 0;
        const int src = (lane & ~7) | ((il + 1) & 7);
        for (int kk = 0; kk < 8; kk++) {
            const int jl = (il + kk) & 7;
            const float ddx = pi.x - pr.x, ddy = pi.y - pr.y, ddz = pi.z - pr.z;
            const float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (iValid && inRange(r2, rcLimit(P)) && (!diag || jl > il)) {   // r2 = 0: coincident sites (exceptions.cuh)
                const float invR = rsqrtf(r2), r = r2 * invR, invR2 = invR * invR;
                float elj, flj;
                ljTerm<ENERGY>(P, __ldg(&abRow[tr]), ti * P.nt + tr, r, invR, invR2, elj, flj);
                const float qq = P.k * pi.w * pr.w;
                float ec, fr;
                if (LR) {
                    const float y = fmaf(r2, P.twoOverRc2, -1.f);
                    float ue = P.pe[POLY_TERMS - 1], uf = P.pf[POLY_TERMS - 1];
#pragma unroll
                    for (int t = POLY_TERMS - 2; t >= 0; t--) { ue = fmaf(ue, y, P.pe[t]); uf = fmaf(uf, y, P.pf[t]); }
                    ec = qq * (invR - ue);
                    fr = flj + qq * (invR * invR2 + uf);
                }
                else {
                    const float ar = P.alpha * r;
                    const float ex = __expf(-ar * ar);
                    const float tt = __fdividef(1.f, 1.f + ERFC_P * ar);
                    const float erfcAr = (ERFC_A1 + (ERFC_A2 + (ERFC_A3 + (ERFC_A4 + ERFC_A5 * tt) * tt) * tt) * tt) * tt * ex;   // A&S 7.1.26
                    ec = qq * erfcAr * invR;
                    fr = flj + (ec + qq * TWO_OVER_SQRT_PI * P.alpha * ex) * invR2;
                }
                fi.x += fr * ddx; fi.y += fr * ddy; fi.z += fr * ddz;
                fjx -= fr * ddx; fjy -= fr * ddy; fjz -= fr * ddz;
#ifdef CP_COUNT_PAIRS
                if (ENERGY) et += 1.f;
#else
                if (ENERGY) et += elj + ec;
#endif
            }
            pr.x = __shfl_sync(0xffffffffu, pr.x, src); pr.y = __shfl_sync(0xffffffffu, pr.y, src);
            pr.z = __shfl_sync(0xffffffffu, pr.z, src); pr.w = __shfl_sync(0xffffffffu, pr.w, src);
            tr = __shfl_sync(0xffffffffu, tr, src);
            fjx = __shfl_sync(0xffffffffu, fjx, src); fjy = __shfl_sync(0xffffffffu, fjy, src);
            fjz = __shfl_sync(0xffffffffu, fjz, src);
        }
        if (jValid) addFixed(force, sInt[jIdxS], P.padded, make_float3(fjx, fjy, fjz));
        if (ENERGY) e += et;
    };
    int head0 = 0, tail0 = 0, head1 = 0, tail1 = 0;   // warp-uniform ring cursors per sub-chunk
    auto flush = [&](int c0, int c1) {
        const int idx = lane & 15, cnt = sub ? c1 : c0, hd = sub ? head1 : head0;
        const bool v = idx < cnt;
        float4 pr = make_float4(1e30f, 1e30f, 1e30f, 0);
        int tr = 0, ji = 0;
        if (v) {
            const unsigned int packed = (unsigned int) ring[wib][sub][(hd + idx) & 63];
            ji = (int) (packed & ((1u << SHIFT_BITS) - 1));
            const int code = (int) (packed >> SHIFT_BITS);
            pr = sPos[ji];
            const float3 sh = decodeShift(P, code);
            pr.x += sh.x; pr.y += sh.y; pr.z += sh.z;
            tr = sType[ji];
        }
        __syncwarp();
        tile(pr, tr, ji, v, false);
        head0 += c0; head1 += c1;
    };
    // flush full rings; a ring with >= 10 queued rides along when the other one is full
    auto drain = [&](bool all) {
        for (;;) {
            const int n0 = tail0 - head0, n1 = tail1 - head1;
            if (!all && n0 < 16 && n1 < 16) break;
            if (all && n0 == 0 && n1 == 0) break;
            int c0 = min(n0, 16), c1 = min(n1, 16);
            if (!all) { if (c0 < 10) c0 = 0; if (c1 < 10) c1 = 0; }
            flush(c0, c1);
        }
    };
    auto push = [&](bool k0, bool k1, unsigned int entry) {
        const unsigned int m0 = __ballot_sync(0xffffffffu, k0), m1 = __ballot_sync(0xffffffffu, k1);
        const unsigned int below = (1u << lane) - 1u;
        if (k0) ring[wib][0][(tail0 + __popc(m0 & below)) & 63] = (int) entry;
        if (k1) ring[wib][1][(tail1 + __popc(m1 & below)) & 63] = (int) entry;
        tail0 += __popc(m0); tail1 += __popc(m1);
        __syncwarp();
    };
    auto candidates = [&](int js, int je, int ix, int iy, int iz) {
        const float3 sh = imageShift(P, ix, iy, iz);
        const float sx = sh.x, sy = sh.y, sz = sh.z;
        const unsigned int code = imageCode(ix, iy, iz) << SHIFT_BITS;
        for (int t0 = js; t0 < je; t0 += 32) {
            const int jIdx = t0 + lane;
            bool k0 = false, k1 = false;
            if (jIdx < je) {
                const float4 pj = sPos[jIdx];
                const float x = pj.x + sx, y = pj.y + sy, z = pj.z + sz;
                float gx = fmaxf(0.f, fmaxf(A[0] - x, x - A[3])), gy = fmaxf(0.f, fmaxf(A[1] - y, y - A[4])), gz = fmaxf(0.f, fmaxf(A[2] - z, z - A[5]));
                k0 = gx * gx + gy * gy + gz * gz < P.rc2;
                gx = fmaxf(0.f, fmaxf(B[0] - x, x - B[3])); gy = fmaxf(0.f, fmaxf(B[1] - y, y - B[4])); gz = fmaxf(0.f, fmaxf(B[2] - z, z - B[5]));
                k1 = gx * gx + gy * gy + gz * gz < P.rc2;
            }
            push(k0, k1, code | (unsigned int) jIdx);
            drain(false);
        }
    };

    // Partners: every image of every column within reach, keeping atoms sorted after this chunk
    // (each pair once, from the chunk holding the lower sorted index; whole columns with a lower
    // index are skipped). For rectangular boxes this is the usual half shell; for triclinic boxes
    // the column windows of the b and c images are offset in x (and y).
    if (part == 0) {
        // pairs inside each sub-chunk (first group of each half), then sub-chunk 1 -> queue 0
        // invalid slots enter the rotation far away (their pi is zero), or real atoms near the origin pair with them
        tile((copy || !iValid) ? make_float4(1e30f, 1e30f, 1e30f, 0) : pi, ti, iIdx, iValid && !copy, true);
        const int jb = ch.x + 8 + lane;
        push(lane < 8 && jb < ch.y, false, (imageCode(0, 0, 0) << SHIFT_BITS) | (unsigned int) jb);
        drain(false);
    }
    {
        const float xmin = fminf(A[0], B[0]), xmax = fmaxf(A[3], B[3]), ymin = fminf(A[1], B[1]), ymax = fmaxf(A[4], B[4]);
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
                            if (jcol == col) js = max(js, (iz > 0 || (iz == 0 && (iy > 0 || (iy == 0 && ix > 0)))) ? ch.x : ch.y);   // as triRanges
                            if (je > js) candidates(js, je, ix, iy, iz);
                        }
                    }
                }
            }
        }
    }
    drain(true);
    fi.x += __shfl_xor_sync(0xffffffffu, fi.x, 8); fi.y += __shfl_xor_sync(0xffffffffu, fi.y, 8);
    fi.z += __shfl_xor_sync(0xffffffffu, fi.z, 8);
    if (iValid && !copy) addFixed(force, sInt[iIdx], P.padded, fi);
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) atomicAdd(energy, e);
    }
}

} // namespace

#endif
