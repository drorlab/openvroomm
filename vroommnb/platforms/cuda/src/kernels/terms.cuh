// Pair-term device helpers: capped, optionally switched LJ (ljTermT / ljTerm, and pairKernel2's force-scaled ljTermScaled).
// Private to the CUDA platform's host .cu files (each kernel is launched from the file that includes it).
#ifndef VROOMMNB_KERNELS_TERMS_CUH_
#define VROOMMNB_KERNELS_TERMS_CUH_

#include "common.cuh"

namespace {

// erfc(x) = t (a1 + t (a2 + t (a3 + t (a4 + t a5)))) exp(-x^2) + e(x), t = 1/(1 + p x), |e(x)| <= 1.5e-7: Abramowitz and
// Stegun, Handbook of Mathematical Functions (1964), 7.1.26. Used by the pair kernels' Ewald (erfc) Coulomb term.
const float ERFC_P = 0.3275911f;
const float ERFC_A1 = 0.254829592f, ERFC_A2 = -0.284496736f, ERFC_A3 = 1.421413741f, ERFC_A4 = -1.453152027f, ERFC_A5 = 1.061405429f;
const float TWO_OVER_SQRT_PI = 1.1283791671f;   // 2/sqrt(pi): -d erfc(x)/dx = 2/sqrt(pi) exp(-x^2) (A&S 7.1.1)

// Switched LJ, shared by the pair and exception kernels. Each pair's LJ force/r is capped, far above anything a
// non-bonded pair reaches, so that the huge values of bonded (excluded) pairs never enter the fp32 force sums; the
// exception kernel subtracts the same capped values. Inside the cap the energy is the integral of the capped force, from
// the type pair's cap point P.ljCap[t] = (r1^2, E(r1)) (vroommnb/internal/LJCap.h, which also defines it for the Reference
// kernel): the force stays the gradient of the energy, as a minimizer's line search needs. Force-only kernels need only
// the clamp; energy kernels read the cap point for the (rare) capped pairs.
const float LJ_FR_CAP = 1e5f;    // |force/r|, kJ/mol/nm^2 (internal::LJ_FR_CAP)

// The cap of one pair's (switched) LJ force/r fr, type pair t (ti nt + tj), r2 = r^2; e: its energy (ENERGY only)
template<bool ENERGY>
__device__ __forceinline__ void ljCap(const Params& P, int t, float r2, float& e, float& fr) {
    const float f = fminf(fmaxf(fr, -LJ_FR_CAP), LJ_FR_CAP);
    if (ENERGY && f != fr) {   // inside the cap (or NaN, which the clamp maps to -LJ_FR_CAP)
        const float2 cp = __ldg(&P.ljCap[t]);
        e = fmaf(0.5f * f, cp.x - r2, cp.y);
    }
    fr = f;
}

// Force switching (CHARMM vfswitch, Steinbach & Brooks 1994): E = A g12(r) - B g6(r); below the switch distance on,
// g12 = r^-12 - on^-6 off^-6 and g6 = r^-6 - on^-3 off^-3; on to off, g12 = c12 (r^-6 - off^-6)^2, g6 = c6 (r^-3 - off^-3)^2;
// zero beyond off. Returns the (unscaled) energy and force/r of E given the table's A and B.
__device__ __forceinline__ void fswitchAB(const Params& P, float A, float B, float r, float invR, float invR2, float& e, float& fr) {
    if (r < P.rs) {
        const float invR6 = invR2 * invR2 * invR2;
        e = A * (invR6 * invR6 - P.fk12) - B * (invR6 - P.fk6);
        fr = (12.f * A * invR6 - 6.f * B) * invR6 * invR2;
    }
    else {
        const float invR3 = invR2 * invR, u6 = invR3 * invR3 - P.fo6, u3 = invR3 - P.fo3;
        e = A * P.fc12 * u6 * u6 - B * P.fc6 * u3 * u3;
        fr = 12.f * A * P.fc12 * u6 * invR2 * invR2 * invR2 * invR2 - 6.f * B * P.fc6 * u3 * invR3 * invR2;
    }
}

// SWM: 0 no switch, 1 potential switch (energy times a quintic smoothstep), 2 CHARMM force switch (separate kernels).
// t: the type pair's index in the LJ table (for the cap)
template<int SWM, bool ENERGY>
__device__ __forceinline__ void ljTermT(const Params& P, float2 c, int t, float r, float invR, float invR2, float& e, float& fr) {
    const float invR6 = invR2 * invR2 * invR2;
    const float elj0 = (c.x * invR6 - c.y) * invR6;
    const float flj0 = (12.f * c.x * invR6 - 6.f * c.y) * invR6 * invR2;
    if (SWM == 2) {
        fswitchAB(P, c.x, c.y, r, invR, invR2, e, fr);   // c = (A, B)
    }
    else if (SWM == 1) {   // compile time: kernels for systems without a switching function (e.g. AMBER) have none
        const float t = fmaxf(0.f, (r - P.rs) * P.invSwW);
        const float sw = 1.f + t * t * t * (-10.f + t * (15.f - 6.f * t));
        const float dsw = t * t * (-30.f + t * (60.f - 30.f * t)) * P.invSwW;
        fr = flj0 * sw - elj0 * dsw * invR;
        e = elj0 * sw;
    }
    else { fr = flj0; e = elj0; }
    ljCap<ENERGY>(P, t, r * r, e, fr);
}

// pairKernel2's LJ term from the force-scaled table c = (12 C12, 6 C6): two multiplies fewer per pair in force-only
// kernels; the energy (and the switch, which needs it) unscales
template<int SWM, bool ENERGY>
__device__ __forceinline__ void ljTermScaled(const Params& P, float2 c, int t, float r, float invR, float invR2, float& e, float& fr) {
    const float invR6 = invR2 * invR2 * invR2;
    const float flj0 = (c.x * invR6 - c.y) * invR6 * invR2;
    if (SWM == 2) {
        fswitchAB(P, c.x * (1.f / 12.f), c.y * (1.f / 6.f), r, invR, invR2, e, fr);
    }
    else if (SWM == 1) {
        const float elj0 = (c.x * (1.f / 12.f) * invR6 - c.y * (1.f / 6.f)) * invR6;
        const float t = fmaxf(0.f, (r - P.rs) * P.invSwW);
        const float sw = 1.f + t * t * t * (-10.f + t * (15.f - 6.f * t));
        const float dsw = t * t * (-30.f + t * (60.f - 30.f * t)) * P.invSwW;
        fr = flj0 * sw - elj0 * dsw * invR;
        e = elj0 * sw;
    }
    else {
        fr = flj0;
        if (ENERGY) e = (c.x * (1.f / 12.f) * invR6 - c.y * (1.f / 6.f)) * invR6;
    }
    ljCap<ENERGY>(P, t, r * r, e, fr);
}

// runtime switch choice, for the kernels that are not the hot pair loop
template<bool ENERGY>
__device__ __forceinline__ void ljTerm(const Params& P, float2 c, int t, float r, float invR, float invR2, float& e, float& fr) {
    if (P.fsw) ljTermT<2, ENERGY>(P, c, t, r, invR, invR2, e, fr);
    else if (P.invSwW > 0.f) ljTermT<1, ENERGY>(P, c, t, r, invR, invR2, e, fr);
    else ljTermT<0, ENERGY>(P, c, t, r, invR, invR2, e, fr);
}

} // namespace

#endif
