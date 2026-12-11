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

// Switched LJ, shared by the pair and exception kernels. Each pair's LJ force/r and energy are capped, far above
// anything a non-bonded pair reaches, so that the huge values of bonded (excluded) pairs never enter the fp32 force
// sums; the exception kernel subtracts the same capped values.
const float LJ_FR_CAP = 1e5f;    // |force/r|, kJ/mol/nm^2 (a 0.15 nm H-bond H...O pair: ~2.5e3)
const float LJ_E_CAP = 1e3f;     // |energy|, kJ/mol
template<bool SW>
__device__ __forceinline__ void ljTermT(const Params& P, float2 c, float r, float invR, float invR2, float& e, float& fr) {
    const float invR6 = invR2 * invR2 * invR2;
    const float elj0 = (c.x * invR6 - c.y) * invR6;
    const float flj0 = (12.f * c.x * invR6 - 6.f * c.y) * invR6 * invR2;
    if (SW) {   // compile time: kernels for systems without a switching function (e.g. AMBER) have none
        const float t = fmaxf(0.f, (r - P.rs) * P.invSwW);
        const float sw = 1.f + t * t * t * (-10.f + t * (15.f - 6.f * t));
        const float dsw = t * t * (-30.f + t * (60.f - 30.f * t)) * P.invSwW;
        fr = flj0 * sw - elj0 * dsw * invR;
        e = elj0 * sw;
    }
    else { fr = flj0; e = elj0; }
    fr = fminf(fmaxf(fr, -LJ_FR_CAP), LJ_FR_CAP); e = fminf(fmaxf(e, -LJ_E_CAP), LJ_E_CAP);
}

// pairKernel2's LJ term from the force-scaled table c = (12 C12, 6 C6): two multiplies fewer per pair in force-only
// kernels; the energy (and the switch, which needs it) unscales
template<bool SW, bool ENERGY>
__device__ __forceinline__ void ljTermScaled(const Params& P, float2 c, float r, float invR, float invR2, float& e, float& fr) {
    const float invR6 = invR2 * invR2 * invR2;
    const float flj0 = (c.x * invR6 - c.y) * invR6 * invR2;
    if (SW) {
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
    fr = fminf(fmaxf(fr, -LJ_FR_CAP), LJ_FR_CAP);
    if (ENERGY) e = fminf(fmaxf(e, -LJ_E_CAP), LJ_E_CAP);
}

// runtime switch choice, for the kernels that are not the hot pair loop
__device__ __forceinline__ void ljTerm(const Params& P, float2 c, float r, float invR, float invR2, float& e, float& fr) {
    if (P.invSwW > 0.f) ljTermT<true>(P, c, r, invR, invR2, e, fr);
    else ljTermT<false>(P, c, r, invR, invR2, e, fr);
}

} // namespace

#endif
