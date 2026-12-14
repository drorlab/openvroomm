#ifndef VROOMMNB_INTERNAL_LJCAP_H_
#define VROOMMNB_INTERNAL_LJCAP_H_
// The per-pair LJ cap, shared by the CUDA kernels (kernels/terms.cuh ljCap) and the Reference kernel (ljPair); not part
// of the API. The pair kernels compute excluded (bonded) pairs too and the exception kernel subtracts the same LJ again,
// so each pair's LJ force/r is clamped to +-LJ_FR_CAP to keep the huge values of bonded neighbours out of the fp32 force
// sums. Below the distance r1 where |force/r| first reaches the cap (coming in from the cutoff), the energy is the
// integral of the clamped force: E = E(r1) + (fc/2)(r1^2 - r^2), fc = +-LJ_FR_CAP. The force stays the exact gradient of
// the energy (a minimizer's line search needs that) and the energy keeps rising into a clash, to E(r1) + fc r1^2/2 at
// r = 0. The kernels need (r1^2, E(r1)) per type pair only for the energy: ljCapPoint computes it once, in double.

#include <cmath>

namespace VroommNB {
namespace internal {

const double LJ_FR_CAP = 1e5;   // |force/r|, kJ/mol/nm^2 (a 0.15 nm H-bond H...O pair: ~2.5e3; O-O reaches it at 0.21 nm)

// One pair's switched LJ energy and force/r for the table's (A, B), uncapped: terms.cuh ljTermT and fswitchAB in double.
// forceSwitch: CHARMM force switching on [on, cutoff]; otherwise OpenMM's potential switch there (none if on >= cutoff).
inline void ljSwitched(double A, double B, double r, double cutoff, double on, bool forceSwitch, double& e, double& fr) {
    const double invR2 = 1 / (r * r), invR6 = invR2 * invR2 * invR2;
    const double elj0 = (A * invR6 - B) * invR6;
    const double flj0 = (12 * A * invR6 - 6 * B) * invR6 * invR2;
    const double off = cutoff;
    if (forceSwitch && cutoff > on) {
        if (r < on) {
            e = A * (invR6 * invR6 - std::pow(on * off, -6.0)) - B * (invR6 - std::pow(on * off, -3.0));
            fr = flj0;
        }
        else {
            const double c12 = std::pow(off, 6.0) / (std::pow(off, 6.0) - std::pow(on, 6.0));
            const double c6 = std::pow(off, 3.0) / (std::pow(off, 3.0) - std::pow(on, 3.0));
            const double u6 = invR6 - std::pow(off, -6.0), u3 = std::pow(r, -3.0) - std::pow(off, -3.0);
            e = A * c12 * u6 * u6 - B * c6 * u3 * u3;
            fr = 12 * A * c12 * u6 * invR2 * invR2 * invR2 * invR2 - 6 * B * c6 * u3 * std::pow(r, -3.0) * invR2;
        }
    }
    else if (cutoff > on && r > on) {
        const double invW = 1 / (cutoff - on), t = (r - on) * invW;
        const double sw = 1 + t * t * t * (-10 + t * (15 - 6 * t));
        const double dsw = t * t * (-30 + t * (60 - 30 * t)) * invW;
        fr = flj0 * sw - elj0 * dsw / r;
        e = elj0 * sw;
    }
    else { fr = flj0; e = elj0; }
}

// The cap point of a type pair: r1^2 and E(r1) at the largest r1 below the cutoff where |force/r| reaches LJ_FR_CAP (a
// coarse inward scan, then bisection); (0, 0) if it does not below 1e-4 nm (A = B = 0). For LJ with A > 0, force/r
// decreases with r wherever it is positive, so the cap holds exactly for r < r1. (Custom tables whose attraction alone
// reaches -LJ_FR_CAP further out, |B|^2/A > ~1e5 r^2, would get the force clamp but not this energy below r1.)
inline void ljCapPoint(double A, double B, double cutoff, double on, bool forceSwitch, double& s1, double& e1) {
    s1 = 0; e1 = 0;
    double e, fr, hi = cutoff, lo = 0;
    for (double r = cutoff; ; r *= 0.97) {
        if (r < 1e-4) return;
        ljSwitched(A, B, r, cutoff, on, forceSwitch, e, fr);
        if (std::fabs(fr) >= LJ_FR_CAP) { lo = r; break; }
        hi = r;
    }
    for (int k = 0; k < 64; k++) {
        const double mid = 0.5 * (lo + hi);
        ljSwitched(A, B, mid, cutoff, on, forceSwitch, e, fr);
        (std::fabs(fr) >= LJ_FR_CAP ? lo : hi) = mid;
    }
    ljSwitched(A, B, lo, cutoff, on, forceSwitch, e, fr);
    s1 = lo * lo; e1 = e;
}

} // namespace internal
} // namespace VroommNB

#endif
