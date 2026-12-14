"""Limits and constants that mirror the C++ side (names as in the C++ code)."""

ONE_4PI_EPS0 = 138.935456   # kJ nm/(mol e^2), as OpenMM's and the CUDA kernels' ONE_4PI_EPS0
MAX_TYPES = 256             # VroommNonbondedForce::MAX_TYPES: LJ types (more than 64 use the slower sub-chunk kernel)
FAST_KERNEL_MAX_TYPES = 64  # pairKernel2's shared-memory LJ table (CudaVroommNBKernel.cu, initialize)
MAX_POLY_TERMS = 8          # VroommNonbondedForce::MAX_POLY_TERMS: long-range kernel polynomial terms
MAX_ALCH = 1024             # MAX_ALCH (kernels/alchemical.cuh): particles in the alchemical group
LJ_FR_CAP = 1e5             # LJ_FR_CAP (vroommnb/internal/LJCap.h): |LJ force/r| cap per pair, kJ/mol/nm^2


def lj_switched(A, B, r, cutoff, on, force_switch):
    """One pair's switched LJ energy and force/r (arrays), uncapped: vroommnb/internal/LJCap.h ljSwitched. force_switch:
    CHARMM force switching on [on, cutoff]; else OpenMM's potential switch there (none if on >= cutoff)."""
    import numpy as np
    A, B, r = np.asarray(A, float), np.asarray(B, float), np.asarray(r, float)
    ir2 = 1 / (r * r); ir6 = ir2 ** 3
    e0 = (A * ir6 - B) * ir6; f0 = (12 * A * ir6 - 6 * B) * ir6 * ir2
    if cutoff <= on:
        return e0, f0
    if force_switch:
        off = cutoff; c12, c6 = off ** 6 / (off ** 6 - on ** 6), off ** 3 / (off ** 3 - on ** 3)
        u6, u3 = ir6 - off ** -6, r ** -3 - off ** -3
        e_out = A * c12 * u6 * u6 - B * c6 * u3 * u3
        f_out = 12 * A * c12 * u6 * ir2 ** 4 - 6 * B * c6 * u3 * r ** -3 * ir2
        inner = r < on
        return (np.where(inner, A * (ir6 * ir6 - (on * off) ** -6) - B * (ir6 - (on * off) ** -3), e_out), np.where(inner, f0, f_out))
    t = np.clip((r - on) / (cutoff - on), 0, None)
    sw = 1 + t ** 3 * (-10 + t * (15 - 6 * t)); dsw = t ** 2 * (-30 + t * (60 - 30 * t)) / (cutoff - on)
    return e0 * sw, f0 * sw - e0 * dsw / r


def lj_cap_point(A, B, cutoff, on, force_switch):
    """The LJ cap point (r1^2, E(r1)) of type pairs (arrays A, B): r1 is the largest distance below the cutoff where |force/r|
    reaches LJ_FR_CAP; (0, 0) if none above 1e-4 nm. vroommnb/internal/LJCap.h ljCapPoint (same scan and bisection)."""
    import numpy as np
    A, B = np.broadcast_arrays(np.asarray(A, float), np.asarray(B, float))
    lo, hi, found = np.ones(A.shape), np.full(A.shape, float(cutoff)), np.zeros(A.shape, bool)
    r = float(cutoff)
    while r >= 1e-4 and not found.all():   # inward scan for the first |force/r| >= LJ_FR_CAP
        h = ~found & (np.abs(lj_switched(A, B, r, cutoff, on, force_switch)[1]) >= LJ_FR_CAP)
        lo = np.where(h, r, lo); hi = np.where(found | h, hi, r); found |= h
        r *= 0.97
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        h = np.abs(lj_switched(A, B, mid, cutoff, on, force_switch)[1]) >= LJ_FR_CAP
        lo, hi = np.where(h, mid, lo), np.where(h, hi, mid)
    e1 = lj_switched(A, B, lo, cutoff, on, force_switch)[0]
    return np.where(found, lo * lo, 0.0), np.where(found, e1, 0.0)


def lj_cap(e, fr, r, s1, e1):
    """The kernels' per-pair LJ cap (kernels/terms.cuh ljCap) on arrays of switched LJ energies e, force/r fr and distances
    r, given the type pairs' cap points (s1, e1) = lj_cap_point(...): force/r clamped to +-LJ_FR_CAP, and inside the cap
    the energy that keeps the force its gradient, E(r1) + fc/2 (r1^2 - r^2)."""
    import numpy as np
    e, fr, r = np.asarray(e, float), np.asarray(fr, float), np.asarray(r, float)
    fc = np.where(np.isnan(fr), -LJ_FR_CAP, np.clip(fr, -LJ_FR_CAP, LJ_FR_CAP))   # NaN: -cap, as fminf/fmaxf
    return np.where(fc != fr, e1 + 0.5 * fc * (s1 - r * r), e), fc
