"""LJ detection and tables: which force carries a System's LJ, and its type tables for VroommNonbondedForce."""
import math
from typing import List, NamedTuple, Optional

import openmm

from . import ljfit
from .limits import MAX_TYPES

_TABLE_EXPR = "acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6;"


class UnsupportedSystem(Exception):
    """The System has a feature the converter cannot handle (the message says which)."""


class LJTables(NamedTuple):
    """VroommNonbondedForce's LJ: from the CustomNonbondedForce at force_index (None: from the NonbondedForce)."""
    force_index: Optional[int]
    cutoff: float          # nm
    switch: float          # nm (= cutoff: no switch)
    num_types: int
    A: List[float]         # num_types^2, row-major: E = A/r^12 - B/r^6
    B: List[float]
    types: List[int]       # per particle
    dispersion: float      # dispersion-correction coefficient (energy = dispersion / volume)
    switch_mode: int = 0   # VroommNonbondedForce.POTENTIAL (0) or FORCE (1: CHARMM vfswitch on [switch, cutoff])


def _eval_switch_integral(r, rs, rc, sigma):
    """OpenMM's NonbondedForceImpl::evalIntegral: indefinite integral of LJ times the switch."""
    A = 1 / (rc - rs); A2 = A * A; A3 = A2 * A
    sig2 = sigma * sigma; sig6 = sig2 ** 3
    rs2 = rs * rs; rs3 = rs * rs2
    r2 = r * r; r3 = r * r2; r4 = r * r3; r5 = r * r4; r6 = r * r5; r9 = r3 * r6
    return sig6 * A3 * ((
        sig6 * (
            + rs3 * 28 * (6 * rs2 * A2 + 15 * rs * A + 10)
            - r * rs2 * 945 * (rs2 * A2 + 2 * rs * A + 1)
            + r2 * rs * 1080 * (2 * rs2 * A2 + 3 * rs * A + 1)
            - r3 * 420 * (6 * rs2 * A2 + 6 * rs * A + 1)
            + r4 * 756 * (2 * rs * A2 + A)
            - r5 * 378 * A2)
        - r6 * (
            + rs3 * 84 * (6 * rs2 * A2 + 15 * rs * A + 10)
            - r * rs2 * 3780 * (rs2 * A2 + 2 * rs * A + 1)
            + r2 * rs * 7560 * (2 * rs2 * A2 + 3 * rs * A + 1))
        ) / (252 * r9)
        - math.log(r) * 10 * (6 * rs2 * A2 + 6 * rs * A + 1)
        + r * 15 * (2 * rs * A2 + A)
        - r2 * 3 * A2)


def _dispersion_coefficient(classes, n, cutoff, switch):
    """NonbondedForce's dispersion correction (energy = coefficient / volume), same formula as
    OpenMM: classes maps (sigma, epsilon) -> particle count."""
    use_switch = switch < cutoff
    sw = lambda sig: (_eval_switch_integral(cutoff, switch, cutoff, sig) - _eval_switch_integral(switch, switch, cutoff, sig)) if use_switch else 0.0
    keys = sorted(classes)
    s1 = s2 = s3 = 0.0
    for i, (sig, eps) in enumerate(keys):
        cnt = classes[(sig, eps)]; cnt = cnt * (cnt + 1) / 2
        s6 = sig ** 6
        s1 += cnt * eps * s6 * s6; s2 += cnt * eps * s6; s3 += cnt * eps * sw(sig)
        for sig_b, eps_b in keys[:i]:
            sg = 0.5 * (sig + sig_b); ep = math.sqrt(eps * eps_b)
            c = classes[(sig, eps)] * classes[(sig_b, eps_b)]
            s6 = sg ** 6
            s1 += c * ep * s6 * s6; s2 += c * ep * s6; s3 += c * ep * sw(sg)
    m = n * (n + 1) / 2
    return 8 * n * n * math.pi * (s1 / m / (9 * cutoff ** 9) - s2 / m / (3 * cutoff ** 3) + s3 / m)


def main_lj_force(system, nb=None):
    """The CustomNonbondedForce carrying the system's LJ: an acoef/bcoef table, or any force whose
    energy is 12-6 for every pair of parameter sets (fitted). Prefers no interaction groups, then the
    largest group; alchemical (global-parameter) and non-LJ custom forces are left alone. If the NonbondedForce
    carries LJ itself (AMBER layout), a group-restricted force is never the main one (it is an alchemical
    intramolecular force). Returns (size, force index, fit) or None; fit is None for an acoef/bcoef table, else
    ljfit.fit_custom_lj's (types, nt, A, B)."""
    from openmm import unit
    nb_lj = nb is not None and any(nb.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole) != 0
                                   for i in range(nb.getNumParticles()))
    best = None
    for i, f in enumerate(system.getForces()):
        if not isinstance(f, openmm.CustomNonbondedForce):
            continue
        if nb_lj and f.getNumInteractionGroups() > 0:
            continue
        # fold only what one VroommNonbondedForce reproduces: periodic cutoff equal to the NonbondedForce's, the same
        # force group, no computed values; anything else stays in OpenMM (slower, but the same physics)
        if f.getNonbondedMethod() != openmm.CustomNonbondedForce.CutoffPeriodic or f.getNumComputedValues():
            continue
        if nb is not None and (abs(f.getCutoffDistance().value_in_unit(unit.nanometer)
                                   - nb.getCutoffDistance().value_in_unit(unit.nanometer)) > 1e-9
                               or f.getForceGroup() != nb.getForceGroup()):
            continue
        if f.getEnergyFunction().replace(" ", "") == _TABLE_EXPR and _table_ok(f):
            fit = None
        else:
            fit = None
            for fitter in ((ljfit.fit_custom_fswitch, ljfit.fit_custom_lj) if _has_ron_roff(f) else (ljfit.fit_custom_lj, ljfit.fit_custom_fswitch)):
                try:
                    fit = fitter(f)
                    break
                except ljfit.NotLJ:
                    pass
            if fit is None:
                continue
        size = (system.getNumParticles() if f.getNumInteractionGroups() == 0
                else max(len(f.getInteractionGroupParameters(g)[0]) for g in range(f.getNumInteractionGroups())))
        if best is None or size > best[0]:
            best = (size, i, fit)
    return best


def _has_ron_roff(f):
    names = {f.getGlobalParameterName(i).lower() for i in range(f.getNumGlobalParameters())}
    return "ron" in names and "roff" in names


def _table_ok(f):
    """An acoef/bcoef force whose one per-particle parameter is the type: square, symmetric tables and integer types in range
    (anything else goes through the general fit)."""
    if f.getNumPerParticleParameters() != 1 or f.getPerParticleParameterName(0) != "type" or f.getNumGlobalParameters():
        return False
    tab = {f.getTabulatedFunctionName(i): f.getTabulatedFunction(i) for i in range(f.getNumTabulatedFunctions())}
    if set(tab) != {"acoef", "bcoef"}:
        return False
    shapes = []
    for name in ("acoef", "bcoef"):
        if not isinstance(tab[name], openmm.Discrete2DFunction):
            return False
        nx, ny, v = tab[name].getFunctionParameters()
        if nx != ny or len(v) != nx * ny or any(not math.isfinite(x) for x in v):
            return False
        if any(abs(v[a * nx + b] - v[b * nx + a]) > 1e-12 * (abs(v[a * nx + b]) + 1e-30) for a in range(nx) for b in range(a)):
            return False
        shapes.append(nx)
    nt = shapes[0]
    if shapes[1] != nt:
        return False
    for i in range(f.getNumParticles()):
        t = f.getParticleParameters(i)[0]
        if t != int(t) or not 0 <= t < nt:
            return False
    return True


def lj_from_custom(system, nb, ci, fit):
    """CHARMM-style: LJ in a CustomNonbondedForce (NBFIX table or fitted 12-6), NonbondedForce epsilons zero."""
    from openmm import unit
    cn = system.getForce(ci)
    cutoff = cn.getCutoffDistance().value_in_unit(unit.nanometer)
    switch = cn.getSwitchingDistance().value_in_unit(unit.nanometer) if cn.getUseSwitchingFunction() else cutoff
    fsw = fit is not None and len(fit) > 4   # CHARMM force switching (fit_custom_fswitch)
    if fsw:
        switch = fit[4][0]
    if not 0 < switch <= cutoff:   # also False for NaN
        raise UnsupportedSystem(f"the LJ force's switching distance ({switch} nm) must be positive and at most the cutoff ({cutoff} nm)")
    n = system.getNumParticles()
    if fit is None:
        tab = {cn.getTabulatedFunctionName(i): cn.getTabulatedFunction(i).getFunctionParameters()
               for i in range(cn.getNumTabulatedFunctions())}
        nt = tab["acoef"][0]
        A, B = list(tab["acoef"][2]), list(tab["bcoef"][2])
        types = [int(cn.getParticleParameters(i)[0]) for i in range(n)]
    else:
        types, nt, A, B = fit[:4]
    lj_atoms = None
    if cn.getNumInteractionGroups() == 1:
        s1, s2 = cn.getInteractionGroupParameters(0)
        if set(s1) != set(s2):
            raise UnsupportedSystem("only a single symmetric interaction group (S, S) is supported on the LJ force")
        lj_atoms = set(s1)
    elif cn.getNumInteractionGroups() != 0:
        raise UnsupportedSystem("only a single symmetric interaction group (S, S) is supported on the LJ force")
    excl = {tuple(sorted(cn.getExclusionParticles(k))) for k in range(cn.getNumExclusions())}
    exc = {tuple(sorted(nb.getExceptionParameters(k)[:2])) for k in range(nb.getNumExceptions())}
    if excl != exc:
        raise UnsupportedSystem("the LJ CustomNonbondedForce's exclusions differ from the NonbondedForce exceptions")
    lrc = 0.0
    if cn.getUseLongRangeCorrection() and not fsw:
        # (force switching: OpenMM integrates the force's own expression, zero beyond the cutoff, so the coefficient is 0)
        lrc = ljfit.custom_lrc_coefficient(n, types, nt, A, B, cutoff, switch, group=lj_atoms)
    if lj_atoms is not None and len(lj_atoms) < n:   # extra type nt: no LJ with anything
        A2, B2 = [0.0] * (nt + 1) ** 2, [0.0] * (nt + 1) ** 2
        for a in range(nt):
            for b in range(nt):
                A2[a * (nt + 1) + b], B2[a * (nt + 1) + b] = A[a * nt + b], B[a * nt + b]
        A, B = A2, B2
        types = [t if i in lj_atoms else nt for i, t in enumerate(types)]
        nt += 1
    for k in range(nb.getNumParticles()):
        if nb.getParticleParameters(k)[2].value_in_unit(unit.kilojoule_per_mole) != 0.0:
            raise UnsupportedSystem("LJ both in the NonbondedForce and in a CustomNonbondedForce")
    return LJTables(ci, cutoff, switch, nt, A, B, types, lrc, 1 if fsw else 0)


def lj_from_nonbonded(system, nb):
    """AMBER-style: per-particle sigma/epsilon in the NonbondedForce, Lorentz-Berthelot rules."""
    from openmm import unit
    cutoff = nb.getCutoffDistance().value_in_unit(unit.nanometer)
    switch = nb.getSwitchingDistance().value_in_unit(unit.nanometer) if nb.getUseSwitchingFunction() else cutoff
    n = system.getNumParticles()
    se = []
    for i in range(n):
        _, sig, eps = nb.getParticleParameters(i)
        sig, eps = sig.value_in_unit(unit.nanometer), eps.value_in_unit(unit.kilojoule_per_mole)
        se.append((sig if eps != 0 else 0.0, eps))   # sigma is irrelevant without epsilon
    if not 0 < switch <= cutoff:
        raise UnsupportedSystem(f"the NonbondedForce's switching distance ({switch} nm) must be positive and at most the cutoff ({cutoff} nm)")
    classes = {}
    for k in se:
        classes[k] = classes.get(k, 0) + 1
        if len(classes) > MAX_TYPES:   # before the nt^2 tables are allocated
            raise UnsupportedSystem(f"more than {MAX_TYPES} distinct (sigma, epsilon) LJ types (VroommNonbondedForce supports at most {MAX_TYPES})")
    keys = sorted(classes)
    index = {k: t for t, k in enumerate(keys)}
    nt = len(keys)
    A, B = [0.0] * nt * nt, [0.0] * nt * nt
    for a, (sa, ea) in enumerate(keys):
        for b, (sb, eb) in enumerate(keys):
            sig, eps = 0.5 * (sa + sb), math.sqrt(ea * eb)
            A[a * nt + b], B[a * nt + b] = 4 * eps * sig ** 12, 4 * eps * sig ** 6
    disp = 0.0
    if nb.getUseDispersionCorrection():
        raw = {}
        for i in range(n):   # OpenMM groups by the raw (sigma, epsilon) pairs
            _, sig, eps = nb.getParticleParameters(i)
            key = (sig.value_in_unit(unit.nanometer), eps.value_in_unit(unit.kilojoule_per_mole))
            raw[key] = raw.get(key, 0) + 1
        disp = _dispersion_coefficient(raw, n, cutoff, switch)
    return LJTables(None, cutoff, switch, nt, A, B, [index[k] for k in se], disp)


def lj_tables(system, nb):
    """The LJTables VroommNonbondedForce gets: from the main LJ CustomNonbondedForce if there is one, else the NonbondedForce."""
    main = main_lj_force(system, nb)
    if main is not None:
        return lj_from_custom(system, nb, main[1], main[2])
    return lj_from_nonbonded(system, nb)
