"""LJ detection and tables: which force carries a System's LJ, and its type tables for VroommNonbondedForce."""
import math
from typing import List, NamedTuple, Optional

import openmm

from . import ljfit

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
        if f.getEnergyFunction().replace(" ", "") == _TABLE_EXPR:
            fit = None
        else:
            try:
                fit = ljfit.fit_custom_lj(f)
            except ljfit.NotLJ:
                continue
        size = (system.getNumParticles() if f.getNumInteractionGroups() == 0
                else max(len(f.getInteractionGroupParameters(g)[0]) for g in range(f.getNumInteractionGroups())))
        if best is None or size > best[0]:
            best = (size, i, fit)
    return best


def lj_from_custom(system, nb, ci, fit):
    """CHARMM-style: LJ in a CustomNonbondedForce (NBFIX table or fitted 12-6), NonbondedForce epsilons zero."""
    from openmm import unit
    cn = system.getForce(ci)
    cutoff = cn.getCutoffDistance().value_in_unit(unit.nanometer)
    switch = cn.getSwitchingDistance().value_in_unit(unit.nanometer) if cn.getUseSwitchingFunction() else cutoff
    n = system.getNumParticles()
    if fit is None:
        tab = {cn.getTabulatedFunctionName(i): cn.getTabulatedFunction(i).getFunctionParameters()
               for i in range(cn.getNumTabulatedFunctions())}
        nt = tab["acoef"][0]
        A, B = list(tab["acoef"][2]), list(tab["bcoef"][2])
        types = [int(cn.getParticleParameters(i)[0]) for i in range(n)]
    else:
        types, nt, A, B = fit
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
    if cn.getUseLongRangeCorrection():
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
    return LJTables(ci, cutoff, switch, nt, A, B, types, lrc)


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
    classes = {}
    for k in se:
        classes[k] = classes.get(k, 0) + 1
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
