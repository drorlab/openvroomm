"""Turn the ways OpenMM systems express Lennard-Jones into what VroommNonbondedForce needs.

VroommNonbondedForce takes LJ as a type table (A/r^12 - B/r^6 per type pair) plus per-exception 12-6
terms. Systems arrive in several layouts; each one handled here would otherwise keep a slow
OpenMM kernel (or block the conversion):
  - fit_custom_lj: any CustomNonbondedForce whose energy is 12-6 in r for every pair of particle
    parameter sets -- CHARMM/parmed NBFIX tables (acoef/bcoef), per-particle sigma/epsilon with
    Lorentz-Berthelot or geometric (OPLS) combining, ... A and B are found by evaluating the
    force's own expression on a two-particle Reference context and verified at other distances,
    so any spelling of the expression works and anything that is not 12-6 is refused.
  - fold_14_bonds: 1-4 LJ in a separate CustomBondForce (CHARMM-GUI, GROMACS topologies) folded
    into VroommNonbondedForce's exceptions (one fewer kernel per step).
  - custom_lrc_coefficient: the long-range correction of a 12-6 CustomNonbondedForce, as OpenMM
    computes it.
"""
import math

import numpy as _np

import openmm as mm

from .limits import MAX_TYPES

R_FIT = (0.35, 0.5)          # nm: A, B solved from these two distances
R_CHECK = (0.22, 0.25, 0.3, 0.42, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)   # verified at these (spread over the cutoff range,
                                                                       # so a term confined to a shell is caught)


# Dense validation of a fitted (not analytically recognised) 12-6: the fit is made from two radii and was checked at the
# R_CHECK radii, which still lets through a term that is zero there but not between them (a window, a bump, a Gaussian).
# So the actual expression is compared with the fitted A/r^12 - B/r^6 at N_DENSE radii from 0.8 sigma to the cutoff.
N_DENSE = 200
DENSE_RTOL = 1e-6            # |E - fit| <= DENSE_RTOL (|A| r^-12 + |B| r^-6 + 1e-9) at every dense radius
DENSE_R_MAX_NOCUTOFF = 1.2   # nm: upper end without a cutoff (the old R_CHECK maximum)
DENSE_R_MAX_BOND = 1.0       # nm: upper end for a folded 1-4 bond (bonded 1-4 distances are short)
DENSE_MAX_PAIRS = 3000       # type pairs validated; above this a deterministic sample (all diagonal pairs first) is used


class NotLJ(Exception):
    pass


def _uses(expr, names):
    import re
    return [n for n in names if re.search(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])", expr)]


def _solve_12_6(e1, e2, r1, r2):
    # e = A r^-12 - B r^-6: linear in (A, B)
    a11, a12, a21, a22 = r1 ** -12, -r1 ** -6, r2 ** -12, -r2 ** -6
    det = a11 * a22 - a12 * a21
    return (e1 * a22 - a12 * e2) / det, (a11 * e2 - a21 * e1) / det


def _check_12_6(A, B, energy_at):
    if not (math.isfinite(A) and math.isfinite(B)):
        raise NotLJ("the fitted 12-6 coefficients are not finite")
    for r in R_CHECK:
        e = energy_at(r)
        pred = A * r ** -12 - B * r ** -6
        if not math.isfinite(e):
            raise NotLJ(f"energy is not finite at r={r}")
        scale = abs(A) * r ** -12 + abs(B) * r ** -6 + 1e-9
        if abs(e - pred) > 1e-6 * scale:
            raise NotLJ(f"energy is not A/r^12 - B/r^6 (at r={r}: {e:.6g} vs {pred:.6g})")


def _clone(force, expr, extra=()):
    """(System, copy of force with energy expr and extra per-particle/bond parameters appended, no particles/bonds yet, nparam)."""
    s = mm.System()
    bond = isinstance(force, mm.CustomBondForce)
    f = mm.CustomBondForce(expr) if bond else mm.CustomNonbondedForce(expr)
    nparam = force.getNumPerBondParameters() if bond else force.getNumPerParticleParameters()
    for i in range(nparam):
        f.addPerBondParameter(force.getPerBondParameterName(i)) if bond else f.addPerParticleParameter(force.getPerParticleParameterName(i))
    for n in extra:
        f.addPerBondParameter(n) if bond else f.addPerParticleParameter(n)
    for i in range(force.getNumGlobalParameters()):
        f.addGlobalParameter(force.getGlobalParameterName(i), force.getGlobalParameterDefaultValue(i))
    if not bond:
        for i in range(force.getNumTabulatedFunctions()):
            f.addTabulatedFunction(force.getTabulatedFunctionName(i),
                                   mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force.getTabulatedFunction(i))))
        for i in range(force.getNumComputedValues()):
            f.addComputedValue(*force.getComputedValueParameters(i))
        f.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
    s.addForce(f)
    return s, f, nparam


class _PairEvaluator:
    """Energy of one pair under a copy of a CustomNonbondedForce or CustomBondForce (fp64)."""

    def __init__(self, force):
        s, f, nparam = _clone(force, force.getEnergyFunction())
        s.addParticle(1.0); s.addParticle(1.0)
        bond = isinstance(force, mm.CustomBondForce)
        if bond:
            f.addBond(0, 1, [0.0] * nparam)
        else:
            f.addParticle([0.0] * nparam); f.addParticle([0.0] * nparam)
        self.bond, self.f, self.force = bond, f, force
        self.r_max = DENSE_R_MAX_BOND if bond else (
            force.getCutoffDistance().value_in_unit(mm.unit.nanometer) if force.getNonbondedMethod() != mm.CustomNonbondedForce.NoCutoff else DENSE_R_MAX_NOCUTOFF)
        self.ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        self._dense = None

    def set(self, p1, p2=None):
        if self.bond:
            self.f.setBondParameters(0, 0, 1, list(p1))
        else:
            self.f.setParticleParameters(0, list(p1)); self.f.setParticleParameters(1, list(p2))
        self.f.updateParametersInContext(self.ctx)

    def energy(self, r):
        self.ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)])
        return self.ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)

    def fit(self):
        A, B = _solve_12_6(self.energy(R_FIT[0]), self.energy(R_FIT[1]), *R_FIT)
        _check_12_6(A, B, self.energy)
        return A, B


_DENSE_EXTRA = ("zzdvA", "zzdvB", "zzdvS")


class _DenseChecker:
    """Sum over N_DENSE radii of |E_expr - (A/r^12 - B/r^6)| / scale(r), evaluated in one Reference Context: the force's own
    expression wrapped as abs(E - fit)/scale (fit and scale as extra parameters), with N_DENSE two-particle interaction groups
    (or bonds) at the radii. The sum is >= the largest single relative deviation, so sum <= DENSE_RTOL implies every point is."""

    def __init__(self, ev):
        force, self.ev, self.bond = ev.force, ev, ev.bond
        main, _, defs = force.getEnergyFunction().partition(";")
        pa, pb, ps = (_DENSE_EXTRA if self.bond else ("(zzdvA1+zzdvA2)", "(zzdvB1+zzdvB2)", "(zzdvS1+zzdvS2)"))
        expr = f"abs(({main}) - ({pa}/r^12 - {pb}/r^6))/{ps}" + (";" + defs if defs.strip() else "")
        try:
            s, f, self.nparam = _clone(force, expr, _DENSE_EXTRA)
            for k in range(N_DENSE):
                s.addParticle(1.0); s.addParticle(1.0)
                if self.bond:
                    f.addBond(2 * k, 2 * k + 1, [0.0] * (self.nparam + 3))
                else:
                    f.addParticle([0.0] * (self.nparam + 3)); f.addParticle([0.0] * (self.nparam + 3))
                    f.addInteractionGroup({2 * k}, {2 * k + 1})
            self.f = f
            self.ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        except Exception as e:
            raise NotLJ(f"cannot build the dense 12-6 check ({e})")
        self.rmax = ev.r_max

    def grid(self, A, B):
        sigma = (A / B) ** (1 / 6) if (A > 0 and B > 0) else 0.3
        r0 = min(max(0.8 * sigma, 0.05), 0.5 * self.rmax)
        return r0 + (self.rmax - r0) * (_np.arange(N_DENSE) + 1) / N_DENSE

    def check(self, p1, p2, A, B):
        rs = self.grid(A, B)
        scale = abs(A) * rs ** -12 + abs(B) * rs ** -6 + 1e-9
        for k in range(N_DENSE):
            ex = [A, B, float(scale[k])]
            if self.bond:
                self.f.setBondParameters(k, 2 * k, 2 * k + 1, list(p1) + ex)
            else:
                self.f.setParticleParameters(2 * k, list(p1) + ex)
                self.f.setParticleParameters(2 * k + 1, list(p2) + [0.0, 0.0, 0.0])
        self.f.updateParametersInContext(self.ctx)
        self.ctx.setPositions([mm.Vec3(0, 0, 0) if i % 2 == 0 else mm.Vec3(float(rs[i // 2]), 0, 0) for i in range(2 * N_DENSE)])
        dev = self.ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
        if not (dev <= DENSE_RTOL):    # also False for nan
            # locate the worst radius for the message, from single-radius energies of the original expression
            self.ev.set(p1) if self.bond else self.ev.set(p1, p2)
            rel = lambda r: abs(self.ev.energy(float(r)) - (A * r ** -12 - B * r ** -6)) / (abs(A) * r ** -12 + abs(B) * r ** -6 + 1e-9)
            worst = float(max(rs, key=rel))
            raise NotLJ(f"energy is not A/r^12 - B/r^6 between the sampled radii (at r={worst:.4f}: "
                        f"{self.ev.energy(worst):.6g} vs {A * worst ** -12 - B * worst ** -6:.6g})")


def _dense(ev):
    if ev._dense is None:
        ev._dense = _DenseChecker(ev)
    return ev._dense


def fit_custom_lj(cn):
    """(types, nt, A, B) for a 12-6 CustomNonbondedForce: one type per distinct parameter set."""
    expr = cn.getEnergyFunction()
    globals_used = _uses(expr, [cn.getGlobalParameterName(i) for i in range(cn.getNumGlobalParameters())])
    if globals_used:
        raise NotLJ(f"energy depends on global parameters {globals_used} (an alchemical force?)")
    if cn.getNumEnergyParameterDerivatives() or cn.getNumFunctions() != cn.getNumTabulatedFunctions():
        raise NotLJ("parameter derivatives are not supported")
    if cn.getNumComputedValues():
        raise NotLJ("computed values (they may depend on global parameters or other particles' values)")
    classes, types = {}, []
    for i in range(cn.getNumParticles()):
        key = tuple(cn.getParticleParameters(i))
        types.append(classes.setdefault(key, len(classes)))
    keys = list(classes)
    nt = len(keys)
    if nt > MAX_TYPES:
        raise NotLJ(f"{nt} distinct particle parameter sets (at most {MAX_TYPES})")
    ev = _PairEvaluator(cn)
    A, B = [0.0] * nt * nt, [0.0] * nt * nt
    dense = None      # type pairs (a, b) validated densely: all of them, or a deterministic sample if there are very many
    if nt * (nt + 1) // 2 > DENSE_MAX_PAIRS:
        import random
        rng = random.Random(0)
        dense = {(a, a) for a in range(nt)}
        while len(dense) < DENSE_MAX_PAIRS:
            a, b = sorted((rng.randrange(nt), rng.randrange(nt)))
            dense.add((a, b))
    for a in range(nt):
        for b in range(a, nt):
            ev.set(keys[a], keys[b])
            Aab, Bab = ev.fit()
            ev.set(keys[b], keys[a])
            Aba, Bba = ev.fit()
            if abs(Aab - Aba) > 1e-9 * (abs(Aab) + 1e-30) or abs(Bab - Bba) > 1e-9 * (abs(Bab) + 1e-30):
                raise NotLJ("the pair energy is not symmetric in the two particles")
            if dense is None or (a, b) in dense:
                _dense(ev).check(keys[a], keys[b], Aab, Bab)
            A[a * nt + b] = A[b * nt + a] = Aab
            B[a * nt + b] = B[b * nt + a] = Bab
    return types, nt, A, B


def fswitch_energy(A, B, r, on, off):
    """CHARMM force-switched 12-6 LJ (vfswitch, Steinbach & Brooks 1994): A g12(r) - B g6(r), with g12 = r^-12 - on^-6 off^-6
    and g6 = r^-6 - on^-3 off^-3 below on; g12 = off^6/(off^6-on^6) (r^-6-off^-6)^2 and
    g6 = off^3/(off^3-on^3) (r^-3-off^-3)^2 from on to off; zero beyond off."""
    if r >= off:
        return 0.0
    if r < on:
        return A * (r ** -12 - (on * off) ** -6) - B * (r ** -6 - (on * off) ** -3)
    c12, c6 = off ** 6 / (off ** 6 - on ** 6), off ** 3 / (off ** 3 - on ** 3)
    return A * c12 * (r ** -6 - off ** -6) ** 2 - B * c6 * (r ** -3 - off ** -3) ** 2


def _fswitch_range(cn):
    """(on, off) of a vfswitch CustomNonbondedForce: the global parameters Ron and Roff (any case), else the constants of
    its step(on - r) / step(off - r) factors. Raises NotLJ if neither gives two distances."""
    import re
    g = {cn.getGlobalParameterName(i).lower(): cn.getGlobalParameterDefaultValue(i) for i in range(cn.getNumGlobalParameters())}
    if "ron" in g and "roff" in g:
        return g["ron"], g["roff"]
    num = r"[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?"
    vals = sorted({float(m) for m in re.findall(r"step\(\s*(" + num + r")\s*-\s*r\s*\)", cn.getEnergyFunction())})
    if len(vals) < 2:
        raise NotLJ("no Ron/Roff global parameters or step(on - r) constants in the energy")
    return vals[0], vals[-1]


def fit_custom_fswitch(cn):
    """(types, nt, A, B, (on, off)) for a CHARMM-GUI vfswitch CustomNonbondedForce: energy = A g12(r) - B g6(r) with the
    force-switch functions of fswitch_energy. The per-pair A and B are solved (linear, exactly) from the force's own energy at two
    distances below on, where g12 and g6 are known; the whole shape (switch region, zero beyond off) is then verified at other
    distances, so any spelling of the expression works (sigma/epsilon, rmin, acoef/bcoef tables) and anything else is refused."""
    if cn.getUseSwitchingFunction():
        raise NotLJ("force switching combined with a potential switching function")
    if cn.getNumEnergyParameterDerivatives() or cn.getNumFunctions() != cn.getNumTabulatedFunctions() or cn.getNumComputedValues():
        raise NotLJ("parameter derivatives / computed values are not supported")
    on, off = _fswitch_range(cn)
    cutoff = cn.getCutoffDistance().value_in_unit(mm.unit.nanometer)
    if not (0 < on < off) or abs(off - cutoff) > 1e-6:
        raise NotLJ("force switch range does not end at the cutoff")
    other = [n for n in (cn.getGlobalParameterName(i) for i in range(cn.getNumGlobalParameters())) if n.lower() not in ("ron", "roff")]
    if other:
        raise NotLJ(f"energy depends on global parameters {other}")
    classes, types = {}, []
    for i in range(cn.getNumParticles()):
        types.append(classes.setdefault(tuple(cn.getParticleParameters(i)), len(classes)))
    keys = list(classes)
    nt = len(keys)
    if nt > MAX_TYPES:
        raise NotLJ(f"{nt} distinct particle parameter sets (at most {MAX_TYPES})")
    ev = _PairEvaluator(cn)
    r1, r2 = (0.35, 0.5) if on > 0.6 else (0.5 * on, 0.7 * on)
    checks = [on * x for x in (0.45, 0.6, 0.75, 0.9, 0.99)] + [on + (off - on) * x for x in (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98)] \
        + [off * 1.01, off * 1.1, off * 1.5]
    A, B = [0.0] * nt * nt, [0.0] * nt * nt
    for a in range(nt):
        for b in range(a, nt):
            res = []
            for p, q in ((a, b), (b, a)):
                ev.set(keys[p], keys[q])
                e1, e2 = ev.energy(r1), ev.energy(r2)
                m = [[fswitch_energy(1, 0, r, on, off), fswitch_energy(0, 1, r, on, off)] for r in (r1, r2)]
                det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
                Aab, Bab = (e1 * m[1][1] - m[0][1] * e2) / det, (m[0][0] * e2 - m[1][0] * e1) / det
                if not (math.isfinite(Aab) and math.isfinite(Bab)):
                    raise NotLJ("the solved 12-6 coefficients are not finite")
                for r in checks:
                    e, pred = ev.energy(r), fswitch_energy(Aab, Bab, r, on, off)
                    scale = abs(Aab) * abs(fswitch_energy(1, 0, min(r, off * 0.999), on, off)) + abs(Bab) * abs(fswitch_energy(0, 1, min(r, off * 0.999), on, off)) + 1e-9
                    if not math.isfinite(e) or abs(e - pred) > 1e-6 * scale + (1e-9 if r > off else 0):
                        raise NotLJ(f"energy is not the CHARMM force-switched 12-6 form (at r={r}: {e:.6g} vs {pred:.6g})")
                res.append((Aab, Bab))
            if abs(res[0][0] - res[1][0]) > 1e-9 * (abs(res[0][0]) + 1e-30) or abs(res[0][1] - res[1][1]) > 1e-9 * (abs(res[0][1]) + 1e-30):
                raise NotLJ("the pair energy is not symmetric in the two particles")
            A[a * nt + b] = A[b * nt + a] = res[0][0]
            B[a * nt + b] = B[b * nt + a] = res[0][1]
    return types, nt, A, B, (on, off)


def custom_lrc_coefficient(n_particles, types, nt, A, B, cutoff, switch, group=None):
    """OpenMM's CustomNonbondedForce long-range correction for A/r^12 - B/r^6 (energy = coefficient / V):
    2 pi N^2 / (N (N+1)/2) * sum over class pairs of count * [int_rc^inf E r^2 dr + int_rs^rc (1-S) E r^2 dr]."""
    from scipy.integrate import quad
    counts = [0] * nt
    for i, t in enumerate(types):
        if group is None or i in group:
            counts[t] += 1

    def integral(a, b):
        tail = a / (9 * cutoff ** 9) - b / (3 * cutoff ** 3)
        if switch < cutoff:
            def f(r):
                x = (r - switch) / (cutoff - switch)
                return x ** 3 * (10 + x * (-15 + x * 6)) * (a * r ** -12 - b * r ** -6) * r * r
            tail += quad(f, switch, cutoff, epsabs=0, epsrel=1e-10)[0]
        return tail

    total = 0.0
    for p in range(nt):
        for q in range(p, nt):
            if group is None:
                cnt = counts[p] * (counts[p] + 1) / 2 if p == q else counts[p] * counts[q]
            else:   # OpenMM's interaction-group count: distinct ordered pairs within the group
                cnt = counts[p] * (counts[p] - 1) / 2 if p == q else counts[p] * counts[q]
            if cnt:
                total += cnt * integral(A[p * nt + q], B[p * nt + q])
    n = float(n_particles)
    return 2 * math.pi * n * n * total / (n * (n + 1) / 2)


def fold_14_bonds(system, exception_index, refused=None):
    """CustomBondForces that are pure 12-6 terms on exception pairs: returns [(force index, [(exception, A, B)])].
    exception_index: {(min(i,j), max(i,j)): k}. Every term is validated densely against its fitted 12-6 (0.8 sigma to
    DENSE_R_MAX_BOND); a force that fails stays in OpenMM, and if refused is a list, (force index, reason) is appended."""
    out = []
    nb_groups = {f.getForceGroup() for f in system.getForces() if isinstance(f, mm.NonbondedForce)}
    for fi, f in enumerate(system.getForces()):
        if not isinstance(f, mm.CustomBondForce) or f.getNumBonds() == 0 or f.usesPeriodicBoundaryConditions():
            continue
        if nb_groups and f.getForceGroup() not in nb_groups:   # folding would move it into the nonbonded force's group
            continue
        if _uses(f.getEnergyFunction(), [f.getGlobalParameterName(i) for i in range(f.getNumGlobalParameters())]):
            continue
        if f.getNumEnergyParameterDerivatives():
            continue
        terms, cache, ev = [], {}, None
        try:
            for b in range(f.getNumBonds()):
                i, j, params = f.getBondParameters(b)
                k = exception_index.get((min(i, j), max(i, j)))
                if k is None:
                    raise NotLJ("bond on a pair that is not an exception")
                key = tuple(params)
                if key not in cache:
                    ev = ev or _PairEvaluator(f)
                    ev.set(key)
                    AB = ev.fit()
                    _dense(ev).check(key, None, *AB)
                    cache[key] = AB
                terms.append((k,) + cache[key])
        except NotLJ as e:
            if refused is not None:
                refused.append((fi, str(e)))
            continue
        out.append((fi, terms))
    return out
