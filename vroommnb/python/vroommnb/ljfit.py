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

import openmm as mm

from .limits import MAX_TYPES

R_FIT = (0.35, 0.5)          # nm: A, B solved from these two distances
R_CHECK = (0.25, 0.7, 1.0)   # verified at these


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
    for r in R_CHECK:
        e = energy_at(r)
        pred = A * r ** -12 - B * r ** -6
        scale = abs(A) * r ** -12 + abs(B) * r ** -6 + 1e-9
        if abs(e - pred) > 1e-6 * scale:
            raise NotLJ(f"energy is not A/r^12 - B/r^6 (at r={r}: {e:.6g} vs {pred:.6g})")


class _PairEvaluator:
    """Energy of one pair under a copy of a CustomNonbondedForce or CustomBondForce (fp64)."""

    def __init__(self, force):
        s = mm.System()
        s.addParticle(1.0); s.addParticle(1.0)
        bond = isinstance(force, mm.CustomBondForce)
        f = mm.CustomBondForce(force.getEnergyFunction()) if bond else mm.CustomNonbondedForce(force.getEnergyFunction())
        nparam = force.getNumPerBondParameters() if bond else force.getNumPerParticleParameters()
        for i in range(nparam):
            f.addPerBondParameter(force.getPerBondParameterName(i)) if bond else f.addPerParticleParameter(force.getPerParticleParameterName(i))
        for i in range(force.getNumGlobalParameters()):
            f.addGlobalParameter(force.getGlobalParameterName(i), force.getGlobalParameterDefaultValue(i))
        if not bond:
            for i in range(force.getNumTabulatedFunctions()):
                f.addTabulatedFunction(force.getTabulatedFunctionName(i),
                                       mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force.getTabulatedFunction(i))))
            for i in range(force.getNumComputedValues()):
                f.addComputedValue(*force.getComputedValueParameters(i))
            f.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
            f.addParticle([0.0] * nparam); f.addParticle([0.0] * nparam)
        else:
            f.addBond(0, 1, [0.0] * nparam)
        s.addForce(f)
        self.bond, self.f = bond, f
        self.ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))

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


def fit_custom_lj(cn):
    """(types, nt, A, B) for a 12-6 CustomNonbondedForce: one type per distinct parameter set."""
    expr = cn.getEnergyFunction()
    globals_used = _uses(expr, [cn.getGlobalParameterName(i) for i in range(cn.getNumGlobalParameters())])
    if globals_used:
        raise NotLJ(f"energy depends on global parameters {globals_used} (an alchemical force?)")
    if cn.getNumEnergyParameterDerivatives() or cn.getNumFunctions() != cn.getNumTabulatedFunctions():
        raise NotLJ("parameter derivatives are not supported")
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
    for a in range(nt):
        for b in range(a, nt):
            ev.set(keys[a], keys[b])
            Aab, Bab = ev.fit()
            ev.set(keys[b], keys[a])
            Aba, Bba = ev.fit()
            if abs(Aab - Aba) > 1e-9 * (abs(Aab) + 1e-30) or abs(Bab - Bba) > 1e-9 * (abs(Bab) + 1e-30):
                raise NotLJ("the pair energy is not symmetric in the two particles")
            A[a * nt + b] = A[b * nt + a] = Aab
            B[a * nt + b] = B[b * nt + a] = Bab
    return types, nt, A, B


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


def fold_14_bonds(system, exception_index):
    """CustomBondForces that are pure 12-6 terms on exception pairs: returns [(force index, [(exception, A, B)])].
    exception_index: {(min(i,j), max(i,j)): k}."""
    out = []
    for fi, f in enumerate(system.getForces()):
        if not isinstance(f, mm.CustomBondForce) or f.getNumBonds() == 0 or f.usesPeriodicBoundaryConditions():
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
                    cache[key] = ev.fit()
                terms.append((k,) + cache[key])
        except NotLJ:
            continue
        out.append((fi, terms))
    return out
