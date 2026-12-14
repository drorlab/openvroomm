"""Expected error of fixed-interval pair lists (VROOMMNB_TL2_SAFE=0), GROMACS-style (Pall & Hess 2013; GROMACS's
verlet-buffer-tolerance), for VroommNonbondedForce's two-level tile lists.

With fixed intervals the inner list (cutoff + prune buffer, re-pruned every n_prune steps) and the outer list
(cutoff + skin, rebuilt every n_list steps) can miss a pair that was outside the list radius when the list was made and
moved inside the cutoff before the next refresh. As in GROMACS, every atom is assumed to move ballistically and
independently during a list lifetime t: Gaussian displacement with variance kT t^2 / m per dimension (constrained atoms:
the constraint group's centre-of-mass motion plus a bounded rotation, see _sigma2). Real atoms collide and so move less;
the lists keep every atom within the buffer of a 16-atom chunk's bounding box, not of the atom itself, so they hold more
pairs than this model assumes. Both make the estimate an upper bound in practice (validated against measured missed-
pair errors).

For a pair at distance r0 > r_b (the list radius) the final distance r has the density of |r0 + d| with d an isotropic
Gaussian of per-dimension variance s^2 = s_i^2 + s_j^2:
    p(r | r0) = r / (r0 s sqrt(2 pi)) [exp(-(r - r0)^2 / 2 s^2) - exp(-(r + r0)^2 / 2 s^2)],
so with partner density rho_j the expected number of missed pairs per unit of final distance is
    N(r) = 4 pi rho_j int_{r_b}^inf r0^2 p(r | r0) dr0,   r < cutoff,
and the missed pair interaction V_ij(r) (switched LJ + the prolate short-range Coulomb, both exactly as VroommNonbondedForce
evaluates them) is integrated against it numerically: no Taylor expansion of V at the cutoff is needed.

Reported per system: the signed expected energy error, the expected absolute error (no cancellation between missed
repulsive and attractive pairs: what this module uses as the bound), and the expected RMS force error relative to the
system's force RMS. 'drift' divides the absolute per-atom error by the list lifetime, in GROMACS's units
(kJ/mol/ps per atom; GROMACS's default verlet-buffer-tolerance is 0.005).

    from vroommnb import listbuffer
    est = listbuffer.estimate(stock_system, positions, temperature=310, dt=0.0035, prune_buffer=0.05, prune_every=5,
                              skin=0.2, rebuild_every=20)
    print(est)                      # energy / force errors of each list and the total
    env, est, passing = listbuffer.choose(stock_system, positions, temperature=310, dt=0.0035, tolerance=0.005)
    os.environ.update(env)          # before creating the Context

The pair model is the one accelerate() converts to: the LJ type tables, cutoff and switch come from vroommnb.lj.lj_tables()
(the converter's own reading of the System, whatever LJ form it has), the charges from the NonbondedForce (the largest
|q| over a parameter-offset range, for alchemical charges) and the prolate splitting from the same c. Systems with
virtual sites are refused (their motion is not ballistic); use strict lists there.
"""
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import openmm as mm
from openmm import unit

from .limits import lj_cap, lj_cap_point

last_choice = None              # accelerate(list_tolerance=...)'s chosen settings and their Estimate
KB = 0.00831446261815324        # kJ/mol/K
KE = 138.935456                 # ONE_4PI_EPS0, kJ mol^-1 nm e^-2


@dataclass
class ListError:
    """Expected error of one list (or of both, for the total) at its oldest age."""
    energy: float        # signed expected missed energy, kJ/mol (whole system)
    energy_abs: float    # expected sum of |missed pair energies|, kJ/mol
    force_rel: float     # expected RMS force error / RMS force
    drift: float         # energy_abs per atom / list lifetime, kJ/mol/ps per atom
    def __str__(self):
        return (f"E {self.energy:+.3g} kJ/mol, |E| {self.energy_abs:.3g} kJ/mol, force rel RMS {self.force_rel:.2g}, "
                f"drift {self.drift:.3g} kJ/mol/ps/atom")


@dataclass
class Estimate:
    inner: ListError
    outer: ListError
    total: ListError
    def __str__(self):
        return f"inner list: {self.inner}\nouter list: {self.outer}\ntotal:      {self.total}"


def _charge_bound(nb):
    """Per-particle charge for the estimate: the NonbondedForce's, or with particle charge offsets the largest |q| over the
    offsets' range (each driving parameter anywhere in [0, 1] or at its default, whichever is wider)."""
    n = nb.getNumParticles()
    q0 = np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n)])
    if not nb.getNumParticleParameterOffsets():
        return q0
    default = {nb.getGlobalParameterName(p): nb.getGlobalParameterDefaultValue(p) for p in range(nb.getNumGlobalParameters())}
    lo, hi = q0.copy(), q0.copy()
    for k in range(nb.getNumParticleParameterOffsets()):
        pname, i, cs = nb.getParticleParameterOffset(k)[:3]
        a, b = min(0.0, default.get(pname, 0.0)), max(1.0, default.get(pname, 1.0))
        lo[i] += min(cs * a, cs * b); hi[i] += max(cs * a, cs * b)
    return np.where(np.abs(hi) >= np.abs(lo), hi, lo)


def _pair_model(system):
    """Per-particle LJ types, the type tables, charges, cutoff and switch of the pair potential that accelerate() converts a
    stock (unconverted) System to: vroommnb.lj.lj_tables() is the converter's own reading of the LJ (NonbondedForce
    sigma/epsilon, an acoef/bcoef table, or any fitted 12-6 CustomNonbondedForce, with its interaction group)."""
    from .lj import lj_tables
    nbs = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nbs) != 1:
        raise ValueError(f"expected exactly one NonbondedForce, found {len(nbs)}")
    nb = nbs[0]
    lj = lj_tables(system, nb)
    nt = lj.num_types
    A = np.array(lj.A, dtype=float).reshape(nt, nt); B = np.array(lj.B, dtype=float).reshape(nt, nt)
    cap = lj_cap_point(A, B, lj.cutoff, lj.switch, bool(lj.switch_mode))   # the kernels' per-pair LJ cap (terms.cuh ljCap)
    return lj.cutoff, lj.switch, np.array(lj.types, dtype=int), A, B, _charge_bound(nb), lj.switch_mode, cap


def _require_ballistic(system):
    if any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
        raise ValueError("the ballistic displacement model does not cover virtual sites (they have no mass and move with "
                         "their parents): use strict lists")


class _Displacement:
    """_sigma2 for one System and one set of positions: masses, constraint groups and group geometry are read once (one
    list search evaluates ~80 lags, and reading them through the API dominated the search), the t dependence per call."""

    def __init__(self, system, positions):
        n = system.getNumParticles()
        self.m = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)])
        parent = list(range(n))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for k in range(system.getNumConstraints()):
            a, b, _ = system.getConstraintParameters(k)
            ra, rb = find(a), find(b)
            if ra != rb: parent[ra] = rb
        groups = defaultdict(list)
        for i in range(n): groups[find(i)].append(i)
        x = np.asarray(positions)
        self.groups = []   # (members, total mass, 2 d^2 / 3 per member)
        for members in groups.values():
            if len(members) < 2: continue
            mem = np.array(members); M = self.m[mem].sum()
            com = (self.m[mem, None] * x[mem]).sum(0) / M
            self.groups.append((mem, M, 2 * np.sum((x[mem] - com) ** 2, axis=1) / 3))
        self.memo = {}

    def __call__(self, kT, t):
        key = (kT, t)
        if key not in self.memo:
            free = np.where(self.m > 0, kT * t * t / np.maximum(self.m, 1e-30), 0.0)
            s2 = free.copy()
            for mem, M, rot in self.groups:
                s2[mem] = np.minimum(free[mem], kT * t * t / M + rot)
            self.memo[key] = s2
        return self.memo[key]


def geometry_digest(system, positions):
    """A short hash of what _Displacement reads from the positions: each constraint group's members and rounded
    per-member offset (2 d^2 / 3, to 1e-4 nm^2). Part of the pair-list cache key."""
    import hashlib
    if unit.is_quantity(positions):
        positions = positions.value_in_unit(unit.nanometer)
    positions = np.array([[c for c in p] for p in positions])
    h = hashlib.sha256()
    for mem, M, rot in _Displacement(system, positions).groups:
        h.update(np.asarray(mem, dtype=np.int64).tobytes())
        h.update(np.round(rot, 4).tobytes())
    return h.hexdigest()[:16]


def _sigma2(system, positions, kT, t):
    """Per-atom displacement variance (nm^2, per dimension) after time t. Free atoms: kT t^2 / m. Atoms in a
    constraint group (rigid water, X-H bonds): the group's centre of mass moves as kT t^2 / M, and the atom's offset d
    from it rotates; a rotation moves it by at most 2|d|, so its per-dimension variance is bounded by 2 d^2 / 3 and by
    its free-atom value kT t^2 / m_i (GROMACS also corrects constrained atoms, with a different approximation)."""
    return _Displacement(system, positions)(kT, t)


def _short_range(rc, c=10.0):
    """The prolate short-range Coulomb kernel s(r) = 1/r - u_lr(r) and its derivative, as accelerate() sets it up
    (splitting parameter c, default 10; C2: s, s', s'' vanish at the cutoff)."""
    from .prolate import Splitting
    sp = Splitting(rc, kind="prolate", c=float(c), c2=True)
    def s(r):
        u, du = sp.u_lr(r)
        return 1.0 / r - u, -1.0 / (r * r) - du
    return s


def _missed_density(r, sigma, rb, rho=1.0, n0=400):
    """N(r) / rho: expected missed partners per unit final distance, for relative-displacement sigma, list radius rb."""
    r0 = rb + np.linspace(0, 9 * sigma, n0)
    w = np.full(n0, r0[1] - r0[0]); w[0] *= 0.5; w[-1] *= 0.5
    R = r[:, None]; R0 = r0[None, :]
    p = R / (R0 * sigma * math.sqrt(2 * math.pi)) * (np.exp(-(R - R0) ** 2 / (2 * sigma * sigma)) - np.exp(-(R + R0) ** 2 / (2 * sigma * sigma)))
    return 4 * math.pi * rho * (p * (R0 ** 2) * w).sum(1)


def _one_list(model, s2, volume, n_atoms, force_ms, rb, t, s_coul, nsig_classes=12, nr=240):
    rc, rs, types, A, B, q, smode, (s1, e1) = model
    if t <= 0:
        return ListError(0.0, 0.0, 0.0, 0.0)
    # atom classes: (LJ type, charge, displacement-variance bin); sigma bins are geometric, the class takes the bin's max
    lo, hi = max(s2[s2 > 0].min(), 1e-12), s2.max()
    edges = np.geomspace(lo, hi * (1 + 1e-9), nsig_classes + 1) if hi > lo else np.array([lo, hi * (1 + 1e-9)])
    sbin = np.clip(np.searchsorted(edges, s2, side="right") - 1, 0, len(edges) - 2)
    keys, counts = np.unique(np.stack([types, np.round(q, 4) * 1e4, sbin]).T, axis=0, return_counts=True)
    cls_t = keys[:, 0].astype(int); cls_q = keys[:, 1] / 1e4; cls_s2 = edges[keys[:, 2].astype(int) + 1]
    # pair potential on an r grid below the cutoff, where the missed pairs end up
    smax = math.sqrt(2 * cls_s2.max())
    r = np.linspace(max(rc - 9 * smax - (rb - rc), 0.05), rc, nr)
    dr = r[1] - r[0]
    sr, dsr = s_coul(r)
    sw = np.ones_like(r); dsw = np.zeros_like(r)
    if rs < rc:
        x = np.clip((r - rs) / (rc - rs), 0, 1)
        sw = 1 + x ** 3 * (-10 + x * (15 - 6 * x)); dsw = x ** 2 * (-30 + x * (60 - 30 * x)) / (rc - rs)
    ir6 = r ** -6
    if smode and rs < rc:
        # CHARMM force switch (vroommnb.ljfit.fswitch_energy): A g12 - B g6 and its -dE/dr, r <= rc on this grid
        inner = r < rs; ir3 = r ** -3
        c12, c6 = rc ** 6 / (rc ** 6 - rs ** 6), rc ** 3 / (rc ** 3 - rs ** 3)
        g12 = np.where(inner, ir6 * ir6 - (rs * rc) ** -6, c12 * (ir6 - rc ** -6) ** 2)
        g6 = np.where(inner, ir6 - (rs * rc) ** -3, c6 * (ir3 - rc ** -3) ** 2)
        h12 = np.where(inner, 12 * ir6 * ir6 / r, 12 * c12 * (ir6 - rc ** -6) * ir6 / r)
        h6 = np.where(inner, 6 * ir6 / r, 6 * c6 * (ir3 - rc ** -3) * ir3 / r)
        fsw_e = lambda a, b: a * g12 - b * g6
        fsw_f = lambda a, b: a * h12 - b * h6
    E = Eabs = F2 = 0.0
    dens = {}
    nc = len(keys)
    for a in range(nc):
        for b in range(a, nc):
            sigma = math.sqrt(cls_s2[a] + cls_s2[b])
            key = round(sigma, 12)
            if key not in dens:
                dens[key] = _missed_density(r, sigma, rb) * dr
            Nr = dens[key]
            ta, tb = cls_t[a], cls_t[b]
            if smode and rs < rc:
                elj, flj = fsw_e(A[ta, tb], B[ta, tb]), fsw_f(A[ta, tb], B[ta, tb])
            else:
                elj0 = (A[ta, tb] * ir6 - B[ta, tb]) * ir6
                flj0 = (12 * A[ta, tb] * ir6 - 6 * B[ta, tb]) * ir6 / r      # -dE/dr
                elj = elj0 * sw; flj = flj0 * sw - elj0 * dsw
            elj, fr = lj_cap(elj, flj / r, r, s1[ta, tb], e1[ta, tb]); flj = fr * r
            qq = KE * cls_q[a] * cls_q[b]
            V = elj + qq * sr; Fm = flj - qq * dsr                           # pair energy, |force| along the pair
            pairs = counts[a] * counts[b] / volume * (0.5 if a == b else 1.0)   # rho_j * n_i (pairs once)
            E += pairs * float((Nr * V).sum()); Eabs += pairs * float((Nr * np.abs(V)).sum())
            F2 += 2 * pairs * float((Nr * Fm * Fm).sum())                    # each missed pair: both atoms
    force_rel = math.sqrt(F2 / n_atoms / force_ms) if force_ms > 0 else float("nan")
    return ListError(E, Eabs, force_rel, Eabs / n_atoms / t)


def _setup(system, positions, temperature, box=None):
    model = _pair_model(system)
    if box is None:
        box = system.getDefaultPeriodicBoxVectors()
    vecs = [v.value_in_unit(unit.nanometer) if unit.is_quantity(v) else v for v in box]
    volume = abs(float(np.linalg.det(np.array([[c for c in v] for v in vecs]))))
    x = positions.value_in_unit(unit.nanometer) if unit.is_quantity(positions) else positions
    x = np.array([[c for c in p] for p in x])
    return model, x, volume, KB * temperature


def _force_ms(system, positions, box=None):
    """Mean |F|^2 of the System's nonbonded forces on the CPU (the scale the relative force error refers to), or NaN when
    a CPU Context cannot be built for it (e.g. a CUDA-only force): then only the force_rel report is lost, not the choice."""
    try:
        return _force_ms_cpu(system, positions, box)
    except Exception:
        return float("nan")


def _force_ms_cpu(system, positions, box=None):
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    keep = [i for i in range(s.getNumForces()) if isinstance(s.getForce(i), (mm.NonbondedForce, mm.CustomNonbondedForce))]
    for i in range(s.getNumForces()):
        s.getForce(i).setForceGroup(1 if i in keep else 0)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    if box is not None:
        c.setPeriodicBoxVectors(*box)
    c.setPositions(positions)
    f = c.getState(getForces=True, groups={1}).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    del c   # before the System copy it uses (Python may free locals in any order)
    return float(np.mean(np.sum(np.asarray(f) ** 2, axis=1)))


def measure_displacement(context, steps=200, every=1):
    """Empirical per-atom displacement variances (nm^2, per dimension) from a short run of context's integrator:
    returns lag (in steps) -> array, averaged over time origins. Use with estimate(displacement=...) in place of the
    ballistic model, which overestimates the motion of colliding atoms over longer list lifetimes."""
    frames = []
    for k in range(steps // every + 1):
        if k:
            context.getIntegrator().step(every)   # between samples only: no step after the last one
        frames.append(context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float64))
    X = np.array(frames)
    out = {}
    for lag in range(1, len(frames)):
        d = X[lag:] - X[:-lag]
        out[lag * every] = np.mean(np.sum(d * d, axis=2), axis=0) / 3
    return out


def estimate(system, positions, temperature, dt, prune_buffer, prune_every, skin, rebuild_every, box=None, force_ms=None,
             displacement=None, c=10.0):
    """Expected errors of the inner list (cutoff + prune_buffer, pruned every prune_every steps) and the outer list
    (cutoff + skin, rebuilt every rebuild_every steps) at their oldest ages, for a stock (unconverted) System at the
    given positions (nm, or a Quantity), temperature (K) and step size (ps). The total adds the two (a union bound).
    displacement: measure_displacement()'s result (lag in steps -> per-atom variance) instead of the ballistic model.
    c: the prolate splitting parameter the System is converted with (accelerate(..., c=))."""
    _require_ballistic(system)
    model, x, volume, kT = _setup(system, positions, temperature, box)
    disp = _Displacement(system, x)
    if force_ms is None:
        force_ms = _force_ms(system, positions, box)
    n = system.getNumParticles(); rc = model[0]; s_coul = _short_range(rc, c)
    t_in, t_out = (prune_every - 1) * dt, (rebuild_every - 1) * dt
    def s2(lag, t):
        if displacement is None or lag == 0:
            return disp(kT, t)
        if lag not in displacement:
            raise ValueError(f"no measured displacement at a lag of {lag} steps (have up to {max(displacement)})")
        return displacement[lag]
    inner = _one_list(model, s2(prune_every - 1, t_in), volume, n, force_ms, rc + prune_buffer, t_in, s_coul)
    outer = _one_list(model, s2(rebuild_every - 1, t_out), volume, n, force_ms, rc + skin, t_out, s_coul)
    total = ListError(inner.energy + outer.energy, inner.energy_abs + outer.energy_abs,
                      math.hypot(inner.force_rel, outer.force_rel), inner.drift + outer.drift)
    return Estimate(inner, outer, total)


DEFAULT_SKINS = (0.15, 0.2, 0.25, 0.3, 0.4)   # outer skins choose() tries (nm)


def choose(system, positions, temperature, dt, tolerance=0.005, displacement=None, box=None,
           skins=None, rebuild_every=(5, 10, 15, 20, 25, 30, 40),
           prune_buffers=(0.02, 0.03, 0.05, 0.08, 0.1, 0.15), prune_every=(2, 3, 4, 5, 6, 8, 10), c=10.0):
    """VROOMMNB_* settings for fixed-interval lists whose estimated drift (inner + outer, estimate().total.drift) is at
    most tolerance, in GROMACS's units (kJ/mol/ps per atom; GROMACS's default verlet-buffer-tolerance is 0.005).
    displacement=None uses GROMACS's ballistic displacement model; measure_displacement()'s result uses measured motion.
    The inner and outer lists are estimated independently (their errors add), and among the passing combinations the
    one with the lowest list-maintenance cost (a heuristic: rebuilds cost 3x a prune; larger radii a little) is chosen.
    c: the prolate splitting parameter the System is converted with. Systems with virtual sites are refused (ValueError).
    skins: the outer skins to try (default DEFAULT_SKINS; accelerate() passes those whose stencil fits the box).
    Returns (env, Estimate, all passing combinations as (cost, settings) sorted by cost)."""
    if skins is None:
        skins = DEFAULT_SKINS
    _require_ballistic(system)
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature {temperature} K: the ballistic model needs a positive temperature (use strict lists)")
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"tolerance {tolerance} must be finite and positive")
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"time step {dt} ps must be finite and positive")
    if displacement is not None:
        need = sorted({k - 1 for k in tuple(prune_every) + tuple(rebuild_every) if k - 1 != 0})
        missing = [lag for lag in need if lag not in displacement]
        if missing:
            raise ValueError(f"no measured displacement at lags of {missing} steps (have {sorted(displacement)})")
    model, x, volume, kT = _setup(system, positions, temperature, box)
    disp = _Displacement(system, x)
    force_ms = _force_ms(system, positions, box)
    n = system.getNumParticles(); rc = model[0]; s_coul = _short_range(rc, c)
    def s2(lag, t):
        if displacement is None or lag == 0:
            return disp(kT, t)
        return displacement[lag]
    inner = {(b, k): _one_list(model, s2(k - 1, (k - 1) * dt), volume, n, force_ms, rc + b, (k - 1) * dt, s_coul)
             for b in prune_buffers for k in prune_every}
    outer = {(sk, k): _one_list(model, s2(k - 1, (k - 1) * dt), volume, n, force_ms, rc + sk, (k - 1) * dt, s_coul)
             for sk in skins for k in rebuild_every}
    passing = []
    for (b, npr), ei in inner.items():
        for (sk, nl), eo in outer.items():
            if npr > nl or b > sk or not (ei.drift + eo.drift <= tolerance):   # NaN drift fails, not passes
                continue
            cost = 3.0 / nl + 1.0 / npr + 1.5 * b + 0.3 * sk
            passing.append((cost, {"skin": sk, "rebuild_every": nl, "prune_buffer": b, "prune_every": npr,
                                   "drift": ei.drift + eo.drift}))
    if not passing:
        raise ValueError(f"no setting in the grid meets the tolerance {tolerance}; use the guaranteed lists (default)")
    passing.sort(key=lambda c: c[0])
    best = passing[0][1]
    est = estimate(system, x, temperature, dt, best["prune_buffer"], best["prune_every"], best["skin"], best["rebuild_every"],
                   box=box, force_ms=force_ms, displacement=displacement, c=c)
    env = {"VROOMMNB_ALGO": "tl2", "VROOMMNB_TL2_SAFE": "0", "VROOMMNB_SKIN": str(best["skin"]),
           "VROOMMNB_NLIST_EVERY": str(best["rebuild_every"]), "VROOMMNB_PRUNE_SKIN": str(best["prune_buffer"]),
           "VROOMMNB_PRUNE_EVERY": str(best["prune_every"])}
    return env, est, passing
