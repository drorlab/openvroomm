"""The converters: a System's NonbondedForce + LJ force(s) -> one VroommNonbondedForce (erfc with the NonbondedForce's
reciprocal space, or prolate splitting with VroommNonbondedForce's own smooth PME)."""
import math

import openmm

from . import ljfit
from .alchemical import absorb_alchemical
from .vroommnb_swig import VroommNonbondedForce
from .limits import ONE_4PI_EPS0, lj_cap, lj_cap_point, lj_switched
from .lj import UnsupportedSystem, lj_tables


def convert_charmm(system, alpha, column_width=0, fold_14=True, skip_rigid_water=False):
    """erfc direct space in VroommNonbondedForce, reciprocal space left to the NonbondedForce (CHARMM or AMBER: any System
    the converter supports). In place; returns the system. alpha: the Ewald alpha the NonbondedForce uses (pin it with
    setPMEParameters so both agree). skip_rigid_water: see _rigid_water_exceptions."""
    _convert(system, column_width, alpha=alpha, fold_14=fold_14, skip_rigid_water=skip_rigid_water)
    return system


convert_system = convert_charmm   # the name says CHARMM, but AMBER-style systems convert the same way


def convert_charmm_prolate(system, c=10.0, spacing=None, order=5, column_width=0, poly_terms=8, box=None, fold_14=True,
                           influence=None, skip_rigid_water=False):
    """In place; returns (system, info) with the chosen reciprocal grid. spacing: target grid spacing in
    nm (default cutoff/5 for order 5, cutoff/6 for order 4, cutoff/4 for order 6 -- the splitting
    scales with r/rc, so this keeps the accuracy independent of the cutoff: (1.5-4)e-4 relative RMS
    force error, about half of OpenMM's PME at tolerance 5e-4).
    box: (Lx, Ly, Lz) or three box vectors (reduced triclinic form), nm, that the grid is sized for
    (default: the System's default box -- pass the state's box if it differs).
    influence: the influence function's B-spline denominator, "spme" (Essmann's |b(m)|^2) or
    "averaged" (the stencil power averaged over a particle's position in its grid cell; needed for
    odd orders, otherwise within ~1% of "spme" in force error). Default: "averaged"
    for odd orders, "spme" for even ones.
    skip_rigid_water: see _rigid_water_exceptions."""
    info = {}
    _convert(system, column_width, prolate=dict(c=c, spacing=spacing, order=order, poly_terms=poly_terms, box=box,
                                                influence=influence), info=info,
             fold_14=fold_14, skip_rigid_water=skip_rigid_water)
    return system, info


def _box_vectors(box):
    """(Lx, Ly, Lz) or three vectors in OpenMM's reduced triclinic form -> three 3-lists (nm)."""
    from openmm import unit
    box = [v.value_in_unit(unit.nanometer) if unit.is_quantity(v) else v for v in box]
    if all(isinstance(v, (int, float)) for v in box):
        return [[float(box[0]), 0.0, 0.0], [0.0, float(box[1]), 0.0], [0.0, 0.0, float(box[2])]]
    vecs = [[float(x) for x in v] for v in box]
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = vecs
    if not all(math.isfinite(x) for v in vecs for x in v) or min(ax, by, cz) <= 0:
        raise ValueError("box vectors must be finite with positive diagonal lengths")
    if not (ay == az == bz == 0 and abs(bx) <= 0.5 * ax + 1e-9 and abs(cx) <= 0.5 * ax + 1e-9 and abs(cy) <= 0.5 * by + 1e-9):
        raise ValueError("box vectors must be in OpenMM's reduced form")
    return vecs


def _smooth_size(n):
    """Smallest m >= n whose prime factors are all <= 7 (fast cuFFT sizes)."""
    if n < 1:
        raise ValueError(f"grid size {n} must be positive")
    m = n
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


_INFLUENCE = {"spme": 0, "averaged": 1}
_RC_OVER_H = {4: 6.0, 5: 5.0, 6: 4.0}   # default grid spacing cutoff/x per B-spline order


def _prolate_setup(force, cutoff, default_box, c, spacing, order, poly_terms, box=None, influence=None):
    import numpy as np
    from numpy.polynomial import chebyshev as C
    from .prolate import Splitting
    sp = Splitting(cutoff, kind="prolate", c=c, c2=True)
    # G(s) = F(s)/s is a Chebyshev series in y = 2 s^2 - 1 (s = r/rc); u_lr = G/rc and
    # (du_lr/dr)/r = 2 G'(s^2)/rc^3 = 4 dG/dy / rc^3. Each is truncated separately (Chebyshev
    # truncation is near-minimax), then converted to the power basis in y for Horner in fp32.
    dG = C.chebder(sp._G)
    tail_e = float(np.abs(sp._G[poly_terms:]).sum()) / abs(sp.G0)
    tail_f = float(np.abs(dG[poly_terms:]).sum()) * 4 / cutoff ** 3 * cutoff ** 2   # relative to 1/rc^2 at rc
    if tail_e > 2e-6 or tail_f > 1e-5:
        raise ValueError(f"{poly_terms} polynomial terms are too few (relative errors {tail_e:.1e}, {tail_f:.1e})")
    e_poly = C.cheb2poly(sp._G[:poly_terms]) / cutoff
    f_poly = C.cheb2poly(dG[:poly_terms]) * 4 / cutoff ** 3
    force.setLongRangeKernel(list(map(float, e_poly)), list(map(float, f_poly)), sp.u_lr0(), sp.m2)
    vecs = _box_vectors(default_box if box is None else box)
    if order not in _RC_OVER_H:
        raise ValueError("B-spline order must be 4, 5 or 6")
    spacing = cutoff / _RC_OVER_H[order] if spacing is None else spacing
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError(f"grid spacing {spacing} must be finite and positive")
    if influence is None:
        influence = "averaged" if order % 2 else "spme"
    lengths = [math.sqrt(sum(x * x for x in v)) for v in vecs]
    n = [_smooth_size(int(math.ceil(L / spacing))) for L in lengths]
    # |k| bound over the grid: k = 2 pi (m1 g1 + m2 g2 + m3 g3), g_d the rows of H^-1, |m_d| <= n_d/2
    (ax, _, _), (bx, by, _), (cx, cy, cz) = vecs
    rows = [(1 / ax, -bx / (ax * by), (bx * cy - cx * by) / (ax * by * cz)), (0, 1 / by, -cy / (by * cz)), (0, 0, 1 / cz)]
    kmax = 1.05 * 2 * math.pi * sum(nd / 2 * math.sqrt(sum(x * x for x in g)) for nd, g in zip(n, rows))
    nk = 16384
    dk = kmax / (nk - 1)
    H = sp.H(np.arange(nk) * dk)
    if influence not in _INFLUENCE:
        raise ValueError(f"influence must be one of {sorted(_INFLUENCE)}")
    if order % 2 and influence == "spme":
        raise ValueError("odd B-spline orders need influence='averaged' (|b(m)|^2 nearly vanishes near Nyquist)")
    force.setReciprocalSpace(n[0], n[1], n[2], order, dk, list(map(float, H)))
    force.setReciprocalInfluence(_INFLUENCE[influence])
    return dict(grid=n, order=order, c=c, kmax=kmax, box=vecs, spacing=spacing, influence=influence)


def _rigid_water_exceptions(system, nb):
    """Exceptions whose two atoms belong to one rigid 3-atom molecule (three constraints, as SETTLE water),
    leaving out atoms with charge offsets, exceptions with offsets and virtual sites.
    Without its exception the pair still gets the pair kernel's qq (1/r - u) + capped LJ and the reciprocal
    qq u, i.e. a central force at a fixed distance. Inside a rigid body such forces add no net force or
    torque, so the constraints remove them and dynamics are unchanged; the energy is a constant, added back
    from the constraint distances. Forces read from the State then carry these along-bond terms, and the
    energy minimizer (constraints as restraints) sees them: dynamics only."""
    from openmm import unit
    n = system.getNumParticles()
    parent = list(range(n))
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    dist = {}
    for k in range(system.getNumConstraints()):
        a, b, d = system.getConstraintParameters(k)
        dist[(min(a, b), max(a, b))] = d.value_in_unit(unit.nanometer)
        parent[root(a)] = root(b)
    size, ncons = {}, {}
    for i in range(n):
        size[root(i)] = size.get(root(i), 0) + 1
    for a, b in dist:
        ncons[root(a)] = ncons.get(root(a), 0) + 1
    skip = {nb.getParticleParameterOffset(k)[1] for k in range(nb.getNumParticleParameterOffsets())}
    skip |= {i for i in range(n) if system.isVirtualSite(i)}
    offset_ex = {nb.getExceptionParameterOffset(k)[1] for k in range(nb.getNumExceptionParameterOffsets())}
    out = []
    for k in range(nb.getNumExceptions()):
        i, j = nb.getExceptionParameters(k)[:2]
        r = root(i)
        if k in offset_ex or i in skip or j in skip or r != root(j) or size[r] != 3 or ncons.get(r) != 3:
            continue
        out.append((k, dist[(min(i, j), max(i, j))]))
    return out


def _nonbonded_force(system):
    """(index, force) of the System's one NonbondedForce, which must use PME or Ewald."""
    nbs = [i for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce)]
    if len(nbs) != 1:
        raise UnsupportedSystem(f"expected exactly one NonbondedForce, found {len(nbs)}")
    nb = system.getForce(nbs[0])
    if nb.getNonbondedMethod() not in (openmm.NonbondedForce.PME, openmm.NonbondedForce.Ewald):
        raise UnsupportedSystem("PME or Ewald required")
    if not nb.getIncludeDirectSpace():
        raise UnsupportedSystem("NonbondedForce with setIncludeDirectSpace(False) is not supported")
    if nb.getReciprocalSpaceForceGroup() not in (-1, nb.getForceGroup()):
        raise UnsupportedSystem("NonbondedForce with a reciprocal-space force group different from its own group is not "
                                "supported (VroommNonbondedForce computes both in one group)")
    return nbs[0], nb


def _build_force(system, nb, lj, alpha, column_width):
    """The VroommNonbondedForce with its LJ table, dispersion coefficient (moved from the NonbondedForce, whose own one is
    switched off) and particles. Returns (force, charges)."""
    from openmm import unit
    n = system.getNumParticles()
    force = VroommNonbondedForce(lj.cutoff, lj.switch, alpha if alpha is not None else 0.0)
    force.setSwitchMode(lj.switch_mode)
    force.setColumnWidth(column_width)
    force.setTypeTable(lj.num_types, lj.A, lj.B)
    force.setDispersionCoefficient(lj.dispersion)
    nb.setUseDispersionCorrection(False)
    q = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n)]
    for i in range(n):
        force.addParticle(q[i], lj.types[i])
    return force, q


def _add_charge_offsets(force, nb):
    """The NonbondedForce's global parameters and alchemical particle charge offsets."""
    params = [nb.getGlobalParameterName(p) for p in range(nb.getNumGlobalParameters())]
    for p in range(nb.getNumGlobalParameters()):
        force.addGlobalParameter(params[p], nb.getGlobalParameterDefaultValue(p))
    for k in range(nb.getNumParticleParameterOffsets()):
        pname, i, cs, ss, es = nb.getParticleParameterOffset(k)
        if ss != 0 or es != 0:
            raise UnsupportedSystem("sigma/epsilon parameter offsets on the NonbondedForce are not supported")
        if cs != 0:   # zero offsets (OpenFE writes some) would only make that parameter's changes re-push charges
            force.addParticleParameterOffset(pname, i, cs)


def _rigid_water_drops(system, nb, lj, q, keep=()):
    """skip_rigid_water: {exception index: distance} of the exceptions to leave out, and the constant energy they would
    add: KE (cp - qq)/r - the pair kernel's LJ at that distance (switched, then capped as the kernel does). keep: exception
    indices that must stay (a folded 1-4 LJ term needs them). Refused when a rigid distance reaches the cutoff (the pair
    kernel's Coulomb then is not qq/r) or the exception has LJ."""
    from openmm import unit
    dropped = {}
    for k, r in _rigid_water_exceptions(system, nb):
        if k in keep:
            continue
        if nb.getExceptionParameters(k)[4].value_in_unit(unit.kilojoule_per_mole) != 0:
            raise UnsupportedSystem("a rigid-water exception has LJ (skip_rigid_water)")
        if r >= lj.cutoff:
            raise UnsupportedSystem(f"a rigid-water distance ({r:.3f} nm) is not below the cutoff (skip_rigid_water)")
        dropped[k] = r
    e_const = 0.0
    nt, A, B, types = lj.num_types, lj.A, lj.B, lj.types
    for k, r in dropped.items():
        i, j, cp = nb.getExceptionParameters(k)[:3]
        a = types[i] * nt + types[j]
        # the pair kernel's switched LJ, capped as the kernels do
        fsw = bool(lj.switch_mode)
        elj, fr = lj_switched(A[a], B[a], r, lj.cutoff, lj.switch, fsw)
        elj = float(lj_cap(elj, fr, r, *lj_cap_point(A[a], B[a], lj.cutoff, lj.switch, fsw))[0])
        e_const += ONE_4PI_EPS0 * (cp.value_in_unit(unit.elementary_charge**2) - q[i] * q[j]) / r - elj
    return dropped, e_const


def _add_exceptions(force, nb, dropped):
    """Every NonbondedForce exception (1-2, 1-3 and 1-4 Coulomb, exclusions) not in dropped, and their charge offsets:
    handled entirely by VroommNonbondedForce. Returns {NonbondedForce exception index: VroommNonbondedForce exception index}."""
    from openmm import unit
    if nb.getExceptionsUsePeriodicBoundaryConditions():
        raise UnsupportedSystem("exceptions with periodic boundary conditions are not supported")
    old_index = {}
    for k in range(nb.getNumExceptions()):
        if k in dropped:
            continue
        old_index[k] = len(old_index)
        i, j, cp, sig, eps = nb.getExceptionParameters(k)
        force.addException(i, j, cp.value_in_unit(unit.elementary_charge**2), sig.value_in_unit(unit.nanometer),
                           eps.value_in_unit(unit.kilojoule_per_mole))
    for k in range(nb.getNumExceptionParameterOffsets()):
        pname, e, cs, ss, es = nb.getExceptionParameterOffset(k)
        if es != 0 or (ss != 0 and nb.getExceptionParameters(e)[4].value_in_unit(unit.kilojoule_per_mole) != 0):
            raise UnsupportedSystem("exception sigma/epsilon offsets are not supported")
        if cs != 0:   # zero offsets (OpenFE writes some, on lambda_sterics_core too) would only re-push charges
            force.addExceptionParameterOffset(pname, old_index[e], cs)
    return old_index


def _components(system, skip_forces=()):
    """Partition of the particles into molecules as OpenMM's Context finds them (connected through constraints, virtual
    sites and the particle groups of bonded forces), ignoring the forces at the indices in skip_forces."""
    n = system.getNumParticles()
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def join(group):
        group = list(group)
        for a in group[1:]:
            ra, rb = find(group[0]), find(a)
            if ra != rb: parent[ra] = rb
    for k in range(system.getNumConstraints()):
        join(system.getConstraintParameters(k)[:2])
    for i in range(n):
        if system.isVirtualSite(i):
            vs = system.getVirtualSite(i)
            join([i] + [vs.getParticle(p) for p in range(vs.getNumParticles())])
    O = openmm
    simple = {O.HarmonicBondForce: ("getNumBonds", "getBondParameters", 2), O.CustomBondForce: ("getNumBonds", "getBondParameters", 2),
              O.HarmonicAngleForce: ("getNumAngles", "getAngleParameters", 3), O.CustomAngleForce: ("getNumAngles", "getAngleParameters", 3),
              O.PeriodicTorsionForce: ("getNumTorsions", "getTorsionParameters", 4), O.RBTorsionForce: ("getNumTorsions", "getTorsionParameters", 4),
              O.CustomTorsionForce: ("getNumTorsions", "getTorsionParameters", 4)}
    for fi, f in enumerate(system.getForces()):
        if fi in skip_forces:
            continue
        for cls, (num, get, k) in simple.items():
            if isinstance(f, cls):
                for b in range(getattr(f, num)()):
                    join(getattr(f, get)(b)[:k])
                break
        else:
            if isinstance(f, O.CustomCompoundBondForce):
                for b in range(f.getNumBonds()):
                    join(f.getBondParameters(b)[0])
            elif isinstance(f, O.CMAPTorsionForce):
                for b in range(f.getNumTorsions()):
                    join(f.getTorsionParameters(b)[1:9])
            elif isinstance(f, O.CustomCentroidBondForce):
                for b in range(f.getNumBonds()):
                    join(p for g in f.getBondParameters(b)[0] for p in f.getGroupParameters(g)[0])
            elif isinstance(f, O.CustomHbondForce):
                for b in range(f.getNumAcceptors()):
                    join([x for x in f.getAcceptorParameters(b)[:3] if x >= 0])
                for b in range(f.getNumDonors()):
                    join([x for x in f.getDonorParameters(b)[:3] if x >= 0])
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return frozenset(frozenset(g) for g in groups.values())


def foldable_14(system, exc_index, refused=None):
    """ljfit.fold_14_bonds, minus the forces whose removal would change the molecules (the bond they hold is then the
    only link between fragments: they stay in OpenMM). Returns [(force index, terms)]."""
    cands = ljfit.fold_14_bonds(system, exc_index, refused)
    if not cands:
        return []
    whole = _components(system)
    out, removed = [], set()
    for fi, terms in cands:
        if _components(system, removed | {fi}) == whole:
            out.append((fi, terms)); removed.add(fi)
    return out


def _fold_14(system, nb, force, old_index, folds):
    """1-4 LJ bond forces (CHARMM-GUI, GROMACS) -> exception LJ (folds from foldable_14). Returns the forces' indices."""
    for fi, terms in folds:
        for k, a12, b6 in terms:
            force.addExceptionLJ(old_index[k], a12, b6)
    return [fi for fi, _ in folds]


def _add_constant(system, e_const, group):
    """A constant energy in the given force group: a one-particle CustomExternalForce with no force (it joins no
    particles, so the System's molecules are unchanged)."""
    const = openmm.CustomExternalForce(repr(e_const))
    const.addParticle(0, [])
    const.setForceGroup(group)
    system.addForce(const)


def _convert(system, column_width, alpha=None, prolate=None, info=None, fold_14=True, skip_rigid_water=False):
    """Shared by both converters. LJ comes either from an LJ-table CustomNonbondedForce (CHARMM,
    NBFIX) or from the NonbondedForce itself (AMBER: Lorentz-Berthelot, exception LJ, dispersion
    correction). Besides plain systems this handles the usual alchemical (FEP) layout:
    NonbondedForce particle/exception charge offsets driven by global parameters, the LJ-table
    force restricted to one interaction group (S, S) -- atoms outside S get an LJ-free type -- and
    soft-core / intramolecular LJ CustomNonbondedForces (absorbed if recognized, else left in the System).
    Atomic: a refusal (or any error) leaves the System's forces as they were."""
    backup = openmm.XmlSerializer.serialize(system)
    try:
        return _convert_unguarded(system, column_width, alpha, prolate, info, fold_14, skip_rigid_water)
    except BaseException:
        saved = openmm.XmlSerializer.deserialize(backup)
        for i in reversed(range(system.getNumForces())):
            system.removeForce(i)
        for f in saved.getForces():
            system.addForce(openmm.XmlSerializer.clone(f))
        raise


def _convert_unguarded(system, column_width, alpha, prolate, info, fold_14, skip_rigid_water):
    from openmm import unit
    nb_index, nb = _nonbonded_force(system)
    molecules = _components(system)
    lj = lj_tables(system, nb)
    if abs(nb.getCutoffDistance().value_in_unit(unit.nanometer) - lj.cutoff) >= 1e-9:
        raise UnsupportedSystem("the LJ force's cutoff differs from the NonbondedForce's")
    force, q = _build_force(system, nb, lj, alpha, column_width)
    _add_charge_offsets(force, nb)
    if prolate is not None:
        box = [[x for x in v.value_in_unit(unit.nanometer)] for v in system.getDefaultPeriodicBoxVectors()]
        info.update(_prolate_setup(force, lj.cutoff, box, **prolate))
    exc_index = {tuple(sorted(nb.getExceptionParameters(k)[:2])): k for k in range(nb.getNumExceptions())}
    folds = foldable_14(system, exc_index) if fold_14 else []
    keep = {k for _, terms in folds for k, _, _ in terms}   # folded LJ lands on these exceptions
    dropped, e_const = _rigid_water_drops(system, nb, lj, q, keep) if skip_rigid_water else ({}, 0.0)
    old_index = _add_exceptions(force, nb, dropped)
    force.setForceGroup(nb.getForceGroup())
    folded = _fold_14(system, nb, force, old_index, folds)
    alch = absorb_alchemical(system, force, lj.cutoff, lj.force_index)
    if info is not None:
        info["alchemical_forces_absorbed"] = len(alch)
        info["folded_14_forces"] = len(folded)
        info["rigid_water_exceptions_skipped"] = len(dropped)
    if dropped:
        _add_constant(system, e_const, nb.getForceGroup())
    # erfc mode keeps the NonbondedForce for reciprocal space only
    absorbed = ([lj.force_index] if lj.force_index is not None else []) + folded + alch
    if prolate is None:
        nb.setIncludeDirectSpace(False)
        drop = absorbed
    else:
        drop = [nb_index] + absorbed
    for i in sorted(drop, reverse=True):
        system.removeForce(i)
    system.addForce(force)
    if _components(system) != molecules:
        raise UnsupportedSystem("the conversion would change the System's molecules (connectivity)")
    return system
