"""Edge cases of the Python conversion layer (accelerate / check / convert / listbuffer): each case is a refusal that leaves
the System unchanged, or an exact agreement (Reference platform; CUDA cases run when a GPU is present).

usage: python test_conversion_edges.py
  check_vs_convert   check() refuses what the converter refuses (periodic exceptions, exception LJ offsets, a custom-LJ
                     cutoff that differs) and judges the box= override, not the System's default box; System unchanged
  estimator_model    listbuffer's pair model = the converted force's type tables, switch, cutoff and charges (a fitted
                     custom 0.01/r^6, charge offsets), the prolate c reaches the estimate and the cache key
  virtual_sites      strict lists (and a ValueError from listbuffer.choose); a failing force-RMS Context does not block choose
  fastlmi_classes    the Python port of FastLMI's constraint classifier; a coupled chain keeps OpenMM's integrator
  rigid_water        skip_rigid_water with a switched and a capped triangle is exact; with a folded 1-4 term (was a KeyError);
                     refused when the distance reaches the cutoff; the constant energy joins no atoms
  molecules          folding that would disconnect fragments is not done; molecules unchanged by every conversion
  misc               measure_displacement's step count, the cache (validated, atomic), the docstring example,
                     accelerate_simulation's platform / precision, the kernel's validation of VROOMMNB_* overrides (CUDA)
Exits nonzero on any failure.
"""
import itertools
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
from vroommnb import listbuffer
from vroommnb.lj import UnsupportedSystem
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("conversion_edges")

acc = sys.modules["vroommnb.accelerate"]   # the package attribute `accelerate` is the function

NM, KJ = unit.nanometer, unit.kilojoule_per_mole
REF = mm.Platform.getPlatformByName("Reference")


def _cuda_usable():
    try:
        s = mm.System(); s.addParticle(1.0)
        mm.Context(s, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CUDA"))
        return True
    except Exception:
        return False


HAVE_CUDA = _cuda_usable()
failures, checks = [], 0


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def xml(system):
    return mm.XmlSerializer.serialize(system)


def refuses(name, system, **kw):
    """accelerate() raises UnsupportedSystem, check() says not ok, and the System is as it was."""
    before = xml(system)
    box = kw.get("box")
    rep = acc.check(system, box)
    try:
        acc.accelerate(system, **kw)
        raised = False
    except UnsupportedSystem:
        raised = True
    check(name, raised and not rep.ok and xml(system) == before, f"raised {raised}, check.ok {rep.ok}, unchanged {xml(system) == before}")


def energy(system, pos, box=None):
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), REF)
    if box is not None:
        ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(pos)
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)


def grid(n_cells, spacing, jitter, seed=0):
    rng = np.random.default_rng(seed)
    pts = [np.array(p) * spacing + 0.4 for p in itertools.product(range(n_cells), repeat=3)]
    return np.array(pts) + rng.uniform(-jitter, jitter, (len(pts), 3))


def fluid(n=27, L=2.6, cutoff=0.8, switch=None, periodic_exc=False):
    """Charged LJ particles (AMBER style: LJ in the NonbondedForce) with two bonded pairs; returns (system, positions)."""
    s = mm.System()
    s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(cutoff)
    nb.setUseDispersionCorrection(False)
    if switch:
        nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(switch)
    for i in range(n):
        s.addParticle(12.0)
        nb.addParticle(0.3 if i % 2 == 0 else -0.3, 0.3, 0.4)
    nb.setExceptionsUsePeriodicBoundaryConditions(periodic_exc)
    for a, b in ((0, 1), (2, 3)):
        nb.addException(a, b, -0.09, 0.3, 0.0)
    s.addForce(nb)
    bonds = mm.HarmonicBondForce()
    bonds.addBond(0, 1, 0.15, 1000.0); bonds.addBond(2, 3, 0.15, 1000.0)
    s.addForce(bonds)
    pos = grid(3, L / 3.3, 0.04)[:n]
    return s, pos


def custom_lj(system, expr, params=(), values=None, cutoff=0.8, switch=None):
    """Move the LJ of a fluid() System into a CustomNonbondedForce (epsilons zeroed in the NonbondedForce)."""
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    cn = mm.CustomNonbondedForce(expr)
    for p in params:
        cn.addPerParticleParameter(p)
    cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    cn.setCutoffDistance(cutoff)
    if switch:
        cn.setUseSwitchingFunction(True); cn.setSwitchingDistance(switch)
    for i in range(nb.getNumParticles()):
        q, sig, eps = nb.getParticleParameters(i)
        cn.addParticle([sig.value_in_unit(NM), eps.value_in_unit(KJ)][:len(params)] if params else [])
        nb.setParticleParameters(i, q, sig, 0.0)
    for k in range(nb.getNumExceptions()):
        cn.addExclusion(*nb.getExceptionParameters(k)[:2])
    system.addForce(cn)
    return cn


def converted_force(system, **kw):
    """A VroommNonbondedForce of a converted deep copy of system."""
    s = mm.XmlSerializer.deserialize(xml(system))
    acc.accelerate(s, list_tolerance="strict", **kw)
    return [vroommnb.VroommNonbondedForce.cast(f) for f in s.getForces() if vroommnb.VroommNonbondedForce.cast(f)][0], s


def tables_of(force):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(mm.XmlSerializer.serialize(force))   # the tables have no Python getter
    nt = force.getNumTypes()
    A, B = (np.array([float(v.get("v")) for v in root.find(tag)]).reshape(nt, nt) for tag in ("TableA", "TableB"))
    types = [force.getParticleParameters(i)[1] for i in range(force.getNumParticles())]
    return A, B, np.array(types)


# ------------------------------------------------------------------------------------------------ check vs converter
def case_check_vs_convert():
    s, _ = fluid(periodic_exc=True)
    refuses("periodic exceptions refused by check() and accelerate()", s)

    s, _ = fluid()
    nb = s.getForce(0)
    nb.addGlobalParameter("lam", 1.0)
    nb.setExceptionParameters(0, 0, 1, -0.09, 0.3, 0.2)   # exception with LJ
    nb.addExceptionParameterOffset("lam", 0, 0.0, 0.0, 0.5)   # and an epsilon offset on it
    refuses("exception epsilon offsets refused", s)

    s, _ = fluid()
    custom_lj(s, "4*epsilon*((sigma/r)^12-(sigma/r)^6); sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)",
              ("sigma", "epsilon"), cutoff=0.9)
    # such a force is not taken as the LJ (it stays in OpenMM); check() and the converter must say the same thing
    rep, s2 = acc.check(s), mm.XmlSerializer.deserialize(xml(s))
    try:
        acc.accelerate(s2, list_tolerance="strict")
        ok = True
    except UnsupportedSystem:
        ok = False
    left = sum(isinstance(f, mm.CustomNonbondedForce) for f in s2.getForces())
    check("custom-LJ with another cutoff: check() agrees with the converter (stays in OpenMM)", ok == rep.ok and left == 1,
          f"check.ok {rep.ok}, converted {ok}, custom forces left {left}")

    # box override: the default box is too small, the override is fine, and the other way round
    s, _ = fluid(L=1.8)
    big = [mm.Vec3(2.6, 0, 0), mm.Vec3(0, 2.6, 0), mm.Vec3(0, 0, 2.6)]
    check("check() uses the box= override (small default box, big override: ok)", acc.check(s, big).ok and not acc.check(s).ok)
    s2, pos = fluid()
    small = [mm.Vec3(1.8, 0, 0), mm.Vec3(0, 1.8, 0), mm.Vec3(0, 0, 1.8)]
    check("check() uses the box= override (big default box, small override: refused)", not acc.check(s2, small).ok and acc.check(s2).ok)
    refuses("accelerate(box=small) refused, System unchanged", s2, box=small)
    refuses("accelerate(box=bad triclinic) refused", s2, box=[mm.Vec3(2.6, 0, 0), mm.Vec3(1.9, 2.6, 0), mm.Vec3(0, 0, 2.6)])
    s3, _ = fluid(L=1.8)
    try:
        acc.accelerate(s3, box=big, list_tolerance="strict")
        ok = True
    except UnsupportedSystem as e:
        ok = False
    check("accelerate(box=big) converts a System whose default box is small", ok)
    s4, _ = fluid()
    try:
        acc.accelerate(s4, box=(2.6, 2.6, 2.6), list_tolerance="strict")
        ok = True
    except Exception as e:
        ok = False
    check("box as (Lx, Ly, Lz)", ok)


# ------------------------------------------------------------------------------------------------------- estimator
def case_estimator_model():
    forms = {
        "fitted custom 0.01/r^6": ("0.01/r^6", (), 0.8, None),
        "custom 12-6 with a switch": ("4*epsilon*((sigma/r)^12-(sigma/r)^6); sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)",
                                      ("sigma", "epsilon"), 0.8, 0.65),
    }
    for name, (expr, params, rc, sw) in forms.items():
        s, _ = fluid()
        custom_lj(s, expr, params, cutoff=rc, switch=sw)
        s.getForce(0).setUseSwitchingFunction(False)
        force, _ = converted_force(s)
        A, B, types = tables_of(force)
        rcm, rsm, typ, A2, B2, q, smode = listbuffer._pair_model(s)[:7]
        qf = np.array([force.getParticleParameters(i)[0] for i in range(force.getNumParticles())])
        ok = (np.allclose(A, A2, rtol=TOL["estimator_tables"]["rtol"], atol=TOL["estimator_tables"]["atol"]) and np.allclose(B, B2, rtol=TOL["estimator_tables"]["rtol"], atol=TOL["estimator_tables"]["atol"]) and (types == typ).all()
              and abs(rcm - force.getCutoffDistance()) < TOL["estimator_tables"]["distance"] and abs(rsm - force.getSwitchingDistance()) < TOL["estimator_tables"]["distance"]
              and np.allclose(q, qf) and smode == force.getSwitchMode())
        check(f"estimator tables = converted force's ({name})", ok, f"B {B2.ravel()[:1]} vs {B.ravel()[:1]}")
    # charge offsets: the estimate uses the largest |q| over the offset range
    s, pos = fluid()
    nb = s.getForce(0)
    nb.addGlobalParameter("lam", 0.5)
    nb.addParticleParameterOffset("lam", 4, -1.0, 0.0, 0.0)    # q 0.3 -> -0.7 at lam = 1
    nb.addParticleParameterOffset("lam", 5, 0.2, 0.0, 0.0)     # q -0.3 -> -0.1
    q = listbuffer._pair_model(s)[5]
    check("charge offsets: max |q| over the offset range", abs(q[4] + 0.7) < TOL["charge_offsets"]["charge"] and abs(q[5] + 0.3) < TOL["charge_offsets"]["charge"] and abs(q[0] - 0.3) < TOL["charge_offsets"]["charge"],
          f"q4 {q[4]:.3f} q5 {q[5]:.3f}")

    # c reaches the estimate and the cache key
    s, pos = fluid()
    v = dict(temperature=300.0, dt=0.004, prune_buffer=0.05, prune_every=4, skin=0.15, rebuild_every=10, force_ms=1.0)
    e10 = listbuffer.estimate(s, pos, c=10.0, **v).total.drift
    e14 = listbuffer.estimate(s, pos, c=14.0, **v).total.drift
    check("prolate c changes the estimate", e10 != e14, f"{e10:.4g} vs {e14:.4g}")
    x = xml(s)
    k0 = acc._list_cache_path(x, 300.0, 0.004, 0.005, None, 10.0, 0)
    check("cache key carries c and the offsets", k0 and acc._list_cache_path(x, 300.0, 0.004, 0.005, None, 14.0, 0) != k0
          and acc._list_cache_path(x, 300.0, 0.004, 0.005, None, 10.0, 3) != k0)


# --------------------------------------------------------------------------------------------------- virtual sites
def vsite_system():
    s, pos = fluid()
    nb = s.getForce(0)
    i = s.addParticle(0.0)
    nb.addParticle(0.2, 0.3, 0.0)
    s.setVirtualSite(i, mm.TwoParticleAverageSite(6, 8, 0.5, 0.5))
    nb.addException(i, 6, 0.0, 0.3, 0.0)
    return s, np.vstack([pos, 0.5 * (pos[6] + pos[8])])


def case_virtual_sites():
    s, pos = vsite_system()
    try:
        listbuffer.choose(s, pos, 300.0, 0.004)
        raised = False
    except ValueError:
        raised = True
    check("listbuffer.choose refuses virtual sites", raised)
    integ = mm.LangevinMiddleIntegrator(300, 1, 0.004)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s2 = mm.XmlSerializer.deserialize(xml(s))
        acc.accelerate(s2, integ, positions=pos)
    cp = [vroommnb.VroommNonbondedForce.cast(f) for f in s2.getForces() if vroommnb.VroommNonbondedForce.cast(f)][0]
    check("virtual sites: strict lists with a PerformanceWarning",
          cp.getPairListMode() == vroommnb.VroommNonbondedForce.Automatic and any("virtual" in str(x.message) for x in w))

    # a force-RMS Context that cannot be built does not block the choice
    s, pos = fluid()
    orig = listbuffer._force_ms_cpu
    def boom(*a, **k):
        raise mm.OpenMMException("no CPU kernel")
    listbuffer._force_ms_cpu = boom
    try:
        env, est, _ = listbuffer.choose(s, pos, 300.0, 0.004, tolerance=1.0, skins=(0.3,), rebuild_every=(10,),
                                        prune_buffers=(0.1,), prune_every=(4,))
        ok = "VROOMMNB_SKIN" in env and np.isnan(est.total.force_rel)
    except Exception as e:
        ok = False
    finally:
        listbuffer._force_ms_cpu = orig
    check("choose() survives a failing force-RMS Context (force_rel NaN)", ok)


# ----------------------------------------------------------------------------------------------- FastLMI classifier
def cons_system(masses, cons):
    s = mm.System()
    for m in masses:
        s.addParticle(m)
    for a, b, d in cons:
        s.addConstraint(a, b, d)
    return s


def case_fastlmi_classes():
    L = acc._constraint_leftovers
    water = cons_system([16, 1, 1], [(0, 1, .0957), (0, 2, .0957), (1, 2, .1514)])
    methyl = cons_system([12, 1, 1, 1], [(0, 1, .109), (0, 2, .109), (0, 3, .109)])
    check("SETTLE water, 3-outer star: no leftovers", L(water) == 0 and L(methyl) == 0)
    two_water = cons_system([16, 1, 1, 16, 1, 1], [(0, 1, .0957), (0, 2, .0957), (1, 2, .1514), (3, 4, .0957), (3, 5, .0957), (4, 5, .1514)])
    check("two waters: none", L(two_water) == 0)
    chain = cons_system([12, 12, 1, 1], [(0, 1, .15), (0, 2, .109), (1, 3, .109)])   # outer atoms with their own constraints
    check("coupled chain (needs CCMA): leftovers", L(chain) > 0, f"{L(chain)}")
    four = cons_system([12, 1, 1, 1, 1], [(0, 1, .109), (0, 2, .109), (0, 3, .109), (0, 4, .109)])
    check("4-outer star: leftovers", L(four) > 0)
    mix = cons_system([12, 1, 16], [(0, 1, .109), (0, 2, .12)])
    check("star with outer atoms of different mass and length: leftovers", L(mix) > 0)
    massless = cons_system([0, 0, 1], [(0, 1, .1)])
    check("constraint between massless atoms ignored", L(massless) == 0)
    # accelerate keeps OpenMM's integrator
    s, pos = fluid(n=27)
    for a, b, d in ((6, 7, .15), (7, 8, .15), (8, 9, .15)):   # a bonded chain of constraints
        s.addConstraint(a, b, d)
    integ = mm.LangevinMiddleIntegrator(300, 1, 0.004)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s2, new = acc.accelerate(s, integ, positions=pos, list_tolerance="strict")
    try:
        import fastlmi  # noqa: F401
        have = True
    except ImportError:
        have = False
    check("coupled constraints: OpenMM's integrator kept, PerformanceWarning",
          (not have) or (new is integ and any("CCMA" in str(x.message) for x in w)))


# ------------------------------------------------------------------------------------------------------- rigid water
def triangles(d, switch=None, cutoff=0.8, fold=False, n=27, L=2.6):
    """n rigid 3-atom triangles (side d, each atom with LJ and charge, exceptions on the three pairs)."""
    s = mm.System()
    s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(cutoff); nb.setUseDispersionCorrection(False)
    if switch is not None:
        nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(switch)
    pos = []
    centres = grid(3, L / 3.2, 0.03)[:n]
    bond = None
    if fold:
        bond = mm.CustomBondForce("4*eps*((sig/r)^12-(sig/r)^6)")
        bond.addPerBondParameter("sig"); bond.addPerBondParameter("eps")
    for t, c in enumerate(centres):
        base = 3 * t
        for k, (sg, q) in enumerate(((0.2, 0.4), (0.2, -0.2), (0.2, -0.2))):
            s.addParticle(10.0)
            nb.addParticle(q, sg, 0.5)
        h = d / 2
        pos += [c + [0, 0, 0], c + [d, 0, 0], c + [d / 2, d * 0.8660254, 0]]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            s.addConstraint(base + a, base + b, d)
            qa, qb = nb.getParticleParameters(base + a)[0], nb.getParticleParameters(base + b)[0]
            nb.addException(base + a, base + b, qa * qb, 0.2, 0.0)
        if fold:
            bond.addBond(base, base + 1, [0.2, 0.3])
    s.addForce(nb)
    if fold:
        s.addForce(bond)
    return s, np.array(pos)


def case_rigid_water():
    for name, kw in (("switched triangle", dict(d=0.12, switch=0.05)), ("capped triangle", dict(d=0.06, switch=None)),
                     ("plain triangle", dict(d=0.12, switch=None))):
        s, pos = triangles(**kw)
        e = []
        for skip in (False, True):
            s2 = mm.XmlSerializer.deserialize(xml(s))
            acc.accelerate(s2, skip_rigid_water=skip, list_tolerance="strict")
            e.append(energy(s2, pos))
        # the two differ by the mesh's interpolation error of the pair's reciprocal part (~1e-3 kJ/mol here); the constant
        # being wrong by the switch (or the cap) would be hundreds
        check(f"skip_rigid_water energy agrees: {name}", abs(e[0] - e[1]) < TOL["skip_rigid_water"]["energy"], f"{e[0]:.8g} vs {e[1]:.8g}")
    # a folded 1-4 term on a rigid exception: used to be a KeyError
    s, pos = triangles(d=0.12, fold=True)
    e = []
    for skip in (False, True):
        s2 = mm.XmlSerializer.deserialize(xml(s))
        try:
            acc.accelerate(s2, skip_rigid_water=skip, list_tolerance="strict")
            e.append(energy(s2, pos))
        except Exception as ex:
            e.append(float("nan")); print("   ", type(ex).__name__, ex)
    check("skip_rigid_water with folded 1-4 bond forces", abs(e[0] - e[1]) < TOL["skip_rigid_water_fold14"]["energy"], f"{e}")
    # distance not below the cutoff: refused
    s, pos = triangles(d=0.85, n=8)
    before = xml(s)
    try:
        acc.accelerate(s, skip_rigid_water=True, list_tolerance="strict")
        raised = False
    except UnsupportedSystem:
        raised = True
    check("skip_rigid_water refused when a distance reaches the cutoff; System unchanged", raised and xml(s) == before)
    # the constant energy joins no atoms
    s, pos = triangles(d=0.12, n=8)
    ctx = mm.Context(s, mm.VerletIntegrator(1e-3), REF)
    mols = sorted(map(sorted, ctx.getMolecules()))
    s2 = mm.XmlSerializer.deserialize(xml(s))
    acc.accelerate(s2, skip_rigid_water=True, list_tolerance="strict")
    mols2 = sorted(map(sorted, mm.Context(s2, mm.VerletIntegrator(1e-3), REF).getMolecules()))
    check("skip_rigid_water: molecules unchanged", mols == mols2 and len(mols) == 8, f"{len(mols)} vs {len(mols2)}")


# ------------------------------------------------------------------------------------------------------- molecules
def case_molecules():
    # two fragments (0-1 and 2-3) whose only link is a 12-6 CustomBondForce on the exception (1, 2)
    s, pos = fluid(n=12)
    s.removeForce(1)   # the harmonic bonds
    hb = mm.HarmonicBondForce(); hb.addBond(0, 1, 0.15, 1000.0); hb.addBond(2, 3, 0.15, 1000.0)
    s.addForce(hb)
    nb = s.getForce(0)
    nb.addException(1, 2, -0.09, 0.3, 0.0)
    cb = mm.CustomBondForce("4*eps*((sig/r)^12-(sig/r)^6)")
    cb.addPerBondParameter("sig"); cb.addPerBondParameter("eps"); cb.addBond(1, 2, [0.3, 0.2])
    s.addForce(cb)
    # the 1-2 / 3-4 exceptions are also bonds, but (1,2) links the fragments only through cb
    mols = sorted(map(sorted, mm.Context(s, mm.VerletIntegrator(1e-3), REF).getMolecules()))
    folded_forces = {}
    for fold in (True, False):
        s2 = mm.XmlSerializer.deserialize(xml(s))
        acc.accelerate(s2, fold_14=fold, list_tolerance="strict")
        folded_forces[fold] = (sum(isinstance(f, mm.CustomBondForce) for f in s2.getForces()),
                               sorted(map(sorted, mm.Context(s2, mm.VerletIntegrator(1e-3), REF).getMolecules())),
                               energy(s2, pos))
    check("fold_14 that would disconnect fragments is not done (bond force stays, molecules unchanged)",
          folded_forces[True][0] == 1 and folded_forces[True][1] == mols and folded_forces[False][1] == mols,
          f"{folded_forces[True][0]} bond forces left, {len(mols)} molecules")
    check("... and the energy is the same as without folding", abs(folded_forces[True][2] - folded_forces[False][2]) < TOL["fold14_energy"]["relative"] * max(1, abs(folded_forces[True][2])))
    # when the fold is harmless (the pair is also bonded), it is done
    s, pos = fluid(n=12)
    cb = mm.CustomBondForce("4*eps*((sig/r)^12-(sig/r)^6)")
    cb.addPerBondParameter("sig"); cb.addPerBondParameter("eps"); cb.addBond(0, 1, [0.3, 0.2])
    s.addForce(cb)
    s2 = mm.XmlSerializer.deserialize(xml(s))
    acc.accelerate(s2, list_tolerance="strict")
    check("harmless fold_14 still folds", not any(isinstance(f, mm.CustomBondForce) for f in s2.getForces()))


# ------------------------------------------------------------------------------------------------------------ misc
def case_misc():
    # N07: measure_displacement takes exactly `steps` steps
    s, pos = fluid(n=8)
    ctx = mm.Context(s, mm.VerletIntegrator(1e-4), REF)
    ctx.setPositions(pos)
    out = listbuffer.measure_displacement(ctx, steps=6, every=2)
    check("measure_displacement: steps taken = steps", ctx.getStepCount() == 6 and sorted(out) == [2, 4, 6], f"{ctx.getStepCount()}")

    # N18: the module docstring unpacks the 3-tuple
    check("listbuffer docstring example unpacks (env, est, passing)", "env, est, passing = listbuffer.choose" in listbuffer.__doc__)

    # B68: cache validation and atomic write
    good = dict(skin=0.2, rebuild_every=20, prune_buffer=0.05, prune_every=5)
    bad = [{}, dict(good, skin="x"), dict(good, skin=float("nan")), dict(good, prune_buffer=0.3), dict(good, prune_every=30),
           dict(good, rebuild_every=2.5), dict(good, prune_every=0), dict(good, skin=None), [1, 2]]
    check("cache validation", acc._valid_choice(good) == good and all(acc._valid_choice(b) is None for b in bad))
    with tempfile.TemporaryDirectory() as d:
        os.environ["VROOMMNB_LIST_CACHE_DIR"] = d
        os.environ.pop("VROOMMNB_LIST_CACHE", None)
        s, pos = fluid()
        integ = mm.LangevinMiddleIntegrator(300, 1, 0.004)
        orig = listbuffer.choose
        listbuffer.choose = lambda *a, **k: orig(*a, **dict(k, skins=(0.3,), rebuild_every=(10,), prune_buffers=(0.1,), prune_every=(4,), tolerance=1.0))
        try:
            r1 = acc._choose_lists(s, integ, None, pos, 0.005, True, 10.0)
            files = sorted(os.listdir(d))
            r2 = acc._choose_lists(s, integ, None, pos, 0.005, True, 10.0)
            check("cache written once, no temp files left, read back",
                  len(files) == 1 and files[0].endswith(".json") and r2["estimate"] is None and r2["skin"] == r1["skin"], f"{files}")
            path = os.path.join(d, files[0])
            with open(path, "w") as fh:
                json.dump(dict(skin=0.1, rebuild_every=20, prune_buffer=0.3, prune_every=5), fh)   # invalid: buffer > skin
            r3 = acc._choose_lists(s, integ, None, pos, 0.005, True, 10.0)
            check("an invalid cache file is ignored and replaced", r3["estimate"] is not None and acc._valid_choice(json.load(open(path))) is not None)
        finally:
            listbuffer.choose = orig
            os.environ.pop("VROOMMNB_LIST_CACHE_DIR", None)

    # B59: accelerate_simulation refuses a non-CUDA Simulation up front
    top = app.Topology()
    ch = top.addChain(); res = top.addResidue("X", ch)
    s, pos = fluid(n=8)
    for i in range(8):
        top.addAtom(f"A{i}", app.Element.getBySymbol("C"), res)
    sim = app.Simulation(top, s, mm.LangevinMiddleIntegrator(300, 1, 0.004), REF)
    sim.context.setPositions(pos)
    try:
        acc.accelerate_simulation(sim)
        raised = False
    except UnsupportedSystem as e:
        raised = "CUDA" in str(e)
    check("accelerate_simulation refuses a Reference Simulation", raised)


def case_audit2():
    """Direct converter guards (B06, B17, B33), the custom-LJ switch (B66), NaN-safe list choice (B65), cache geometry (B30)."""
    from vroommnb import convert
    # B06 / B17: the public convert_* refuse what accelerate()/check() refuse, leaving the System unchanged
    for label, mutate in (("direct space disabled (B06)", lambda nb: nb.setIncludeDirectSpace(False)),
                          ("separate reciprocal force group (B17)", lambda nb: (nb.setForceGroup(0), nb.setReciprocalSpaceForceGroup(3)))):
        for fname, fn in (("convert_system", lambda s: convert.convert_system(s, 3.0)),
                          ("convert_charmm_prolate", lambda s: convert.convert_charmm_prolate(s))):
            s, _ = fluid()
            s.getForce(0).setUseDispersionCorrection(True)
            mutate(s.getForce(0))
            before = xml(s)
            try:
                fn(s)
                raised = False
            except UnsupportedSystem:
                raised = True
            check(f"{fname} refuses {label}, System unchanged", raised and xml(s) == before, f"raised {raised}")
    # B33: a refusal late in the conversion (sigma offset) must not leave the dispersion correction switched off
    for fname, fn in (("convert_system", lambda s: convert.convert_system(s, 3.0)),
                      ("convert_charmm_prolate", lambda s: convert.convert_charmm_prolate(s))):
        s, _ = fluid()
        nb = s.getForce(0)
        nb.setUseDispersionCorrection(True)
        nb.addGlobalParameter("lam", 0.5)
        nb.addParticleParameterOffset("lam", 0, 0.0, 0.1, 0.0)
        before = xml(s)
        try:
            fn(s)
            raised = False
        except UnsupportedSystem:
            raised = True
        check(f"{fname}: a late refusal leaves the System unchanged (B33)", raised and xml(s) == before and nb.getUseDispersionCorrection(),
              f"raised {raised}, dispersion {nb.getUseDispersionCorrection()}")

    # B66: a custom main LJ force with switching distance 0 is refused by check()/accelerate(), not by the plugin constructor
    s, _ = fluid()
    cn = custom_lj(s, "0.01/r^6")
    cn.setUseSwitchingFunction(True); cn.setSwitchingDistance(0.0)
    rep = acc.check(s)
    try:
        acc.accelerate(s)
        err = None
    except UnsupportedSystem:
        err = "UnsupportedSystem"
    except Exception as e:   # the plugin constructor's OpenMMException, without the check
        err = type(e).__name__
    check("custom LJ force with switching distance 0: check() refuses, accelerate raises UnsupportedSystem (B66)",
          not rep.ok and err == "UnsupportedSystem", f"check.ok {rep.ok}, accelerate raised {err}")

    # B65: NaN drift never passes the tolerance; missing measured lags are a ValueError
    s, pos = fluid()
    orig = listbuffer._one_list
    nan = float("nan")
    listbuffer._one_list = lambda *a, **k: listbuffer.ListError(nan, nan, nan, nan)
    try:
        try:
            listbuffer.choose(s, pos, 300.0, 0.004)
            raised = False
        except ValueError:
            raised = True
    finally:
        listbuffer._one_list = orig
    check("listbuffer.choose: NaN drift passes no setting (B65)", raised)
    try:
        listbuffer.choose(s, pos, 300.0, 0.004, displacement={1: np.ones(len(pos))})
        raised = False
    except ValueError as e:
        raised = "lag" in str(e)
    except KeyError:
        raised = False
    check("listbuffer.choose: missing displacement lag is a ValueError (B65)", raised)

    # B30: the constraint-group geometry is part of the pair-list cache key
    s, pos = fluid()
    s.addConstraint(0, 1, 0.15); s.addConstraint(2, 3, 0.15)
    pos2 = [mm.Vec3(*p) for p in pos]
    pos2[1] = mm.Vec3(pos2[1][0] + 0.05, pos2[1][1], pos2[1][2])
    check("geometry_digest differs for different constraint geometry (B30)",
          listbuffer.geometry_digest(s, pos) != listbuffer.geometry_digest(s, pos2)
          and listbuffer.geometry_digest(s, pos) == listbuffer.geometry_digest(s, pos))
    x = xml(s)
    check("cache key carries the geometry digest and the model version (B30)",
          acc._list_cache_path(x, 300.0, 0.004, 0.005, None, 10.0, 0, None, "a") != acc._list_cache_path(x, 300.0, 0.004, 0.005, None, 10.0, 0, None, "b")
          and acc.LIST_MODEL_VERSION >= 6)
    with tempfile.TemporaryDirectory() as d:
        os.environ["VROOMMNB_LIST_CACHE_DIR"] = d
        os.environ.pop("VROOMMNB_LIST_CACHE", None)
        integ = mm.LangevinMiddleIntegrator(300, 1, 0.004)
        orig = listbuffer.choose
        listbuffer.choose = lambda *a, **k: orig(*a, **dict(k, skins=(0.3,), rebuild_every=(10,), prune_buffers=(0.1,), prune_every=(4,), tolerance=1.0))
        try:
            acc._choose_lists(s, integ, None, pos, 0.005, True, 10.0)
            acc._choose_lists(s, integ, None, pos2, 0.005, True, 10.0)
            n = len(os.listdir(d))
        finally:
            listbuffer.choose = orig
            os.environ.pop("VROOMMNB_LIST_CACHE_DIR", None)
    check("different constraint geometry: separate cache files (B30)", n == 2, f"{n} files")


def case_cuda():
    if not HAVE_CUDA:
        print("SKIP  CUDA cases (no CUDA platform)")
        return
    cuda = mm.Platform.getPlatformByName("CUDA")
    s, pos = fluid()
    force, s2 = converted_force(s)
    for env, label in ((dict(VROOMMNB_SKIN="0.05"), "skin below the prune buffer"),
                       (dict(VROOMMNB_PRUNE_SKIN="0.5"), "prune buffer above the skin"),
                       (dict(VROOMMNB_PRUNE_EVERY="50"), "prune interval above the rebuild interval"),
                       (dict(VROOMMNB_SKIN="abc"), "non-numeric skin")):
        os.environ.update(env)
        try:
            mm.Context(s2, mm.VerletIntegrator(1e-3), cuda, {"Precision": "mixed"})
            raised = False
        except Exception as e:
            raised = "pair lists need" in str(e)
        finally:
            for k in env:
                os.environ.pop(k, None)
        check(f"kernel validates the VROOMMNB_* override: {label}", raised)
    for var, val in (("VROOMMNB_TILE_CAP", "0"), ("VROOMMNB_TILE_CAP", "nan"), ("VROOMMNB_TILE_CAP", "-1"),
                     ("VROOMMNB_JUMP_FRAC", "0"), ("VROOMMNB_JUMP_FRAC", "nan"), ("VROOMMNB_JUMP_FRAC", "-0.5")):
        os.environ[var] = val
        try:
            mm.Context(s2, mm.VerletIntegrator(1e-3), cuda, {"Precision": "mixed"})
            raised = False
        except Exception as e:
            raised = var in str(e)
        finally:
            os.environ.pop(var, None)
        check(f"kernel validates {var}={val} (N08)", raised)
    os.environ.update(VROOMMNB_SKIN="0.25", VROOMMNB_PRUNE_SKIN="0.1")
    try:
        mm.Context(s2, mm.VerletIntegrator(1e-3), cuda, {"Precision": "mixed"})
        ok = True
    except Exception as e:
        ok = False
    finally:
        os.environ.pop("VROOMMNB_SKIN"); os.environ.pop("VROOMMNB_PRUNE_SKIN")
    check("valid overrides accepted", ok)
    # B59: double precision -> mixed with a warning
    top = app.Topology(); res = top.addResidue("X", top.addChain())
    s, pos = fluid(n=8)
    for i in range(8):
        top.addAtom(f"A{i}", app.Element.getBySymbol("C"), res)
    try:
        sim = app.Simulation(top, s, mm.LangevinMiddleIntegrator(300, 1, 0.004), cuda, {"Precision": "double"})
    except Exception:
        print("SKIP  double precision unavailable"); return
    sim.context.setPositions(pos)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        new = acc.accelerate_simulation(sim, list_tolerance="strict")
    check("accelerate_simulation: double -> mixed with a warning",
          new.context.getPlatform().getPropertyValue(new.context, "Precision") == "mixed" and any("double" in str(x.message) for x in w))


def uncharged(sp):
    """The System with all charges zeroed (the energies compared below are then the LJ ones; stock vs converted PME differ by ~1e-3)."""
    s, pos = sp
    nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
    for i in range(nb.getNumParticles()):
        _, sg, ep = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sg, ep)
    for k in range(nb.getNumExceptions()):
        i, j, _, sg, ep = nb.getExceptionParameters(k)
        nb.setExceptionParameters(k, i, j, 0.0, sg, ep)
    return s, pos


def case_dense_fit():
    """B04/B23: a custom LJ / 1-4 bond term that is 12-6 at the sampled radii but not between them stays in OpenMM; genuine
    12-6 spellings still fold."""
    lj = "4*epsilon*((sigma/r)^12-(sigma/r)^6)"
    comb = "; sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)"

    def n_custom(s):
        return sum(isinstance(f, mm.CustomNonbondedForce) for f in s.getForces())

    def stays(name, s, pos, why):
        rep = acc.check(s)
        s2 = mm.XmlSerializer.deserialize(xml(s))
        acc.accelerate(s2, list_tolerance="strict")
        a, b = energy(s, pos), energy(s2, pos)
        check(name, n_custom(s2) == 1 and why in str(rep) and abs(a - b) < TOL["dense_fit"]["energy_rel"] * max(1, abs(a)),
              f"custom forces left {n_custom(s2)}, reason reported {why in str(rep)}, energy {a:.8g} vs {b:.8g}")

    # a window between the sampled radii (0.6 and 0.7) and one centred between them: both refused
    for name, bump in (("window", "+ 10*step(r-0.62)*step(0.65-r)"), ("gaussian", "+ 10*exp(-((r-0.65)/0.004)^2)")):
        s, pos = uncharged(fluid())
        custom_lj(s, lj + bump + comb, ("sigma", "epsilon"))
        stays(f"custom LJ with a {name} between the sampled radii stays in OpenMM", s, pos, "between the sampled radii")
    # the window sits on a pair (distance 0.635): folding would drop 10 kJ/mol per bond
    s, pos = uncharged(fluid())
    custom_lj(s, lj + "+ 10*step(r-0.62)*step(0.65-r)" + comb, ("sigma", "epsilon"))
    from vroommnb import ljfit
    nb = [f for f in s.getForces() if isinstance(f, mm.CustomNonbondedForce)][0]
    try:
        ljfit.fit_custom_lj(nb); ok = False
    except ljfit.NotLJ:
        ok = True
    check("fit_custom_lj raises NotLJ for the window", ok)

    # 1-4 bonds: window inside 0.8 sigma .. 1 nm, on a pair that sits inside it (rigid triangle side 0.635)
    for name, bump in (("window", "+ 10*step(r-0.62)*step(0.65-r)"), ("gaussian", "+ 10*exp(-((r-0.635)/0.004)^2)")):
        s, pos = uncharged(triangles(d=0.635, fold=True, n=8))
        bond = [f for f in s.getForces() if isinstance(f, mm.CustomBondForce)][0]
        bond.setEnergyFunction("4*eps*((sig/r)^12-(sig/r)^6)" + bump)
        rep = acc.check(s)
        s2 = mm.XmlSerializer.deserialize(xml(s))
        try:
            acc.accelerate(s2, list_tolerance="strict"); ran = True
        except Exception as ex:
            ran = False; print("   ", type(ex).__name__, ex)
        left = sum(isinstance(f, mm.CustomBondForce) for f in s2.getForces())
        a = energy(s, pos); b = energy(s2, pos) if ran else float("nan")
        check(f"1-4 bond with a {name} between the sampled radii stays in OpenMM", ran and left == 1 and "between the sampled radii" in str(rep)
              and abs(a - b) < TOL["dense_fit"]["energy_rel"] * max(1, abs(a)), f"ran {ran}, bond forces left {left}, energy {a:.8g} vs {b:.8g}")

    # genuine 12-6 spellings still fold
    spellings = {
        "sigma/epsilon (LB)": (lj + comb, ("sigma", "epsilon")),
        "sr6 intermediate": ("4*epsilon*(sr6^2-sr6); sr6=(sigma/r)^6; sigma=sqrt(sigma1*sigma2); epsilon=sqrt(epsilon1*epsilon2)", ("sigma", "epsilon")),
        "Rmin form": ("sqrt(epsilon1*epsilon2)*((rm/r)^12-2*(rm/r)^6); rm=0.5*(sigma1+sigma2)*2^(1/6)", ("sigma", "epsilon")),
        "A/B form": ("4*epsilon*sigma^12/r^12 - 4*epsilon*sigma^6*r^-6; sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)", ("sigma", "epsilon")),
    }
    for name, (expr, params) in spellings.items():
        s, pos = uncharged(fluid())
        custom_lj(s, expr, params)
        s2 = mm.XmlSerializer.deserialize(xml(s))
        acc.accelerate(s2, list_tolerance="strict")
        a, b = energy(s, pos), energy(s2, pos)
        check(f"genuine 12-6 spelling folds: {name}", n_custom(s2) == 0 and abs(a - b) < TOL["dense_fit"]["energy_rel"] * max(1, abs(a)),
              f"custom forces left {n_custom(s2)}, energy {a:.8g} vs {b:.8g}")
    s, pos = uncharged(triangles(d=0.12, fold=True, n=8))
    s2 = mm.XmlSerializer.deserialize(xml(s))
    acc.accelerate(s2, list_tolerance="strict")
    check("genuine 12-6 1-4 bond still folds", not any(isinstance(f, mm.CustomBondForce) for f in s2.getForces()))


if __name__ == "__main__":
    for fn in (case_check_vs_convert, case_estimator_model, case_virtual_sites, case_fastlmi_classes, case_rigid_water,
               case_molecules, case_misc, case_audit2, case_dense_fit, case_cuda):
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
            check(fn.__name__ + " ran", False, repr(e))
    print(f"\n{checks - len(failures)}/{checks} passed" + (f"; FAILED: {failures}" if failures else ""))
    sys.exit(1 if failures else 0)
