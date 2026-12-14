"""What openmmtools / OpenFE need from an accelerated System, without workarounds.

usage: python test_openmmtools_compat.py [SYSTEM_DIR]

Without a GPU (Reference platform for the Contexts):
  1. System.getForce returns the VroommNonbondedForce as a VroommNonbondedForce (not a bare openmm.Force), also after XmlSerializer;
  2. setGlobalParameterDefaultValue: a new Context starts from the new default, the default survives serialization, and
     a Context refuses mismatched defaults between forces as OpenMM does (the openmmtools failure mode);
  3. FastLMI's integrator: getTemperature / getFriction return Quantities; copy.copy / copy.deepcopy give a working,
     independent FastLMI integrator that outlives the original.
With openmmtools installed: its ContextCache (deep-copies the integrator) and GlobalParameterState lambda setting on
the accelerated System. With a CUDA GPU (SYSTEM_DIR's system_hmr.xml + equilibrated_state.xml, or a TIP3P box): after
dynamics with tile lists built, changing a charge-offset lambda in the running Context gives the energy and forces of a
fresh Context at that lambda (the change does not rebuild the lists), in the guaranteed and fixed-interval modes.
"""
import copy, gc, os, sys
import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
import fastlmi
from vroommnb import VroommNonbondedForce
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("openmmtools")

failed = []


def cuda_available():
    """The CUDA platform is registered and a Context can be created (a driver without a device registers it too)."""
    try:
        s = mm.System(); s.addParticle(1.0)
        mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
        return True
    except Exception:
        return False


HAVE_CUDA = cuda_available()


def report(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def water_box(size=3.2):
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(size, size, size) * unit.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    return system, mod.positions


def vroommnb_index(system):
    return [i for i in range(system.getNumForces()) if isinstance(system.getForce(i), VroommNonbondedForce)]


def add_charge_lambda(system, name="lambda_electrostatics", default=1.0, atoms=range(0, 30, 3)):
    """A NonbondedForce-style charge offset on VroommNonbondedForce: the oxygens of the first waters lose 10% of their charge
    as lambda goes 1 -> 0 (the hydrogens keep theirs, so the box is no longer neutral: the background term changes too)."""
    f = system.getForce(vroommnb_index(system)[0])
    f.addGlobalParameter(name, default)
    for i in atoms:
        q, _ = f.getParticleParameters(i)
        f.setParticleParameters(i, 0.9 * q, f.getParticleParameters(i)[1])
        f.addParticleParameterOffset(name, i, 0.1 * q)
    return f


# 1. downcast
system, pos = water_box()
system, _ = vroommnb.accelerate(system, None)
idx = vroommnb_index(system)
report(len(idx) == 1 and type(system.getForce(idx[0])) is VroommNonbondedForce,
       "System.getForce returns a VroommNonbondedForce", f"types {[type(f).__name__ for f in system.getForces()]}")
back = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
report(any(type(f) is VroommNonbondedForce for f in back.getForces()), "also after XmlSerializer round trip")
other = [type(f) for f in system.getForces() if not isinstance(f, VroommNonbondedForce)]
report(all(t is not mm.Force for t in other), "other forces keep their own types", str([t.__name__ for t in other]))

# 2. global parameter defaults
f = add_charge_lambda(system, default=1.0)
f.setGlobalParameterDefaultValue(0, 0.25)
ref = mm.Platform.getPlatformByName("Reference")
ctx = mm.Context(system, mm.VerletIntegrator(0.001), ref)
report(abs(ctx.getParameter("lambda_electrostatics") - 0.25) < TOL["lambda_value"]["value"], "new Context starts from the new default",
       f"{ctx.getParameter('lambda_electrostatics')}")
del ctx
back = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
b = back.getForce(vroommnb_index(back)[0])
report(b.getGlobalParameterDefaultValue(0) == 0.25, "the default survives XmlSerializer")
try:
    f.setGlobalParameterDefaultValue(5, 1.0)
    report(False, "out-of-range index raises")
except Exception:
    report(True, "out-of-range index raises")
# openmmtools sets the same default on every force that has the parameter; mismatched defaults are an error in OpenMM
ext = mm.CustomExternalForce("0*lambda_electrostatics*x")
ext.addGlobalParameter("lambda_electrostatics", 0.6)
system.addForce(ext)
try:
    mm.Context(system, mm.VerletIntegrator(0.001), ref)
    report(False, "mismatched defaults are refused")
except Exception as e:
    report("default" in str(e), "mismatched defaults are refused", str(e)[:80])
for force in system.getForces():   # what openmmtools' GlobalParameterState does
    if hasattr(force, "getNumGlobalParameters"):
        for k in range(force.getNumGlobalParameters()):
            if force.getGlobalParameterName(k) == "lambda_electrostatics":
                force.setGlobalParameterDefaultValue(k, 0.6)
ctx = mm.Context(system, mm.VerletIntegrator(0.001), ref)
report(abs(ctx.getParameter("lambda_electrostatics") - 0.6) < TOL["lambda_value"]["value"], "defaults set by walking getForces: Context created")
del ctx
system.removeForce(system.getNumForces() - 1)

# 3. FastLMI: units and copies
li = fastlmi.LangevinMiddleIntegrator(305 * unit.kelvin, 2.5 / unit.picosecond, 4 * unit.femtosecond, 50, seed=11)
li.setConstraintTolerance(1e-6)
T, g = li.getTemperature(), li.getFriction()
report(unit.is_quantity(T) and unit.is_quantity(g) and T == 305 * unit.kelvin and g == 2.5 / unit.picosecond,
       "getTemperature / getFriction return Quantities", f"{T}, {g}")
stock = mm.LangevinMiddleIntegrator(305 * unit.kelvin, 2.5 / unit.picosecond, 4 * unit.femtosecond)
report(stock.getTemperature() == T and stock.getFriction() == g, "and compare equal to openmm.LangevinMiddleIntegrator's")
li.setTemperature(310 * unit.kelvin); li.setFriction(1.0)
report(li.getTemperature() == 310 * unit.kelvin and li.getFriction() == 1.0 / unit.picosecond, "setters take Quantities or floats")
for how, fn in (("copy.copy", copy.copy), ("copy.deepcopy", copy.deepcopy)):
    c = fn(li)
    ok = (isinstance(c, type(li)) and c.getTemperature() == 310 * unit.kelvin and c.getFriction() == 1.0 / unit.picosecond
          and c.getComFrequency() == 50 and c.getRandomNumberSeed() == 11 and c.getConstraintTolerance() == 1e-6
          and abs(c.getStepSize().value_in_unit(unit.femtosecond) - 4) < TOL["step_size"]["value"])
    c.setTemperature(290 * unit.kelvin)
    ok = ok and li.getTemperature() == 310 * unit.kelvin
    report(ok, f"{how}: a FastLMI integrator with every parameter, independent of the original")
c = copy.deepcopy(li)
del li
gc.collect()
report(c.getTemperature() == 310 * unit.kelvin and fastlmi.LangevinMiddleIntegrator.cast(c) is not None,
       "the copy outlives the original")

# openmmtools, if installed
try:
    from openmmtools import cache, states
except ImportError:
    print("SKIP  openmmtools not installed")
else:
    have_cuda = HAVE_CUDA
    s2, pos2 = water_box()
    s2.addForce(mm.MonteCarloBarostat(1 * unit.bar, 300 * unit.kelvin))
    s2, _ = vroommnb.accelerate(s2, None)
    add_charge_lambda(s2, default=1.0)

    class _Lambda(states.GlobalParameterState):
        lambda_electrostatics = states.GlobalParameterState.GlobalParameter("lambda_electrostatics", standard_value=1.0)
    try:
        ls = _Lambda.from_system(s2)
        ts = states.CompoundThermodynamicState(states.ThermodynamicState(s2, 300 * unit.kelvin, 1 * unit.bar), [ls])
        ts.lambda_electrostatics = 0.3
        integ = (fastlmi.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 4 * unit.femtosecond) if have_cuda
                 else mm.VerletIntegrator(0.001))   # FastLMI runs on CUDA only
        cc = cache.ContextCache(platform=mm.Platform.getPlatformByName("CUDA" if have_cuda else "Reference"))
        ctx, integ2 = cc.get_context(ts, integ)
        ok = abs(ctx.getParameter("lambda_electrostatics") - 0.3) < TOL["lambda_value"]["value"] and (not have_cuda or fastlmi.LangevinMiddleIntegrator.cast(integ2) is not None)
        if have_cuda:
            ctx.setPositions(pos2); mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200); integ2.step(20)
        report(ok, "openmmtools: GlobalParameterState + ContextCache on the accelerated System with FastLMI",
               f"lambda {ctx.getParameter('lambda_electrostatics')}, integrator {type(integ2).__name__}")
        ts.lambda_electrostatics = 0.8
        ts.apply_to_context(ctx)
        report(abs(ctx.getParameter("lambda_electrostatics") - 0.8) < TOL["lambda_value"]["value"], "openmmtools: apply_to_context changes lambda")
    except Exception as e:
        report(False, "openmmtools: GlobalParameterState + ContextCache", repr(e)[:300])

# 4. CUDA: changing a charge lambda in a running Context
if not HAVE_CUDA:
    print("SKIP  CUDA lambda change: no CUDA")
else:
    cuda = mm.Platform.getPlatformByName("CUDA")
    if len(sys.argv) > 1:
        d = sys.argv[1]
        stock = mm.XmlSerializer.deserialize(open(os.path.join(d, "system_hmr.xml")).read())
        st = mm.XmlSerializer.deserialize(open(os.path.join(d, "equilibrated_state.xml")).read())
        box, pos0 = st.getPeriodicBoxVectors(), st.getPositions(asNumpy=True)
        label = os.path.basename(os.path.normpath(d))
    else:
        stock, pos0 = water_box(4.0)
        box, label = stock.getDefaultPeriodicBoxVectors(), "TIP3P box"
    for mode, lt in (("guaranteed", None), ("fixed-interval", "fixed")):
        s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(stock))
        for i in reversed(range(s.getNumForces())):
            if isinstance(s.getForce(i), (mm.MonteCarloBarostat, mm.CMMotionRemover)):
                s.removeForce(i)
        s, _ = vroommnb.accelerate(s, None, box=box)
        f = add_charge_lambda(s, default=1.0, atoms=range(0, 300, 3))
        f.setPairListParameters(VroommNonbondedForce.Guaranteed if lt is None else VroommNonbondedForce.FixedInterval, 0.3, 20, 0.1, 5)
        integ = fastlmi.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
        c = mm.Context(s, integ, cuda, {"Precision": "mixed"})
        c.setPeriodicBoxVectors(*box); c.setPositions(pos0)
        if len(sys.argv) <= 1:
            mm.LocalEnergyMinimizer.minimize(c, 10.0, 300)
        c.setVelocitiesToTemperature(300 * unit.kelvin)
        worst = (0.0, 0.0)
        for k, lam in enumerate((0.0, 0.5, 1.0, 0.25)):
            integ.step(13)   # mid-interval for the fixed lists
            c.setParameter("lambda_electrostatics", lam)
            integ.step(1)    # a stepped evaluation, as in HREX propagation: the lists are not rebuilt by this
            sa = c.getState(getEnergy=True, getForces=True, getPositions=True, enforcePeriodicBox=False)
            f2 = copy.deepcopy(s)
            for force in f2.getForces():
                if isinstance(force, VroommNonbondedForce):
                    force.setGlobalParameterDefaultValue(force.getNumGlobalParameters() - 1, lam)
            c2 = mm.Context(f2, mm.VerletIntegrator(0.001), cuda, {"Precision": "mixed"})
            c2.setPeriodicBoxVectors(*sa.getPeriodicBoxVectors()); c2.setPositions(sa.getPositions())
            sb = c2.getState(getEnergy=True, getForces=True)
            fa, fb = sa.getForces(asNumpy=True)._value, sb.getForces(asNumpy=True)._value
            rel = np.sqrt(np.mean((fa - fb) ** 2) / np.mean(fb ** 2))
            dE = (sa.getPotentialEnergy() - sb.getPotentialEnergy()).value_in_unit(unit.kilojoule_per_mole)
            worst = (max(worst[0], rel), max(worst[1], abs(dE)))
            del c2
        report(worst[0] < TOL["lambda_change"]["force"] and worst[1] < TOL["lambda_change"]["energy"], f"{label}, {mode} lists: lambda changed mid-run vs a fresh Context",
               f"worst force rel {worst[0]:.1e}, |dE| {worst[1]:.3f} kJ/mol over 4 changes")
        del c

print("ALL PASS" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
