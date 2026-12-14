"""accelerate() warnings (CPU only): a PerformanceWarning for each thing that costs speed, none for a plain System.

usage: python test_warnings.py
"""
import sys, warnings
import openmm as mm
from openmm import app, unit

import vroommnb
from vroommnb import PerformanceWarning

failed = []


def report(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def water_box():
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * unit.nanometer)
    return ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                           constraints=app.HBonds, rigidWater=True)


def run(system, integrator, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        vroommnb.accelerate(system, integrator, **kw)
    return [str(x.message) for x in w if issubclass(x.category, PerformanceWarning)]


lmi = lambda: mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
w = run(water_box(), lmi(), list_tolerance=None)
report(w == [], "TIP3P box + LangevinMiddleIntegrator, exact lists: no warning", str(w))
w = run(water_box(), lmi())
report(len(w) == 1 and "positions" in w[0], "default lists without positions: warned (falls back to exact lists)", str(w))
w = run(water_box(), None)
report(w == [], "integrator None: no warning", str(w))


def com_notes(system, frequency):
    for f in system.getForces():
        if isinstance(f, mm.CMMotionRemover):
            f.setFrequency(frequency)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, integ = vroommnb.accelerate(system, lmi(), list_tolerance=None)
    notes = [str(x.message) for x in w if not issubclass(x.category, PerformanceWarning) and "center-of-mass" in str(x.message)]
    return notes, integ.getComFrequency()


notes, freq = com_notes(water_box(), 1)   # createSystem's CMMotionRemover: every step
report(len(notes) == 1 and "every 100 steps" in notes[0] and "setComFrequency(1)" in notes[0] and freq == 100,
       "CMMotionRemover every step: removal every 100 steps, with a note saying so and how to keep it", f"{freq} {notes}")
notes, freq = com_notes(water_box(), 250)
report(notes == [] and freq == 250, "CMMotionRemover every 250 steps: kept, no note", f"{freq} {notes}")
w = run(water_box(), mm.VerletIntegrator(0.001))   # no LangevinMiddle: exact lists, no list warning
report(len(w) == 1 and "VerletIntegrator" in w[0], "VerletIntegrator: warned", str(w))
s = water_box()
cnb = mm.CustomNonbondedForce("1e-3*r"); cnb.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
cnb.setCutoffDistance(0.9)
for _ in range(s.getNumParticles()):
    cnb.addParticle([])
nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
for k in range(nb.getNumExceptions()):
    i, j, *_ = nb.getExceptionParameters(k); cnb.addExclusion(i, j)
cnb.setName("MyCustom")
s.addForce(cnb)
w = run(s, lmi(), list_tolerance=None)
report(len(w) == 1 and "MyCustom" in w[0] and "stays in OpenMM" in w[0], "CustomNonbondedForce left in OpenMM: warned", str(w))
# 70 LJ types: argon-like particles with 70 sigma values
s = mm.System(); L = 4.0
s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(1.0)
n = 12
for a in range(n):
    for b in range(n):
        for c in range(n):
            s.addParticle(40.0)
            nb.addParticle(0.0, 0.30 + 0.001 * ((a * n * n + b * n + c) % 70), 0.5)
s.addForce(nb)
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    w = run(s, lmi(), verbose=True, list_tolerance=None)
report(len(w) == 1 and "70 LJ types" in w[0], "70 LJ types: warned", str(w))
report("VroommNonbondedForce conversion: supported" in buf.getvalue(), "verbose=True prints check()'s report")

print("ALL PASS" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
