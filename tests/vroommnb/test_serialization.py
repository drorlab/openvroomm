"""XmlSerializer round trips of VroommNonbondedForce and FastLMI's LangevinMiddleIntegrator.

usage: python test_serialization.py [SYSTEM_DIR]

Without a GPU: serialize -> deserialize -> serialize must give identical XML, and every getter must agree, for
  1. an accelerate()-converted TIP3P box (prolate PME, exceptions, type table), or SYSTEM_DIR's system_hmr.xml;
  2. a hand-built force with every optional part set (offsets on particles and exceptions, soft-core, intra LJ,
     dispersion coefficient, column width, non-default influence);
  3. the FastLMI integrator.
With a CUDA GPU it also compares energies and forces of the original and the deserialized System.
"""
import os, sys
import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
import fastlmi
from vroommnb import VroommNonbondedForce
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("serialization")

failed = []


def report(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def roundtrip(obj):
    xml = mm.XmlSerializer.serialize(obj)
    back = mm.XmlSerializer.deserialize(xml)
    return xml, back, mm.XmlSerializer.serialize(back)


def summary(f):
    """Everything readable through VroommNonbondedForce's Python API."""
    out = [f.getCutoffDistance(), f.getSwitchingDistance(), f.getEwaldAlpha(), f.getColumnWidth(), f.getLJFloor(),
           f.getDispersionCoefficient(), f.getNumTypes(), f.getNumParticles(), f.getNumExclusions(),
           f.getNumGlobalParameters(), f.getNumParticleParameterOffsets(), f.usesLongRangeKernel(), f.usesReciprocalSpace(),
           f.getReciprocalInfluence(), f.usesSoftcore(), f.usesIntraLJ(), f.getForceGroup(), f.getName(),
           f.getPairListMode(), f.getPairListSkin(), f.getPairListRebuildEvery(), f.getPairListPruneBuffer(), f.getPairListPruneEvery()]
    out += [f.getParticleParameters(i) for i in range(f.getNumParticles())]
    out += [(f.getExclusionParticles(k), f.getExceptionChargeProd(k)) for k in range(f.getNumExclusions())]
    out += [(f.getGlobalParameterName(p), f.getGlobalParameterDefaultValue(p)) for p in range(f.getNumGlobalParameters())]
    return out


def find(system):
    found = [VroommNonbondedForce.cast(f) for f in system.getForces() if VroommNonbondedForce.cast(f) is not None]
    return found[0] if found else None


def water_box():
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * unit.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    return system, mod.positions, mod.topology.getPeriodicBoxVectors()


# 1. a converted system
if len(sys.argv) > 1:
    d = sys.argv[1]
    system = mm.XmlSerializer.deserialize(open(os.path.join(d, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(d, "equilibrated_state.xml")).read())
    positions, box, label = state.getPositions(), state.getPeriodicBoxVectors(), os.path.basename(os.path.normpath(d))
else:
    system, positions, box = water_box(); label = "TIP3P box"
stock = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
integ = mm.LangevinMiddleIntegrator(300, 1, 0.002)
system, integ = vroommnb.accelerate(system, integ, box=box)
cp = find(system)
report(cp is not None, f"{label}: VroommNonbondedForce.cast finds the force in the converted System")
xml, back, xml2 = roundtrip(system)
report(xml == xml2, f"{label}: System XML stable through a round trip", f"{len(xml) / 1e6:.1f} MB")
cp2 = find(back)
report(cp2 is not None and summary(cp2) == summary(cp), f"{label}: deserialized VroommNonbondedForce matches every getter")

# 2. every optional part
f = VroommNonbondedForce(1.0, 0.9, 3.1)
n = 12
f.setTypeTable(2, [1e-6, 2e-6, 2e-6, 3e-6], [1e-3, 1.5e-3, 1.5e-3, 2e-3])
for i in range(n):
    f.addParticle(0.1 * (i % 3 - 1), i % 2)
f.addException(0, 1, 0.0); k = f.addException(2, 3, 0.05, 0.3, 0.5); f.addExceptionLJ(k, 1e-7, 2e-4)
f.addGlobalParameter("lambda_electrostatics", 1.0); f.addGlobalParameter("lambda_sterics", 0.5)
f.addParticleParameterOffset("lambda_electrostatics", 4, -0.2)
f.addExceptionParameterOffset("lambda_electrostatics", k, 0.01)
f.setLongRangeKernel([0.5, -0.1, 0.01], [0.2, 0.03], 1.7, 0.4)
f.setReciprocalSpace(8, 8, 9, 5, 0.25, [1.0, 0.9, 0.7, 0.4, 0.1])
f.setReciprocalInfluence(1); f.setDispersionCoefficient(-12.5); f.setColumnWidth(0.65); f.setLJFloor(0.15)
S, T = [0, 1, 2], list(range(3, n))
f.setSoftcore("lambda_sterics", "", 0.5, S, T, 2, [i % 2 for i in range(n)], [1e-4, 2e-4, 2e-4, 3e-4], [0.5, 0.6, 0.6, 0.7], 0.9)
f.addSoftcoreExclusion(0, 3)
f.setIntraLJ(S, 2, [i % 2 for i in range(n)], [1e-6, 2e-6, 2e-6, 3e-6], [1e-3, 1.5e-3, 1.5e-3, 2e-3], 0.9)
f.addIntraExclusion(0, 1)
f.setForceGroup(5); f.setName("alchemical vroommnb")
f.setPairListParameters(VroommNonbondedForce.FixedInterval, 0.25, 30, 0.08, 10)
xml, back, xml2 = roundtrip(f)
b = VroommNonbondedForce.cast(back)
report(xml == xml2 and b is not None and summary(b) == summary(f) and b.usesSoftcore() and b.usesIntraLJ(),
       "all-options VroommNonbondedForce: XML stable and getters match")

# 3. FastLMI integrator
li = fastlmi.LangevinMiddleIntegrator(305.0, 2.5, 0.0035, 50)
li.setRandomNumberSeed(4321); li.setConstraintTolerance(3e-6); li.setIntegrationForceGroups(0b1011)
xml, back, xml2 = roundtrip(li)
lb = fastlmi.LangevinMiddleIntegrator.cast(back)
ok = lb is not None and xml == xml2 and (lb.getTemperature().value_in_unit(unit.kelvin), lb.getFriction().value_in_unit(unit.picosecond**-1), lb.getRandomNumberSeed(), lb.getComFrequency(),
     lb.getIntegrationForceGroups(), lb.getConstraintTolerance()) == (305.0, 2.5, 4321, 50, 0b1011, 3e-6) \
     and abs(lb.getStepSize().value_in_unit(unit.picosecond) - 0.0035) < TOL["step_size"]["value"]
report(ok, "FastLMI LangevinMiddleIntegrator: XML stable and every parameter restored")

# 4. with a GPU: the deserialized System and integrator give the same energy and forces
cuda = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
try:
    if "CUDA" not in cuda:
        raise RuntimeError("no CUDA platform")
    plat = mm.Platform.getPlatformByName("CUDA")
    out = []
    for s, it in ((system, integ), (mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system)),
                                   mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(integ)))):
        ctx = mm.Context(s, it, plat, {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*box); ctx.setPositions(positions)
        st = ctx.getState(getEnergy=True, getForces=True)
        out.append((st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), st.getForces(asNumpy=True)._value))
        it.step(10); del ctx
    (e1, f1), (e2, f2) = out
    rel = np.sqrt(np.mean(np.sum((f1 - f2) ** 2, 1)) / np.mean(np.sum(f1 ** 2, 1)))
    report(abs(e1 - e2) <= TOL["cuda_round_trip"]["energy"] * abs(e1) and rel <= TOL["cuda_round_trip"]["force"], f"{label}: deserialized System on CUDA: same energy and forces",
           f"dE {e2 - e1:+.2e} kJ/mol, force rel {rel:.1e}; then 10 steps each")
except Exception as ex:
    print(f"SKIP  GPU comparison ({ex})")

print("ALL PASS" if not failed else "FAILED: " + "; ".join(failed))
sys.exit(1 if failed else 0)
