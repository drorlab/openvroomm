"""Vacuum behaviour: accelerate() refuses non-PME systems, and FastLMI works in vacuum (NoCutoff).  Pass/fail.

usage: python test_vacuum.py [--quick]      (CUDA)
  1. accelerate() and check() on NoCutoff, CutoffNonPeriodic (and CutoffPeriodic/reaction-field) NonbondedForce systems
     raise UnsupportedSystem / report not-ok with a message naming PME/Ewald, and leave the System (and integrator) unchanged.
  2. FastLMI in vacuum, directly:
     a. OpenMM's testTemperature with NoCutoff (as in TestLangevinMiddleIntegrator.h: 8 particles, 100 K, friction 3, dt 0.01,
        5000 + 10000 steps, mean KE within 6/sqrt(10000) relative of 3/2 n kT); mixed and single precision; stock
        OpenMM LangevinMiddleIntegrator on the same system as a control.
     b. NVE (friction 0) of a flexible united-atom chain (10 C) in vacuum, and the same chain with CH2 hydrogens constrained
        (SHAKE clusters, 2 fs): total-energy drift and fluctuation against OpenMM's LangevinMiddleIntegrator at friction 0.
        Bounds fixed up front: |drift| <= max(2 |drift_stock|, 0.02 kJ/mol/ps) and std(E) <= 1.5 std_stock + 1e-3 kJ/mol.
     c. forces/trajectory: with friction 0 both integrators are deterministic; from the same positions and velocities the
        positions after 100 steps agree to 1e-5 nm (velocities to 1e-4 nm/ps), the forces to relative RMS 1e-5.
--quick: one precision for 2a and 4 ps NVE; full: both precisions, 20 ps NVE.
"""
import argparse, math, os, sys, time
import numpy as np
import openmm as mm, openmm.unit as u
from openmm import Vec3
import fastlmi, vroommnb
from vroommnb import UnsupportedSystem
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tests/, for tolerances
import tolerances

BOLTZ = 0.00831446261815324
KJ = u.kilojoule_per_mole / u.nanometer
CUDA = mm.Platform.getPlatformByName("CUDA")
TOL = tolerances.load("fastlmi_vacuum")
failures, checks = [], 0


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


# ------------------------------------------------------------------------------------------------------- 1. refusals
def refusals():
    for label, method in (("NoCutoff", mm.NonbondedForce.NoCutoff), ("CutoffNonPeriodic", mm.NonbondedForce.CutoffNonPeriodic),
                          ("CutoffPeriodic", mm.NonbondedForce.CutoffPeriodic)):
        s = mm.System(); s.setDefaultPeriodicBoxVectors(Vec3(4, 0, 0), Vec3(0, 4, 0), Vec3(0, 0, 4))
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(method); nb.setCutoffDistance(1.0)
        for i in range(10):
            s.addParticle(12.0); nb.addParticle(0.5 if i % 2 else -0.5, 0.3, 0.4)
        s.addForce(nb)
        integ = mm.LangevinMiddleIntegrator(300, 1, 0.002)
        before, ibefore = mm.XmlSerializer.serialize(s), mm.XmlSerializer.serialize(integ)
        rep = vroommnb.check(s)
        check(f"check() reports {label} not ok, naming PME/Ewald", (not rep.ok) and "PME" in str(rep) and "Ewald" in str(rep), repr(str(rep)[:90]))
        try:
            vroommnb.accelerate(s, integ)
            check(f"accelerate() raises UnsupportedSystem on {label}", False, "accepted")
        except UnsupportedSystem as e:
            check(f"accelerate() raises UnsupportedSystem on {label}, message names PME/Ewald", "PME" in str(e) and "Ewald" in str(e), repr(str(e)[:90]))
        except Exception as e:
            check(f"accelerate() raises UnsupportedSystem on {label}", False, f"{type(e).__name__}: {e}")
        check(f"accelerate() on {label} leaves System and integrator unchanged",
              mm.XmlSerializer.serialize(s) == before and mm.XmlSerializer.serialize(integ) == ibefore)
    s = mm.System(); s.addParticle(1.0); s.addForce(mm.HarmonicBondForce())
    before = mm.XmlSerializer.serialize(s)
    try:
        vroommnb.accelerate(s, None); check("accelerate() on a System without NonbondedForce raises", False, "accepted")
    except UnsupportedSystem as e:
        check("accelerate() on a System without NonbondedForce raises UnsupportedSystem", "NonbondedForce" in str(e), repr(str(e)[:70]))
    check("  ... and leaves it unchanged", mm.XmlSerializer.serialize(s) == before)


# ------------------------------------------------------------------------------------------------- 2a. testTemperature
def temperature(precision, stock=False):
    n, temp = 8, 100.0
    system = mm.System()
    ff = mm.NonbondedForce(); ff.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for i in range(n):
        system.addParticle(2.0); ff.addParticle(1.0 if i % 2 == 0 else -1.0, 1.0, 5.0)
    system.addForce(ff)
    integ = mm.LangevinMiddleIntegrator(temp, 3.0, 0.01) if stock else fastlmi.LangevinMiddleIntegrator(temp, 3.0, 0.01, comFrequency=0)
    ctx = mm.Context(system, integ, CUDA, {"Precision": precision})
    ctx.setPositions([Vec3(2 if i % 2 == 0 else -2, 2 if i % 4 < 2 else -2, 2 if i < 4 else -2) for i in range(n)])
    integ.step(5000)
    steps, ke = 10000, 0.0
    for _ in range(steps):
        ke += ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(u.kilojoule_per_mole); integ.step(1)
    ke /= steps
    expected = 0.5 * n * 3 * BOLTZ * temp; tol = TOL["temperature"]["sigmas"] / math.sqrt(steps)
    r = abs(expected - ke) / max(expected, 1.0)
    check(f"testTemperature NoCutoff {'OpenMM control' if stock else 'FastLMI'} {precision}", r <= tol,
          f"<KE> {ke:.4f} expected {expected:.4f}  rel err {r:.4f} (tol {tol:.3f})")


# ------------------------------------------------------------------------------------------------ 2b/2c. chain in vacuum
def chain(nc=10, hydrogens=False):
    """(System, positions): united-atom C chain (flexible bonds/angles/torsions, LJ + small charges, NoCutoff); with
    hydrogens=True, two H per carbon on 0.109 nm constraints (SHAKE clusters)."""
    system = mm.System(); nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    bonds, angles, tors = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce()
    pos, bl = [], []
    for i in range(nc):
        system.addParticle(12.011); nb.addParticle(0.1 * (-1) ** i, 0.34, 0.4)
        pos.append(Vec3(0.125 * i, 0.045 * (-1) ** i, 0))
    for i in range(nc - 1):
        bonds.addBond(i, i + 1, 0.153, 250000.0); bl.append((i, i + 1))
    for i in range(nc - 2):
        angles.addAngle(i, i + 1, i + 2, 1.95, 500.0)
    for i in range(nc - 3):
        tors.addTorsion(i, i + 1, i + 2, i + 3, 3, 0.0, 5.0)
    if hydrogens:
        for i in range(nc):
            for sgn in (1, -1):
                j = system.getNumParticles(); system.addParticle(1.008); nb.addParticle(-0.05 * (-1) ** i, 0.1, 0.05)
                out = -(-1) ** i
                pos.append(Vec3(0.125 * i, 0.045 * (-1) ** i + 0.109 * 0.5 * out, 0.109 * 0.866 * sgn))
                system.addConstraint(i, j, 0.109); bl.append((i, j))
    nb.createExceptionsFromBonds(bl, 0.5, 0.5)
    for f in (nb, bonds, angles, tors):
        system.addForce(f)
    return system, pos


def prepared(hydrogens):
    """Minimized positions and thermalized (300 K) velocities of the chain, as plain arrays."""
    system, pos = chain(hydrogens=hydrogens)
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"})
    ctx.setPositions(pos); mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=500)
    ctx.setVelocitiesToTemperature(300, 7)
    st = ctx.getState(getPositions=True, getVelocities=True)
    return system, st.getPositions(), st.getVelocities()


def run(system, pos, vel, integ, steps, sample, precision="mixed"):
    ctx = mm.Context(system, integ, CUDA, {"Precision": precision})
    ctx.setPositions(pos); ctx.setVelocities(vel); ctx.applyConstraints(1e-8); ctx.applyVelocityConstraints(1e-8)
    t, E = [], []
    for _ in range(steps // sample):
        integ.step(sample)
        s = ctx.getState(getEnergy=True)
        t.append(s.getTime().value_in_unit(u.picosecond))
        E.append((s.getPotentialEnergy() + s.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
    return ctx, np.array(t), np.array(E)


def nve(hydrogens, ps):
    dt = 0.002 if hydrogens else 0.001
    steps = int(ps / dt); label = "chain+H constrained 2 fs" if hydrogens else "flexible chain 1 fs"
    system, pos, vel = prepared(hydrogens)
    res = {}
    for name, integ in (("OpenMM", mm.LangevinMiddleIntegrator(300, 0.0, dt)),
                        ("FastLMI", fastlmi.LangevinMiddleIntegrator(300, 0.0, dt, comFrequency=0))):
        integ.setConstraintTolerance(1e-8)
        _, t, E = run(system, pos, vel, integ, steps, 10)
        slope = float(np.polyfit(t, E, 1)[0]); res[name] = (slope, float(E.std()))
    (ds, ss), (df, sf) = res["OpenMM"], res["FastLMI"]
    check(f"NVE vacuum {label}: energy drift {ps} ps", abs(df) <= max(TOL["nve_drift"]["stock_factor"] * abs(ds), TOL["nve_drift"]["floor"]),
          f"FastLMI {df:.4g} kJ/mol/ps vs OpenMM {ds:.4g}")
    check(f"NVE vacuum {label}: energy fluctuation", sf <= TOL["nve_fluctuation"]["stock_factor"] * ss + TOL["nve_fluctuation"]["floor"], f"std FastLMI {sf:.4g} vs OpenMM {ss:.4g} kJ/mol")


def trajectory(hydrogens):
    dt = 0.002 if hydrogens else 0.001; label = "chain+H constrained" if hydrogens else "flexible chain"
    system, pos, vel = prepared(hydrogens)
    out = {}
    for name, integ in (("OpenMM", mm.LangevinMiddleIntegrator(300, 0.0, dt)),
                        ("FastLMI", fastlmi.LangevinMiddleIntegrator(300, 0.0, dt, comFrequency=0))):
        integ.setConstraintTolerance(1e-8)
        ctx, _, _ = run(system, pos, vel, integ, 100, 100)
        s = ctx.getState(getPositions=True, getVelocities=True, getForces=True)
        out[name] = (s.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                     s.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond),
                     s.getForces(asNumpy=True).value_in_unit(KJ))
    dx = float(np.abs(out["OpenMM"][0] - out["FastLMI"][0]).max()); dv = float(np.abs(out["OpenMM"][1] - out["FastLMI"][1]).max())
    fr = float(np.linalg.norm(out["OpenMM"][2] - out["FastLMI"][2]) / np.linalg.norm(out["OpenMM"][2]))
    check(f"trajectory {label}: positions after 100 steps", dx < TOL["trajectory"]["position"], f"max |dx| {dx:.3g} nm")
    check(f"trajectory {label}: velocities after 100 steps", dv < TOL["trajectory"]["velocity"], f"max |dv| {dv:.3g} nm/ps")
    check(f"trajectory {label}: forces after 100 steps", fr < TOL["trajectory"]["force"], f"relF {fr:.3g}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time()
    cases = [("refusals", refusals)]
    for p in (("mixed",) if a.quick else ("mixed", "single")):
        cases += [(f"temperature {p}", lambda p=p: temperature(p))]
    cases += [("temperature control", lambda: temperature("mixed", stock=True))]
    ps = 4 if a.quick else 20
    for h in (False, True):
        cases += [(f"nve h={h}", lambda h=h: nve(h, ps)), (f"trajectory h={h}", lambda h=h: trajectory(h))]
    for name, fn in cases:
        try:
            fn()
        except Exception as ex:
            import traceback; traceback.print_exc(); check(f"{name} raised", False, f"{type(ex).__name__}: {ex}")
    print(f"{checks - len(failures)} / {checks} passed  ({time.time() - t0:.0f} s)", flush=True)
    if failures:
        print("FAILED:", *failures, sep="\n  "); sys.exit(1)


if __name__ == "__main__":
    main()
