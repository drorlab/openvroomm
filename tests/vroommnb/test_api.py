"""OpenMM API behaviour of accelerated systems (VroommNonbondedForce + FastLMI), checked against fresh contexts and stock.

usage: python test_api.py SYSTEM_DIR [SYSTEM_DIR ...]     (dirs with system_hmr.xml + equilibrated_state.xml)

The physics validations (validate*.py, nve/npt/ensemble tests) check forces and dynamics; this file checks the
workflows around them that OpenMM's own test suite covers for stock forces: checkpoints, State XML round trips,
setPositions / setVelocities / setPeriodicBoxVectors mid-run, force groups, updateParametersInContext, several
Contexts at once, reinitialize, other integrators, Simulation + reporters, minimization, System serialization.

Each line is PASS, FAIL, GAP (a missing feature, not wrong results) or INFO. Exit status 1 on any FAIL.
"""
import copy, io, math, os, sys, tempfile, traceback
import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
import fastlmi
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("api")

PLAT = mm.Platform.getPlatformByName("CUDA")
PROPS = {"Precision": "mixed"}
SEED = 1234
failed = []
executed = {}   # system name -> number of PASS/FAIL checks run


def report(sysname, status, name, msg=""):
    print(f"{status:4s}  {sysname}: {name}{': ' + msg if msg else ''}", flush=True)
    if status in ("PASS", "FAIL"):
        executed[sysname] = executed.get(sysname, 0) + 1
    if status == "FAIL":
        failed.append(f"{sysname}: {name}")


def load(sysdir):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):   # NVT: the barostat's random moves would break comparisons
        if isinstance(system.getForce(i), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            system.removeForce(i)
    return system, state


def clone(system):
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))


def accelerated(system, state):
    """(system, FastLMI integrator) converted from a copy of the stock system."""
    s = clone(system)
    integ = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 0.0035 * unit.picoseconds)
    integ.setRandomNumberSeed(SEED)
    integ.setConstraintTolerance(1e-6)
    return vroommnb.accelerate(s, integ, box=state)


def context(system, integ, state, velocities=True):
    ctx = mm.Context(system, integ, PLAT, PROPS)
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions())
    if velocities:
        ctx.setVelocities(state.getVelocities())
    return ctx


def energy(ctx, groups=-1):
    return ctx.getState(getEnergy=True, groups=groups).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def pos(ctx):
    return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)


def forces(ctx, groups=-1):
    return ctx.getState(getForces=True, groups=groups).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)


def frel(a, b):
    return math.sqrt(np.mean(np.sum((a - b) ** 2, 1)) / max(np.mean(np.sum(b ** 2, 1)), 1e-30))


def find_force(system):
    return [vroommnb.VroommNonbondedForce.cast(f) for f in system.getForces() if vroommnb.VroommNonbondedForce.cast(f)][0]


def run_all(sysdir):
    name = os.path.basename(os.path.normpath(sysdir))
    system, state = load(sysdir)

    def test(label):
        def wrap(fn):
            try:
                fn()
            except Exception as ex:
                report(name, "FAIL", label, f"exception {type(ex).__name__}: {ex}")
                traceback.print_exc(limit=3)
            return fn
        return wrap

    # 0. determinism: two fresh contexts from the same state and seed, 100 steps
    det = {}
    @test("determinism")
    def _():
        out = []
        for _ in range(2):
            s, integ = accelerated(system, state)
            ctx = context(s, integ, state); integ.step(100); out.append(pos(ctx)); del ctx
        det["d"] = float(np.max(np.abs(out[0] - out[1])))
        report(name, "INFO", "determinism", f"max |dx| between two identical 100-step runs {det['d']:.3e} nm"
               + (" (bit-identical)" if det["d"] == 0 else ""))
    tol = max(det.get("d", 0.0) * TOL["determinism_factor"]["value"], 0.0)

    # 1. checkpoint: in the same context and in a new one, continuing 50 steps must reproduce the original run
    @test("checkpoint")
    def _():
        s, integ = accelerated(system, state)
        ctx = context(s, integ, state); integ.step(50)
        ck = ctx.createCheckpoint(); t0 = ctx.getState().getTime(); n0 = ctx.getStepCount()
        integ.step(50); a = pos(ctx)
        ctx.loadCheckpoint(ck)
        ok_meta = ctx.getState().getTime() == t0 and ctx.getStepCount() == n0
        integ.step(50); b = pos(ctx)
        s2, integ2 = accelerated(system, state)
        ctx2 = mm.Context(s2, integ2, PLAT, PROPS); ctx2.loadCheckpoint(ck); integ2.step(50); c = pos(ctx2)
        dab, dac = float(np.max(np.abs(a - b))), float(np.max(np.abs(a - c)))
        ok = ok_meta and dab <= tol and dac <= tol
        report(name, "PASS" if ok else "FAIL", "checkpoint",
               f"same context max|dx| {dab:.2e}, new context {dac:.2e} nm (allowed {tol:.1e}); time/step restored {ok_meta}")

    # 2. State XML round trip into a new context
    @test("State XML round trip")
    def _():
        s, integ = accelerated(system, state)
        ctx = context(s, integ, state); integ.step(20)
        st = ctx.getState(getPositions=True, getVelocities=True, getParameters=True, getEnergy=True)
        st2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(st))
        s2, integ2 = accelerated(system, state)
        ctx2 = mm.Context(s2, integ2, PLAT, PROPS); ctx2.setState(st2)
        e1, e2 = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), energy(ctx2)
        integ2.step(20); e3 = energy(ctx2)
        ok = abs(e1 - e2) <= TOL["state_xml"]["energy"] * abs(e1) and math.isfinite(e3)
        report(name, "PASS" if ok else "FAIL", "State XML round trip", f"E {e1:.3f} -> {e2:.3f} kJ/mol, then 20 steps E {e3:.1f}")

    # 3. setPositions after dynamics: same energy and forces as a fresh context at those positions
    @test("setPositions mid-run")
    def _():
        s, integ = accelerated(system, state)
        ctx = context(s, integ, state); e0, f0 = energy(ctx), forces(ctx)
        integ.step(300)   # the sort order, tile lists and mesh state have moved on
        ctx.setPositions(state.getPositions()); e1, f1 = energy(ctx), forces(ctx)
        ok = abs(e1 - e0) <= TOL["set_positions"]["energy"] * abs(e0) and frel(f1, f0) <= TOL["set_positions"]["force"]   # float summation order: ~1e-6
        report(name, "PASS" if ok else "FAIL", "setPositions mid-run", f"dE {e1 - e0:+.2e} kJ/mol, force rel {frel(f1, f0):.1e}")

    # 4. periodic images: one molecule moved by a box vector, and every atom shifted by a box vector
    @test("periodic images")
    def _():
        s, integ = accelerated(system, state)
        ctx = context(s, integ, state, velocities=False); e0 = energy(ctx)
        p = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).copy()
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        mol = ctx.getMolecules()[len(ctx.getMolecules()) // 2]
        p1 = p.copy(); p1[list(mol)] += box[0] - 2 * box[2]
        ctx.setPositions(p1 * unit.nanometer); e1 = energy(ctx)
        ctx.setPositions((p + 3 * box[1]) * unit.nanometer); e2 = energy(ctx)
        ok = abs(e1 - e0) <= TOL["periodic_images"]["energy"] * abs(e0) and abs(e2 - e0) <= TOL["periodic_images"]["energy"] * abs(e0)
        report(name, "PASS" if ok else "FAIL", "periodic images", f"dE molecule shifted {e1 - e0:+.2e}, all shifted {e2 - e0:+.2e} kJ/mol")

    # 5. velocities: setVelocities reads back, setVelocitiesToTemperature gives the right kinetic energy
    @test("velocities")
    def _():
        s, integ = accelerated(system, state)
        ctx = context(s, integ, state)
        v = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        vb = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        dv = float(np.max(np.abs(v - vb)))
        ctx.setVelocitiesToTemperature(310 * unit.kelvin, 7)
        ke = ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        dof = 3 * s.getNumParticles() - s.getNumConstraints()
        T = 2 * ke / (dof * 0.0083144626)
        ok = dv <= TOL["velocities"]["read_back"] * max(np.max(np.abs(v)), 1) and abs(T - 310) < TOL["velocities"]["temperature"]
        report(name, "PASS" if ok else "FAIL", "velocities", f"read-back max|dv| {dv:.1e} nm/ps; setVelocitiesToTemperature(310) -> T {T:.1f} K")

    # 6. force groups: each force in its own group; per-group energies and forces add up to the total
    @test("force groups")
    def _():
        s, integ = accelerated(system, state)
        for i in range(s.getNumForces()):
            s.getForce(i).setForceGroup(i % 32)
        ctx = context(s, integ, state, velocities=False)
        e, f = energy(ctx), forces(ctx)
        groups = sorted({s.getForce(i).getForceGroup() for i in range(s.getNumForces())})
        es = sum(energy(ctx, {g}) for g in groups); fs = sum(forces(ctx, {g}) for g in groups)
        g = find_force(s).getForceGroup(); ecp = energy(ctx, {g}); erest = energy(ctx, set(groups) - {g})
        ok = abs(es - e) <= TOL["force_groups"]["energy"] * abs(e) and frel(fs, f) <= TOL["force_groups"]["force"] and abs(ecp + erest - e) <= TOL["force_groups"]["energy"] * abs(e)
        report(name, "PASS" if ok else "FAIL", "force groups", f"{len(groups)} groups: sum dE {es - e:+.2e} kJ/mol, force rel {frel(fs, f):.1e}")

    # 7. updateParametersInContext: scale 20 charges, against a context rebuilt from the changed stock system
    @test("updateParametersInContext")
    def _():
        nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
        atoms = list(range(0, system.getNumParticles(), max(1, system.getNumParticles() // 20)))[:20]
        s, integ = accelerated(system, state)
        cp = find_force(s)
        ctx = context(s, integ, state, velocities=False); e0 = energy(ctx)
        for a in atoms:
            q, t = cp.getParticleParameters(a); cp.setParticleParameters(a, 0.8 * q, t)
        cp.updateParametersInContext(ctx); e1 = energy(ctx); f1 = forces(ctx)
        changed = clone(system); nb2 = [f for f in changed.getForces() if isinstance(f, mm.NonbondedForce)][0]
        for a in atoms:
            q, sig, eps = nb2.getParticleParameters(a); nb2.setParticleParameters(a, 0.8 * q, sig, eps)
        s2, integ2 = accelerated(changed, state)
        ctx2 = context(s2, integ2, state, velocities=False); e2 = energy(ctx2); f2 = forces(ctx2)
        st = context(clone(system), mm.VerletIntegrator(0.001), state, velocities=False); es0 = energy(st)
        nbs = [f for f in st.getSystem().getForces() if isinstance(f, mm.NonbondedForce)][0]
        for a in atoms:
            q, sig, eps = nbs.getParticleParameters(a); nbs.setParticleParameters(a, 0.8 * q, sig, eps)
        nbs.updateParametersInContext(st); es1 = energy(st)
        ok = abs(e1 - e2) <= TOL["update_parameters"]["energy"] * abs(e2) and frel(f1, f2) <= TOL["update_parameters"]["force"] and abs((e1 - e0) - (es1 - es0)) <= TOL["update_parameters"]["change_rel"] * abs(es1 - es0) + TOL["update_parameters"]["change_abs"]
        report(name, "PASS" if ok else "FAIL", "updateParametersInContext",
               f"vs rebuilt: dE {e1 - e2:+.2e} kJ/mol, force rel {frel(f1, f2):.1e}; energy change {e1 - e0:+.2f} vs stock {es1 - es0:+.2f} kJ/mol")

    # 8. two contexts alive at once, stepped alternately, each against a solo run
    @test("two contexts")
    def _():
        s, integ = accelerated(system, state); ctx = context(s, integ, state); integ.step(60); solo = pos(ctx); del ctx
        sa, ia = accelerated(system, state); sb, ib = accelerated(system, state)
        ca = context(sa, ia, state); cb = context(sb, ib, state)
        for _ in range(6):
            ia.step(10); ib.step(10)
        da, db = float(np.max(np.abs(pos(ca) - solo))), float(np.max(np.abs(pos(cb) - solo)))
        ok = da <= tol and db <= tol
        report(name, "PASS" if ok else "FAIL", "two contexts", f"max|dx| vs solo {da:.2e} / {db:.2e} nm (allowed {tol:.1e})")

    # 9. setPeriodicBoxVectors mid-run: a rescaled box and positions, against a fresh context
    @test("setPeriodicBoxVectors mid-run")
    def _():
        s, integ = accelerated(system, state); ctx = context(s, integ, state); integ.step(100)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        p = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        sc = np.array([1.006, 1.006, 0.99])
        b2 = [mm.Vec3(*(box[i] * sc)) for i in range(3)] * unit.nanometer; p2 = (p * sc) * unit.nanometer
        ctx.setPeriodicBoxVectors(*b2); ctx.setPositions(p2); e1, f1 = energy(ctx), forces(ctx)
        s2, integ2 = accelerated(system, state); ctx2 = mm.Context(s2, integ2, PLAT, PROPS)
        ctx2.setPeriodicBoxVectors(*b2); ctx2.setPositions(p2); e2, f2 = energy(ctx2), forces(ctx2)
        ok = abs(e1 - e2) <= TOL["box_vectors"]["energy"] * abs(e2) and frel(f1, f2) <= TOL["box_vectors"]["force"]
        report(name, "PASS" if ok else "FAIL", "setPeriodicBoxVectors mid-run", f"vs fresh context: dE {e1 - e2:+.2e} kJ/mol, force rel {frel(f1, f2):.1e}")

    # 10. reinitialize(preserveState=True)
    @test("reinitialize")
    def _():
        s, integ = accelerated(system, state); ctx = context(s, integ, state); integ.step(30)
        e0, p0 = energy(ctx), pos(ctx); ctx.reinitialize(preserveState=True); e1, p1 = energy(ctx), pos(ctx)
        integ.step(30); e2 = energy(ctx)
        ok = abs(e1 - e0) <= TOL["reinitialize"]["energy"] * abs(e0) and np.array_equal(p0, p1) and math.isfinite(e2)
        report(name, "PASS" if ok else "FAIL", "reinitialize", f"dE {e1 - e0:+.2e} kJ/mol, positions kept {np.array_equal(p0, p1)}")

    # 11. other integrators with the accelerated System: Verlet (NVE, 1 fs) energy drift against stock's
    @test("VerletIntegrator")
    def _():
        drift = {}
        for label in ("stock", "accel"):
            if label == "stock":
                s = clone(system)
            else:
                s, _ = accelerated(system, state)
            integ = mm.VerletIntegrator(0.001 * unit.picoseconds); integ.setConstraintTolerance(1e-6)
            ctx = context(s, integ, state)
            st = ctx.getState(getEnergy=True); E0 = (st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole)
            integ.step(400)
            st = ctx.getState(getEnergy=True); E1 = (st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole)
            drift[label] = E1 - E0; del ctx
        ok = math.isfinite(drift["accel"]) and abs(drift["accel"]) <= TOL["verlet_drift"]["factor"] * abs(drift["stock"]) + TOL["verlet_drift"]["absolute"]
        report(name, "PASS" if ok else "FAIL", "VerletIntegrator", f"total-energy change over 400 fs: accel {drift['accel']:+.1f}, stock {drift['stock']:+.1f} kJ/mol")

    # 12. app.Simulation with reporters, saveCheckpoint / loadCheckpoint, saveState / loadState
    @test("Simulation + reporters + files")
    def _():
        s, integ = accelerated(system, state)
        top = app.Topology(); ch = top.addChain(); r = top.addResidue("X", ch)
        for _ in range(s.getNumParticles()):
            top.addAtom("X", None, r)
        sim = app.Simulation(top, s, integ, PLAT, PROPS)
        sim.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        sim.context.setPositions(state.getPositions()); sim.context.setVelocities(state.getVelocities())
        buf = io.StringIO()
        sim.reporters.append(app.StateDataReporter(buf, 20, step=True, potentialEnergy=True, temperature=True))
        d = tempfile.mkdtemp()
        sim.step(60); sim.saveCheckpoint(os.path.join(d, "c.chk")); sim.saveState(os.path.join(d, "s.xml"))
        sim.step(40); a = pos(sim.context)
        sim.loadCheckpoint(os.path.join(d, "c.chk")); sim.step(40); b = pos(sim.context)
        sim.loadState(os.path.join(d, "s.xml")); e = energy(sim.context)
        lines = [l for l in buf.getvalue().splitlines() if l and not l.startswith("#")]
        dab = float(np.max(np.abs(a - b)))
        ok = len(lines) >= 7 and dab <= tol and math.isfinite(e)
        report(name, "PASS" if ok else "FAIL", "Simulation + reporters + files",
               f"{len(lines)} reporter lines; saveCheckpoint/loadCheckpoint max|dx| {dab:.2e} nm; loadState E {e:.1f}")

    # 13. minimization lowers the energy, and the minimized structure matches stock's minimum energy roughly
    @test("minimization")
    def _():
        out = {}
        for label in ("stock", "accel"):
            if label == "stock":
                s, integ = clone(system), mm.VerletIntegrator(0.001)
            else:
                s, integ = accelerated(system, state)
            ctx = context(s, integ, state, velocities=False); e0 = energy(ctx)
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300); out[label] = (e0, energy(ctx)); del ctx
        (s0, s1), (a0, a1) = out["stock"], out["accel"]
        ok = a1 < a0 and abs((a0 - a1) - (s0 - s1)) <= TOL["minimization"]["relative"] * abs(s0 - s1) + TOL["minimization"]["absolute"]
        report(name, "PASS" if ok else "FAIL", "minimization", f"energy drop accel {a0 - a1:.0f}, stock {s0 - s1:.0f} kJ/mol (300 iterations)")

    # 14. serializing the accelerated System and integrator, then running the deserialized copies
    @test("System XML serialization")
    def _():
        s, integ = accelerated(system, state)
        ctx = context(s, integ, state, velocities=False); e0, f0 = energy(ctx), forces(ctx); del ctx
        s2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(s))
        i2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(integ))
        ctx2 = context(s2, i2, state); e1, f1 = energy(ctx2), forces(ctx2); i2.step(50); e2 = energy(ctx2)
        ok = abs(e1 - e0) <= TOL["serialization"]["energy"] * abs(e0) and frel(f1, f0) <= TOL["serialization"]["force"] and math.isfinite(e2) and fastlmi.LangevinMiddleIntegrator.cast(i2) is not None
        report(name, "PASS" if ok else "FAIL", "System XML serialization",
               f"deserialized System + integrator: dE {e1 - e0:+.2e} kJ/mol, force rel {frel(f1, f0):.1e}, then 50 steps E {e2:.1f}")


if len(sys.argv) < 2:
    sys.exit("usage: python test_api.py SYSTEM_DIR [SYSTEM_DIR ...] (at least one system is required)")
for d in sys.argv[1:]:
    run_all(d)
    n = executed.get(os.path.basename(os.path.normpath(d)), 0)
    if n == 0:
        failed.append(f"{d}: no check executed")
print(f"{sum(executed.values())} checks executed on {len(sys.argv) - 1} system(s)")
print("ALL PASS" if not failed else "FAILED: " + "; ".join(failed))
sys.exit(1 if failed else 0)
