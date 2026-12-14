"""Edge cases for VroommNonbondedForce and accelerate(), each checked against stock OpenMM (or the Reference platform).

usage: python test_edge_cases.py [EXAMPLES_DIR]     (CUDA; EXAMPLES_DIR holds OpenMM's input.prmtop/input.inpcrd, default
                                                     ../examples)
Cases:
  enumeration   neutral LJ fluids in tiny, sparse boxes (rectangular and triclinic; strict, fixed-interval, fused, sub-chunk,
                > 64 LJ types), several seeds and translations: energy and forces vs stock NonbondedForce (exact physics)
  smallbox      OpenMM's simulateAmber system (2269 atoms, 3.2 nm box) at several translations: CUDA vs Reference
  coincident    a pure exclusion between coincident sites: finite, equal to stock
  replaced      fixed-interval lists after setPositions (getState, one step, steps) and a step-count rewind: vs a fresh Context
  replaced_integrators  the same replacements (also setState, loadCheckpoint, a partial jump) under FastLMI, plain integrators and CompoundIntegrators
  api           integration force groups and center-of-mass frequency kept; a refused conversion leaves the System as it was
  openmm        OpenMM's TestNonbondedForce cases that apply to a PME force, ported: triclinic images (testTriclinic, there
                with reaction field), exceptions farther than half the box (testPeriodicExceptions), changing charges
                (testChangingParameters), positions in a triclinic box (testReordering), two NonbondedForces (testTwoForces),
                parameter offsets (testParameterOffsets). Against stock PME converged to 1e-6, at a tolerance well inside
                stock's own (default 5e-4) error; testDirectAndReciprocal / testEwaldExceptions (LJPME) are refusals in api.
Exits nonzero on any failure.
"""
import math, os, sys
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
import vroommnb
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("edge_cases")

KJ = u.kilojoule_per_mole / u.nanometer
CUDA = mm.Platform.getPlatformByName("CUDA")
REF = mm.Platform.getPlatformByName("Reference")
EX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples")
failures, checks = [], 0


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def evaluate(system, pos, platform, box=None, env=None, double=False):
    saved = {}
    for k, v in (env or {}).items():
        saved[k] = os.environ.get(k); os.environ[k] = v
    try:
        props = {"Precision": "double" if double else "mixed"} if platform.getName() == "CUDA" else {}
        ctx = mm.Context(system, mm.VerletIntegrator(1e-3), platform, props)
        if box is not None:
            ctx.setPeriodicBoxVectors(*box)
        ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(KJ)
    finally:
        for k, v in saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


def compare(name, e, f, e0, f0, ftol, etol):
    ok_finite = np.isfinite(e) and np.isfinite(f).all()
    df = float(np.linalg.norm(f - f0) / max(np.linalg.norm(f0), 1e-30)) if ok_finite else float("inf")
    de = abs(e - e0) if ok_finite else float("inf")
    check(name, ok_finite and df < ftol and de < etol * max(1.0, abs(e0)), f"dE {de:.3g}  relF {df:.3g}")


# ---------------------------------------------------------------------------------------------------------- enumeration
def lj_fluid(box, n, seed, ntypes=1):
    """Neutral LJ particles at random positions (no two closer than 0.27 nm) in the box; ntypes distinct sigma/epsilon."""
    rng = np.random.default_rng(seed)
    a, b, c = (np.array(v) for v in box)
    pts = []
    while len(pts) < n:
        s = rng.random(3); p = s[0] * a + s[1] * b + s[2] * c
        if all(np.linalg.norm(_min_image(p - q, a, b, c)) > 0.27 for q in pts):
            pts.append(p)
    system = mm.System(); system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*v) for v in box))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(False)
    for i in range(n):
        t = i % ntypes
        system.addParticle(12.0); nb.addParticle(0.0, 0.22 + 0.001 * t, 0.4 + 0.003 * t)
    system.addForce(nb)
    return system, np.array(pts)


def _min_image(d, a, b, c):
    d = d - c * np.round(d[2] / c[2]); d = d - b * np.round(d[1] / b[1]); return d - a * np.round(d[0] / a[0])


def enumeration():
    boxes = {"cube3.05": ((3.05, 0, 0), (0, 3.05, 0), (0, 0, 3.05)),   # strict lists shrink their skin to fit; fixed fall back
             "cube3.4": ((3.4, 0, 0), (0, 3.4, 0), (0, 0, 3.4)),
             "rect3.1x3.2x3.05": ((3.1, 0, 0), (0, 3.2, 0), (0, 0, 3.05)),
             "triclinic": ((3.1, 0, 0), (0.4, 3.1, 0), (0.3, 0.5, 3.1))}
    lists = dict(skin=0.3, rebuild_every=20, prune_buffer=0.05, prune_every=5)
    variants = [("strict", None, {}), ("fixed", lists, {}), ("fused", None, {"VROOMMNB_ALGO": "fused"}),
                ("subchunk", None, {"VROOMMNB_SUBCHUNK": "1"})]
    for bname, box in boxes.items():
        for ntypes in (1, 70):
            for seed in (1, 2):
                system, x = lj_fluid(box, 230, seed, ntypes)
                for shift in (np.zeros(3), np.array([0.37, 1.13, 2.71]), np.array([1.9, 0.05, 0.9])):
                    pos = x + shift
                    e0, f0 = evaluate(system, pos, REF)
                    for vname, pl, env in variants:
                        if ntypes > 64 and vname == "subchunk":
                            continue   # > 64 types: the sub-chunk kernel already
                        conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, pair_lists=pl if pl else "strict")
                        e, f = evaluate(conv, pos, CUDA, env=env)
                        compare(f"enumeration {bname} types={ntypes} seed={seed} shift={shift.round(2).tolist()} {vname}",
                                e, f, e0, f0, ftol=TOL["enumeration"]["force"], etol=TOL["enumeration"]["energy"])


# ------------------------------------------------------------------------------------------------------------- smallbox
def smallbox():
    inpcrd = app.AmberInpcrdFile(os.path.join(EX, "input.inpcrd"))
    prmtop = app.AmberPrmtopFile(os.path.join(EX, "input.prmtop"), periodicBoxVectors=inpcrd.boxVectors)
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1 * u.nanometer, constraints=app.HBonds)
    conv, _ = vroommnb.accelerate(system, None, list_tolerance="strict")
    x0 = np.array(inpcrd.positions.value_in_unit(u.nanometer))
    L = np.diag(np.array([[v.value_in_unit(u.nanometer) for v in vec] for vec in inpcrd.boxVectors]))
    for k, s in enumerate([(0, 0, 0), (0.05, 0.5, 0.25), (0.5, 0, 0.5), (0.2, 0.8, 0.97)]):
        pos = x0 + np.array(s) * L
        e0, f0 = evaluate(conv, pos, REF)
        for vname, env in (("strict", {}), ("fused", {"VROOMMNB_ALGO": "fused"}), ("subchunk", {"VROOMMNB_SUBCHUNK": "1"})):
            e, f = evaluate(conv, pos, CUDA, env=env)
            compare(f"smallbox shift={s} {vname} (CUDA vs Reference)", e, f, e0, f0, ftol=TOL["smallbox"]["force"], etol=TOL["smallbox"]["energy"])


# ----------------------------------------------------------------------------------------------------------- coincident
def coincident():
    system = mm.System(); system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0)
    for q in (0.4, -0.4, 0.5, -0.5):
        system.addParticle(12); nb.addParticle(q, 0.3, 0.0)
    nb.addException(0, 1, 0, 1, 0)
    system.addForce(nb)
    pos = [(1, 1, 1), (1, 1, 1), (2.5, 2, 2), (3, 2, 2)]
    e0, f0 = evaluate(system, pos, REF)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, list_tolerance="strict")
    for pname, plat in (("Reference", REF), ("CUDA", CUDA)):
        e, f = evaluate(conv, pos, plat)
        compare(f"coincident exclusion {pname}", e, f, e0, f0, ftol=TOL["coincident"]["force"], etol=TOL["coincident"]["energy"])


# ------------------------------------------------------------------------------------------------------------- replaced
def replaced():
    inpcrd = app.AmberInpcrdFile(os.path.join(EX, "input.inpcrd"))
    prmtop = app.AmberPrmtopFile(os.path.join(EX, "input.prmtop"), periodicBoxVectors=inpcrd.boxVectors)
    stock = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1 * u.nanometer, constraints=app.HBonds)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds); integ.setRandomNumberSeed(3)
    system, integ = vroommnb.accelerate(stock, integ, pair_lists=dict(skin=0.3, rebuild_every=40, prune_buffer=0.05, prune_every=6))
    ctx = mm.Context(system, integ, CUDA, {"Precision": "mixed"})
    ctx.setPositions(inpcrd.positions); mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=200)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 3)
    integ.step(50); sA = ctx.getState(getPositions=True, getVelocities=True)
    integ.step(400); sB = ctx.getState(getPositions=True)

    def fresh_ef(positions):
        c2 = mm.Context(mm.XmlSerializer.clone(system), mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"})
        c2.setPeriodicBoxVectors(*sA.getPeriodicBoxVectors()); c2.setPositions(positions)
        s = c2.getState(getEnergy=True, getForces=True)
        return s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), s.getForces(asNumpy=True).value_in_unit(KJ)

    def now():
        s = ctx.getState(getEnergy=True, getForces=True, getPositions=True)
        return s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), s.getForces(asNumpy=True).value_in_unit(KJ), s.getPositions()

    ctx.setPositions(sA.getPositions())
    e, f, p = now(); e0, f0 = fresh_ef(p)
    compare("replaced: setPositions then getState", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])
    integ.step(10)
    ctx.setPositions(sB.getPositions()); integ.step(1)
    e, f, p = now(); e0, f0 = fresh_ef(p)
    compare("replaced: setPositions then step(1)", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])
    ctx.setPositions(sA.getPositions()); integ.step(25)
    e, f, p = now(); e0, f0 = fresh_ef(p)
    compare("replaced: setPositions then step(25)", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])
    ctx.setStepCount(0); ctx.setPositions(sB.getPositions()); integ.step(10)
    e, f, p = now(); e0, f0 = fresh_ef(p)
    compare("replaced: step count rewound, setPositions, step(10)", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])
    ctx.setStepCount(0); integ.step(10)   # rewind without new positions
    e, f, p = now(); e0, f0 = fresh_ef(p)
    compare("replaced: step count rewound, step(10)", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])
    # a partial jump: a few atoms dropped (2 nm) into other atoms feel enormous forces and, for a while, move far faster than the
    # fixed lists' buffers assume; the lists must keep up (fuzz_cuda seed 1164: 6e-3 force error 10 steps after the jump)
    for natoms, nsteps in ((5, 10), (5, 6), (40, 10)):
        P = np.array(sA.getPositions(asNumpy=True).value_in_unit(u.nanometer)); rng = np.random.default_rng(natoms + nsteps)
        idx = rng.choice(len(P), natoms, replace=False); P[idx] += rng.normal(0, 2.0, (natoms, 3))
        ctx.setPositions(P); integ.step(nsteps)
        e, f, p = now(); e0, f0 = fresh_ef(p)
        compare(f"replaced: {natoms} atoms dropped 2 nm, step({nsteps})", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])
    P = np.array(sA.getPositions(asNumpy=True).value_in_unit(u.nanometer)); rng = np.random.default_rng(7)
    idx = rng.choice(len(P), 5, replace=False); P[idx] += rng.normal(0, 2.0, (5, 3))
    ctx.setPositions(P); integ.step(3); ctx.setStepCount(1); integ.step(10)   # the settling atoms survive a rewind (fuzz_cuda seed 6114)
    e, f, p = now(); e0, f0 = fresh_ef(p)
    compare("replaced: 5 atoms dropped 2 nm, step(3), rewind, step(10)", e, f, e0, f0, ftol=TOL["replaced"]["force"], etol=TOL["replaced"]["energy"])


# --------------------------------------------------------------------------------------- replaced, by integrator
def replaced_integrators():
    """Positions replaced from outside, under FastLMI (its counter), a plain integrator with explicit fixed lists (the jump
    detector) and a CompoundIntegrator. Each scenario runs on a fixed-interval context and, identically, on a second one
    of the same integrator type whose step count was rewound first (its lists are rebuilt, exact, at the replaced
    positions); with zero friction both are deterministic, so the velocity kick of the first steps after the replacement
    must agree. (Fixed lists are not exact when aged, about 4e-5 here, so a reference of the same age would not do.) A
    stale list would miss the new close contacts (1e-3 to 8e-3 with the detector off). Error: mass-weighted velocity
    difference relative to the kick (the force-equivalent relative error)."""
    inpcrd = app.AmberInpcrdFile(os.path.join(EX, "input.inpcrd"))
    prmtop = app.AmberPrmtopFile(os.path.join(EX, "input.prmtop"), periodicBoxVectors=inpcrd.boxVectors)
    # no CMMotionRemover: FastLMI removes the center-of-mass motion every 100 steps by step count, and the two contexts
    # compared here have different step counts, so they would remove it on different steps
    stock = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1 * u.nanometer, constraints=app.HBonds,
                                removeCMMotion=False)
    fixed = dict(skin=0.3, rebuild_every=40, prune_buffer=0.05, prune_every=6)
    lmi = lambda: mm.LangevinMiddleIntegrator(300 * u.kelvin, 0 / u.picosecond, 0.002 * u.picoseconds)
    ver = lambda: mm.VerletIntegrator(0.002 * u.picoseconds)

    def fast(pl):
        system, integ = vroommnb.accelerate(mm.XmlSerializer.clone(stock), lmi(), pair_lists=pl)
        return system, integ
    def plain(make):
        def build(pl):
            system, _ = vroommnb.accelerate(mm.XmlSerializer.clone(stock), None, pair_lists=pl)
            return system, make()
        return build
    def compound(second):
        def build(pl):
            system, a = vroommnb.accelerate(mm.XmlSerializer.clone(stock), lmi(), pair_lists=pl)
            c = mm.CompoundIntegrator()
            b = vroommnb.accelerate(mm.XmlSerializer.clone(stock), lmi(), pair_lists=pl)[1] if second == "fastlmi" else ver()
            for i in (a, b):
                c.addIntegrator(i)
            return system, c
        return build
    variants = [("FastLMI", fast), ("plain LangevinMiddle", plain(lmi)), ("Verlet", plain(ver)),
                ("Compound(FastLMI, FastLMI)", compound("fastlmi")), ("Compound(FastLMI, Verlet)", compound("verlet"))]

    drv_sys, _ = vroommnb.accelerate(mm.XmlSerializer.clone(stock), None, pair_lists="strict")
    drv = mm.Context(drv_sys, ver(), CUDA, {"Precision": "mixed"})
    drv.setPositions(inpcrd.positions); mm.LocalEnergyMinimizer.minimize(drv, maxIterations=200)
    drv.setVelocitiesToTemperature(300 * u.kelvin, 3)
    drv.getIntegrator().step(50); sA = drv.getState(getPositions=True, getVelocities=True)
    drv.getIntegrator().step(400); sB = drv.getState(getPositions=True, getVelocities=True)
    box = sA.getPeriodicBoxVectors()
    masses = np.array([stock.getParticleMass(i).value_in_unit(u.dalton) for i in range(stock.getNumParticles())])[:, None]
    P_A, P_B = sA.getPositions(asNumpy=True).value_in_unit(u.nanometer), sB.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    V_A, V_B = sA.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond), sB.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    jumped = P_B.copy()   # one residue (the atoms of the last residue) moved 0.4 nm
    last = list(prmtop.topology.residues())[-1]
    jumped[[a.index for a in last.atoms()]] += np.array([0.4, 0.0, 0.0])
    vel = lambda ctx: ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)

    for label, build in variants:
        def make(pl):
            system, integ = build(pl)
            ctx = mm.Context(system, integ, CUDA, {"Precision": "mixed"})
            ctx.setPeriodicBoxVectors(*box); ctx.setPositions(P_A); ctx.setVelocities(V_A)
            return ctx, integ
        try:
            ctxF, integF = make(fixed); ctxS, integS = make(fixed)
            for c, i in ((ctxF, integF), (ctxS, integS)): i.step(30)   # the fixed schedule is mid-interval
            chk = ctxS.createCheckpoint()
            state_B = drv.getState(getPositions=True, getVelocities=True)
            def kick(name, replace, steps=2):
                ctxS.setStepCount(0)   # reference: lists rebuilt at its next evaluation, exact at the replaced positions
                for c in (ctxF, ctxS): replace(c)
                for k in range(steps):
                    v0 = vel(ctxS); integF.step(1); integS.step(1)
                    vF, vS = vel(ctxF), vel(ctxS)
                    ref = np.linalg.norm(masses * (vS - v0))
                    err = float(np.linalg.norm(masses * (vF - vS)) / max(ref, 1e-30)) if np.isfinite(vF).all() else float("inf")
                    check(f"replaced/{label}: {name}, step {k + 1} kick", err < TOL["replaced_kick"]["force"], f"relF {err:.3g}")
            def set_pos(P, V):   # positions replaced; velocities that belong to them (a mismatched pair makes the constraint kick dominate)
                def r(c): c.setPositions(P); c.setVelocities(V)
                return r
            kick("setPositions", set_pos(P_B, V_B))
            kick("setPositions, partial jump (one residue 0.4 nm)", set_pos(jumped, V_B))
            def set_state(c): c.setState(state_B)
            kick("setState", set_state)
            kick("setPositions after setPositions (step in between)", set_pos(P_A, V_A))
            kick("loadCheckpoint", lambda c: c.loadCheckpoint(chk))
            kick("step count rewound + setPositions", lambda c: (c.setStepCount(0), c.setPositions(P_B), c.setVelocities(V_B)))
        except Exception as ex:
            import traceback; traceback.print_exc()
            check(f"replaced/{label} raised", False, f"{type(ex).__name__}: {ex}")


# ------------------------------------------------------------------------------------------------------------------ api
def api():
    def two(periodic_ex=False, recip_group=-1, com=None):
        s = mm.System(); s.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(True)
        for _ in range(2):
            s.addParticle(12); nb.addParticle(0, 0.3, 0)
        nb.addException(0, 1, 1, 1, 0); nb.setExceptionsUsePeriodicBoundaryConditions(periodic_ex)
        nb.setReciprocalSpaceForceGroup(recip_group); s.addForce(nb)
        if com is not None:
            s.addForce(mm.CMMotionRemover(com))
        return s
    integ = mm.LangevinMiddleIntegrator(300, 1, 0.002); integ.setIntegrationForceGroups(2)
    _, fast = vroommnb.accelerate(two(), integ, list_tolerance="strict")
    check("api: integration force groups kept", fast.getIntegrationForceGroups() == 2, f"{fast.getIntegrationForceGroups()}")
    for com, want in ((1, 100), (None, 0), (50, 100), (200, 200)):   # at most every 100 steps (accelerate.COM_MIN_INTERVAL)
        _, fast = vroommnb.accelerate(two(com=com), mm.LangevinMiddleIntegrator(300, 1, 0.002), list_tolerance="strict")
        got = fast.getComFrequency() if hasattr(fast, "getComFrequency") else None
        check(f"api: center-of-mass frequency (System {com})", got == want, f"{got}")
    for label, s, kw in (("periodic exceptions", two(periodic_ex=True), {}),
                         ("separate reciprocal group", two(recip_group=1), {}),
                         ("invalid pair lists", two(), {"pair_lists": dict(skin=0.1, rebuild_every=10, prune_buffer=0.2, prune_every=5)})):
        before = mm.XmlSerializer.serialize(s)
        try:
            vroommnb.accelerate(s, None, **kw)
            check(f"api: refusal ({label})", False, "accepted")
        except Exception as ex:
            check(f"api: refusal leaves the System unchanged ({label})", before == mm.XmlSerializer.serialize(s), type(ex).__name__)


# --------------------------------------------------------------------------------------------- OpenMM's tests, ported
# accuracy floors: the default prolate splitting's own level (relative RMS force ~3e-4 against converged PME on real
# systems, about half of stock's default error there; energies offset by up to a few kJ/mol on 70k atoms). In tiny
# systems stock PME can be more accurate than that, so "within 2x stock" alone would demand more than the method gives.
ACC_F, ACC_E = TOL["accuracy_floor"]["force"], TOL["accuracy_floor"]["energy"]


def baseline(system, pos):
    """(converged stock PME, stock PME at its default tolerance), each (E, F): on Reference, except where Reference disagrees
    with stock CUDA (double) beyond [witness] outlier_force. OpenMM's Reference neighbor list misses pairs in some tilted
    boxes (e.g. the e2e far_exc seed 1078591222, relF 4e-3), and then stock CUDA is the baseline."""
    t0 = evaluate(tight(system), pos, REF); d0 = evaluate(system, pos, REF)
    tc = evaluate(tight(system), pos, CUDA, double=True)
    if float(np.linalg.norm(tc[1] - t0[1]) / np.linalg.norm(tc[1])) > TOL["witness"]["outlier_force"]:
        return tc, evaluate(system, pos, CUDA, double=True)
    return t0, d0


def stock_error(system, pos, base=None):
    """Stock PME at its default tolerance vs PME converged to 1e-6: (|dE|, relative RMS force), the accuracy yardstick."""
    (e0, f0), (e1, f1) = base or baseline(system, pos)
    return abs(e1 - e0), float(np.linalg.norm(f1 - f0) / np.linalg.norm(f0))


def compare_to_stock(name, system, conv, pos, plat):
    """Ours within 2x stock's own error (plus a small floor) against converged PME."""
    base = baseline(system, pos); e0, f0 = base[0]; e, f = evaluate(conv, pos, plat)
    se, sf = stock_error(system, pos, base)
    de = abs(e - e0); df = float(np.linalg.norm(f - f0) / np.linalg.norm(f0))
    check(name, np.isfinite(e) and de <= max(TOL["accuracy_floor"]["stock_factor"] * se, ACC_E) and df <= max(TOL["accuracy_floor"]["stock_factor"] * sf, ACC_F),
          f"dE {de:.3g} (stock {se:.3g})  relF {df:.3g} (stock {sf:.3g})")


def tight(system):
    s = mm.XmlSerializer.clone(system)
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setEwaldErrorTolerance(1e-6)
    return s


def openmm_ports():
    # testTriclinic: a charged pair at every lattice placement of a reduced triclinic box
    box = (mm.Vec3(3.2, 0, 0), mm.Vec3(1.0, 3.0, 0), mm.Vec3(-1.1, -0.5, 3.4))
    system = mm.System(); system.setDefaultPeriodicBoxVectors(*box)
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(False)
    for q in (1.0, -1.0):
        system.addParticle(1.0); nb.addParticle(q, 0.3, 0.5)
    system.addForce(nb)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, list_tolerance="strict")
    A = [np.array(v) for v in box]; p0 = np.array([1.3, 0.7, 2.2]); d = np.array([0.31, -0.42, 0.25])
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                pos = [p0, p0 + d + i * A[0] + j * A[1] + k * A[2]]
                compare_to_stock(f"openmm testTriclinic (PME): image ({i},{j},{k})", system, conv, pos, CUDA)

    # testPeriodicExceptions: a nonperiodic exception farther apart than half the box uses the raw separation
    system = mm.System(); system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(False)
    for _ in range(2):
        system.addParticle(1.0); nb.addParticle(0.0, 1.0, 0.0)
    nb.addException(0, 1, 1.0, 1.0, 0.0); system.addForce(nb)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, list_tolerance="strict")
    for x in (3.0, 1.0, 3.8):
        pos = [(0, 0, 0), (x, 0, 0)]
        e0, f0 = evaluate(system, pos, REF)
        for pname, plat in (("Reference", REF), ("CUDA", CUDA)):
            e, f = evaluate(conv, pos, plat)
            compare(f"openmm testPeriodicExceptions separation {x} {pname}", e, f, e0, f0, ftol=TOL["periodic_exceptions"]["force"], etol=TOL["periodic_exceptions"]["energy"])

    # testChangingParameters: random two-site molecules in a 20 nm box; change every 5th charge in place
    rng = np.random.default_rng(7); nmol = 300; L = 20.0
    system = mm.System(); system.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(False)
    pos = []
    for i in range(nmol):
        for q, sig, eps in ((-1.0, 0.2, 0.1), (1.0, 0.1, 0.1)) if i % 2 == 0 else ((-1.0, 0.2, 0.2), (1.0, 0.1, 0.2)):
            system.addParticle(1.0); nb.addParticle(q, sig, eps)
        while True:   # OpenMM's test places molecules at random; here no two sites closer than 0.3 nm (no clash for the cap)
            a = rng.random(3) * L; b = a + np.array([1.0, 0, 0])
            if all(np.linalg.norm(((p - x) + L / 2) % L - L / 2) > 0.3 for p in pos for x in (a, b)):
                break
        pos += [a, b]
        nb.addException(2 * i, 2 * i + 1, 0.0, 0.15, 0.0)
    system.addForce(nb)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, list_tolerance="strict")
    vf = [vroommnb.VroommNonbondedForce.cast(f) for f in conv.getForces() if vroommnb.VroommNonbondedForce.cast(f) is not None][0]
    ctx = mm.Context(conv, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"}); ctx.setPositions(pos)
    def ours():
        st = ctx.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(KJ)
    e0, f0 = evaluate(tight(system), pos, REF); e, f = ours(); se, sf = stock_error(system, pos)
    df = float(np.linalg.norm(f - f0) / np.linalg.norm(f0))
    check("openmm testChangingParameters: initial", abs(e - e0) <= max(TOL["accuracy_floor"]["stock_factor"] * se, ACC_E) and df <= max(TOL["accuracy_floor"]["stock_factor"] * sf, ACC_F),
          f"dE {abs(e - e0):.3g} (stock {se:.3g})  relF {df:.3g} (stock {sf:.3g})")
    for i in range(0, 2 * nmol, 5):
        q, sig, eps = nb.getParticleParameters(i); nb.setParticleParameters(i, 1.5 * q, sig, eps)
        qv, t = vf.getParticleParameters(i); vf.setParticleParameters(i, 1.5 * qv, t)
    vf.updateParametersInContext(ctx)
    e0, f0 = evaluate(tight(system), pos, REF); e, f = ours(); se, sf = stock_error(system, pos)
    df = float(np.linalg.norm(f - f0) / np.linalg.norm(f0))
    check("openmm testChangingParameters: after updateParametersInContext", abs(e - e0) <= max(TOL["accuracy_floor"]["stock_factor"] * se, ACC_E) and df <= max(TOL["accuracy_floor"]["stock_factor"] * sf, ACC_F),
          f"dE {abs(e - e0):.3g} (stock {se:.3g})  relF {df:.3g} (stock {sf:.3g})")

    # testReordering: positions come back as set, in a triclinic box with atoms spread far outside it
    system = mm.System(); system.setDefaultPeriodicBoxVectors(mm.Vec3(6, 0, 0), mm.Vec3(2.1, 6, 0), mm.Vec3(-1.5, -0.5, 6))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0)
    rng = np.random.default_rng(11); pos = (rng.random((200, 3)) - 0.5) * 20
    for _ in range(200):
        system.addParticle(1.0); nb.addParticle(0.0, 0.0, 0.0)
    system.addForce(nb)
    conv, _ = vroommnb.accelerate(system, None, list_tolerance="strict")
    ctx = mm.Context(conv, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"}); ctx.setPositions(pos)
    back = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    check("openmm testReordering: positions unchanged", float(np.abs(back - pos).max()) < TOL["reordering"]["position"], f"max {np.abs(back - pos).max():.2g}")

    # testTwoForces: two NonbondedForces either convert exactly or are refused with the System unchanged
    system = mm.System(); system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
    nb1 = mm.NonbondedForce(); nb2 = mm.NonbondedForce()
    for f, ps in ((nb1, ((-1.5, 1, 1.2), (0.5, 1, 1.0))), (nb2, ((0.4, 1.4, 0.5), (0.3, 1.8, 1.0)))):
        f.setNonbondedMethod(f.PME); f.setCutoffDistance(1.0)
        for q, s_, e_ in ps:
            f.addParticle(q, s_ * 0.3, e_)
    for _ in range(2):
        system.addParticle(1.0)
    nb2.setForceGroup(1); system.addForce(nb1); system.addForce(nb2)
    before = mm.XmlSerializer.serialize(system); pos = [(0, 0, 0), (0.5, 0, 0)]
    try:
        conv, _ = vroommnb.accelerate(system, None, list_tolerance="strict")
        e0, f0 = evaluate(tight(mm.XmlSerializer.deserialize(before)), pos, REF); e, f = evaluate(conv, pos, CUDA)
        compare("openmm testTwoForces: converted", e, f, e0, f0, ftol=TOL["two_forces"]["force"], etol=TOL["two_forces"]["energy"])
    except Exception as ex:
        check("openmm testTwoForces: refused, System unchanged", before == mm.XmlSerializer.serialize(system), type(ex).__name__)

    # testParameterOffsets: charge offsets follow the global parameter; LJ offsets are refused, System unchanged
    def offsets(lj):
        s_ = mm.System(); s_.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
        f = mm.NonbondedForce(); f.setNonbondedMethod(f.PME); f.setCutoffDistance(1.0); f.setUseDispersionCorrection(False)
        for q, sg, ep in ((0.0, 0.3, 0.5), (1.0, 0.25, 0.6), (-1.0, 0.35, 0.7), (0.5, 0.3, 0.8)):
            s_.addParticle(1.0); f.addParticle(q, sg, ep)
        f.addException(0, 3, 0.0, 1.0, 0.0); f.addException(2, 3, 0.5, 0.3, 1.5)
        f.addGlobalParameter("p1", 0.0)
        f.addParticleParameterOffset("p1", 0, 3.0, 0.1 if lj else 0.0, 0.5 if lj else 0.0)
        f.addExceptionParameterOffset("p1", 1, 0.5, 0.0, 0.0)
        s_.addForce(f); return s_
    pos = [(0.2 * i + 0.5, 0.3 * (i % 2) + 0.5, 0.5) for i in range(4)]
    s_ = offsets(False)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(s_), None, list_tolerance="strict")
    for p1 in (0.0, 0.5):
        st = tight(s_); c0 = mm.Context(st, mm.VerletIntegrator(1e-3), REF); c0.setPositions(pos); c0.setParameter("p1", p1)
        x0 = c0.getState(getEnergy=True, getForces=True)
        c1 = mm.Context(conv, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"}); c1.setPositions(pos); c1.setParameter("p1", p1)
        x1 = c1.getState(getEnergy=True, getForces=True)
        cs = mm.Context(mm.XmlSerializer.clone(s_), mm.VerletIntegrator(1e-3), REF); cs.setPositions(pos); cs.setParameter("p1", p1)
        xs = cs.getState(getEnergy=True, getForces=True)
        E = lambda x: x.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); F = lambda x: x.getForces(asNumpy=True).value_in_unit(KJ)
        se, sf = abs(E(xs) - E(x0)), float(np.linalg.norm(F(xs) - F(x0)) / np.linalg.norm(F(x0)))
        de, df = abs(E(x1) - E(x0)), float(np.linalg.norm(F(x1) - F(x0)) / np.linalg.norm(F(x0)))
        check(f"openmm testParameterOffsets: charge offsets, p1 = {p1}", de <= max(TOL["accuracy_floor"]["stock_factor"] * se, ACC_E) and df <= max(TOL["accuracy_floor"]["stock_factor"] * sf, ACC_F),
              f"dE {de:.3g} (stock {se:.3g})  relF {df:.3g} (stock {sf:.3g})")
    s_ = offsets(True); before = mm.XmlSerializer.serialize(s_)
    try:
        vroommnb.accelerate(s_, None, list_tolerance="strict")
        check("openmm testParameterOffsets: LJ offsets refused", False, "accepted")
    except Exception as ex:
        check("openmm testParameterOffsets: LJ offsets refused, System unchanged", before == mm.XmlSerializer.serialize(s_), type(ex).__name__)


# ---------------------------------------------------------------------------------------------------------- custom LJ
def custom_lj():
    """Custom LJ forms that must not be folded (they stay in OpenMM, same physics), and the bundled GPCR, which must be."""
    def base(n=2, L=4.0):
        s_ = mm.System(); s_.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(False)
        for _ in range(n):
            s_.addParticle(12.0); nb.addParticle(0.0, 0.3, 0.0)
        s_.addForce(nb); return s_
    cases = []
    s_ = base(); cn = mm.CustomNonbondedForce("1e-5/r^12-1e-3/r^6"); cn.setNonbondedMethod(cn.NoCutoff)
    [cn.addParticle([]) for _ in range(2)]; s_.addForce(cn); cases.append(("NoCutoff custom LJ", s_, [(0, 0, 0), (1.2, 0, 0)]))
    s_ = base(); cn = mm.CustomNonbondedForce("1e-5/r^12-1e-3/r^6"); cn.setNonbondedMethod(cn.CutoffNonPeriodic); cn.setCutoffDistance(1.0)
    [cn.addParticle([]) for _ in range(2)]; s_.addForce(cn); cases.append(("CutoffNonPeriodic custom LJ", s_, [(0, 0, 0), (3.6, 0, 0)]))
    s_ = base(); cn = mm.CustomNonbondedForce("k1*k2/r^6"); cn.addGlobalParameter("lambda", 1.0); cn.addComputedValue("k", "lambda")
    cn.setNonbondedMethod(cn.CutoffPeriodic); cn.setCutoffDistance(1.0); [cn.addParticle([]) for _ in range(2)]; s_.addForce(cn)
    cases.append(("computed value from a global parameter", s_, [(0, 0, 0), (0.5, 0, 0)]))
    s_ = base(); cn = mm.CustomNonbondedForce("10*step(r-0.75)*step(0.95-r)"); cn.setNonbondedMethod(cn.CutoffPeriodic); cn.setCutoffDistance(1.0)
    [cn.addParticle([]) for _ in range(2)]; s_.addForce(cn); cases.append(("shell-confined term", s_, [(0, 0, 0), (0.8, 0, 0)]))
    s_ = base(); cn = mm.CustomNonbondedForce("acoef(type1, type2)/r^12 - bcoef(type1, type2)/r^6;")
    cn.addPerParticleParameter("tag"); cn.addPerParticleParameter("type")
    cn.addTabulatedFunction("acoef", mm.Discrete2DFunction(2, 2, [0, 0, 0, 1e-5])); cn.addTabulatedFunction("bcoef", mm.Discrete2DFunction(2, 2, [0, 0, 0, 0]))
    cn.setNonbondedMethod(cn.CutoffPeriodic); cn.setCutoffDistance(1.0); cn.addParticle([0, 1]); cn.addParticle([0, 1]); s_.addForce(cn)
    cases.append(("table with the type in field 1", s_, [(0, 0, 0), (0.5, 0, 0)]))
    s_ = base(); cn = mm.CustomNonbondedForce("0.01/r^6"); cn.setNonbondedMethod(cn.CutoffPeriodic); cn.setCutoffDistance(1.0)
    cn.setForceGroup(3); [cn.addParticle([]) for _ in range(2)]; s_.addForce(cn)
    cases.append(("custom term in another force group", s_, [(0, 0, 0), (0.5, 0, 0)]))
    for label, system, pos in cases:
        e0, f0 = evaluate(system, pos, REF)
        try:
            conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, list_tolerance="strict")
        except Exception as ex:
            check(f"custom LJ: {label} (refused)", True, type(ex).__name__); continue
        for pname, plat in (("Reference", REF), ("CUDA", CUDA)):
            e, f = evaluate(conv, pos, plat)
            compare(f"custom LJ: {label} {pname}", e, f, e0, f0, ftol=TOL["custom_lj"]["force"], etol=TOL["custom_lj"]["energy"])
        if label == "custom term in another force group":
            g0 = mm.Context(system, mm.VerletIntegrator(1e-3), REF); g0.setPositions(pos)
            g1 = mm.Context(conv, mm.VerletIntegrator(1e-3), REF); g1.setPositions(pos)
            a = g0.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            b = g1.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            check("custom LJ: group 3 energy kept", abs(a - b) < TOL["custom_lj_group"]["energy_rel"] * max(1, abs(a)), f"{a:.6g} vs {b:.6g}")
    import lzma
    gp = os.path.join(EX, "gpcr", "system_hmr.xml.xz")
    if os.path.exists(gp):
        g = mm.XmlSerializer.deserialize(lzma.open(gp, "rt").read())
        conv, _ = vroommnb.accelerate(g, None, list_tolerance="strict")
        left = [type(f).__name__ for f in conv.getForces() if isinstance(f, (mm.CustomNonbondedForce, mm.NonbondedForce))]
        check("custom LJ: the GPCR example's CHARMM LJ is still folded", not left, f"left in OpenMM: {left}")


# ------------------------------------------------------------------------------------------------- more audit cases
def more():
    def base(L=4.0, q=(0.0, 0.0), eps=0.0, method=None):
        s_ = mm.System(); s_.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME if method is None else method); nb.setCutoffDistance(1.0)
        nb.setUseDispersionCorrection(False)
        for qi in q:
            s_.addParticle(12.0); nb.addParticle(qi, 0.3, eps)
        s_.addForce(nb); return s_, nb

    def refused(label, system, **kw):
        before = mm.XmlSerializer.serialize(system)
        try:
            vroommnb.accelerate(system, None, list_tolerance="strict", **kw)
            check(f"more: {label} refused", False, "accepted")
        except Exception as ex:
            check(f"more: {label} refused, System unchanged", before == mm.XmlSerializer.serialize(system), type(ex).__name__)

    # B06: reciprocal-only NonbondedForce
    s_, nb = base(eps=1.0); nb.setIncludeDirectSpace(False); refused("setIncludeDirectSpace(False)", s_)

    # B13: a custom term whose fit samples are not finite stays in OpenMM (same energy)
    s_, nb = base(); cn = mm.CustomNonbondedForce("sqrt(r-0.4)"); cn.setNonbondedMethod(cn.CutoffPeriodic); cn.setCutoffDistance(1.0)
    [cn.addParticle([]) for _ in range(2)]; s_.addForce(cn); pos = [(0, 0, 0), (0.8, 0, 0)]
    e0, f0 = evaluate(s_, pos, REF); conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(s_), None, list_tolerance="strict")
    e, f = evaluate(conv, pos, REF); compare("more: non-finite fit samples (custom term kept)", e, f, e0, f0, ftol=TOL["nonfinite_fit"]["force"], etol=TOL["nonfinite_fit"]["energy"])

    # B19: a 12-6 CustomBondForce on an exception pair in another force group is not folded (its group energy survives)
    s_, nb = base(); nb.addException(0, 1, 0.0, 1.0, 0.0)
    cb = mm.CustomBondForce("4*eps*((sig/r)^12-(sig/r)^6)"); cb.addPerBondParameter("sig"); cb.addPerBondParameter("eps")
    cb.addBond(0, 1, [0.3, 0.5]); cb.setForceGroup(3); s_.addForce(cb); pos = [(0, 0, 0), (0.8, 0, 0)]
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(s_), None, list_tolerance="strict")
    g = lambda sy: (lambda c: (c.setPositions(pos), c.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))[1])(
        mm.Context(sy, mm.VerletIntegrator(1e-3), REF))
    a, b = g(s_), g(conv); check("more: 1-4 bond force in group 3 keeps its group", abs(a - b) < TOL["bond_group"]["energy_abs"] + TOL["bond_group"]["energy_rel"] * abs(a), f"{a:.6g} vs {b:.6g}")

    # B22: erfc split (prolate=False), pure exclusion of charged sites just beyond the cutoff
    s_, nb = base(q=(1.0, -1.0)); nb.addException(0, 1, 0.0, 1.0, 0.0); nb.setPMEParameters(2.0, 28, 28, 28)
    pos = [(1.0, 1.0, 1.0), (2.1, 1.0, 1.0)]
    e0, f0 = evaluate(s_, pos, REF)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(s_), None, list_tolerance="strict", prolate=False)
    for pname, plat in (("Reference", REF), ("CUDA", CUDA)):
        e, f = evaluate(conv, pos, plat); compare(f"more: erfc exclusion beyond the cutoff {pname}", e, f, e0, f0, ftol=TOL["erfc_exclusion"]["force"], etol=TOL["erfc_exclusion"]["energy"])

    # B15 / B35: native index bounds raise instead of touching memory
    vf = vroommnb.VroommNonbondedForce(1.0, 1.0, 0.0)
    for label, call in (("setExceptionChargeProd(-1)", lambda: vf.setExceptionChargeProd(-1, 1.0)),
                        ("getExceptionChargeProd(5)", lambda: vf.getExceptionChargeProd(5)),
                        ("getGlobalParameterName(3)", lambda: vf.getGlobalParameterName(3)),
                        ("getHybridLambdaParameter(3)", lambda: vf.getHybridLambdaParameter(3))):
        try:
            call(); check(f"more: bounds {label}", False, "no exception")
        except Exception as ex:
            check(f"more: bounds {label} raises", True, type(ex).__name__)

    # B03 / B32: tile lists sized far too small grow and stay exact (strict and fixed-interval)
    system, x = lj_fluid(((3.4, 0, 0), (0, 3.4, 0), (0, 0, 3.4)), 230, 5)
    e0, f0 = evaluate(system, x, REF)
    for pl in ("strict", dict(skin=0.3, rebuild_every=20, prune_buffer=0.05, prune_every=5)):
        conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, pair_lists=pl)
        e, f = evaluate(conv, x, CUDA, env={"VROOMMNB_TILE_CAP": "0.05"})
        compare(f"more: tile-list overflow recovers ({'strict' if pl == 'strict' else 'fixed'})", e, f, e0, f0, ftol=TOL["tile_overflow"]["force"], etol=TOL["tile_overflow"]["energy"])

    # ATM-style: a fixed-interval Context evaluated again and again without steps, positions copied in each time, stays exact
    inpcrd = app.AmberInpcrdFile(os.path.join(EX, "input.inpcrd"))
    prmtop = app.AmberPrmtopFile(os.path.join(EX, "input.prmtop"), periodicBoxVectors=inpcrd.boxVectors)
    stock = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1 * u.nanometer, constraints=app.HBonds)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(stock), None, pair_lists=dict(skin=0.3, rebuild_every=40, prune_buffer=0.02, prune_every=6))
    drive = mm.Context(mm.XmlSerializer.clone(stock), mm.LangevinMiddleIntegrator(300, 1, 0.002), REF)
    drive.setPositions(inpcrd.positions); mm.LocalEnergyMinimizer.minimize(drive, maxIterations=100); drive.setVelocitiesToTemperature(300, 1)
    inner = mm.Context(conv, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"}); worst = 0.0
    for k in range(30):
        drive.getIntegrator().step(5)
        p = drive.getState(getPositions=True).getPositions(); inner.setPositions(p)
        st = inner.getState(getForces=True); e0_, f0_ = evaluate(conv, p, REF)
        worst = max(worst, float(np.linalg.norm(st.getForces(asNumpy=True).value_in_unit(KJ) - f0_) / np.linalg.norm(f0_)))
    check("more: unstepped evaluations (ATM-style) stay exact", worst < TOL["unstepped"]["force"], f"worst relF {worst:.2g}")


def charged_boxes():
    """Charged liquids (random charges, LJ, a switch) in tilted, rhombic-dodecahedron and truncated-octahedron boxes (OpenMM's
    reduced forms) and the e2e suite's strongly tilted far_exc seed: ours within the yardstick of converged stock PME. The
    seed is the case where OpenMM's Reference platform is the outlier (see baseline)."""
    s2, s6 = math.sqrt(2), math.sqrt(6)
    shapes = {"rect": (3.6, [(3.6, 0, 0), (0, 3.96, 0), (0, 0, 3.24)]),
              "tilted": (3.6, [(3.6, 0, 0), (-1.8, 3.6, 0), (-1.8, -0.9, 3.6)]),
              "dodecahedron": (4.4, [(4.4, 0, 0), (0, 4.4, 0), (2.2, 2.2, s2 * 2.2)]),
              "truncated octahedron": (4.4, [(4.4, 0, 0), (4.4 / 3, 2 * s2 * 4.4 / 3, 0), (-4.4 / 3, s2 * 4.4 / 3, s6 * 4.4 / 3)])}
    for name, (_, box) in shapes.items():
        rng = np.random.default_rng(11); H = np.array(box); N = int(30 * abs(np.linalg.det(H))); k = math.ceil(N ** (1 / 3))
        g = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)[rng.permutation(k ** 3)[:N]]
        pos = [mm.Vec3(*p) for p in ((g + 0.5 + rng.uniform(-0.1, 0.1, g.shape)) / k) @ H]
        q = rng.normal(0, 0.4, N); q -= q.mean()
        system = mm.System(); system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*b) for b in box])
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.9)
        nb.setUseDispersionCorrection(False)
        for i in range(N): system.addParticle(1.0); nb.addParticle(q[i], 0.25, 0.4)
        system.addForce(nb)
        conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, pair_lists="strict")
        compare_to_stock(f"charged liquid in a {name} box (N={N}), default influence", system, conv, pos, CUDA)
    saved, sys.argv = sys.argv, ["x"]
    try:
        import test_e2e_forces as E2E
    finally:
        sys.argv = saved
    sp = E2E.build_ok(np.random.default_rng(1078591222), "far_exc", 1500)
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(sp.system), None, pair_lists="strict")
    compare_to_stock("e2e far_exc seed 1078591222 (tilted, charged, far exceptions)", sp.system, conv, sp.pos, CUDA)


for case in (enumeration, smallbox, coincident, replaced, replaced_integrators, api, openmm_ports, custom_lj, charged_boxes, more):
    try:
        case()
    except Exception as ex:
        import traceback; traceback.print_exc()
        check(f"{case.__name__} raised", False, f"{type(ex).__name__}: {ex}")
print(f"{checks - len(failures)} / {checks} passed", flush=True)
if failures:
    print("FAILED:", *failures, sep="\n  ")
    sys.exit(1)
