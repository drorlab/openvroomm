"""Thermostat / barostat ensemble tests of the accelerated system (VroommNonbondedForce + FastLMI) against stock OpenMM,
with physical_validation.  Statistical, SLOW.  Pass/fail.

usage: python test_ensemble.py [--quick] [--ns 2] [--membrane DIR] [--membrane-ps 1000] [--skip-membrane] [--workers 4] [--out DIR]
  needs: physical_validation (pip install --no-deps -r tests/requirements.txt; plus scipy, matplotlib, pymbar, numexpr, jax -- never PyPI's openmm
         into the venv that carries the patched openmm wheel); without it the test exits 77 (SKIP)

System: 1157 TIP3P waters (3471 atoms, 3.3 nm box, PME 0.9 nm, rigid), 2 fs, LangevinMiddle (friction 1/ps) /
FastLMI, CMMotionRemover(100) in stock and FastLMI's comFrequency=100.  Samples every 2 ps after equilibration.  The
accelerated side uses accelerate()'s default fixed-interval lists.  Stock OpenMM runs through the same checks as a control.

Thresholds (tests/tolerances.toml [ensemble]; fixed before running; a pass at these means "no deviation beyond 3 sigma", reported with the sigma/p value):
  NVT  kinetic energy (physical_validation.kinetic_energy.distribution, non-strict): the estimated T(mu) and T(sigma) both
       within 3 standard deviations of the target, at 300 K and 306 K
  NVT  physical_validation.ensemble.check on the potential energy of the 300 K / 306 K pair: |quantiles| < 3
  COM  FastLMI removes the center-of-mass velocity at the start of step 100n+1 (the stock remover is the control): one step
       after a removal the COM velocity of every sample is < 0.35 of the thermal value sqrt(kT/M) (one Langevin step re-injects
       0.063 rms per component; max over 600 values ~ 0.2), and the mean is < 1/3 of the mean just before the removal
  NPT  MonteCarloBarostat (frequency 25): ensemble.check of the volume (and potential energy) for (300 K, 1 bar) vs
       (300 K, 250 bar) and (300 K, 1 bar) vs (306 K, 1 bar): |quantiles| < 3
  NPT  mean volume at (300 K, 1 bar), accelerated vs stock: |z| < 3 (block standard errors)
  NPT  barostat acceptance rate (box changes per 25-step attempt), accelerated vs stock: |difference| < 0.02
  membrane (--membrane DIR, e.g. the bundled HCAR2 GPCR example, its MonteCarloMembraneBarostat, 4 fs): mean xy area and z length, accelerated vs stock:
       |z| < 3 with block standard errors, and each standard error < 0.5 percent of the mean (else the run is
       too short to mean anything, reported as FAIL "underpowered")
Full: 2 ns per NVT run, 2.7 ns per NPT run, 800 ps membrane runs (1000 default) -- about an hour on an L4.
--extra BASELINE_DIR (after a full run; takes its water_runs.json): the extras --
  resolution  INFO lines: every statistic as estimate +- error vs expectation (kinetic T, <PE> and <V> accelerated - stock
              with their temperature/pressure equivalents), so a pass reads "any deviation < X"
  control     positive control: accelerate(..., pair_lists=BAD_LISTS) (skin 0.05 nm, rebuild every 100 steps) through the NVT
              KE / ensemble checks, INFO only: at this size the checks do not flag even these lists (forces 300x worse
              than default), which bounds what a pass of the NVT checks can say about list errors
  NVE         physical_validation.integrator.convergence on NVE water (friction 0, switched LJ) at 0.5/1/2/4 fs for stock,
              strict lists and default lists (lists recorded per dt): max deviation from dt^2 scaling of the energy
              fluctuation, INFO only (stock fails physical_validation's suggested < 0.3 too at this size)
dt is 2 fs (rigid TIP3P water, no HMR); the membrane runs use the system's 4 fs HMR step.
--quick: 0.4 ns per water run, no membrane run (nor without --membrane) (a smoke test of the machinery; low power, same thresholds).
Exits nonzero on any failure.
"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np
import openmm as mm, openmm.unit as u
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tests/, for tolerances
import tolerances

BOLTZ = 0.0083144626181532
CUDA = None
DT_WATER = 0.002
SAMPLE_PS = 2.0
COM_FREQ = 100
failures, checks = [], 0
TOL = tolerances.load("ensemble")
SIG = TOL["sigmas"]["value"]


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def water_box(L=3.3, cutoff=0.9):
    cache = f"/tmp/ovm_water_box_{L}.xml"
    import openmm.app as app
    ff = app.ForceField("amber14/tip3p.xml")
    m = app.Modeller(app.Topology(), [])
    m.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(L, L, L) * u.nanometer)
    system = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    if os.path.exists(cache):
        return system, mm.XmlSerializer.deserialize(open(cache).read())
    integ = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(m.positions); mm.LocalEnergyMinimizer.minimize(ctx); ctx.setVelocitiesToTemperature(300, 1)
    integ.step(5000)
    st = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=True)
    open(cache, "w").write(mm.XmlSerializer.serialize(st))
    return system, st


def blocks(x, nb=10):
    b = np.array_split(np.asarray(x, float), nb)
    return float(np.mean(x)), float(np.std([v.mean() for v in b], ddof=1) / np.sqrt(nb))


# --------------------------------------------------------------------------------------------------------- the runs
def run_job(job):
    """One simulation (in its own process).  job: kind water|membrane, impl stock|accel, T (K), P (bar), npt, ps, equil_ps, seed."""
    import vroommnb, fastlmi   # noqa: F401  (loads the plugins)
    t0 = time.time()
    plat = mm.Platform.getPlatformByName("CUDA")
    if job["kind"] == "water":
        system, state = water_box(); dt = DT_WATER
        system = mm.XmlSerializer.clone(system)
        for i in reversed(range(system.getNumForces())):
            if isinstance(system.getForce(i), mm.CMMotionRemover):
                system.removeForce(i)
        system.addForce(mm.CMMotionRemover(COM_FREQ))
        if job["npt"]:
            b = mm.MonteCarloBarostat(job["P"] * u.bar, job["T"] * u.kelvin, 25); b.setRandomNumberSeed(job["seed"] + 100)
            system.addForce(b)
        T = job["T"]
    else:
        d = job["dir"]
        system = mm.XmlSerializer.deserialize(open(d + "/system_hmr.xml").read())
        state = mm.XmlSerializer.deserialize(open(d + "/equilibrated_state.xml").read()); dt = 0.004
        for f in system.getForces():
            if isinstance(f, mm.MonteCarloMembraneBarostat):
                f.setRandomNumberSeed(job["seed"] + 100); T = f.getDefaultTemperature().value_in_unit(u.kelvin)
    ncons = system.getNumConstraints(); natoms = system.getNumParticles()
    integ = mm.LangevinMiddleIntegrator(T, job.get("friction", 1.0), job.get("dt", dt)); dt = job.get("dt", dt)
    integ.setRandomNumberSeed(job["seed"]); integ.setConstraintTolerance(1e-6)
    lists = None
    if job["impl"] in ("accel", "bad", "strict"):
        kw = dict(list_tolerance="strict") if job["impl"] == "strict" else dict(pair_lists=job["lists"]) if job["impl"] == "bad" else {}
        system, integ = vroommnb.accelerate(system, integ, box=state, **kw)
        vf = [f for f in system.getForces() if f.__class__.__name__ == "VroommNonbondedForce"][0]
        lists = dict(mode=vf.getPairListMode(), skin=vf.getPairListSkin(), rebuild_every=vf.getPairListRebuildEvery(),
                     prune_buffer=vf.getPairListPruneBuffer(), prune_every=vf.getPairListPruneEvery())
        print(f"{job['impl']} {job['kind']} T={job.get('T')} dt={dt}: pair lists {lists}", flush=True)
        assert type(integ).__module__.split(".")[0] != "openmm", "FastLMI not used"
    ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors()); ctx.setPositions(state.getPositions())
    ctx.setVelocitiesToTemperature(T, job["seed"])
    npt = job["npt"]
    chunk = 25 if npt else 500
    per_sample = int(SAMPLE_PS / dt)
    attempts = accepted = 0
    last = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))

    def advance(nsteps, count):
        nonlocal attempts, accepted, last
        for _ in range(nsteps // chunk):
            integ.step(chunk)
            if npt:
                V = np.array(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
                if count:
                    attempts += 1; accepted += int(not np.allclose(V, last, atol=1e-12))
                last = V
    advance(int(job["equil_ps"] / dt) // chunk * chunk, False)
    ke, pe, vol, box, vcom, vcom_after = [], [], [], [], [], []
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(natoms)])
    mtot = masses.sum()
    nvt_water = job["kind"] == "water" and not npt

    def com_velocity():
        v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        return ((masses[:, None] * v).sum(axis=0) / mtot).tolist()
    for k in range(int(job["ps"] / SAMPLE_PS)):
        if nvt_water:   # FastLMI/CMMotionRemover act at the start of step 100n+1: sample at step 1000k (before) and 1000k+1 (after)
            integ.step(per_sample if k == 0 else per_sample - 1)
        else:
            advance(per_sample // chunk * chunk, True)
        s = ctx.getState(getEnergy=True)
        ke.append(s.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)); pe.append(s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        b = np.array(s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)); box.append(b); vol.append(abs(np.linalg.det(b)))
        if nvt_water:
            vcom.append(com_velocity()); integ.step(1); vcom_after.append(com_velocity())
    return dict(job=job, ke=ke, pe=pe, vol=vol, box=np.array(box).tolist(), vcom=np.array(vcom).tolist(), vcom_after=np.array(vcom_after).tolist(), mtot=float(mtot),
                natoms=natoms, ncons=ncons, lists=lists, T=T, dt=dt, attempts=attempts, accepted=accepted, wall=time.time() - t0)


# ---------------------------------------------------------------------------------------------------------- analysis
def pv_data(r, ens):
    import physical_validation as pv
    units = pv.data.UnitData(kb=BOLTZ, energy_str="kJ/mol", energy_conversion=1.0, length_str="nm", length_conversion=1.0,
                             volume_str="nm^3", volume_conversion=1.0, temperature_str="K", temperature_conversion=1.0,
                             pressure_str="bar", pressure_conversion=1.0, time_str="ps", time_conversion=1.0)
    j = r["job"]; V = float(np.mean(r["vol"]))
    e = (pv.data.EnsembleData("NPT", natoms=r["natoms"], pressure=j["P"], temperature=j["T"]) if ens == "NPT"
         else pv.data.EnsembleData("NVT", natoms=r["natoms"], volume=V, temperature=j["T"]))
    s = pv.data.SystemData(natoms=r["natoms"], nconstraints=r["ncons"], ndof_reduction_tra=3, ndof_reduction_rot=0)
    ke, pe = np.array(r["ke"]), np.array(r["pe"])
    o = pv.data.ObservableData(kinetic_energy=ke, potential_energy=pe, total_energy=ke + pe, volume=np.array(r["vol"]))
    return pv.data.SimulationData(units=units, ensemble=e, system=s, observables=o, dt=SAMPLE_PS)


def analyse_water(R, ns):
    import physical_validation as pv
    key = lambda impl, npt, T, P: R[(impl, npt, T, P)]
    for impl in ("stock", "accel"):
        tag = "OpenMM control" if impl == "stock" else "accelerated"
        for T in (300, 306):
            r = key(impl, False, T, 1)
            try:
                d = pv.kinetic_energy.distribution(pv_data(r, "NVT"), strict=False, verbosity=0, bootstrap_seed=1)
                check(f"NVT KE distribution {tag} {T} K ({len(r['ke'])} samples)", abs(d[0]) < SIG and abs(d[1]) < SIG,
                      f"T(mu) off by {d[0]:+.2f} sigma, T(sigma) off by {d[1]:+.2f} sigma (< {SIG})")
            except Exception as ex:
                check(f"NVT KE distribution {tag} {T} K", False, f"{type(ex).__name__}: {ex}")
        try:
            q = pv.ensemble.check(pv_data(key(impl, False, 300, 1), "NVT"), pv_data(key(impl, False, 306, 1), "NVT"), verbosity=0, bootstrap_seed=1)
            check(f"NVT ensemble (potential energy, 300/306 K) {tag}", all(abs(x) < SIG for x in q), f"quantiles {np.round(q, 2).tolist()} (< {SIG})")
        except Exception as ex:
            check(f"NVT ensemble {tag}", False, f"{type(ex).__name__}: {ex}")
        for label, other in (("1 bar / 250 bar", (300, 250)), ("300 K / 306 K", (306, 1))):
            try:
                q = pv.ensemble.check(pv_data(key(impl, True, 300, 1), "NPT"), pv_data(key(impl, True, *other), "NPT"), verbosity=0, bootstrap_seed=1)
                check(f"NPT ensemble (volume, {label}) {tag}", all(abs(x) < SIG for x in q), f"quantiles {np.round(q, 2).tolist()} (< {SIG})")
            except Exception as ex:
                check(f"NPT ensemble {label} {tag}", False, f"{type(ex).__name__}: {ex}")
    # COM velocity of FastLMI (NVT, 300 K): zeroed at the start of step 100n+1, so one step after the sample before it
    r = key("accel", False, 300, 1)
    thermal = np.sqrt(BOLTZ * 300 / r["mtot"]); vb = np.abs(np.array(r["vcom"])) / thermal; va = np.abs(np.array(r["vcom_after"])) / thermal
    check("COM velocity one step after FastLMI's removal (thermal units)", va.max() < TOL["com_velocity"]["max"] and vb.mean() > TOL["com_velocity"]["ratio"] * va.mean(),
          f"max {va.max():.3f} (< {TOL['com_velocity']['max']}; one thermostat step re-injects 0.063 rms per component), mean {va.mean():.3f}; "
          f"just before removal mean {vb.mean():.3f}, max {vb.max():.2f}  ({len(va)} samples)")
    sa = np.abs(np.array(key("stock", False, 300, 1)["vcom_after"])) / thermal
    check("COM velocity of the stock control (CMMotionRemover(100)), informational", True, f"mean {sa.mean():.3f} max {sa.max():.3f} thermal units one step after sampling")
    # NPT volume and acceptance
    a, s = key("accel", True, 300, 1), key("stock", True, 300, 1)
    (ma, ea), (ms, es) = blocks(a["vol"]), blocks(s["vol"])
    z = (ma - ms) / np.hypot(ea, es)
    check("NPT mean volume 300 K 1 bar, accelerated vs stock", abs(z) < SIG, f"{ma:.4f} +- {ea:.4f} vs {ms:.4f} +- {es:.4f} nm^3, z {z:+.2f} (< {SIG})")
    for T, P in ((300, 1), (300, 250), (306, 1)):
        ra, rs = (key("accel", True, T, P)["accepted"] / key("accel", True, T, P)["attempts"],
                  key("stock", True, T, P)["accepted"] / key("stock", True, T, P)["attempts"])
        check(f"NPT barostat acceptance {T} K {P} bar, accelerated vs stock", abs(ra - rs) < TOL["acceptance"]["value"], f"{ra:.4f} vs {rs:.4f} (diff {ra - rs:+.4f}, < {TOL['acceptance']['value']})")


def analyse_membrane(R):
    out = {}
    for impl in ("stock", "accel"):
        b = np.array(R[impl]["box"])
        out[impl] = {"area": blocks(b[:, 0, 0] * b[:, 1, 1], 5), "lz": blocks(b[:, 2, 2], 5), "vol": blocks(R[impl]["vol"], 5),
                     "acc": R[impl]["accepted"] / max(R[impl]["attempts"], 1)}
    for q, label in (("area", "xy area (nm^2)"), ("lz", "z length (nm)")):
        (ma, ea), (ms, es) = out["accel"][q], out["stock"][q]
        z = (ma - ms) / np.hypot(ea, es); power = max(ea / ma, es / ms)
        check(f"membrane NPT mean {label}, accelerated vs stock", abs(z) < SIG and power < TOL["membrane_power"]["value"],
              f"{ma:.4f} +- {ea:.4f} vs {ms:.4f} +- {es:.4f}, z {z:+.2f} (< {SIG}); relSE {power * 100:.2f}% (< 0.5%"
              f"{'' if power < TOL['membrane_power']['value'] else ': UNDERPOWERED'})")
    check("membrane barostat acceptance (informational)", True, f"accelerated {out['accel']['acc']:.3f} vs stock {out['stock']['acc']:.3f}")


# ------------------------------------------------------------------------------------------------- extras: NVE, control
def run_nve(job):
    """NVE water (friction 0), constant of motion = total energy, sampled every 0.02 ps.  impl: stock | strict | default."""
    import vroommnb, fastlmi   # noqa: F401
    system, state = water_box(); dt = job["dt"]
    system = mm.XmlSerializer.clone(system)
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), mm.CMMotionRemover):
            system.removeForce(i)
    for f in system.getForces():   # a force switched to zero at the cutoff: a hard cutoff makes the energy error ~dt, not dt^2
        if isinstance(f, mm.NonbondedForce):
            f.setUseSwitchingFunction(True); f.setSwitchingDistance(0.8); f.setEwaldErrorTolerance(1e-5)
    integ = mm.LangevinMiddleIntegrator(300, 0.0, dt); integ.setConstraintTolerance(1e-6)
    lists = None
    if job["impl"] != "stock":
        kw = dict(list_tolerance="strict") if job["impl"] == "strict" else {}
        system, integ = vroommnb.accelerate(system, integ, box=state, **kw)
        vf = [f for f in system.getForces() if f.__class__.__name__ == "VroommNonbondedForce"][0]
        lists = dict(mode=vf.getPairListMode(), skin=vf.getPairListSkin(), rebuild_every=vf.getPairListRebuildEvery(),
                     prune_buffer=vf.getPairListPruneBuffer(), prune_every=vf.getPairListPruneEvery())
        print(f"NVE {job['impl']} dt={dt * 1000:g} fs: pair lists {lists}", flush=True)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors()); ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    ctx.applyConstraints(1e-8); ctx.applyVelocityConstraints(1e-8)
    per = max(1, int(round(0.02 / dt))); E = []
    for _ in range(int(job["ps"] / (per * dt))):
        integ.step(per)
        s = ctx.getState(getEnergy=True)
        E.append((s.getPotentialEnergy() + s.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
    return dict(job=job, E=E, lists=lists, dt=dt, per=per)


def safe_nve(job):
    try:
        return run_nve(job)
    except Exception as ex:
        return dict(job=job, error=f"{type(ex).__name__}: {str(ex)[:160]}")


def safe_job(job):
    try:
        return run_job(job)
    except Exception as ex:
        return dict(job=job, error=f"{type(ex).__name__}: {str(ex)[:160]}")


def analyse_nve(results):
    import physical_validation as pv
    for impl in sorted({r["job"]["impl"] for r in results}):
        rs = sorted([r for r in results if r["job"]["impl"] == impl], key=lambda r: r["dt"])
        sims = []
        for r in rs:
            o = pv.data.ObservableData(constant_of_motion=np.array(r["E"]))
            sims.append(pv.data.SimulationData(observables=o, dt=r["dt"] * 1000))   # fs
        dev = pv.integrator.convergence(sims, verbose=False)
        fl = []
        for r in rs:
            E = np.array(r["E"]); t = np.arange(len(E)) * 0.02
            fl.append(float(np.std(E - np.polyval(np.polyfit(t, E, 1), t))))
        dts = np.array([r["dt"] for r in rs]); fl = np.array(fl)
        expo = np.diff(np.log(fl)) / np.diff(np.log(dts))
        lists = "; ".join(f"{r['dt'] * 1000:g} fs: skin {r['lists']['skin']:.3g} every {r['lists']['rebuild_every']}, buffer "
                          f"{r['lists']['prune_buffer']:.3g} every {r['lists']['prune_every']}" for r in rs if r["lists"])
        # informational: stock fails it too at this size
        print(f"INFO  integrator convergence (NVE water, energy fluctuation ~ dt^2) {impl}: "
              f"max deviation from dt^2 scaling {dev:.3f} (physical_validation suggests < 0.3); rms fluctuation {fl.round(4).tolist()} kJ/mol at dt "
              f"{(dts * 1000).tolist()} fs; local exponents {expo.round(2).tolist()} (ideal 2)" + (f"; lists: {lists}" if lists else ""))


def analyse_control(R, bad):
    """Positive control: deliberately thin lists must be flagged by the same checks."""
    import physical_validation as pv
    key = lambda T: bad[T]
    flagged = []
    for T in (300, 306):
        r = key(T); d = pv.kinetic_energy.distribution(pv_data(r, "NVT"), strict=False, verbosity=0, bootstrap_seed=1)
        dg = pv.kinetic_energy.distribution(pv_data(R[("accel", False, T, 1)], "NVT"), strict=False, verbosity=0, bootstrap_seed=1)
        # flagged only where the default-lists run is not (otherwise the flag is the baseline's own offset, not the lists)
        flagged.append(any(abs(x) >= SIG for x in d) and all(abs(x) < SIG for x in dg))
        print(f"INFO  default-lists run {T} K: T(mu) {dg[0]:+.2f} sigma, T(sigma) {dg[1]:+.2f} sigma", flush=True)
        print(f"INFO  positive control {T} K bad lists {r['lists']}: KE T(mu) off by {d[0]:+.2f} sigma, T(sigma) off by {d[1]:+.2f} sigma", flush=True)
    q = pv.ensemble.check(pv_data(key(300), "NVT"), pv_data(key(306), "NVT"), verbosity=0, bootstrap_seed=1)
    flagged.append(not all(abs(x) < SIG for x in q))
    print(f"INFO  positive control NVT ensemble quantiles {np.round(q, 2).tolist()}", flush=True)
    for T in (300, 306):
        good, b = R[("accel", False, T, 1)], key(T)
        (mg, eg), (mb, eb) = blocks(good["pe"]), blocks(b["pe"]); (kg, kge), (kb, kbe) = blocks(good["ke"]), blocks(b["ke"])
        print(f"INFO  positive control {T} K: <PE> bad {mb:.1f}+-{eb:.1f} vs default lists {mg:.1f}+-{eg:.1f} kJ/mol; "
              f"<KE> bad {kb:.1f}+-{kbe:.1f} vs {kg:.1f}+-{kge:.1f}", flush=True)
    # informational: at water-box size these checks do not resolve even a list error 300x the default's (passes both ways)
    print("INFO  positive control (deliberately thin pair lists vs the NVT checks): flagged " + str(flagged) + " (KE300, KE306, "
          "ensemble)" + ("" if any(flagged) else " -- not flagged: the checks cannot resolve this list error at this size"), flush=True)


def resolution(R):
    """Resolution of every statistical test: estimate +- error vs expectation (INFO lines)."""
    for impl in ("stock", "accel"):
        for T in (300, 306):
            r = R[(impl, False, T, 1)]; ndof = 3 * r["natoms"] - r["ncons"] - 3
            Tk = 2 * np.array(r["ke"]) / (ndof * BOLTZ); m, e = blocks(Tk)
            print(f"INFO  resolution NVT {impl} {T} K: kinetic T {m:.3f} +- {e:.3f} K (target {T}; deviation {m - T:+.3f} K = {(m - T) / e:+.1f} se)", flush=True)
    dpdT = (blocks(R[("stock", False, 306, 1)]["pe"])[0] - blocks(R[("stock", False, 300, 1)]["pe"])[0]) / 6
    for T in (300, 306):
        (ma, ea), (ms, es) = blocks(R[("accel", False, T, 1)]["pe"]), blocks(R[("stock", False, T, 1)]["pe"])
        d, se = ma - ms, np.hypot(ea, es)
        print(f"INFO  resolution NVT <PE> accel - stock at {T} K: {d:+.1f} +- {se:.1f} kJ/mol = {d / dpdT:+.3f} +- {se / abs(dpdT):.3f} K equivalent "
              f"(dU/dT {dpdT:.1f} kJ/mol/K; PE std {np.std(R[('stock', False, T, 1)]['pe']):.0f})", flush=True)
    sv = {k: blocks(R[("stock", True) + k]["vol"])[0] for k in ((300, 1), (300, 250))}
    dVdP = (sv[(300, 250)] - sv[(300, 1)]) / 249.0
    for (T, P) in ((300, 1), (300, 250), (306, 1)):
        (ma, ea), (ms, es) = blocks(R[("accel", True, T, P)]["vol"]), blocks(R[("stock", True, T, P)]["vol"])
        d, se = ma - ms, np.hypot(ea, es)
        print(f"INFO  resolution NPT <V> accel - stock at {T} K {P} bar: {d:+.4f} +- {se:.4f} nm^3 ({100 * d / ms:+.3f}% +- {100 * se / ms:.3f}%) = "
              f"{d / dVdP:+.1f} +- {abs(se / dVdP):.1f} bar equivalent (dV/dP {dVdP * 1000:.3f} 1e-3 nm^3/bar)", flush=True)


BAD_LISTS = dict(skin=0.05, rebuild_every=100, prune_buffer=0.02, prune_every=50)


def extras(a, t0):
    res = json.load(open(os.path.join(a.extra, "water_runs.json")))
    R = {(r["job"]["impl"], r["job"]["npt"], r["job"]["T"], r["job"]["P"]): r for r in res}
    ns = res[0]["job"]["ps"] / 1000 if not res[0]["job"]["npt"] else 2.0
    ctx = mp.get_context("spawn")
    bj = [dict(kind="water", impl="bad", T=T, P=1, npt=False, ps=R[("accel", False, T, 1)]["job"]["ps"], equil_ps=20, seed=70 + T, lists=BAD_LISTS) for T in (300, 306)]
    with ctx.Pool(a.workers) as pool:
        nj = [dict(impl=i, dt=d * 0.001, ps=20.0) for i in ("stock", "strict", "default") for d in (0.5, 1.0, 2.0, 4.0)]
        h = pool.map_async(safe_nve, nj, chunksize=1)
        bad = pool.map(safe_job, bj, chunksize=1)
        nve = h.get()
    json.dump(bad, open(os.path.join(a.out, "bad_runs.json"), "w")); json.dump(nve, open(os.path.join(a.out, "nve_runs.json"), "w"))
    print("lists chosen by accelerate() for the production-like runs (default lists): see the 'pair lists' lines above", flush=True)
    resolution(R)
    for r in bad + nve:
        if "error" in r:
            check(f"extra run crashed: {r['job'].get('impl')} dt={r['job'].get('dt')} T={r['job'].get('T')}", False, r["error"])
    if all("error" not in r for r in bad):
        analyse_control(R, {r["job"]["T"]: r for r in bad})
    for impl in ("stock", "strict", "default"):
        ok = [r for r in nve if r["job"]["impl"] == impl and "error" not in r]
        if len(ok) >= 2:
            analyse_nve(ok)
    print(f"{checks - len(failures)} / {checks} passed  ({time.time() - t0:.0f} s)", flush=True)
    if failures:
        print("FAILED:", *failures, sep="\n  "); sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--ns", type=float, default=2.0)
    ap.add_argument("--membrane-ps", type=float, default=1000.0); ap.add_argument("--skip-membrane", action="store_true")
    ap.add_argument("--membrane", metavar="DIR", help="membrane system (system_hmr.xml + equilibrated_state.xml with a MonteCarloMembraneBarostat)")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="ensemble_results")
    ap.add_argument("--extra", metavar="BASELINE_DIR", help="only the extras: positive control (thin lists), NVE integrator convergence, "
                    "and the resolution report, using the water_runs.json of a previous full run in BASELINE_DIR")
    a = ap.parse_args()
    try:
        import physical_validation   # noqa: F401
    except ImportError:
        print("SKIP: physical_validation is not installed (pip install --no-deps -r tests/requirements.txt)")
        sys.exit(77)                 # tests/run.py reports exit 77 as SKIP
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ns = 0.4 if a.quick else a.ns
    if a.extra:
        return extras(a, time.time())
    water_box()   # build the cached starting state once, before the workers start
    jobs = []
    for impl in ("stock", "accel"):
        for T in (300, 306):
            jobs.append(dict(kind="water", impl=impl, T=T, P=1, npt=False, ps=ns * 1000, equil_ps=20, seed=1 + len(jobs)))
        for T, P in ((300, 1), (300, 250), (306, 1)):
            jobs.append(dict(kind="water", impl=impl, T=T, P=P, npt=True, ps=ns * 1000 * 4 / 3, equil_ps=100, seed=1 + len(jobs)))
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    R = {(r["job"]["impl"], r["job"]["npt"], r["job"]["T"], r["job"]["P"]): r for r in results}
    json.dump(results, open(os.path.join(a.out, "water_runs.json"), "w"))
    print(f"water runs done in {time.time() - t0:.0f} s; " + ", ".join(f"{r['job']['impl']}/{'NPT' if r['job']['npt'] else 'NVT'}/{r['job']['T']}K/{r['job']['P']}bar {r['wall']:.0f}s" for r in results), flush=True)
    analyse_water(R, ns)
    resolution(R)
    if not (a.quick or a.skip_membrane or a.membrane is None):
        t1 = time.time()
        mj = [dict(kind="membrane", impl=i, T=0, P=1, npt=True, ps=a.membrane_ps, equil_ps=100, seed=21 + k, dir=a.membrane) for k, i in enumerate(("stock", "accel"))]
        with ctx.Pool(2) as pool:
            mres = pool.map(run_job, mj, chunksize=1)
        json.dump(mres, open(os.path.join(a.out, "membrane_runs.json"), "w"))
        print(f"membrane runs done in {time.time() - t1:.0f} s", flush=True)
        analyse_membrane({r["job"]["impl"]: r for r in mres})
    print(f"{checks - len(failures)} / {checks} passed  ({time.time() - t0:.0f} s)", flush=True)
    if failures:
        print("FAILED:", *failures, sep="\n  "); sys.exit(1)


if __name__ == "__main__":
    main()
