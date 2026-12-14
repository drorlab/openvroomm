"""Water self-diffusion: stock OpenMM vs OpenVrooMM (accelerate()'s default lists, FastLMI) on the same TIP3P box with
the same thermostat. Diffusion is the most sensitive common check of dynamics, which the energy-distribution tests
don't see: heating, missed pairs or integrator errors change it.

usage: python test_diffusion.py [--dt-fs 4] [--copies 8] [--ps 400] [--box-nm 4.0] [--seed 1000]      (CUDA)

Each copy: velocities at 300 K with its own seed, 20 ps of equilibration, then --ps of LangevinMiddle (friction 1/ps,
both engines) with the unwrapped water-oxygen positions every 0.5 ps (system centre of mass removed). D is the slope of
the mean squared displacement over lags 10-40 ps / 6. Pass: the two engines' mean D agree within 3 standard errors of
the difference (from the spread over copies); the relative difference and its error are reported either way.
This is a statistical test: a correct build fails it about 1% of the time (a 3-sigma bound estimated from 8 copies per
engine). Before investigating a failure, rerun with other seeds (--seed 2000); a real difference fails again.
A box-size correction (Yeh-Hummer) cancels between the engines; the TIP3P literature value (5.5-6e-9 m^2/s at 298 K,
higher than real water) is only a sanity check.
"""
import argparse, math, sys, time

import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("diffusion")

T = 300.0
NSIGMA = TOL["sigma"]["value"]                 # pass: |D_vroomm - D_stock| <= NSIGMA * se of the difference
SAMPLE_PS = 0.5
FIT_LAGS_PS = (10.0, 40.0)
SANE_D = (3.5e-9, 8.0e-9)    # m^2/s: TIP3P with PME at 300 K lies inside; outside is a warning, not a failure


def water_box(box_nm):
    ff = app.ForceField("amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    system.addForce(mm.CMMotionRemover(100))
    oxygens = [a.index for a in mod.topology.atoms() if a.element is not None and a.element.symbol == "O"]
    return system, mod.positions, oxygens


def equilibrated(box_nm, dt_fs):
    """Minimized, then 50 ps of stock NVT: the common starting state of every copy."""
    system, pos, oxygens = water_box(box_nm)
    integ = mm.LangevinMiddleIntegrator(T, 1.0, dt_fs * 1e-3)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(pos)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0)
    ctx.setVelocitiesToTemperature(T, 1)
    integ.step(int(round(50000 / dt_fs)))
    state = ctx.getState(getPositions=True, getVelocities=True)
    del ctx, integ
    return system, state, oxygens


def run_copy(engine, system0, state, oxygens, dt_fs, ps, seed):
    system = mm.XmlSerializer.clone(system0)
    integ = mm.LangevinMiddleIntegrator(T, 1.0, dt_fs * 1e-3)
    integ.setRandomNumberSeed(seed)
    lists = "OpenMM"
    if engine == "vroommnb":
        system, integ = vroommnb.accelerate(system, integ, box=state, positions=state.getPositions())
        integ.setRandomNumberSeed(seed)
        f = next(f for f in system.getForces() if isinstance(f, vroommnb.VroommNonbondedForce))
        lists = (f"mode {f.getPairListMode()} skin {f.getPairListSkin():.3f}/{f.getPairListRebuildEvery()} "
                 f"prune {f.getPairListPruneBuffer():.3f}/{f.getPairListPruneEvery()}")
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions())
    ctx.setVelocitiesToTemperature(T, seed)
    integ.step(int(round(20000 / dt_fs)))
    every = int(round(SAMPLE_PS * 1000 / dt_fs))
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])
    frames = []
    for k in range(int(round(ps / SAMPLE_PS)) + 1):
        if k:
            integ.step(every)
        x = ctx.getState(getPositions=True, enforcePeriodicBox=False).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        com = (masses[:, None] * x).sum(0) / masses.sum()
        frames.append(x[oxygens] - com)
    del ctx, integ
    return diffusion(np.array(frames)), lists


def diffusion(x):
    """D (m^2/s) from unwrapped positions x[frame, atom, 3] in nm sampled every SAMPLE_PS: MSD averaged over all time
    origins and atoms, linear fit over FIT_LAGS_PS."""
    lags = np.arange(int(FIT_LAGS_PS[0] / SAMPLE_PS), int(FIT_LAGS_PS[1] / SAMPLE_PS) + 1)
    msd = np.array([((x[l:] - x[:-l]) ** 2).sum(-1).mean() for l in lags])
    slope = np.polyfit(lags * SAMPLE_PS, msd, 1)[0]          # nm^2/ps
    return slope / 6 * 1e-6                                   # m^2/s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt-fs", type=float, default=4.0); ap.add_argument("--copies", type=int, default=8)
    ap.add_argument("--ps", type=float, default=400.0); ap.add_argument("--box-nm", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1000, help="first copy's seed (copies use seed, seed+1, ...)")
    a = ap.parse_args()
    if a.ps < 2 * FIT_LAGS_PS[1]:
        sys.exit(f"--ps must be at least {2 * FIT_LAGS_PS[1]:.0f} (twice the longest fitted lag)")
    t0 = time.time()
    system, state, oxygens = equilibrated(a.box_nm, a.dt_fs)
    print(f"TIP3P box {a.box_nm} nm: {system.getNumParticles()} atoms, {len(oxygens)} waters, dt {a.dt_fs} fs, "
          f"{a.copies} copies x {a.ps} ps per engine", flush=True)
    D = {"stock": [], "vroommnb": []}
    for c in range(a.copies):   # interleaved, so drifts in GPU state affect both engines alike
        for engine in D:
            d, lists = run_copy(engine, system, state, oxygens, a.dt_fs, a.ps, seed=a.seed + c)
            D[engine].append(d)
            print(f"  copy {c} {engine:8s} D = {d:.3e} m^2/s  [{lists}]", flush=True)
    m = {e: float(np.mean(v)) for e, v in D.items()}
    se = {e: float(np.std(v, ddof=1) / math.sqrt(len(v))) for e, v in D.items()}
    diff, se_diff = m["vroommnb"] - m["stock"], math.hypot(se["vroommnb"], se["stock"])
    for e in D:
        print(f"{e:8s} D = {m[e]:.3e} +- {se[e]:.1e} m^2/s")
    print(f"difference {diff:+.2e} +- {se_diff:.1e} m^2/s ({100 * diff / m['stock']:+.2f} +- "
          f"{100 * se_diff / m['stock']:.2f} %), {abs(diff) / se_diff:.1f} sigma   ({time.time() - t0:.0f} s)")
    for e in D:
        if not SANE_D[0] <= m[e] <= SANE_D[1]:
            print(f"WARNING {e}: D {m[e]:.2e} outside the TIP3P range {SANE_D[0]:.1e}-{SANE_D[1]:.1e} m^2/s")
    ok = abs(diff) <= NSIGMA * se_diff
    print(("PASS" if ok else "FAIL") + f"  self-diffusion agrees within {NSIGMA:.0f} sigma")
    if not ok:
        print(f"(statistical test: a correct build fails about 1% of the time; rerun with --seed {a.seed + 1000} "
              "before investigating -- a real difference fails again)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
