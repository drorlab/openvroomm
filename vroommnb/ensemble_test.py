"""Ensemble check: mean potential energy and temperature over NVT runs, stock vs prolate.

usage: ensemble_test.py SYSTEM_DIR [--ps 1000] [--seeds 3] [--out FILE]
Each run: LangevinMiddle (stock) or FastLMI (prolate), 310 K, 3.5 fs, 100 ps discarded, energies
every 3.5 ps. The instantaneous energy offset between the two force fields at the same
configuration is measured too (it shifts <U> without any sampling difference).
"""
import argparse, json, os, time

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
import fastlmi


COM_FREQ = 100   # center-of-mass motion removal every 100 steps in both runs (FastLMI's default comFrequency)


def load(sysdir, com=False):
    """The System without barostat; with com=True it carries a CMMotionRemover(COM_FREQ) (stock runs)."""
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat, mm.CMMotionRemover)):
            system.removeForce(i)
    if com:
        system.addForce(mm.CMMotionRemover(COM_FREQ))
    return system, state


def run(sysdir, label, ps, seed):
    system, state = load(sysdir, com=(label != "prolate"))   # FastLMI removes the COM motion itself, stock needs the force
    box = [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]
    if label == "prolate":
        vroommnb.convert_charmm_prolate(system, box=box)
        integ = fastlmi.LangevinMiddleIntegrator(310, 1, 0.0035, comFrequency=COM_FREQ, seed=seed)
    else:
        integ = mm.LangevinMiddleIntegrator(310, 1, 0.0035); integ.setRandomNumberSeed(seed)
    integ.setConstraintTolerance(1e-6)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    integ.step(int(100 / 0.0035))   # 100 ps
    ndof = 3 * system.getNumParticles() - system.getNumConstraints() - 3   # COM motion removed in both runs
    pe, T, pos = [], [], []
    for k in range(int(ps / 3.5)):
        integ.step(1000)
        s = ctx.getState(getEnergy=True, getPositions=(k % 40 == 0))
        pe.append(s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        T.append(2 * s.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole) / (ndof * 0.0083144626))
        if k % 40 == 0:
            pos.append(s.getPositions())
    del ctx, integ
    return np.array(pe), np.array(T), pos


def block_se(x, nb=5):
    b = np.array_split(x, nb)
    return float(np.std([v.mean() for v in b], ddof=1) / np.sqrt(nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir"); ap.add_argument("--ps", type=float, default=1000.0)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--out")
    a = ap.parse_args()
    res = {}
    snaps = []
    for label in ("stock", "prolate"):
        means, temps = [], []
        for seed in range(1, a.seeds + 1):
            t = time.time()
            pe, T, pos = run(a.system_dir, label, a.ps, seed)
            means.append(float(pe.mean())); temps.append(float(T.mean()))
            if label == "stock":
                snaps += pos
            print(f"{label} seed {seed}: <U> {pe.mean():.1f} (block SE {block_se(pe):.1f})  <T> {T.mean():.2f} K  ({time.time() - t:.0f} s)", flush=True)
        res[label] = {"U_means": means, "T_means": temps, "U_mean": float(np.mean(means)),
                      "U_se": float(np.std(means, ddof=1) / np.sqrt(len(means)))}
    # energy offset between the two Hamiltonians on stock snapshots
    sysS, state = load(a.system_dir); sysP, _ = load(a.system_dir)
    box = [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]
    vroommnb.convert_charmm_prolate(sysP, box=box)
    cs = mm.Context(sysS, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    cp = mm.Context(sysP, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    offs = []
    for p in snaps:
        for c in (cs, cp):
            c.setPeriodicBoxVectors(*state.getPeriodicBoxVectors()); c.setPositions(p)
        offs.append(cp.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    - cs.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    res["offset_prolate_minus_stock"] = {"mean": float(np.mean(offs)), "std": float(np.std(offs))}
    d = res["prolate"]["U_mean"] - res["stock"]["U_mean"]
    se = float(np.hypot(res["prolate"]["U_se"], res["stock"]["U_se"]))
    res["summary"] = {"dU_mean": d, "dU_se": se, "offset": float(np.mean(offs)),
                      "dU_minus_offset_in_se": float((d - np.mean(offs)) / se)}
    print("summary", json.dumps(res["summary"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
