"""FastLMI's mean kinetic temperature on an ideal gas (no forces, no constraints) must equal the target.
Resolves ~0.1 K: 100000 particles of three masses, 8000 samples 10 steps apart, 20 blocks for the error.
An ideal gas has no discretization bias, so any offset is the integrator's noise/friction scaling or the
kinetic-energy reporting (e.g. the half-step convention or the dof), not sampling.
Run: python test_kinetic_temperature.py   (needs a CUDA device)"""
import os, sys

import numpy as np
import openmm
from openmm import unit

import fastlmi
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("fastlmi_kinetic_temperature")

BOLTZ = 0.0083144626181532
N, TARGET = 100000, 300.0


def mean_temperature(precision, dt_fs, seed=5):
    system = openmm.System()
    for i in range(N):
        system.addParticle(12.0 + 8.0 * (i % 3))
    integ = fastlmi.LangevinMiddleIntegrator(TARGET, 1.0, dt_fs / 1000.0, 0, seed=seed)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    ctx.setPositions(np.zeros((N, 3)))
    ctx.setVelocitiesToTemperature(TARGET, seed)
    integ.step(2000)
    ke = []
    for _ in range(8000):
        integ.step(10)
        ke.append(ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
    blocks = np.array(ke).reshape(20, -1).mean(axis=1) * 2 / (3 * N * BOLTZ)
    return blocks.mean(), blocks.std(ddof=1) / np.sqrt(len(blocks))


if __name__ == "__main__":
    failed = []
    for precision in ("mixed", "single"):
        for dt in (2.0, 1.0):
            t, e = mean_temperature(precision, dt)
            ok = abs(t - TARGET) < TOL["max_offset"]["value"]
            print(("PASS " if ok else "FAIL ") + f"ideal gas {precision} {dt} fs: T = {t:.3f} +- {e:.3f} K (target {TARGET})", flush=True)
            if not ok:
                failed.append((precision, dt))
    print("FAILED:" if failed else "ALL PASSED", failed)
    sys.exit(1 if failed else 0)
