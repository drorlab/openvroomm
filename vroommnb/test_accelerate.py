"""Smoke test of the one-call API on an app.Simulation.

usage: test_accelerate.py SYSTEM_DIR   (system_hmr.xml, equilibrated_state.xml, solvated.pdb)
Builds a stock Simulation (LangevinMiddle, 3.5 fs), runs 500 steps, accelerates it with
vroommnb.accelerate_simulation, runs on, and prints check(), energies and ns/day of both.
"""
import os, sys, time

import openmm as mm
from openmm import app, unit

import vroommnb


def ns_day(sim, steps):
    sim.step(200); sim.context.getState(getEnergy=True)
    t = time.time(); sim.step(steps); sim.context.getState(getEnergy=True)
    return steps * 0.0035e-3 / ((time.time() - t) / 86400)


d = sys.argv[1]
system = mm.XmlSerializer.deserialize(open(os.path.join(d, "system_hmr.xml")).read())
state = mm.XmlSerializer.deserialize(open(os.path.join(d, "equilibrated_state.xml")).read())
top = app.PDBFile(os.path.join(d, "solvated.pdb")).topology
print(vroommnb.check(system), flush=True)
integ = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 0.0035 * unit.picoseconds)
integ.setConstraintTolerance(1e-6)
sim = app.Simulation(top, system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
sim.context.setState(state)
v0 = ns_day(sim, 1500)
e0 = sim.context.getState(getEnergy=True).getPotentialEnergy()
fast = vroommnb.accelerate_simulation(sim)
e1 = fast.context.getState(getEnergy=True).getPotentialEnergy()
print("forces after:", sorted({type(f).__name__ for f in fast.system.getForces()}), "| integrator:", type(fast.integrator).__name__)
print(f"energy at handover: stock {e0}  accelerated {e1}", flush=True)
v1 = ns_day(fast, 3000)
T = 2 * fast.context.getState(getEnergy=True).getKineticEnergy() / (
    (3 * fast.system.getNumParticles() - fast.system.getNumConstraints()) * unit.MOLAR_GAS_CONSTANT_R)
print(f"stock {v0:.1f} ns/day -> accelerated {v1:.1f} ns/day ({v1 / v0:.2f}x); T after run {T.value_in_unit(unit.kelvin):.1f} K")
