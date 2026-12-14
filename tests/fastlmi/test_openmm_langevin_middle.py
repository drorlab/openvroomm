"""Port of OpenMM 8.6.1 tests/TestLangevinMiddleIntegrator.h (run through the CUDA wrapper
TestCudaLangevinMiddleIntegrator.cpp, whose runPlatformTests() is empty) to FastLMI.
OpenMM's assertions and tolerances are kept.  Differences from the C++ file:
  * the integrator is fastlmi.LangevinMiddleIntegrator(T, friction, dt, comFrequency, seed), built
    the way vroommnb.accelerate builds it; CUDA platform, mixed precision (also run in single);
  * OpenMM's integrator has no CoM removal, FastLMI removes the CoM every comFrequency steps, so
    the ports pass comFrequency=0 except where noted (the default of 100 would change the
    dynamics of the tiny 2- and 8-particle systems);
  * testConstraints uses a chain 0-1-2-3 (coupled constraints, needs CCMA): FastLMI rejects
    that by design, so it is ported as a check of the rejection plus the same test on the
    SETTLE/SHAKE-expressible constraint set (pairs and a 3-atom star in place of the chain);
  * SFMT is replaced by numpy's generator (different random numbers, same distribution).
Usage: python test_openmm_langevin_middle.py [mixed|single ...]"""
import math
import sys
import traceback

import numpy as np
import openmm
from openmm import Vec3, unit

import fastlmi
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("fastlmi_lmiddle")

BOLTZ = 0.00831446261815324   # kJ/(mol K), SimTKOpenMMRealType.h
FAILED = []


def assert_equal_tol(expected, found, tol, what=""):
    scale = max(abs(expected), 1.0)
    if not abs(expected - found) / scale <= tol:
        raise AssertionError(f"{what} expected {expected}, found {found}")


def assert_equal_vec(expected, found, tol):
    norm = math.sqrt(sum(e * e for e in expected))
    scale = max(norm, 1.0)
    for k in range(3):
        if abs(expected[k] - found[k]) / scale > tol:
            raise AssertionError(f"Expected {tuple(expected)}, found {tuple(found)}")


def make(system, integrator_args, precision, seed=0, com=0, extra=None):
    T, friction, dt = integrator_args
    integ = fastlmi.LangevinMiddleIntegrator(T, friction, dt, comFrequency=com, seed=seed)
    return integ


def context_for(system, integ, precision):
    plat = openmm.Platform.getPlatformByName("CUDA")
    return openmm.Context(system, integ, plat, {"Precision": precision})


def pos_of(state):
    return state.getPositions()


def test_single_bond(precision):
    system = openmm.System()
    system.addParticle(2.0)
    system.addParticle(2.0)
    integrator = make(system, (0, 0.1, 0.01), precision)
    ff = openmm.HarmonicBondForce()
    ff.addBond(0, 1, 1.5, 1)
    system.addForce(ff)
    context = context_for(system, integrator, precision)
    positions = [Vec3(-1, 0, 0), Vec3(1, 0, 0)]
    context.setPositions(positions)
    freq = math.sqrt(1 - 0.05 * 0.05)
    for i in range(1000):
        state = context.getState(getPositions=True, getVelocities=True)
        t = state.getTime().value_in_unit(unit.picosecond)
        d = 1.5 + 0.5 * math.exp(-0.05 * t) * math.cos(freq * t)
        P = state.getPositions().value_in_unit(unit.nanometer)
        V = state.getVelocities().value_in_unit(unit.nanometer / unit.picosecond)
        assert_equal_vec(Vec3(-0.5 * d, 0, 0), P[0], TOL["single_bond_vector"]["value"])
        assert_equal_vec(Vec3(0.5 * d, 0, 0), P[1], TOL["single_bond_vector"]["value"])
        sp = -0.5 * math.exp(-0.05 * t) * (0.05 * math.cos(freq * t) + freq * math.sin(freq * t))
        assert_equal_vec(Vec3(-0.5 * sp, 0, 0), V[0], TOL["single_bond_vector"]["value"])
        assert_equal_vec(Vec3(0.5 * sp, 0, 0), V[1], TOL["single_bond_vector"]["value"])
        integrator.step(1)
    # Friction 0: energy conserved.
    integrator.setFriction(0.0)
    context.setPositions(positions)
    st = context.getState(getEnergy=True)
    e0 = (st.getKineticEnergy() + st.getPotentialEnergy()).value_in_unit(unit.kilojoule_per_mole)
    for i in range(1000):
        st = context.getState(getEnergy=True)
        e = (st.getKineticEnergy() + st.getPotentialEnergy()).value_in_unit(unit.kilojoule_per_mole)
        assert_equal_tol(e0, e, TOL["energy_conservation"]["value"])
        integrator.step(1)


def test_temperature(precision):
    n = 8
    temp = 100.0
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(Vec3(5, 0, 0), Vec3(0, 5, 0), Vec3(0, 0, 5))
    integrator = make(system, (temp, 3.0, 0.01), precision)
    ff = openmm.NonbondedForce()
    ff.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    for i in range(n):
        system.addParticle(2.0)
        ff.addParticle(1.0 if i % 2 == 0 else -1.0, 1.0, 5.0)
    system.addForce(ff)
    context = context_for(system, integrator, precision)
    positions = [Vec3(2 if i % 2 == 0 else -2, 2 if i % 4 < 2 else -2, 2 if i < 4 else -2) for i in range(n)]
    context.setPositions(positions)
    integrator.step(5000)
    ke = 0.0
    steps = 10000
    for i in range(steps):
        ke += context.getState(getEnergy=True).getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        integrator.step(1)
    ke /= steps
    expected = 0.5 * n * 3 * BOLTZ * temp
    assert_equal_tol(expected, ke, TOL["temperature_sigmas"]["value"] / math.sqrt(steps), "(stochastic)")


def constraint_run(system, integrator, precision, constraints, n, tol_dist=TOL["constraint_distance"]["value"]):
    rng = np.random.default_rng(0)
    positions = [Vec3(i // 2, (i + 1) // 2, 0) for i in range(n)]
    velocities = [Vec3(*(rng.random(3) - 0.5)) for _ in range(n)]
    context = context_for(system, integrator, precision)
    context.setPositions(positions)
    context.setVelocities(velocities)
    for i in range(1000):
        P = context.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer)
        for (a, b, d) in constraints:
            dist = math.sqrt(sum((P[a][k] - P[b][k]) ** 2 for k in range(3)))
            assert_equal_tol(d, dist, tol_dist)
        integrator.step(1)


def build_constraint_system(constraint_list, n=8):
    system = openmm.System()
    ff = openmm.NonbondedForce()
    for i in range(n):
        system.addParticle(10.0)
        ff.addParticle(0.2 if i % 2 == 0 else -0.2, 0.5, 5.0)
    for a, b, d in constraint_list:
        system.addConstraint(a, b, d)
    system.addForce(ff)
    return system


def test_constraints(precision):
    # (a) OpenMM's own constraint set contains the coupled chain 0-1-2-3 (CCMA): rejected on purpose.
    chain = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (4, 5, 1.0), (6, 7, 1.0)]
    system = build_constraint_system(chain)
    integrator = make(system, (100.0, 2.0, 0.01), precision)
    integrator.setConstraintTolerance(1e-5)
    try:
        context_for(system, integrator, precision)
        raise AssertionError("coupled chain constraints should be rejected (CCMA not implemented)")
    except openmm.OpenMMException as e:
        assert "CCMA" in str(e), str(e)
    # (b) Same test, constraint set restricted to what SHAKE/SETTLE can express
    #     (pairs 0-1, 2-3 in place of the chain, plus 4-5, 6-7; and a star 0-1,0-2 variant below).
    ok = [(0, 1, 1.0), (2, 3, 1.0), (4, 5, 1.0), (6, 7, 1.0)]
    system = build_constraint_system(ok)
    integrator = make(system, (100.0, 2.0, 0.01), precision)
    integrator.setConstraintTolerance(1e-5)
    constraint_run(system, integrator, precision, ok, 8)
    # (c) a three-atom star (central atom 1 with two equal arms), plus pairs
    star = [(0, 1, 1.0), (1, 2, 1.0), (4, 5, 1.0), (6, 7, 1.0)]
    system = build_constraint_system(star)
    integrator = make(system, (100.0, 2.0, 0.01), precision)
    integrator.setConstraintTolerance(1e-5)
    constraint_run(system, integrator, precision, star, 8)


def test_constrained_massless(precision):
    system = openmm.System()
    system.addParticle(0.0)
    system.addParticle(1.0)
    system.addConstraint(0, 1, 1.5)
    positions = [Vec3(-1, 0, 0), Vec3(1, 0, 0)]
    integrator = make(system, (300.0, 2.0, 0.01), precision)
    failed = False
    try:
        context_for(system, integrator, precision)
    except Exception:
        failed = True
    assert failed, "a constraint between massless and massive particles should be rejected"
    system.setParticleMass(1, 0.0)
    integrator = make(system, (300.0, 2.0, 0.01), precision)
    context = context_for(system, integrator, precision)
    context.setPositions(positions)
    context.setVelocitiesToTemperature(300.0)
    integrator.step(1)
    v = context.getState(getVelocities=True).getVelocities().value_in_unit(unit.nanometer / unit.picosecond)
    assert v[0][0] == 0.0, v[0][0]


def test_random_seed(precision):
    n = 8
    system = openmm.System()
    ff = openmm.NonbondedForce()
    for i in range(n):
        system.addParticle(2.0)
        ff.addParticle(1.0 if i % 2 == 0 else -1.0, 1.0, 5.0)
    system.addForce(ff)
    positions = [Vec3(2 if i % 2 == 0 else -2, 2 if i % 4 < 2 else -2, 2 if i < 4 else -2) for i in range(n)]
    velocities = [Vec3(0, 0, 0)] * n
    integrator = make(system, (100.0, 2.0, 0.01), precision)

    def run(ctx):
        ctx.setPositions(positions)
        ctx.setVelocities(velocities)
        integrator.step(10)
        return ctx.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer)
    integrator.setRandomNumberSeed(5)
    context = context_for(system, integrator, precision)
    s1 = run(context)
    context.reinitialize()
    s2 = run(context)
    integrator.setRandomNumberSeed(10)
    context.reinitialize()
    s3 = run(context)
    context.reinitialize()
    s4 = run(context)
    for i in range(n):
        for j in range(3):
            assert_equal_tol(s1[i][j], s2[i][j], TOL["reproducible"]["value"])
            assert_equal_tol(s3[i][j], s4[i][j], TOL["reproducible"]["value"])
            assert s1[i][j] != s3[i][j], (i, j)


def test_initial_temperature(precision):
    n = 50000
    ndof = 3 * n
    target = 300
    system = openmm.System()
    rng = np.random.default_rng(0)
    positions = []
    for i in range(n):
        system.addParticle(1.0)
        positions.append(Vec3(*rng.random(3)))
    integrator = make(system, (300, 25, 0.001), precision)
    context = context_for(system, integrator, precision)
    context.setPositions(positions)
    context.setVelocitiesToTemperature(target)
    v = np.array(context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
    ke = 0.5 * (v * v).sum()
    temperature = 2 * ke / (ndof * BOLTZ)
    assert_equal_tol(target, temperature, TOL["initial_temperature"]["value"], "(stochastic)")


def test_force_groups(precision):
    system = openmm.System()
    system.addParticle(1.0)
    integrator = make(system, (0.0, 1.0, 0.01), precision)
    integrator.setIntegrationForceGroups(1 << 1)
    f1 = openmm.CustomExternalForce("x")
    f1.addParticle(0)
    f1.setForceGroup(1)
    f2 = openmm.CustomExternalForce("y")
    f2.addParticle(0)
    f2.setForceGroup(2)
    system.addForce(f1)
    system.addForce(f2)
    context = context_for(system, integrator, precision)
    context.setPositions([Vec3(0, 0, 0)])
    integrator.step(1)
    pos = context.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer)[0]
    assert pos[0] < 0, pos
    assert pos[1] == 0, pos
    assert pos[2] == 0, pos


TESTS = [test_single_bond, test_temperature, test_constraints, test_constrained_massless,
         test_random_seed, test_initial_temperature, test_force_groups]

if __name__ == "__main__":
    precisions = sys.argv[1:] or ["mixed", "single"]
    print("openmm", openmm.__version__, "plugins", [p for p in openmm.pluginLoadedLibNames if "FastLMI" in p])
    for prec in precisions:
        for t in TESTS:
            try:
                t(prec)
                print(f"PASS {t.__name__} [{prec}]", flush=True)
            except Exception as e:
                print(f"FAIL {t.__name__} [{prec}]: {type(e).__name__}: {str(e)[:200]}", flush=True)
                FAILED.append((t.__name__, prec))
    print("FAILED" if FAILED else "ALL PASSED", FAILED)
    sys.exit(1 if FAILED else 0)
