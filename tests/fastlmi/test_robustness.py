"""Robustness tests for FastLMI (CUDA): SETTLE classification, SHAKE non-convergence flag,
64-bit noise counter, checkpoint schema, XML counter carry, massless COM removal.
Run: python test_robustness.py [save_velocities.npy]   (needs a CUDA device)"""
import io
import os
import struct
import sys

import numpy as np
import openmm
from openmm import unit

import fastlmi
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("fastlmi_robustness")

FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" -- " + str(detail) if detail else ""), flush=True)
    if not ok:
        FAIL.append(name)


def make_context(system, positions, velocities=None, temp=0.0, seed=7, counter=None, com=0, dt=0.002, precision="mixed"):
    integ = fastlmi.LangevinMiddleIntegrator(temp, 1.0, dt, com, seed=seed)
    if counter is not None:
        integ.setNoiseCounter(counter)
    plat = openmm.Platform.getPlatformByName("CUDA")
    ctx = openmm.Context(system, integ, plat, {"Precision": precision})
    ctx.setPositions(positions)
    if velocities is not None:
        ctx.setVelocities(velocities)
    return ctx, integ


def triangle(masses, lengths, pos):
    s = openmm.System()
    for m in masses:
        s.addParticle(m)
    s.addConstraint(0, 1, lengths[0])
    s.addConstraint(0, 2, lengths[1])
    s.addConstraint(1, 2, lengths[2])
    return s, [openmm.Vec3(*p) for p in pos]


def com_of(ctx, masses):
    x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    m = np.array(masses)
    return (x * m[:, None]).sum(0) / m.sum()


def test_triangles():
    for prec in ("mixed", "single"):
        # Water-like with unequal outer masses: refused (or at least must not translate).
        L = 0.1
        pos = [(0, 0, 0), (0.08, 0.06, 0), (-0.08, 0.06, 0)]
        masses = [16.0, 1.0, 2.0]
        d = 0.1
        hh = 0.16
        s, p = triangle(masses, [d, d, hh], pos)
        try:
            ctx, _ = make_context(s, p, prec and None, precision=prec)
            c0 = com_of(ctx, masses)
            ctx.getIntegrator().step(200)
            drift = np.abs(com_of(ctx, masses) - c0).max()
            check(f"unequal outer masses do not translate [{prec}]", drift < TOL["no_translation"]["drift"], f"drift {drift:.2e} nm")
        except Exception as e:
            check(f"unequal outer masses refused [{prec}]", "CCMA" in str(e) or "constraint" in str(e), str(e)[:90])
        # Equilateral with masses (1,2,1): an apex with equal outer masses exists (atom 1).
        a = 0.1
        pos = [(0, 0, 0), (a, 0, 0), (a / 2, a * 3 ** 0.5 / 2, 0)]
        masses = [1.0, 2.0, 1.0]
        s, p = triangle(masses, [a, a, a], pos)
        try:
            ctx, _ = make_context(s, p, precision=prec)
            c0 = com_of(ctx, masses)
            ctx.getIntegrator().step(200)
            drift = np.abs(com_of(ctx, masses) - c0).max()
            check(f"equilateral, alternate apex, no translation [{prec}]", drift < (TOL["equilateral_translation"]["mixed"] if prec == "mixed" else TOL["equilateral_translation"]["single"]), f"drift {drift:.2e} nm")
        except Exception as e:
            check(f"equilateral, alternate apex accepted [{prec}]", False, str(e)[:120])
        # Degenerate (1, 1, 2).
        pos = [(0, 0, 0), (0.1, 0, 0), (-0.1, 0, 0)]
        s, p = triangle([16.0, 1.0, 1.0], [0.1, 0.1, 0.2], pos)
        # atoms: 0 at origin, 1 at +0.1, 2 at -0.1 : sides 0.1, 0.1, 0.2
        try:
            make_context(s, p, precision=prec)
            check(f"degenerate triangle refused [{prec}]", False, "accepted")
        except Exception as e:
            check(f"degenerate triangle refused [{prec}]", True, str(e)[:70])
        # Control: regular water is still accepted.
        pos = [(0, 0, 0), (0.0816, 0.0577, 0), (-0.0816, 0.0577, 0)]
        s, p = triangle([15.999, 1.008, 1.008], [0.1, 0.1, 0.16330], pos)
        try:
            ctx, _ = make_context(s, p, precision=prec)
            ctx.getIntegrator().step(5)
            check(f"regular water accepted [{prec}]", True)
        except Exception as e:
            check(f"regular water accepted [{prec}]", False, str(e)[:100])


def shake_system(mc, mo):
    s = openmm.System()
    s.addParticle(mo); s.addParticle(mc); s.addParticle(mo)
    s.addConstraint(1, 0, 1.0)
    s.addConstraint(1, 2, 1.0)
    pos = [openmm.Vec3(-1, 0, 0), openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0)]
    return s, pos


def test_shake_flag():
    vel = [openmm.Vec3(0, 0, 0), openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0)]
    os.environ["FASTLMI_SHAKE_NONCONVERGENCE"] = "error"
    # Light centre, heavy arms, collinear: Gauss-Seidel on the velocities crawls.
    for prec in ("mixed", "single"):
        s, pos = shake_system(1.0, 100.0)
        ctx, integ = make_context(s, pos, vel, dt=0.0001, precision=prec)
        integ.step(1)
        try:
            ctx.getState(getEnergy=True)
            check(f"two-arm SHAKE velocity non-convergence flagged [{prec}]", False, "no error")
        except Exception as e:
            check(f"two-arm SHAKE velocity non-convergence flagged [{prec}]", "did not converge" in str(e), str(e)[:100])
        # Benign control: equal masses converge.
        s, pos = shake_system(12.0, 1.0)
        ctx, integ = make_context(s, pos, [openmm.Vec3(0, 0, 0)] * 3, dt=0.002, precision=prec)
        integ.step(10)
        try:
            ctx.getState(getEnergy=True)
            check(f"benign SHAKE cluster not flagged [{prec}]", True)
        except Exception as e:
            check(f"benign SHAKE cluster not flagged [{prec}]", False, str(e)[:100])
    del os.environ["FASTLMI_SHAKE_NONCONVERGENCE"]


def free_system(n=60):
    rng = np.random.default_rng(1)
    s = openmm.System()
    for i in range(n):
        s.addParticle(1.0 + (i % 5))
    pos = [openmm.Vec3(*rng.random(3)) for _ in range(n)]
    return s, pos


def velocities_after(counter, steps=1, seed=11, precision="mixed", temp=300.0):
    s, pos = free_system()
    ctx, integ = make_context(s, pos, temp=temp, seed=seed, counter=counter, precision=precision)
    integ.step(steps)
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
    integ._ctx = ctx   # keep the Context alive: the live counter is read from it
    return v, integ


def test_counter():
    for prec in ("mixed", "single"):
        base, _ = velocities_after(0, precision=prec)
        again, _ = velocities_after(0, precision=prec)
        check(f"same counter reproduces [{prec}]", np.array_equal(base, again))
        hi, ihi = velocities_after(2 ** 32, precision=prec)
        check(f"high word changes the noise [{prec}]", not np.allclose(base, hi))
        check(f"counter reads back with high word [{prec}]", ihi.getNoiseCounter() == 2 ** 32 + 1, ihi.getNoiseCounter())
        roll, iroll = velocities_after(2 ** 32 - 1, precision=prec)
        check(f"rollover carries into high word [{prec}]", iroll.getNoiseCounter() == 2 ** 32, iroll.getNoiseCounter())
        # step across the boundary: counters 2^32-2 .. 2^32+1 in 4 steps = start 2^32-3 + 4
        cross, ic = velocities_after(2 ** 32 - 3, steps=4, precision=prec)
        check(f"4 steps across the boundary [{prec}]", ic.getNoiseCounter() == 2 ** 32 + 1, ic.getNoiseCounter())
        # Splitting the run does not change the result.
        s, pos = free_system()
        ctx, integ = make_context(s, pos, temp=300.0, seed=11, counter=2 ** 32 - 3, precision=prec)
        integ.step(2); integ.step(2)
        v2 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        check(f"split run across boundary identical [{prec}]", np.array_equal(v2, cross))
    # Low-counter stream is unchanged from the 32-bit one: dump for comparison with the release.
    if len(sys.argv) > 1:
        v, _ = velocities_after(None, steps=20, precision="mixed")   # None: works on releases without setNoiseCounter
        np.save(sys.argv[1], v)
        print("saved", sys.argv[1])


def downgrade_to_v1(blob):
    magic = struct.pack("<I", 0x4e564c4d)
    i = blob.rfind(magic)
    assert i >= 0 and struct.unpack_from("<I", blob, i + 4)[0] == 2
    return blob[:i + 4] + struct.pack("<I", 1) + blob[i + 8:i + 16] + blob[i + 20:]


def test_checkpoint_and_xml():
    s, pos = free_system()
    ctx, integ = make_context(s, pos, temp=300.0, seed=5, counter=2 ** 32 + 5)
    integ.step(10)
    blob = ctx.createCheckpoint()
    ref = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
    integ.step(5)
    ctx.loadCheckpoint(blob)
    check("v2 checkpoint restores 64-bit counter", integ.getNoiseCounter() == 2 ** 32 + 15, integ.getNoiseCounter())
    # a second context loads it
    ctx2, integ2 = make_context(s, pos, temp=300.0, seed=5)
    ctx2.loadCheckpoint(blob)
    check("v2 checkpoint into fresh context", integ2.getNoiseCounter() == 2 ** 32 + 15, integ2.getNoiseCounter())
    integ.step(5); integ2.step(5)
    a = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
    b = ctx2.getState(getVelocities=True).getVelocities(asNumpy=True)
    check("continuation matches after checkpoint load", np.array_equal(np.array(a), np.array(b)))
    # old (schema 1) checkpoint
    ctx3, integ3 = make_context(s, pos, temp=300.0, seed=5, counter=1234)
    integ3.step(10)
    blob3 = ctx3.createCheckpoint()
    old = downgrade_to_v1(bytes(blob3))
    ctx4, integ4 = make_context(s, pos, temp=300.0, seed=5)
    ctx4.loadCheckpoint(old)
    check("schema-1 checkpoint loads", integ4.getNoiseCounter() == 1244, integ4.getNoiseCounter())
    integ3.step(5); integ4.step(5)
    v3 = np.array(ctx3.getState(getVelocities=True).getVelocities(asNumpy=True))
    v4 = np.array(ctx4.getState(getVelocities=True).getVelocities(asNumpy=True))
    check("schema-1 continuation matches", np.array_equal(v3, v4))
    # XML clone carries the counter
    ctx5, integ5 = make_context(s, pos, temp=300.0, seed=5, counter=2 ** 33 + 9)
    integ5.step(7)
    xml = openmm.XmlSerializer.serialize(integ5)
    clone = openmm.XmlSerializer.deserialize(xml)
    cl = fastlmi.LangevinMiddleIntegrator.cast(clone)
    check("XML clone carries the counter", cl is not None and cl.getNoiseCounter() == 2 ** 33 + 16, cl and cl.getNoiseCounter())
    ctx6 = openmm.Context(s, clone, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    check("cloned context starts there", cl.getNoiseCounter() == 2 ** 33 + 16, cl.getNoiseCounter())
    # an old XML without the properties reads as 0
    import re
    stripped = re.sub(r'\s+noiseCounter(Low|High)="[^"]*"', "", xml)
    assert "noiseCounter" not in stripped
    old_clone = fastlmi.LangevinMiddleIntegrator.cast(openmm.XmlSerializer.deserialize(stripped))
    check("old XML (no counter) reads as 0", old_clone.getNoiseCounter() == 0)


def test_massless_com():
    s = openmm.System()
    for m in (2.0, 3.0, 0.0):
        s.addParticle(m)
    pos = [openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0), openmm.Vec3(2, 0, 0)]
    vel = [openmm.Vec3(1, 0, 0), openmm.Vec3(1, 0, 0), openmm.Vec3(5, 0, 0)]
    for prec in ("mixed", "single"):
        ctx, integ = make_context(s, pos, vel, com=1, dt=0.0001, precision=prec)
        integ.step(1)
        v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        check(f"COM removal leaves the massless particle's velocity [{prec}]", abs(v[2][0] - 5.0) < TOL["massless_velocity"]["value"], v[2][0])
        check(f"COM removal zeroes the massive momentum [{prec}]", abs(2 * v[0][0] + 3 * v[1][0]) < TOL["massive_momentum"]["value"], 2 * v[0][0] + 3 * v[1][0])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "dump-only":
        velocities_after(None, steps=20)  # warm
        np.save(sys.argv[1], velocities_after(None, steps=20, precision="mixed")[0]); sys.exit(0)
    print("plugins:", [os.path.dirname(p) for p in openmm.pluginLoadedLibNames if "FastLMI" in p])
    for t in (test_triangles, test_shake_flag, test_counter, test_checkpoint_and_xml, test_massless_com):
        try:
            t()
        except Exception as e:
            import traceback; traceback.print_exc()
            check(t.__name__, False, str(e)[:200])
    print("FAILED:" if FAIL else "ALL PASSED", FAIL)
    sys.exit(1 if FAIL else 0)
