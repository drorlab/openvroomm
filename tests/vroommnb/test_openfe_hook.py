"""vroommnb.openfe with OpenFE mocked (CPU only, no GPU or OpenFE needed).

B55  with FastLMI's integrator the hybrid System's CMMotionRemover is removed, as accelerate() does, and FastLMI removes
     the center of mass motion at the remover's frequency, at least COM_MIN_INTERVAL steps apart (with accelerate()'s
     warning); without FastLMI (enable(fastlmi=False)) the remover stays

usage: python test_openfe_hook.py
"""
import sys
import types
import warnings

import openmm as mm
from openmm import unit
try:
    from openmmtools import mcmc
except ImportError:   # openmmtools is not needed for what is tested: a stand-in with LangevinDynamicsMove's state handling
    class _Move:
        def __init__(self, timestep=None, collision_rate=None, n_steps=1000, constraint_tolerance=1e-8):
            self.timestep, self.collision_rate, self.n_steps, self.constraint_tolerance = timestep, collision_rate, n_steps, constraint_tolerance

        def __getstate__(self):
            return dict(self.__dict__)

        def __setstate__(self, state):
            self.__dict__.update(state)

    mcmc = types.ModuleType("openmmtools.mcmc")
    mcmc.LangevinDynamicsMove = _Move
    sys.modules["openmmtools"] = types.ModuleType("openmmtools")
    sys.modules["openmmtools"].mcmc = mcmc
    sys.modules["openmmtools.mcmc"] = mcmc

import vroommnb
import vroommnb.openfe as vf

acc = sys.modules["vroommnb.accelerate"]

failed = []


def check(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def mock_openfe():
    """A fake openfe.protocols.openmm_rfe.hybridtop_units with OpenFE's unit class shape (run + static _get_integrator)."""
    seen = {}

    class Unit:
        def __init__(self):
            self._inputs = {"protocol": None}

        def run(self, *, system=None):
            seen["forces"] = [type(f).__name__ for f in system.getForces()]
            move = self._get_integrator()
            seen["move"] = move
            return {}

        @staticmethod
        def _get_integrator():
            return mcmc.LangevinDynamicsMove(timestep=4 * unit.femtosecond, collision_rate=1 / unit.picosecond, n_steps=10)

    mod = types.ModuleType(vf._UNIT_MODULE)
    setattr(mod, vf._UNIT_CLASS, Unit)
    Unit.__name__ = vf._UNIT_CLASS
    names = vf._UNIT_MODULE.split(".")
    for k in range(1, len(names)):
        sys.modules.setdefault(".".join(names[:k]), types.ModuleType(".".join(names[:k])))
    sys.modules[vf._UNIT_MODULE] = mod
    return Unit, seen


def system_with_remover(freq):
    s = mm.System()
    L = 2.6
    s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(0.8)
    for i in range(30):
        s.addParticle(12.0); nb.addParticle(0.3 if i % 2 == 0 else -0.3, 0.3, 0.4)
    s.addForce(nb)
    s.addForce(mm.CMMotionRemover(freq))
    return s


def run_unit(Unit, system, **enable_kw):
    vf.enable(**enable_kw, list_tolerance="strict")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            u = Unit.__new__(Unit)
            u.run(system=system)
        return w
    finally:
        vf.disable()


vf._skip_reason = lambda unit_self: None   # the mock runs without CUDA or OpenFE settings
Unit, seen = mock_openfe()

for freq, want in ((1, 100), (250, 250)):
    w = run_unit(Unit, system_with_remover(freq))
    move = seen["move"]
    integ = move._get_integrator(types.SimpleNamespace(temperature=300 * unit.kelvin))
    check("CMMotionRemover" not in seen["forces"], f"B55 remover frequency {freq}: removed from the accelerated System", str(seen["forces"]))
    check(integ.getComFrequency() == want, f"B55 remover frequency {freq}: FastLMI comFrequency {want}", f"got {integ.getComFrequency()}")
    warned = any("CMMotionRemover" in str(x.message) for x in w)
    check(warned == (freq < acc.COM_MIN_INTERVAL), f"B55 remover frequency {freq}: warning iff the interval is lengthened", f"warned {warned}")

w = run_unit(Unit, system_with_remover(1), fastlmi=False)
check("CMMotionRemover" in seen["forces"] and type(seen["move"]) is mcmc.LangevinDynamicsMove,
      "B55 fastlmi=False: the System keeps its remover and OpenFE's move")

print()
print("ALL PASS" if not failed else f"{len(failed)} FAILED: {failed}")
sys.exit(1 if failed else 0)
