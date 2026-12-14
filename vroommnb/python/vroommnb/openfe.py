"""Run OpenFE's relative binding free energy protocol (RelativeHybridTopologyProtocol) on openvroomm: the hybrid System
of each multistate simulation unit is accelerated (VroommNonbondedForce, including OpenFE's soft-core sterics force)
and its LangevinDynamicsMove uses FastLMI's fused LangevinMiddle integrator. OpenFE itself is unchanged: its setup unit
(and hybrid_system.xml.bz2), sampler, reporter files and analysis unit are OpenFE's own.

Python API:
    import vroommnb.openfe
    vroommnb.openfe.enable()               # every later OpenFE run in this process
    with vroommnb.openfe.enabled():        # or only inside the block
        dagres = gufe.protocols.execute_DAG(dag, shared_basedir=..., scratch_basedir=...)

Command line (`openfe quickrun`):
    python -m vroommnb.openfe quickrun transformation.json -o result.json -d workdir
    VROOMMNB_OPENFE=1 openfe quickrun transformation.json -o result.json -d workdir   (vroommnb-openfe.pth)

How it hooks in: enable() wraps two methods of openfe.protocols.openmm_rfe.hybridtop_units.
HybridTopologyMultiStateSimulationUnit (runtime monkeypatching from this module, undone by disable(); OpenFE's files
are not touched):
  - run(system=...): accelerate a copy of the hybrid System (vroommnb.accelerate) before OpenFE builds the sampler;
  - _get_integrator(): OpenFE's LangevinDynamicsMove -> FastLMIDynamicsMove, same settings.
The unit is left alone (stock OpenMM path, with a warning) when the run would not benefit or not work: a non-CUDA
compute platform, no PME (vacuum legs), endstate_dispersion_correction=True (OpenFE then rebuilds endstates from the
NonbondedForce / CustomNonbondedForce, which accelerate() has replaced), or a System accelerate() cannot convert.

Storage and restarts: the reporter's .nc / checkpoint hold the accelerated System (VroommNonbondedForce, serialized by
the plugin, which OpenMM loads from its plugin directory) and the FastLMIDynamicsMove (openmmtools stores its module and
class name: vroommnb.openfe.FastLMIDynamicsMove). Reading them back (analysis, restarts) therefore needs openvroomm;
restart a run with the hook enabled, as it was started: OpenFE compares the stored System with the one it rebuilds and
refuses a stock / accelerated mismatch ("Number of forces stored in checkpoint System does not match").
"""
import contextlib
import contextvars
import logging
import sys
import warnings

import openmm as mm
from openmmtools import mcmc

logger = logging.getLogger("vroommnb.openfe")

_UNIT_MODULE = "openfe.protocols.openmm_rfe.hybridtop_units"
_UNIT_CLASS = "HybridTopologyMultiStateSimulationUnit"
_saved = {}           # original methods while enabled
_state = {}           # enable()'s fastlmi flag
_options = {}         # accelerate() options
last_report = None    # check() report of the last accelerated System (for logging / tests)


class FastLMIDynamicsMove(mcmc.LangevinDynamicsMove):
    """openmmtools' LangevinDynamicsMove with FastLMI's fused LangevinMiddle integrator (the same BAOAB-middle scheme as
    openmm.LangevinMiddleIntegrator, which LangevinDynamicsMove uses; same settings, serialized the same way)."""

    # center-of-mass removal interval of FastLMI's integrator; set by from_move() from the System's CMMotionRemover (0: none,
    # also for a move read back from storage, whose System has no remover left)
    com_frequency = 0

    def _get_integrator(self, thermodynamic_state):
        import fastlmi
        integ = fastlmi.LangevinMiddleIntegrator(thermodynamic_state.temperature, self.collision_rate, self.timestep,
                                                 comFrequency=self.com_frequency)
        integ.setConstraintTolerance(self.constraint_tolerance)
        return integ

    @classmethod
    def from_move(cls, move, com_frequency=0):
        """The same move (settings) with FastLMI's integrator, built the way openmmtools deserializes moves."""
        new = cls.__new__(cls)
        new.__setstate__(move.__getstate__())
        new.com_frequency = int(com_frequency)
        return new


def _skip_reason(unit_self):
    """Why this unit should run stock, or None."""
    try:
        s = unit_self._inputs["protocol"].settings
    except Exception:   # not the unit layout we know: leave it alone
        return "unrecognized protocol unit layout"
    if getattr(s.alchemical_settings, "endstate_dispersion_correction", False):
        return "endstate_dispersion_correction=True (OpenFE rebuilds the endstates from the stock nonbonded forces)"
    if str(getattr(s.forcefield_settings, "nonbonded_method", "PME")).lower() != "pme":
        return f"nonbonded_method {s.forcefield_settings.nonbonded_method} (VroommNonbondedForce needs PME)"
    plat = getattr(s.engine_settings, "compute_platform", None)
    if plat is not None and str(plat).upper() != "CUDA":
        return f"compute_platform {plat} (VroommNonbondedForce is fast on CUDA only)"
    try:
        mm.Platform.getPlatformByName("CUDA")
    except Exception:
        return "no CUDA platform"
    return None


def accelerate_hybrid_system(system):
    """A copy of OpenFE's hybrid System, accelerated (the soft-core sterics force evaluated natively when recognized)."""
    global last_report
    import vroommnb
    new = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    last_report = vroommnb.check(new)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", vroommnb.PerformanceWarning)
        vroommnb.accelerate(new, None, **_options)
    for w in caught:
        if issubclass(w.category, vroommnb.PerformanceWarning):
            logger.warning("vroommnb: %s", w.message)
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return new


# whether the unit running in this context was accelerated: the integrator swap follows it, so a unit that falls back to
# stock (no CUDA, unsupported System) keeps OpenMM's integrator (FastLMI is CUDA-only); per run, nested and thread-safe
_run_accelerated = contextvars.ContextVar("vroommnb_openfe_run_accelerated", default=False)
_com_frequency = contextvars.ContextVar("vroommnb_openfe_com_frequency", default=0)   # FastLMI's comFrequency for this run


def _take_over_com_removal(system):
    """FastLMI's integrator removes the center-of-mass motion itself, so (as accelerate() does) the System's CMMotionRemover
    goes, and FastLMI removes it at the remover's frequency, at least COM_MIN_INTERVAL steps apart. Returns that frequency
    (0: the System had no remover). Warns when the interval is lengthened."""
    from .accelerate import _com_plan
    freq, note = _com_plan(system)
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), mm.CMMotionRemover):
            system.removeForce(i)
    if note:
        warnings.warn(note, UserWarning, stacklevel=3)
    return freq


def _wrapped_run(orig):
    def run(self, *args, system=None, **kwargs):
        why = _skip_reason(self)
        if why is None and system is not None:
            try:
                system = accelerate_hybrid_system(system)
                self._vroommnb_accelerated = True
                logger.info("vroommnb: running %s on the accelerated hybrid System", type(self).__name__)
            except Exception as e:   # UnsupportedSystem or anything unexpected in the conversion: run stock
                why = f"accelerate() failed: {e}"
        if why is not None:
            self._vroommnb_accelerated = False
            warnings.warn(f"vroommnb.openfe: running this unit on stock OpenMM: {why}", RuntimeWarning, stacklevel=2)
        accelerated = why is None and system is not None
        freq = 0
        if accelerated and _state.get("fastlmi", True):
            try:
                import fastlmi  # noqa: F401
                freq = _take_over_com_removal(system)
            except ImportError:   # no FastLMI: the stock integrator keeps the System's remover
                pass
        token = _run_accelerated.set(accelerated)
        token_com = _com_frequency.set(freq)
        try:
            return orig(self, *args, system=system, **kwargs)
        finally:
            _com_frequency.reset(token_com)
            _run_accelerated.reset(token)
    run.__wrapped__ = orig
    run.__doc__ = orig.__doc__
    return run


def _wrapped_get_integrator(orig):
    def _get_integrator(*args, **kwargs):
        move = orig(*args, **kwargs)
        if not _run_accelerated.get():   # a stock run (or a call outside a run): OpenMM's integrator
            return move
        try:
            import fastlmi  # noqa: F401
        except ImportError:
            warnings.warn("vroommnb.openfe: fastlmi is not installed; keeping openmm's LangevinMiddleIntegrator", RuntimeWarning)
            return move
        if type(move) is mcmc.LangevinDynamicsMove:
            return FastLMIDynamicsMove.from_move(move, _com_frequency.get())
        return move
    _get_integrator.__wrapped__ = orig
    return staticmethod(_get_integrator)


def enable(fastlmi=True, **accelerate_options):
    """Make OpenFE's RelativeHybridTopologyProtocol simulation units (in this process) run on openvroomm.
    fastlmi: also swap the integrator for FastLMI's. accelerate_options: passed to vroommnb.accelerate (e.g. prolate,
    column_width). Idempotent; disable() undoes it."""
    import importlib
    units = importlib.import_module(_UNIT_MODULE)
    cls = getattr(units, _UNIT_CLASS)
    if _saved:
        disable()
    _options.clear()
    _options.update(accelerate_options)
    _state["fastlmi"] = fastlmi
    _saved["run"] = cls.__dict__["run"]
    _saved["_get_integrator"] = cls.__dict__["_get_integrator"]
    cls.run = _wrapped_run(_saved["run"])
    if fastlmi:
        cls._get_integrator = _wrapped_get_integrator(_saved["_get_integrator"].__func__)
    logger.info("vroommnb.openfe enabled (FastLMI %s)", "on" if fastlmi else "off")


def disable():
    """Restore OpenFE's methods."""
    if not _saved:
        return
    import importlib
    cls = getattr(importlib.import_module(_UNIT_MODULE), _UNIT_CLASS)
    cls.run = _saved.pop("run")
    cls._get_integrator = _saved.pop("_get_integrator")


def is_enabled():
    return bool(_saved)


@contextlib.contextmanager
def enabled(**kwargs):
    """Context manager form of enable() / disable(); on exit the previous state (and its options) comes back."""
    was, prev_options, prev_fastlmi = is_enabled(), dict(_options), _state.get("fastlmi", True)
    enable(**kwargs)
    try:
        yield
    finally:
        if was:
            enable(fastlmi=prev_fastlmi, **prev_options)
        else:
            disable()


class _EnableOnImport:
    """sys.meta_path hook (VROOMMNB_OPENFE=1, vroommnb-openfe.pth): enable() right after OpenFE's hybrid-topology unit
    module is imported, so that plain `openfe quickrun` uses openvroomm without importing OpenFE at every start."""

    def find_spec(self, name, path=None, target=None):
        if name != _UNIT_MODULE:
            return None
        import importlib.util
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_enable(module):
            exec_module(module)
            sys.modules[name] = module
            enable()
        spec.loader.exec_module = exec_and_enable
        return spec


def _autoload():
    """Called from vroommnb-openfe.pth when VROOMMNB_OPENFE=1."""
    if _UNIT_MODULE in sys.modules:
        enable()
    elif not any(isinstance(f, _EnableOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _EnableOnImport())


def main(argv=None):
    """`python -m vroommnb.openfe <openfe CLI arguments>`: OpenFE's command line with enable() applied."""
    argv = list(sys.argv[1:] if argv is None else argv)
    enable()
    from openfecli.cli import main as openfe_main
    sys.argv = ["openfe"] + argv
    return openfe_main()


if __name__ == "__main__":
    # run the imported module's main(), so that the move class is vroommnb.openfe.FastLMIDynamicsMove (openmmtools
    # stores the class's module name in the checkpoint), not __main__'s copy
    from vroommnb.openfe import main as _main
    sys.exit(_main())
