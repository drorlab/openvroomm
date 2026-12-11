"""FastLMI: fused LangevinMiddle + SETTLE/SHAKE integrator for OpenMM's CUDA platform.

Extracted from the NVIDIA cuPotential OpenMM plugin v0.3.5 (Apache-2.0); see NOTICE.

    import fastlmi
    integ = fastlmi.LangevinMiddleIntegrator(310*unit.kelvin, 1/unit.picosecond, 0.0035*unit.picoseconds)

Remove any CMMotionRemover from the System first: this integrator removes the
center-of-mass velocity itself every `comFrequency` steps (default 100).
Only SETTLE and SHAKE-style (one heavy atom + hydrogens) constraints are supported.
"""
import os

import openmm

from . import fastlmi_swig as _swig


def _load_cuda_kernels():
    # OpenMM loads lib/plugins at import, but only if this package was installed into
    # the same prefix; load explicitly so a separate prefix works too.
    plugin_dir = os.environ.get("FASTLMI_PLUGIN_DIR", openmm.version.openmm_library_path + "/plugins")
    path = os.path.join(plugin_dir, "libFastLMICUDA.so")
    already = any(os.path.basename(p) == "libFastLMICUDA.so" for p in getattr(openmm, "pluginLoadedLibNames", []))
    platforms = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if not already and os.path.exists(path) and "CUDA" in platforms:
        openmm.Platform.loadPluginLibrary(path)


_load_cuda_kernels()


def _strip(value, target):
    from openmm import unit
    return value.value_in_unit(target) if unit.is_quantity(value) else value


def LangevinMiddleIntegrator(temperature, friction, stepSize, comFrequency=100, seed=0):
    """Drop-in for openmm.LangevinMiddleIntegrator (CUDA platform, single/mixed precision)."""
    from openmm import unit
    integ = _swig.LangevinMiddleIntegrator(
        _strip(temperature, unit.kelvin), _strip(friction, unit.picosecond**-1),
        _strip(stepSize, unit.picosecond), int(comFrequency))
    if seed:
        integ.setRandomNumberSeed(int(seed))
    return integ


# fastlmi.LangevinMiddleIntegrator.cast(integrator): the FastLMI integrator behind an openmm.Integrator (for example
# one returned by XmlSerializer.deserialize), or None
LangevinMiddleIntegrator.cast = _swig.LangevinMiddleIntegrator.cast

__all__ = ["LangevinMiddleIntegrator"]
