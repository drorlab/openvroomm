"""VroommNonbondedForce: list-free direct-space nonbonded force (CUDA; a Reference/CPU kernel for testing and OpenMM's
minimizer fallback), and converters for OpenMM Systems.

    import vroommnb as cp
    system, integrator = cp.accelerate(system, integrator)   # in place: VroommNonbondedForce (+ FastLMI's integrator)
    system = cp.convert_system(system, alpha)                 # in place: erfc direct space only

convert_system() (alias convert_charmm()) turns a CHARMM-style System (NonbondedForce with charges and exceptions,
CustomNonbondedForce "acoef(type1,type2)/r^12 - bcoef(type1,type2)/r^6" with a switch) or an AMBER-style one (LJ in the
NonbondedForce) into:
  - NonbondedForce with setIncludeDirectSpace(False): PME reciprocal space and self energy
  - VroommNonbondedForce: direct space (switched LJ table + erfc Coulomb) and every exception and
    exclusion (chargeProd/r and the reciprocal correction -qi qj erf(alpha r)/r).
The Ewald alpha must be the one the NonbondedForce uses; pin it with setPMEParameters so both agree.

convert_charmm_prolate(system, c=10, spacing=cutoff/5, order=5) uses prolate (ESP-style) splitting
instead: VroommNonbondedForce does direct space with 1/r - u_lr(r), exceptions, and its own smooth-PME
reciprocal space (grid ~spacing nm, B-spline order 4, 5 or 6), self and background energies; the
NonbondedForce is removed. The reciprocal grid is chosen from the default box (or box=).

Modules: convert (the converters), lj (LJ force detection and tables), alchemical (soft-core / intramolecular LJ),
ljfit (12-6 fits of custom LJ forces, 1-4 folding), prolate (the splitting), accelerate (check / accelerate),
limits (constants mirroring the C++ side).
"""
import os

import openmm


def _check_openmm_not_replaced():
    """The openvroomm wheel ships its own (patched) openmm package, which pip does not know as the `openmm` distribution:
    a later install of anything depending on `openmm` (openmmtools, pdbfixer, OpenFF, ...) pulls PyPI's openmm over it,
    and our libraries then fail to load against it with an undefined-symbol error. Say so instead."""
    pkg = os.path.dirname(os.path.abspath(openmm.__file__))
    ours = os.path.join(pkg, "_vroomm_libs")
    if os.path.isdir(ours) and os.path.realpath(openmm.version.openmm_library_path) != os.path.realpath(ours):
        raise ImportError(
            "the openvroomm openmm package was overwritten by another openmm install (pip installed PyPI's `openmm` for "
            "a package that depends on it). Restore it with\n"
            "    pip uninstall -y openmm && pip install --force-reinstall --no-deps openvroomm\n"
            "and install openmm-dependent packages with --no-deps (or before openvroomm).")


_check_openmm_not_replaced()
from . import vroommnb_swig as _swig  # noqa: F401,E402
from .vroommnb_swig import VroommNonbondedForce  # noqa: E402


def _load_kernels():
    """The platform kernels, when this package is installed in another prefix than OpenMM (which loads its own
    lib/plugins at import; VROOMMNB_PLUGIN_DIR points elsewhere): libVroommNBReference (Reference and CPU platforms)
    always, libVroommNBCUDA only with OpenMM's CUDA platform -- as fastlmi: without it (no driver, e.g. a login
    node) the CUDA kernels cannot load; the converters, the Python API and the CPU kernel still work."""
    plugin_dir = os.environ.get("VROOMMNB_PLUGIN_DIR", openmm.version.openmm_library_path + "/plugins")
    loaded = {os.path.basename(p) for p in getattr(openmm, "pluginLoadedLibNames", [])}
    platforms = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    for lib, needs in (("libVroommNBReference.so", None), ("libVroommNBCUDA.so", "CUDA")):
        path = os.path.join(plugin_dir, lib)
        if lib not in loaded and os.path.exists(path) and (needs is None or needs in platforms):
            openmm.Platform.loadPluginLibrary(path)


_load_cuda_kernels = _load_kernels   # the old name
_load_kernels()


def _install_downcast():
    """openmm.System.getForce returns plugin forces as plain openmm.Force (OpenMM's SWIG downcasts only its own types):
    return a VroommNonbondedForce instead, so code that walks a System's forces (openmmtools setting lambda defaults, ...) sees
    its methods. Other forces pass through unchanged."""
    get = openmm.System.getForce
    if getattr(get, "_vroommnb_downcast", False):
        return
    def getForce(self, index):
        f = get(self, index)
        if type(f) is openmm.Force:
            c = VroommNonbondedForce.cast(f)
            if c is not None:
                return c
        return f
    getForce.__doc__ = get.__doc__
    getForce._vroommnb_downcast = True
    openmm.System.getForce = getForce


_install_downcast()

from .limits import ONE_4PI_EPS0  # noqa: E402
from .lj import _TABLE_EXPR, UnsupportedSystem  # noqa: E402,F401
from .convert import convert_charmm, convert_charmm_prolate, convert_system  # noqa: E402
from .accelerate import PerformanceWarning, accelerate, accelerate_simulation, check  # noqa: E402

__all__ = ["VroommNonbondedForce", "convert_system", "convert_charmm", "convert_charmm_prolate", "accelerate",
           "accelerate_simulation", "check", "UnsupportedSystem", "PerformanceWarning", "ONE_4PI_EPS0"]
