"""Limits and constants that mirror the C++ side (names as in the C++ code)."""

ONE_4PI_EPS0 = 138.935456   # kJ nm/(mol e^2), as OpenMM's and the CUDA kernels' ONE_4PI_EPS0
MAX_TYPES = 256             # VroommNonbondedForce::MAX_TYPES: LJ types (more than 64 use the slower sub-chunk kernel)
FAST_KERNEL_MAX_TYPES = 64  # pairKernel2's shared-memory LJ table (CudaVroommNBKernel.cu, initialize)
MAX_POLY_TERMS = 8          # VroommNonbondedForce::MAX_POLY_TERMS: long-range kernel polynomial terms
MAX_ALCH = 1024             # MAX_ALCH (kernels/alchemical.cuh): particles in the alchemical group
LJ_E_CAP = 1e3              # LJ_E_CAP (kernels/terms.cuh): |LJ energy| cap per pair, kJ/mol
