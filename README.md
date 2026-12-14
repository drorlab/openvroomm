<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/openvroomm-logo-horizontal-dark.svg">
    <img src="docs/assets/logo/openvroomm-logo-horizontal.svg" alt="OpenVrooMM" width="438">
  </picture>
</h1>

OpenVrooMM speeds up OpenMM to run **2–3× faster** molecular dynamics simulations on CHARMM and AMBER force fields.

![OpenVrooMM speedup and throughput for a GPCR (HCAR2) and its G protein complex (HCAR2 + Gi) on the RTX 3090 and RTX 4090 using CHARMM36m](docs/hcar2-gpu-speedup-v11.png)

**What is this?**

Many biological processes happen on microsecond-to-millisecond timescales ($10^{-6}$ to $10^{-3}$ seconds), while the examples below advance the simulation in 4-femtosecond steps. Even though each step is fast, it can take several GPU-days to run a useful simulation. OpenVrooMM implements optimized simulation algorithms in OpenMM so you can accelerate an existing workflow.

**OpenVrooMM features:**
1. Easy to install (see [Quickstart](#quickstart))
2. Requirements (for pip install): Linux with an Nvidia GPU, from Pascal to Hopper and beyond. We're planning AMD support soon. 
3. Accelerates a variety of MD simulation types:
   - aqueous and membrane systems
   - rectangular or triclinic boxes
   - AMBER and CHARMM
   - regular MD and enhanced sampling simulations (with support for OpenFE and AToM-style forces)

If you're running biomolecular MD, it's highly likely you can use OpenVrooMM!

## Speed

OpenVrooMM saves time with a bunch of optimizations, primarily to nonbonded computations like electrostatic and van der Waals (LJ) forces. These make up the vast majority of the computational cost of MD. Optimization ideas came from a variety of sources: profiling current calculations, prolate sums ([Liang et al., 2026](https://doi.org/10.1038/s41467-026-73232-8)), and fused kernels ([NVIDIA cuPotential v0.3.5 OpenMM plugin](https://github.com/NVIDIA/cuPotential/tree/v0.3.5/plugins/openmm/cpp)). Most code was implemented by Claude. OpenVrooMM has been tested thoroughly using the OpenMM tests and additional force testing (see below for more details).

![GPU walltime per NPT timestep for OpenVrooMM and stock OpenMM, with a 2.44× speedup bracket](docs/hcar2-npt-profile-v8.png)

## Quickstart

### Requirements

- Linux x86-64 with glibc 2.17 or newer for the published pip wheel.
- NVIDIA GPU, Pascal generation or newer: Tesla P4, V100, RTX 2000, 3000, 4000 series, T4, A10, A30, A40, A100, L4, L40/L40S, H100, H200, other GPUs in those families, and newer
- NVIDIA driver supporting CUDA 12.4 (R550 or newer).

### Install with pip

Use a fresh virtual environment on Linux x86-64 with Python 3.11 or 3.12. The `openvroomm` package includes
OpenMM 8.6.1 with the OpenVrooMM patches, FastLMI and VroommNonbondedForce, and pip installs the CUDA 12.4
libraries it needs. Your machine needs an NVIDIA driver supporting CUDA 12.4 (R550 or newer).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install openvroomm
python -m openmm.testInstallation
vroomm-check                       # forces, dynamics and a speed comparison on your GPU
```

`openvroomm` provides the `openmm` module, so install it in an environment without another OpenMM. pip doesn't know
it as the `openmm` distribution, so a package that depends on `openmm` (openmmtools, pdbfixer, OpenFF, ...) would pull
PyPI's OpenMM over it: install such packages with `--no-deps` (and their other dependencies separately), or before
`openvroomm`. `import vroommnb` detects an overwritten install and prints how to restore it. On CentOS 7 and
other systems with glibc older than 2.28, use `pip install --only-binary=:all: openvroomm` so pip picks numpy and
scipy releases that still have wheels for them.

### Run your first MD simulation

With the installed environment active and this repository checked out, run the bundled GPCR example: the HCAR2
receptor in a POPC membrane with water and ions (CHARMM36m, 67k atoms, PME 1.2 nm, 4 fs with hydrogen mass
repartitioning):

```bash
cd examples
python simulate_gpcr.py            # OpenVrooMM
python simulate_gpcr.py --stock    # the same run in stock OpenMM, for comparison
```

Each runs 10,000 steps (40 ps), reports ns/day and writes `gpcr.dcd` (`gpcr_stock.dcd` with `--stock`). The first accelerated run spends a minute or
two choosing the pair-list settings (cached afterwards). On an NVIDIA L4 it runs at about 470 ns/day, against
about 200 ns/day in stock OpenMM. `examples/` also has OpenMM's own small protein examples with the two-line change.

### Build from source

For manual steps to build patched OpenMM, FastLMI, and VroommNonbondedForce from source, see
[Building OpenVrooMM from source](BUILDING.md), which also covers
[building the pip wheels](BUILDING.md#build-the-pip-wheels).

### Run a simulation

OpenVrooMM is trivial to use if you already have an OpenMM script. Build your system as normal, then convert its nonbonded forces to use the `vroommnb` plugin:

```python
import vroommnb
system, integrator = vroommnb.accelerate(system, integrator, box=state)
```

Then run as usual! Example scripts are provided.

What `accelerate()` does to your run:
- **Default pair lists.** Pair lists are refreshed on fixed intervals chosen by GROMACS's
  Verlet-buffer criterion, which is about 15% faster than strict lists. The missed-pair force error is at the
  floating-point noise level in our tests. To use strict lists, set `list_tolerance="strict"` (or `None`).
- **A one-time timing step on a new system.** The first `accelerate()` call for a system spends 1-3 minutes of CPU
  choosing the list intervals, prints them, and caches them in `~/.cache/openvroomm/pairlists`. Later calls for the
  same system, temperature and time step are instant. To skip it entirely, pass the printed settings back, e.g.
  `accelerate(..., pair_lists=dict(skin=0.3, rebuild_every=40, prune_buffer=0.05, prune_every=6))`.
- **FastLMI's integrator** replaces a `LangevinMiddleIntegrator`; other integrators are kept (with a warning).

## Package architecture

What are its optimizations?
- **vroommnb**: `VroommNonbondedForce`, a replacement for OpenMM's direct-space nonbonded force and PME. It uses a
  cell-sorted, two-level tile-list pair kernel and a prolate (ESP-like) Ewald splitting with its own smooth PME.
- **fastlmi**: a fused LangevinMiddle integrator step, SETTLE/SHAKE included. It is derived from the
  LangevinMiddleIntegrator in NVIDIA's [cuPotential](https://github.com/NVIDIA/cuPotential) OpenMM plugin
  ([v0.3.5, `plugins/openmm/cpp`](https://github.com/NVIDIA/cuPotential/tree/v0.3.5/plugins/openmm/cpp),
  Apache-2.0); see Attribution.
- **OpenMM patches**: runtime kernels compiled to cubin (so CUDA 12.4 works on R550 drivers), parallel
  Monte Carlo barostat position scaling, barostat energies without the kinetic energy, and a multi-block
  kinetic-energy reduction.

## What makes it fast

The individual timings below are approximate. Some optimizations are synergistic. 

| Optimization | Throughput gain | What it does |
| --- | ---: | --- |
| Default pair lists | **~+15% vs. strict** | Rebuilds pair lists at fixed intervals chosen with the GROMACS Verlet-buffer criterion. |
| Prolate Ewald splitting and custom PME | **+17%** | Splits electrostatics between direct space and a custom PME mesh, using a cheaper direct-space calculation and shared-memory charge spreading. |
| Faster pair kernel | **+12%** | Uses a cell-sorted pair kernel with shared data, integrated Lennard-Jones switching, and force accumulation in sorted order. |
| Fused Langevin integrator (FastLMI) | **+5%** | Combines Langevin position and velocity updates with SETTLE and SHAKE constraint solving in a fused GPU kernel. |
| PME on a parallel CUDA stream | **+3%** | Runs PME grid work on a separate CUDA stream so it can overlap with direct-space force calculations. |
| Pair kernel tuning | **+1–3%** | Uses shared-memory Lennard-Jones tables and cutoff-sized spatial tiles to reduce lookup and pair-check overhead. |
| CUDA graphs | **+1%** | Captures and replays the GPU kernel sequence as a CUDA graph to reduce CPU launch overhead. |
| Strict two-level pair lists | **+2–7%** | Builds a wide candidate list in two levels, then prunes it on the GPU; rebuilds only when atom motion could bring a new pair into range. |
| Cheaper pressure coupling in NPT | **+7–11%** | Parallelizes box rescaling and kinetic-energy reductions, and avoids kinetic-energy work when the barostat does not need it. |
| Cheaper energy calculations for ATM | **~+30%** | Accumulates energy contributions per tile to reduce double-precision pairwise work. |
| Native soft-core forces for OpenFE | **+18%, then +3%** | Computes soft-core Lennard-Jones interactions and applies alchemical parameter updates directly on the GPU. |

**A note on CHARMM NBFIX.** The pair kernel computes Lennard-Jones and Coulomb forces in one pass for both
AMBER and CHARMM. In the CHARMM benchmark it also absorbs OpenMM's separate NBFIX custom force, which handles
special Lennard-Jones parameters for specific atom-type pairs. Switching to this combined pair kernel gave
**+35%** on HCAR2, with OpenMM's PME still in place.

## Use

This complete example loads a solvated PDB, creates an OpenMM system, minimizes it, switches the simulation to
OpenVrooMM's CUDA forces, and runs 10,000 MD steps at a 4 fs timestep. The example input files are in `examples/`; run the script from
that directory. The PDB should already contain hydrogens and solvent compatible with the Amber19/TIP3P-FB force field.

```python
from sys import stdout

import openmm as mm
from openmm import unit
from openmm.app import (DCDReporter, ForceField, HBonds, PME, PDBFile, Simulation,
                        StateDataReporter)
import vroommnb

pdb = PDBFile("input.pdb")
forcefield = ForceField("amber19-all.xml", "amber19/tip3pfb.xml")
system = forcefield.createSystem(
    pdb.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0 * unit.nanometer,
    constraints=HBonds,
)
integrator = mm.LangevinMiddleIntegrator(
    300 * unit.kelvin, 1 / unit.picosecond, 0.004 * unit.picoseconds
)
cuda = mm.Platform.getPlatformByName("CUDA")
simulation = Simulation(pdb.topology, system, integrator, cuda, {"Precision": "mixed"})
simulation.context.setPositions(pdb.positions)
simulation.minimizeEnergy()  # minimize before converting the forces

simulation = vroommnb.accelerate_simulation(simulation)
simulation.reporters.append(DCDReporter("output.dcd", 1000))
simulation.reporters.append(
    StateDataReporter(stdout, 1000, step=True, potentialEnergy=True, temperature=True)
)
simulation.step(10_000)
```

`accelerate_simulation()` carries positions, velocities, box vectors, parameters and reporters into the accelerated
simulation. To inspect the conversion before running, call `vroommnb.check(system)`; to convert a System and
integrator before creating a `Simulation`, use `system, integrator = vroommnb.accelerate(system, integrator, box=state)`.

`accelerate()`:
- converts the NonbondedForce and the LJ (CHARMM NBFIX tables, any 12-6 CustomNonbondedForce, or AMBER-style LJ)
  into one `VroommNonbondedForce`, with prolate PME;
- folds 1-4 LJ CustomBondForces into its exceptions;
- replaces a `LangevinMiddleIntegrator` with FastLMI's;
- leaves everything else alone: bonded forces, CMAP, barostats, reporters, checkpoints.

It emits a `vroommnb.PerformanceWarning` when something will cost speed, for example more than 64 LJ types or a
CustomNonbondedForce left in OpenMM. `verbose=True` prints the full conversion report.

### Free energy

- **Alchemical charges:** NonbondedForce particle or exception offsets on global parameters are evaluated natively,
  with lambda updates on the GPU.
- **Soft-core LJ:** two common Beutler forms, and OpenFE's hybrid-topology soft-core, are evaluated natively.
  Other forms stay in OpenMM.
- **OpenFE:** `import vroommnb.openfe; vroommnb.openfe.enable()`, or `VROOMMNB_OPENFE=1 openfe quickrun ...`. This runs
  OpenFE's RelativeHybridTopologyProtocol unchanged, with the accelerated System and FastLMI. The hook's options and state are per process (module-level): run one
  accelerated OpenFE run per process at a time, and do not change `enable()` options while a run is in progress.
  With FastLMI the hybrid System's CMMotionRemover is removed and FastLMI removes the center-of-mass motion at the
  remover's frequency, at least every 100 steps (as `accelerate()` does).
- **ATM:** AToM-OpenMM's ATMForce picks the force up as a nonbonded force. Set `INTEGRATOR = langevinmiddle` in the
  AToM control file to use FastLMI.

### Pair lists

VroommNonbondedForce keeps two levels of pair lists. An outer list holds the pairs within the cutoff plus a skin and
is rebuilt from scratch now and then; an inner list, pruned from it on the GPU, holds the pairs within the cutoff plus
a small buffer and is what the force kernel reads every step. There are two modes for deciding when to refresh them:

| Mode | When lists are refreshed | Use it for |
|---|---|---|
| **Default** (fixed-interval) | Every `rebuild_every` steps (outer) and `prune_every` steps (inner), with intervals chosen so that pairs missed between refreshes stay within GROMACS's Verlet-buffer tolerance | Ordinary MD with a `LangevinMiddleIntegrator` (about 15% faster) |
| **Strict** | Whenever an atom could have moved far enough to bring a new pair inside the cutoff, checked on the GPU every step | Runs where no pair may ever be missed: energy minimization, other integrators, NVE energy-conservation tests, or when you want results independent of the buffer tolerance |

With default lists a pair can, rarely, enter the cutoff a few steps before the next refresh and be missed until then.
The tolerance bounds the energy drift this causes (GROMACS's default, 0.005 kJ/mol/ps per atom); in our tests the
missed-pair force errors stayed at the floating-point noise floor. Strict lists never miss a pair.

Choosing the mode in `accelerate()` / `accelerate_simulation()`:

- **Default:** `list_tolerance="auto"`. The intervals are chosen from the System, positions (pass `box=state` or
  `positions=`), temperature and time step of a `LangevinMiddleIntegrator`. If these are not available,
  `accelerate()` falls back to strict lists and warns. The first call for a System takes 1-3 minutes of CPU; the
  result is cached in `~/.cache/openvroomm/pairlists` (per System, temperature, time step and tolerance;
  `VROOMMNB_LIST_CACHE=0` turns the cache off), so later calls are instant.
- **Another tolerance:** a number, e.g. `list_tolerance=0.001` (tighter, closer to strict, slower).
- **Strict:** `list_tolerance="strict"` (or `None`), or `pair_lists="strict"` (`"exact"` remains as a legacy alias).
- **Fixed intervals set directly, with no timing step:**
  `pair_lists=dict(skin=0.4, rebuild_every=40, prune_buffer=0.05, prune_every=6)`. `skin` (nm) is the outer list's
  margin beyond the cutoff, `rebuild_every` (steps) how often it is rebuilt, `prune_buffer` (nm) the inner list's
  margin, and `prune_every` (steps) how often it is re-pruned. The first default run prints the values it chose, so
  you can pass them back.

- **Replica exchange and annealing:** the lists are chosen for the integrator's temperature and step size, and atoms
  move farther when hotter or with a longer step. Pass `list_temperature=` the hottest state the run will reach (as
  GROMACS sizes its buffer for the highest temperature), for example the top replica of openmmtools' `MultiStateSampler`,
  which changes one integrator's temperature with `setTemperature`; the lists are chosen for the larger of that and the
  integrator's temperature. As a safety net the force remembers the temperature and step size its lists were chosen for
  (`getPairListTemperature()`, `getPairListStepSize()`; unknown, and not checked, with `pair_lists=dict(...)` or a file
  from an older version) and compares them with FastLMI's on every evaluation, at no measurable cost. If the integrator is
  more than 0.1% hotter, or steps longer, the force evaluates with strict lists (exact, slower) and prints one warning to
  stderr; when `setTemperature` / `setStepSize` bring the conditions back it returns to the fixed schedule. Integrators
  other than FastLMI are not checked (a CompoundIntegrator is: its current member counts).

The settings are stored on the force and serialized with the System.

## Accuracy and limits

- **Absolute energies:** they differ from stock PME by a few kJ/mol, because prolate splitting is a different, more
  accurate approximation. Compare relative quantities.
- **Validation:**
  - The patched build passes OpenMM's own test suite. OpenVrooMM's tests cover force conversion, API behavior,
    serialization, reference kernels, pair-list handling, soft-core forces, and OpenMMTools compatibility. Run them
    with `python tests/run.py --tier quick|most|all` (see `tests/README.md`).
  - Force and energy results were compared with stock PME and with PME converged to a tighter tolerance; list-buffer
    runs were also checked against strict lists along dynamics.
  - Dynamics checks include NVE energy drift, NPT box and density behavior, NVT ensemble properties, and FEP energy
    differences across lambda states, all compared with stock OpenMM.
- **Box:** at least 3 nonbonded cutoffs wide. Rectangular, or triclinic in OpenMM's reduced form.
- **Currently unsupported force types:** LJ-PME; sigma/epsilon parameter offsets; dU/dlambda derivatives.
- **LJ types:** at most 256; more than 64 use a slower kernel.
- **Untested:** virtual sites and Drude particles.
- **Minimization:** we recommend minimizing raw structures with stock OpenMM first, before calling `accelerate`. Each pair's LJ
  force/r is capped at 1e5 kJ/mol/nm², far above equilibrated values (heavy-atom pairs reach it closer than about 0.21 nm,
  at ~350 kJ/mol): closer in, the force no longer grows, and the energy is its exact integral, so minimizers still work.
  Severe clashes resolve more weakly, and the energy of a structure with clashes is lower than stock OpenMM's.
- **Many simulations on one GPU:** with several processes sharing a GPU by time-slicing (more than a couple, without
  NVIDIA MPS), runs can rarely stop with "an illegal memory access" (about 3% of 40 ps runs with 6 processes on an L4).
  It comes from cuFFT running on a parallel CUDA-graph branch while the driver switches between processes, and does not
  happen under MPS. Run with MPS, or set `VROOMMNB_PME_OVERLAP=2` (about 4% slower).
- **Reproducibility:** runs are not bit-for-bit reproducible. Float atomics and the per-step sort order make
  trajectories diverge after a few hundred steps, as in most GPU MD engines, and energies vary by about 0.01-0.03
  kJ/mol between evaluations. But these trajectories are all sampling the same distribution!
- **Loading saved Systems:** `import vroommnb` before deserializing a System or reading OpenFE storage that
  contains a `VroommNonbondedForce`.

## Repository layout

| Path | Contents |
|---|---|
| `vroommnb/` | The nonbonded force: C++ API, CUDA and reference kernels, serialization, Python package, tests |
| `fastlmi/` | The fused integrator |
| `conda/` | rattler-build recipe and build scripts, `build_channel.sh`, installer, install check |
| `patches/` | OpenMM 8.6.1 patches (`git format-patch`) |
| `ARCHITECTURE.md` | The pipeline and every environment variable |

## Attribution and licenses

OpenVrooMM-authored code is MIT; some included or derived files have their own terms. See [NOTICE](NOTICE) for the
component-by-component license details.

- **OpenVrooMM-authored code:** MIT, Copyright (c) 2026 Daniel D. Richman (`LICENSE`), except components and files
  identified in `NOTICE` as having their own licenses.
- **OpenMM and our patches:** OpenMM is MIT, with LGPL for the CUDA/OpenCL/HIP platforms. OpenMM is not included
  here; the patches in `patches/` are under the licenses of the OpenMM files they modify.
- **fastlmi:** derived from the LangevinMiddleIntegrator of NVIDIA's cuPotential OpenMM plugin,
  [v0.3.5, `plugins/openmm/cpp`](https://github.com/NVIDIA/cuPotential/tree/v0.3.5/plugins/openmm/cpp),
  Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, Apache License 2.0. NVIDIA's license is in
  `fastlmi/LICENSE`; our modifications are listed in `fastlmi/NOTICE` and NVIDIA's own notice is kept as
  `fastlmi/NOTICE.cuPotential`. `fltflt.hpp` is from NVIDIA [MatX](https://github.com/NVIDIA/MatX) (BSD-3-Clause).
  fastlmi does not use or ship the proprietary cuPotential runtime. The prebuilt fastlmi conda package carries the
  same LICENSE and NOTICE files.
- **pocketfft:** used by the reference kernel, BSD-3-Clause (`vroommnb/platforms/reference/src/third_party/`).

`NOTICE` lists the third-party components and their licenses.

This project was developed with substantial AI assistance (Anthropic's Claude).
