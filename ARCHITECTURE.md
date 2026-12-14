# Architecture

How VroommNonbondedForce and FastLMI work, where the code is, and every environment variable the code reads. Usage and
building are in README.md.

## VroommNonbondedForce

### What it computes

One OpenMM `Force` (`VroommNB::VroommNonbondedForce`) for all non-bonded direct-space terms. For every non-excluded pair
within the cutoff it adds switched LJ from a type table, `S(r) (A_ab/r^12 - B_ab/r^6)`, and Coulomb, either
`erfc(alpha r)/r` (Ewald; reciprocal space stays in a NonbondedForce with direct space off) or `1/r - u_lr(r)` with
a general long-range kernel given as polynomials (`setLongRangeKernel`; the converters use prolate/ESP splitting).
With `setReciprocalSpace` the force also computes the matching smooth-PME reciprocal space, self and neutralizing
background energies, so the NonbondedForce is removed. Exceptions (1-2, 1-3, 1-4 and exclusions) are the force's
own, as are the dispersion correction, alchemical charge offsets on global parameters, soft-core LJ between an
alchemical group and its environment (`setSoftcore`) and the group's intramolecular LJ (`setIntraLJ`).

The Python package (`vroommnb`) builds this force from an ordinary System: `convert_system` /
`convert_charmm` (erfc), `convert_charmm_prolate` (prolate splitting with its own PME), and `accelerate` (prolate,
plus FastLMI's integrator), after `check` has reported what it will do.

### One evaluation

`CudaCalcVroommNonbondedForceKernel::execute` runs one of two paths, each captured as one CUDA graph per energy flag
(re-captured when the box or a buffer address changes; `VROOMMNB_GRAPH=0` launches kernel by kernel):

1. **Sort** (`kernels/sort.cuh`). Atoms are wrapped into the brick `[0, Lx) x [0, Ly) x [0, Lz)` of OpenMM's
   reduced box and binned into xy columns (about 0.6 nm wide, or the cutoff for cutoffs up to 0.8 nm) of 0.05 nm z
   bins (`binAtoms`). A cub scan gives each bin's start, `scatterAtoms` writes positions, types and the
   sorted <-> OpenMM index maps, and each column is cut into chunks of 16 consecutive sorted atoms
   (`countChunks` / `fillChunks`, or `scanBuildChunks` in one block for in-graph rebuilds).
2. **Pair search.**
   - *Two-level tile lists* (tl2; fixed-interval lists at any cutoff, strict lists below 1.1 nm; `enqueueTl2`; `kernels/tilelists.cuh`). On a rebuild
     the sort is frozen: `buildTileLists` writes each (chunk, stencil part) warp's outer list, every candidate
     within cutoff + 0.3 nm of the chunk's bounding box, as packed (sorted index, image code) entries.
     `pruneTiles` keeps the entries within cutoff + 0.1 nm of some chunk atom (the inner list). Each step
     `tl2Gather` reads the current positions in the frozen order and finds the two largest displacements since
     the last prune and the last rebuild; when they could have closed a skin it sets device flags, and the
     rebuild and prune kernels in the same graph run only then (guaranteed mode: no pair is missed). Rebuilds are
     also forced by box changes, atom reordering and charge updates.
     `accelerate()` normally selects the *fixed-interval* mode instead (`setPairListParameters(FixedInterval, ...)`,
     at any cutoff): the outer list is rebuilt and the inner list pruned on step intervals chosen by
     `listbuffer.choose()` (GROMACS's Verlet-buffer criterion, tolerance 0.005 kJ/mol/ps per atom), with no
     displacement trigger. Evaluations without an integrator step in between (minimization, `getState`) still
     rebuild. Positions replaced from outside (`setPositions`, `setState`, `loadCheckpoint`) are caught without an OpenMM
     patch: OpenMM calls `Integrator::stateChanged(State::Positions)`, which FastLMI's integrator counts
     (`getPositionsVersion()`); `FastLMIProbe.cpp` (VroommNBCUDA links `libFastLMI.so`, so the `dynamic_cast` sees one
     typeinfo) reads the counter, also summed over the members of a `CompoundIntegrator` whose members are all FastLMI, and a
     changed count makes that evaluation take the strict displacement trigger. Under any other integrator the fixed-interval
     lists instead run a jump detector fused into the per-step gather (an atom that moved more than the prune buffer since the
     previous evaluation rebuilds on the device; about 10 us per step). `VROOMMNB_JUMP=0/1` forces it off/on.
     The fixed lists' conditions (`setPairListConditions`: the hottest temperature and the step size they were chosen for;
     `accelerate()` sets them, `list_temperature=` raises the temperature; 0 = unknown, serialized in the `PairList` node, absent
     in older files) are compared on every evaluation with FastLMI's current temperature and step size (`fastlmiConditions`
     in `FastLMIProbe.cpp`: the integrator, or a `CompoundIntegrator`'s current member; host reads only). Above them
     (T by more than 1e-3, dt by more than 1e-6, relative) `outrun` makes that evaluation use the strict displacement trigger with the strict
     inner buffer, like an unstepped one (same trigger graph; the rebuild is forced on each change of `outrun`), with a
     one-time stderr warning; REMD's `setTemperature` and annealing therefore never miss pairs. Like the barostat's box switch
     it needs no sync, but it is reversible.
     `list_tolerance="strict"` (or `None`) keeps the guaranteed mode; the choice is cached in `~/.cache/openvroomm/pairlists`.
   - *Per-step search* (fused; strict lists at 1.1 nm and above, `enqueue`): the pair kernel itself walks the column stencil
     every step, keeping candidates in a per-warp ring.
   - Triclinic boxes use the same paths; candidates come from `triRanges`, which enumerates the lattice images of
     the columns within reach, instead of the rectangular stencil.
3. **Pair kernel** (`kernels/pair.cuh`). `pairKernel2`: a warp per (chunk, stencil part); each lane holds two i
   atoms of the chunk and one of 32 j atoms, the j atoms rotate within 8-lane groups by shuffles, the LJ table
   (pre-scaled by 12 and 6) sits in shared memory (at most 64 types), and forces go to a float buffer in sorted
   order (`flushSorted` adds it into OpenMM's fixed-point buffer at the end). The chunk's own atoms lead its first
   tile, whose diagonal test counts each pair once. Template flags select energy, long-range kernel vs erfc,
   switch, list vs search and triclinic search at compile time. More than 64 LJ types use `pairKernelSub` (two
   8-atom sub-chunks per warp, LJ table from global memory, per-step search). The pair kernels never test
   exclusions: excluded pairs within the cutoff get the normal terms, with each pair's LJ force/r capped
   at 1e5 kJ/mol/nm^2 (`kernels/terms.cuh` `ljCap`) so bonded neighbours stay finite in fp32. Inside the cap the energy
   is the integral of the capped force from the type pair's cap point (r1^2, E(r1)), tabulated at initialization
   (`vroommnb/internal/LJCap.h`), so the force stays its exact gradient; force-only kernels need only the clamp.
4. **Exceptions** (`kernels/exceptions.cuh`). One thread per exception: it subtracts what the pair kernel added
   (`qq/r` and the same capped LJ) and adds the exception's own Coulomb `cp/r` and LJ, so the reciprocal-space
   part `qq u_lr` (or `qq erf/r`) cancels exactly. Entries are independent: a pair listed twice is subtracted and
   re-added twice (OpenMM's NonbondedForce refuses repeated pairs; here nothing merges or checks them), so list each
   pair once, as the converters do.
5. **Mesh** (`kernels/mesh.cuh`, host side `CudaVroommNBReciprocal.cu`), when the force has its own reciprocal
   space. It runs on a second, high-priority stream that forks from the main one once sorted positions exist (after the
   sort, or tl2's per-step gather): a parallel branch of the graph
   (`VROOMMNB_PME_OVERLAP=0` keeps it on the main stream). `spreadCharges` works on the cell sort: one
   block per tile of 2 x 2 columns by a z slab accumulates its atoms' B-spline footprint in shared memory as
   32-bit fixed point and flushes it to the grid. Then cuFFT R2C, `convolve` with the influence function (built
   on the GPU by `buildInfluence` whenever the box changes), cuFFT C2R, and `gatherForces` over the same tiles.
6. **Alchemical terms** (`kernels/alchemical.cuh`, host side `CudaVroommNBAlchemical.cu`). The group's atoms are
   gathered (`alchGather`), unwrapped around one atom, and bounded by a sphere (`alchCenter`); environment atoms
   inside the sphere grown by the cutoff are compacted into a list (`alchCompact`); `softcoreKernel` evaluates
   group x list in 32 x 32 tiles and `intraKernel` the group's own pairs. These read OpenMM's positions directly,
   independently of the sort.

Box changes (barostats): grid buffers are allocated with ~6% headroom per axis, so most box changes keep them and
the captured graph is updated in place (`cudaGraphExecUpdate`); tl2 rebuilds its lists on every box change.
Captured graphs are destroyed whenever a buffer is reallocated.

Interaction-group CustomNonbondedForces left in OpenMM (e.g. an unrecognized soft-core form) only get neighbour
lists when OpenMM's NonbondedUtilities uses a cutoff. Once the NonbondedForce is gone nothing registers one, so
`setupGroupLists` registers an empty cutoff interaction and sets the lists' rebuild flag from its own displacement
check (`groupListCheck`).

### Reference/CPU kernel

`platforms/reference/src` (`libVroommNBReference.so` in `lib/plugins`) implements the same force for OpenMM's
Reference and CPU platforms, in double precision with plain single-threaded loops; speed is not a goal. It exists
for OpenMM 8.6's GPU L-BFGS minimizer: when the forces overflow the GPU's fixed-point sums (~2e9 kJ/mol/nm),
`CommonMinimizeKernel::evaluateCpu` re-evaluates the System on a CPU Context (platform "CPU", else "Reference"),
which can only be created if every force has a kernel there. It also allows testing without a GPU
(`tests/vroommnb/test_reference.py`).

- The CUDA code is the definition: direct space over non-excluded pairs within the cutoff (cell grid over the
  brick-wrapped atoms, each pair image once; box at least two cutoffs wide), exceptions as `exceptions.cuh`
  amounts to (`cp/r - qq L(r)` with `L` = `u_lr` or `erf(alpha r)/r` inside the cutoff and `1/r` beyond, a pair named
  by several exceptions included), smooth PME with the force's grid, order, H table (linear interpolation) and
  influence function on the half spectrum with `buildInfluence`'s conventions (pocketfft, vendored in
  `third_party/`, for the FFTs), the self, background and dispersion energies; rectangular and triclinic boxes.
- **The same per-pair LJ cap as CUDA.** The CUDA pair kernels cap each pair's LJ force/r (`ljCap`, with the energy its
  integral) so that excluded bonded pairs, which they compute and the exception kernel subtracts again, stay finite in
  fp32. The CPU kernel skips excluded pairs, so it would not need the cap, but it applies it anyway (with the same cap
  points, `vroommnb/internal/LJCap.h`): OpenMM 8.6's
  GPU minimizer evaluates some points of a line search on the GPU and others on a CPU Context (when the fixed-point
  forces overflow), and with an uncapped CPU kernel those were two different energy functions at clashes, so the line
  search stalled (an overstretched 1e10 kJ/mol/nm^2 bond: no progress; with the cap it converges).
- Soft-core and intramolecular LJ (`setSoftcore`, `setIntraLJ`, FEP) are not implemented yet: Context creation on
  the CPU platforms throws, so such Systems cannot use the minimizer's CPU fallback.
- Registration: `registerKernelFactories` adds the factory to every loaded platform that is a `ReferencePlatform`.
  The CPU platform derives from it and keeps the Reference `PlatformData` (positions, forces, box) as the context's
  platform data (its own data is in a separate table), so the one kernel serves both.

### Files

| Path | Contents |
|---|---|
| `vroommnb/openmmapi/` | `VroommNonbondedForce.h/.cpp` (the API, its limits `MAX_TYPES`, `MAX_POLY_TERMS`), `Kernels.h` (the kernel interface) |
| `vroommnb/serialization/` | XmlSerializer proxy for VroommNonbondedForce |
| `vroommnb/platforms/cuda/src/CudaVroommNBKernel.hpp` | the CUDA kernel class: buffers, settings, graph state |
| `.../FastLMIProbe.cpp` | reads FastLMI's positions-replaced counter from the Context's integrator |
| `.../CudaVroommNBKernel.cu` | pipeline map; initialize, setCharges, setupGrid (sort grid, stencil, list capacity), execute, enqueueTl2, enqueue, graphs |
| `.../CudaVroommNBReciprocal.cu` | initReciprocal, setupReciprocal (influence function), executeReciprocal (the mesh sequence) |
| `.../CudaVroommNBAlchemical.cu` | setupGroupLists, updateGroupListFlag, initAlchemical, setSoftcoreValues, enqueueAlchemical |
| `.../kernels/common.cuh` | constants, `Params` / `PmeParams`, warp reductions, fixed-point force accumulation, image helpers, error macros |
| `.../kernels/sort.cuh` | binAtoms, scatterAtoms, countChunks, fillChunks, scanBuildChunks |
| `.../kernels/terms.cuh` | capped and switched LJ (`ljTermT`, `ljTerm`, `ljTermScaled`), erfc constants |
| `.../kernels/tilelists.cuh` | triRanges, buildTileLists, pruneTiles, clGather, tl2Gather, tl2Refresh |
| `.../kernels/pair.cuh` | pairKernel2, pairKernelSub, flushSorted |
| `.../kernels/exceptions.cuh` | exceptionKernel |
| `.../kernels/mesh.cuh` | B-splines, spreadCharges, convolve, gatherForces, buildInfluence, host-side B-spline moduli |
| `.../kernels/alchemical.cuh` | alchGather, alchCenter, alchCompact, softcoreKernel, intraKernel, groupListCheck / Refresh |
| `.../CudaVroommNBKernelFactory.cpp` | plugin registration |
| `vroommnb/platforms/reference/src/` | `ReferenceVroommNBKernel.h/.cpp` (the Reference/CPU kernel), `ReferenceVroommNBKernelFactory.cpp` (registration), `third_party/pocketfft_hdronly.h` (+ license) |
| `vroommnb/python/vroommnb.i` | SWIG interface |
| `vroommnb/python/vroommnb/` | `__init__.py` (plugin loading, re-exports), `convert.py` (converters), `lj.py` (LJ force detection, `LJTables`), `alchemical.py` (soft-core / intramolecular LJ recognition), `ljfit.py` (12-6 fits, 1-4 folding, LJ long-range correction), `prolate.py` (the prolate splitting), `accelerate.py` (`check`, `accelerate`, `accelerate_simulation`), `limits.py` (constants mirroring the C++ side) |
| `tests/` | the test suite: `run.py` (tiered runner), `vroommnb/test_*.py`, `fastlmi/test_*.py`; see `tests/README.md` |
| `vroommnb/*.py` | validation and benchmark scripts (`validate*.py`, `nve_test.py`, `npt_test.py`, `ensemble_test.py`, ...) and `tune.py` |

Each kernel header with `__global__` functions is included by exactly one host `.cu` file, the one that launches
them: the library is built without relocatable device code, so a kernel must be launched from its own translation
unit, and a second include would compile a second copy.

## FastLMI

`FastLMI::LangevinMiddleIntegrator` is OpenMM's LangevinMiddle (BAOAB) integrator reimplemented on the CUDA platform,
from NVIDIA's cuPotential OpenMM plugin (Apache-2.0; `fastlmi/NOTICE` lists the modifications). Its kernels are
compiled ahead of time (no NVRTC) and it solves constraints itself: SETTLE for rigid waters and SHAKE for
hydrogen clusters (systems needing CCMA are rejected at initialization).

- **Fused step** (the default): one kernel, `fusedLangevinMiddleStep` (`FusedChains.cuh`), runs the whole step for
  every SETTLE cluster, SHAKE cluster and free atom: velocity update, velocity constraints, the position half
  steps and position constraints. A cluster's chain touches only its own atoms and the Philox noise is keyed on
  the atom and step, so one warp can run a chain with only warp-level synchronization. It runs on OpenMM's stream.
- **Separate kernels** (`FASTLMI_FUSED_INTEGRATOR=0`, or a massless constrained atom): Part1/2/3 and the SETTLE /
  SHAKE solvers (`Constraints.cuh`, `ConstraintKernels.cuh`), captured into a CUDA graph on FastLMI's own stream,
  with SETTLE and SHAKE on two forked branches.
- **Mixed precision** uses native double where FP64 is fast and float-float (`fltflt.hpp`, from MatX) where it is
  slow (GeForce, Pascal); the choice is measured once per device.
- Center-of-mass motion removal can run inside the integrator (`setComFrequency`), replacing a CMMotionRemover;
  `accelerate()` removes the CMMotionRemover when it swaps in FastLMI's integrator and removes the motion at its frequency
  but at most every 100 steps (GROMACS's default `nstcomm`; `accelerate.COM_MIN_INTERVAL`), since every step costs
  2-4% of MD for no physical difference under a thermostat.
- Checkpoints store the seed and the device step counter.

Files: `fastlmi/openmmapi/` (API), `fastlmi/serialization/` (XmlSerializer proxy), `fastlmi/platforms/cuda/src/`
(`CudaLangevinMiddleKernel.cu/.hpp` host code and launchers; `Constraints.cuh`, `ConstraintKernels.cuh`,
`SettleLanes.cuh`, `FusedChains.cuh` kernels; `ConstraintClusters.hpp` OpenMM's constraint clustering;
`common.cuh`, `fltflt.hpp`, `CudaGraphEnv.hpp`), `fastlmi/python/`.

## Environment variables

Every `VROOMMNB_*` and `FASTLMI_*` variable the code reads. Status: *user* (documented knobs), *developer*
(diagnostics and A/B switches), *experimental* (changes results or can miss pairs). The C++ ones are read when a
Context is created, unless noted.

| Variable | Default | Meaning | Status |
|---|---|---|---|
| `VROOMMNB_PLUGIN_DIR` | OpenMM's plugin directory | where `import vroommnb` loads `libVroommNBCUDA.so` from | user |
| `VROOMMNB_SKIP_RIGID_WATER` | off | `=1`: `accelerate()`'s `skip_rigid_water` default on (drop exclusion corrections inside rigid waters; dynamics only) | user |
| `VROOMMNB_SOFTCORE` | on | `=0`: leave soft-core and intramolecular LJ forces in OpenMM instead of absorbing them (converter) | user |
| `VROOMMNB_HYBRID_SOFTCORE` | on | `=0`: leave OpenFE's hybrid-topology soft-core sterics force in OpenMM (converter) | user |
| `VROOMMNB_OPENFE` | off | `=1`: `vroommnb-openfe.pth` enables `vroommnb.openfe` (OpenFE RBFE on openvroomm) in every Python started in the env; the hook's options and state are per process, so run one accelerated OpenFE run per process at a time | user |
| `VROOMMNB_COLUMN_WIDTH` | cutoff if <= 0.8 nm, else 0.6 | sort column width (nm); overrides `setColumnWidth` | user (tuning) |
| `VROOMMNB_SPLIT` | from the SM count (~50 warps per SM), 1-3 | warps per 16-atom chunk in the pair kernels | user (tuning) |
| `VROOMMNB_PME_SLAB` | 3.0 | z extent of a mesh tile (nm) | user (tuning) |
| `VROOMMNB_PME_OVERLAP` | 1 | `=0`: mesh on the main stream instead of a parallel branch. `=1` (default): the mesh runs beside the pair kernel, also inside captured CUDA graphs. `=2`: beside it only in eager launches, about 4% slower MD: use it (or MPS) when many processes share one GPU by time-slicing, where cuFFT on a parallel graph branch can hit an intermittent illegal memory access (a driver/cuFFT interaction, never seen under MPS) | user (tuning) |
| `VROOMMNB_TILE_CAP` | 2.0 | tl2 list capacity as a multiple of the estimated candidates; raise it on a tile-list overflow error | user |
| `VROOMMNB_GRAPH` | 1 | `=0`: launch kernels one by one, no CUDA graphs | developer |
| `VROOMMNB_ALGO` | `tl2` below 1.1 nm, else `fused` | pair algorithm: `tl2` (two-level tile lists) or `fused` (per-step search) | developer |
| `VROOMMNB_SUBCHUNK` | on above 64 LJ types | `=1`: always pairKernelSub (per-step search); `=0`: never (more than 64 types then fail) | developer |
| `VROOMMNB_SKIN` | 0.3 | tl2 outer-list skin (nm) | developer |
| `VROOMMNB_PRUNE_SKIN` | 0.1 | tl2 inner-list skin (nm) | developer |
| `VROOMMNB_JUMP` | by integrator | fixed-interval lists: `1` always run the jump detector, `0` never (default: only without FastLMI) | experimental |
| `VROOMMNB_TL2_SAFE` | 1 | `=0`: refresh lists at fixed intervals instead of on the displacement trigger; can miss pairs | experimental |
| `VROOMMNB_NLIST_EVERY` | 20 | outer-list rebuild interval (steps), only with `VROOMMNB_TL2_SAFE=0` | experimental |
| `VROOMMNB_PRUNE_EVERY` | 5 | inner-list prune interval (steps), only with `VROOMMNB_TL2_SAFE=0` | experimental |
| `VROOMMNB_LIST_CACHE` | 1 | `=0`: don't read or write the cache of chosen pair-list settings (`accelerate()`) | user |
| `VROOMMNB_LIST_CACHE_DIR` | `~/.cache/openvroomm/pairlists` | where `accelerate()` caches chosen pair-list settings | user |
| `VROOMMNB_TL2_STATS` | unset | set: print tl2 rebuild / prune counts at each overflow check (about every 50 steps); read at run time | developer |
| `VROOMMNB_GROUP_LISTS` | 1 | `=0`: no neighbour-list flag for interaction-group forces left in OpenMM | developer |
| `VROOMMNB_DEVICE_OFFSETS` | 1 | `=0`: recompute and upload every charge on a lambda change (host) instead of applying the offsets on the device | developer |
| `VROOMMNB_MESH_V` | 7 | mesh tile indexing bits: 1 incremental tile walk, 2 gather reuses the spread's tile bounds, 4 batched halo loads (0: the pre-2026-12 kernels) | developer |
| `VROOMMNB_MESH_TBS`, `VROOMMNB_MESH_TBG` | 256, 256 | threads per tile for spreading / gathering | developer |
| `VROOMMNB_MESH_AUTOSLAB` | 1 | triclinic boxes: choose the slab height from the sheared footprint | developer |
| `VROOMMNB_MESH_CG` | 2 | mesh tile = CG x CG columns (1 or 2) | developer |
| `FASTLMI_PLUGIN_DIR` | OpenMM's plugin directory | where `import fastlmi` loads its CUDA plugin from | user |
| `FASTLMI_CUDA_GRAPH` | 1 | `=0`: no CUDA graph for the separate-kernel integrator path. Only FastLMI reads it: its comment in `CudaGraphEnv.hpp` (one switch for the nonbonded and integrator graphs) dates from cuPotential; VroommNonbondedForce's graphs are `VROOMMNB_GRAPH` | developer |
| `FASTLMI_INTEGRATOR_GRAPH` | 0 | `=1`: put the fused step into the graph on FastLMI's stream too | developer |
| `FASTLMI_FUSED_INTEGRATOR` | 1 | `=0`: the separate kernels instead of the fused step | developer |
| `FASTLMI_MIXED_COMPUTE` | `auto` | mixed precision arithmetic: `fltflt`, `double` or `auto` (measured per device) | developer |
| `FASTLMI_FUSED_BLOCKS_PER_SM` | from occupancy | fused-step grid, blocks per SM (0: one block per work unit) | developer |
| `FASTLMI_FUSED_HEAVY_SIZE` | 3 | SHAKE cluster size that gets an SM of its own in the fused step (0: off; mixed precision only) | developer |
| `FASTLMI_FUSED_REPORT_CONFIG` | unset | `=1`: print the fused step's launch configuration as JSON | developer |
| `FASTLMI_FUSED_TRACE` | unset | `first[,count]`: per-block timing trace of fused launches `first` .. `first+count-1` | developer |

Dead: `VROOMMNB_TILELIST`, `VROOMMNB_TL_SCHED`, `VROOMMNB_SFORCE`, `VROOMMNB_EXCLUSIONS`, `VROOMMNB_IPL`,
`VROOMMNB_PERSIST` and `VROOMMNB_STEP_FUSE` are no longer read (their code paths were removed); setting them has
no effect.

The patched OpenMM (`patches/`) adds `OPENMM_CUDA_NEIGHBOR_PADDING` (neighbour-list padding as a fraction of the
cutoff, default 0.08) and `OPENMM_CUDA_COMPILE_PTX` (`=1`: NVRTC emits PTX instead of a cubin).
