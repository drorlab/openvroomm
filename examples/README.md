# Examples

`simulate_gpcr.py` is the main example: a 67k-atom membrane protein, the kind of system the speedups in the main
README were measured on. Run `python simulate_gpcr.py` and `python simulate_gpcr.py --stock` to compare.

The others are OpenMM's own example scripts (OpenMM 8.6.1, `examples/python-examples`), changed by two lines each: `import vroommnb`,
and `vroommnb.accelerate_simulation(simulation)` after the usual stock-OpenMM energy minimization.

| Script | Input | System |
|---|---|---|
| `simulate_gpcr.py` | `gpcr/` (serialized System, equilibrated State, PDB; xz) | HCAR2 GPCR in POPC, CHARMM36m, 67k atoms, PME 1.2 nm, 4 fs HMR |
| `simulate_pdb.py` | `input.pdb` + Amber19 / TIP3P-FB from OpenMM's force fields | solvated protein, 8.9k atoms, PME 1 nm |
| `simulateAmber.py` | `input.prmtop`, `input.inpcrd` | the same system from AMBER files |

```bash
cd examples
~/envs/vroomm/bin/python simulate_pdb.py
```

`accelerate_simulation()` builds a new Simulation on the converted System and carries over positions, velocities,
the box, parameters and reporters. In your own scripts you can instead convert at the System level, before creating
the Simulation: `system, integrator = vroommnb.accelerate(system, integrator)`.

Both examples use a 4 fs timestep. The first run spends a little time choosing the default fixed-interval pair-list settings (cached afterward in `~/.cache/openvroomm/pairlists`).

OpenMM's inputs are small (8.9k atoms), so the speedup is smaller than on the 70k-atom systems in the main README;
the examples show usage, not performance. OpenMM's CHARMM example runs in vacuum without a cutoff, which
VroommNonbondedForce does not support (it needs PME), so it is not included.

The `input.*` files are OpenMM's, under OpenMM's license (`OPENMM_LICENSE.txt`). The HCAR2 system in `gpcr/` was
built by the Dror lab (CHARMM36m).
