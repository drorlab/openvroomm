# Tests

`run.py` runs the suite by tier, each test script in its own process. It writes one log per test and exits nonzero if
any test fails. Run it from an environment with openvroomm installed and a CUDA GPU:

```bash
python tests/run.py --tier quick     # API, conversion, alchemical, force switch, serialization, FastLMI (minutes)
python tests/run.py --tier most      # + edge cases, reference kernels, list tolerance, accelerate, OpenMMTools (~30 min on an L4)
python tests/run.py --tier all       # + NVE energy drift, water self-diffusion, ensemble checks vs stock (statistical, long runs)
python tests/run.py --only edge_cases reference
```

- **Systems.** Tests that need a solvated system use `--system DIR`: `system_hmr.xml` and `equilibrated_state.xml`,
  plus `solvated.pdb` for the accelerate test. Without it they use the bundled GPCR example (`examples/gpcr`, unpacked
  once to `~/.cache/openvroomm/tests`).
- **Skips.** Tests whose inputs weren't given are reported as SKIP: `--charmm` and `--amber` for the converter test,
  and `--openfe-hybrid` for the soft-core test. The ensemble test needs physical_validation
  (`pip install --no-deps -r tests/requirements.txt`; `--no-deps` keeps pip from replacing the bundled openmm) and is
  reported as SKIP without it.
- **Layout.** `vroommnb/` holds the VroommNonbondedForce, conversion and integration tests, and `fastlmi/` the
  integrator tests. Each script also runs on its own; its docstring gives the usage.
- **Statistical tests.** The `all` tier's drift, diffusion and ensemble tests compare noisy averages, so a correct build
  occasionally fails them (about 1% of runs for the diffusion test). Rerun a failure with other seeds (`--seed`)
  before investigating: a real problem fails again.
- **Not tests.** `vroommnb/nve_test.py`, `npt_test.py`, `ensemble_test.py` and `validate*.py` are validation and
  benchmark scripts: they print numbers, not pass/fail.
