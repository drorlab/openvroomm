"""Run the OpenVrooMM test suite by tier, each test script in its own process; exits nonzero if any test fails.

usage: python tests/run.py [--tier quick|most|all] [--system DIR ...] [--examples DIR] [--charmm DIR --amber DIR]
                           [--openfe-hybrid DIR] [--only NAME ...] [--out DIR] [--timeout S]

  quick  API, conversion, alchemical, force-switch, serialization and FastLMI tests (minutes)
  most   quick + edge cases, reference kernels, list tolerance, accelerate, OpenMMTools (about 30 min on an L4)
  all    most + NVE energy drift, water self-diffusion and ensemble checks (physical_validation) vs stock (statistical,
         long runs); pip install --no-deps -r tests/requirements.txt first

--system: dirs with system_hmr.xml + equilibrated_state.xml (+ solvated.pdb). Default: the bundled GPCR example
(examples/gpcr, unpacked once to ~/.cache/openvroomm/tests). Tests that need inputs nobody gave (CHARMM/AMBER dirs, an
OpenFE hybrid dir) are reported as SKIP. Logs go to --out (default ./test-logs), one file per test.
"""
import argparse, lzma, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TIERS = ("quick", "most", "all")
SKIP_EXIT = 77   # a test exits with this when an optional dependency (physical_validation) is missing

# name, tier, script (relative to tests/), arguments; {sys} is the first system, {systems} all of them, {e2e_tier} the
# end-to-end suite's own tier (full in the all tier, else quick), {ensemble_out} a dir under --out; other arguments are literal
TESTS = [
    ("warnings",           "quick", "vroommnb/test_warnings.py",            []),
    ("conversion_edges",   "quick", "vroommnb/test_conversion_edges.py",    []),
    ("alchemical_edges",   "quick", "vroommnb/test_alchemical_edges.py",    []),
    ("openfe_hook",        "quick", "vroommnb/test_openfe_hook.py",         []),
    ("force_switch",       "quick", "vroommnb/test_force_switch.py",        []),
    ("remd_lists",         "quick", "vroommnb/test_remd_lists.py",         []),
    ("serialization",      "quick", "vroommnb/test_serialization.py",       ["{sys}"]),
    ("fastlmi_robustness", "quick", "fastlmi/test_robustness.py",           []),
    ("fastlmi_lmiddle",    "quick", "fastlmi/test_openmm_langevin_middle.py", []),
    ("fastlmi_kinetic_temperature", "quick", "fastlmi/test_kinetic_temperature.py", []),
    ("edge_cases",         "most",  "vroommnb/test_edge_cases.py",          ["{examples}"]),
    ("tile_spill",         "most",  "vroommnb/test_tile_spill.py",          []),
    ("reference",          "most",  "vroommnb/test_reference.py",           ["{sys}"]),
    ("api",                "most",  "vroommnb/test_api.py",                 ["{systems}"]),
    ("list_tolerance",     "most",  "vroommnb/test_list_tolerance.py",      ["{sys}"]),
    ("accelerate",         "most",  "vroommnb/test_accelerate.py",          ["{sys}"]),
    ("openmmtools",        "most",  "vroommnb/test_openmmtools_compat.py",  ["{sys}"]),
    ("converters",         "most",  "vroommnb/test_converters.py",          ["{charmm}", "{amber}"]),
    ("hybrid_softcore",    "most",  "vroommnb/test_hybrid_softcore.py",     ["{openfe_hybrid}"]),
    ("box_changes",        "most",  "vroommnb/test_box_changes.py",         ["--quick"]),
    ("fastlmi_vacuum",     "quick", "fastlmi/test_vacuum.py",               ["--quick"]),
    ("fuzz_cuda",          "all",   "vroommnb/fuzz_cuda.py",                ["--cases", "10"]),
    ("e2e_forces",         "most",  "vroommnb/test_e2e_forces.py",          ["--tier", "{e2e_tier}", "--examples", "{examples}"]),
    ("soak_concurrent",   "all",   "vroommnb/soak_concurrent.py",          ["--procs", "6", "--minutes", "25"]),
    ("nve_drift",          "all",   "vroommnb/test_nve_drift.py",           ["{sys}"]),
    ("diffusion",          "all",   "vroommnb/test_diffusion.py",           []),
    ("ensemble",           "all",   "vroommnb/test_ensemble.py",            ["--membrane", "{sys}", "--out", "{ensemble_out}"]),
]


def bundled_system():
    """examples/gpcr (xz-compressed) unpacked to a cache dir."""
    src = os.path.join(REPO, "examples", "gpcr")
    dst = os.path.join(os.path.expanduser("~"), ".cache", "openvroomm", "tests", "gpcr")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith(".xz"):
            out = os.path.join(dst, f[:-3])
            if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(os.path.join(src, f)):
                with lzma.open(os.path.join(src, f)) as a, open(out + ".tmp", "wb") as b:
                    shutil.copyfileobj(a, b)
                os.replace(out + ".tmp", out)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", choices=TIERS, default="quick")
    ap.add_argument("--system", action="append", default=[])
    ap.add_argument("--examples", default=os.path.join(REPO, "examples"))
    ap.add_argument("--charmm"); ap.add_argument("--amber"); ap.add_argument("--openfe-hybrid")
    ap.add_argument("--only", nargs="+", help="run only these tests (names as listed in tests/run.py)")
    ap.add_argument("--out", default="test-logs"); ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    systems = a.system or [bundled_system()]
    values = {"sys": [systems[0]], "systems": systems, "examples": [a.examples], "charmm": [a.charmm],
              "amber": [a.amber], "openfe_hybrid": [a.openfe_hybrid],
              "e2e_tier": ["full" if a.tier == "all" else "quick"], "ensemble_out": [os.path.join(os.path.abspath(a.out), "ensemble")]}   # randomized end-to-end cases: ~5 min quick, ~30 min full
    level = TIERS.index(a.tier)
    selected = [t for t in TESTS if (a.only and t[0] in a.only) or (not a.only and TIERS.index(t[1]) <= level)]
    if a.only and len(selected) != len(set(a.only)):
        sys.exit(f"unknown test(s): {sorted(set(a.only) - {t[0] for t in TESTS})}")
    os.makedirs(a.out, exist_ok=True)
    results = []
    for name, tier, script, args in selected:
        argv, missing = [], []
        for arg in args:
            if not (arg.startswith("{") and arg.endswith("}")):   # a literal argument
                argv.append(arg)
                continue
            key = arg[1:-1]
            if any(v is None for v in values[key]):
                missing.append("--" + key.replace("_", "-"))
            argv += values[key]
        if missing:
            results.append((name, "SKIP", 0.0, f"needs {' '.join(missing)}"))
            print(f"SKIP  {name:20s} (needs {' '.join(missing)})", flush=True)
            continue
        log = os.path.join(a.out, name + ".txt")
        t0 = time.time()
        with open(log, "w") as f:
            try:
                rc = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, script)] + argv, stdout=f,
                                    stderr=subprocess.STDOUT, timeout=a.timeout).returncode
                status = {0: "PASS", SKIP_EXIT: "SKIP"}.get(rc, "FAIL")
                note = {0: "", SKIP_EXIT: "missing optional dependency, see log"}.get(rc, f"exit {rc}")
            except subprocess.TimeoutExpired:
                status, note = "FAIL", f"timeout after {a.timeout:.0f} s"
        dt = time.time() - t0
        results.append((name, status, dt, note))
        print(f"{status}  {name:20s} {dt:7.0f} s  {note}  (log: {log})", flush=True)
    n_fail = sum(r[1] == "FAIL" for r in results)
    print(f"\n{len(results)} tests: {sum(r[1] == 'PASS' for r in results)} passed, {n_fail} failed, "
          f"{sum(r[1] == 'SKIP' for r in results)} skipped")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
