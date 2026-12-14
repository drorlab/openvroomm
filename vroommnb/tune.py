"""Tune VroommNonbondedForce (prolate) settings for one system on the local GPU.

usage: python tune.py SYSTEM_DIR [--steps 1500] [--repeats 3] [--out FILE]
       python tune.py --system SYSTEM.xml --state STATE.xml [...]
SYSTEM_DIR holds system_hmr.xml (or system.xml) and equilibrated_state.xml (or state.xml): an OpenMM System and an
equilibrated State saved with XmlSerializer. Barostats and CMMotionRemover are dropped for the timing runs.
Prints the fastest settings and the code to apply them.

Times prolate + FastLMI (NVT, 3.5 fs) over a small grid of settings, one knob at a time from the
defaults, and prints the fastest. Knobs:
  column width (nm)        -- VroommNonbondedForce.setColumnWidth / convert_charmm_prolate(column_width=)
  PME order / grid spacing -- convert_charmm_prolate(order=, spacing=); only settings at least as
                              accurate as the default are tried (validated on 4 systems)
  PME z-slab per tile (nm) -- env VROOMMNB_PME_SLAB
  PME on a side stream     -- env VROOMMNB_PME_OVERLAP (default 1)
  pair-kernel split        -- env VROOMMNB_SPLIT: warps per 16-atom i chunk (default from the SM count)
Takes ~5-10 minutes for a 200k-atom system.
"""
import argparse, json, os, statistics, time

import openmm as mm
from openmm import unit

import vroommnb
import fastlmi

DEFAULTS = dict(column_width=0, order=5, spacing=None, slab=3.0, overlap=1, split=0)   # column_width 0, spacing None, split 0: automatic
SWEEP = {
    "column_width": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
    "pme": [(6, 4.0)],   # (order, cutoff / spacing)
    "slab": [1.5, 6.0],
    "overlap": [0],
    "split": [1, 2, 3, 4],
}


FILES = {}   # "system" / "state" -> path, set in main()


def pick(sysdir, names):
    for n in names:
        if os.path.exists(os.path.join(sysdir, n)):
            return os.path.join(sysdir, n)
    raise SystemExit(f"{sysdir}: none of {', '.join(names)} found (or pass --system / --state)")


def load(sysdir=None):
    system = mm.XmlSerializer.deserialize(open(FILES["system"]).read())
    state = mm.XmlSerializer.deserialize(open(FILES["state"]).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat, mm.CMMotionRemover)):
            system.removeForce(i)
    return system, state


def ns_day(sysdir, cfg, steps, repeats):
    os.environ["VROOMMNB_PME_SLAB"] = str(cfg["slab"])
    os.environ["VROOMMNB_PME_OVERLAP"] = str(cfg["overlap"])
    if cfg["split"]:
        os.environ["VROOMMNB_SPLIT"] = str(cfg["split"])
    else:
        os.environ.pop("VROOMMNB_SPLIT", None)
    system, state = load(sysdir)
    box = [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]
    vroommnb.convert_charmm_prolate(system, c=10.0, spacing=cfg["spacing"], order=cfg["order"],
                                          column_width=cfg["column_width"], box=box)
    integ = fastlmi.LangevinMiddleIntegrator(310, 1, 0.0035)
    integ.setConstraintTolerance(1e-6)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    integ.step(500); ctx.getState(getEnergy=True)
    out = []
    for _ in range(repeats):
        t = time.time(); integ.step(steps); ctx.getState(getEnergy=True)
        out.append(steps * 0.0035e-3 / ((time.time() - t) / 86400))
    del ctx, integ
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir", nargs="?"); ap.add_argument("--system"); ap.add_argument("--state")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--out")
    a = ap.parse_args()
    if not a.system_dir and not (a.system and a.state):
        ap.error("give SYSTEM_DIR or both --system and --state")
    FILES["system"] = a.system or pick(a.system_dir, ["system_hmr.xml", "system.xml"])
    FILES["state"] = a.state or pick(a.system_dir, ["equilibrated_state.xml", "state.xml"])
    print(f"system {FILES['system']}, state {FILES['state']}", flush=True)
    rows = []
    refused = []   # (label, message) of candidates the kernel rejected

    def run(label, cfg):
        try:
            v = ns_day(None, cfg, a.steps, a.repeats)
        except mm.OpenMMException as e:
            msg = str(e)
            if not any(w in msg.lower() for w in ("grid", "column")):
                raise   # not a configuration refusal
            refused.append((label, msg.splitlines()[0] if msg else ""))
            print(f"{label:28s} REFUSED: {refused[-1][1]}", flush=True)
            if cfg == DEFAULTS:
                raise SystemExit(f"the default configuration failed ({refused[-1][1]}); nothing to tune")
            return None
        rows.append({"label": label, **cfg, "ns_day": v})
        print(f"{label:28s} {v:8.1f} ns/day", flush=True)
        return v

    base = run("default", dict(DEFAULTS))   # a refusal here exits
    for w in SWEEP["column_width"]:
        run(f"column_width={w}", {**DEFAULTS, "column_width": w})
    template = load()[0]   # keep the System alive while its force is read (getForces() returns borrowed references)
    rc = [f for f in template.getForces() if isinstance(f, mm.NonbondedForce)][0].getCutoffDistance().value_in_unit(unit.nanometer)
    del template
    for o, x in SWEEP["pme"]:
        run(f"pme order={o} spacing={rc / x:.3f}", {**DEFAULTS, "order": o, "spacing": rc / x})
    for s in SWEEP["slab"]:
        run(f"slab={s}", {**DEFAULTS, "slab": s})
    for v in SWEEP["overlap"]:
        run(f"overlap={v}", {**DEFAULTS, "overlap": v})
    for v in SWEEP["split"]:
        run(f"split={v}", {**DEFAULTS, "split": v})
    # combine the per-knob winners (each must beat the default by >1% to count)
    best = dict(DEFAULTS)
    for knob in ("column_width", "slab", "overlap", "split"):
        cand = [r for r in rows if r["label"].startswith(knob) and r["ns_day"] > 1.01 * base]
        if cand:
            best[knob] = max(cand, key=lambda r: r["ns_day"])[knob]
    cand = [r for r in rows if r["label"].startswith("pme") and r["ns_day"] > 1.01 * base]
    if cand:
        w = max(cand, key=lambda r: r["ns_day"]); best["order"], best["spacing"] = w["order"], w["spacing"]
    if best != DEFAULTS:
        run("combined best", best)
    # recommend the fastest measured configuration (the combination of per-knob winners can lose to one of them, or to the
    # default): re-measure the top two against the default, interleaved, and keep the default unless a candidate beats it by
    # more than 2% both times
    ranked = sorted(rows, key=lambda r: -r["ns_day"])
    cfgs = [dict(DEFAULTS)] + [{k: r[k] for k in DEFAULTS} for r in ranked[:2] if {k: r[k] for k in DEFAULTS} != DEFAULTS]
    again = [[ns_day(None, c, a.steps, a.repeats) for c in cfgs] for _ in range(2)]
    best, final, base = dict(DEFAULTS), min(x[0] for x in again), min(x[0] for x in again)
    for i, c in enumerate(cfgs[1:], 1):
        if all(x[i] > 1.02 * x[0] for x in again) and min(x[i] for x in again) > final:
            best, final = c, min(x[i] for x in again)
    print("\nrecommended:", json.dumps(best), f"-> {final:.1f} ns/day ({final / base:.3f}x default; "
          "repeated, interleaved with the default)")
    print(apply_text(best))
    if refused:
        print(f"\n{len(refused)} candidate(s) refused by the kernel and skipped:")
        for lab, m in refused:
            print(f"  {lab}: {m}")
    if a.out:
        json.dump({"system": FILES["system"], "rows": rows, "refused": refused, "best": best, "gain": final / base}, open(a.out, "w"), indent=1)


def apply_text(best):
    """The code that applies `best`: accelerate() keywords, and environment variables set before the Context is made."""
    kw = {k: best[k] for k in ("column_width", "order", "spacing") if best[k] != DEFAULTS[k]}
    env = {}
    if best["slab"] != DEFAULTS["slab"]: env["VROOMMNB_PME_SLAB"] = str(best["slab"])
    if best["overlap"] != DEFAULTS["overlap"]: env["VROOMMNB_PME_OVERLAP"] = str(best["overlap"])
    if best["split"] != DEFAULTS["split"]: env["VROOMMNB_SPLIT"] = str(best["split"])
    if not kw and not env:
        return "The defaults are already the fastest: use accelerate(system, integrator) as is."
    lines = ["To apply:"]
    if env:
        lines.append("    import os")
        lines += [f'    os.environ["{k}"] = "{v}"   # before creating the Context' for k, v in env.items()]
    args = "".join(f", {k}={v!r}" for k, v in kw.items())
    lines.append(f"    system, integrator = vroommnb.accelerate(system, integrator{args})")
    if env:
        lines.append("  or in the shell: " + " ".join(f"export {k}={v};" for k, v in env.items()))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
