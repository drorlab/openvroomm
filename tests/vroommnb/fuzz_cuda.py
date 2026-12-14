"""Fuzzer for the CUDA nonbonded force: random systems x random pair-list settings x random event sequences, optionally under
compute-sanitizer memcheck (which catches out-of-bounds accesses that happen not to crash).

usage:  python fuzz_cuda.py --cases N [--start-seed S]              run N cases in this process (seeds S..S+N-1)
        python fuzz_cuda.py --memcheck --cases N [--chunk K]        the same under compute-sanitizer --tool memcheck, K cases per process
        python fuzz_cuda.py --seed S                                 rerun exactly one case (add --memcheck to rerun it under the sanitizer)
        python fuzz_cuda.py --cases N --procs 4                      4 concurrent processes (the original crash needed contention)
Every case is a function of its seed (printed first, flushed): a failure ends with its reproduction command.

A case: a System from test_e2e_forces.build (boxes incl. triclinic / near-minimum; liquid, sparse, slab, cluster; 1-100 LJ types;
exceptions incl. far and coincident), optionally a MonteCarloBarostat; pair lists strict, or fixed with thin skins and long
intervals; sometimes a tiny VROOMMNB_TILE_CAP (overflow / spill); then 5-9 events: steps, setPositions jumps (partial / full),
box scaling, loadCheckpoint, setStepCount rewinds, minimize, repeated getState.  Failures: a CUDA error (illegal address,
launch failure, ...), a sanitizer error, a crash, or (every case's last evaluation, when it is not a clash) a relative force
error against the converted System on the Reference platform above tolerances.toml [fuzz_cuda] force.  Documented refusals
(box too small, ...) are not failures.
"""
import argparse, os, subprocess, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import tolerances

TOL = tolerances.load("fuzz_cuda")
SKIP = {int(x) for x in os.environ.get("FUZZ_SKIP", "").split(",") if x}


class Mute:
    def __getattr__(self, name): return self
    def __call__(self, *a, **k): return self
CUDA_FAULT = ("illegal", "CUDA error", "cuda error", "launch", "unspecified", "misaligned", "an illegal memory", "CUDA_ERROR", "Error deleting")


def run_case(seed):
    import openmm as mm, openmm.unit as u
    import vroommnb
    import test_e2e_forces as E
    rng = np.random.default_rng(seed)
    focus = str(rng.choice(E.FOCI))
    sp = E.build_ok(rng, focus, cap=int(rng.choice([300, 800, 1500])), profile="md" if rng.random() < 0.3 else "static")
    system = mm.XmlSerializer.clone(sp.system)
    kind = str(rng.choice(["strict", "fixed", "fixed", "fixed"]))
    lists = "strict" if kind == "strict" else dict(skin=round(float(rng.uniform(0.05, 0.4)), 3), rebuild_every=int(rng.integers(5, 200)),
                                                    prune_buffer=round(float(rng.uniform(0.01, 0.1)), 3), prune_every=int(rng.integers(1, 50)))
    if kind != "strict":
        lists["prune_every"] = min(lists["prune_every"], lists["rebuild_every"])
        lists["skin"] = max(lists["skin"], lists["prune_buffer"])
    env = {}
    if rng.random() < 0.35: env["VROOMMNB_TILE_CAP"] = f"{float(np.exp(rng.uniform(np.log(0.001), 0))):.4g}"
    if rng.random() < 0.15: env["VROOMMNB_ALGO"] = "fused"
    baro = rng.random() < 0.25
    if baro:
        b = mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, int(rng.integers(1, 30))); b.setRandomNumberSeed(int(seed % 10000))
        system.addForce(b)
    plan = f"{focus} n={sp.natoms} box={[round(sp.box[i][i], 2) for i in range(3)]} lists={lists} env={env} baro={baro}"
    print(f"  plan {plan}", flush=True)
    dt = float(rng.choice([0.001, 0.002, 0.004]))
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, dt * u.picoseconds); integ.setRandomNumberSeed(seed % 10000)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        conv, fast = vroommnb.accelerate(system, integ, pair_lists=lists)
        ctx = mm.Context(conv, fast, E.CUDA, {"Precision": "mixed"})
    except Exception as ex:
        if any(s in str(ex) for s in CUDA_FAULT) or not str(ex).startswith("VroommNonbondedForce:"): raise
        print(f"  refused: {str(ex)[:100]}", flush=True); return "refused"
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    ctx.setPeriodicBoxVectors(*sp.box); ctx.setPositions(sp.pos)
    P = np.array(sp.pos); box = np.array(sp.box)
    snaps = []
    ops = ["step", "step", "jump_full", "jump_part", "box", "checkpoint", "rewind", "minimize", "getstate", "setstate"]
    log = []

    def positions():
        return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    try:
        ctx.setVelocitiesToTemperature(300 * u.kelvin, int(seed % 1000) + 1)
        for _ in range(int(rng.integers(5, 10))):
            if len(log) >= int(os.environ.get("FUZZ_STOP", 99)): break     # debugging: truncate the event list
            op = str(rng.choice(ops)); log.append(op)
            skipping = len(log) - 1 in SKIP; C, F = (Mute(), Mute()) if skipping else (ctx, fast)   # SKIP: debugging, drops events but keeps the random stream
            if op == "step": F.step(int(rng.integers(1, 120)))
            elif op == "jump_full":    # a different configuration: shuffled lattice images + noise
                Q = P + rng.normal(0, rng.choice([0.01, 0.1, 0.5]), P.shape)
                C.setPositions(Q); C.getState(getEnergy=True)
            elif op == "jump_part":
                Q = positions(); k = int(rng.integers(1, max(2, len(Q) // 10)))
                idx = rng.choice(len(Q), k, replace=False); Q[idx] += rng.normal(0, rng.choice([0.05, 0.5, 2.0]), (k, 3))
                C.setPositions(Q); F.step(int(rng.integers(0, 5))) if rng.random() < .5 else C.getState(getForces=True)
            elif op == "box" and not baro:
                s = float(rng.uniform(-0.04, 0.04)); C.setPeriodicBoxVectors(*[mm.Vec3(*(v * (1 + s))) for v in box]); C.getState(getEnergy=True)
            elif op == "checkpoint":
                snaps.append(C.createCheckpoint()) if rng.random() < 0.6 or not snaps else C.loadCheckpoint(snaps[int(rng.integers(len(snaps)))])
            elif op == "rewind": C.setStepCount(int(rng.integers(0, 5))); F.step(int(rng.integers(1, 40)))
            elif op == "minimize": mm.LocalEnergyMinimizer.minimize(C, 10.0, int(rng.integers(5, 40)))
            elif op == "getstate":
                for _ in range(3): C.getState(getEnergy=True, getForces=True)
            elif op == "setstate": C.setState(C.getState(getPositions=True, getVelocities=True))
        # final evaluation against Reference
        st = ctx.getState(getEnergy=True, getForces=True, getPositions=True)
        pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer); bx = st.getPeriodicBoxVectors()
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); f = st.getForces(asNumpy=True).value_in_unit(E.KJ)
        if not (np.isfinite(e) and np.isfinite(f).all()):
            print(f"  non-finite state after {log} (a blown-up trajectory, not compared)", flush=True); return "ok"
        if E.has_clash(pos, bx, sp.excpairs): return "ok"
        if np.abs(pos).max() > 100.0:   # a minimizer / jump blow-up (atoms 1e4 nm away): single-precision coordinates cannot resolve pair distances (stock mixed is worse)
            print(f"  atoms flew away (max |pos| {np.abs(pos).max():.3g} nm) after {log}: not compared", flush=True); return "ok"
        refsys = mm.XmlSerializer.clone(conv)
        for i in reversed(range(refsys.getNumForces())):
            if isinstance(refsys.getForce(i), mm.MonteCarloBarostat): refsys.removeForce(i)
        ref = E.make_ctx(refsys, E.REF)
        e0, f0 = E.ef(ref, pos, bx)
        if np.linalg.norm(f0, axis=1).max() > 1e5:   # an exploding pair (r ~ 0.1 nm): no fixed buffer can follow atoms that cross it in a step or two
            print(f"  exploding pair (max |F| {np.linalg.norm(f0, axis=1).max():.3g} kJ/mol/nm) after {log}: not compared", flush=True); return "ok"
        rf, de = E.err(e, f, e0, f0, sp.fscale)
        if rf > TOL["force"]["value"]:
            print(f"  WRONG FORCES relF={rf:.3g} dE={de:.3g} after {log}", flush=True)
            try:    # triage: a fresh Context (no history) of the same System at the same state; stale state iff it agrees with Reference
                i2 = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, dt * u.picoseconds)
                x2 = mm.Context(mm.XmlSerializer.clone(conv), i2, E.CUDA, {"Precision": "mixed"}); e2, g2 = E.ef(x2, pos, bx)
                print(f"  fresh-context relF={E.err(e2, g2, e0, f0, sp.fscale)[0]:.3g} (vs Reference)", flush=True)
                orig = mm.XmlSerializer.clone(sp.system)
                for i in reversed(range(orig.getNumForces())):
                    if isinstance(orig.getForce(i), mm.MonteCarloBarostat): orig.removeForce(i)
                x4 = mm.Context(orig, mm.VerletIntegrator(0.001), E.CUDA, {"Precision": "double"}); e4, g4 = E.ef(x4, pos, bx)
                x5 = mm.Context(mm.XmlSerializer.clone(orig), mm.VerletIntegrator(0.001), E.REF); e5, g5 = E.ef(x5, pos, bx)
                print(f"  stock CUDA double vs live {E.err(e, f, e4, g4, sp.fscale)[0]:.3g}, vs our-Reference {E.err(e0, f0, e4, g4, sp.fscale)[0]:.3g}, vs stock Reference {E.err(e5, g5, e4, g4, sp.fscale)[0]:.3g}", flush=True)
                x7 = mm.Context(mm.XmlSerializer.clone(orig), mm.VerletIntegrator(0.001), E.CUDA, {"Precision": "mixed"}); e7, g7 = E.ef(x7, pos, bx)
                print(f"  stock CUDA mixed vs stock double {E.err(e7, g7, e4, g4, sp.fscale)[0]:.3g}; max |pos| {np.abs(pos).max():.4g} nm", flush=True)
                c6, f6 = vroommnb.accelerate(mm.XmlSerializer.clone(orig), mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, dt * u.picoseconds), pair_lists="strict")
                e6, g6 = E.ef(mm.Context(c6, f6, E.CUDA, {"Precision": "mixed"}), pos, bx)
                print(f"  fresh strict-list relF={E.err(e6, g6, e0, f0, sp.fscale)[0]:.3g} vs stock {E.err(e6, g6, e4, g4, sp.fscale)[0]:.3g}", flush=True)
                np.savez(f"triage_{seed}.npz", pos=pos, box=np.array(bx.value_in_unit(u.nanometer) if hasattr(bx, "value_in_unit") else bx), live=f, ref=f0)
                d = np.linalg.norm(f - f0, axis=1)
                for i in np.argsort(-d)[:3]: print(f"    atom {i}: |dF|={d[i]:.3g} |F_ref|={np.linalg.norm(f0[i]):.3g}", flush=True)
            except Exception as ex2: print(f"  fresh-context check failed: {str(ex2)[:100]}", flush=True)
            return "wrong"
    except Exception as ex:   # the C++ exceptions of the plugin come through the wrapper as Exception or OpenMMException
        if any(s in str(ex) for s in CUDA_FAULT) or not str(ex).startswith("VroommNonbondedForce:"): raise
        print(f"  refused: {str(ex)[:100]} after {log}", flush=True); return "refused"
    return "ok"


def child(a):
    seeds = [a.seed] if a.seed is not None else range(a.start_seed, a.start_seed + a.cases)
    bad = []
    for s in seeds:
        print(f"CASE seed={s}", flush=True)
        t0 = time.time()
        try:
            res = run_case(s)
        except Exception as ex:
            print(f"  FAULT: {type(ex).__name__}: {str(ex)[:200]}", flush=True); traceback.print_exc(); res = "fault"
            bad.append((s, res)); break   # the CUDA context is unusable after a fault
        if res == "wrong": bad.append((s, res))
        print(f"  {res} ({time.time() - t0:.1f} s)", flush=True)
    for s, r in bad: print(f"FAILED seed={s} ({r}): python {os.path.abspath(__file__)} --seed {s} --memcheck")
    return 1 if bad else 0


def sanitizer():
    for d in sorted(__import__("glob").glob("/usr/local/cuda*/bin"), reverse=True) + [os.path.dirname(os.environ.get("CUDA_HOME", "") + "/bin/x")]:
        p = os.path.join(d, "compute-sanitizer")
        if os.path.exists(p): return p
    return "compute-sanitizer"


def parent(a):
    """Spawn the children (one chunk of seeds per process, a.procs at a time); with --memcheck under compute-sanitizer."""
    seeds = [a.seed] if a.seed is not None else list(range(a.start_seed, a.start_seed + a.cases))
    chunks = [seeds[i:i + a.chunk] for i in range(0, len(seeds), a.chunk)]
    running, fails, t0, ncase = [], [], time.time(), 0
    def launch(ch):
        cmd = [sys.executable, os.path.abspath(__file__), "--child", "--start-seed", str(ch[0]), "--cases", str(len(ch))]
        if a.memcheck: cmd = [sanitizer(), "--tool", "memcheck", "--error-exitcode", "99", "--log-file", f"{a.out}/san_{ch[0]}.log"] + cmd
        return ch, subprocess.Popen(cmd, stdout=open(f"{a.out}/fuzz_{ch[0]}.log", "w"), stderr=subprocess.STDOUT)
    os.makedirs(a.out, exist_ok=True)
    while chunks or running:
        while chunks and len(running) < a.procs: running.append(launch(chunks.pop(0)))
        time.sleep(2)
        for ch, p in list(running):
            if p.poll() is None: continue
            running.remove((ch, p)); ncase += len(ch)
            txt = open(f"{a.out}/fuzz_{ch[0]}.log").read()
            last = [l for l in txt.splitlines() if l.startswith("CASE")][-1:]
            if p.returncode != 0 or "FAILED" in txt or "WRONG" in txt:
                fails.append((ch[0], p.returncode, last))
                print(f"FAIL chunk {ch[0]}..{ch[-1]} rc={p.returncode} last {last}; logs {a.out}/fuzz_{ch[0]}.log" + (f", {a.out}/san_{ch[0]}.log" if a.memcheck else ""), flush=True)
        print(f"[{time.time() - t0:.0f} s] {ncase}/{len(seeds)} cases, {len(fails)} failing chunks", flush=True)
    print(f"{ncase} cases in {time.time() - t0:.0f} s = {3600 * ncase / (time.time() - t0):.0f}/h; failing chunks: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20); ap.add_argument("--start-seed", type=int, default=1000)
    ap.add_argument("--seed", type=int); ap.add_argument("--memcheck", action="store_true")
    ap.add_argument("--procs", type=int, default=1); ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--out", default="fuzz-logs"); ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    if not a.child and (a.memcheck or a.procs > 1 or a.cases > a.chunk):
        sys.exit(parent(a))
    sys.exit(child(a))
