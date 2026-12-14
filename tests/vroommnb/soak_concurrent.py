"""Concurrent soak test: N processes on one GPU, each running accelerated MD (VroommNonbondedForce + FastLMI, default fixed
pair lists) on a rigid-water box, with a Monte Carlo barostat in half of them, periodic getState reads and occasional
setPositions jumps; at the end each process checks its forces against a fresh stock CUDA Context on the same System.

Why it exists: a CUDA "illegal memory access" that hit ~1 in 25 long runs (6 processes sharing one L4, ~40 ps each) and
never appeared alone, under the sanitizer, or in the fuzzer's short cases. It needs many process-minutes of concurrent
load to have any power, so the test prints the process-minutes it covered.

usage: python soak_concurrent.py [--procs 6] [--minutes 25] [--seed 0] [--default-overlap]
By default the workers run with VROOMMNB_PME_OVERLAP=2 (no PME overlap inside CUDA graphs), the documented setting for
many processes per GPU: with the default overlap, cuFFT on a parallel graph branch hits a known driver/cuFFT
interaction under time-slicing (~3% of 40 ps runs at 6 processes; never under MPS). --default-overlap tests the default.
Pass: every process finishes without a CUDA error, its energies and positions are finite, and the end force check passes.
"""
import argparse, multiprocessing as mp, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import tolerances

TOL = tolerances.load("soak_concurrent")


def build(seed):
    import openmm as mm, openmm.app as app, openmm.unit as u
    ff = app.ForceField("tip3p.xml")
    m = app.Modeller(app.Topology(), [])
    m.addSolvent(ff, boxSize=mm.Vec3(3.3, 3.3, 3.3) * u.nanometer, model="tip3p")
    system = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, rigidWater=True,
                             constraints=app.HBonds, ewaldErrorTolerance=5e-4)
    return system, m.topology, m.positions


def worker(idx, minutes, seed, q):
    out = dict(idx=idx, ok=False, steps=0, error="")
    try:
        import warnings; warnings.filterwarnings("ignore")
        import openmm as mm, openmm.unit as u
        import vroommnb
        rng = np.random.default_rng(seed * 1000 + idx)
        system, top, pos = build(seed)
        baro = idx % 2 == 1
        if baro:
            system.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
        stock = mm.XmlSerializer.clone(system)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.001 * u.picosecond)
        integ.setRandomNumberSeed(int(seed * 1000 + idx))
        system, integ = vroommnb.accelerate(system, integ, positions=pos)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        ctx.setPositions(pos); ctx.setVelocitiesToTemperature(300 * u.kelvin, int(rng.integers(1 << 30)))
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        t_end = time.time() + 60 * minutes
        steps = 0
        while time.time() < t_end:
            n = int(rng.integers(500, 4000))
            integ.step(n); steps += n
            r = rng.random()
            if r < 0.5:
                s = ctx.getState(getEnergy=True)
                if not np.isfinite(s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)):
                    raise RuntimeError("non-finite energy")
            elif r < 0.6:   # positions replaced from outside: a partial jump (ten molecules shifted by ~0.03 nm)
                s = ctx.getState(getPositions=True)
                p = np.array(s.getPositions(asNumpy=True).value_in_unit(u.nanometer))
                for m in rng.choice(len(p) // 3, 10, replace=False):   # ten whole molecules, rigidly
                    p[3 * m:3 * m + 3] += rng.normal(0, 0.03, 3)
                ctx.setPositions(p)
                integ.step(1); steps += 1
        # the end check: forces of the running Context vs a fresh stock CUDA Context at the same positions and box
        st = ctx.getState(getPositions=True, getForces=True)
        ref = mm.Context(stock, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
        ref.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); ref.setPositions(st.getPositions())
        f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        g = ref.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        rel = float(np.sqrt(np.mean((f - g) ** 2) / np.mean(g ** 2)))
        out.update(steps=steps, relF=rel, ok=rel < TOL["force"]["value"], error="" if rel < TOL["force"]["value"] else f"relF {rel:.2e}")
    except Exception:
        out["error"] = traceback.format_exc()[-600:]
    q.put(out); q.close(); q.join_thread()   # flush before the hard exit
    os._exit(0 if out["ok"] else 1)   # a CUDA fault can make the destructors abort; the result is already sent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--default-overlap", action="store_true", help="keep the default PME overlap inside graphs (known issue)")
    a = ap.parse_args()
    if not a.default_overlap:
        os.environ["VROOMMNB_PME_OVERLAP"] = "2"   # inherited by the spawned workers
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    t0 = time.time()
    ps = [ctx.Process(target=worker, args=(i, a.minutes, a.seed, q)) for i in range(a.procs)]
    for p in ps:
        p.start(); time.sleep(0.3)   # staggered starts, as real launches are
    res = []
    while len(res) < a.procs and time.time() < t0 + 60 * a.minutes + 600:
        try:
            res.append(q.get(timeout=10))
        except Exception:
            if not any(p.is_alive() for p in ps) and q.empty():
                break
    for p in ps:
        p.join(timeout=30)
        if p.is_alive(): p.kill()
    bad = [r for r in res if not r["ok"]]
    lost = a.procs - len(res)
    pm = a.procs * (time.time() - t0) / 60
    for r in res:
        print(f"  proc {r['idx']}: {'ok' if r['ok'] else 'FAIL'} steps={r['steps']} {r.get('relF', '')} {r['error'][-300:]}", flush=True)
    print(f"soak_concurrent: {a.procs} processes x {a.minutes:g} min = {pm:.0f} process-minutes covered; "
          f"{len(bad)} failed, {lost} died without a result", flush=True)
    sys.exit(1 if bad or lost else 0)


if __name__ == "__main__":
    main()
