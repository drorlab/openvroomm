import sys, os, math, numpy as np, openmm as mm
from openmm import unit
import vroommnb
d = sys.argv[1]
def load():
    s = mm.XmlSerializer.deserialize(open(d + "/system_hmr.xml").read())
    st = mm.XmlSerializer.deserialize(open(d + "/equilibrated_state.xml").read())
    for i in reversed(range(s.getNumForces())):
        if isinstance(s.getForce(i), (mm.MonteCarloBarostat, mm.CMMotionRemover)): s.removeForce(i)
    return s, st
stock, st = load(); conv, _ = load()
nb = [f for f in conv.getForces() if isinstance(f, mm.NonbondedForce)][0]
rc = nb.getCutoffDistance()._value
(vroommnb.convert_charmm_prolate(conv, box=[list(v) for v in st.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]) if os.environ.get("PROLATE") else vroommnb.convert_charmm(conv, math.sqrt(-math.log(2 * nb.getEwaldErrorTolerance())) / rc))
P = mm.Platform.getPlatformByName("CUDA")
ci = mm.VerletIntegrator(0.002); cc = mm.Context(conv, ci, P, {"Precision": "mixed"})
cs = mm.Context(stock, mm.VerletIntegrator(0.002), P, {"Precision": "mixed"})
for c in (cc, cs):
    c.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); c.setPositions(st.getPositions()); c.setVelocities(st.getVelocities())
box = np.array(st.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
print("box", box.tolist())
for k in range(int(os.environ.get("NCHK", 40))):
    s = cc.getState(getPositions=True, getForces=True, getEnergy=True)
    pos = s.getPositions(asNumpy=True)
    cs.setPositions(pos)
    t = cs.getState(getForces=True, getEnergy=True)
    F1 = s.getForces(asNumpy=True)._value; F0 = t.getForces(asNumpy=True)._value
    dd = np.linalg.norm(F1 - F0, axis=1)
    rel = np.sqrt((dd**2).mean() / (np.linalg.norm(F0, axis=1)**2).mean())
    worst = np.argsort(-dd)[:3]
    p = pos._value
    print(f"step {k*int(os.environ.get('EVERY', 25)):6d} dE {s.getPotentialEnergy()._value - t.getPotentialEnergy()._value:10.3f} Frel {rel:.2e} max {dd.max():9.2f} worst {worst.tolist()} pos {[np.round(p[w],2).tolist() for w in worst[:1]]}", flush=True)
    if dd.max() > 50:
        break
    ci.step(int(os.environ.get("EVERY", 25)))
