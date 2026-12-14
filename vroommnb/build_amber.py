"""Build an AMBER (ff14SB + TIP3P) test system: DHFR solvated in a cubic water box with 0.15 M NaCl.

usage: build_amber.py PDB OUTDIR (--box 9.0 | --shape octahedron|dodecahedron --padding 1.5) [--cutoff 0.9]
Writes OUTDIR/{system_hmr.xml, equilibrated_state.xml, solvated.pdb} like the HCAR2 benchmark
systems: PME, HBonds constraints, rigid water, HMR 4 amu, dispersion correction on (the
createSystem default), MonteCarloBarostat 1 bar. Minimised, 50 ps NVT (10 ps at 2 fs, 40 ps at 3.5 fs; no barostat
in the System yet) then 150 ps NPT at 3.5 fs (barostat added, Context reinitialized with state preserved).
"""
import argparse, os

import openmm as mm
from openmm import app, unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb"); ap.add_argument("outdir")
    ap.add_argument("--box", type=float); ap.add_argument("--cutoff", type=float, default=0.9)
    ap.add_argument("--shape", default="cube"); ap.add_argument("--padding", type=float, default=1.5)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    pdb = app.PDBFile(a.pdb)
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.delete([r for r in mod.topology.residues() if r.name in ("TIP3", "HOH", "WAT", "SOD", "CLA", "POT", "NA", "CL", "K", "Na+", "Cl-")])
    mod.delete([at for at in mod.topology.atoms() if at.element is not None and at.element.symbol == "H"])
    for r in mod.topology.residues():   # CHARMM histidine names -> AMBER
        r.name = {"HSD": "HID", "HSE": "HIE", "HSP": "HIP"}.get(r.name, r.name)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    mod.addHydrogens(ff, pH=7.0)
    if a.box:   # cube of the given edge
        mod.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(a.box, a.box, a.box) * unit.nanometer, ionicStrength=0.15 * unit.molar)
    else:       # triclinic cells (reduced form) around the protein
        mod.addSolvent(ff, model="tip3p", padding=a.padding * unit.nanometer, boxShape=a.shape, ionicStrength=0.15 * unit.molar)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=a.cutoff * unit.nanometer,
                             constraints=app.HBonds, rigidWater=True, hydrogenMass=4 * unit.amu)
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    print("atoms", system.getNumParticles(), "dispersion correction", nb.getUseDispersionCorrection(), flush=True)
    integ = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
    sim = app.Simulation(mod.topology, system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(maxIterations=2000)
    sim.context.setVelocitiesToTemperature(310 * unit.kelvin)
    sim.step(5000)                                   # NVT: 10 ps at 2 fs
    integ.setStepSize(0.0035 * unit.picoseconds)
    sim.step(int(40 / 0.0035))                       # NVT: 40 ps at 3.5 fs
    system.addForce(mm.MonteCarloBarostat(1 * unit.bar, 310 * unit.kelvin, 100))
    sim.context.reinitialize(preserveState=True)
    sim.step(int(150 / 0.0035))                      # NPT: 150 ps at 3.5 fs
    st = sim.context.getState(getPositions=True, getVelocities=True, getEnergy=True, enforcePeriodicBox=False)
    print("box", st.getPeriodicBoxVectors(), "PE", st.getPotentialEnergy(), flush=True)
    open(os.path.join(a.outdir, "system_hmr.xml"), "w").write(mm.XmlSerializer.serialize(system))
    open(os.path.join(a.outdir, "equilibrated_state.xml"), "w").write(mm.XmlSerializer.serialize(st))
    sim.topology.setPeriodicBoxVectors(st.getPeriodicBoxVectors())   # the barostat changed the box
    app.PDBFile.writeFile(sim.topology, st.getPositions(), open(os.path.join(a.outdir, "solvated.pdb"), "w"))


if __name__ == "__main__":
    main()
