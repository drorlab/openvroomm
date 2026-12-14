# A GPCR in a membrane: the HCAR2 receptor in POPC with water and ions, CHARMM36m, 67k atoms, PME 1.2 nm with
# the 1.0-1.2 nm LJ switch, hydrogen mass repartitioning and a 4 fs timestep. The inputs in gpcr/ are a serialized
# OpenMM System and an equilibrated State, so no force field files are needed.
#
#   python simulate_gpcr.py            # OpenVrooMM
#   python simulate_gpcr.py --stock    # the same run in stock OpenMM, for comparison
import lzma, sys
from openmm.app import *
from openmm import *
from openmm.unit import *
import vroommnb

read = lambda name: lzma.open(f"gpcr/{name}.xz", "rt").read()
system = XmlSerializer.deserialize(read("system_hmr.xml"))
state = XmlSerializer.deserialize(read("equilibrated_state.xml"))
pdb = PDBFile(lzma.open("gpcr/solvated.pdb.xz", "rt"))
for i in reversed(range(system.getNumForces())):   # NVT here; keep the MonteCarloMembraneBarostat for NPT
    if isinstance(system.getForce(i), MonteCarloMembraneBarostat):
        system.removeForce(i)
integrator = LangevinMiddleIntegrator(310*kelvin, 1/picosecond, 0.004*picoseconds)
if "--stock" not in sys.argv:
    system, integrator = vroommnb.accelerate(system, integrator, box=state)   # VroommNonbondedForce + FastLMI
simulation = Simulation(pdb.topology, system, integrator, Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
simulation.context.setPositions(state.getPositions())
simulation.context.setVelocities(state.getVelocities())
simulation.reporters.append(DCDReporter("gpcr_stock.dcd" if "--stock" in sys.argv else "gpcr.dcd", 2500))
simulation.reporters.append(StateDataReporter(sys.stdout, 1000, step=True, potentialEnergy=True, temperature=True,
                                              speed=True))
simulation.step(10000)
