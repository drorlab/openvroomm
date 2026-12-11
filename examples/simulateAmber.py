# Adapted from OpenMM 8.6.1's examples/python-examples/simulateAmber.py (MIT, see OPENMM_LICENSE.txt).
# The only changes: `import vroommnb`, and accelerate_simulation() after the stock minimization.
from openmm.app import *
from openmm import *
from openmm.unit import *
from sys import stdout
import vroommnb

inpcrd = AmberInpcrdFile('input.inpcrd')
prmtop = AmberPrmtopFile('input.prmtop', periodicBoxVectors=inpcrd.boxVectors)
system = prmtop.createSystem(nonbondedMethod=PME, nonbondedCutoff=1*nanometer, constraints=HBonds)
integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 0.004*picoseconds)
simulation = Simulation(prmtop.topology, system, integrator)
simulation.context.setPositions(inpcrd.positions)
simulation.minimizeEnergy()                              # with stock OpenMM, before accelerating
simulation = vroommnb.accelerate_simulation(simulation)  # VroommNonbondedForce + FastLMI, CUDA
simulation.reporters.append(DCDReporter('output.dcd', 1000))
simulation.reporters.append(StateDataReporter(stdout, 1000, step=True, potentialEnergy=True, temperature=True))
simulation.step(10000)
