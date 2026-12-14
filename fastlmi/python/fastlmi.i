// SWIG interface for FastLMI. Pattern follows the cuPotential plugin's NvPlugin.i
// (Apache-2.0): OpenMM's own typemaps (units stripped in C) and %import of OpenMM's
// SWIG headers, so fastlmi.LangevinMiddleIntegrator is an openmm.Integrator.
%module(package="fastlmi") fastlmi_swig

%include "std_string.i"
%include "swig/typemaps.i"

%{
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
#include "openmm/DPDIntegrator.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include "openmm/serialization/XmlSerializer.h"
#include "fastlmi/LangevinMiddleIntegrator.h"
using namespace OpenMM;
%}

%exception {
    try {
        $action
    }
    catch (std::exception& e) {
        PyErr_SetString(PyExc_Exception, e.what());
        SWIG_fail;
    }
}

// step() runs the MD loop in C++; release the GIL around it.
%exception FastLMI::LangevinMiddleIntegrator::step {
    PyThreadState* _save = PyEval_SaveThread();
    try {
        $action
    }
    catch (std::exception& e) {
        PyEval_RestoreThread(_save);
        PyErr_SetString(PyExc_Exception, e.what());
        SWIG_fail;
    }
    PyEval_RestoreThread(_save);
}

%import(module="openmm") "swig/OpenMMSwigHeaders.i"

%pythonbegin %{
from openmm import unit as _unit
%}
// units on the getters, as openmm.LangevinMiddleIntegrator's (the setters strip units in C already)
%pythonappend FastLMI::LangevinMiddleIntegrator::getTemperature() const %{
    val = _unit.Quantity(val, _unit.kelvin)
%}
%pythonappend FastLMI::LangevinMiddleIntegrator::getFriction() const %{
    val = _unit.Quantity(val, _unit.picosecond**-1)
%}
// copy.copy / copy.deepcopy (openmmtools' ContextCache): openmm.Integrator.__copy__ clones through XML but keeps an
// Integrator* SWIG pointer; downcast the clone and hand its ownership to the FastLMI wrapper
%extend FastLMI::LangevinMiddleIntegrator {
%pythoncode %{
    def __copy__(self):
        import openmm
        clone = openmm.XmlSerializer.clone(self)
        out = LangevinMiddleIntegrator.cast(clone)
        clone.thisown = False
        out.thisown = True
        return out

    def __deepcopy__(self, memo):
        return self.__copy__()
%}
}

%feature("docstring") FastLMI::LangevinMiddleIntegrator::cast "The FastLMI integrator behind an Integrator reference (e.g. after XmlSerializer.deserialize), or None.
The result is a borrowed reference: it does not own the integrator, so the owner (the object passed in) must outlive it. Using it after the owner is gone is undefined."

namespace FastLMI {
using namespace OpenMM;

class LangevinMiddleIntegrator : public OpenMM::Integrator {
public:
    LangevinMiddleIntegrator(double temperature, double frictionCoeff, double stepSize, int comFrequency = 100);
    /** The FastLMI integrator behind an Integrator reference (e.g. after XmlSerializer.deserialize), or None. */
    static LangevinMiddleIntegrator* cast(OpenMM::Integrator& integrator);
    double getTemperature() const;
    void setTemperature(double temp);
    double getFriction() const;
    void setFriction(double coeff);
    int getRandomNumberSeed() const;
    void setRandomNumberSeed(int seed);
    unsigned long long getNoiseCounter() const;
    void setNoiseCounter(unsigned long long counter);
    int getComFrequency() const;
    void setComFrequency(int frequency);
    void step(int steps);
};

}
