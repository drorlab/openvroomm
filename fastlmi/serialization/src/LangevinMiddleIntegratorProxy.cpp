// Serialization of FastLMI::LangevinMiddleIntegrator. Added 2026 (not part of the cuPotential plugin), following
// OpenMM's LangevinMiddleIntegratorProxy.
#include "fastlmi/LangevinMiddleIntegratorProxy.h"
#include "fastlmi/LangevinMiddleIntegrator.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include <typeinfo>

using namespace FastLMI;
using namespace OpenMM;

LangevinMiddleIntegratorProxy::LangevinMiddleIntegratorProxy() : SerializationProxy("FastLMILangevinMiddleIntegrator") {}

void LangevinMiddleIntegratorProxy::serialize(const void* object, SerializationNode& node) const {
    node.setIntProperty("version", 1);
    const LangevinMiddleIntegrator& integrator = *reinterpret_cast<const LangevinMiddleIntegrator*>(object);
    node.setDoubleProperty("stepSize", integrator.getStepSize());
    node.setDoubleProperty("constraintTolerance", integrator.getConstraintTolerance());
    node.setDoubleProperty("temperature", integrator.getTemperature());
    node.setDoubleProperty("friction", integrator.getFriction());
    node.setIntProperty("randomSeed", integrator.getRandomNumberSeed());
    node.setIntProperty("comFrequency", integrator.getComFrequency());
    node.setIntProperty("integrationForceGroups", integrator.getIntegrationForceGroups());
}

void* LangevinMiddleIntegratorProxy::deserialize(const SerializationNode& node) const {
    if (node.getIntProperty("version") != 1)
        throw OpenMMException("Unsupported version number for FastLMI LangevinMiddleIntegrator");
    LangevinMiddleIntegrator* integrator = new LangevinMiddleIntegrator(node.getDoubleProperty("temperature"),
        node.getDoubleProperty("friction"), node.getDoubleProperty("stepSize"), node.getIntProperty("comFrequency"));
    integrator->setConstraintTolerance(node.getDoubleProperty("constraintTolerance"));
    integrator->setRandomNumberSeed(node.getIntProperty("randomSeed"));
    integrator->setIntegrationForceGroups(node.getIntProperty("integrationForceGroups", 0xFFFFFFFF));
    return integrator;
}

// Registers the proxy when libFastLMI is loaded (by `import fastlmi`, or by OpenMM's plugin loader through
// libFastLMICUDA).
extern "C" void __attribute__((constructor)) registerFastLMISerializationProxies() {
    SerializationProxy::registerProxy(typeid(LangevinMiddleIntegrator), new LangevinMiddleIntegratorProxy());
}
