#include "vroommnb/VroommNonbondedForce.h"
#include "vroommnb/VroommNonbondedForceProxy.h"
#include "openmm/serialization/SerializationProxy.h"
#include <typeinfo>

// Registers the proxy when libVroommNB is loaded: by `import vroommnb`, by OpenMM's plugin loader (through
// libVroommNBCUDA), or by a C++ program linked against it. Same pattern as OpenMM's own serialization libraries.
extern "C" void __attribute__((constructor)) registerVroommNBSerializationProxies() {
    OpenMM::SerializationProxy::registerProxy(typeid(VroommNB::VroommNonbondedForce), new VroommNB::VroommNonbondedForceProxy());
}
