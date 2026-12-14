#pragma once
namespace OpenMM { class Integrator; }
namespace VroommNBCuda {
/**
 * If the integrator counts position replacements (FastLMI's LangevinMiddleIntegrator, or a CompoundIntegrator whose
 * members all are), stores the count in `version` and returns true. Any other integrator returns false.
 */
bool fastlmiPositionsVersion(OpenMM::Integrator& integrator, unsigned long long& version);
/**
 * The temperature (K) and step size (ps) FastLMI's integrator will step with now: the integrator itself, or a CompoundIntegrator's
 * current member when that is FastLMI's. Host reads only. Any other integrator returns false.
 */
bool fastlmiConditions(OpenMM::Integrator& integrator, double& temperature, double& stepSize);
}
