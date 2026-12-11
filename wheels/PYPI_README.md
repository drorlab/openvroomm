# OpenVrooMM

OpenVrooMM speeds up OpenMM molecular dynamics **2-3x** on NVIDIA GPUs for CHARMM and AMBER force fields. This
wheel contains:

- `openmm`: OpenMM 8.6.1 with the OpenVrooMM patches (CUDA, CPU and Reference platforms);
- `vroommnb`: `VroommNonbondedForce`, a faster direct-space nonbonded force and prolate-split PME;
- `fastlmi`: a fused `LangevinMiddleIntegrator`, derived from NVIDIA cuPotential's OpenMM plugin (Apache-2.0).

It provides the `openmm` package, so install it in a fresh environment without the `openmm` distribution.

## Requirements

- Linux x86-64 with glibc 2.17 or newer (CentOS 7 and newer);
- an NVIDIA GPU, Pascal (sm_61) or newer;
- an NVIDIA driver for CUDA 12.4 (R550 or newer). pip installs the CUDA 12.4 runtime, NVRTC and cuFFT wheels.

## Install and check

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install openvroomm
vroomm-check
```

On glibc 2.17-2.27 systems such as CentOS 7, use `pip install --only-binary=:all: openvroomm`: the newest
numpy and scipy releases have no wheels for them, and this makes pip pick the newest ones that do.

`vroomm-check` compares forces with stock OpenMM, runs short dynamics and prints the speedup on this GPU.

## Use

Build your OpenMM system as usual, then:

```python
import vroommnb
system, integrator = vroommnb.accelerate(system, integrator, box=state)
```

`vroomm-tune SYSTEM_DIR` times a few settings for one system on the local GPU and prints the fastest.

Documentation, examples and sources: <https://github.com/drorlab/openvroomm>.

## Licenses

OpenVrooMM's own code is MIT. OpenMM is MIT, with its CUDA platform under the LGPL; FastLMI is Apache-2.0;
the bundled pocketfft is BSD-3-Clause. The license files are in the wheel's `.dist-info/licenses/`.
