# FastLMI: the fused LangevinMiddle + SETTLE/SHAKE integrator from the NVIDIA cuPotential
# OpenMM plugin (v0.3.5, Apache-2.0), built standalone against a stock OpenMM install.
#
#   cmake -S . -B build -DOPENMM_DIR=$PREFIX -DCMAKE_INSTALL_PREFIX=$PREFIX \
#         -DCMAKE_CUDA_ARCHITECTURES="86-real"
#   cmake --build build -j && cmake --install build
#
# Installs libFastLMI.so to lib/, libFastLMICUDA.so to lib/plugins/ (loaded by OpenMM's
# plugin loader) and the `fastlmi` Python package to the active site-packages.
cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Native code only: RTX 3090 / A40 (8.6) run 86 SASS, as does any later 8.x GPU.
    set(CMAKE_CUDA_ARCHITECTURES "86-real")
endif()
project(FastLMI VERSION 0.1.0 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

set(OPENMM_DIR "$ENV{CONDA_PREFIX}" CACHE PATH "OpenMM install prefix")
find_package(CUDAToolkit REQUIRED)
find_library(OPENMM_LIBRARY OpenMM PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA PATHS ${OPENMM_DIR}/lib/plugins NO_DEFAULT_PATH REQUIRED)
set(OPENMM_INCLUDES ${OPENMM_DIR}/include ${OPENMM_DIR}/include/openmm/cuda)

# --- API library (host only)
add_library(FastLMI SHARED openmmapi/src/LangevinMiddleIntegrator.cpp serialization/src/LangevinMiddleIntegratorProxy.cpp)
target_include_directories(FastLMI PUBLIC openmmapi/include serialization/include ${OPENMM_INCLUDES})
target_link_libraries(FastLMI PUBLIC ${OPENMM_LIBRARY})
set_target_properties(FastLMI PROPERTIES INSTALL_RPATH "\$ORIGIN")

# --- CUDA kernels (OpenMM plugin)
add_library(FastLMICUDA SHARED
    platforms/cuda/src/CudaLangevinMiddleKernel.cu
    platforms/cuda/src/CudaKernelFactory.cpp)
target_include_directories(FastLMICUDA PRIVATE platforms/cuda/src)
target_compile_options(FastLMICUDA PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--threads=0 -lineinfo>)
target_link_libraries(FastLMICUDA PRIVATE FastLMI ${OPENMM_CUDA_LIBRARY} CUDA::cudart CUDA::cuda_driver)
set_target_properties(FastLMICUDA PROPERTIES INSTALL_RPATH "\$ORIGIN;\$ORIGIN/..")

install(TARGETS FastLMI LIBRARY DESTINATION lib)
install(TARGETS FastLMICUDA LIBRARY DESTINATION lib/plugins)
install(DIRECTORY openmmapi/include/fastlmi serialization/include/fastlmi DESTINATION include)

# --- Python wrapper (SWIG, against OpenMM's installed swig headers)
find_package(SWIG 4.0 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
include(UseSWIG)
set_source_files_properties(python/fastlmi.i PROPERTIES CPLUSPLUS ON SWIG_MODULE_NAME fastlmi_swig)
swig_add_library(fastlmi_swig TYPE MODULE LANGUAGE python
    OUTPUT_DIR ${CMAKE_BINARY_DIR}/python/fastlmi
    OUTFILE_DIR ${CMAKE_BINARY_DIR}/swig
    SOURCES python/fastlmi.i)
set_property(TARGET fastlmi_swig PROPERTY SWIG_INCLUDE_DIRECTORIES ${OPENMM_DIR}/include ${CMAKE_SOURCE_DIR}/openmmapi/include)
target_include_directories(fastlmi_swig BEFORE PRIVATE openmmapi/include ${OPENMM_INCLUDES})
target_link_libraries(fastlmi_swig PRIVATE FastLMI ${OPENMM_LIBRARY} Python3::Module)
set_target_properties(fastlmi_swig PROPERTIES OUTPUT_NAME "_fastlmi_swig" PREFIX "" SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python/fastlmi
    INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib;${OPENMM_DIR}/lib")
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_paths()['platlib'])"
    OUTPUT_VARIABLE PY_SITE OUTPUT_STRIP_TRAILING_WHITESPACE)
install(TARGETS fastlmi_swig LIBRARY DESTINATION ${PY_SITE}/fastlmi)
install(FILES python/fastlmi/__init__.py ${CMAKE_BINARY_DIR}/python/fastlmi/fastlmi_swig.py DESTINATION ${PY_SITE}/fastlmi)
