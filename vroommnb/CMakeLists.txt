# VroommNonbondedForce: list-free direct-space nonbonded force for OpenMM's CUDA platform (+ a Reference/CPU kernel).
#   cmake -S . -B build -DOPENMM_DIR=$PREFIX -DCMAKE_INSTALL_PREFIX=$PREFIX -DCMAKE_CUDA_ARCHITECTURES="86-real"
cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86-real")
endif()
project(VroommNB VERSION 0.1.0 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(OPENMM_DIR "$ENV{CONDA_PREFIX}" CACHE PATH "OpenMM install prefix")
find_package(CUDAToolkit REQUIRED)
find_library(OPENMM_LIBRARY OpenMM PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA PATHS ${OPENMM_DIR}/lib/plugins NO_DEFAULT_PATH REQUIRED)
set(OPENMM_INCLUDES ${OPENMM_DIR}/include ${OPENMM_DIR}/include/openmm/cuda)
# FastLMI (installed first, same prefix): VroommNBCUDA identifies its integrator, which counts replaced positions
set(FASTLMI_DIR "${CMAKE_INSTALL_PREFIX}" CACHE PATH "FastLMI install prefix (default: CMAKE_INSTALL_PREFIX; also tries OPENMM_DIR)")
find_library(FASTLMI_LIBRARY FastLMI PATHS ${FASTLMI_DIR}/lib ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_path(FASTLMI_INCLUDE_DIR fastlmi/LangevinMiddleIntegrator.h PATHS ${FASTLMI_DIR}/include ${OPENMM_DIR}/include NO_DEFAULT_PATH REQUIRED)

add_library(VroommNB SHARED openmmapi/src/VroommNonbondedForce.cpp serialization/src/VroommNonbondedForceProxy.cpp
    serialization/src/VroommNBSerializationProxyRegistration.cpp)
target_include_directories(VroommNB BEFORE PUBLIC ${CMAKE_SOURCE_DIR}/openmmapi/include ${CMAKE_SOURCE_DIR}/serialization/include
    ${OPENMM_INCLUDES})
target_link_libraries(VroommNB PUBLIC ${OPENMM_LIBRARY})
set_target_properties(VroommNB PROPERTIES INSTALL_RPATH "\$ORIGIN")

add_library(VroommNBCUDA SHARED platforms/cuda/src/CudaVroommNBKernel.cu platforms/cuda/src/CudaVroommNBReciprocal.cu
            platforms/cuda/src/CudaVroommNBAlchemical.cu platforms/cuda/src/CudaVroommNBKernelFactory.cpp
            platforms/cuda/src/FastLMIProbe.cpp)
target_include_directories(VroommNBCUDA PRIVATE platforms/cuda/src)
# FastLMI's prefix is usually OpenMM's (already on the path, after our own headers, which an older installed copy there must not
# shadow: a directory listed here would move ahead of them); a separate FASTLMI_DIR is added at the end
if(NOT FASTLMI_INCLUDE_DIR IN_LIST OPENMM_INCLUDES)
    target_include_directories(VroommNBCUDA AFTER PRIVATE ${FASTLMI_INCLUDE_DIR})
endif()
target_compile_options(VroommNBCUDA PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --extended-lambda -ftz=true -prec-div=false -prec-sqrt=false>)
target_link_libraries(VroommNBCUDA PRIVATE VroommNB ${FASTLMI_LIBRARY} ${OPENMM_CUDA_LIBRARY} CUDA::cudart CUDA::cuda_driver CUDA::cufft)
set_target_properties(VroommNBCUDA PROPERTIES INSTALL_RPATH "\$ORIGIN;\$ORIGIN/..")

# Reference and CPU platforms (plain C++, double precision): testing without a GPU and OpenMM's minimizer fallback
add_library(VroommNBReference SHARED platforms/reference/src/ReferenceVroommNBKernel.cpp
            platforms/reference/src/ReferenceVroommNBKernelFactory.cpp)
target_include_directories(VroommNBReference PRIVATE platforms/reference/src ${OPENMM_DIR}/include/openmm/reference)
target_link_libraries(VroommNBReference PRIVATE VroommNB ${OPENMM_LIBRARY})
set_target_properties(VroommNBReference PROPERTIES INSTALL_RPATH "\$ORIGIN;\$ORIGIN/..")

install(TARGETS VroommNB LIBRARY DESTINATION lib)
install(TARGETS VroommNBCUDA VroommNBReference LIBRARY DESTINATION lib/plugins)
install(DIRECTORY openmmapi/include/vroommnb serialization/include/vroommnb DESTINATION include)

find_package(SWIG 4.0 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
include(UseSWIG)
set_source_files_properties(python/vroommnb.i PROPERTIES CPLUSPLUS ON SWIG_MODULE_NAME vroommnb_swig)
swig_add_library(vroommnb_swig TYPE MODULE LANGUAGE python
    OUTPUT_DIR ${CMAKE_BINARY_DIR}/python/vroommnb OUTFILE_DIR ${CMAKE_BINARY_DIR}/swig SOURCES python/vroommnb.i)
set_property(TARGET vroommnb_swig PROPERTY SWIG_INCLUDE_DIRECTORIES ${OPENMM_DIR}/include ${CMAKE_SOURCE_DIR}/openmmapi/include)
target_include_directories(vroommnb_swig BEFORE PRIVATE ${CMAKE_SOURCE_DIR}/openmmapi/include ${OPENMM_INCLUDES})
target_link_libraries(vroommnb_swig PRIVATE VroommNB ${OPENMM_LIBRARY} Python3::Module)
set_target_properties(vroommnb_swig PROPERTIES OUTPUT_NAME "_vroommnb_swig" PREFIX "" SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python/vroommnb INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib;${OPENMM_DIR}/lib")
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_paths()['platlib'])"
    OUTPUT_VARIABLE PY_SITE OUTPUT_STRIP_TRAILING_WHITESPACE)
install(TARGETS vroommnb_swig LIBRARY DESTINATION ${PY_SITE}/vroommnb)
install(FILES python/vroommnb/__init__.py python/vroommnb/accelerate.py python/vroommnb/listbuffer.py python/vroommnb/alchemical.py
              python/vroommnb/convert.py python/vroommnb/limits.py python/vroommnb/lj.py
              python/vroommnb/ljfit.py python/vroommnb/prolate.py python/vroommnb/openfe.py
              ${CMAKE_BINARY_DIR}/python/vroommnb/vroommnb_swig.py DESTINATION ${PY_SITE}/vroommnb)
# VROOMMNB_OPENFE=1: enable vroommnb.openfe in every Python started in this env (plain `openfe quickrun`); no-op otherwise
install(FILES python/vroommnb-openfe.pth DESTINATION ${PY_SITE})
