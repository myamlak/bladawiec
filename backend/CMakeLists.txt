# macOS ships neither an OpenMP runtime nor <omp.h>, and Homebrew's libomp
# lands outside every path the compiler searches by default. The CI legs
# install it and name the RUNTIME to CMake (OpenMP_CXX_FLAGS,
# OpenMP_CXX_LIB_NAMES, OpenMP_omp_LIBRARY) but never the HEADER directory -
# and that half cannot be left to FindOpenMP here. The module skips its entire
# search when those flags arrive pre-set (its own
# `if(NOT DEFINED OpenMP_<LANG>_FLAGS ...)` guard at the top-level loop), so
# OpenMP_CXX_INCLUDE_DIR is never discovered, OpenMP::OpenMP_CXX is left with
# no INTERFACE_INCLUDE_DIRECTORIES, find_package(OpenMP REQUIRED) reports
# SUCCESS, and the build dies much later on `#include <omp.h>` - which is
# exactly what the 2026-09-18 macOS legs show: the failing compile line carries
# every other module's include directory and not OpenMP's. The control flow
# above is read from CMake 4.4.2's FindOpenMP.cmake (the flags guard at
# lines 640-657, and INCLUDE_DIR -> INCLUDE_DIRS -> the imported target at
# lines 752-773).
#
# Resolving the header directory HERE closes the gap on the CMake side, so it
# does not depend on the leg passing one more flag. An explicitly supplied
# OpenMP_CXX_INCLUDE_DIR - the module's documented input - is honoured and
# this block stands aside.
if (APPLE AND NOT OpenMP_CXX_INCLUDE_DIR)
    find_program(_qcxBrewExecutable brew)
    if (_qcxBrewExecutable)
        execute_process(
            COMMAND "${_qcxBrewExecutable}" --prefix libomp
            OUTPUT_VARIABLE _qcxLibompPrefix
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _qcxLibompResult)
        if (_qcxLibompResult EQUAL 0 AND EXISTS "${_qcxLibompPrefix}/include/omp.h")
            set(OpenMP_CXX_INCLUDE_DIR "${_qcxLibompPrefix}/include")
            message(STATUS "qcx: OpenMP headers taken from Homebrew libomp at ${_qcxLibompPrefix}/include")
        endif()
    endif()
endif()

find_package(OpenMP REQUIRED)

# The CPU topology probe has per-OS backends behind one interface.
if (WIN32)
    set(_qcxCpuTopologySource src/cpu_topology_windows.cpp)
else()
    set(_qcxCpuTopologySource src/cpu_topology_posix.cpp)
endif()

# The host-RAM probe follows the same per-OS split; the GPU
# probe's real implementation lives in the CUDA-gated TU of
# qcx-backend-cuda, so these TUs carry the no-CUDA fallback under
# #ifndef QcxHasCuda (defined on qcx-backend in CUDA builds below).
if (WIN32)
    set(_qcxMemoryTopologySource src/memory_topology_windows.cpp)
else()
    set(_qcxMemoryTopologySource src/memory_topology_posix.cpp)
endif()

add_library(qcx-backend ${QCX_MODULE_LIBRARY_TYPE}
  src/cpu_backend.cpp
  src/execution_context.cpp
  src/gpu_compute_profile.cpp
  src/host_compute_profile.cpp
  src/host_compute_profile_lane.cpp
  src/host_compute_profile_simd.cpp
  src/isa_tier.cpp
  src/static_dispatcher.cpp
  src/topology_profile.cpp
  ${_qcxCpuTopologySource}
  ${_qcxMemoryTopologySource}
)
target_include_directories(qcx-backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(qcx-backend PUBLIC cxx_std_23)
target_link_libraries(qcx-backend PUBLIC qcx-core OpenMP::OpenMP_CXX stdexec)
target_precompile_headers(qcx-backend PRIVATE
    <qcx/backend/cpu_backend.hpp>)

# MPI is the execution context's backend. The public header carries no MPI
# type, so the link is PRIVATE; the definition tells a consumer which body the
# library compiled (the stub in an OFF build).
if (QCX_ENABLE_MPI)
    target_link_libraries(qcx-backend PRIVATE MPI::MPI_CXX)
    target_compile_definitions(qcx-backend PUBLIC QcxHasMpi=1)
endif()

# The host compute-profile probe's AVX2 lane carries the /arch:AVX2 flag on its
# own TU only in the shipped QCX_ISA=avx2 configuration, and that TU skips the
# module PCH - the same pair of source properties the integrals module's SIMD
# TUs carry (clang rejects a PCH built without the target feature the TU
# compiles with). The probe's scalar reference lane stays in the portable TU
# precisely so the flag cannot reach it: an auto-vectorized "scalar" lane would
# let the compiler's vector width into the measurement.
if (QCX_ARCH_X86_64 AND QCX_ISA STREQUAL "avx2")
    if (MSVC)
        set_source_files_properties(src/host_compute_profile_simd.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/host_compute_profile_simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
    set_source_files_properties(src/host_compute_profile_simd.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
else()
    # No AVX2 target feature is set in this configuration (a non-x86-64 target,
    # or QCX_ISA=baseline), and the TU compiles none of its intrinsics: its
    # guards read QcxIsaAvx2Fma from qcx/backend/cpu_features.hpp, so
    # MeasureFmaLaneAvx2() returns the scalar lane's reading instead. The PCH
    # skip is not needed either - it exists so clang does not reject a PCH
    # built without the target feature this TU compiles with.
    message(STATUS "qcx-backend: QCX_ISA=${QCX_ISA}, x86-64=${QCX_ARCH_X86_64} - the host compute-profile probe has no AVX2 lane")
endif()

if (QCX_ENABLE_CUDA)
    # QcxHasCuda marks the CUDA-capable TUs and their consumers (the same
    # PUBLIC compile-definition pattern the integrals module uses): the
    # memory-topology fallback TUs of qcx-backend compile out their
    # DetectGpuMemory fallback, so only the real implementation in
    # cuda_backend.cpp defines the symbol.
    target_compile_definitions(qcx-backend PUBLIC QcxHasCuda=1)

    # STATIC in both link modes: the CUDA backend's nvcc/device link is not
    # part of the shared mode's CPU contract, and QCX_BUILD_SHARED promises the
    # CPU path only. An explicit type keeps the static default's linkage
    # exactly.
    add_library(qcx-backend-cuda STATIC
      src/cuda_backend.cpp
      src/cuda_backend.cu
      src/gpu_compute_profile.cu
    )
    target_include_directories(qcx-backend-cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    # The CUDA-safe PCH (<cuda_runtime.h>) is also compiled by the host
    # compiler for the target's C++ source; nvcc finds the toolkit headers on
    # its own, g++ does not.
    target_include_directories(qcx-backend-cuda PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(qcx-backend-cuda PUBLIC qcx-backend)
    # qcx-backend's CUDA build calls the device probe defined in
    # qcx-backend-cuda (topology_profile.cpp -> DetectDevices), so the
    # dependency is mutual; the static-library cycle is what makes every
    # link line resolve it in archive order.
    target_link_libraries(qcx-backend PUBLIC qcx-backend-cuda)
    target_compile_definitions(qcx-backend-cuda PUBLIC QcxHasCuda=1)
    # CUDA-safe list only (C++20): qcx C++23 headers would poison the nvcc TUs.
    target_precompile_headers(qcx-backend-cuda PRIVATE
        <cuda_runtime.h>)

    # The planted host-only-call control: a positive control TU and a planted
    # TU that differs by one __host__ call from device code, compiled with the
    # CUDA targets' include environment and flags. The planted build must fail
    # with the host/device diagnostic naming the planted symbol and no other
    # error line, so a broken environment or an unrelated syntax error cannot
    # pass for the expected rejection. A CTest rather than WILL_FAIL, which
    # passes on any failure. Registered whether or not tests are built: the
    # compile-only configuration runs it with QCX_BUILD_TESTS=OFF.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        set(_qcxCudaNegativeFlags "")
        if (QCX_ARCH_X86_64 AND QCX_ISA STREQUAL "avx2")
            if (MSVC)
                set(_qcxCudaNegativeFlags "--compile-flag=-Xcompiler=/arch:AVX2")
            else()
                set(_qcxCudaNegativeFlags
                    "--compile-flag=-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off")
            endif()
        elseif (QCX_ARCH_X86_64 AND NOT MSVC)
            set(_qcxCudaNegativeFlags
                "--compile-flag=-Xcompiler=-ffp-contract=off,-march=x86-64,-mtune=generic")
        endif()
        # The compile-only leg turns separable compilation on for the device
        # link; the control then compiles with the same relocatable-device
        # flag as the targets it guards.
        if (CMAKE_CUDA_SEPARABLE_COMPILATION)
            list(APPEND _qcxCudaNegativeFlags "--compile-flag=-rdc=true")
        endif()
        string(REPLACE ";" "," _qcxCudaNegativeArch "${CMAKE_CUDA_ARCHITECTURES}")
        add_test(NAME cuda-negative-control
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/check_cuda_negative_control.py
                --nvcc ${CMAKE_CUDA_COMPILER}
                --work-dir ${CMAKE_CURRENT_BINARY_DIR}/cuda-negative-control
                --arch ${_qcxCudaNegativeArch}
                --include ${CMAKE_SOURCE_DIR}/backend/include
                --include ${CMAKE_SOURCE_DIR}/external/boys/include
                ${_qcxCudaNegativeFlags})
        set_tests_properties(cuda-negative-control PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    else()
        message(STATUS
            "Python3 not found: the cuda-negative-control CTest is not registered")
    endif()
endif()

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-backend-tests
      tests/backend_test.cpp
      tests/cpu_topology_test.cpp
      tests/execution_context_test.cpp
      tests/gpu_compute_profile_test.cpp
      tests/host_compute_profile_test.cpp
      tests/isa_tier_test.cpp
      tests/memory_topology_test.cpp
      tests/static_dispatcher_test.cpp
      tests/topology_profile_test.cpp)
    target_link_libraries(qcx-backend-tests PRIVATE ${QCX_LINK_backend} gtest gtest_main)
    target_precompile_headers(qcx-backend-tests PRIVATE
        <gtest/gtest.h>
        <qcx/backend/cpu_backend.hpp>)

    qcx_apply_asan_runtime(qcx-backend-tests)

    include(GoogleTest)
    gtest_discover_tests(qcx-backend-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})

    # DefaultOmpTeamSize's env-honoring first call must be the first thing in
    # its process (the function-local cache warms on first call), so the
    # OMP_NUM_THREADS test gets its own binary instead of sharing
    # qcx-backend-tests' already-warm cache.
    add_executable(qcx-backend-team-size-tests tests/team_size_test.cpp)
    target_link_libraries(qcx-backend-team-size-tests PRIVATE ${QCX_LINK_backend} gtest gtest_main)
    target_precompile_headers(qcx-backend-team-size-tests PRIVATE
        <gtest/gtest.h>
        <qcx/backend/cpu_backend.hpp>)

    qcx_apply_asan_runtime(qcx-backend-team-size-tests)

    gtest_discover_tests(qcx-backend-team-size-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})

    if (QCX_ENABLE_CUDA)
        # Host-side C++23 test (kernels live in qcx-backend-cuda's .cu); needs
        # the CUDA toolkit headers and cudart, which CUDA targets get implicitly.
        add_executable(qcx-backend-cuda-tests
          tests/cuda_smoke_test.cpp
          tests/gpu_device_profile_test.cpp
          tests/gpu_memory_test.cpp
          tests/gpu_topology_test.cpp)
        target_include_directories(qcx-backend-cuda-tests PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIR})
        target_link_libraries(qcx-backend-cuda-tests PRIVATE qcx-backend-cuda CUDA::cudart_static gtest gtest_main)
        target_precompile_headers(qcx-backend-cuda-tests PRIVATE
            <gtest/gtest.h>
            <cuda_runtime.h>)
        qcx_apply_asan_runtime(qcx-backend-cuda-tests)
        gtest_discover_tests(qcx-backend-cuda-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    endif()
endif()

# The MPI smoke test: the bare MPI C interface, no qcx target and no gtest. It
# checks the installation the execution context calls, so a failure is the MPI
# runtime's. The launcher supplies two ranks and its exit code is the verdict.
if (QCX_BUILD_TESTS AND QCX_ENABLE_MPI)
    add_executable(qcx-mpi-smoke tests/mpi_smoke_test.cpp)
    target_link_libraries(qcx-mpi-smoke PRIVATE MPI::MPI_CXX)

    add_test(NAME qcx-mpi-smoke
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:qcx-mpi-smoke> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(qcx-mpi-smoke PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
endif()
