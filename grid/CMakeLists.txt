# The qcx-grid module (molecular integration grids).
#
# Provides the radial (Euler-Maclaurin) and angular (Lebedev, recovered
# from first principles by tools/grid/gen_lebedev.py) quadratures, the
# per-atom product grid, the Becke/SSF atomic partition, the molecular
# grid that combines them, and the AO-at-point evaluator.  The grid
# consumers (Hirshfeld/Voronoi charges, ESP fits) live in the properties
# module.  Sits between basisset and integrals in the module DAG
# (check_dag.py).
add_library(qcx-grid ${QCX_MODULE_LIBRARY_TYPE}
  src/angular_grid.cpp
  src/radial_grid.cpp
  src/atomic_grid.cpp
  src/partition_function.cpp
  src/molecular_grid.cpp
  src/ao_evaluator.cpp
  src/geometry_translation.cpp
  src/xc_grid_engine.cpp
  src/xc_gradient.cpp
  src/xc_kernel_action.cpp
  src/xc_kernel_gradient.cpp
  src/xc_third_derivative.cpp
)
target_include_directories(qcx-grid PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(qcx-grid PUBLIC cxx_std_23)
# The public headers expose core, molecule, basisset, and symmetry types
# (the symmetry-adapted angular rule consumes PointGroupName). The XC
# engine's public headers additionally expose Eigen matrices and the excgrid
# geometry/block/kernel types, so those include paths travel with the link -
# PRIVATE would only be correct if the engine header hid every excgrid type.
target_link_libraries(qcx-grid
  PUBLIC qcx-core qcx-molecule qcx-basisset qcx-symmetry eigen excgrid::excgrid)

# PCH is mandatory on every first-party target.
target_precompile_headers(qcx-grid PRIVATE
    <qcx/grid/angular_grid.hpp>)

# The device AO evaluator: the CUDA lane over the module's Gaussian
# convention, a static library of its own so the CPU targets stay free of the
# CUDA runtime. STATIC in both link modes for the backend CUDA block's reason.
if (QCX_ENABLE_CUDA)
    add_library(qcx-grid-cuda STATIC
        src/ao_evaluator_cuda.cpp
        src/ao_evaluator_cuda.cu
        src/xc_device_kernels.cpp
        src/xc_device_kernels.cu)
    target_include_directories(qcx-grid-cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_include_directories(qcx-grid-cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_features(qcx-grid-cuda PUBLIC cxx_std_23)
    target_link_libraries(qcx-grid-cuda PUBLIC qcx-grid PRIVATE qcx-memory CUDA::cudart)
    # CUDA-safe PCH only.
    target_precompile_headers(qcx-grid-cuda PRIVATE
        <cuda_runtime.h>)
endif()

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-grid-tests
        tests/angular_grid_test.cpp
        tests/symmetry_adapted_grid_test.cpp
        tests/radial_grid_test.cpp
        tests/atomic_grid_test.cpp
        tests/partition_function_test.cpp
        tests/molecular_grid_test.cpp
        tests/ao_evaluator_test.cpp
        tests/xc_assembly_test.cpp
        tests/xc_gradient_test.cpp
        tests/xc_gradient_hessian_test.cpp
        tests/xc_hessian_exactness_test.cpp
        tests/xc_kernel_action_test.cpp
        tests/xc_kernel_gradient_test.cpp
        tests/xc_third_derivative_test.cpp
        tests/tau_reference_test.cpp
        tests/quadrature_cross_validation_test.cpp
        tests/synthetic_fixture.cpp
        tests/synthetic_fixture_test.cpp
        tests/xc_screening_test.cpp)
    target_link_libraries(qcx-grid-tests PRIVATE ${QCX_LINK_grid} qcx-test-fixtures gtest gtest_main)

    qcx_apply_asan_runtime(qcx-grid-tests)
    qcx_apply_fast_test_mode(qcx-grid-tests)

    target_precompile_headers(qcx-grid-tests PRIVATE
        <gtest/gtest.h>
        <qcx/grid/angular_grid.hpp>)

    include(GoogleTest)
    gtest_discover_tests(qcx-grid-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})

    if (QCX_ENABLE_CUDA AND TARGET qcx-grid-cuda)
        # Host-side C++23 test of the device AO evaluator; self-skips without
        # a CUDA device (Create answers kDeviceError).
        add_executable(qcx-grid-cuda-tests
            tests/ao_evaluator_cuda_test.cpp
            tests/xc_device_kernels_test.cpp)
        target_include_directories(qcx-grid-cuda-tests PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(qcx-grid-cuda-tests PRIVATE
            qcx-grid-cuda qcx-test-fixtures CUDA::cudart gtest gtest_main)
        target_precompile_headers(qcx-grid-cuda-tests PRIVATE
            <gtest/gtest.h>
            <qcx/grid/ao_evaluator_cuda.hpp>)

        qcx_apply_asan_runtime(qcx-grid-cuda-tests)
        qcx_apply_fast_test_mode(qcx-grid-cuda-tests)

        gtest_discover_tests(qcx-grid-cuda-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    endif()

    # THE LARGE CATEGORY (the root CMakeLists carries the mechanism). These
    # two leave the routine selection and run with
    # `ctest -L large -j`.
    #
    # THE ASYMMETRY THAT PUT A DEBUG-ONLY COST IN A RELEASE-NAMED CATEGORY,
    # stated because it is the reason the membership rule is "long in ANY
    # regular configuration" rather than "long in Release": measured on this
    # tree (2026-09-18), ScreenedPairTermsScale costs 363 s in Debug against
    # ~14 s in Release, and ZeroToleranceReproducesTheDensePath 303 s against
    # ~14 s. Against a 60 s bar neither registers in Release at all and both
    # register hugely in Debug, and it was exactly this file - plus
    # footprint_test.cpp - that carried ZERO qcx::testing::IsFastOnlyMode()
    # calls, so the per-test fast-mode gate was wired (grid/CMakeLists.txt calls
    # qcx_apply_fast_test_mode below) and inert in the one file that needed
    # it. A per-test opt-in cannot be made to fail safe; a manifest can, and
    # that is what this is. footprint_test.cpp itself took the gate later
    # (2026-10-20, when CI began building the shipped integral ceiling), which
    # is why its two slow cases no longer pin any CI leg to a reduced matrix.
    #
    # This is a manifest rather than a directory move because
    # xc_screening_test.cpp carries 9 cases of which only these 2 are long;
    # splitting the file is the follow-up, naming them here is what takes the
    # Debug leg down today.
    #
    # The kernel-action finite difference joined the manifest on 2026-12-04:
    # it costs 1352 s in Debug alone and timed out at the 2400 s routine
    # budget when three ctest sweeps ran concurrently (it passes clean on an
    # unloaded machine, so this is a category error, not a defect). The file's
    # other three cases are synthetic refusal checks and stay routine; a
    # split of xc_kernel_action_test.cpp is the follow-up, the same way it is
    # for xc_screening_test.cpp.
    qcx_mark_large_cases(grid
        XcScreeningTest.ScreenedPairTermsScaleWithTheKeptCountNotTheBasisSize
        XcScreeningTest.ZeroToleranceReproducesTheDensePathForEveryAngularMomentum
        XcKernelActionTest.TheActionMatchesTheSecondDifferenceOfTheXcEnergy)
endif()
