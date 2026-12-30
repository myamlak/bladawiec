# The properties module (populations, bond orders, multipole
# moments, condensed indices, density partitioning charges, ESP fits,
# EDDB delocalization, Nalewajski-Mrozek bond orders, ETS-NOCV, density
# at the nuclei, and the total analytic gradient).
# Consumes the scf results' densities through pure matrix algebra and
# grid quadrature; links integrals for the overlap/dipole/quadrupole
# matrices and the shell list, response/dispersion for the gradient's
# response state and dispersion term, and io for the run's method word and
# the [properties] keys the coverage declarations name. Sits after io in the
# module DAG (check_dag.py).
add_library(qcx-properties ${QCX_MODULE_LIBRARY_TYPE}
  src/populations.cpp
  src/multipoles.cpp
  src/fukui.cpp
  src/charges.cpp
  src/esp.cpp
  src/eddb.cpp
  src/nalewajski.cpp
  src/nocv.cpp
  src/density_at_nuclei.cpp
  src/qtaim.cpp
  src/gradient.cpp
  src/hessian.cpp
  src/spin_hessian.cpp
  src/polarizability.cpp
  src/stability.cpp
  src/excited_states.cpp
  src/excited_gradient.cpp
  src/spin_flip_states.cpp
  src/internal/spin_fock_response.cpp
  src/internal/spin_reference.cpp
  src/f1_certificate.cpp
  src/internal/f1_enclosures.cpp
  src/internal/f1_forward_error.cpp
  src/internal/f1_hessian_build_error.cpp
  src/internal/f1_sha256.cpp
  src/internal/f1_xc_interval.cpp
  src/internal/fitted_response.cpp
  src/internal/fock_response.cpp
  src/internal/hessian_symmetry.cpp
  src/internal/hessian_terms.cpp
  src/internal/reference_validation.cpp
  src/property_registry.cpp
  src/xc_symmetry.cpp
)
target_include_directories(qcx-properties PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(qcx-properties PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(qcx-properties PUBLIC cxx_std_23)
# The public headers expose Molecule, BasisSet, MolecularGrid, Eigen
# matrix types, the integrals derivative surface, the SCF reference, the
# response state, the resolved dispersion request and the method word, so
# consumers need those include paths and link targets too.
target_link_libraries(qcx-properties
  PUBLIC qcx-core qcx-molecule qcx-basisset qcx-grid qcx-integrals qcx-scf qcx-response
         qcx-dispersion qcx-io eigen)

# PCH is mandatory on every target.
target_precompile_headers(qcx-properties PRIVATE
    <qcx/properties/populations.hpp>
    <qcx/properties/multipoles.hpp>
    <qcx/properties/fukui.hpp>
    <qcx/properties/charges.hpp>
    <qcx/properties/esp.hpp>
    <qcx/properties/eddb.hpp>
    <qcx/properties/nalewajski.hpp>
    <qcx/properties/nocv.hpp>
    <qcx/properties/density_at_nuclei.hpp>
    <qcx/properties/qtaim.hpp>
    <qcx/properties/gradient.hpp>
    <qcx/properties/f1_certificate.hpp>
    <qcx/properties/wavefunction_view.hpp>
    <qcx/properties/property_registry.hpp>
    <qcx/grid/molecular_grid.hpp>
    <Eigen/Dense>)

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-properties-tests
        tests/populations_test.cpp
        tests/multipoles_test.cpp
        tests/fukui_test.cpp
        tests/charges_test.cpp
        tests/esp_test.cpp
        tests/eddb_test.cpp
        tests/nalewajski_test.cpp
        tests/nocv_test.cpp
        tests/density_at_nuclei_test.cpp
        tests/qtaim_test.cpp
        tests/gradient_test.cpp
        tests/fitted_gradient_test.cpp
        tests/spin_gradient_test.cpp
        tests/response_reference_test.cpp
        tests/embedding_gradient_test.cpp
        tests/wavefunction_view_test.cpp
        tests/xc_symmetry_test.cpp
        tests/property_registry_test.cpp
        tests/hessian_test.cpp
        tests/hessian_density_derivative_test.cpp
        tests/nuclear_repulsion_hessian_test.cpp
        tests/spin_hessian_test.cpp
        tests/stability_test.cpp
        tests/polarizability_test.cpp
        tests/excited_states_test.cpp
        tests/excited_gradient_test.cpp
        tests/excited_gradient_xc_test.cpp
        tests/spin_flip_states_test.cpp
        tests/f1_certificate_test.cpp
        tests/f1_hessian_build_error_test.cpp
        tests/rij_hessian_test.cpp)
    target_include_directories(qcx-properties-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(qcx-properties-tests PRIVATE ${QCX_LINK_properties} ${QCX_LINK_integrals} ${QCX_LINK_scf} ${QCX_LINK_response} ${QCX_LINK_dispersion} ${QCX_LINK_grid} qcx-test-fixtures gtest gtest_main)

    qcx_apply_asan_runtime(qcx-properties-tests)
    qcx_apply_blas_runtime(qcx-properties-tests)
    qcx_apply_fast_test_mode(qcx-properties-tests)

    # The automatic operator-band pin reads def2-SVP from the source tree.
    target_compile_definitions(qcx-properties-tests PRIVATE
        QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")

    target_precompile_headers(qcx-properties-tests PRIVATE
        <gtest/gtest.h>
        <qcx/properties/populations.hpp>
        <qcx/properties/multipoles.hpp>
        <qcx/properties/fukui.hpp>
        <qcx/properties/charges.hpp>
        <qcx/properties/esp.hpp>
        <qcx/properties/eddb.hpp>
        <qcx/properties/nalewajski.hpp>
        <qcx/properties/nocv.hpp>
        <qcx/properties/density_at_nuclei.hpp>
        <qcx/properties/qtaim.hpp>
        <qcx/properties/gradient.hpp>
        <qcx/properties/f1_certificate.hpp>
        <qcx/properties/wavefunction_view.hpp>
        <qcx/properties/property_registry.hpp>)

    include(GoogleTest)
    qcx_blas_is_mkl(_qcxMkl)
    if (_qcxMkl)
        # PRE_TEST discovery: the discovery process does not inherit the
        # test's environment, so the MKL DLLs copied above must be present
        # before the exe runs - same wiring as qcx-scf-tests.
        gtest_discover_tests(qcx-properties-tests
            DISCOVERY_MODE PRE_TEST
            PROPERTIES ENVIRONMENT "MKL_THREADING_LAYER=SEQUENTIAL"
            TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    else()
        gtest_discover_tests(qcx-properties-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    endif()

    # The six-method open-shell FD row is minutes in Release and much longer in
    # Debug (measured 2026-11-29, MSVC avx2 Debug: still running after ~1 h of
    # CPU), so it carries the large label; the fast equivalences, gate and
    # extraction rows of the same suite stay in the routine run.
    # The seam stationarity regression converges a reference to 1e-12/1e-10
    # for two methods - minutes in Debug (measured 2026-12-03) - so it carries
    # the large label with the FD row. The two total-Hessian finite-difference
    # rows (RHF water and PBE water) are minutes in Debug and slow in Release
    # under load, so they carry the large label and stay out of the routine run.
    qcx_mark_large_cases(properties
        SpinGradientTest.EachOpenShellGradientIsItsEnergysDerivative
        SpinGradientTest.ADiisSeamReferenceIsStationary
        TotalHessianTest.TheSymmetryAdaptedPathMatchesTheCartesianPathOnD2hEthene
        TotalHessianTest.TheHessianIsTheFiniteDifferenceOfTheAnalyticGradientOnWater
        TotalHessianTest.TheHessianIsTheFiniteDifferenceOfTheAnalyticGradientOnPbeWater
        TotalHessianTest.TheSymmetryAdaptedHessianIsTheFiniteDifferenceOfTheGradientOnWater)
endif()
