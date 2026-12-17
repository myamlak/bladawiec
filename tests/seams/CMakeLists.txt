# The seams target: the contracts Phase 2 lays for Phases 3 to 8 (S1 to S15)
# in one place. seams_test.cpp pins signatures, enumerator values, refusal ids
# and their owning phases (mostly at compile time); calculation_seam_test.cpp
# runs the S1 lifetime contract and the S13 adapter. A later phase that
# changes a seam edits these files, and that edit is what review sees.
add_executable(qcx-seams-test
    seams_test.cpp
    calculation_seam_test.cpp)
target_compile_features(qcx-seams-test PRIVATE cxx_std_23)
# The refusal tables of every module that declares one are read directly, so
# each such module is named; all are upstream of driver, so the DAG allows it.
# storage is the one module added only under QCX_ENABLE_IO: its refusals
# header is header-only (qcx/refusal.hpp from core), so the seams target reads
# the storage table from its include directory rather than linking a target
# that does not exist in an IO-off tree. The catalogue stays complete.
target_include_directories(qcx-seams-test PRIVATE ${CMAKE_SOURCE_DIR}/storage/include)
target_link_libraries(qcx-seams-test PRIVATE
    ${QCX_LINK_driver} ${QCX_LINK_properties} ${QCX_LINK_response} ${QCX_LINK_io}
    ${QCX_LINK_tensorstore} ${QCX_LINK_grid} ${QCX_LINK_dispersion}
    ${QCX_LINK_integrals} GTest::gtest_main)
qcx_apply_asan_runtime(qcx-seams-test)
qcx_apply_blas_runtime(qcx-seams-test)
qcx_apply_fast_test_mode(qcx-seams-test)

include(GoogleTest)
gtest_discover_tests(qcx-seams-test
    TEST_PREFIX "seams."
    DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS}
    PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS} LABELS seams)

# S14: the shared library's export surface. Only in the composed-library
# configuration: a consumer that links ONLY qcx and calls Calculation, and
# the export scan of the image (tools/check_export_surface.py).
if (QCX_BUILD_SHARED)
    add_executable(qcx-seams-shared-consumer shared_consumer.cpp)
    target_compile_features(qcx-seams-shared-consumer PRIVATE cxx_std_23)
    target_link_libraries(qcx-seams-shared-consumer PRIVATE qcx)
    qcx_apply_blas_runtime(qcx-seams-shared-consumer)
    add_test(NAME seams.SharedConsumerCallsCalculation
        COMMAND qcx-seams-shared-consumer)
    set_tests_properties(seams.SharedConsumerCallsCalculation PROPERTIES LABELS seams)

    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND AND NOT MSVC)
        add_test(NAME seams.ExportSurfaceHasNoTierToken
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/check_export_surface.py $<TARGET_FILE:qcx>)
        set_tests_properties(seams.ExportSurfaceHasNoTierToken PROPERTIES LABELS seams)
    endif()
endif()
