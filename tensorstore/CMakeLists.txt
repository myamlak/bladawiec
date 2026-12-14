# qcx-tensorstore: blocked dense tensors and their scratch (Phase 3, after linalg).
#
# THE DEPENDENCY RULE, in one line: tensorstore may include core, backend,
# memory and linalg, and nothing to their right (tools/check_dag.py reads this
# file's qcx-<module> names; tools/check_header_dag.py reads its #includes).
add_library(qcx-tensorstore ${QCX_MODULE_LIBRARY_TYPE}
    src/index_space.cpp
    src/host_pool.cpp
    src/scratch_directory.cpp
    src/disk_backend.cpp
    src/block_store.cpp
)
target_include_directories(qcx-tensorstore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(qcx-tensorstore PUBLIC cxx_std_23)
target_link_libraries(qcx-tensorstore PUBLIC qcx-core qcx-memory qcx-linalg)

# HDF5 persists only behind QCX_ENABLE_IO, and privately: no HighFive type
# reaches a public header. Without IO the kHdf5 class is refused by name
# (tensorstore.hdf5-class-without-io) and every other class is unchanged, so a
# build without IO runs every calculation that does not persist.
if (QCX_ENABLE_IO)
    target_sources(qcx-tensorstore PRIVATE src/hdf5_block_file.cpp)
    target_link_libraries(qcx-tensorstore PRIVATE highfive)
    target_compile_definitions(qcx-tensorstore PUBLIC QcxHasTensorstoreHdf5=1)
endif()

target_precompile_headers(qcx-tensorstore PRIVATE
    <qcx/tensorstore/block_store.hpp>)

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-tensorstore-tests
        tests/index_space_test.cpp
        tests/round_trip_test.cpp
        tests/region_exhaustion_test.cpp
        tests/scratch_directory_test.cpp
        tests/eviction_test.cpp
        tests/accounting_test.cpp
        tests/ri_mp2_consumer_test.cpp
        tests/refusal_paths_test.cpp
    )
    target_link_libraries(qcx-tensorstore-tests PRIVATE ${QCX_LINK_tensorstore} gtest gtest_main)
    # The module's own include directory explicitly: in the shared build the
    # test links the composed library, whose interface does not carry it, and
    # the precompiled header below names the module header.
    target_include_directories(qcx-tensorstore-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    # The disk-full simulation arms the module's internal write-fault hook.
    target_include_directories(qcx-tensorstore-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_precompile_headers(qcx-tensorstore-tests PRIVATE
        <gtest/gtest.h>
        <qcx/tensorstore/block_store.hpp>)
    qcx_apply_asan_runtime(qcx-tensorstore-tests)
    qcx_apply_blas_runtime(qcx-tensorstore-tests)
    qcx_apply_fast_test_mode(qcx-tensorstore-tests)
    include(GoogleTest)
    gtest_discover_tests(qcx-tensorstore-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS}
        PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
endif()
