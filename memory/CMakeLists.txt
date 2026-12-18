add_library(qcx-memory ${QCX_MODULE_LIBRARY_TYPE}
  src/allocation_instrument.cpp
  src/device_buffer.cpp
  src/first_touch.cpp
  src/transfer_counter.cpp
)
target_include_directories(qcx-memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(qcx-memory PUBLIC cxx_std_23)
target_link_libraries(qcx-memory PUBLIC qcx-core qcx-backend)

# THE <mdspan> PROBE (M12). DenseView (dense_view.hpp) is qcx's own view with
# std::mdspan's vocabulary, because the Linux legs build against the image's
# libstdc++ 13, which has no <mdspan> (libstdc++ ships it from GCC 15). Where
# the header exists, QcxHasStdMdspan adds DenseView::ToMdspan(). The answer is
# asked once per configure and recorded; -DQCX_STD_MDSPAN=ON|OFF overrides it.
# QCX_EXPECT_STD_MDSPAN (ON/OFF, set per CI leg) makes the memory test
# MdspanProbe.MatchesTheLegsExpectation fail when a leg's toolchain changes
# under it - the day every leg flips is the day the swap is due.
if (NOT DEFINED QCX_STD_MDSPAN)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
#include <mdspan>
int main() {
    double a[6] = {};
    using E = std::dextents<std::size_t, 2>;
    std::mdspan<double, E, std::layout_stride> m(a, std::layout_stride::mapping<E>(E(2, 3), std::array<std::size_t, 2>{3, 1}));
    return static_cast<int>(m.extent(0)) - 2;
}" _qcxStdMdspanProbe)
    if (_qcxStdMdspanProbe)
        set(QCX_STD_MDSPAN ON CACHE INTERNAL "std::mdspan with layout_stride is available (probed)")
    else()
        set(QCX_STD_MDSPAN OFF CACHE INTERNAL "std::mdspan with layout_stride is available (probed)")
    endif()
endif()
message(STATUS "qcx-memory: std::mdspan ${QCX_STD_MDSPAN}")
if (QCX_STD_MDSPAN)
    target_compile_definitions(qcx-memory PUBLIC QcxHasStdMdspan=1)
endif()
set(QCX_EXPECT_STD_MDSPAN "" CACHE STRING "The CI leg's expected <mdspan> answer: ON, OFF or empty (record only)")
target_precompile_headers(qcx-memory PRIVATE
    <qcx/memory/device_buffer.hpp>)

if (QCX_ENABLE_CUDA)
    target_link_libraries(qcx-memory PUBLIC qcx-backend-cuda)
endif()

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-memory-tests
      tests/allocation_instrument_test.cpp
      tests/device_buffer_test.cpp
      tests/tensor_test.cpp
      tests/e2e_overlap_test.cpp
      tests/workspace_budget_test.cpp
      tests/device_workspace_budget_test.cpp
      tests/first_touch_test.cpp
      tests/dense_view_test.cpp
      tests/host_block_test.cpp
      tests/transfer_counter_test.cpp
    )
    target_link_libraries(qcx-memory-tests PRIVATE ${QCX_LINK_memory} ${QCX_LINK_backend} gtest gtest_main)
    target_compile_definitions(qcx-memory-tests PRIVATE
        QcxExpectStdMdspan="${QCX_EXPECT_STD_MDSPAN}")
    target_precompile_headers(qcx-memory-tests PRIVATE
        <gtest/gtest.h>
        <qcx/memory/tensor.hpp>
        <qcx/memory/workspace_budget.hpp>
        <qcx/memory/device_workspace_budget.hpp>)

    qcx_apply_asan_runtime(qcx-memory-tests)

    include(GoogleTest)
    gtest_discover_tests(qcx-memory-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})

    if (QCX_ENABLE_CUDA)
        # Host-side C++23 tests (kernels live in backend's .cu); need the
        # CUDA toolkit headers and cudart, which CUDA targets get implicitly.
        add_executable(qcx-memory-cuda-tests
          tests/device_buffer_cuda_test.cpp
          tests/tensor_cuda_test.cpp
          tests/transfer_counter_cuda_test.cpp
        )
        target_include_directories(qcx-memory-cuda-tests PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIR})
        target_link_libraries(qcx-memory-cuda-tests PRIVATE qcx-memory qcx-backend-cuda CUDA::cudart_static gtest gtest_main)
        target_precompile_headers(qcx-memory-cuda-tests PRIVATE
            <gtest/gtest.h>
            <cuda_runtime.h>)
        qcx_apply_asan_runtime(qcx-memory-cuda-tests)
        gtest_discover_tests(qcx-memory-cuda-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    endif()
endif()
