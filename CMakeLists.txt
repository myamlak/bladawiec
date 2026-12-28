cmake_minimum_required(VERSION 3.27)
project(qcx VERSION 0.31.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Imported targets created by find_package in a module's directory are visible
# only in that directory and below. The composed shared target collects the
# modules' link dependencies at the ROOT, where OpenMP::OpenMP_CXX,
# Boost::graph and the BLAS vendor targets would otherwise be out of scope
# (the first configure of the shared preset failed on exactly that). Global
# visibility changes where the found targets are visible, never which package
# is found or how it is used.
set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL TRUE)

option(QCX_BUILD_TESTS "Build tests" ON)
option(QCX_ASAN "Enable AddressSanitizer (MSVC only; Clang/GCC builds use their own flags)" OFF)

# ===========================================================================
# THE LINK MODE OF THE PROGRAM
# ===========================================================================
#
# OFF is the shipped configuration and what every preset and CI build: each
# qcx-<module> is a static archive and every first-party executable links the
# archives it needs. ON composes ONE `qcx` shared library (qcx.dll /
# libqcx.so) from the same module sources, and every first-party executable -
# the module tests, the driver and the benchmarks - links that one library.
# The module targets are OBJECT libraries in that mode (the shipped STATIC
# archives otherwise): their objects are the image's content, and objects are
# the only content MSVC's auto-export can see. The static configuration's
# targets and link lines are untouched.
#
# WHY ONE IMAGE. The tree keeps process-wide mutable state and thread-local
# storage in headers - the allocation instrument's switches and counters
# (memory/include/qcx/memory/allocation_instrument.hpp) and the CPU
# scheduler's process-wide settings (backend/include/qcx/backend/
# cpu_backend.hpp). A shared library per module gives every module its own
# copy of that state, so a writer in one module and a reader in another
# disagree: the MSVC measurement that retired that shape (2026-11-02) exported
# gAttributionEnabled from qcx-memory.dll while a driver run with
# [memory_instrument] enabled reported zeroes in every column. Composing every
# module's objects into one image puts that state in exactly one place, and
# the composed target is the tree's only SHARED target. What the mode changes
# per platform is stated where each term is set below and on the composed
# target itself.
option(QCX_BUILD_SHARED
    "Compose one qcx shared library from the first-party module objects (vendored trees stay static)"
    OFF)

if (BUILD_SHARED_LIBS AND NOT QCX_BUILD_SHARED)
    # BUILD_SHARED_LIBS alone would make the vendored trees and the modules
    # shared without the PIC, export and runtime-deployment terms below - a
    # configuration that links on one platform and fails on the next. Refuse
    # it rather than build it.
    message(FATAL_ERROR
        "BUILD_SHARED_LIBS is ON but QCX_BUILD_SHARED is OFF. Configure with "
        "-DQCX_BUILD_SHARED=ON: that option sets the per-platform terms a "
        "working shared build needs.")
endif()

# The type of every first-party module target, chosen once so the module
# CMakeLists keep one add_library() call in both configurations. The shipped
# configuration keeps the STATIC archive it has always been; the shared one
# makes the module an OBJECT library whose objects compose qcx.
if (QCX_BUILD_SHARED)
    set(QCX_MODULE_LIBRARY_TYPE OBJECT)
else()
    set(QCX_MODULE_LIBRARY_TYPE STATIC)
endif()

if (QCX_BUILD_SHARED)
    # The vendored trees must stay archives; the composed target states its
    # SHARED type explicitly below, so this variable is not how the mode is
    # expressed. The first-party modules are OBJECT libraries in this mode
    # (QCX_MODULE_LIBRARY_TYPE below), not archives.
    set(BUILD_SHARED_LIBS OFF)

    # PIC for every STATIC archive that ends up inside the composed library -
    # the vendored spdlog (qcx-core links it PUBLIC), excgrid (qcx-grid), any
    # static Boost/HDF5 that find_package returns - and for the module OBJECT
    # libraries whose objects are the image. The variable initializes the
    # target property, so it must precede the first target in the tree.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    if (NOT MSVC)
        # ELF: default visibility at COMPILE time, and the export rule at LINK
        # time, on the one composed image (tools/qcx_exports.map, applied to
        # the qcx target below). Compile-time hiding would need an annotation
        # on every public name, and the module tests and benchmark probes reach
        # internals through public headers, so every qcx:: symbol stays
        # exported. What the link-time rule hides is what must not cross the
        # image boundary: the instantiations of the vendored header libraries
        # and of the Boys library, which a consumer compiles from the same
        # headers itself. tools/check_export_surface.py checks the image (the
        # seams target runs it).
        set(CMAKE_CXX_VISIBILITY_PRESET default)
        set(CMAKE_VISIBILITY_INLINES_HIDDEN OFF)
    endif()

    # ONE RUNTIME DIRECTORY for every first-party executable and for the
    # composed library. Windows has no build-tree rpath: a test binary must
    # find qcx.dll beside it, and test discovery runs the binary at build
    # time. A single bin directory is what makes that true for every target at
    # once instead of a per-target copy rule. The multi-configuration
    # generators append their configuration below this.
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()

# Added as a compile option rather than via CMAKE_CXX_FLAGS so CMake's default
# MSVC flags (/EHsc, /W3, ...) survive alongside the sanitizer flag.
if (QCX_ASAN)
    add_compile_options(/fsanitize=address)
    # ASAN needs debug-info emission: MSVC warns C5072 ("ASAN enabled
    # without debug information emission"), which /WX in third-party
    # targets (gtest, benchmark) promotes to C2220. /Zi at compile and
    # /DEBUG at link is the warning's own prescription. /FS above keeps
    # the PDB access serialized for the parallel build.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
    add_link_options(/DEBUG)
endif()

if (MSVC)
    # The vcpkg toolchain enables /MP for parallel builds; /FS serializes PDB
    # access so multiple cl.exe in one project cannot collide (C1041).
    # Scoped to CXX: nvcc chokes on a bare /FS in CUDA compilation, and
    # MSBuild passes its own /FS to the CUDA host compiler anyway.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/FS>)
endif()

# Backend options. CUDA is off by default and the default builds stay CPU-only.
# The linux-cuda CI leg turns it on to compile and device-link the CUDA targets
# with no GPU; nothing executes there.
option(QCX_ENABLE_CUDA "Build the CUDA backend (requires the CUDA toolkit)" OFF)

# The shared image does not contain the CUDA device objects (they are compiled
# into module libraries that the composed qcx target does not take in).
# Refuse the combination by name rather than let a later, unrelated
# object-link failure explain it.
if (QCX_BUILD_SHARED AND QCX_ENABLE_CUDA)
    message(FATAL_ERROR
        "QCX_SHARED_CUDA_UNSUPPORTED (Phase 8): the composed qcx shared image "
        "does not contain the CUDA device objects. Use QCX_BUILD_SHARED=OFF, or complete the "
        "Phase 8 CUDA/shared-image composition before enabling both options.")
endif()

if (QCX_ENABLE_CUDA)
    enable_language(CUDA)
    # CUDAToolkit provides the CUDA::cudart* imported targets for host-only
    # C++ consumers (e.g. the memory CUDA tests compiled by cl.exe).
    find_package(CUDAToolkit REQUIRED)
    # Device code tops out at C++20 in nvcc 13.x even though the project is C++23.
    set(CMAKE_CUDA_STANDARD 20)
    # Auto-detect the installed GPU, but honor an explicit -D override: CMake's
    # "native" detection needs NVML visibility and fails in non-interactive
    # sessions (disconnected RDP, agents) even when the GPU is present.
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)  # auto-detect the installed GPU
    endif()
endif()

# MPI backs the execution context and the work partition built on it. OFF
# compiles the same interface as a serial stub, so every existing configuration
# is unchanged; ON requires an MPI implementation and uses the imported targets
# FindMPI resolves, never a compiler wrapper script.
option(QCX_ENABLE_MPI "Build the MPI-backed execution context (requires an MPI implementation)" OFF)

if (QCX_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

# Dependency resolution. HDF5 is a compiled
# dependency, so it sits behind an option: the CI Windows job configures
# without it (no vcpkg support there, and hdf5 in CI would burn 2x-billed
# minutes). Benchmarks are local-only.
option(QCX_ENABLE_IO "Enable HDF5 I/O via HighFive" ON)
option(QCX_BUILD_BENCHMARKS "Build benchmarks (local-only; CI never enables it)" OFF)

# The architecture probe. This tree's vector tiers are x86-64 only: the AVX2 micro-GEMMs,
# the CPUID feature probe, and the AVX2 measurement lane of the host
# compute-profile probe. The probe is asked ONCE here, and the modules that own
# those translation units use the answer to decide which per-file target
# features are legal to set. The sources answer the architecture question from
# the compiler's own macros (QcxArchX86_64, defined by
# qcx/backend/cpu_features.hpp), and the tier question from the tier they were
# compiled at (QcxIsaAvx2Fma, same header), so the flags and the source guards
# cannot drift apart.
#
# -DQCX_ARCH_X86_64=ON|OFF overrides the probe. That exists to compile the
# non-x86-64 branches on an x86-64 host, which is how they are checked without
# an arm64 machine, and it is the only reason to set it.
include(CheckCXXSourceCompiles)

if (NOT DEFINED QCX_ARCH_X86_64)
    check_cxx_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#  error not an x86-64 target
#endif
int main() { return 0; }
" _qcxArchX86_64Probe)

    if (_qcxArchX86_64Probe)
        set(_qcxArchX86_64 ON)
    else()
        set(_qcxArchX86_64 OFF)
    endif()

    set(QCX_ARCH_X86_64 ${_qcxArchX86_64} CACHE INTERNAL
        "True when the target architecture is x86-64 (probed from the compiler)")
endif()

# The program's instruction-set tier and its contraction pin are stated
# together, once, at the first-party boundary near the end of this file - see
# "THE PROGRAM'S INSTRUCTION-SET TIER". The tier flag set itself must not
# reach the vendored tree between this point and that block.
#
# The TIER ITSELF is declared here, and the portable modes state the plain
# x86-64 baseline here, because one fact must beat the vendored boundary: a
# compiler configured for an x86-64-v3 default (Ubuntu 26.04's amd64v3 GCC
# 15.2 on the CI runners) predefines __AVX2__ and emits AVX2 code with no
# flags at all, and a dispatch or baseline image must run on a host without
# AVX2 (the qemu Nehalem leg). Vendored targets are added before the tier
# block, so a statement made there cannot reach them; made here it does, and
# it never forces the AVX2 tier on anything - the avx2 mode takes its flags
# at the later block, first-party units only, as before. integrals/isa_baseline
# states the same fact for the one unit that resets its directory options.
set(QCX_ISA "avx2" CACHE STRING
    "Instruction-set tier of every first-party translation unit: avx2 (the shipped AVX2 + FMA build), baseline (the x86-64 baseline), or dispatch (both tiers in one image, selected at run time)")
set_property(CACHE QCX_ISA PROPERTY STRINGS avx2 baseline dispatch)
if (NOT QCX_ISA MATCHES "^(avx2|baseline|dispatch)$")
    message(FATAL_ERROR "QCX_ISA must be 'avx2', 'baseline' or 'dispatch', got '${QCX_ISA}'")
endif()

if (QCX_ARCH_X86_64 AND NOT MSVC AND NOT QCX_ISA STREQUAL "avx2")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=x86-64> $<$<COMPILE_LANGUAGE:CXX>:-mtune=generic>)
endif()

# MSVC's ASan runtime is a DLL that must sit next to test executables when
# running outside a Developer prompt (plain ctest). Applies only when ASan
# is actually enabled in this build.
function(qcx_apply_asan_runtime target)
    if (QCX_ASAN AND MSVC)
        get_filename_component(_clDir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        set(_asanDll "${_clDir}/clang_rt.asan_dynamic-x86_64.dll")
        if (EXISTS "${_asanDll}")
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${_asanDll}" "$<TARGET_FILE_DIR:${target}>")
        endif()
    endif()
endfunction()

# Debug builds of the heavy numerical test suites run a fast smoke
# subset only (QcxTestFastOnly - the fixture helper IsFastOnlyMode() gates
# the heavy tests with GTEST_SKIP); Release runs the full suite. A
# generator expression because the local preset is multi-config MSBuild
# (CMAKE_BUILD_TYPE is empty there).
#
# THE GATE IS CONFIG-BASED, NOT PLATFORM-BASED. This comment said otherwise
# until 2026-09-16: it read "Linux CI Debug is ~2x Release, not 10-50x like
# MSVC Debug, and stays on the full suite". The Linux leg does NOT stay on
# the full suite - `$<CONFIG:Debug>` is true there too, so EVERY Debug
# configuration takes the subset. The cost asymmetry that sentence recorded
# is real, and it is why the mistake was easy to make; what it was not is a
# mechanism. Making Linux Debug run the full suite is a change to this
# expression, not to this comment.
function(qcx_apply_fast_test_mode target)
    target_compile_definitions(${target} PRIVATE
        $<$<CONFIG:Debug>:QcxTestFastOnly=1>)
endfunction()

# ===========================================================================
# THE LARGE TEST CATEGORY
# ===========================================================================
#
# Long tests are MOVED out of the routine selection, never shortened. They are
# performance/scale tests, not unit tests, so they get their own home, their
# own registration gate, and their own runs.
#
# WHY THIS REPLACED THE PER-TEST CONVENTION. Until 2026-09-18 the only thing
# keeping a long test out of a routine run was a per-test call to
# qcx::testing::IsFastOnlyMode() inside the test body. That is an
# opt-in made in the TEST SOURCE, so a test that forgets the call runs full
# strength and nothing says so: integrals/tests/ri_orbit_test.cpp carried
# zero such calls, and one of its cases turned a 73 s Release test into a
# 47-minute Debug test that dominated a whole leg (measured 2026-09-18).
#
# MEMBERSHIP IS NOW BY TARGET AND BY DIRECTORY, and that is the fail-safe:
# a long test's source lives in <module>/tests/large/ and is compiled into
# qcx-<module>-large-tests, which this option gates. A routine `ctest`
# cannot see a test that was never registered, so forgetting a flag cannot
# pull one back in. The gate defaults OFF, the same shape as
# QCX_REFERENCE_REGENERATION_CHECK.
#
# The `large` label is the single exclusion mechanism. Tests registered from
# a large target carry it structurally; cases that must stay in a normal
# target (a file another change is editing, a file whose long and short
# cases cannot be separated) are named in an explicit per-module manifest
# through qcx_mark_large_cases() below. The routine selection excludes both with
# `ctest -LE large`. The two QFMM chain pins' former `heavy` label folded
# into this one on 2026-09-18: one exclusion mechanism, not two.
#
# RUN IT: configure with -DQCX_ENABLE_LARGE_TESTS=ON, then
#   ctest --test-dir <build> -C Release -L large -j <N>
# CI runs it in the release lane only (.github/workflows/ci-windows-release.yml);
# never Debug, never on the per-push lane.
option(QCX_ENABLE_LARGE_TESTS
    "Register the long-running test targets qcx-<module>-large-tests"
    OFF)

# qcx_add_large_tests(<module> <source>... [LINK <lib>...] [INCLUDES <dir>...]
#                     [DEFINES <def>...] [PCH <header>...])
#
# Creates qcx-<module>-large-tests, or creates NOTHING when the gate is OFF -
# that absence is the fail-safe, so the early return is the load-bearing line
# and comes first.
#
# No qcx_apply_fast_test_mode() here, deliberately: the whole point of the
# category is that it runs full strength. Large tests are excluded from the
# routine selection by the gate and the label, never by skipping themselves.
function(qcx_add_large_tests module)
    if (NOT QCX_ENABLE_LARGE_TESTS OR NOT QCX_BUILD_TESTS OR NOT TARGET gtest)
        return()
    endif()

    cmake_parse_arguments(ARG "" "" "LINK;INCLUDES;DEFINES;PCH" ${ARGN})
    if (NOT ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "qcx_add_large_tests(${module}): no sources given")
    endif()

    add_executable(qcx-${module}-large-tests ${ARG_UNPARSED_ARGUMENTS})
    target_compile_features(qcx-${module}-large-tests PRIVATE cxx_std_23)
    target_link_libraries(qcx-${module}-large-tests PRIVATE
        ${QCX_LINK_${module}} ${ARG_LINK} gtest gtest_main qcx-test-fixtures)

    if (ARG_INCLUDES)
        target_include_directories(qcx-${module}-large-tests PRIVATE ${ARG_INCLUDES})
    endif()
    if (ARG_DEFINES)
        target_compile_definitions(qcx-${module}-large-tests PRIVATE ${ARG_DEFINES})
    endif()

    # PCH is mandatory on every first-party target. <gtest/gtest.h> is
    # the floor; a caller adds its own the same way its normal target does.
    target_precompile_headers(qcx-${module}-large-tests PRIVATE
        <gtest/gtest.h> ${ARG_PCH})

    # The same runtime deployment every sibling test target applies (the
    # MKL runtime DLLs, the ASan DLL); a large test that dies at load would read
    # as a real defect.
    qcx_apply_asan_runtime(qcx-${module}-large-tests)
    qcx_apply_blas_runtime(qcx-${module}-large-tests)

    include(GoogleTest)
    qcx_blas_is_mkl(_qcxLargeMkl)
    if (_qcxLargeMkl)
        gtest_discover_tests(qcx-${module}-large-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS}
            PROPERTIES LABELS large
                       ENVIRONMENT "MKL_THREADING_LAYER=SEQUENTIAL"
                       TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    else()
        gtest_discover_tests(qcx-${module}-large-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS}
            PROPERTIES LABELS large TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    endif()
endfunction()

# qcx_mark_large_cases(<module> <case>...)
#
# Applies LABELS large to cases that stay registered by a NORMAL test target.
# This is the escape hatch for a long test whose source file cannot leave the
# normal target in the change that introduces the category, so it is always
# the second-best answer: prefer moving the source into <module>/tests/large/.
# Every case named here must be reached by the routine `ctest -LE large`.
#
# The label cannot be attached at configure time: gtest_discover_tests
# registers the cases from the built binary, so on a PRE_TEST target the names
# do not exist yet and set_tests_properties is a hard configure error
# ("Can not find test to add properties to to" - measured, CMake 4.4.2, by
# the chain-pin lane). TEST_INCLUDE_FILES is the hook that runs at ctest time,
# after the discovery include, which is when the names exist. APPEND, not set:
# the generator keeps its own gtest include in the same property.
#
# A STALE NAME MUST BE LOUD HERE. It is not enough to hand the names to
# set_tests_properties and let a bad one fall out: measured on this tree
# (CMake 4.4.2, ctest script context, 2026-09-18) set_tests_properties on a
# name NO test registers is a SILENT NO-OP - it neither errors nor warns. So
# the manifest would quietly stop excluding a renamed long test, which is
# precisely the fail-open the owner's ruling forbids, and it is why this
# assertion exists rather than being an optional extra.
#
# HOW THE CHECK IS MADE, because the obvious form does not work: the
# `if (NOT TEST "<name>")` operator was tried first and MISFIRES here - it
# reported every name missing while the tests were in fact registered (proved
# by deleting the assertion and watching set_tests_properties apply the label
# cleanly). What does work is the discovered list the GoogleTest module itself
# writes: each test target's discovery file defines `<target>_TESTS`, the exact
# names it registered (POST_TEST in its <hash>_<config>_tests.cmake, PRE_TEST in
# its discover_tests(TEST_LIST ...) call). Checking membership in that list is
# deterministic and needs no operator.
#
# The target name is the module convention qcx-<module>-tests, so the list
# variable is qcx-<module>-tests_TESTS. If a module ever registers its tests
# under another target name this assertion says so by name rather than
# silently passing on an empty list.
function(qcx_mark_large_cases module)
    if (NOT ARGN)
        return()
    endif()

    set(_qcxTarget "qcx-${module}-tests")
    set(_qcxLargeManifest "${CMAKE_CURRENT_BINARY_DIR}/qcx-large-cases-${module}.cmake")
    set(_qcxLargeBody "# Generated by ${module}/CMakeLists.txt - edit that file, not this one.\n")
    string(APPEND _qcxLargeBody
        "# Included by CTestTestfile.cmake after the gtest discovery include.\n")
    # CMP0057 IS SET BY THIS FILE, and without it the check below is not merely
    # weak - it is UNPARSEABLE. The manifest runs in ctest's SCRIPT context
    # (CTestTestfile.cmake includes it), where cmake_minimum_required() was never
    # called, so the policy is unset: IN_LIST is then not an operator, the
    # `if (NOT <case> IN_LIST <list>)` below fails with "Unknown arguments
    # specified", and ctest exits 8 BEFORE RUNNING A SINGLE TEST. Observed in CI
    # on 2026-09-18 on every ctest leg, under the runners' CMake 3.x. A local
    # CMake 4.x tree neither shows it nor can: 4.x refuses CMP0057 OLD outright
    # ("may not be set to OLD behavior ... NEW behavior is now required"), so
    # IN_LIST is an operator there whatever this file says. The policy cannot be
    # set from the root CMakeLists instead: that file's policies do not carry
    # into the script context this one runs in.
    string(APPEND _qcxLargeBody
        "# CMP0057 is set here because this file runs in ctest's script context,\n"
        "# where cmake_minimum_required() was never called and the policy would\n"
        "# otherwise be unset - with OLD behaviour IN_LIST is not an operator and\n"
        "# the membership check below cannot be parsed at all.\n"
        "cmake_policy(SET CMP0057 NEW)\n")
    string(APPEND _qcxLargeBody "set(_qcxLargeCases\n")
    foreach(_qcxCase IN LISTS ARGN)
        string(APPEND _qcxLargeBody "    \"${_qcxCase}\"\n")
    endforeach()
    string(APPEND _qcxLargeBody ")\n")
    # Guard the guard: an undefined list variable would make every case below
    # read as missing, which is loud but wrong about why. Name the real cause.
    string(APPEND _qcxLargeBody
        "if (NOT DEFINED ${_qcxTarget}_TESTS)\n"
        "    message(FATAL_ERROR\n"
        "        \"qcx: '${_qcxTarget}_TESTS' is not defined, so ${module}'s large-case \"\n"
        "        \"manifest cannot be checked. That list is written by \"\n"
        "        \"gtest_discover_tests for the target '${_qcxTarget}'; if this module's \"\n"
        "        \"test target was renamed, update qcx_mark_large_cases in \"\n"
        "        \"${module}/CMakeLists.txt to match. Until then the large category is \"\n"
        "        \"not being excluded correctly.\")\n"
        "endif()\n")
    string(APPEND _qcxLargeBody
        "foreach (_qcxCase IN LISTS _qcxLargeCases)\n"
        "    if (NOT _qcxCase IN_LIST ${_qcxTarget}_TESTS)\n"
        "        message(FATAL_ERROR\n"
        "            \"qcx: ${module}'s large-case manifest names '\${_qcxCase}', but \"\n"
        "            \"'${_qcxTarget}' registers no such test. TWO CAUSES, most likely \"\n"
        "            \"first: (1) this tree has not been BUILT since the manifest changed - \"\n"
        "            \"gtest discovery runs at build time, so a new TEST_INCLUDE_FILES \"\n"
        "            \"entry is not visible to ctest until 'cmake --build <build dir> \"\n"
        "            \"--target ${_qcxTarget}' has run once; (2) the case was renamed or \"\n"
        "            \"removed - then fix the manifest in ${module}/CMakeLists.txt. Do NOT \"\n"
        "            \"silence this, and do NOT 'fix' it by deleting the name: while it \"\n"
        "            \"stands, the large category is not being excluded correctly and the \"\n"
        "            \"long test it names is back in the routine selection.\")\n"
        "    endif()\n"
        "endforeach()\n"
        "set_tests_properties(\${_qcxLargeCases} PROPERTIES LABELS large TIMEOUT "
        "${QCX_LARGE_TEST_TIMEOUT_SECONDS})\n")
    file(WRITE "${_qcxLargeManifest}" "${_qcxLargeBody}")
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_qcxLargeManifest}")
endfunction()

# The job-object memory caps (process_caps.cpp / the workspace budget) are
# process-global: a test that caps its own process makes every OTHER test
# running beside it fail for a reason that has nothing to do with it. Under
# the `ctest -j` the large category now uses, that is a flake source, and a
# flake reads as a real defect. RUN_SERIAL - not RESOURCE_LOCK - because a
# lock only serializes the cap holders against each other while every other
# test keeps running alongside them.
#
# A helper rather than a bare set_tests_properties for the same reason as
# above: the cases must be named after discovery, and a case given here that
# no longer exists must fail loudly instead of dropping the serialization.
function(qcx_mark_serial_cases module)
    if (NOT ARGN)
        return()
    endif()

    set(_qcxTarget "qcx-${module}-tests")
    set(_qcxSerialManifest "${CMAKE_CURRENT_BINARY_DIR}/qcx-serial-cases-${module}.cmake")
    set(_qcxSerialBody "# Generated by ${module}/CMakeLists.txt - edit that file, not this one.\n")
    # Same CMP0057 reason as qcx_mark_large_cases above: the membership check
    # below reads IN_LIST, and in ctest's script context the policy is unset,
    # so the check cannot be parsed at all.
    string(APPEND _qcxSerialBody
        "# CMP0057 for the IN_LIST check below - see qcx_mark_serial_cases in the\n"
        "# root CMakeLists.txt for why it must be set in this file.\n"
        "cmake_policy(SET CMP0057 NEW)\n")
    string(APPEND _qcxSerialBody "set(_qcxSerialCases\n")
    foreach(_qcxCase IN LISTS ARGN)
        string(APPEND _qcxSerialBody "    \"${_qcxCase}\"\n")
    endforeach()
    string(APPEND _qcxSerialBody ")\n")
    string(APPEND _qcxSerialBody
        "if (NOT DEFINED ${_qcxTarget}_TESTS)\n"
        "    message(FATAL_ERROR\n"
        "        \"qcx: '${_qcxTarget}_TESTS' is not defined, so ${module}'s serial-case \"\n"
        "        \"list cannot be checked - see qcx_mark_serial_cases in the root \"\n"
        "        \"CMakeLists.txt.\")\n"
        "endif()\n")
    string(APPEND _qcxSerialBody
        "foreach (_qcxCase IN LISTS _qcxSerialCases)\n"
        "    if (NOT _qcxCase IN_LIST ${_qcxTarget}_TESTS)\n"
        "        message(FATAL_ERROR\n"
        "            \"qcx: ${module}'s serial-case list names '\${_qcxCase}', which \"\n"
        "            \"'${_qcxTarget}' does not register - a renamed cap test would run \"\n"
        "            \"concurrently with the rest of the suite, which is what RUN_SERIAL \"\n"
        "            \"exists to prevent. Most likely this tree has not been built since \"\n"
        "            \"the list changed (gtest discovery runs at build time); otherwise \"\n"
        "            \"the case was renamed - fix the list in ${module}/CMakeLists.txt.\")\n"
        "    endif()\n"
        "endforeach()\n"
        "set_tests_properties(\${_qcxSerialCases} PROPERTIES RUN_SERIAL TRUE)\n")
    file(WRITE "${_qcxSerialManifest}" "${_qcxSerialBody}")
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_qcxSerialManifest}")
endfunction()

# Deploys the MKL runtime DLLs next to a test executable when the MKL vendor
# is the configured BLAS: MKL loads its runtime (mkl_core, the CPU-dispatch
# libs) dynamically, which vcpkg's app-local deployment does not
# cover. Shared by every test target that links qcx-linalg.
function(qcx_apply_blas_runtime target)
    get_property(_qcxMkl GLOBAL PROPERTY qcxVendorBlasIsMkl)
    get_property(_qcxMklRoot GLOBAL PROPERTY qcxMklRoot)
    if (_qcxMkl AND _qcxMklRoot)
        # Only the runtime set MKL actually loads is deployed (the full glob
        # copied 41 DLLs incl. never-loaded sycl/blacs/scalapack/cdft/tbb
        # variants, ~1 GB per target dir): dumpbin /dependents on every qcx
        # binary shows the single import mkl_sequential.2.dll (linalg configures
        # MKL_THREADING sequential), which imports mkl_core; mkl_core loads
        # exactly one CPU-dispatch lib at runtime (CPUID), so all four must
        # ride along.
        file(GLOB _qcxMklDlls
            "${_qcxMklRoot}/bin/mkl_core*.dll"
            "${_qcxMklRoot}/bin/mkl_sequential*.dll"
            "${_qcxMklRoot}/bin/mkl_def*.dll"
            "${_qcxMklRoot}/bin/mkl_mc3*.dll"
            "${_qcxMklRoot}/bin/mkl_avx2*.dll"
            "${_qcxMklRoot}/bin/mkl_avx512*.dll")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_qcxMklDlls}
                    "$<TARGET_FILE_DIR:${target}>")
    endif()
endfunction()

# Whether the MKL vendor was selected as the BLAS backend (set by linalg
# during vendor selection; consumed by test targets that link it).
function(qcx_blas_is_mkl outVar)
    get_property(_qcxMkl GLOBAL PROPERTY qcxVendorBlasIsMkl)
    set(${outVar} ${_qcxMkl} PARENT_SCOPE)
endfunction()

enable_testing()

# The ctest timeout every discovered test carries (applied at the
# gtest_discover_tests call sites below). ctest's own default is unbounded, so
# a hung or spinning test blocks the rest of the leg until someone kills it by
# hand: the 2026-09-18 Clang Debug leg lost 30 minutes to exactly that
# (RiOrbitExpansionTest.RefusesABasisWithAnOverWideShell, 1828.57 sec,
# "Subprocess killed") and had to be interrupted to release the remaining 813
# tests. A timeout makes the leg continue by itself.
#
# 2400 s is derived from the measured distribution, not picked round. ctest
# reports per-test time, and on the GCC Release limb (2026-09-18) the slowest
# test that PASSES is FourCellAttributionTest.ConvergedEnergiesAttributeThe
# Divergence at 1814.8 s, with the C12 chain pin next at 952.7 s - so the guard
# must sit above 1814.8 s or it turns a green test red. 2400 s clears that tail
# while still bounding both known runaways (the C24 chain pin at 5955.5 s, and
# any unbounded spin).
#
# Re-derive it as the slow tests are trimmed. This is a RUNAWAY GUARD, never a
# performance gate: it must stay above every test the suite is expected to keep.
set(QCX_TEST_TIMEOUT_SECONDS 2400 CACHE STRING
    "Per-test ctest timeout in seconds (a runaway guard, not a performance gate)")

# The gtest discovery timeout. GoogleTest's module defaults DISCOVERY_TIMEOUT
# to 5 seconds per target, and the Debug integrals binary on a loaded Windows
# runner exceeded it on 2026-11-01: the build stopped in the discovery step,
# before any test ran. Discovery only lists the test names, so the value is
# generous rather than a performance statement.
set(QCX_TEST_DISCOVERY_TIMEOUT_SECONDS 60 CACHE STRING
    "Per-target gtest discovery timeout in seconds")

# The large category is excluded from the routine selection and run on its own;
# its cases are the ones whose cost is why the category exists, and the
# measured C24 aligned series (2026-10-25: 1,860-2,485 s for one case) exceeds
# the routine guard. This is the same kind of guard, set above what the
# category is expected to keep, and it is applied only by the manifest that
# marks a case large - no routine test reads it.
set(QCX_LARGE_TEST_TIMEOUT_SECONDS 3600 CACHE STRING
    "Per-test ctest timeout in seconds for the large category (a runaway guard)")

# Third-party libraries: pinned git submodules under third_party/.

# Eigen is header-only - an INTERFACE target exposing the include path.
# SYSTEM like every other vendored lib: clang-tidy must not analyze Eigen's
# internals (its stack-memory-destructor pattern trips the analyzer).
add_library(eigen INTERFACE)
target_include_directories(eigen SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen)

# stdexec is the header-only reference implementation of std::execution (P2300),
# used by the backend's scheduler prototype. SYSTEM so third-party warnings
# stay suppressed in our warning-as-error world.
add_library(stdexec INTERFACE)
target_include_directories(stdexec SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stdexec/include)
if (MSVC)
    # stdexec reads __cplusplus (pinned to 199711L without the first switch)
    # and requires the conforming preprocessor (the second). Scoped to CXX:
    # nvcc chokes when these flags leak into CUDA compilation.
    target_compile_options(stdexec INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
endif()

# Header-only pinned submodules: INTERFACE
# targets with SYSTEM includes so third-party warnings stay suppressed.

add_library(json INTERFACE)
target_include_directories(json SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/json/include)

add_library(tomlplusplus INTERFACE)
target_include_directories(tomlplusplus SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/tomlplusplus/include)

# Spectra is Eigen-native; the linalg seams are its only consumers.
add_library(spectra INTERFACE)
target_include_directories(spectra SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/spectra/include)
target_link_libraries(spectra INTERFACE eigen)

# amgcl runs in its boost-free mode: params become typed structs and
# no Boost headers are pulled into any lane - the CI Windows job stays on
# boost-graph alone (the property_tree-including path is what failed there).
add_library(amgcl INTERFACE)
target_include_directories(amgcl SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/amgcl)
target_compile_definitions(amgcl INTERFACE AMGCL_NO_BOOST)

if (QCX_ENABLE_IO)
    find_package(HDF5 COMPONENTS C REQUIRED)
    add_library(highfive INTERFACE)
    target_include_directories(highfive SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/highfive/include)

    if (TARGET HDF5::HDF5)
        target_link_libraries(highfive INTERFACE HDF5::HDF5)
    else()
        target_include_directories(highfive INTERFACE ${HDF5_INCLUDE_DIRS})
        target_link_libraries(highfive INTERFACE ${HDF5_LIBRARIES})
    endif()
endif()

# THE VENDORED TREES STAY STATIC IN BOTH LINK MODES. scoping BUILD_SHARED_LIBS
# OFF here covers the whole vendored block (the first-party modules do not
# follow it - QCX_MODULE_LIBRARY_TYPE states their type): spdlog's own switch
# ORs the standard variable (SPDLOG_BUILD_SHARED OFF alone is not enough), and
# gtest, Google Benchmark and excgrid all follow it. Their static archives
# still get PIC from the shared-mode block at the top of this file, which is
# what the composed qcx library needs (spdlog through qcx-core, excgrid
# through qcx-grid).
if (QCX_BUILD_SHARED)
    set(BUILD_SHARED_LIBS OFF)
endif()

# spdlog builds as a static library from source.
set(SPDLOG_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/spdlog)

# GoogleTest comes before the modules so their CMakeLists can reference the
# gtest targets. Missing submodule degrades to a warning, not an error.
if (QCX_BUILD_TESTS)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/googletest/CMakeLists.txt")
        # GoogleTest defaults to the static CRT (/MT); match our /MD on MSVC.
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        add_subdirectory(third_party/googletest)
    else()
        message(WARNING "QCX_BUILD_TESTS is ON but third_party/googletest is missing - run: git submodule update --init")
    endif()
endif()

# Google Benchmark is a vendored library, so it joins the trees above rather
# than sitting next to the benchmarks/ targets that consume it.
if (QCX_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/benchmark)
endif()

# excgrid: the standalone grid + XC-kernel + DFT-D3 library. In-tree
# excgrid/ is the dev home until the
# user-go cut; external/excgrid is the pinned gitlink afterwards; the explicit
# binary dir keeps artifacts in place across that flip. excgrid is not a
# module-DAG entry (tools/check_dag.py reads the module CMakeLists only).
# qcx-grid's XC engine links it, so the subproject is added
# here, above the module list.
#
# Tests are forced OFF: excgrid's suite fetches googletest from the network and
# would define gtest/gtest_main a second time next to third_party/googletest.
#
# CUT COMMIT: the in-tree excgrid/ directory must be DELETED in the same commit
# that adds external/excgrid, because the branch order below prefers the in-tree
# path - a leftover directory would silently shadow the pinned gitlink.
set(EXCGRID_BUILD_TESTS OFF CACHE BOOL "" FORCE)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/excgrid/CMakeLists.txt")
    set(EXCGRID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/excgrid")
elseif (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/excgrid/CMakeLists.txt")
    set(EXCGRID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/external/excgrid")
endif()
if (NOT EXCGRID_ROOT)
    # The tree is committed in-repo, so absence means a broken checkout. A
    # warning would only defer the failure to qcx-grid's link line, where CMake
    # reports a missing target instead of the fix.
    message(FATAL_ERROR
        "excgrid tree missing: neither excgrid/ nor external/excgrid/ has a "
        "CMakeLists.txt, and qcx-grid links excgrid::grid and excgrid::xc. Restore "
        "the in-tree tree or run: git submodule update --init external/excgrid")
endif()
# excgrid >= 0.20 declares its own BUILD_SHARED_LIBS option and carries its
# install rules. The vendored trees stay static in both link modes: the normal
# variable set here wins over the subproject's option (CMP0077). EXCLUDE_FROM_ALL
# keeps the umbrella-only targets (the xc-device stub) out of the qcx build and
# stops excgrid's install rules from attaching to qcx, which has none.
#
# excgrid is compiled optimized in Debug too. Its templated point evaluators are
# roughly 28 times slower unoptimized in an MSVC Debug build than the generated
# scalar kernels excgrid 1.0.0 replaced (measured SVWN: 86 us per point at /Od
# against 3.1 us for the 0.36 kernel; Release is faster than 0.36 at 0.72 us).
# Left at /Od the XC-heavy Debug tests take two to three times longer and the
# long cation Hessian test passes its 2400 s ctest timeout. The Debug runtime,
# debug information and assertions stay; only the optimization and the
# incompatible /RTC1 flag are changed, and only for the vendored subdirectory.
# GCC and Clang carry their own -ffp-contract=off target option from excgrid.
set(_qcx_saved_cxx_debug_flags "${CMAKE_CXX_FLAGS_DEBUG}")
if (MSVC)
    string(REGEX REPLACE "/Ob0|/Od|/RTC1" "" _qcx_excgrid_debug_flags
                         "${CMAKE_CXX_FLAGS_DEBUG}")
    set(CMAKE_CXX_FLAGS_DEBUG "${_qcx_excgrid_debug_flags} /O2")
else()
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O2")
endif()
set(BUILD_SHARED_LIBS OFF)
add_subdirectory(${EXCGRID_ROOT} external/excgrid EXCLUDE_FROM_ALL)
set(CMAKE_CXX_FLAGS_DEBUG "${_qcx_saved_cxx_debug_flags}")

# boys: the Boys function. Headers only (boys::boys); a dispatch build also
# needs boys::compiled, which carries every instruction set and chooses at run
# time. Its tests, examples and option probe are built from its own checkout.
#
# QCX_BOYS_DEFAULTS names the file of default options that the library's option
# probe wrote for this program. Empty takes the library's own defaults. The
# options change the speed, never the guaranteed accuracy.
set(QCX_BOYS_DEFAULTS "" CACHE FILEPATH
    "The file of default Boys options that the option probe wrote; empty: the library's own")
if (NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/boys/CMakeLists.txt")
    message(FATAL_ERROR
        "boys tree missing: external/boys/ has no CMakeLists.txt. "
        "Run: git submodule update --init external/boys")
endif()
if (QCX_ISA STREQUAL "dispatch")
    set(BOYS_BUILD_COMPILED ON CACHE BOOL "" FORCE)
else()
    set(BOYS_BUILD_COMPILED OFF CACHE BOOL "" FORCE)
endif()
set(BOYS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BOYS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BOYS_BUILD_PROBE OFF CACHE BOOL "" FORCE)
set(BOYS_BUILD_CUDA OFF CACHE BOOL "" FORCE)
set(BOYS_OWN_DEFAULTS "${QCX_BOYS_DEFAULTS}" CACHE FILEPATH "" FORCE)
add_subdirectory(external/boys EXCLUDE_FROM_ALL)

# THE VENDORED TREES END HERE: every add_subdirectory() below this line is
# first-party.

# BUILD_SHARED_LIBS stays OFF below this line: the first-party module targets
# state their type themselves (STATIC or OBJECT, QCX_MODULE_LIBRARY_TYPE), and
# the shared mode is the one explicitly SHARED composed target added after the
# last module.

# First-party warning level (2026-09-17). Every qcx target - the modules, their
# tests, the driver and the benchmarks - compiles at /W4. This is a MEASUREMENT
# INSTRUMENT, not a gate: there is deliberately no /WX, so a first-party warning
# can never fail a build.
#
# The option goes on the DIRECTORY, once, here, so every subdirectory added
# below inherits it - including a module appended to the module list later. A
# first-party target therefore cannot silently miss it. The other candidate
# shape, a per-target helper, can: it reaches only the targets whose CMakeLists
# remember to call it.
#
# Vendored trees never inherit it: they are all added above - the header-only
# interface targets at the top of this file, spdlog, googletest, plus Google
# Benchmark and excgrid, which moved up here on 2026-09-17. Those last two used
# to sit below the module list, where the level was first cancelled with a /W3
# around their add_subdirectory(). That cancel was measured and rejected: it
# does not stay local. Re-appending /W4 is deduplicated, so /W3 stayed last and
# every first-party target AFTER the call silently dropped to /W3, and the /W3
# itself overrode the level a vendored tree sets on its own targets (excgrid's
# own /W4 PRIVATE came back Level3). Ordering has nothing to cancel.
if (MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

# ===========================================================================
# THE PROGRAM'S INSTRUCTION-SET TIER: AVX2 + FMA, THE BASELINE, OR BOTH AT ONCE
# ===========================================================================
#
# QCX_ISA selects the flag set every first-party translation unit is compiled
# at. `avx2` is the default and the shipped configuration: the AVX2 + FMA tier.
# `baseline` is the x86-64 baseline, for a machine
# that has no AVX2 and for checking that the portable paths still build.
# `dispatch` carries BOTH tiers in one image and selects one at run time: every
# first-party unit is compiled at the baseline and the vector bodies live in
# the AVX2 tier directories, compiled at AVX2 (integrals/isa_avx2/).
#
# In a dispatch build the Boys function comes from boys::compiled, which chooses
# its instructions at run time by itself. In the other two it is compiled into
# the kernels at their own tier. A unit at another tier is safe there: the
# library's functions carry their instruction set in their names.
#
# The tier is stated on the directory, once, after the vendored trees and
# before every first-party subdirectory, so every module, class object, test,
# benchmark and the driver inherits it, and a target added later cannot miss
# it. In a dispatch build this statement is the baseline every client unit is
# compiled at; the tree's only AVX2 flag set is then the tier directory's
# (integrals/isa_avx2/), which resets the inherited options and restates the
# warning set and the contraction pin itself. The per-file SIMD translation
# units state no tier of their own: their CMake guards read QCX_ISA too, and
# their sources read the tier the flags produced (QcxIsaAvx2Fma,
# qcx/backend/cpu_features.hpp), so a baseline configure carries no
# /arch:AVX2 and no -mavx2/-mfma/-mf16c anywhere in the first-party tree, and
# a dispatch configure carries them in the tier directory and nowhere else
# (tools/check_isa_flags.py holds that to the compile database).
#
# The contraction pin is not separable from the tier. On GCC and Clang -mfma
# is also a licence to fuse a bare `a * b + c` into one rounding, which the
# x86-64 baseline does not give them; both tiers promise the two-rounding
# arithmetic, so that they return the same bits. So the pin goes
# program-wide, and the SIMD units' bit-identity with their scalar twins
# (simd_micro_gemm_test.cpp's memcmp) depends on it. MSVC never contracts under
# its default /fp:precise, which this tree never overrides with /fp:fast, so
# the baseline adds nothing there.
#
# The CUDA host pass takes the same tier: nvcc hands -Xcompiler flags to the
# host compiler. A dispatch build refuses CUDA below, rather than carry a
# device lane at a tier of its own. (QCX_ISA itself is declared
# near the top, before the vendored tree, for the reason stated there.)

# The dispatch axis is the host's, not the device's: the CUDA lane is compiled
# by nvcc, which does not take the host's flag set, so in a dispatch image it
# would be a client at a tier of its own. A refusal with the reason, never a silent fallback.
if (QCX_ISA STREQUAL "dispatch" AND QCX_ENABLE_CUDA)
    message(FATAL_ERROR
        "QCX_ISA=dispatch and QCX_ENABLE_CUDA=ON cannot be combined: the dispatch "
        "image carries the host's tiers once and selects one for the program, while "
        "nvcc compiles the CUDA lane at its own flag set, outside that axis. Set "
        "QCX_ENABLE_CUDA=OFF, or QCX_ISA=avx2/baseline.")
endif()

# A dispatch build carries the AVX2 tier beside the baseline one, and the AVX2
# flag set does not exist on a non-x86-64 target: both tier units would compile
# at the baseline and define the same token namespace twice. Refuse the
# combination rather than build a duplicate-definition image that is not the
# portable promise.
if (QCX_ISA STREQUAL "dispatch" AND NOT QCX_ARCH_X86_64)
    message(FATAL_ERROR
        "QCX_ISA=dispatch carries the AVX2 + FMA tier beside the baseline one and "
        "this target is not x86-64: there is no AVX2 flag set to compile the second "
        "tier with, so the two tier units would define the same entries. Set "
        "QCX_ISA=baseline on this target.")
endif()

if (QCX_ARCH_X86_64 AND QCX_ISA STREQUAL "avx2")
    if (MSVC)
        # /arch:AVX2 enables the AVX2, FMA and F16C instruction sets.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>)
    else()
        # GCC does not imply F16C via -mavx2.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mavx2> $<$<COMPILE_LANGUAGE:CXX>:-mfma>)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mf16c> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
        add_compile_options(
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>)
    endif()
elseif (QCX_ARCH_X86_64)
    # The x86-64 baseline, and with it the dispatch build's client side: no
    # tier flags at all. GCC and Clang still need the contraction pin, because
    # the source arithmetic is the two-rounding one at either tier; MSVC's
    # /fp:precise default already gives it, and nothing is added. nvcc's host
    # pass gets the same pin and the stated baseline target (the C++ side of
    # both is stated near the top, before the vendored tree, with the reason).
    if (NOT MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
        add_compile_options(
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off,-march=x86-64,-mtune=generic>)
    endif()
else()
    # No AVX2 tier exists here. FMA is baseline on arm64, so the compiler is
    # free to fuse a bare product-plus-add there; the pin keeps the same source
    # computing the two-rounding arithmetic it computes on x86-64.
    if (NOT MSVC)
        add_compile_options(-ffp-contract=off)
    endif()
endif()

# WHETHER THE IMAGE CARRIES THE AVX2 BODY, which is the question a runtime
# gate asks ("may this entry be entered in this build?"), as opposed to
# QcxIsaAvx2Fma, which is the flags of the one translation unit asking. They
# differ in exactly one configuration and that is the point of the axis: a
# dispatch build's client units are baseline (QcxIsaAvx2Fma == 0) while the
# image still carries the vector bodies, so a gate written on the unit's own
# flags would never enter them. 1 at QCX_ISA=avx2 and in a dispatch build, 0 at
# the baseline and on every other architecture. Program-wide because both
# sides of a gate must answer alike, and because a header a consumer compiles
# cannot derive it from its own flags.
if (QCX_ARCH_X86_64 AND NOT QCX_ISA STREQUAL "baseline")
    add_compile_definitions(QcxIsaCarriesAvx2=1)
else()
    add_compile_definitions(QcxIsaCarriesAvx2=0)
endif()

# WHETHER THE IMAGE DISPATCHES AT RUN TIME (QCX_ISA=dispatch): the one
# configuration whose selected tier is a property of the host rather than of
# the flags. The record's `build` block reads this and QcxIsaCarriesAvx2 to
# state what the image carries and which tier it selected, which
# is what makes the cross-tier claim checkable from a run's own record.
if (QCX_ARCH_X86_64 AND QCX_ISA STREQUAL "dispatch")
    add_compile_definitions(QcxIsaDispatch=1)
else()
    add_compile_definitions(QcxIsaDispatch=0)
endif()

# ===========================================================================
# THE FIRST-PARTY LINK NAMES
# ===========================================================================
#
# QCX_LINK_<module> is the target a first-party executable links for that
# module: the module's own static archive in the shipped configuration, the
# composed qcx library in the shared one. The module CMakeLists name it in
# their test link lines, so the static lines stay exactly what they were and
# the shared build is the same source with the variable's value changed. The
# composed target itself is added after the last module below; CMake resolves
# a target name at generate time, so these earlier references are not errors.
set(QCX_FIRST_PARTY_MODULES
    core backend memory linalg tensorstore molecule symmetry basisset grid dispersion
    integrals scf response storage io properties driver)
foreach(_qcxModule IN LISTS QCX_FIRST_PARTY_MODULES)
    if (QCX_BUILD_SHARED)
        set(QCX_LINK_${_qcxModule} qcx)
    else()
        set(QCX_LINK_${_qcxModule} qcx-${_qcxModule})
    endif()
endforeach()

# qcx_link_or_modules(<target>...)
#
# Shared mode only: rewrite each executable's link line so a first-party
# qcx-<module> archive name becomes the composed qcx library. The module tests
# and the driver name QCX_LINK_<module> directly; this exists for the
# benchmarks, whose long link lines are otherwise unchanged. It is a no-op in
# the static configuration - the static link lines are exactly as written.
function(qcx_link_or_modules)
    if (NOT QCX_BUILD_SHARED)
        return()
    endif()

    foreach(_target IN LISTS ARGN)
        get_target_property(_libs ${_target} LINK_LIBRARIES)
        if (NOT _libs)
            continue()
        endif()

        set(_rewritten)
        foreach(_entry IN LISTS _libs)
            set(_mapped "${_entry}")
            foreach(_module IN LISTS QCX_FIRST_PARTY_MODULES)
                if (_entry STREQUAL "qcx-${_module}")
                    set(_mapped "qcx")
                endif()
            endforeach()
            list(APPEND _rewritten "${_mapped}")
        endforeach()
        set_property(TARGET ${_target} PROPERTY LINK_LIBRARIES "${_rewritten}")
    endforeach()
endfunction()

add_subdirectory(core)
add_subdirectory(backend)
add_subdirectory(memory)
add_subdirectory(linalg)
add_subdirectory(tensorstore)
add_subdirectory(molecule)
add_subdirectory(symmetry)
add_subdirectory(basisset)

add_subdirectory(grid)
add_subdirectory(dispersion)
add_subdirectory(integrals)
add_subdirectory(scf)
add_subdirectory(response)
if (QCX_ENABLE_IO)
    add_subdirectory(storage)
endif()
add_subdirectory(io)
# Kept in `tools/check_dag.py` ORDER (io -> properties -> driver). CMake resolves
# a target named before the directory that defines it is added - it reads target
# names at generate time and orders the build from the target graph, so this list
# cannot break the build either way - but a sequence that disagrees with ORDER
# still reads as a claim about the DAG, and the claim would be false.
add_subdirectory(properties)
add_subdirectory(driver)

# ===========================================================================
# THE COMPOSED SHARED LIBRARY (QCX_BUILD_SHARED)
# ===========================================================================
#
# The modules are OBJECT libraries in this mode, and qcx is built from their
# objects: the image has no source of its own. OBJECT composition, not
# whole-archive linking, is what lets the export list see the API: the .def is
# built from the target's OWN object files, and archive members pulled in by
# /WHOLEARCHIVE are not object files of the target (measured 2026-11-02: the
# whole-archive composition produced qcx.dll with ZERO exports and every
# consumer failed LNK2019). An object library's objects become the shared
# target's objects, so they are what the export scan reads. On MSVC the scan
# writes a filtered list rather than CMake's auto-export - see the block at
# the end of this section.
#
# Usage requirements are propagated explicitly because the modules reach qcx
# as objects, not as linked libraries: their public include directories,
# public compile definitions (QcxHasVendorBlas, QcxHasStorage,
# QcxIntegralsLMax, ...), and the external dependencies their public
# interfaces name (Eigen, spdlog, Boost, OpenMP, BLAS, excgrid). External
# dependencies the modules link PRIVATE (spectra, amgcl, tomlplusplus, json,
# highfive/HDF5, the CUDA lanes) are the image's PRIVATE links: the objects
# need their symbols at link time, and a consumer of qcx does not name them.
# Entries that are themselves composed modules are dropped - those objects are
# already inside qcx; $<LINK_ONLY:...> interface entries are the PRIVATE links
# just described and are carried through LINK_LIBRARIES instead.
#
# MSVC auto-export and PCH cannot share a target: the generated .def receives
# the scrambled PCH bookkeeping symbol as a bare `__` entry and the link dies
# with LNK2001/LNK1120 (measured in the same scratch). The targets whose
# objects enter the image therefore compile without a PCH in this
# configuration. ELF keeps its PCH: the ELF link needs no export list.
#
# The per-class MD engines are OBJECT libraries nested in qcx-integrals
# through target_sources(), and $<TARGET_OBJECTS:qcx-integrals> does not
# recurse into them (measured on CMake 4.4). integrals/CMakeLists.txt
# registers them in QCX_SHARED_UNSCANNED_OBJECT_LIBRARIES: they are added here
# beside the module objects and take the same no-PCH rule on MSVC, but the
# export scan skips them. The nested libraries whose entries cross the image -
# the Fock contraction's two bodies and the AVX2 backend lane - register in
# QCX_SHARED_NESTED_OBJECT_LIBRARIES and are scanned, because a consumer links
# those entries from the import library.
#
# The CUDA lanes are NOT composed: their libraries stay STATIC and link the
# CPU modules as objects, which is no longer a valid object dependency now
# that the modules are OBJECT libraries. Shared + CUDA is therefore
# unverified; composing the CUDA lanes too (or a generated .def) is the route
# if that combination is wanted.
if (QCX_BUILD_SHARED)
    set(_qcxComposedModules
        qcx-core qcx-backend qcx-memory qcx-linalg qcx-tensorstore qcx-molecule
        qcx-symmetry qcx-basisset qcx-grid qcx-dispersion qcx-integrals
        qcx-scf qcx-response)
    if (TARGET qcx-storage)
        list(APPEND _qcxComposedModules qcx-storage)
    endif()
    list(APPEND _qcxComposedModules qcx-io qcx-properties qcx-driver)

    get_property(_qcxNestedObjectLibraries GLOBAL
        PROPERTY QCX_SHARED_NESTED_OBJECT_LIBRARIES)
    get_property(_qcxUnscannedObjectLibraries GLOBAL
        PROPERTY QCX_SHARED_UNSCANNED_OBJECT_LIBRARIES)

    add_library(qcx SHARED)
    foreach(_module IN LISTS _qcxComposedModules)
        target_sources(qcx PRIVATE "$<TARGET_OBJECTS:${_module}>")
    endforeach()

    # The ELF export rule (seam S14): see tools/qcx_exports.map and the
    # visibility note at the top of this file. GNU ld, gold, lld and mold read
    # a version script; Apple's ld64 does not, and is not a CI shared leg.
    if (NOT MSVC AND NOT APPLE)
        # The configure probe: a linker that ignored or rejected the script
        # would ship the default surface (every vendored instantiation exported) without
        # a word, so a linker that cannot take it refuses the configuration.
        include(CheckLinkerFlag)
        check_linker_flag(CXX
            "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/tools/qcx_exports.map"
            QCX_LINKER_TAKES_VERSION_SCRIPT)
        if (NOT QCX_LINKER_TAKES_VERSION_SCRIPT)
            message(FATAL_ERROR
                "QCX_BUILD_SHARED: the linker does not accept "
                "--version-script=tools/qcx_exports.map, so the composed library's "
                "export rule (seam S14) cannot be applied. Use GNU ld, gold, lld or mold.")
        endif()
        target_link_options(qcx PRIVATE
            "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/tools/qcx_exports.map")
        set_property(TARGET qcx APPEND PROPERTY
            LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/qcx_exports.map")
    endif()
    foreach(_objectLibrary IN LISTS _qcxNestedObjectLibraries)
        target_sources(qcx PRIVATE "$<TARGET_OBJECTS:${_objectLibrary}>")
    endforeach()
    foreach(_objectLibrary IN LISTS _qcxUnscannedObjectLibraries)
        target_sources(qcx PRIVATE "$<TARGET_OBJECTS:${_objectLibrary}>")
    endforeach()

    # Consumers compile the public headers with the imported state
    # declarations: a header-inline variable is one copy per image under
    # MSVC, so an executable's copy would never see the library's. The
    # image's own objects do not receive the definition and define the state.
    if (MSVC)
        target_compile_definitions(qcx INTERFACE QCX_SHARED_CONSUMER=1)
    endif()

    if (MSVC)
        foreach(_module IN LISTS _qcxComposedModules)
            set_target_properties(${_module}
                PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
        endforeach()
        foreach(_objectLibrary IN LISTS _qcxNestedObjectLibraries)
            set_target_properties(${_objectLibrary}
                PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
        endforeach()
    endif()

    set(_qcxPublicDeps "")
    set(_qcxPrivateDeps "")
    foreach(_module IN LISTS _qcxComposedModules)
        get_target_property(_incs ${_module} INTERFACE_INCLUDE_DIRECTORIES)
        if (_incs)
            target_include_directories(qcx INTERFACE ${_incs})
        endif()

        get_target_property(_defs ${_module} INTERFACE_COMPILE_DEFINITIONS)
        if (_defs)
            target_compile_definitions(qcx INTERFACE ${_defs})
        endif()

        get_target_property(_ifaceDeps ${_module} INTERFACE_LINK_LIBRARIES)
        if (_ifaceDeps)
            foreach(_dep IN LISTS _ifaceDeps)
                if (_dep MATCHES "^[$]<LINK_ONLY:")
                    continue()
                endif()
                if (_dep IN_LIST _qcxComposedModules)
                    continue()
                endif()
                list(APPEND _qcxPublicDeps "${_dep}")
            endforeach()
        endif()

        get_target_property(_linkDeps ${_module} LINK_LIBRARIES)
        if (_linkDeps)
            foreach(_dep IN LISTS _linkDeps)
                if (_dep IN_LIST _qcxComposedModules)
                    continue()
                endif()
                list(APPEND _qcxPrivateDeps "${_dep}")
            endforeach()
        endif()
    endforeach()

    # highfive is qcx-storage's PRIVATE HDF5 seam, so it reaches the module's
    # interface only as a $<LINK_ONLY:...> entry and is not carried by the
    # public copy above. The tests and the driver reach HDF5-backed headers
    # through qcx, so the seam propagates explicitly when the module is built.
    # It joins the public list before the private/external split, so it is not
    # also linked PRIVATE.
    if (QCX_ENABLE_IO)
        list(APPEND _qcxPublicDeps highfive)
    endif()

    if (_qcxPublicDeps)
        list(REMOVE_DUPLICATES _qcxPublicDeps)
        target_link_libraries(qcx PUBLIC ${_qcxPublicDeps})
    endif()
    if (_qcxPrivateDeps)
        list(REMOVE_DUPLICATES _qcxPrivateDeps)
        set(_qcxPrivateOnly "")
        foreach(_dep IN LISTS _qcxPrivateDeps)
            if (NOT "${_dep}" IN_LIST _qcxPublicDeps)
                list(APPEND _qcxPrivateOnly "${_dep}")
            endif()
        endforeach()
        if (_qcxPrivateOnly)
            target_link_libraries(qcx PRIVATE ${_qcxPrivateOnly})
        endif()
    endif()

    # The MKL runtime and the ASan runtime deploy next to this target's file
    # directory - the same bin/<config> every shared-mode executable lives in,
    # so one deployment covers every consumer, including the qcx-core tests
    # that call no BLAS routine themselves but load qcx, whose import table
    # names MKL.
    qcx_apply_blas_runtime(qcx)
    qcx_apply_asan_runtime(qcx)

    if (MSVC)
        # The export list is GENERATED from the image's own objects, filtered
        # to the first-party qcx:: symbols. CMake's auto-export was measured on
        # this tree (2026-11-03): 68,096 names, 36,453 of them vendored Eigen
        # inline-template instantiations, and the link died with LNK1189 (the
        # import library's 65,535-member limit). A consumer compiles the
        # vendored instantiations from the headers, so they are not API; the
        # qcx:: set is. tools/gen_qcx_def.cmake parses `link -dump -symbols`
        # over the object list, and the list is regenerated on every build, so
        # it cannot drift from the code.
        set_target_properties(qcx PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS OFF)

        # The scan covers the module objects and the scanned nested libraries.
        # The nested per-class MD objects stay out: they are template
        # instantiations of internal helpers, nothing a consumer links against
        # is defined only there, and scanning them tripled the scan time
        # (three minutes against one) for 1,183 more internal names. The
        # scanned nested libraries are the ones whose entries a consumer links
        # from the import library - the Fock contraction's two bodies and the
        # AVX2 backend lane.
        set(_qcxObjectList "")
        set(_qcxExportObjectDeps "")
        foreach(_module IN LISTS _qcxComposedModules)
            string(APPEND _qcxObjectList
                "$<JOIN:$<TARGET_OBJECTS:${_module}>,
>
")
            list(APPEND _qcxExportObjectDeps "$<TARGET_OBJECTS:${_module}>")
        endforeach()
        foreach(_objectLibrary IN LISTS _qcxNestedObjectLibraries)
            string(APPEND _qcxObjectList
                "$<JOIN:$<TARGET_OBJECTS:${_objectLibrary}>,
>
")
            list(APPEND _qcxExportObjectDeps "$<TARGET_OBJECTS:${_objectLibrary}>")
        endforeach()

        # The object paths carry the configuration, so the list, the .def and
        # the /DEF argument are per configuration.
        file(GENERATE
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qcx_objects_$<CONFIG>.txt"
            CONTENT "${_qcxObjectList}")

        # The .def is regenerated only when an object it scans changes, so an
        # up-to-date relink does not pay the scan.
        set(_qcxExportDef "${CMAKE_CURRENT_BINARY_DIR}/qcx_exports_$<CONFIG>.def")
        add_custom_command(
            OUTPUT "${_qcxExportDef}"
            COMMAND ${CMAKE_COMMAND}
                -DQCX_LINKER=${CMAKE_LINKER}
                -DQCX_OBJECT_LIST=${CMAKE_CURRENT_BINARY_DIR}/qcx_objects_$<CONFIG>.txt
                -DQCX_DEF_OUT=${_qcxExportDef}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_qcx_def.cmake"
            DEPENDS
                ${_qcxExportObjectDeps}
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_qcx_def.cmake"
            COMMENT "Generating the composed library's export list"
            VERBATIM)
        add_custom_target(qcx_exports DEPENDS "${_qcxExportDef}")
        # The object-file dependencies above order the scan on Makefile and
        # Ninja, where a file dependency is a build-graph edge. The Visual
        # Studio generator records them as AdditionalInputs of the custom build
        # rule, which drives up-to-date checks and not project ordering, so a
        # parallel build could scan before the module objects existed (link
        # LNK1181 on the first object; measured 2026-11-07 in the shared arm).
        # The module targets as target-level dependencies give the generator
        # the project references that order the scan after them.
        add_dependencies(qcx_exports ${_qcxComposedModules})
        add_dependencies(qcx qcx_exports)
        target_link_options(qcx PRIVATE
            "/DEF:${CMAKE_CURRENT_BINARY_DIR}/qcx_exports_$<CONFIG>.def")
    endif()
endif()

# tests/ also hosts the shared test fixtures; benchmarks consume those, so
# the directory is added when either consumer exists.
if ((QCX_BUILD_TESTS OR QCX_BUILD_BENCHMARKS) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/googletest/CMakeLists.txt")
    add_subdirectory(tests)
endif()

# Benchmarks: the first-party targets only. Google Benchmark itself is a
# vendored library and is added with the other third-party trees above, gated
# by the same option (ON in the windows-msvc preset, never in CI).
if (QCX_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# API documentation - optional: Doxygen must be on PATH (C:\Tools on this
# machine; CI installs it via apt). Build with
# `cmake --build build/windows-msvc --target qcx-docs`; output lands in
# build/doxygen/html. A plain custom target runs the checked-in Doxyfile
# directly - doxygen_add_docs would generate its own config and drop the
# Doxyfile settings (EXTRACT_ALL, README mainpage, treeview, ...).
# Doxygen 1.18.0 lives at C:\Tools (portable zip); background shells may
# lack it on PATH, so hint the finder explicitly.
if (WIN32)
    list(APPEND CMAKE_PROGRAM_PATH "C:/Tools")
endif()
find_package(Doxygen QUIET)
if (DOXYGEN_FOUND)
    add_custom_target(qcx-docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generate qcx API documentation (HTML)")
endif()
