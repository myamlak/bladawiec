# Instantiation ceiling for the per-class MD integral engines.
# The library supports shells up to l = 6 - that is the capability boundary, and
# the 154-class matrix at 6 is the shipped default and the only configuration CI
# builds. A lower value builds a reduced matrix for local compile-time
# experiments; it is not a narrower product contract.
set(QCX_INTEGRALS_LMAX "6" CACHE STRING
    "Max shell l instantiated by the MD 2e/3c engines (0..6; 6 is shipped and what CI builds)")
if (NOT QCX_INTEGRALS_LMAX MATCHES "^[0-6]$")
    message(FATAL_ERROR "QCX_INTEGRALS_LMAX must be an integer in 0..6, got '${QCX_INTEGRALS_LMAX}'")
endif()

set(QCX_INTEGRALS_CUDA_LMAX "" CACHE STRING
    "CUDA instantiation max l (empty = QCX_INTEGRALS_LMAX)")
set(QCX_INTEGRALS_CHUNKED_VRR OFF CACHE BOOL
    "Runtime-loop VRR fallback for classes L >= 8 (MSVC codegen gate)")
set(QCX_INTEGRALS_F32 ON CACHE BOOL
    "Instantiate the certified fp32 pipeline alongside fp64 (doubles the class matrix - the certified-lane gate measures both)")
set(QCX_REFERENCE_REGENERATION_CHECK OFF CACHE BOOL
    "Register the table/CSV byte-identity regeneration ctests (local-only, never in CI - the 2026-08-18 user decision; mpmath, minutes per run)")
# The Boys function comes from external/boys: headers only, compiled into the
# kernels at this build's instruction set. In a dispatch build the kernels are
# compiled for the x86-64 baseline, so the calls go to boys::compiled, which
# carries every instruction set and chooses at run time (src/internal/md_boys.hpp).
# The root CMakeLists adds the library.
set(_qcxBoysLibrary boys::boys)
if (QCX_ISA STREQUAL "dispatch")
    set(_qcxBoysLibrary boys::compiled)
endif()

add_library(qcx-integrals ${QCX_MODULE_LIBRARY_TYPE}
  src/one_electron.cpp
  src/one_electron_gradient.cpp
  src/point_charges.cpp
  src/two_electron.cpp
  src/two_electron_kernel.cpp
  src/eri_batch.cpp
  src/eri_cache.cpp
  src/eri_dense.cpp
  src/eri_gradient.cpp
  src/fock_build.cpp
  src/fock_contract_simd.cpp
  src/lean_fock_build.cpp
  src/incremental_fock.cpp
  src/plan_counts.cpp
  src/precision_policy.cpp
  src/ri_engine.cpp
  src/ri_engine_chunk.cpp
  src/ri_occ_k.cpp
  src/ri_full_fock.cpp
  src/ri_gradient.cpp
  src/ri_exchange_gradient.cpp
  src/screening.cpp
  src/shell_pairs.cpp
  src/symmetry_reduction.cpp
  src/internal/md_batch.cpp
  src/internal/md_bra_simd.cpp
  src/internal/qfmm_geometry.cpp
  src/internal/qfmm_tree.cpp
  src/internal/qfmm_multipole.cpp
  src/qfmm_fock_build.cpp
  src/qfmm_hf_build.cpp
  src/snk_exchange.cpp
  src/snk_grid.cpp
)
target_include_directories(qcx-integrals PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(qcx-integrals PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(qcx-integrals PUBLIC cxx_std_23)
# The public headers expose Molecule/BasisSet/Tensor/Result types, so the
# consumers need those include paths too; Eigen stays implementation-only
# (internal/shells_flat.hpp). The linalg batched seam and the CPU
# backend are implementation-only consumers (DAG-legal: both precede
# integrals). The Boys library is PUBLIC because tests and benchmarks compile
# the internal kernel headers.
target_link_libraries(qcx-integrals
  PUBLIC qcx-core qcx-molecule qcx-basisset qcx-memory ${_qcxBoysLibrary}
  PRIVATE eigen qcx-linalg qcx-backend qcx-grid qcx-symmetry)
# The engine caps consumed by the public limits.hpp and the internal
# dispatch table (QcxIntegralsF32=0 is defined too so #if guards are
# uniform).
target_compile_definitions(qcx-integrals PUBLIC
    QcxIntegralsLMax=${QCX_INTEGRALS_LMAX}
    QcxIntegralsF32=$<BOOL:${QCX_INTEGRALS_F32}>)

if (QCX_INTEGRALS_CHUNKED_VRR)
    target_compile_definitions(qcx-integrals PUBLIC QcxIntegralsChunkedVrr=1)
endif()

# The entry points of this unit stay runtime-gated; the PCH skip remains because
# of its own SIMD-heavy headers. On a target that is not x86-64 it routes them
# to the portable kernels.
if (QCX_ARCH_X86_64)
    set_source_files_properties(src/internal/md_bra_simd.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
endif()

# The Fock-contraction kernel's two tier copies live in directories of their
# own. The kernel body is ONE template (internal/fock_contract_kernel.hpp) and
# each tier is its own out-of-line unit: the baseline body in isa_baseline/
# fock_contract_scalar.cpp, compiled in every build, which the dispatcher takes
# when FockAvx2Available() is false or the caller pinned the scalar contract;
# and the AVX2 body in isa_avx2/fock_contract_avx2.cpp, compiled wherever the
# image carries the vector tier. This unit (src/fock_contract_simd.cpp) is the
# dispatcher: it defines the vector entry as the scalar body only when the
# image does NOT carry one (QCX_ISA=baseline), so the two Fock builders link
# without a conditional at their call sites.
#
# The header states "both copies must deliver bit-identical output". The
# program-wide contraction pin in the root CMakeLists is what holds that: on
# GCC and Clang -mfma is a licence to fuse a bare `a * b + c`, and measured at
# the CI Debug geometry, 10 vfmadd213sd in this unit against 0 in
# lean_fock_build.cpp and fock_build.cpp broke
# LeanDirectFockBuilderTest.SerialPathPinsItsOwnBytesAcrossCallsAndBuilders on
# the clang leg (5 of the 49 H2O/STO-3G elements, max 4.44e-16) before the pin
# was added. MSVC never contracts under its default /fp:precise - measured 0
# fused in this tree's own Avx2 objects, Debug and Release, with /fp:fast at
# /O2 as the 2-fused positive control. The isa_avx2 directory restates the pin
# after its own vector flags for the same reason; a dispatch build's baseline
# side inherits it from the root's baseline branch.
if (QCX_ARCH_X86_64)
    set_source_files_properties(src/fock_contract_simd.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
else()
    # Same as the micro-GEMM block above: no target feature exists here, and
    # this unit's copy is entered only after FockAvx2Available(), which reads
    # the x86-64-only CPU feature probe and is false on this target.
    message(STATUS "qcx-integrals: non-x86-64 target - the Fock contraction AVX2 copy is excluded")
endif()

# The baseline copy's tier. It is compiled in isa_baseline/, a directory of
# its own, because it must not inherit this build's tier: a host whose
# processor has no AVX2 has to run the fallback the dispatcher selects for it,
# and CMake cannot remove a directory-wide compile option for one source. A
# subdirectory can - see that directory's CMakeLists.txt - and its objects
# join this target here. In a baseline configure the tier block added no
# flags, so the reset subtracts nothing and the unit is baseline by the same
# rule as every other unit; a non-x86-64 target has no tier at all.
add_subdirectory(isa_baseline)
target_sources(qcx-integrals PRIVATE $<TARGET_OBJECTS:qcx-fock-scalar>)

# The AVX2 copies' tier. isa_avx2/ is added whenever the image CARRIES the
# vector bodies - QCX_ISA=avx2, where the whole tree compiles at that tier,
# and QCX_ISA=dispatch, where the tree is baseline and these are its only AVX2
# units - and not at the baseline, where the owning units define their
# fallbacks and no vector body may exist. A non-x86-64 avx2 configure compiles
# no vector tier either (QcxIsaCarriesAvx2 is 0 there), so it is not added.
if (QCX_ARCH_X86_64 AND NOT QCX_ISA STREQUAL "baseline")
    add_subdirectory(isa_avx2)
    # The two integrals-side bodies join this module.
    target_sources(qcx-integrals PRIVATE $<TARGET_OBJECTS:qcx-isa-avx2>)
    # The host compute-profile copy is qcx-backend's unit - its caller and the
    # state it reports live in that module, and the backend test binaries link
    # only qcx-backend in the static configuration - although the source sits
    # under isa_avx2/ because the AVX2 tier's units share one directory and
    # one flag set. CMake resolves $<TARGET_OBJECTS:...> at generate time, so
    # the later definition of the object library is not a problem; the
    # objects are qcx-backend's archive members, never this module's.
    target_sources(qcx-backend PRIVATE $<TARGET_OBJECTS:qcx-isa-avx2-backend>)
endif()

# PCH (mandatory on every target).
target_precompile_headers(qcx-integrals PRIVATE
    <internal/md_boys.hpp>)

# The per-class instantiation matrix: the 2e triangle (LBra <= LKet <=
# 2*QCX_INTEGRALS_LMAX) UNION the RI rectangle (LKet <= QCX_INTEGRALS_LMAX,
# LBra <= 2*QCX_INTEGRALS_LMAX) - 154 classes at Lmax=6, 24 at Lmax=2 (a
# reduced local build; the counts match the CUDA matrix below). The classes are one OBJECT library, not
# one per class: a precompiled header of <internal/md_vrr.hpp> measured about
# 1 GiB, so one per class wrote 152 GiB and filled the Windows runners' disks
# (C1085/C1088). One PCH for the matrix bounds the disk; parallelism is the
# build tool's (Ninja compiles sources in parallel, and the vcpkg toolchain's
# /MP does it inside the one MSBuild project). The split below stays a knob:
# more shards trade disk for projects.
set(_qcxMdShards 1)
function(qcx_add_md_class_shard shard)
    set(_target qcx-md-class-shard-${shard})
    add_library(${_target} OBJECT ${ARGN})
    if (QCX_BUILD_SHARED)
        # The composed qcx target takes these objects directly: TARGET_OBJECTS
        # on the parent object library does not recurse into an object library
        # added through target_sources() (measured on CMake 4.4). The root
        # CMakeLists also reads this property to disable PCH on MSVC, whose
        # auto-export cannot parse the PCH bookkeeping symbol. They are the
        # unscanned half: the class instantiations are internal helpers no
        # consumer links against, and scanning them tripled the export scan.
        set_property(GLOBAL APPEND PROPERTY QCX_SHARED_UNSCANNED_OBJECT_LIBRARIES
            ${_target})
    endif()
    target_include_directories(${_target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(${_target} PRIVATE cxx_std_23)
    target_compile_definitions(${_target} PRIVATE
        QcxIntegralsLMax=${QCX_INTEGRALS_LMAX}
        QcxIntegralsF32=$<BOOL:${QCX_INTEGRALS_F32}>)
    if (QCX_INTEGRALS_CHUNKED_VRR)
        target_compile_definitions(${_target} PRIVATE
            QcxIntegralsChunkedVrr=1)
    endif()
    # Usage requirements of the linked targets reach the object TU's compile
    # (include dirs, definitions); nothing links from the object lib itself.
    target_link_libraries(${_target} PRIVATE
        qcx-core qcx-molecule qcx-basisset qcx-memory qcx-linalg eigen ${_qcxBoysLibrary})
    target_precompile_headers(${_target} PRIVATE
        <internal/md_vrr.hpp>)
    # The toolchain turns /MP on with no ceiling; one project now holds every class TU, so an
    # unbounded /MP would run 154 heavy compiles at once. Four is what these TUs' memory fits.
    if (MSVC)
        target_compile_options(${_target} PRIVATE /MP4)
    endif()
endfunction()

math(EXPR _qcxLmax2 "2 * ${QCX_INTEGRALS_LMAX}")
set(_qcxMdIndex 0)
foreach(_lket RANGE 0 ${_qcxLmax2})
    # The 2e triangle (lBra <= lKet) UNION the RI rectangle
    # (lKet <= Lmax, lBra <= 2*Lmax): the 3c kernels use the orbital pair
    # as the bra and the aux shell as the ket, so lBra can exceed lKet.
    if (_lket LESS_EQUAL ${QCX_INTEGRALS_LMAX})
        set(_lbraMax ${_qcxLmax2})
    else()
        set(_lbraMax ${_lket})
    endif()
    foreach(_lbra RANGE 0 ${_lbraMax})
        set(_genDir ${CMAKE_CURRENT_BINARY_DIR}/md_instantiate)
        set(_tu ${_genDir}/md_instantiate_${_lbra}_${_lket}.cpp)
        # The template's placeholders are @lBra@/@lKet@, substituted from these names.
        set(lBra ${_lbra})
        set(lKet ${_lket})
        configure_file(src/md_instantiate.cpp.in ${_tu} @ONLY)
        math(EXPR _shard "${_qcxMdIndex} % ${_qcxMdShards}")
        set(_shardVar qcxMdShard_${_shard}_tus)
        list(APPEND ${_shardVar} ${_tu})
        math(EXPR _qcxMdIndex "${_qcxMdIndex} + 1")
    endforeach()
endforeach()
set(_qcxMdClassObjects "")
foreach(_shard RANGE 0 7)
    set(_shardVar qcxMdShard_${_shard}_tus)
    if (${_shardVar})
        qcx_add_md_class_shard(${_shard} ${${_shardVar}})
        list(APPEND _qcxMdClassObjects $<TARGET_OBJECTS:qcx-md-class-shard-${_shard}>)
    endif()
endforeach()
# Static: the archive holds the per-class objects. Shared: the composed qcx
# target takes them directly (qcx_add_md_class_shard registers them), so they
# are not folded into the parent object library as well - that would duplicate
# them in any CMake version whose TARGET_OBJECTS recurses.
if (NOT QCX_BUILD_SHARED)
    target_sources(qcx-integrals PRIVATE ${_qcxMdClassObjects})
endif()

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-integrals-tests
        tests/batch_partition_test.cpp
        tests/aux_basis_test.cpp
        tests/one_electron_test.cpp
        tests/one_electron_gradient_test.cpp
        tests/point_charges_test.cpp
        tests/ecp_test.cpp
        tests/two_electron_test.cpp
        tests/eri_gradient_test.cpp
        tests/md_tables_test.cpp
        tests/md_scatter_table_test.cpp
        tests/md_boys_test.cpp
        tests/md_derivative_test.cpp
        tests/two_electron_derivative_test.cpp
        tests/shell_pairs_test.cpp
        tests/symmetry_reduction_test.cpp
        tests/symmetry_parity_refusal_test.cpp
        tests/screening_test.cpp
        tests/screening_derivative_test.cpp
        tests/screening_pair_bounds_test.cpp
        tests/screening_quartet_derivative_test.cpp
        tests/eri_batch_test.cpp
        tests/attenuated_eri_test.cpp
        tests/rsh_schwarz_jk_test.cpp
        tests/eri_cache_test.cpp
        tests/fock_build_test.cpp
        tests/fock_contract_body_test.cpp
        tests/link_walk_test.cpp
        tests/link_exchange_test.cpp
        tests/link_scale_test.cpp
        tests/snk_exchange_test.cpp
        tests/snk_fit_adjoint_test.cpp
        tests/jk_many_test.cpp
        tests/distributed_fock_test.cpp
        tests/lean_direct_fock_builder_test.cpp
        tests/lean_point_group_test.cpp
        tests/four_cell_attribution_test.cpp
        tests/footprint_test.cpp
        tests/device_footprint_test.cpp
        tests/incremental_fock_test.cpp
        tests/ri_engine_test.cpp
        tests/ri_engine_chunk_test.cpp
        tests/ri_coulomb_gradient_test.cpp
        tests/ri_exchange_gradient_test.cpp
        tests/one_electron_fock_derivative_test.cpp
        tests/two_electron_fock_derivative_test.cpp
        tests/one_electron_hessian_test.cpp
        tests/two_electron_hessian_test.cpp
        tests/ri_orbit_test.cpp
        tests/ri_occ_k_test.cpp
        tests/ri_full_fock_test.cpp
        tests/ri_aux_screen_test.cpp
        tests/ri_aux_screen_benzene_test.cpp
        tests/ri_jk_validation_test.cpp
        tests/certified_bound_sweep_test.cpp
        tests/certified_budget_test.cpp
        tests/certified_lane_device_default_test.cpp
        tests/precision_ladder_test.cpp
        tests/precision_policy_test.cpp
        tests/simd_micro_gemm_test.cpp
        tests/qfmm_geometry_test.cpp
        tests/qfmm_tree_test.cpp
        tests/qfmm_interaction_lists_test.cpp
        tests/qfmm_monopole_test.cpp
        tests/qfmm_lmult_test.cpp
        tests/qfmm_fock_build_test.cpp
        tests/qfmm_hf_build_test.cpp)
    # qcx-backend is named explicitly: it is PRIVATE on qcx-integrals, so the
    # execution context header distributed_fock_test.cpp includes would not
    # otherwise reach this target's compile.
    target_link_libraries(qcx-integrals-tests PRIVATE ${QCX_LINK_integrals} ${QCX_LINK_linalg} qcx-backend qcx-grid gtest gtest_main qcx-test-fixtures)
    # qcx-linalg is PRIVATE on qcx-integrals but its headers are required
    # at compile time here: screening_test.cpp reaches md_transform.hpp's
    # qcx/linalg/batched_ops.hpp through internal/fock_screen.hpp (the same
    # seam the CUDA-md target carries).
    # The unfolded reference path (tests/unfolded_reference.hpp) consumes
    # the internal headers - test-only access.
    target_include_directories(qcx-integrals-tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(qcx-integrals-tests PRIVATE
        QcxIntegralsDataDir="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
        QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")

    qcx_apply_asan_runtime(qcx-integrals-tests)
    qcx_apply_blas_runtime(qcx-integrals-tests)
    qcx_apply_fast_test_mode(qcx-integrals-tests)

    target_precompile_headers(qcx-integrals-tests PRIVATE
        <gtest/gtest.h>
        <internal/md_boys.hpp>)

    include(GoogleTest)
    qcx_blas_is_mkl(_qcxMkl)
    if (_qcxMkl)
        # The MKL threading layer must be sequential when the backend team
        # threads call the BLAS seam (the default Intel layer deadlocks the
        # RI metric runs). The default (POST_TEST) discovery mode is kept:
        # the PRE_TEST mode re-runs each test inside the discovery context,
        # which hung the RI tests (2026-08-18).
        gtest_discover_tests(qcx-integrals-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS}
            PROPERTIES ENVIRONMENT "MKL_THREADING_LAYER=SEQUENTIAL"
            TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    else()
        gtest_discover_tests(qcx-integrals-tests DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS} PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
    endif()

    # The cross-revision Fock-contract digest: the seeded corpus
    # through every compiled copy of the kernel, one JSON record per build.
    # Run it at the pre-refactor commit and at head, per toolchain and
    # configuration; the entry digests are equal for a refactor that moves no
    # bit. It includes the kernel's internal headers, so it sees src/ PRIVATE
    # the way qcx-integrals-tests does.
    add_executable(qcx-fock-contract-digest tools/fock_contract_digest/main.cpp)
    target_include_directories(qcx-fock-contract-digest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/fock_contract_digest)
    target_link_libraries(qcx-fock-contract-digest PRIVATE
        ${QCX_LINK_integrals} ${QCX_LINK_linalg})
    target_compile_features(qcx-fock-contract-digest PRIVATE cxx_std_23)

    # The distributed Fock build (the E1 increment): the same binary under
    # mpiexec at two and four ranks, where the DistributedFockTest cases
    # actually distribute (a plain ctest run is one process, and those cases
    # skip there). The launcher's exit code is the verdict; a rank that
    # diverged shows up as a hang and the timeout.
    if (QCX_ENABLE_MPI)
        # OpenMPI/PRRTE refuses to place more ranks than the runner has slots
        # unless the launch oversubscribes, so the four-rank rows would fail
        # to launch on a two-slot runner without OpenMPI's own oversubscribe
        # mapping. The flag is added only when FindMPI resolved OpenMPI.
        set(_qcxMpiOversubscribe "")
        if (MPI_CXX_COMPILER_INCLUDE_DIRS MATCHES "openmpi" OR MPI_CXX_HEADER_DIR MATCHES "openmpi")
            set(_qcxMpiOversubscribe "--map-by" ":OVERSUBSCRIBE")
        endif()
        foreach(_qcxMpiRanks 2 4)
            add_test(NAME qcx-integrals-distributed-fock-${_qcxMpiRanks}ranks
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${_qcxMpiRanks}
                        ${_qcxMpiOversubscribe}
                        ${MPIEXEC_PREFLAGS}
                        $<TARGET_FILE:qcx-integrals-tests> --gtest_filter=DistributedFockTest.*
                        ${MPIEXEC_POSTFLAGS})
            set_tests_properties(qcx-integrals-distributed-fock-${_qcxMpiRanks}ranks
                PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
        endforeach()
    endif()

    # THE LARGE CATEGORY (owner ruling 2026-09-18; the root CMakeLists carries
    # the mechanism and the reasoning). These cases leave the routine
    # selection; the routine run is `ctest -LE large`, and they run with
    # `ctest -L large -j`.
    #
    # THIS IS A MANIFEST, NOT A DIRECTORY MOVE, and that is the second-best
    # answer the mechanism allows, so it is stated plainly rather than implied.
    # Every case below sits in a file that also carries fast cases, so a case
    # cannot leave without splitting its file first:
    #
    #   file (lines)                tests   long cases
    #   qfmm_fock_build_test.cpp     18        5
    #   qfmm_hf_build_test.cpp        6        1
    #   qfmm_lmult_test.cpp          14        1
    #   footprint_test.cpp           55        3
    #   ri_occ_k_test.cpp            11        1
    #   four_cell_attribution_test   2        1
    #
    # The split is the follow-up; naming them here is what takes the Release
    # leg from 3.59 h to minutes today, and it costs no test source a line.
    # Three of those files are owned by other lanes in this change window
    # (ri_occ_k_test.cpp, four_cell_attribution_test.cpp, and the driver pin
    # sources), so a manifest is the only route that does not collide.
    #
    # Every name is ASSERTED to exist at ctest time (qcx_mark_large_cases), so
    # a rename fails the run loudly instead of silently returning a long test
    # to the routine selection - the failure mode this whole category exists
    # to remove.
    #
    # Times are the GCC Release limb of build/gcc-release-verify.log
    # (2026-09-18, one machine, agent-run): C24-equivalent rows below are the
    # ones that made this necessary.
    qcx_mark_large_cases(integrals
        FourCellAttributionTest.ConvergedEnergiesAttributeTheDivergence        # 1814.77 s
        QfmmLMultTest.FarFieldErrorDecreasesWithLMultAndTighterTheta           #  567.47 s
        RiOccKTest.BatchedTraversalCostAgainstTheChainOnACacheRelevantSlab     #  549.93 s
        QfmmFockBuildTest.LeafDrivenNearFieldIsBitIdenticalToTheGatedSweep     #  448.26 s
        QfmmFockBuildTest.ChunkedFarFieldBuildMatchesTheSerialPinWithinBudget  #  410.43 s
        QfmmFockBuildTest.FarFieldErrorDecreasesMonotonicallyInThetaAndLMult   #  283.47 s
        QfmmHfBuildTest.PresetLadderStaysInsideTheCommittedBudgetsAtEqualPreset #  152.66 s
        QfmmFockBuildTest.PresetLadderMatchesTheRecordedSweepRungs             #  114.44 s
        QfmmFockBuildTest.TheCorrectedDefaultStaysInsideThePresetBudgetsOnC12  #   67.06 s
        QfmmFockBuildTest.ChunkedBuildsAreDeterministicWithinTheMergeScatterBand # 62.90 s
        Footprint.LightPathCountedAdmissionAtScaleSelectsTheFastRung           #  Debug-slow
        Footprint.ExchangePerCallTermRidesTheBatchClamp                        #  Debug-slow
        Footprint.RiFirstIterationFiresTheLightRung)                           #  Debug-slow

    # The byte-identity regeneration checks (the elements-regeneration
    # precedent): the committed tables/CSVs must match a fresh
    # generation. Local-only (QCX_REFERENCE_REGENERATION_CHECK, default OFF):
    # no CI configuration ever registers them (mpmath + minutes per job -
    # the 2026-08-18 user decision); the verification run invokes the
    # scripts directly.
    # Both scripts exit 77 (SKIP) when mpmath is missing. The check must run
    # at the full l (no --max-l): the committed CSVs carry the high-l rows.
    if (QCX_REFERENCE_REGENERATION_CHECK)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_test(NAME md-tables-regeneration
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_md_tables.py --check)
        add_test(NAME md-reference-regeneration
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_md_reference.py --check)
        # The H2/STO-3G s-only grid has its own generator (the older
        # gen_integrals_reference.py) - without its own check it silently
        # went stale against the unit-norm contraction renormalization
        # (2026-08-22: the 4 borderline 1e/2e failures at ~1.1e-10).
        add_test(NAME h2-reference-regeneration
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_integrals_reference.py --check)
        # The QFMM translation tables' own generator (the same precedent):
        # the committed qfmm_tables_gen.hpp must match a fresh
        # generation. The script's verification checks (V1-V7; 40556 at the
        # committed L=8 cap) run inside --check before the byte compare; a
        # verification failure
        # exits 1 (the script never emits on a failed verify).
        add_test(NAME qfmm-tables-regeneration
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_qfmm_translation_tables.py --check)
        set_tests_properties(md-tables-regeneration md-reference-regeneration
            h2-reference-regeneration
            qfmm-tables-regeneration PROPERTIES
            SKIP_RETURN_CODE 77)
    endif()
endif()

if (QCX_ENABLE_CUDA)
    # ----------------------------------------------------------------------
    # The CUDA MD lane: eri_cuda.cpp (host
    # orchestration) + eri_cuda.cu (the registry TU) + one OBJECT library
    # per {L_bra, L_ket} class from eri_cuda_instantiate.cu.in. The
    # instantiation matrix is the 2e triangle (lBra <= lKet <= 2*Lmax) UNION
    # the RI rectangle (lKet <= Lmax, lBra <= 2*Lmax) - 154 classes at
    # Lmax=6, 24 at Lmax=2. The compile-only CI leg compiles this matrix and
    # the executables that link it; nothing executes there.
    # ----------------------------------------------------------------------
    set(_qcxCudaLmax "${QCX_INTEGRALS_CUDA_LMAX}")
    if (_qcxCudaLmax STREQUAL "")
        set(_qcxCudaLmax "${QCX_INTEGRALS_LMAX}")
    endif()
    if (NOT _qcxCudaLmax MATCHES "^[0-6]$")
        message(FATAL_ERROR "QCX_INTEGRALS_CUDA_LMAX must be an integer in 0..6, got '${_qcxCudaLmax}'")
    endif()
    math(EXPR _qcxCudaLkMax "2 * ${_qcxCudaLmax}")

    # The generated dispatch table (the CPU lane's md_dispatch_gen.hpp
    # pattern): extern "C" launcher declarations plus the class table whose
    # entries reference the launchers directly, so the per-class OBJECT
    # libraries stay in the link - a runtime registrar would be dropped by
    # the static-archive linker (nothing references the launchers).
    set(_qcxCudaDispatchDir "${CMAKE_CURRENT_BINARY_DIR}/md_cuda_instantiate")
    file(MAKE_DIRECTORY "${_qcxCudaDispatchDir}")
    set(_qcxCudaDispatch "${_qcxCudaDispatchDir}/eri_cuda_dispatch_gen.hpp")
    file(WRITE "${_qcxCudaDispatch}"
        "// Generated by integrals/CMakeLists.txt - do not edit.\n"
        "#pragma once\n"
        "// Part 1 of eri_cuda.cu supplies the types; the guard keeps this\n"
        "// header includable from the registry TU (eri_cuda.cu Part 4).\n"
        "#ifndef QCX_ERI_CUDA_HEADER_ONLY\n"
        "#define QCX_ERI_CUDA_HEADER_ONLY\n"
        "#endif\n"
        "#include \"eri_cuda.cu\"\n\n")
    foreach(_qcxLk RANGE 0 ${_qcxCudaLkMax})
        if (_qcxLk GREATER ${_qcxCudaLmax})
            set(_qcxLbMax "${_qcxLk}")
        else()
            set(_qcxLbMax "${_qcxCudaLkMax}")
        endif()
        foreach(_qcxLb RANGE 0 ${_qcxLbMax})
            math(EXPR _qcxL "${_qcxLb} + ${_qcxLk}")
            if (_qcxL LESS 5)
                set(_qcxFamily 0)
            elseif (_qcxL LESS 9)
                set(_qcxFamily 1)
            else()
                set(_qcxFamily 2)
            endif()
            if (_qcxFamily EQUAL 2)
                file(APPEND "${_qcxCudaDispatch}"
                    "extern \"C\" int QcxEriCudaLaunchVrr_${_qcxLb}_${_qcxLk}(qcx::integrals::internal::cuda::EriCudaClassArgs& args);\n"
                    "extern \"C\" int QcxEriCudaLaunchBound_${_qcxLb}_${_qcxLk}(qcx::integrals::internal::cuda::EriCudaClassArgs& args);\n")
            else()
                file(APPEND "${_qcxCudaDispatch}"
                    "extern \"C\" int QcxEriCudaLaunchFused_${_qcxLb}_${_qcxLk}(qcx::integrals::internal::cuda::EriCudaClassArgs& args);\n")
            endif()
        endforeach()
    endforeach()
    file(APPEND "${_qcxCudaDispatch}"
        "\nnamespace qcx::integrals::internal::cuda {\n"
        "inline const EriCudaClassDispatchEntry gClassTable[kEriCudaMaxClassL + 1][kEriCudaMaxClassL + 1] = {\n")
    # Row-major [lBra][lKet]: the outer loop is lBra, the inner lKet - the
    # layout QcxEriCudaFindClass indexes (gClassTable[lBra][lKet]). The old
    # lKet-outer order filled a transposed table, so every off-diagonal
    # class dispatched its (lKet, lBra) kernel: class (0,1) ran
    # EriFusedKernel<1,0>, which reads the ket transform with kHermKet = 1
    # (all-zero rows for the p-aux) - the p-aux zeros root cause (2026-08-22).
    foreach(_qcxLb RANGE 0 12)
        file(APPEND "${_qcxCudaDispatch}" "    {\n")
        foreach(_qcxLk RANGE 0 12)
            set(_qcxCudaInst FALSE)
            if (_qcxLk LESS ${_qcxCudaLkMax} OR _qcxLk EQUAL ${_qcxCudaLkMax})
                if (_qcxLk GREATER ${_qcxCudaLmax})
                    if (_qcxLb LESS ${_qcxLk} OR _qcxLb EQUAL ${_qcxLk})
                        set(_qcxCudaInst TRUE)
                    endif()
                elseif (_qcxLb LESS ${_qcxCudaLkMax} OR _qcxLb EQUAL ${_qcxCudaLkMax})
                    set(_qcxCudaInst TRUE)
                endif()
            endif()
            if (_qcxCudaInst)
                math(EXPR _qcxL "${_qcxLb} + ${_qcxLk}")
                if (_qcxL LESS 5)
                    file(APPEND "${_qcxCudaDispatch}" "        {0, &QcxEriCudaLaunchFused_${_qcxLb}_${_qcxLk}, nullptr, nullptr}")
                elseif (_qcxL LESS 9)
                    file(APPEND "${_qcxCudaDispatch}" "        {1, &QcxEriCudaLaunchFused_${_qcxLb}_${_qcxLk}, nullptr, nullptr}")
                else()
                    file(APPEND "${_qcxCudaDispatch}" "        {2, nullptr, &QcxEriCudaLaunchVrr_${_qcxLb}_${_qcxLk}, &QcxEriCudaLaunchBound_${_qcxLb}_${_qcxLk}}")
                endif()
            else()
                file(APPEND "${_qcxCudaDispatch}" "        {0, nullptr, nullptr, nullptr}")
            endif()
            if (_qcxLk LESS 12)
                file(APPEND "${_qcxCudaDispatch}" ",\n")
            else()
                file(APPEND "${_qcxCudaDispatch}" "\n")
            endif()
        endforeach()
        file(APPEND "${_qcxCudaDispatch}" "    },\n")
    endforeach()
    file(APPEND "${_qcxCudaDispatch}" "};\n\n} // namespace qcx::integrals::internal::cuda\n")

    # One OBJECT library per class: parallel + incremental nvcc compilation
    # (the CPU lane's qcx_add_md_class_object pattern).
    function(qcx_add_md_cuda_class_object _qcxLb _qcxLk _qcxFamily)
        set(_qcxGenDir ${CMAKE_CURRENT_BINARY_DIR}/md_cuda_instantiate)
        set(_qcxTu ${_qcxGenDir}/eri_cuda_instantiate_${_qcxLb}_${_qcxLk}.cu)
        # @ONLY substitutes CMake variables: the template's @lBra@/@lKet@/
        # @family@ placeholders must match these exact variable names.
        set(lBra ${_qcxLb})
        set(lKet ${_qcxLk})
        set(family ${_qcxFamily})
        configure_file(src/eri_cuda_instantiate.cu.in ${_qcxTu} @ONLY)
        add_library(qcx-md-cuda-class-${_qcxLb}-${_qcxLk} OBJECT ${_qcxTu})
        target_include_directories(qcx-md-cuda-class-${_qcxLb}-${_qcxLk} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_BINARY_DIR}
            ${CUDAToolkit_INCLUDE_DIRS})
        target_compile_definitions(qcx-md-cuda-class-${_qcxLb}-${_qcxLk} PRIVATE
            QcxIntegralsF32=$<BOOL:${QCX_INTEGRALS_F32}>
            QcxIntegralsCudaLMax=${_qcxCudaLmax})
        target_link_libraries(qcx-md-cuda-class-${_qcxLb}-${_qcxLk} PRIVATE boys::boys)
        target_compile_features(qcx-md-cuda-class-${_qcxLb}-${_qcxLk} PRIVATE cxx_std_20)
        # CUDA-safe PCH only.
        target_precompile_headers(qcx-md-cuda-class-${_qcxLb}-${_qcxLk} PRIVATE
            <cuda_runtime.h>)
    endfunction()

    set(_qcxCudaMdObjects "")
    foreach(_qcxLk RANGE 0 ${_qcxCudaLmax})
        foreach(_qcxLb RANGE 0 ${_qcxCudaLkMax})
            math(EXPR _qcxL "${_qcxLb} + ${_qcxLk}")
            if (_qcxL LESS 5)
                set(_qcxFamily 0)
            elseif (_qcxL LESS 9)
                set(_qcxFamily 1)
            else()
                set(_qcxFamily 2)
            endif()
            qcx_add_md_cuda_class_object(${_qcxLb} ${_qcxLk} ${_qcxFamily})
            list(APPEND _qcxCudaMdObjects $<TARGET_OBJECTS:qcx-md-cuda-class-${_qcxLb}-${_qcxLk}>)
        endforeach()
    endforeach()
    math(EXPR _qcxCudaLkStart "${_qcxCudaLmax} + 1")
    if (_qcxCudaLkStart LESS ${_qcxCudaLkMax} OR _qcxCudaLkStart EQUAL ${_qcxCudaLkMax})
        foreach(_qcxLk RANGE ${_qcxCudaLkStart} ${_qcxCudaLkMax})
            foreach(_qcxLb RANGE 0 ${_qcxLk})
                math(EXPR _qcxL "${_qcxLb} + ${_qcxLk}")
                if (_qcxL LESS 5)
                    set(_qcxFamily 0)
                elseif (_qcxL LESS 9)
                    set(_qcxFamily 1)
                else()
                    set(_qcxFamily 2)
                endif()
                qcx_add_md_cuda_class_object(${_qcxLb} ${_qcxLk} ${_qcxFamily})
                list(APPEND _qcxCudaMdObjects $<TARGET_OBJECTS:qcx-md-cuda-class-${_qcxLb}-${_qcxLk}>)
            endforeach()
        endforeach()
    endif()

    # The RI-J cuBLAS dispatch: ri_engine.cpp routes the two
    # n2 x nAux RI contractions through cuBLAS when
    # RiEngineOptions::useCudaGemm is set. QcxHasCuda is the
    # integrals-side mirror of linalg's QcxHasVendorBlas seam - PUBLIC so
    # the CPU test targets inherit both the define and the cublas link.
    target_link_libraries(qcx-integrals PUBLIC CUDA::cublas)
    target_compile_definitions(qcx-integrals PUBLIC QcxHasCuda=1)

    add_library(qcx-integrals-cuda-md STATIC src/eri_cuda.cpp src/eri_cuda.cu
        src/eri_cuda_boys.cu src/eri_cuda_fock.cu)
    target_sources(qcx-integrals-cuda-md PRIVATE ${_qcxCudaMdObjects})
    target_include_directories(qcx-integrals-cuda-md PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_include_directories(qcx-integrals-cuda-md PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}
        # The host compiles the target's C++ source and its CUDA-safe PCH.
        ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_features(qcx-integrals-cuda-md PUBLIC cxx_std_23)
    target_link_libraries(qcx-integrals-cuda-md
        PUBLIC qcx-integrals qcx-core qcx-molecule qcx-basisset qcx-memory
        PRIVATE qcx-linalg qcx-backend-cuda CUDA::cublas)
    # qcx-linalg is PRIVATE but required at compile time: the eri_cuda.cpp
    # TU reaches md_transform.hpp's qcx/linalg/batched_ops.hpp through the
    # md_vrr_3c.hpp / md_engine.hpp chain (the class-object libraries
    # carry the same PRIVATE linalg link - the same implementation seam).
    target_compile_definitions(qcx-integrals-cuda-md PUBLIC
        QcxIntegralsF32=$<BOOL:${QCX_INTEGRALS_F32}>
        QcxIntegralsCudaLMax=${_qcxCudaLmax})
    # CUDA-safe PCH only.
    target_precompile_headers(qcx-integrals-cuda-md PRIVATE
        <cuda_runtime.h>)
endif()
