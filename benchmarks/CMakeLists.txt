# Scaling benchmarks ("benchmarkable from day one").
# Local-only: QCX_BUILD_BENCHMARKS is ON in the windows-msvc preset and
# never in CI - the free-tier minutes budget is for correctness, not perf
# runs. Every target that links the BLAS seam applies the MKL runtime
# deployment (qcx_apply_blas_runtime): without it the benchmark exe
# resolves MKL's dynamically-loaded DLLs from the system and dies with an
# unhandled 0xC06D007E raise (2026-08-18 incident).

add_executable(qcx-bench-molecule molecule_pipeline_benchmark.cpp)
target_include_directories(qcx-bench-molecule PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures)
target_compile_features(qcx-bench-molecule PRIVATE cxx_std_23)
target_link_libraries(qcx-bench-molecule PRIVATE qcx-test-fixtures benchmark::benchmark)
target_precompile_headers(qcx-bench-molecule PRIVATE
    <benchmark/benchmark.h>
    <qcx/molecule/molecule.hpp>)
qcx_apply_blas_runtime(qcx-bench-molecule)

# MD engine scaling benchmarks: the
# (6,6)-class ERI throughput, the direct-vs-dense Fock build, and the RI-J
# vs direct Fock build.
add_executable(qcx-bench-md-eri md_eri_benchmark.cpp)
target_include_directories(qcx-bench-md-eri PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-md-eri PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-md-eri PRIVATE NOMINMAX)
target_link_libraries(qcx-bench-md-eri PRIVATE
    qcx-integrals qcx-test-fixtures benchmark::benchmark)
target_precompile_headers(qcx-bench-md-eri PRIVATE
    <benchmark/benchmark.h>
    <qcx/integrals/eri_batch.hpp>)
qcx_apply_blas_runtime(qcx-bench-md-eri)

# The pair-data path: the
# before/after record of the per-pair table construction and the (6,6)
# E-table fold that used to heap-allocate per primitive pair (PerAxisETable
# vectors, FoldPairETable's e3d/mid) and now runs on fixed-size std::array
# storage.
add_executable(qcx-bench-md-pair-data md_pair_data_benchmark.cpp)
target_include_directories(qcx-bench-md-pair-data PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src)
target_compile_features(qcx-bench-md-pair-data PRIVATE cxx_std_23)
target_link_libraries(qcx-bench-md-pair-data PRIVATE
    qcx-integrals benchmark::benchmark)
target_precompile_headers(qcx-bench-md-pair-data PRIVATE
    <benchmark/benchmark.h>
    <qcx/integrals/shell_pairs.hpp>)
qcx_apply_blas_runtime(qcx-bench-md-pair-data)

add_executable(qcx-bench-md-fock md_fock_benchmark.cpp)
target_include_directories(qcx-bench-md-fock PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-md-fock PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-md-fock PRIVATE
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-md-fock PRIVATE qcx-integrals qcx-test-fixtures benchmark::benchmark)
target_precompile_headers(qcx-bench-md-fock PRIVATE
    <benchmark/benchmark.h>
    <qcx/integrals/fock_build.hpp>)
qcx_apply_blas_runtime(qcx-bench-md-fock)

# The survived-quartet recurrence of the direct Fock path across a real SCF
# run - per-iteration screened counts, cumulative-union hit rate, the
# ERI/contract wall-time split (the FockBuildStats seam), and the exact
# value-store footprint of the union, read against the host-RAM probe.
# Plain main() program, not a google-benchmark run.
add_executable(qcx-bench-direct-recurrence direct_recurrence_harness.cpp)
target_include_directories(qcx-bench-direct-recurrence PRIVATE ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-direct-recurrence PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-direct-recurrence PRIVATE NOMINMAX)
target_link_libraries(qcx-bench-direct-recurrence PRIVATE
    qcx-integrals qcx-scf qcx-test-fixtures)
target_precompile_headers(qcx-bench-direct-recurrence PRIVATE
    <qcx/integrals/fock_build.hpp>
    <qcx/scf/rhf.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-direct-recurrence)

# The profiler-attachment harness: a
# representative production-sized run (C80H162 direct Fock, C20H42 RI-J)
# to attach a real profiler to before picking any optimization candidate.
# Plain main() program, not a google-benchmark run.
add_executable(qcx-bench-profile profile_harness.cpp)
target_include_directories(qcx-bench-profile PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-profile PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-profile PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-profile PRIVATE
    qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-profile PRIVATE
    <qcx/integrals/fock_build.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-profile)

# The accuracy-preset sweep: records max
# |J - J_exact| per accuracy preset - the tuning data behind the preset
# mapper constants - plus the acceptance half: the converged SCF total
# energy per preset vs the
# kTight reference (links qcx-scf for the FockBuilderFn seam). Plain main()
# program, not a google-benchmark run.
add_executable(qcx-bench-preset-sweep preset_sweep.cpp)
target_include_directories(qcx-bench-preset-sweep PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/linalg/include
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-preset-sweep PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-preset-sweep PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-preset-sweep PRIVATE qcx-integrals qcx-scf qcx-test-fixtures)
target_precompile_headers(qcx-bench-preset-sweep PRIVATE
    <qcx/integrals/fock_build.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-preset-sweep)

# The preset-ladder recalibration sweep: the QFMM J-energy error of the
# far-field multipole
# truncation across the (tau, theta, L) grid on the C12H26/C24H50
# fixtures (C24H50/def2-SVP behind --def2-svp; C60 is OUT of the pack -
# the 16 GiB cap and the compact-3D far-dead degeneracy), with the
# far-pair liveness printed per row (the
# vacuous-ladder alarm). Measure-only: the recalibrated
# ThetaForPreset/LMultForPreset/QfmmExtentForPreset constants land in
# the follow-up calibration commit. Plain main() program, local-only.
add_executable(qcx-bench-qfmm-ladder-sweep qfmm_ladder_sweep.cpp)
target_include_directories(qcx-bench-qfmm-ladder-sweep PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/linalg/include
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-qfmm-ladder-sweep PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-qfmm-ladder-sweep PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-qfmm-ladder-sweep PRIVATE qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-qfmm-ladder-sweep PRIVATE
    <qcx/integrals/qfmm_fock_build.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-qfmm-ladder-sweep)

# The fixed-density Coulomb-half error of the composed QFMM path at a
# converged SCF density (the C24 bound lane's M2 instrument): reads the
# driver's [scf] density_dump side channel, then measures
# 0.5 * sum_ij D_ij (F_Q - F_D)_ij with the sweep's builders and metric.
# Local-only, plain main().
add_executable(qcx-bench-qfmm-fixed-density-error qfmm_fixed_density_error.cpp)
target_include_directories(qcx-bench-qfmm-fixed-density-error PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/linalg/include
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-qfmm-fixed-density-error PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-qfmm-fixed-density-error PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-qfmm-fixed-density-error PRIVATE qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-qfmm-fixed-density-error PRIVATE
    <qcx/integrals/qfmm_fock_build.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-qfmm-fixed-density-error)

# The Fock-parallel acceptance benchmark:
# wall-time of the direct Fock build on the certified mixed-precision lane
# (kLoose), with an exact %.17g Fock-matrix dump for the bit-identity
# checks across the two-pass -> merged -> aligned chunking states. Plain
# main() program, not a google-benchmark run.
add_executable(qcx-bench-fock-parallel fock_parallel_benchmark.cpp)
target_include_directories(qcx-bench-fock-parallel PRIVATE ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-fock-parallel PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-fock-parallel PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-fock-parallel PRIVATE qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-fock-parallel PRIVATE
    <qcx/integrals/fock_build.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-fock-parallel)

# The link-mode hot-call instrument: wall time of ONE direct Fock build on the
# fixed C6H14/STO-3G fixture, each call wrapped in the fixed-work canary, with
# a machine-readable record (--json) and a Fock checksum the comparison reads
# to catch the arms computing different matrices. The checksum is a sum, so it
# catches a differing matrix but does not prove two matrices equal. Plain
# main(), not a google-benchmark run.
# Consumed by tools/bench/link_mode_comparison.py, which owns the protocol
# (quiet window, memory gate, warm-up, ABBA ordering, ratio band, canary band);
# this target only measures one arm's calls.
add_executable(qcx-bench-fock-hot fock_hot_call.cpp)
target_include_directories(qcx-bench-fock-hot PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-fock-hot PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-fock-hot PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-fock-hot PRIVATE qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-fock-hot PRIVATE
    <qcx/integrals/fock_build.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-fock-hot)

# The orbital-Hessian per-application instrument: wall time of ONE response
# operator application on each band - the dense MO tensor and the matrix-free
# direct Fock build - on the same alkane/def2-SVP fixture, trial vector and
# thread lane, each application wrapped in the fixed-work canary. The dense arm
# is admitted only under the tensor cap; past it the tool prints the refusal
# and measures the matrix-free arm alone. --json carries the machine record
# (per-application times and canary spins for both arms, the admission
# estimate, and the two arms' worst result difference as the agreement
# checksum). Plain main(), not a google-benchmark run.
add_executable(qcx-bench-response-matvec response_matvec_benchmark.cpp)
target_include_directories(qcx-bench-response-matvec PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-response-matvec PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-response-matvec PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-response-matvec PRIVATE
    qcx-properties qcx-response qcx-scf qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-response-matvec PRIVATE
    <qcx/properties/gradient.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-response-matvec)

# The disk-store read-vs-recompute crossover measurement:
# per class of the disk-integral surface, wall time of serving the
# whole class from the store vs recomputing it through the underlying
# engine. Gated on QCX_ENABLE_IO (the storage module it measures) like the
# storage targets themselves.
if (QCX_ENABLE_IO)
    add_executable(qcx-bench-io-crossover io_crossover_benchmark.cpp)
    target_include_directories(qcx-bench-io-crossover PRIVATE ${CMAKE_SOURCE_DIR}/tests/fixtures)
    target_compile_features(qcx-bench-io-crossover PRIVATE cxx_std_23)
    target_compile_definitions(qcx-bench-io-crossover PRIVATE
        QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
    target_link_libraries(qcx-bench-io-crossover PRIVATE
        qcx-storage qcx-test-fixtures)
    target_precompile_headers(qcx-bench-io-crossover PRIVATE
        <qcx/integrals/eri_batch.hpp>
        <qcx/storage/cached_eri_batch_engine.hpp>)
    qcx_apply_blas_runtime(qcx-bench-io-crossover)
endif()

# The comparative crossover benchmark - per-iteration BuildFock wall time of
# the direct / RI-J / QFMM builders over ~7 -> ~840 basis functions at every
# preset, the direct-vs-RI-J crossover and the QFMM-vs-RI-J
# crossover tables. Plain main(), not a google-benchmark run; the physics
# guard (H2O/STO-3G kTight pin through the seam) refuses to produce tables
# from a regressed fixture construction. --no-timing runs the guard and
# fixture statistics only (verification mode - no timing
# claims from an unguarded run).
add_executable(qcx-bench-crossover crossover_benchmark.cpp)
target_include_directories(qcx-bench-crossover PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-crossover PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-crossover PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-crossover PRIVATE
    qcx-integrals qcx-scf qcx-test-fixtures)
target_precompile_headers(qcx-bench-crossover PRIVATE
    <qcx/integrals/fock_build.hpp>
    <qcx/integrals/qfmm_fock_build.hpp>
    <qcx/integrals/ri_engine.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-crossover)

add_executable(qcx-bench-ri-j ri_j_benchmark.cpp)
target_include_directories(qcx-bench-ri-j PRIVATE ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-ri-j PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-ri-j PRIVATE
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-ri-j PRIVATE qcx-integrals qcx-test-fixtures benchmark::benchmark)
target_precompile_headers(qcx-bench-ri-j PRIVATE
    <benchmark/benchmark.h>
    <qcx/integrals/ri_engine.hpp>)
qcx_apply_blas_runtime(qcx-bench-ri-j)

# Wall time of the plain DiagonalizeFock vs the
# symmetry-blocked path at a real-symmetry mid-size molecule (benzene,
# D6h -> computational D2h), plus the one-time block build the
# per-iteration saving amortizes against.
add_executable(qcx-bench-sym-blocked symmetry_blocked_benchmark.cpp)
target_include_directories(qcx-bench-sym-blocked PRIVATE
    ${CMAKE_SOURCE_DIR}/scf/src/internal
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-sym-blocked PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-sym-blocked PRIVATE
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-sym-blocked PRIVATE
    qcx-scf qcx-integrals qcx-symmetry qcx-test-fixtures benchmark::benchmark)
target_precompile_headers(qcx-bench-sym-blocked PRIVATE
    <benchmark/benchmark.h>
    <qcx/molecule/molecule.hpp>)
qcx_apply_blas_runtime(qcx-bench-sym-blocked)

# The SCF robustness harness: the O2/STO-3G seed x accelerator x gate matrix
# that records the
# two-phase DIIS, virtual-space level shift, robust-gate, and
# joint-system DIIS evidence. Plain main() program, not a google-benchmark
# run; rows
# are recorded, not asserted (the gtest pins live in
# scf/tests/robustness_uhf_test.cpp).
add_executable(qcx-bench-scf-robustness scf_robustness_benchmark.cpp)
target_include_directories(qcx-bench-scf-robustness PRIVATE ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-scf-robustness PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-scf-robustness PRIVATE NOMINMAX)
target_link_libraries(qcx-bench-scf-robustness PRIVATE
    qcx-integrals qcx-scf qcx-test-fixtures)
target_precompile_headers(qcx-bench-scf-robustness PRIVATE
    <qcx/integrals/fock_build.hpp>
    <qcx/scf/uhf.hpp>
    <Eigen/Dense>)
qcx_apply_blas_runtime(qcx-bench-scf-robustness)

# CUDA MD lane throughput: per-variant rates
# and the CPU-vs-GPU (6,6) comparison. Local-only like the rest (the Quadro);
# skips without a device.
if (QCX_ENABLE_CUDA AND TARGET qcx-integrals-cuda-md)
    add_executable(qcx-bench-gpu-eri gpu_eri_benchmark.cpp)
    target_compile_features(qcx-bench-gpu-eri PRIVATE cxx_std_23)
    target_compile_definitions(qcx-bench-gpu-eri PRIVATE NOMINMAX)
    target_link_libraries(qcx-bench-gpu-eri PRIVATE
        qcx-integrals-cuda-md qcx-integrals benchmark::benchmark)
    target_precompile_headers(qcx-bench-gpu-eri PRIVATE
        <benchmark/benchmark.h>
        <qcx/integrals/eri_cuda.hpp>)
    qcx_apply_blas_runtime(qcx-bench-gpu-eri)
endif()

# The memory-accounting delta probe:
# no-chemistry legs (plain/base/threads/synthetic/selftest) that isolate the
# components behind each real run's realized aggregate delta - the request-
# to-commit curve over the model's size classes, measured under the per-term
# attribution instrument. Plain main(); never a timed pass (byte counters
# only); the Python runner launches the legs under its cap job.
add_executable(qcx-bench-delta-probe delta_probe.cpp)
target_compile_features(qcx-bench-delta-probe PRIVATE cxx_std_23)
target_link_libraries(qcx-bench-delta-probe PRIVATE qcx-memory)
target_precompile_headers(qcx-bench-delta-probe PRIVATE
    <qcx/memory/allocation_instrument.hpp>)

# The overlap conditioning probe (linear-dependence lane, 2026-09-14): the
# spectral ratio that gates the SCF's linear-dependence removal
# (scf_common.hpp OrthogonalizeOverlap), per case file and basis - s_min,
# s_max, s_min/s_max and the count below the relative floor. A measurement
# instrument, not a timed pass: it exists so the threshold stays checkable.
add_executable(qcx-bench-overlap-condition overlap_condition_probe.cpp)
target_compile_features(qcx-bench-overlap-condition PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-overlap-condition PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-overlap-condition PRIVATE qcx-integrals)
target_precompile_headers(qcx-bench-overlap-condition PRIVATE
    <qcx/integrals/one_electron.hpp>)
qcx_apply_blas_runtime(qcx-bench-overlap-condition)

# The QFMM separation-counts instrument (2026-09-14): tree shape, leaf-size
# and interaction-list distributions and
# the near-field share of the direct CSR, swept over theta and the leaf-size
# cap. Counts ONLY - no wall clock, no SCF.
add_executable(qcx-bench-qfmm-separation-counts qfmm_separation_counts.cpp)
target_include_directories(qcx-bench-qfmm-separation-counts PRIVATE
    ${CMAKE_SOURCE_DIR}/integrals/src
    ${CMAKE_SOURCE_DIR}/linalg/include
    ${CMAKE_SOURCE_DIR}/tests/fixtures)
target_compile_features(qcx-bench-qfmm-separation-counts PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-qfmm-separation-counts PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-qfmm-separation-counts PRIVATE qcx-integrals qcx-test-fixtures)
target_precompile_headers(qcx-bench-qfmm-separation-counts PRIVATE
    <qcx/integrals/fock_build.hpp>)
qcx_apply_blas_runtime(qcx-bench-qfmm-separation-counts)

# The memory-measurement probe: what the grid engine stores per grid point and
# per block (the AO tiers and the per-point allocation census), what one block's
# two candidate device layouts cost, what storing against recomputing costs at
# each footprint, and how the Becke weight derivative scales with the atom
# count. Plain main() with subcommands (m1, m2m3, m5, m6), not a
# google-benchmark run. The census rides the Debug CRT allocation hook, so its
# counts need a Debug build while the m5 timings want a Release one; the probe
# prints that mode with its numbers.
add_executable(qcx-bench-memory-probe
    memory_probe.cpp
    memory_probe_census.cpp
    memory_probe_components.cpp
    memory_probe_block.cpp
    memory_probe_crossover.cpp
    memory_probe_becke.cpp)
target_compile_features(qcx-bench-memory-probe PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-memory-probe PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-memory-probe PRIVATE
    qcx-grid qcx-basisset qcx-molecule qcx-memory)
target_precompile_headers(qcx-bench-memory-probe PRIVATE
    <qcx/grid/xc_grid_engine.hpp>)

# The same probe's device half (m4): the two candidate layouts for one grid
# block, allocated for real and read back through the device's own free-memory
# counter. Raw CUDA runtime only - no qcx device backend is involved, so this
# is a footprint measurement of the two layouts and not a kernel benchmark.
if (QCX_ENABLE_CUDA)
    add_executable(qcx-bench-memory-probe-device memory_probe_device.cu)
    target_compile_features(qcx-bench-memory-probe-device PRIVATE cxx_std_23)
    target_precompile_headers(qcx-bench-memory-probe-device PRIVATE
        <cuda_runtime.h>)
endif()

# The XC Hessian third-tier benchmark: the AO evaluator's three selected
# fetch entry points on H2O in STO-3G, def2-SVP and def2-TZVP, the
# fixed-density Hessian walk for slater, pbe and tau_x on the same grid, and
# the walk's per-point second-derivative kernel call pattern. Plain main(),
# not a google-benchmark run; local-only like the rest. The link chain
# (grid -> basisset -> molecule -> core) does not reach the BLAS seam, so no
# runtime deployment applies.
add_executable(qcx-bench-xc-hessian-tier xc_hessian_tier_benchmark.cpp)
target_compile_features(qcx-bench-xc-hessian-tier PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-xc-hessian-tier PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-xc-hessian-tier PRIVATE
    qcx-grid qcx-basisset qcx-molecule)
target_precompile_headers(qcx-bench-xc-hessian-tier PRIVATE
    <qcx/grid/xc_grid_engine.hpp>)

# The option-combination benchmark: PBE0/def2-SVP through the real driver
# for the four builder families, with the accuracy options switched singly
# and in covering combinations. Plain main(), local-only, never CI.
add_executable(qcx-bench-option-combinations option_combinations.cpp)
target_compile_features(qcx-bench-option-combinations PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-option-combinations PRIVATE NOMINMAX)
target_link_libraries(qcx-bench-option-combinations PRIVATE qcx-driver qcx-backend)
if (QCX_ENABLE_CUDA AND TARGET qcx-integrals-cuda-md)
    target_link_libraries(qcx-bench-option-combinations PRIVATE qcx-integrals-cuda-md)
endif()
qcx_apply_blas_runtime(qcx-bench-option-combinations)
# Exact HF/CIS solver verification: deterministic runner for the
# 26-molecule 6-31+G* table. It writes per-molecule JSON and optional AO
# transition densities for tools/bench/hf_cis_solver_verification.py; no
# density fitting and no XC grid are used.
add_executable(qcx-bench-solver-verification solver_verification.cpp)
target_compile_features(qcx-bench-solver-verification PRIVATE cxx_std_23)
target_compile_definitions(qcx-bench-solver-verification PRIVATE
    NOMINMAX
    QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis")
target_link_libraries(qcx-bench-solver-verification PRIVATE qcx-properties)
target_precompile_headers(qcx-bench-solver-verification PRIVATE
    <qcx/properties/excited_states.hpp>
    <Eigen/Core>)
qcx_apply_blas_runtime(qcx-bench-solver-verification)

# Shared mode: every benchmark links the composed qcx image instead of the
# module archives, so the timing instrument measures the image the mode
# ships. The rewrite is central because the targets' link lines are otherwise
# untouched; qcx_link_or_modules() is a no-op in the static configuration.
if (QCX_BUILD_SHARED)
    get_property(_qcxBenchmarkTargets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    qcx_link_or_modules(${_qcxBenchmarkTargets})
endif()
