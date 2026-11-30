# The AVX2 tier's own translation units, compiled in a directory of their own.
#
# Every configuration that carries the vector bodies holds them HERE, and only
# here: the Fock contraction, the md_bra micro-GEMMs, the host compute-profile
# probe's 256-bit lane, and - in a dispatch build - the Boys library's AVX2
# carried tier. The owning units (integrals/src/fock_contract_simd.cpp,
# integrals/src/internal/md_bra_simd.cpp, backend/src/
# host_compute_profile_simd.cpp) are the dispatchers: they name the tier
# entries and define nothing when the image carries the body. At
# QCX_ISA=baseline no unit here exists and the dispatchers define their
# baseline fallbacks.
#
# WHY A DIRECTORY. The tier is stated at the root as directory-wide compile
# options, and a directory starts from a copy of its parent's COMPILE_OPTIONS
# and may replace it. That is the one mechanism that subtracts for a subtree,
# and it is the same one isa_baseline/ uses in the other direction: this
# directory resets the inherited options and states the AVX2 flag set itself,
# so a dispatch build's baseline flags cannot reach a vector body, and the
# avx2 build's flags are restated here rather than inherited by accident. The
# warning set, the contraction pin and the sanitizer pair are restated below
# for the same reason - the reset removes them.
#
# NO PRECOMPILED HEADER, deliberately: a PCH built without this directory's
# flag set is a PCH at the wrong tier, and the Boys tier units must see the
# role definitions below before the library headers are first parsed.
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "")

# The integrals module's two vector bodies: the Fock contraction's kernel and
# the md_bra micro-GEMMs. They join qcx-integrals through $<TARGET_OBJECTS> in
# the parent; in the shared configuration they are registered for the composed
# qcx target the same way the baseline Fock copy is (the parent object
# library's $<TARGET_OBJECTS> does not recurse into a nested one, measured on
# CMake 4.4).
add_library(qcx-isa-avx2 OBJECT
    fock_contract_avx2.cpp
    md_bra_simd_avx2.cpp)
# The copy-unit inclusion marker: fock_contract_body.hpp is included only by the
# two Fock contraction copy units, and this definition is how CMake states that
# role. It is not a policy macro; the header refuses inclusion without it.
target_compile_definitions(qcx-isa-avx2 PRIVATE QcxFockContractCopyUnit=1)

# The host compute-profile probe's vector lane. It is qcx-backend's unit - the
# caller and the state it measures live in that module, and the backend test
# binaries link only qcx-backend in the static configuration - although the
# source sits in this directory because the AVX2 tier's units share one flag
# set and one no-PCH rule. Its objects join qcx-backend in the parent.
add_library(qcx-isa-avx2-backend OBJECT
    host_compute_profile_simd_avx2.cpp)

set(_qcxIsaAvx2Libraries qcx-isa-avx2 qcx-isa-avx2-backend)

# The Boys library's AVX2 carried tier: the tier unit and the two vector support
# units it owns. The option probe is deliberately not here: it is a benchmark
# instrument, nothing in qcx calls it, and its standard-library bodies would be
# compiled at the AVX2 tier, which the tier-object check refuses. Only a dispatch
# build has a carried tier to name - the other two modes carry ONE program-wide
# tier and compile the support units into qcx-integrals - so the unit's role
# definitions below are licensed on QCX_ISA=dispatch.
if (QCX_ISA STREQUAL "dispatch")
    add_library(qcx-boys-tier-avx2 OBJECT
        ${_qcxBoysExt}/src/boys_tier_avx2.cpp
        ${_qcxBoysExt}/src/boys_simd.cpp
        ${_qcxBoysExt}/src/boys_orders_simd.cpp)
    # The AVX2 tier, stated rather than detected: a compiler built for an
    # AVX2 baseline predefines the feature macros everywhere, so detection
    # cannot tell the carried tiers apart (see the parent's tier interfaces).
    add_library(qcx-boys-avx2-stated INTERFACE)
    target_compile_definitions(qcx-boys-avx2-stated INTERFACE BOYS_ISA_AVX2_FMA=1)
    target_link_libraries(qcx-boys-tier-avx2 PRIVATE qcx-boys-avx2-stated)
    list(APPEND _qcxIsaAvx2Libraries qcx-boys-tier-avx2)
endif()

# The composed qcx target takes the nested objects directly (see the parent's
# registration of the per-class MD shards for why TARGET_OBJECTS on the parent
# object library cannot).
if (QCX_BUILD_SHARED)
    set_property(GLOBAL APPEND PROPERTY QCX_SHARED_NESTED_OBJECT_LIBRARIES
        ${_qcxIsaAvx2Libraries})
endif()

foreach(_qcxTarget IN LISTS _qcxIsaAvx2Libraries)
    target_compile_features(${_qcxTarget} PRIVATE cxx_std_23)
endforeach()

target_include_directories(qcx-isa-avx2 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
# The usage requirements of the linked targets reach the object TU's compile
# (include dirs, definitions); nothing links from an object library itself.
target_link_libraries(qcx-isa-avx2 PRIVATE
    qcx-core qcx-molecule qcx-basisset qcx-memory qcx-backend eigen)

target_include_directories(qcx-isa-avx2-backend PRIVATE
    ${CMAKE_SOURCE_DIR}/backend/include
    ${CMAKE_SOURCE_DIR}/backend/src)

if (QCX_ISA STREQUAL "dispatch")
    # The Boys tier's units state their role in the guard: one CARRIED tier,
    # at this directory's flags. BOYS_ISA_DISPATCH=1 arrives through
    # qcx-boys-route, the interface target every unit that includes the
    # library's headers links; the tier role is private to these four units
    # because the guard refuses a program whose units disagree about it.
    # BOYS_SIMD_X86=1 is the answer the library's own CMake states for these
    # units; the sources would detect it on x86-64, and stating it keeps the
    # flag set and the source's guard from drifting.
    set_source_files_properties(
        ${_qcxBoysExt}/src/boys_tier_avx2.cpp
        ${_qcxBoysExt}/src/boys_simd.cpp
        ${_qcxBoysExt}/src/boys_orders_simd.cpp
        PROPERTIES COMPILE_DEFINITIONS "BOYS_ISA_TIER_UNIT=1;BOYS_SIMD_X86=1")
    target_include_directories(qcx-boys-tier-avx2 PRIVATE
        ${_qcxBoysExt}/include)
    target_link_libraries(qcx-boys-tier-avx2 PRIVATE qcx-boys-route)
endif()

foreach(_qcxTarget IN LISTS _qcxIsaAvx2Libraries)
    # The AVX2 flag set, with the contraction pin restated after it: -mfma is
    # a licence to fuse a bare product-plus-add, and both the AVX2 micro-GEMMs'
    # bit-identity with their scalar twins and the published two-rounding
    # arithmetic depend on the pin. /arch:AVX2 enables AVX2, FMA and F16C on
    # MSVC.
    if (MSVC)
        target_compile_options(${_qcxTarget} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    else()
        target_compile_options(${_qcxTarget} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-mavx2>
            $<$<COMPILE_LANGUAGE:CXX>:-mfma>
            $<$<COMPILE_LANGUAGE:CXX>:-mf16c>
            $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
    endif()

    # The reset above also removed the root's early options: the ASan pair,
    # /FS and the /W4 level. They are restated here, and only they.
    if (QCX_ASAN)
        target_compile_options(${_qcxTarget} PRIVATE /fsanitize=address)
        target_compile_options(${_qcxTarget} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/Zi>)
    endif()
    if (MSVC)
        target_compile_options(${_qcxTarget} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/FS>)
        target_compile_options(${_qcxTarget} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    endif()
endforeach()

unset(_qcxIsaAvx2Libraries)
