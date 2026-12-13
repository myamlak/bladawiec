# Generate the composed qcx shared library's export list (MSVC only).
#
# Inputs: QCX_LINKER (link.exe, used in its dumpbin role), QCX_OBJECT_LIST (a
# file with one object path per line), QCX_DEF_OUT (the .def to write).
#
# WHY NOT AUTO-EXPORT. CMake's WINDOWS_EXPORT_ALL_SYMBOLS emits every external
# symbol of the target's objects. On this tree that is 68,096 names, of which
# 36,453 are vendored Eigen inline-template instantiations and most of the rest
# are the same kind of instantiation from the other vendored headers; the
# import library then exceeds MSVC's 65,535-member limit and the link dies with
# LNK1189. Those instantiations are not a consumer's API - a consumer compiles
# its own copy from the headers - so the export list carries the `qcx::` API,
# the boys entry points its shared consumers call and the boys tier guard, and
# nothing else (the boys kernels are compiled at the library's instruction-set
# tier and are not exported; see tools/qcx_exports.map). The
# Boys carried tiers are excluded by their token (@isa_...): they are the
# dispatcher's bodies, not its surface. The list is regenerated from the
# target's own objects on every build, so it cannot drift from the code.
#
# The symbol dump is written to a file and filtered natively by file(STRINGS):
# the per-class MD objects carry tens of thousands of sections each, and a
# CMake loop over every dump line is minutes of scripting where the native
# filter is seconds.
if (NOT EXISTS "${QCX_OBJECT_LIST}")
  message(FATAL_ERROR "gen_qcx_def: object list missing: ${QCX_OBJECT_LIST}")
endif()

file(STRINGS "${QCX_OBJECT_LIST}" _qcxObjects)
set(_qcxNames "")
set(_qcxDumpFile "${QCX_DEF_OUT}.dump")

foreach(_qcxObject IN LISTS _qcxObjects)
  if (NOT _qcxObject)
    continue()
  endif()

  execute_process(
    COMMAND "${QCX_LINKER}" -dump -symbols "${_qcxObject}"
    OUTPUT_FILE "${_qcxDumpFile}"
    ERROR_QUIET
    RESULT_VARIABLE _qcxDumpResult)

  if (NOT _qcxDumpResult EQUAL 0)
    message(FATAL_ERROR "gen_qcx_def: link -dump failed on ${_qcxObject}: ${_qcxDumpResult}")
  endif()

  # Only the external symbols can be exported; file(STRINGS) does the filter
  # before the script sees a line.
  file(STRINGS "${_qcxDumpFile}" _qcxLines REGEX "External")

  foreach(_qcxLine IN LISTS _qcxLines)
    # An undefined external has no definition to export.
    if (_qcxLine MATCHES "UNDEF")
      continue()
    endif()

    if (NOT _qcxLine MATCHES "\\| +([^ ]+)")
      continue()
    endif()

    set(_qcxName "${CMAKE_MATCH_1}")

    # The qcx API, the boys public C++ API functions, the boys C entry points
    # and the tier guard. The public C++ API is the out-of-line free functions
    # the boys sources define - a decorated name of the form
    # ?Name@ns...@boys@@Y... (a free function; Y is the cdecl marker) in
    # namespace boys and its API sub-namespaces (seam_committed, backend,
    # dispatch) - which a consumer cannot instantiate and the module tests
    # call. Class-template specialisations, constructors and std members whose
    # template arguments name boys types do not take this form and stay out,
    # as do boys::detail and the carried tiers' bodies (@isa_...): the kernels
    # are compiled at the library's instruction-set tier, and exporting them
    # would let a consumer's own instantiation interpose on the library's
    # calls (the ELF rule, tools/qcx_exports.map, hides the same set). The tier
    # guard's registry is exported so a consumer at another tier meets the same
    # registry and is refused at start-up.
    set(_qcxExport FALSE)
    if (_qcxName MATCHES "qcx@")
      set(_qcxExport TRUE)
    elseif (_qcxName MATCHES "@tier_guard@detail@boys@")
      set(_qcxExport TRUE)
    elseif (_qcxName MATCHES "BoysDouble|BoysFloat")
      set(_qcxExport TRUE)
    elseif (_qcxName MATCHES "^\\?[A-Za-z_][A-Za-z0-9_]*@([A-Za-z0-9_]+@)*boys@@[YS]" AND
            NOT _qcxName MATCHES "@detail@")
      # An out-of-line boys free function (any API sub-namespace included).
      # The name form is tested, not a token: a class-template specialisation
      # or a constructor encodes differently and must not pass. Data in
      # namespace boys stays out - the table definitions cross the boundary
      # through qcx-boys-table-definitions instead.
      set(_qcxExport TRUE)
    endif()
    if (NOT _qcxExport)
      continue()
    endif()

    # The carried tiers' bodies are not API: their names carry the tier token
    # (@isa_baseline@, @isa_avx2@, ...) and no installed header declares them,
    # so only the dispatcher's public entries belong in the import library.
    # Excluding the token here keeps the export list from growing with every
    # tier a later build carries.
    if (_qcxName MATCHES "@isa_")
      continue()
    endif()

    # Compiler-generated auxiliary symbols ($pdata$, $unwind$ and friends) are
    # COMDAT bookkeeping, not API: no header declares them, and LTCG may fold
    # them away even while the function they belong to is exported, which
    # fails the DLL link with LNK1120 on the missing $pdata$/$unwind$ pair.
    # Their mangled names embed the function's tokens, so the filters above
    # would otherwise keep them.
    if (_qcxName MATCHES "^[$]")
      continue()
    endif()

    # A symbol line with an argument list is a function; otherwise it is data,
    # which the .def must mark so the linker exports the storage and not a
    # code thunk.
    if (_qcxLine MATCHES "notype +\\(")
      list(APPEND _qcxNames "${_qcxName}")
    else()
      list(APPEND _qcxNames "${_qcxName} DATA")
    endif()
  endforeach()
endforeach()

file(REMOVE "${_qcxDumpFile}")

list(REMOVE_DUPLICATES _qcxNames)
list(SORT _qcxNames)

file(WRITE "${QCX_DEF_OUT}" "EXPORTS\n")
foreach(_qcxName IN LISTS _qcxNames)
  file(APPEND "${QCX_DEF_OUT}" "\t${_qcxName}\n")
endforeach()

list(LENGTH _qcxNames _qcxNameCount)
message(STATUS "gen_qcx_def: ${_qcxNameCount} first-party exports -> ${QCX_DEF_OUT}")
