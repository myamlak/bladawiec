#include "qcx/grid/geometry_translation.hpp"

#include "qcx/grid/refusals.hpp"
#include "qcx/grid/xc_grid_engine.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace qcx::grid {

qcx::Error TranslateExcgridError(excgrid::ErrorCode code, std::string_view context) {
    switch (code)
    {
    case excgrid::ErrorCode::kUnsupported:
        return qcx::Refuse(refusal::kExcgridUnsupported,
                           std::string(context) + ": unsupported by excgrid");

    case excgrid::ErrorCode::kInvalidArgument:
        return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                          std::string(context) + ": invalid argument"};

    // excgrid 0.17.0 named three grid-build errors. qcx passes no level set,
    // so the two level errors cannot reach it: one arriving is a broken seam,
    // not a user's request.
    case excgrid::ErrorCode::kUnknownLevel:
    case excgrid::ErrorCode::kAngularSizeUnavailable:
        return qcx::Error{
            qcx::ErrorCode::kInternalError,
            std::string(context) +
                ": excgrid reported a grid-level error to a caller that sets no levels"};

    case excgrid::ErrorCode::kMissingBraggSlaterRadius:
        return qcx::Refuse(refusal::kBraggSlaterRadiusMissing,
                           std::string(context) +
                               ": an atom has no tabulated Bragg-Slater radius (Z = 1..94 are "
                               "tabulated)");

    case excgrid::ErrorCode::kUnknownFunctional:
        return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                          std::string(context) + ": unknown functional"};

    // Finite grid parameters that nevertheless give radial points or weights
    // that are not finite, for example a very large radial exponent.
    case excgrid::ErrorCode::kNumericalFailure:
        return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                          std::string(context) +
                              ": the grid parameters give points or weights that are not finite"};

    // Only the open-shell remainder bounds report these two, and qcx does not
    // call them.
    case excgrid::ErrorCode::kSpinEdgeA:
    case excgrid::ErrorCode::kSpinEdgeB:
        return qcx::Error{
            qcx::ErrorCode::kInternalError,
            std::string(context) +
                ": excgrid reported a spin edge to a caller that asks for no remainder bound"};

    case excgrid::ErrorCode::kDeviceFailure:
        return qcx::Error{qcx::ErrorCode::kInternalError,
                          std::string(context) + ": excgrid could not use the GPU"};
    }

    // Unreachable for a shipped code: the switch above is exhaustive. No build
    // configuration reports a missing-enumerator warning (qcx's GCC and Clang
    // flags do not enable -Wswitch, and MSVC's C4062 is off by default;
    // measured at the 0.26.1 pin, where excgrid's three new codes compiled
    // silently into this tail), so grid/tests/xc_assembly_test.cpp maps every
    // code by name instead. The tail exists because MSVC cannot rule out an
    // out-of-range value.
    return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                      std::string(context) + ": unrecognized excgrid error code"};
}

qcx::Result<excgrid::Geometry> ToExcgridGeometry(const qcx::molecule::Molecule& molecule) {
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& coordinates =
        molecule.CoordinatesBohr();
    const std::size_t atomCount = molecule.AtomCount();

    if (coordinates.Shape()[0] != atomCount || coordinates.Shape()[1] != 3)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "ToExcgridGeometry: coordinates are not {atomCount, 3}"});
    }

    const std::vector<qcx::molecule::Atom>& atoms = molecule.Atoms();
    excgrid::Geometry geometry;
    geometry.atoms.reserve(atomCount);

    for (std::size_t atom = 0; atom < atomCount; ++atom)
    {
        geometry.atoms.push_back(excgrid::Atom{atoms[atom].atomicNumber,
                                               std::array<double, 3>{coordinates(atom, 0),
                                                                     coordinates(atom, 1),
                                                                     coordinates(atom, 2)}});
    }

    return geometry;
}

excgrid::GridParams ToExcgridParams(const XcGridSettings& settings) noexcept {
    excgrid::GridParams params;
    params.radialPoints = settings.radialPoints;
    params.angularPoints = settings.angularPoints;
    params.alpha = settings.alpha;
    params.radialExponent = settings.radialExponent;
    params.trimWeight = settings.trimWeight;
    params.blockTarget = settings.blockTarget;
    // The molecular grid of qcx has no limit for the distance either.
    params.farthestPoint = std::numeric_limits<double>::infinity();

    return params;
}

} // namespace qcx::grid
