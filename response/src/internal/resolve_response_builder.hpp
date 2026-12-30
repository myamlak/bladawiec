#pragma once

/// \file
/// The builder an operator works with, from its options.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/response_builder.hpp"

#include <cstddef>
#include <memory>

namespace qcx::response::internal {

/// \param molecule The molecule.
/// \param basisSet The orbital basis.
/// \param options The operator's options.
/// \param numBasis The basis count of the reference blocks.
/// \returns The builder of the options, or a new one; an Error when the options name
/// two builders or the counts differ.
inline qcx::Result<std::shared_ptr<const ResponseBuilder>> ResolveResponseBuilder(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const DirectPairedResponseOptions& options,
    std::size_t numBasis) {
    std::shared_ptr<const ResponseBuilder> builder = options.builder;

    if (builder != nullptr && options.fittedBuilder != nullptr)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "paired response: the options name a builder and a fitted builder"});
    }

    if (builder == nullptr)
    {
        ResponseBuilderOptions made;
        made.accuracy = options.accuracy;
        made.useDensityScreening = options.useDensityScreening;
        made.usePerElementScreening = options.usePerElementScreening;
        made.maxBatchBytes = options.maxBatchBytes;
        made.maxParallelChunks = options.maxParallelChunks;

        if (options.fittedBuilder != nullptr)
        {
            made.coulomb = ResponseCoulomb::kRiJ;
            made.sharedRiJ = options.fittedBuilder;
        }

        auto created = CreateResponseBuilder(molecule, basisSet, made);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        builder = std::move(*created);
    }

    if (builder->NumBasisFunctions() != numBasis)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "paired response: the builder's basis count is not the reference's"});
    }

    return builder;
}

} // namespace qcx::response::internal
