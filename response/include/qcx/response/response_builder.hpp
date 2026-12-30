#pragma once

/// \file
/// The two-electron builders a response action runs on.
///
/// Every paired operator asks for the same thing: J and K of a batch of
/// densities, symmetric, antisymmetric or neither. This header gives that
/// question one interface and answers it with the builder families the SCF
/// has: the direct one, density fitting for either half, the multipole
/// Coulomb half, and the LinK and semi-numerical exchange halves.
///
/// The response must use the approximation of its reference. The derivative of
/// a fitted energy is the fitted response, and a mixture has no energy it is
/// the derivative of. So a builder is chosen by its two families, and each
/// family runs the integrals code of the matching Fock builder.
///
/// Convention (jk_many.hpp): J(P)_mn = sum (mn|ls) P_ls and
/// K(P)_mn = sum (ml|ns) P_ls, without factors of two.

#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/qfmm_fock_build.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/snk_exchange.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::response {

/// \ingroup qcx-response
/// How the Coulomb matrix of a response density is built.
enum class ResponseCoulomb : std::uint8_t {
    kDirect = 0, ///< Exact four-index integrals.
    kRiJ = 1, ///< Density fitting.
    kQfmm = 2, ///< Exact near field and multipole far field.
};

/// \ingroup qcx-response
/// How the exchange matrix of a response density is built.
enum class ResponseExchange : std::uint8_t {
    kDirect = 0, ///< Exact four-index integrals with the quartet screen.
    kLink = 1, ///< Exact four-index integrals with the LinK candidate walk.
    kRiK = 2, ///< Density fitting.
    kSnK = 3, ///< Semi-numerical exchange on a grid.
};

/// \param family The Coulomb family.
/// \returns Its record word: "direct", "ri_j" or "qfmm".
/// \ingroup qcx-response
std::string_view ToString(ResponseCoulomb family) noexcept;

/// \param family The exchange family.
/// \returns Its record word: "direct", "link", "ri_k" or "sn_k".
/// \ingroup qcx-response
std::string_view ToString(ResponseExchange family) noexcept;

/// \ingroup qcx-response
/// Counted work of a builder since it was made. All counts repeat exactly;
/// only the two times do not.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponseBuilderWork {
    std::size_t calls = 0; ///< Build calls.
    std::size_t coulombDensities = 0; ///< Coulomb matrices built.
    std::size_t exchangeDensities = 0; ///< Exchange matrices built.
    std::size_t quartets = 0; ///< Four-index blocks evaluated, both halves.
    std::size_t fittedElements = 0; ///< Three-index elements contracted by RI-J and RI-K.
    std::size_t factorColumns = 0; ///< Columns of the density factors that RI-K contracted.
    std::size_t gridPotentialBlocks = 0; ///< Potential blocks evaluated by sn-K.
    double coulombSeconds = 0.0; ///< Wall time of separate Coulomb passes.
    double exchangeSeconds = 0.0; ///< Wall time of exchange passes; holds a joint pass whole.
};

/// \ingroup qcx-response
/// What a response builder is made of.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponseBuilderOptions {
    ResponseCoulomb coulomb = ResponseCoulomb::kDirect; ///< The Coulomb family.
    ResponseExchange exchange = ResponseExchange::kDirect; ///< The exchange family.
    /// The screening preset of the four-index parts.
    integrals::AccuracyPreset accuracy = integrals::AccuracyPreset::kNormal;
    bool useDensityScreening = true; ///< Quartets are screened by the density.
    bool usePerElementScreening = true; ///< The screen is repeated per shell block.
    std::size_t maxBatchBytes = 512 * 1024 * 1024; ///< Batch cap of the integral code.
    std::size_t maxParallelChunks = 0; ///< Parallel split: 0 automatic, 1 serial.
    /// The auxiliary basis of RI-J; needed for kRiJ unless sharedRiJ is given.
    /// Used during creation only.
    const qcx::basisset::BasisSet* coulombAuxiliary = nullptr;
    /// The auxiliary basis of RI-K; needed for kRiK. RI-J on the same basis then
    /// uses the same three-index tensor. Used during creation only.
    const qcx::basisset::BasisSet* exchangeAuxiliary = nullptr;
    /// A fitted builder that already exists, normally the one of the SCF. Not
    /// owned; it must outlive the response builder.
    const integrals::RiJkFockBuilder* sharedRiJ = nullptr;
    /// Metric floor and memory budget of the fitted parts; the other fields are
    /// taken from this struct.
    double metricFloorEpsilon = 1e-10;
    qcx::memory::WorkspaceBudget* workspaceBudget = nullptr; ///< Null: no budget.
    integrals::QfmmOptions qfmm; ///< Settings of kQfmm; its accuracy is replaced by the one here.
    /// The grid of kSnK. It is copied, and must be the grid of the reference.
    const integrals::SnkGrid* snkGrid = nullptr;
    integrals::SnkOptions snk; ///< Fit and screens of kSnK.
};

/// \ingroup qcx-response
/// Builds J and K for batches of response densities.
///
/// An object may be used by one thread at a time; the builders inside run
/// parallel themselves.
class ResponseBuilder {
public:
    virtual ~ResponseBuilder() = default;

    /// Builds the requested matrices.
    /// \param requests One to 32 densities, as for DirectJkFockBuilder::BuildJkMany.
    /// J of a density depends on its symmetric part alone.
    /// \param exchangeKernel The kernel of the exchange part, or null for 1/r.
    /// Any other kernel is served by direct exchange only.
    /// \returns The matrices in request order with the counters of the four-index
    /// parts, or an Error: `response.builder-kernel-unserved`, or the error of the
    /// integral code.
    [[nodiscard]] virtual qcx::Result<integrals::JkManyResult> Build(
        std::span<const integrals::JkRequest> requests,
        const integrals::TwoElectronKernel* exchangeKernel) const = 0;

    /// \returns The Coulomb family.
    [[nodiscard]] virtual ResponseCoulomb Coulomb() const noexcept = 0;

    /// \returns The exchange family.
    [[nodiscard]] virtual ResponseExchange Exchange() const noexcept = 0;

    /// \returns The number of basis functions.
    [[nodiscard]] virtual std::size_t NumBasisFunctions() const noexcept = 0;

    /// \returns The counted work since creation.
    [[nodiscard]] virtual ResponseBuilderWork Work() const noexcept = 0;
};

/// Makes a response builder for a pair of families.
/// \param molecule The molecule, coordinates in Bohr. Used by kSnK afterwards, so
/// it must outlive the builder.
/// \param basisSet The orbital basis; the same lifetime as \p molecule.
/// \param options The families and their settings.
/// \returns The builder, or an Error: `response.builder-auxiliary-absent` or
/// `response.builder-snk-grid-absent` when a family lacks its input; the error of
/// the integral code otherwise.
/// \ingroup qcx-response
qcx::Result<std::shared_ptr<const ResponseBuilder>> CreateResponseBuilder(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const ResponseBuilderOptions& options = {});

} // namespace qcx::response
