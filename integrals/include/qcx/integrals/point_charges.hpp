#pragma once

#include "qcx/backend/tags.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

/// \file
/// External electrostatic sources for embedding: a set of point (or
/// Gaussian-smeared) charges and a uniform electric field, with the
/// one-electron matrices they add to the Hamiltonian, their classical
/// interaction with the nuclei, and the analytic derivatives of both with
/// respect to the nuclear coordinates and the charges' own positions.
///
/// Sign conventions (atomic units, electron charge -1). A source charge q at
/// C puts the potential phi(r) = q g(|r - C|) at r, with g = 1/r for a point
/// charge and g = erf(sqrt(zeta) r)/r for the normalized Gaussian of exponent
/// zeta. The electron's operator is -phi, so the matrix is
///     V_uv = -sum_k q_k <u| g_k(|r - C_k|) |v>,
/// the nuclear-attraction matrix with the nuclei replaced by the charges. A
/// uniform field F has the potential phi(r) = -F.(r - O), so the electron's
/// operator is +F.(r - O) and nucleus A's energy is -Z_A F.(R_A - O).
///
/// The charge-charge energy among the sources is not part of any quantity
/// here: it does not depend on the quantum region, and a QM/MM driver that
/// moves the charges owns it.

namespace qcx::integrals {

/// The interaction kernel g of the point-charge builder.
/// \ingroup qcx-integrals
enum class PointChargeKernel : std::uint8_t {
    kCoulomb, ///< g = 1/r (smeared to erf(sqrt(zeta) r)/r by a source's own exponent).
    kErfcAttenuated, ///< g = erfc(omega r)/r, the Ewald real-space kernel. Named, refused.
};

/// The refusal id an unbuilt kernel earns, owned by the Phase 8 cluster
/// embedding (Ewald real space); the named row is refusal::kPointChargeKernelErfc.
inline constexpr std::string_view kRefusalPointChargeKernelErfc =
    refusal::kPointChargeKernelErfc.id;

/// The refusal id of a source set that fails its own contract (lengths,
/// non-finite values, negative exponents).
inline constexpr std::string_view kRefusalPointChargeSetInvalid =
    "integrals.point-charge-set-invalid";

/// An owning, validated set of external charges: position (Bohr), charge
/// (e), and Gaussian exponent (Bohr^-2, 0 for a point charge).
/// \ingroup qcx-integrals
class PointChargeSet {
public:
    /// Validates and takes the three per-charge arrays.
    /// \param positionsBohr One position per charge, Bohr.
    /// \param charges One charge per position, e; finite.
    /// \param gaussianExponents Empty (every charge a point), or one exponent per
    /// charge, finite and >= 0 (0 is a point charge).
    /// \returns The set, or an Error naming kRefusalPointChargeSetInvalid.
    static qcx::Result<PointChargeSet> Create(std::vector<std::array<double, 3>> positionsBohr,
                                              std::vector<double> charges,
                                              std::vector<double> gaussianExponents = {});

    /// \returns The number of charges.
    std::size_t Count() const noexcept {
        return _charges.size();
    }

    /// \returns The positions, Bohr.
    std::span<const std::array<double, 3>> PositionsBohr() const noexcept {
        return _positions;
    }

    /// \returns The charges, e.
    std::span<const double> Charges() const noexcept {
        return _charges;
    }

    /// \returns One exponent per charge (0 for a point charge), Bohr^-2.
    std::span<const double> GaussianExponents() const noexcept {
        return _exponents;
    }

    /// A copy of the set with one charge moved.
    /// \param index The charge's index; must be below Count().
    /// \param positionBohr The new position, Bohr.
    /// \returns The copy with charge \p index at \p positionBohr.
    PointChargeSet WithPosition(std::size_t index, const std::array<double, 3>& positionBohr) const;

    /// \returns The FNV-1a 64-bit digest of the set's bytes: the count, then
    /// per charge its three coordinates, charge and exponent, as IEEE-754 bit
    /// patterns in that order.
    std::uint64_t Digest() const noexcept;

private:
    PointChargeSet() = default;
    std::vector<std::array<double, 3>> _positions;
    std::vector<double> _charges;
    std::vector<double> _exponents;
};

/// The point-charge builder's options.
/// \ingroup qcx-integrals
struct PointChargeOptions {
    PointChargeKernel kernel = PointChargeKernel::kCoulomb; ///< The interaction kernel.
    double attenuation = 0.0; ///< omega of kErfcAttenuated; unused by kCoulomb.
    /// Charges per Boys batch for one shell pair: the early charge summation
    /// runs inside a batch and the batches' blocks are added in order. A
    /// batch at least the charge count is one pass, bit-identical to the
    /// nuclear-attraction builder fed the same sources. Must be positive.
    std::size_t chargeBatch = 4096;
};

/// The builder's counted work.
/// \ingroup qcx-integrals
struct PointChargeCounters {
    std::size_t shellPairs = 0; ///< Canonical shell pairs walked.
    std::size_t primitivePairs = 0; ///< Primitive pairs walked.
    std::size_t exactChargeEvaluations = 0; ///< Primitive pair x charge Boys ladders.
    std::size_t boysBatches = 0; ///< Shell pair x charge batch passes.
};

/// Builds V_uv = -sum_k q_k <u| g_k(|r - C_k|) |v> over all basis functions.
/// \param molecule Molecule providing the basis centers (Bohr).
/// \param basisSet Basis set.
/// \param charges The external charges.
/// \param options Kernel and batch.
/// \param countersOut Null, or receives the counted work.
/// \returns The n x n matrix, or an Error: qcx::integrals::refusal::kPointChargeKernelErfc
/// for the named but unbuilt kernel, kInvalidArgument for a zero batch.
/// \ingroup qcx-integrals
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> BuildPointChargeMatrix(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const PointChargeSet& charges,
    const PointChargeOptions& options = {},
    PointChargeCounters* countersOut = nullptr);

/// The derivatives of Tr(D V) at a fixed density.
/// \ingroup qcx-integrals
struct PointChargeGradient {
    /// d Tr(D V)/dR over the basis centers, 3N entries atom-major, Hartree/Bohr.
    Eigen::VectorXd nuclearGradient;
    /// d Tr(D V)/dC over the charges' positions, 3K entries charge-major.
    Eigen::VectorXd chargeGradient;
    /// The contraction Tr(D V) itself, Hartree.
    double contraction = 0.0;
};

/// The analytic derivatives of Tr(D V) with respect to the basis centers and
/// the charge positions, through the derivative tier's nuclear-attraction
/// walk with the charges as operator centers that carry no shell.
/// \param molecule Molecule providing the basis centers (Bohr).
/// \param basisSet Basis set.
/// \param charges The external charges.
/// \param density The spin-summed density D (n x n).
/// \param options Kernel (kCoulomb only).
/// \returns The derivatives, or an Error.
/// \ingroup qcx-integrals
qcx::Result<PointChargeGradient> ComputePointChargeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const PointChargeSet& charges,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const PointChargeOptions& options = {});

/// The classical interaction of the nuclei with the external charges.
/// \ingroup qcx-integrals
struct PointChargeNuclearInteraction {
    double energy = 0.0; ///< sum_A sum_k Z_A q_k g_k(|R_A - C_k|), Hartree.
    Eigen::VectorXd nuclearGradient; ///< dE/dR_A, 3N.
    Eigen::VectorXd chargeGradient; ///< dE/dC_k, 3K.
};

/// The nuclei-charges energy and its two gradients, closed form.
/// \param molecule The nuclei.
/// \param charges The external charges.
/// \returns The interaction, or an Error (kInvalidArgument) when a point charge
/// sits on a nucleus.
/// \ingroup qcx-integrals
qcx::Result<PointChargeNuclearInteraction> ComputePointChargeNuclearInteraction(
    const qcx::molecule::Molecule& molecule, const PointChargeSet& charges);

/// A uniform external electric field and the origin its potential is zero
/// at. Both are explicit: the origin moves the energy of a charged system.
/// \ingroup qcx-integrals
struct UniformField {
    std::array<double, 3> fieldAu{}; ///< F, atomic units (Hartree / (e Bohr)).
    std::array<double, 3> originBohr{}; ///< O, Bohr.
};

/// Builds V_uv = sum_d F_d <u| r_d - O_d |v>.
/// \param molecule Molecule providing the basis centers (Bohr).
/// \param basisSet Basis set.
/// \param field The field.
/// \returns The n x n matrix, or an Error.
/// \ingroup qcx-integrals
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> BuildUniformFieldMatrix(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const UniformField& field);

/// The derivatives of Tr(D V_F) and of the nuclei's field energy.
/// \ingroup qcx-integrals
struct UniformFieldGradient {
    Eigen::VectorXd electronicGradient; ///< d Tr(D V_F)/dR, 3N.
    Eigen::VectorXd nuclearGradient; ///< d(-sum_A Z_A F.(R_A - O))/dR = -Z_A F, 3N.
    double contraction = 0.0; ///< Tr(D V_F), Hartree.
    double nuclearEnergy = 0.0; ///< -sum_A Z_A F.(R_A - O), Hartree.
};

/// The field term's analytic gradient: the dipole integrals' basis-center
/// derivatives through the derivative tier's raised E tables, and the
/// nuclei's closed-form term.
/// \param molecule Molecule providing the basis centers (Bohr).
/// \param basisSet Basis set.
/// \param field The field.
/// \param density The spin-summed density D (n x n).
/// \returns The derivatives, or an Error.
/// \ingroup qcx-integrals
qcx::Result<UniformFieldGradient> ComputeUniformFieldGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const UniformField& field,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density);

/// The nuclei's energy in the field, -sum_A Z_A F.(R_A - O).
/// \param molecule The nuclei.
/// \param field The field.
/// \returns The energy, Hartree.
/// \ingroup qcx-integrals
double UniformFieldNuclearEnergy(const qcx::molecule::Molecule& molecule,
                                 const UniformField& field);

} // namespace qcx::integrals
