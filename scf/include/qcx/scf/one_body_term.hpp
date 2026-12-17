#pragma once

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/point_charges.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/scf/refusals.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

/// \file
/// One-electron terms added to the Hamiltonian: the seam an external
/// potential (point charges, a uniform field, later a continuum) enters the
/// SCF, the gradient and the response through.
///
/// The invariant the list keeps: a term is assembled into the Hamiltonian of
/// every SCF iteration and into the gradient exactly once. The SCF side
/// assembles the list into the core Hamiltonian (AssembleCoreHamiltonian)
/// and the assembly carries the list's digest; the reference the gradient
/// differentiates carries that digest, and the gradient refuses by name a
/// list whose digest is not the reference's. So a term present in one and
/// absent from the other cannot reach a number.
///
/// Matrices cross the seam as n x n symmetric matrices in a flat span of
/// n * n doubles; for a symmetric matrix row- and column-major coincide.

namespace qcx::scf {

/// Refused: a density-dependent term in the Phase 2 SCF, which assembles
/// static terms only. Owned by Phase 8 (the continuum models). The id of
/// refusal::kOneBodyTermDensityDependent; kept as a source-compatible alias.
inline constexpr std::string_view kRefusalOneBodyDensityDependent =
    refusal::kOneBodyTermDensityDependent.id;

/// Refused: a response consumer given a term that does not state its
/// response operator. The id of refusal::kOneBodyTermResponseUnstated; kept as
/// a source-compatible alias.
inline constexpr std::string_view kRefusalOneBodyResponseUnstated =
    refusal::kOneBodyTermResponseUnstated.id;

/// Refused: the same term (name and digest) added to one list twice, which
/// would count it twice. The id of refusal::kOneBodyTermDuplicate; kept as a
/// source-compatible alias.
inline constexpr std::string_view kRefusalOneBodyDuplicate = refusal::kOneBodyTermDuplicate.id;

/// Refused: a term call whose arguments do not fit the term (a matrix or a
/// gradient span of the wrong length). The id of
/// refusal::kOneBodyTermShape; kept as a source-compatible alias.
inline constexpr std::string_view kRefusalOneBodyShape = refusal::kOneBodyTermShape.id;

/// How a term's operator depends on the density.
/// \ingroup qcx-scf
enum class OneBodyDependence : std::uint8_t {
    kStatic, ///< V does not depend on the density (external charges and fields).
    kDensityDependent, ///< V[D] is rebuilt every SCF iteration (a continuum model).
};

/// What a term contributes to a linear-response (CPHF/CPKS/TDDFT) operator.
/// \ingroup qcx-scf
enum class OneBodyResponse : std::uint8_t {
    kNone, ///< V'[D1] = 0 exactly: a static term adds nothing to the operator.
    kLinear, ///< The term states V'[D1] through AddResponse.
    kUnstated, ///< The term cannot state it; a response consumer refuses it by name.
};

/// What a response evaluation is for: a static (coupled-perturbed) solve or a
/// frequency-dependent one (TDDFT), with the frequency in Hartree. A term whose
/// V'[D1] depends on the frequency (a continuum model) reads it here; a static
/// term ignores it.
/// \ingroup qcx-scf
struct OneBodyResponseContext {
    /// The regime a response evaluation runs in.
    enum class Regime : std::uint8_t {
        kStatic, ///< The coupled-perturbed solve at zero frequency.
        kFrequencyDependent, ///< A frequency-dependent solve (TDDFT).
    };

    Regime regime = Regime::kStatic; ///< The regime.
    double frequency = 0.0; ///< Hartree; zero on the static regime.
};

/// What a term sees: the run's molecule and basis, and the density when one
/// exists. Non-owning.
/// \ingroup qcx-scf
struct OneBodyContext {
    const qcx::molecule::Molecule* molecule = nullptr; ///< The nuclei and basis centers.
    const qcx::basisset::BasisSet* basisSet = nullptr; ///< The AO basis.
    std::size_t numBasisFunctions = 0; ///< n.
    /// The alpha density, n x n, or empty during the static assembly.
    std::span<const double> densityAlpha;
    /// The beta density, n x n, or empty during the static assembly. For a
    /// restricted reference both spans carry D / 2.
    std::span<const double> densityBeta;
    std::size_t iteration = 0; ///< The SCF iteration (0 for the static assembly).
};

/// A term's energy at one density, split so the SCF's own trace is not
/// counted twice.
/// \ingroup qcx-scf
struct OneBodyEnergy {
    double electronic = 0.0; ///< Tr(V D) (a continuum: its electronic functional), Hartree.
    double constant = 0.0; ///< The density-free part (nuclei in the external potential).
};

/// A one-electron operator added to the Hamiltonian, with its energy,
/// gradient and response hooks. This is the final Phase 2 signature.
/// \ingroup qcx-scf
class OneBodyTerm {
public:
    OneBodyTerm() = default;
    OneBodyTerm(const OneBodyTerm&) = delete;
    OneBodyTerm& operator=(const OneBodyTerm&) = delete;
    OneBodyTerm(OneBodyTerm&&) = delete;
    OneBodyTerm& operator=(OneBodyTerm&&) = delete;
    virtual ~OneBodyTerm() = default;

    /// \returns The term's name, unique within a list ("point-charges", "uniform-field").
    virtual std::string_view Name() const noexcept = 0;

    /// \returns Whether V depends on the density.
    virtual OneBodyDependence Dependence() const noexcept = 0;

    /// \returns What the term contributes to a response operator.
    virtual OneBodyResponse Response() const noexcept = 0;

    /// \returns A digest of every parameter the term's numbers depend on.
    virtual std::uint64_t Digest() const noexcept = 0;

    /// \returns The number of the term's own coordinates (3 per point charge).
    virtual std::size_t ExternalCoordinateCount() const noexcept = 0;

    /// fock += V (spin-independent: added once to each spin's Fock).
    /// \param context The molecule, basis and (for a density-dependent term) density.
    /// \param fock n x n.
    /// \returns Nothing, or an Error.
    virtual qcx::Result<void> AddFock(const OneBodyContext& context, std::span<double> fock) = 0;

    /// \param context The molecule, basis and density.
    /// \returns The term's energy at the context's density.
    virtual qcx::Result<OneBodyEnergy> Energy(const OneBodyContext& context) = 0;

    /// gradient += dE_term/dR for the 3N nuclear coordinates at fixed
    /// density (the Hellmann-Feynman and basis-center parts; the orbital
    /// response enters the caller's energy-weighted term through the Fock
    /// matrix that includes V), and externalGradient += dE_term/dX for the
    /// term's own coordinates.
    /// \param context The molecule, basis and density.
    /// \param nuclearGradient 3N.
    /// \param externalGradient ExternalCoordinateCount().
    /// \returns Nothing, or an Error.
    virtual qcx::Result<void> AddGradient(const OneBodyContext& context,
                                          std::span<double> nuclearGradient,
                                          std::span<double> externalGradient) = 0;

    /// fockResponses_k += V'[D_k] for `count` perturbed densities, each n x n,
    /// vector-major. A kNone term adds nothing and returns success.
    /// \param count The number of perturbed densities.
    /// \param perturbedDensities count * n * n.
    /// \param fockResponses count * n * n.
    /// \returns Nothing, or an Error.
    virtual qcx::Result<void> AddResponse(const OneBodyResponseContext& context,
                                          std::size_t count,
                                          std::span<const double> perturbedDensities,
                                          std::span<double> fockResponses) = 0;
};

/// The ordered list of a run's terms. Copying shares the terms.
/// \ingroup qcx-scf
class OneBodyTermList {
public:
    /// Appends a term.
    /// \param term The term (not null).
    /// \returns Nothing, or the refusal qcx::scf::refusal::kOneBodyTermDuplicate for a
    /// term already present.
    qcx::Result<void> Add(std::shared_ptr<OneBodyTerm> term);

    /// \returns The terms, in list order.
    std::span<const std::shared_ptr<OneBodyTerm>> Terms() const noexcept {
        return _terms;
    }

    /// \returns True when the list holds no term.
    bool Empty() const noexcept {
        return _terms.empty();
    }

    /// \returns 0 for an empty list, else the FNV-1a digest of every term's
    /// name and digest in list order.
    std::uint64_t Digest() const noexcept;

    /// \returns The sum of the terms' external coordinate counts.
    std::size_t ExternalCoordinateCount() const noexcept;

    /// \returns The term names, comma-separated, in list order.
    std::string Names() const;

private:
    std::vector<std::shared_ptr<OneBodyTerm>> _terms;
};

/// The SCF's Hamiltonian with the static terms added, and the receipt the
/// gradient checks.
/// \ingroup qcx-scf
struct OneBodyAssembly {
    Eigen::MatrixXd hamiltonian; ///< H = T + V_nuc + sum_terms V.
    Eigen::MatrixXd termMatrix; ///< sum_terms V alone (zero for an empty list).
    double constantEnergy = 0.0; ///< sum_terms of the density-free energies.
    std::uint64_t digest = 0; ///< The list's Digest() at assembly.
    std::string names; ///< The list's Names() at assembly.
};

/// Adds every term of the list to the core Hamiltonian, once.
/// An empty list returns the core Hamiltonian unchanged, bit for bit.
/// \param molecule The molecule the core Hamiltonian was built for.
/// \param basisSet Its basis.
/// \param coreHamiltonian H = T + V_nuc (n x n).
/// \param terms The terms.
/// \returns The assembly, or an Error: qcx::scf::refusal::kOneBodyTermDensityDependent for a
/// density-dependent term (owned by Phase 8).
/// \ingroup qcx-scf
qcx::Result<OneBodyAssembly> AssembleCoreHamiltonian(const qcx::molecule::Molecule& molecule,
                                                     const qcx::basisset::BasisSet& basisSet,
                                                     const Eigen::MatrixXd& coreHamiltonian,
                                                     const OneBodyTermList& terms);

/// The admission check of a response consumer: every term states its
/// response operator.
/// \param terms The terms.
/// \returns Nothing, or the refusal qcx::scf::refusal::kOneBodyTermResponseUnstated naming the
/// term.
/// \ingroup qcx-scf
qcx::Result<void> CheckOneBodyResponseAdmission(const OneBodyTermList& terms);

/// Adds every kLinear term's V'[D_k] to the response Focks (CheckOneBodyResponseAdmission first).
/// \param terms The terms.
/// \param count The number of perturbed densities.
/// \param perturbedDensities count * n * n.
/// \param fockResponses count * n * n.
/// \returns Nothing, or an Error.
/// \ingroup qcx-scf
qcx::Result<void> AddOneBodyResponses(const OneBodyTermList& terms,
                                      const OneBodyResponseContext& context,
                                      std::size_t count,
                                      std::span<const double> perturbedDensities,
                                      std::span<double> fockResponses);

/// External point charges as a static term: V = the point-charge matrix,
/// constant = the nuclei-charges energy, external coordinates = the charges'
/// positions. The charges' mutual energy is not included (point_charges.hpp).
/// \ingroup qcx-scf
class PointChargeTerm final : public OneBodyTerm {
public:
    /// \param charges The charges.
    /// \param options The builder's kernel and batch (kErfcAttenuated is refused at use).
    /// \returns The term.
    static std::shared_ptr<PointChargeTerm> Create(qcx::integrals::PointChargeSet charges,
                                                   qcx::integrals::PointChargeOptions options = {});

    /// \returns "point-charges".
    std::string_view Name() const noexcept override {
        return "point-charges";
    }

    /// \returns kStatic.
    OneBodyDependence Dependence() const noexcept override {
        return OneBodyDependence::kStatic;
    }

    /// \returns kNone: V does not depend on the density.
    OneBodyResponse Response() const noexcept override {
        return OneBodyResponse::kNone;
    }

    /// \returns The charge set's digest mixed with the kernel.
    std::uint64_t Digest() const noexcept override;

    /// \returns 3 per charge.
    std::size_t ExternalCoordinateCount() const noexcept override {
        return 3 * _charges.Count();
    }

    /// \copydoc OneBodyTerm::AddFock
    qcx::Result<void> AddFock(const OneBodyContext& context, std::span<double> fock) override;

    /// \copydoc OneBodyTerm::Energy
    qcx::Result<OneBodyEnergy> Energy(const OneBodyContext& context) override;

    /// \copydoc OneBodyTerm::AddGradient
    qcx::Result<void> AddGradient(const OneBodyContext& context,
                                  std::span<double> nuclearGradient,
                                  std::span<double> externalGradient) override;

    /// \copydoc OneBodyTerm::AddResponse
    qcx::Result<void> AddResponse(const OneBodyResponseContext& context,
                                  std::size_t count,
                                  std::span<const double> perturbedDensities,
                                  std::span<double> fockResponses) override;

    /// \returns The charges.
    const qcx::integrals::PointChargeSet& Charges() const noexcept {
        return _charges;
    }

private:
    PointChargeTerm(qcx::integrals::PointChargeSet charges,
                    qcx::integrals::PointChargeOptions options) :
        _charges(std::move(charges)), _options(options) {}

    qcx::integrals::PointChargeSet _charges;
    qcx::integrals::PointChargeOptions _options;
};

/// A uniform electric field as a static term: V = F.(r - O), constant =
/// -sum_A Z_A F.(R_A - O); it has no external coordinates.
/// \ingroup qcx-scf
class UniformFieldTerm final : public OneBodyTerm {
public:
    /// \param field The field and its origin.
    /// \returns The term.
    static std::shared_ptr<UniformFieldTerm> Create(qcx::integrals::UniformField field);

    /// \returns "uniform-field".
    std::string_view Name() const noexcept override {
        return "uniform-field";
    }

    /// \returns kStatic.
    OneBodyDependence Dependence() const noexcept override {
        return OneBodyDependence::kStatic;
    }

    /// \returns kNone.
    OneBodyResponse Response() const noexcept override {
        return OneBodyResponse::kNone;
    }

    /// \returns The digest of the field and origin.
    std::uint64_t Digest() const noexcept override;

    /// \returns 0.
    std::size_t ExternalCoordinateCount() const noexcept override {
        return 0;
    }

    /// \copydoc OneBodyTerm::AddFock
    qcx::Result<void> AddFock(const OneBodyContext& context, std::span<double> fock) override;

    /// \copydoc OneBodyTerm::Energy
    qcx::Result<OneBodyEnergy> Energy(const OneBodyContext& context) override;

    /// \copydoc OneBodyTerm::AddGradient
    qcx::Result<void> AddGradient(const OneBodyContext& context,
                                  std::span<double> nuclearGradient,
                                  std::span<double> externalGradient) override;

    /// \copydoc OneBodyTerm::AddResponse
    qcx::Result<void> AddResponse(const OneBodyResponseContext& context,
                                  std::size_t count,
                                  std::span<const double> perturbedDensities,
                                  std::span<double> fockResponses) override;

private:
    explicit UniformFieldTerm(qcx::integrals::UniformField field) : _field(field) {}

    qcx::integrals::UniformField _field;
};

} // namespace qcx::scf
