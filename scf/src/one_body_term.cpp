// The one-body term list, its assembly into the core Hamiltonian, and the
// two static Phase 2 terms (one_body_term.hpp).

#include "qcx/scf/one_body_term.hpp"

#include "qcx/memory/tensor.hpp"
#include "qcx/scf/refusals.hpp"

#include <bit>
#include <utility>

namespace qcx::scf {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

void Mix(std::uint64_t& hash, std::uint64_t word) {
    for (int byte = 0; byte < 8; ++byte)
    {
        hash ^= (word >> (8 * byte)) & 0xffU;
        hash *= 0x100000001b3ULL;
    }
}

void MixText(std::uint64_t& hash, std::string_view text) {
    Mix(hash, static_cast<std::uint64_t>(text.size()));

    for (const char c : text)
    {
        Mix(hash, static_cast<std::uint64_t>(static_cast<unsigned char>(c)));
    }
}

qcx::Result<void> CheckContext(const OneBodyContext& context, std::string_view term) {
    if (context.molecule == nullptr || context.basisSet == nullptr)
    {
        return std::unexpected(qcx::Refuse(refusal::kOneBodyTermShape,
                                           std::string(refusal::kOneBodyTermShape.id) + ": term '" +
                                               std::string(term) +
                                               "' was called without a molecule and basis"));
    }

    return {};
}

qcx::Result<void> CheckLength(std::span<const double> values,
                              std::size_t expected,
                              std::string_view term,
                              std::string_view what) {
    if (values.size() != expected)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kOneBodyTermShape,
            std::string(refusal::kOneBodyTermShape.id) + ": term '" + std::string(term) +
                "' expects " + std::to_string(expected) + " entries of " + std::string(what) +
                ", the call carries " + std::to_string(values.size())));
    }

    return {};
}

/// The spin-summed density of a context, as the tensor the integral walks read.
qcx::Result<CpuTensor2> TotalDensity(const OneBodyContext& context, std::string_view term) {
    const std::size_t n = context.numBasisFunctions;
    auto alpha = CheckLength(context.densityAlpha, n * n, term, "alpha density");

    if (!alpha.has_value())
    {
        return std::unexpected(alpha.error());
    }

    auto beta = CheckLength(context.densityBeta, n * n, term, "beta density");

    if (!beta.has_value())
    {
        return std::unexpected(beta.error());
    }

    auto density = CpuTensor2::Create({n, n});

    if (!density.has_value())
    {
        return std::unexpected(density.error());
    }

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            (*density)(row, column) =
                context.densityAlpha[row * n + column] + context.densityBeta[row * n + column];
        }
    }

    density->MarkHostDirty();
    return std::move(*density);
}

double Trace(const CpuTensor2& density, const CpuTensor2& matrix) {
    const std::size_t n = density.Shape()[0];
    double sum = 0.0;

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            sum += density(row, column) * matrix(row, column);
        }
    }

    return sum;
}

qcx::Result<void> AddMatrix(const CpuTensor2& matrix,
                            std::span<double> fock,
                            std::size_t n,
                            std::string_view term) {
    auto length = CheckLength(fock, n * n, term, "Fock matrix");

    if (!length.has_value())
    {
        return std::unexpected(length.error());
    }

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            fock[row * n + column] += matrix(row, column);
        }
    }

    return {};
}

} // namespace

qcx::Result<void> OneBodyTermList::Add(std::shared_ptr<OneBodyTerm> term) {
    if (term == nullptr)
    {
        return std::unexpected(qcx::Refuse(refusal::kOneBodyTermShape,
                                           std::string(refusal::kOneBodyTermShape.id) +
                                               ": a null term cannot be added"));
    }

    for (const auto& present : _terms)
    {
        if (present->Name() == term->Name())
        {
            return std::unexpected(qcx::Refuse(
                refusal::kOneBodyTermDuplicate,
                std::string(refusal::kOneBodyTermDuplicate.id) + ": a term named '" +
                    std::string(term->Name()) +
                    "' is already in the list; merge its sources into one term so it is "
                    "counted once"));
        }
    }

    _terms.push_back(std::move(term));
    return {};
}

std::uint64_t OneBodyTermList::Digest() const noexcept {
    if (_terms.empty())
    {
        return 0;
    }

    std::uint64_t hash = 0xcbf29ce484222325ULL;

    for (const auto& term : _terms)
    {
        MixText(hash, term->Name());
        Mix(hash, term->Digest());
    }

    // 0 is the empty list's digest; a non-empty list never collides with it.
    return hash == 0 ? 1 : hash;
}

std::size_t OneBodyTermList::ExternalCoordinateCount() const noexcept {
    std::size_t count = 0;

    for (const auto& term : _terms)
    {
        count += term->ExternalCoordinateCount();
    }

    return count;
}

std::string OneBodyTermList::Names() const {
    std::string names;

    for (const auto& term : _terms)
    {
        if (!names.empty())
        {
            names += ",";
        }

        names += term->Name();
    }

    return names;
}

qcx::Result<OneBodyAssembly> AssembleCoreHamiltonian(const qcx::molecule::Molecule& molecule,
                                                     const qcx::basisset::BasisSet& basisSet,
                                                     const Eigen::MatrixXd& coreHamiltonian,
                                                     const OneBodyTermList& terms) {
    const std::size_t n = static_cast<std::size_t>(coreHamiltonian.rows());
    OneBodyAssembly assembly;
    assembly.digest = terms.Digest();
    assembly.names = terms.Names();

    if (terms.Empty())
    {
        // The legacy Hamiltonian, untouched: no addition of a zero matrix.
        assembly.hamiltonian = coreHamiltonian;
        assembly.termMatrix = Eigen::MatrixXd::Zero(coreHamiltonian.rows(), coreHamiltonian.cols());
        return assembly;
    }

    OneBodyContext context;
    context.molecule = &molecule;
    context.basisSet = &basisSet;
    context.numBasisFunctions = n;
    std::vector<double> termMatrix(n * n, 0.0);

    for (const auto& term : terms.Terms())
    {
        if (term->Dependence() == OneBodyDependence::kDensityDependent)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kOneBodyTermDensityDependent,
                std::string(refusal::kOneBodyTermDensityDependent.id) + ": term '" +
                    std::string(term->Name()) +
                    "' depends on the density; the Phase 2 SCF assembles static terms into the "
                    "core Hamiltonian only, and the per-iteration call is owned by Phase 8"));
        }

        auto added = term->AddFock(context, termMatrix);

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }

        auto energy = term->Energy(context);

        if (!energy.has_value())
        {
            return std::unexpected(energy.error());
        }

        assembly.constantEnergy += energy->constant;
    }

    assembly.termMatrix = Eigen::Map<const Eigen::MatrixXd>(
        termMatrix.data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    assembly.hamiltonian = coreHamiltonian + assembly.termMatrix;
    return assembly;
}

qcx::Result<void> CheckOneBodyResponseAdmission(const OneBodyTermList& terms) {
    for (const auto& term : terms.Terms())
    {
        if (term->Response() == OneBodyResponse::kUnstated)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kOneBodyTermResponseUnstated,
                std::string(refusal::kOneBodyTermResponseUnstated.id) + ": term '" +
                    std::string(term->Name()) +
                    "' does not state its contribution to the response operator, so a response "
                    "solved without it would describe another Hamiltonian"));
        }
    }

    return {};
}

qcx::Result<void> AddOneBodyResponses(const OneBodyTermList& terms,
                                      const OneBodyResponseContext& context,
                                      std::size_t count,
                                      std::span<const double> perturbedDensities,
                                      std::span<double> fockResponses) {
    auto admitted = CheckOneBodyResponseAdmission(terms);

    if (!admitted.has_value())
    {
        return std::unexpected(admitted.error());
    }

    for (const auto& term : terms.Terms())
    {
        if (term->Response() != OneBodyResponse::kLinear)
        {
            continue;
        }

        auto added = term->AddResponse(context, count, perturbedDensities, fockResponses);

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    }

    return {};
}

// The set is moved into the term, not copied for the call.
// NOLINTBEGIN(performance-unnecessary-value-param)
std::shared_ptr<PointChargeTerm> PointChargeTerm::Create(
    qcx::integrals::PointChargeSet charges, qcx::integrals::PointChargeOptions options) {
    return std::shared_ptr<PointChargeTerm>(new PointChargeTerm(std::move(charges), options));
}

// NOLINTEND(performance-unnecessary-value-param)

std::uint64_t PointChargeTerm::Digest() const noexcept {
    std::uint64_t hash = _charges.Digest();
    Mix(hash, static_cast<std::uint64_t>(_options.kernel));
    Mix(hash, std::bit_cast<std::uint64_t>(_options.attenuation));
    return hash;
}

qcx::Result<void> PointChargeTerm::AddFock(const OneBodyContext& context, std::span<double> fock) {
    auto checked = CheckContext(context, Name());

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    auto matrix = qcx::integrals::BuildPointChargeMatrix(
        *context.molecule, *context.basisSet, _charges, _options);

    if (!matrix.has_value())
    {
        return std::unexpected(matrix.error());
    }

    return AddMatrix(*matrix, fock, context.numBasisFunctions, Name());
}

qcx::Result<OneBodyEnergy> PointChargeTerm::Energy(const OneBodyContext& context) {
    auto checked = CheckContext(context, Name());

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    auto interaction =
        qcx::integrals::ComputePointChargeNuclearInteraction(*context.molecule, _charges);

    if (!interaction.has_value())
    {
        return std::unexpected(interaction.error());
    }

    OneBodyEnergy energy;
    energy.constant = interaction->energy;

    if (!context.densityAlpha.empty())
    {
        auto density = TotalDensity(context, Name());

        if (!density.has_value())
        {
            return std::unexpected(density.error());
        }

        auto matrix = qcx::integrals::BuildPointChargeMatrix(
            *context.molecule, *context.basisSet, _charges, _options);

        if (!matrix.has_value())
        {
            return std::unexpected(matrix.error());
        }

        energy.electronic = Trace(*density, *matrix);
    }

    return energy;
}

// The nuclear and the external gradients are positional, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
qcx::Result<void> PointChargeTerm::AddGradient(const OneBodyContext& context,
                                               std::span<double> nuclearGradient,
                                               std::span<double> externalGradient) {
    auto checked = CheckContext(context, Name());

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    const std::size_t atoms = context.molecule->AtomCount();
    auto nuclearLength = CheckLength(nuclearGradient, 3 * atoms, Name(), "nuclear gradient");

    if (!nuclearLength.has_value())
    {
        return std::unexpected(nuclearLength.error());
    }

    auto externalLength =
        CheckLength(externalGradient, ExternalCoordinateCount(), Name(), "external gradient");

    if (!externalLength.has_value())
    {
        return std::unexpected(externalLength.error());
    }

    auto density = TotalDensity(context, Name());

    if (!density.has_value())
    {
        return std::unexpected(density.error());
    }

    auto electronic = qcx::integrals::ComputePointChargeGradient(
        *context.molecule, *context.basisSet, _charges, *density, _options);

    if (!electronic.has_value())
    {
        return std::unexpected(electronic.error());
    }

    auto nuclear =
        qcx::integrals::ComputePointChargeNuclearInteraction(*context.molecule, _charges);

    if (!nuclear.has_value())
    {
        return std::unexpected(nuclear.error());
    }

    for (std::size_t i = 0; i < 3 * atoms; ++i)
    {
        const auto index = static_cast<Eigen::Index>(i);
        nuclearGradient[i] += electronic->nuclearGradient(index) + nuclear->nuclearGradient(index);
    }

    for (std::size_t i = 0; i < externalGradient.size(); ++i)
    {
        const auto index = static_cast<Eigen::Index>(i);
        externalGradient[i] += electronic->chargeGradient(index) + nuclear->chargeGradient(index);
    }

    return {};
}

// NOLINTEND(bugprone-easily-swappable-parameters)

qcx::Result<void> PointChargeTerm::AddResponse(const OneBodyResponseContext&,
                                               std::size_t,
                                               std::span<const double>,
                                               std::span<double>) {
    return {};
}

std::shared_ptr<UniformFieldTerm> UniformFieldTerm::Create(qcx::integrals::UniformField field) {
    return std::shared_ptr<UniformFieldTerm>(new UniformFieldTerm(field));
}

std::uint64_t UniformFieldTerm::Digest() const noexcept {
    std::uint64_t hash = 0xcbf29ce484222325ULL;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        Mix(hash, std::bit_cast<std::uint64_t>(_field.fieldAu[axis]));
    }

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        Mix(hash, std::bit_cast<std::uint64_t>(_field.originBohr[axis]));
    }

    return hash;
}

qcx::Result<void> UniformFieldTerm::AddFock(const OneBodyContext& context, std::span<double> fock) {
    auto checked = CheckContext(context, Name());

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    auto matrix =
        qcx::integrals::BuildUniformFieldMatrix(*context.molecule, *context.basisSet, _field);

    if (!matrix.has_value())
    {
        return std::unexpected(matrix.error());
    }

    return AddMatrix(*matrix, fock, context.numBasisFunctions, Name());
}

qcx::Result<OneBodyEnergy> UniformFieldTerm::Energy(const OneBodyContext& context) {
    auto checked = CheckContext(context, Name());

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    OneBodyEnergy energy;
    energy.constant = qcx::integrals::UniformFieldNuclearEnergy(*context.molecule, _field);

    if (!context.densityAlpha.empty())
    {
        auto density = TotalDensity(context, Name());

        if (!density.has_value())
        {
            return std::unexpected(density.error());
        }

        auto matrix =
            qcx::integrals::BuildUniformFieldMatrix(*context.molecule, *context.basisSet, _field);

        if (!matrix.has_value())
        {
            return std::unexpected(matrix.error());
        }

        energy.electronic = Trace(*density, *matrix);
    }

    return energy;
}

// The nuclear and the external gradients are positional, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
qcx::Result<void> UniformFieldTerm::AddGradient(const OneBodyContext& context,
                                                std::span<double> nuclearGradient,
                                                std::span<double> externalGradient) {
    auto checked = CheckContext(context, Name());

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    const std::size_t atoms = context.molecule->AtomCount();
    auto nuclearLength = CheckLength(nuclearGradient, 3 * atoms, Name(), "nuclear gradient");

    if (!nuclearLength.has_value())
    {
        return std::unexpected(nuclearLength.error());
    }

    auto externalLength = CheckLength(externalGradient, 0, Name(), "external gradient");

    if (!externalLength.has_value())
    {
        return std::unexpected(externalLength.error());
    }

    auto density = TotalDensity(context, Name());

    if (!density.has_value())
    {
        return std::unexpected(density.error());
    }

    auto gradient = qcx::integrals::ComputeUniformFieldGradient(
        *context.molecule, *context.basisSet, _field, *density);

    if (!gradient.has_value())
    {
        return std::unexpected(gradient.error());
    }

    for (std::size_t i = 0; i < 3 * atoms; ++i)
    {
        const auto index = static_cast<Eigen::Index>(i);
        nuclearGradient[i] +=
            gradient->electronicGradient(index) + gradient->nuclearGradient(index);
    }

    return {};
}

// NOLINTEND(bugprone-easily-swappable-parameters)

qcx::Result<void> UniformFieldTerm::AddResponse(const OneBodyResponseContext&,
                                                std::size_t,
                                                std::span<const double>,
                                                std::span<double>) {
    return {};
}

} // namespace qcx::scf
