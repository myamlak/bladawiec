#include "qcx/grid/xc_kernel_many.hpp"

#include "internal/xc_kernel_common.hpp"
#include "internal/xc_point_assembly.hpp"
#include "qcx/grid/refusals.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qcx::grid {

namespace {

// Parts of a trial below this fraction of its largest element are rounding.
constexpr double kEmptyPart = 1e-15;

using internal::ContractSelectedSpinDensity;
using internal::PointDensity;

// One spin channel's response to a trial at a grid point.
struct SpinResponse {
    double rho = 0.0;
    std::array<double, 3> gradient{};
    double tau = 0.0;
};

// The response of one spin channel to a trial density at a grid point: the
// symmetric part of the trial matrix contracted with the point's selected AOs.
// \param density The AO trial matrix, AOCount() x AOCount().
// \param scale +1, or -1 for a triplet's beta channel.
// \param values The point's AO values.
// \param gradients The point's AO gradients, mu-major.
// \param selectedAos The AO slots the selection kept.
// \param contracted Scratch of AOCount(); the selected slots hold (D_s phi).
// \param gradientContracted Scratch of 3 * AOCount(); the selected slots hold
// (D_s grad phi), mu-major.
// \returns The density, gradient and kinetic-energy-density responses.
// Parameter order is the call-site order; BEGIN/END because the diagnostic
// lands on later parameter lines of the multi-line definition.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
SpinResponse ContractTrial(const Eigen::MatrixXd& density,
                           double scale,
                           std::span<const double> values,
                           std::span<const double> gradients,
                           std::span<const std::size_t> selectedAos,
                           std::vector<double>& contracted,
                           std::vector<double>& gradientContracted) {
    for (const std::size_t mu : selectedAos)
    {
        double value = 0.0;
        std::array<double, 3> gradient{};

        for (const std::size_t nu : selectedAos)
        {
            const double element =
                0.5 *
                (density(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) +
                 density(static_cast<Eigen::Index>(nu), static_cast<Eigen::Index>(mu))) *
                scale;
            value += element * values[nu];

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradient[axis] += element * gradients[3 * nu + axis];
            }
        }

        contracted[mu] = value;

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            gradientContracted[3 * mu + axis] = gradient[axis];
        }
    }

    SpinResponse response;

    for (const std::size_t mu : selectedAos)
    {
        response.rho += values[mu] * contracted[mu];

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            response.gradient[axis] += 2.0 * contracted[mu] * gradients[3 * mu + axis];
            response.tau += 0.5 * gradients[3 * mu + axis] * gradientContracted[3 * mu + axis];
        }
    }

    return response;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// The reference field's component value at one point.
// \param id The component.
// \param alpha The alpha field.
// \param beta The beta field.
// \param sigmaAa |grad rho_a|^2.
// \param sigmaAb grad rho_a . grad rho_b.
// \param sigmaBb |grad rho_b|^2.
// \returns The component's value.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the three sigma values.
double ReferenceValue(excgrid::Component id,
                      const PointDensity& alpha,
                      const PointDensity& beta,
                      double sigmaAa,
                      double sigmaAb,
                      double sigmaBb) {
    switch (id)
    {
    case excgrid::Component::RhoA:
        return alpha.rho;
    case excgrid::Component::RhoB:
        return beta.rho;
    case excgrid::Component::SigmaAa:
        return sigmaAa;
    case excgrid::Component::SigmaAb:
        return sigmaAb;
    case excgrid::Component::SigmaBb:
        return sigmaBb;
    case excgrid::Component::TauA:
        return alpha.tau;
    case excgrid::Component::TauB:
        return beta.tau;
    default:
        return 0.0;
    }
}

// One component of the trial's response vector, in identifier order.
// \param id The component.
// \param alpha The alpha response.
// \param beta The beta response.
// \param sigmaAa The response of sigma_aa.
// \param sigmaAb The response of sigma_ab.
// \param sigmaBb The response of sigma_bb.
// \returns The component's response.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the three sigma values.
double ResponseValue(excgrid::Component id,
                     const SpinResponse& alpha,
                     const SpinResponse& beta,
                     double sigmaAa,
                     double sigmaAb,
                     double sigmaBb) {
    switch (id)
    {
    case excgrid::Component::RhoA:
        return alpha.rho;
    case excgrid::Component::RhoB:
        return beta.rho;
    case excgrid::Component::SigmaAa:
        return sigmaAa;
    case excgrid::Component::SigmaAb:
        return sigmaAb;
    case excgrid::Component::SigmaBb:
        return sigmaBb;
    case excgrid::Component::TauA:
        return alpha.tau;
    case excgrid::Component::TauB:
        return beta.tau;
    default:
        return 0.0;
    }
}

// Adds one spin channel's response potential at a point into the target over
// the selected AOs:
//     w [ h_rho phi_m phi_n + gradCoefficient . grad(phi_m phi_n)
//         + h_tau 1/2 grad phi_m . grad phi_n ].
// \param values The point's AO values.
// \param gradients The point's AO gradients, mu-major.
// \param selectedAos The AO slots the selection kept.
// \param weight The point's weight times the channel's output sign.
// \param hRho The contracted density-response coefficient.
// \param gradCoefficient The gradient-response coefficient vector.
// \param hTau The contracted kinetic-energy-density-response coefficient.
// \param target The AO matrix to add into.
// Parameter order is the call-site order; BEGIN/END because the diagnostic
// lands on later parameter lines of the multi-line definition.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void AccumulatePotential(std::span<const double> values,
                         std::span<const double> gradients,
                         std::span<const std::size_t> selectedAos,
                         double weight,
                         double hRho,
                         const std::array<double, 3>& gradCoefficient,
                         double hTau,
                         Eigen::MatrixXd& target) {
    for (const std::size_t m : selectedAos)
    {
        for (const std::size_t n : selectedAos)
        {
            double term = hRho * values[m] * values[n];

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double productDerivative =
                    values[m] * gradients[3 * n + axis] + values[n] * gradients[3 * m + axis];
                term += gradCoefficient[axis] * productDerivative;
                term += hTau * 0.5 * gradients[3 * m + axis] * gradients[3 * n + axis];
            }

            target(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n)) += weight * term;
        }
    }
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// The dot product of two three-vectors.
double Dot3(const std::array<double, 3>& left, const std::array<double, 3>& right) noexcept {
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

} // namespace

// The parameter order is the constructor's declaration in the class, where
// each call site reads it by name; BEGIN/END because the diagnostic lands on a
// later parameter line of the multi-line definition.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
XcKernelMany::XcKernelMany(std::span<const excgrid::Block> blocks,
                           const AoEvaluator& evaluator,
                           const excgrid::XcFunctional& functional,
                           std::span<const ShellEnvelope> envelopes,
                           Eigen::MatrixXd densityAlpha,
                           Eigen::MatrixXd densityBeta,
                           std::vector<double> shellWeights,
                           std::vector<excgrid::Component> active,
                           std::size_t aoCount,
                           double screeningTolerance,
                           bool needsGradient) noexcept :
    _blocks(blocks), _evaluator(&evaluator), _functional(&functional), _envelopes(envelopes),
    _densityAlpha(std::move(densityAlpha)), _densityBeta(std::move(densityBeta)),
    _shellWeights(std::move(shellWeights)), _active(std::move(active)), _aoCount(aoCount),
    _screeningTolerance(screeningTolerance), _needsGradient(needsGradient) {}

// NOLINTEND(bugprone-easily-swappable-parameters)

qcx::Result<XcKernelMany> XcKernelMany::Create(const XcGridEngine& engine,
                                               const Eigen::MatrixXd& densityAlpha,
                                               const Eigen::MatrixXd& densityBeta,
                                               const XcKernelSettings& settings) {
    auto symmetric = engine.CheckSymmetry("XcKernelMany::Create", densityAlpha, densityBeta);

    if (!symmetric.has_value())
    {
        return std::unexpected(symmetric.error());
    }

    std::vector<std::vector<int>> representations = engine.Average().SignRepresentations();

    if (engine.IsReduced() && representations.empty())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kXcReducedGrid,
            "XcKernelMany::Create: the grid is reduced by an operation that is not its own "
            "inverse; use an engine without symmetry"));
    }

    auto action = Create(engine.Grid().Blocks(),
                         engine.Evaluator(),
                         engine.Functional(),
                         engine.ShellEnvelopes(),
                         densityAlpha,
                         densityBeta,
                         settings);

    if (action.has_value() && engine.IsReduced())
    {
        action->_average = &engine.Average();
        action->_representations = std::move(representations);
    }

    return action;
}

qcx::Result<XcKernelMany> XcKernelMany::Create(std::span<const excgrid::Block> blocks,
                                               const AoEvaluator& evaluator,
                                               const excgrid::XcFunctional& functional,
                                               std::span<const ShellEnvelope> envelopes,
                                               const Eigen::MatrixXd& densityAlpha,
                                               const Eigen::MatrixXd& densityBeta,
                                               const XcKernelSettings& settings) {
    const std::size_t aoCount = evaluator.AOCount();

    if (densityAlpha.rows() != static_cast<Eigen::Index>(aoCount) ||
        densityAlpha.cols() != static_cast<Eigen::Index>(aoCount))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "XcKernelMany: densityAlpha must be AOCount() x AOCount()"});
    }

    if (densityBeta.rows() != static_cast<Eigen::Index>(aoCount) ||
        densityBeta.cols() != static_cast<Eigen::Index>(aoCount))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "XcKernelMany: densityBeta must be AOCount() x AOCount()"});
    }

    if (envelopes.size() != evaluator.ShellRanges().size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "XcKernelMany: one envelope per evaluator shell is required"});
    }

    auto tierChecked = internal::CheckKernelTier(functional, "XcKernelMany");

    if (!tierChecked.has_value())
    {
        return std::unexpected(tierChecked.error());
    }

    const excgrid::ComponentMask required = functional.RequiredMask();
    std::vector<excgrid::Component> active = internal::RequiredComponents(required);

    // One screening weight per shell: the larger of the two spins' density
    // weights, as the spin-resolved gradient walk reads it.
    const auto weightsAlpha =
        ShellDensityWeights(envelopes, internal::FlattenRowMajor(densityAlpha), aoCount);

    if (!weightsAlpha.has_value())
    {
        return std::unexpected(weightsAlpha.error());
    }

    const auto weightsBeta =
        ShellDensityWeights(envelopes, internal::FlattenRowMajor(densityBeta), aoCount);

    if (!weightsBeta.has_value())
    {
        return std::unexpected(weightsBeta.error());
    }

    std::vector<double> shellWeights(envelopes.size(), 0.0);

    for (std::size_t shell = 0; shell < envelopes.size(); ++shell)
    {
        shellWeights[shell] = std::max((*weightsAlpha)[shell], (*weightsBeta)[shell]);
    }

    const bool needsGradient = functional.UsesGradient() ||
                               required.Test(excgrid::Component::TauA) ||
                               required.Test(excgrid::Component::TauB);

    return XcKernelMany(blocks,
                        evaluator,
                        functional,
                        envelopes,
                        densityAlpha,
                        densityBeta,
                        std::move(shellWeights),
                        std::move(active),
                        aoCount,
                        settings.screeningTolerance,
                        needsGradient);
}

qcx::Result<KernelManyStats> XcKernelMany::ApplyMany(KernelSpinPattern pattern,
                                                     std::span<const KernelTrial> trials,
                                                     std::span<Eigen::MatrixXd> fockAlpha,
                                                     std::span<Eigen::MatrixXd> fockBeta) const {
    const auto aoCount = static_cast<Eigen::Index>(_aoCount);

    if (fockAlpha.size() != trials.size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "XcKernelMany::ApplyMany: one fockAlpha matrix per trial is required"});
    }

    for (std::size_t trial = 0; trial < trials.size(); ++trial)
    {
        const KernelTrial& entry = trials[trial];

        if (entry.alpha == nullptr || entry.alpha->rows() != aoCount ||
            entry.alpha->cols() != aoCount)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "XcKernelMany::ApplyMany: trial " +
                                                  std::to_string(trial) +
                                                  " needs an AOCount() x AOCount() alpha density"});
        }

        if (fockAlpha[trial].rows() != aoCount || fockAlpha[trial].cols() != aoCount)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "XcKernelMany::ApplyMany: fockAlpha[" +
                                                  std::to_string(trial) +
                                                  "] must be AOCount() x AOCount()"});
        }

        if (pattern == KernelSpinPattern::kUnrestricted &&
            (entry.beta == nullptr || entry.beta->rows() != aoCount ||
             entry.beta->cols() != aoCount))
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "XcKernelMany::ApplyMany: trial " + std::to_string(trial) +
                    " needs an AOCount() x AOCount() beta density for the unrestricted pattern"});
        }
    }

    if (pattern == KernelSpinPattern::kUnrestricted)
    {
        if (fockBeta.size() != trials.size())
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "XcKernelMany::ApplyMany: one fockBeta matrix per trial is required for the "
                "unrestricted pattern"});
        }

        for (std::size_t trial = 0; trial < trials.size(); ++trial)
        {
            if (fockBeta[trial].rows() != aoCount || fockBeta[trial].cols() != aoCount)
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "XcKernelMany::ApplyMany: fockBeta[" +
                                                      std::to_string(trial) +
                                                      "] must be AOCount() x AOCount()"});
            }
        }
    }

    if (_average != nullptr && !trials.empty())
    {
        return ApplyBySymmetry(pattern, trials, fockAlpha, fockBeta);
    }

    return Walk(pattern, trials, fockAlpha, fockBeta);
}

qcx::Result<KernelManyStats> XcKernelMany::ApplyBySymmetry(
    KernelSpinPattern pattern,
    std::span<const KernelTrial> trials,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::span<Eigen::MatrixXd> fockAlpha,
    std::span<Eigen::MatrixXd> fockBeta) const {
    const Eigen::Index n = static_cast<Eigen::Index>(_aoCount);
    const bool unrestricted = pattern == KernelSpinPattern::kUnrestricted;

    // The part of one trial in one representation.
    struct Part {
        std::size_t trial;
        const std::vector<int>* characters;
        Eigen::MatrixXd alpha;
        Eigen::MatrixXd beta;
    };

    KernelManyStats stats;
    stats.trials = trials.size();
    std::vector<Part> parts;

    const auto apply = [&]() -> qcx::Result<void> {
        std::vector<KernelTrial> partTrials;
        partTrials.reserve(parts.size());
        std::vector<Eigen::MatrixXd> alpha(parts.size(), Eigen::MatrixXd::Zero(n, n));
        std::vector<Eigen::MatrixXd> beta(unrestricted ? parts.size() : 0,
                                          Eigen::MatrixXd::Zero(n, n));

        for (const Part& part : parts)
        {
            partTrials.push_back({&part.alpha, unrestricted ? &part.beta : nullptr});
        }

        const auto walked = Walk(pattern, partTrials, alpha, beta);

        if (!walked.has_value())
        {
            return std::unexpected(walked.error());
        }

        stats.gridPasses += walked->gridPasses;
        stats.pointsVisited += walked->pointsVisited;

        for (std::size_t index = 0; index < parts.size(); ++index)
        {
            const Part& part = parts[index];
            fockAlpha[part.trial] += _average->Project(alpha[index], *part.characters);

            if (unrestricted)
            {
                fockBeta[part.trial] += _average->Project(beta[index], *part.characters);
            }
        }

        parts.clear();
        return {};
    };

    // A trial of one representation, as from a solver that works by symmetry,
    // has one part; others have one for each representation. The parts go in
    // groups, so that they need no more memory than the trials for each group.
    const std::size_t groupSize = std::max(trials.size(), _representations.size());

    for (std::size_t trial = 0; trial < trials.size(); ++trial)
    {
        const KernelTrial& entry = trials[trial];
        const double scale = std::max(entry.alpha->cwiseAbs().maxCoeff(),
                                      unrestricted ? entry.beta->cwiseAbs().maxCoeff() : 0.0);

        for (const std::vector<int>& characters : _representations)
        {
            Part part{trial,
                      &characters,
                      _average->Project(*entry.alpha, characters),
                      unrestricted ? _average->Project(*entry.beta, characters)
                                   : Eigen::MatrixXd{}};
            const double size = std::max(part.alpha.cwiseAbs().maxCoeff(),
                                         unrestricted ? part.beta.cwiseAbs().maxCoeff() : 0.0);

            if (!(size > kEmptyPart * scale))
            {
                continue;
            }

            parts.push_back(std::move(part));

            if (parts.size() == groupSize)
            {
                auto applied = apply();

                if (!applied.has_value())
                {
                    return std::unexpected(applied.error());
                }
            }
        }
    }

    if (!parts.empty())
    {
        auto applied = apply();

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }
    }

    return stats;
}

qcx::Result<KernelManyStats> XcKernelMany::Walk(
    KernelSpinPattern pattern,
    std::span<const KernelTrial> trials,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::span<Eigen::MatrixXd> fockAlpha,
    std::span<Eigen::MatrixXd> fockBeta) const {
    KernelManyStats stats;
    stats.trials = trials.size();

    if (trials.empty())
    {
        return stats;
    }

    const std::size_t trialCount = trials.size();
    const std::size_t active = _active.size();
    const double betaScale = pattern == KernelSpinPattern::kTriplet ? -1.0 : 1.0;

    std::vector<SpinResponse> responseAlpha(trialCount);
    std::vector<SpinResponse> responseBeta(trialCount);
    std::vector<double> rightHandSide(active, 0.0);

    const std::size_t nAO = _aoCount;
    std::vector<double> values(nAO, 0.0);
    std::vector<double> gradients(3 * nAO, 0.0);
    std::vector<double> valueContraction(nAO, 0.0);
    std::vector<double> gradientContraction(3 * nAO, 0.0);
    std::vector<double> trialContraction(nAO, 0.0);
    std::vector<double> trialGradientContraction(3 * nAO, 0.0);
    std::vector<std::size_t> selectedShells;
    std::vector<std::size_t> selectedAos;

    excgrid::PointInputs inputs;
    excgrid::PointResult point;
    excgrid::PointSecondDerivative second;

    for (const excgrid::Block& block : _blocks)
    {
        for (std::size_t p = 0; p < block.pointCount; ++p)
        {
            const double weight = block.weights[p];

            if (weight == 0.0)
            {
                continue;
            }

            selectedShells.clear();
            selectedAos.clear();

            for (std::size_t shell = 0; shell < _envelopes.size(); ++shell)
            {
                const ShellEnvelope& envelope = _envelopes[shell];

                if (!ShellIsSignificant(
                        envelope, block.points[p], _shellWeights[shell], _screeningTolerance))
                {
                    continue;
                }

                selectedShells.push_back(shell);

                for (std::size_t slot = 0; slot < envelope.functionCount; ++slot)
                {
                    selectedAos.push_back(envelope.aoOffset + slot);
                }
            }

            if (selectedAos.empty())
            {
                continue;
            }

            if (_needsGradient)
            {
                _evaluator->EvaluateGradientsSelected(
                    block.points[p], selectedShells, values, gradients);
            } else
            {
                _evaluator->EvaluateSelected(block.points[p], selectedShells, values);
            }

            const PointDensity alphaField = ContractSelectedSpinDensity(_densityAlpha,
                                                                        values,
                                                                        gradients,
                                                                        selectedAos,
                                                                        valueContraction,
                                                                        gradientContraction);
            const PointDensity betaField = ContractSelectedSpinDensity(_densityBeta,
                                                                       values,
                                                                       gradients,
                                                                       selectedAos,
                                                                       valueContraction,
                                                                       gradientContraction);
            const double sigmaAa = Dot3(alphaField.gradient, alphaField.gradient);
            const double sigmaAb = Dot3(alphaField.gradient, betaField.gradient);
            const double sigmaBb = Dot3(betaField.gradient, betaField.gradient);

            inputs = excgrid::PointInputs{};

            for (const excgrid::Component id : _active)
            {
                inputs.Set(id,
                           ReferenceValue(id, alphaField, betaField, sigmaAa, sigmaAb, sigmaBb));
            }

            // Every trial's spin responses at this point: the point's AO fetch
            // and reference field are shared by the whole batch.
            for (std::size_t trial = 0; trial < trialCount; ++trial)
            {
                const KernelTrial& entry = trials[trial];
                responseAlpha[trial] = ContractTrial(*entry.alpha,
                                                     1.0,
                                                     values,
                                                     gradients,
                                                     selectedAos,
                                                     trialContraction,
                                                     trialGradientContraction);
                const Eigen::MatrixXd& betaDensity =
                    pattern == KernelSpinPattern::kUnrestricted ? *entry.beta : *entry.alpha;
                responseBeta[trial] = ContractTrial(betaDensity,
                                                    betaScale,
                                                    values,
                                                    gradients,
                                                    selectedAos,
                                                    trialContraction,
                                                    trialGradientContraction);
            }

            for (std::size_t trial = 0; trial < trialCount; ++trial)
            {
                const SpinResponse& alphaResponse = responseAlpha[trial];
                const SpinResponse& betaResponse = responseBeta[trial];
                const double deltaSigmaAa = 2.0 * Dot3(alphaField.gradient, alphaResponse.gradient);
                const double deltaSigmaAb = Dot3(alphaField.gradient, betaResponse.gradient) +
                                            Dot3(betaField.gradient, alphaResponse.gradient);
                const double deltaSigmaBb = 2.0 * Dot3(betaField.gradient, betaResponse.gradient);

                for (std::size_t slot = 0; slot < active; ++slot)
                {
                    rightHandSide[slot] = ResponseValue(_active[slot],
                                                        alphaResponse,
                                                        betaResponse,
                                                        deltaSigmaAa,
                                                        deltaSigmaAb,
                                                        deltaSigmaBb);
                }

                const excgrid::KernelStatus status =
                    _functional->EvaluatePointWithSecondDerivatives(
                        inputs, rightHandSide, point, second);

                if (status != excgrid::KernelStatus::kOk)
                {
                    return std::unexpected(
                        qcx::Error{qcx::ErrorCode::kInternalError,
                                   "XcKernelMany: the kernel refused the reference contraction: " +
                                       std::string(excgrid::DescribeStatus(status))});
                }

                double hRhoAlpha = 0.0;
                double hRhoBeta = 0.0;
                double hSigmaAa = 0.0;
                double hSigmaAb = 0.0;
                double hSigmaBb = 0.0;
                double hTauAlpha = 0.0;
                double hTauBeta = 0.0;

                for (std::size_t slot = 0; slot < active; ++slot)
                {
                    const double contracted = second.contracted[slot];

                    switch (_active[slot])
                    {
                    case excgrid::Component::RhoA:
                        hRhoAlpha = contracted;
                        break;
                    case excgrid::Component::RhoB:
                        hRhoBeta = contracted;
                        break;
                    case excgrid::Component::SigmaAa:
                        hSigmaAa = contracted;
                        break;
                    case excgrid::Component::SigmaAb:
                        hSigmaAb = contracted;
                        break;
                    case excgrid::Component::SigmaBb:
                        hSigmaBb = contracted;
                        break;
                    case excgrid::Component::TauA:
                        hTauAlpha = contracted;
                        break;
                    case excgrid::Component::TauB:
                        hTauBeta = contracted;
                        break;
                    default:
                        break;
                    }
                }

                const double eSigmaAa = point.first[excgrid::IndexOf(excgrid::Component::SigmaAa)];
                const double eSigmaAb = point.first[excgrid::IndexOf(excgrid::Component::SigmaAb)];
                const double eSigmaBb = point.first[excgrid::IndexOf(excgrid::Component::SigmaBb)];

                std::array<double, 3> alphaGradient{};
                std::array<double, 3> betaGradient{};

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    alphaGradient[axis] = 2.0 * hSigmaAa * alphaField.gradient[axis] +
                                          hSigmaAb * betaField.gradient[axis] +
                                          2.0 * eSigmaAa * alphaResponse.gradient[axis] +
                                          eSigmaAb * betaResponse.gradient[axis];
                    betaGradient[axis] = 2.0 * hSigmaBb * betaField.gradient[axis] +
                                         hSigmaAb * alphaField.gradient[axis] +
                                         2.0 * eSigmaBb * betaResponse.gradient[axis] +
                                         eSigmaAb * alphaResponse.gradient[axis];
                }

                if (pattern == KernelSpinPattern::kUnrestricted)
                {
                    AccumulatePotential(values,
                                        gradients,
                                        selectedAos,
                                        weight,
                                        hRhoAlpha,
                                        alphaGradient,
                                        hTauAlpha,
                                        fockAlpha[trial]);
                    AccumulatePotential(values,
                                        gradients,
                                        selectedAos,
                                        weight,
                                        hRhoBeta,
                                        betaGradient,
                                        hTauBeta,
                                        fockBeta[trial]);
                } else
                {
                    // The spin-adapted potential: the alpha channel added, the
                    // beta channel added for a singlet and subtracted for a
                    // triplet.
                    AccumulatePotential(values,
                                        gradients,
                                        selectedAos,
                                        weight,
                                        hRhoAlpha,
                                        alphaGradient,
                                        hTauAlpha,
                                        fockAlpha[trial]);
                    AccumulatePotential(values,
                                        gradients,
                                        selectedAos,
                                        weight * betaScale,
                                        hRhoBeta,
                                        betaGradient,
                                        hTauBeta,
                                        fockAlpha[trial]);
                }
            }

            ++stats.pointsVisited;
        }
    }

    stats.gridPasses = 1;
    return stats;
}

} // namespace qcx::grid
