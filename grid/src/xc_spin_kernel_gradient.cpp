#include "internal/xc_kernel_gradient_checks.hpp"
#include "internal/xc_point_assembly.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/shell_screening.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::grid {

namespace {

using internal::ContractSelectedSpinDensity;
using internal::PointDensity;

// The evaluation's hessian order: xx, xy, xz, yy, yz, zz, mu-major.
constexpr std::array<std::array<std::size_t, 2>, 6> kHessianComponent = {
    {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}}};

// The slot value every AO is filled with before the envelopes claim it, so
// that an envelope set that does not cover the basis is refused rather than
// walked.
constexpr std::size_t kNoAtom = std::numeric_limits<std::size_t>::max();

// Both parts at once: DerivativePart names one bit each. The combination is
// not one of its enumerators, which is what a bitmask is for.
excgrid::DerivativePart BothParts() noexcept {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    return static_cast<excgrid::DerivativePart>(
        static_cast<std::uint8_t>(excgrid::DerivativePart::kCoordinates) |
        static_cast<std::uint8_t>(excgrid::DerivativePart::kWeights));
}

std::string_view DerivativeStatusName(excgrid::DerivativeStatus status) noexcept {
    switch (status)
    {
    case excgrid::DerivativeStatus::kOk:
        return "ok";
    case excgrid::DerivativeStatus::kRefusedSecondOrderUnavailable:
        return "second order unavailable at this build";
    case excgrid::DerivativeStatus::kRefusedBufferTooSmall:
        return "the caller's buffers are too small for the block";
    case excgrid::DerivativeStatus::kRefusedUndifferentiableGrid:
        return "the block is not a point set this geometry's grid produces";
    case excgrid::DerivativeStatus::kRefusedSizeOverflow:
        return "the dense derivative layout does not fit in std::size_t";
    }

    return "unrecognised status";
}

std::string ComponentNames(const excgrid::ComponentMask& mask) {
    std::string names;

    for (std::uint8_t bit = 0; bit < 8; ++bit)
    {
        const auto id = static_cast<excgrid::Component>(bit);

        if (!mask.Test(id))
        {
            continue;
        }

        if (!names.empty())
        {
            names += ", ";
        }

        names += std::string(excgrid::Describe(id).name);
    }

    return names;
}

std::string TierRefusal(const excgrid::XcFunctional& functional) {
    const excgrid::ComponentMask required = functional.RequiredMask();
    const excgrid::ComponentMask spanned = functional.SecondDerivativeMask();

    if (required.bits == 0)
    {
        return "the functional reads no components";
    }

    const excgrid::KernelStatus status =
        excgrid::SecondDerivativeStatus(required, required, spanned);

    if (status == excgrid::KernelStatus::kRefusedUnsupportedCapability)
    {
        return "the functional has no second-derivative tier";
    }

    if (status == excgrid::KernelStatus::kRefusedSecondDerivativeCoverage)
    {
        const excgrid::ComponentMask missing =
            excgrid::UnspannedRequestComponents(required, required, spanned);

        return "the second-derivative tier does not span " + ComponentNames(missing);
    }

    const excgrid::ComponentMask outside =
        excgrid::ComponentMask{required.bits & ~excgrid::ComponentMask::Collinear().bits};

    if (outside.bits != 0)
    {
        return "the functional reads a component outside the collinear supply: " +
               ComponentNames(outside);
    }

    return {};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double ComponentValue(excgrid::Component id,
                      const PointDensity& alphaField,
                      const PointDensity& betaField,
                      double sigmaAa,
                      double sigmaAb,
                      double sigmaBb) {
    switch (id)
    {
    case excgrid::Component::RhoA:
        return alphaField.rho;
    case excgrid::Component::RhoB:
        return betaField.rho;
    case excgrid::Component::SigmaAa:
        return sigmaAa;
    case excgrid::Component::SigmaAb:
        return sigmaAb;
    case excgrid::Component::SigmaBb:
        return sigmaBb;
    case excgrid::Component::TauA:
        return alphaField.tau;
    case excgrid::Component::TauB:
        return betaField.tau;
    default:
        return 0.0;
    }
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double ResponseComponent(excgrid::Component id,
                         double rhoA,
                         double rhoB,
                         double sigmaAa,
                         double sigmaAb,
                         double sigmaBb,
                         double tauA,
                         double tauB) {
    switch (id)
    {
    case excgrid::Component::RhoA:
        return rhoA;
    case excgrid::Component::RhoB:
        return rhoB;
    case excgrid::Component::SigmaAa:
        return sigmaAa;
    case excgrid::Component::SigmaAb:
        return sigmaAb;
    case excgrid::Component::SigmaBb:
        return sigmaBb;
    case excgrid::Component::TauA:
        return tauA;
    case excgrid::Component::TauB:
        return tauB;
    default:
        return 0.0;
    }
}

qcx::Result<std::vector<std::size_t>> BuildAtomOfAo(std::span<const ShellEnvelope> envelopes,
                                                    std::size_t aoCount) {
    std::vector<std::size_t> atomOfAo(aoCount, kNoAtom);

    for (const ShellEnvelope& shell : envelopes)
    {
        if (shell.aoOffset + shell.functionCount > aoCount)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "EvaluateXcSpinKernelDerivativeBlock: a shell envelope reaches past "
                           "AOCount()"});
        }

        for (std::size_t ao = 0; ao < shell.functionCount; ++ao)
        {
            std::size_t& slot = atomOfAo[shell.aoOffset + ao];

            if (slot != kNoAtom)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInvalidArgument,
                    "EvaluateXcSpinKernelDerivativeBlock: two shell envelopes claim the same AO "
                    "slot"});
            }

            slot = shell.atomIndex;
        }
    }

    for (const std::size_t slot : atomOfAo)
    {
        if (slot == kNoAtom)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "EvaluateXcSpinKernelDerivativeBlock: the shell envelopes do not cover "
                           "every AO"});
        }
    }

    return atomOfAo;
}

std::array<double, 9> ExpandHessian(std::span<const double> hessians, std::size_t ao) {
    std::array<double, 9> expanded{};

    for (std::size_t component = 0; component < kHessianComponent.size(); ++component)
    {
        const std::size_t row = kHessianComponent[component][0];
        const std::size_t column = kHessianComponent[component][1];
        const double entry = hessians[6 * ao + component];
        expanded[3 * row + column] = entry;
        expanded[3 * column + row] = entry;
    }

    return expanded;
}

std::vector<excgrid::Component> ActiveComponents(const excgrid::ComponentMask& required) {
    std::vector<excgrid::Component> active;

    for (std::uint8_t bit = 0; bit < 8; ++bit)
    {
        const auto id = static_cast<excgrid::Component>(bit);

        if (required.Test(id))
        {
            active.push_back(id);
        }
    }

    return active;
}

// One spin channel's reference matrix and its MO data over the current
// selected AO block.
struct SpinChannel {
    const Eigen::MatrixXd* coefficients = nullptr;
    std::size_t numOccupied = 0;
    std::size_t numVirtual = 0;
    std::size_t numOrbitals = 0;
    PointDensity field;
    std::array<double, 3> gradientField{};
    std::vector<double> valueContraction;
    std::vector<double> gradientContraction;
    std::vector<double> aoValueDeltaContraction;
    std::vector<double> aoGradientDeltaContraction;
    std::vector<double> moValue;
    std::vector<double> moGradient;
    std::vector<double> displacementMoValue;
    std::vector<double> displacementMoGradient;
    std::vector<double> gradientDotMo;
    std::vector<double> deltaGradientDotMo;
    std::vector<double> gradientDotDeltaMo;
};

double PotentialElement(const SpinChannel& channel,
                        std::size_t side,
                        std::size_t first,
                        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed slot order.
                        std::size_t second,
                        double weight,
                        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed weight order.
                        double weightDerivative,
                        double vrho,
                        double vTau,
                        double deltaVrho,
                        double deltaVTau) {
    const std::size_t numOrbitals = channel.numOrbitals;
    const double valueFirst = channel.moValue[first];
    const double valueSecond = channel.moValue[second];
    const double deltaValueFirst = channel.displacementMoValue[side * numOrbitals + first];
    const double deltaValueSecond = channel.displacementMoValue[side * numOrbitals + second];
    double tauPair = 0.0;
    double deltaTauPair = 0.0;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        tauPair += channel.moGradient[3 * first + axis] * channel.moGradient[3 * second + axis];
        deltaTauPair +=
            channel.displacementMoGradient[(side * 3 + axis) * numOrbitals + first] *
                channel.moGradient[3 * second + axis] +
            channel.moGradient[3 * first + axis] *
                channel.displacementMoGradient[(side * 3 + axis) * numOrbitals + second];
    }

    const double bracket = vrho * valueFirst * valueSecond +
                           channel.gradientDotMo[first] * valueSecond +
                           valueFirst * channel.gradientDotMo[second] + 0.5 * vTau * tauPair;
    const double deltaBracket =
        deltaVrho * valueFirst * valueSecond +
        vrho * (deltaValueFirst * valueSecond + valueFirst * deltaValueSecond) +
        (channel.deltaGradientDotMo[first] + channel.gradientDotDeltaMo[first]) * valueSecond +
        channel.gradientDotMo[first] * deltaValueSecond +
        deltaValueFirst * channel.gradientDotMo[second] +
        valueFirst * (channel.deltaGradientDotMo[second] + channel.gradientDotDeltaMo[second]) +
        0.5 * deltaVTau * tauPair + 0.5 * vTau * deltaTauPair;
    return weightDerivative * bracket + weight * deltaBracket;
}

void FillOrbitalData(SpinChannel& channel,
                     std::span<const std::size_t> selectedAos,
                     // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): channel order.
                     std::span<const double> values,
                     std::span<const double> gradients,
                     std::span<const double> aoValueDelta,
                     std::span<const double> aoGradientDelta,
                     std::size_t side,
                     bool displacement) {
    if (!displacement)
    {
        std::fill(channel.moValue.begin(), channel.moValue.end(), 0.0);
        std::fill(channel.moGradient.begin(), channel.moGradient.end(), 0.0);

        for (const std::size_t mu : selectedAos)
        {
            for (std::size_t orbital = 0; orbital < channel.numOrbitals; ++orbital)
            {
                const double coefficient = (*channel.coefficients)(
                    static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(orbital));
                channel.moValue[orbital] += coefficient * values[mu];

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    channel.moGradient[3 * orbital + axis] +=
                        coefficient * gradients[3 * mu + axis];
                }
            }
        }

        return;
    }

    for (std::size_t orbital = 0; orbital < channel.numOrbitals; ++orbital)
    {
        double deltaValue = 0.0;
        std::array<double, 3> deltaGradient{};

        for (const std::size_t mu : selectedAos)
        {
            const double coefficient = (*channel.coefficients)(static_cast<Eigen::Index>(mu),
                                                               static_cast<Eigen::Index>(orbital));
            deltaValue += coefficient * aoValueDelta[mu];

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                deltaGradient[axis] += coefficient * aoGradientDelta[3 * mu + axis];
            }
        }

        channel.displacementMoValue[side * channel.numOrbitals + orbital] = deltaValue;

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            channel.displacementMoGradient[(side * 3 + axis) * channel.numOrbitals + orbital] =
                deltaGradient[axis];
        }
    }
}

} // namespace

qcx::Result<XcSpinKernelDerivativeBlocks> EvaluateXcSpinKernelDerivativeBlock(
    const XcGridEngine& engine,
    const excgrid::GridDerivativeProvider& provider,
    const Eigen::MatrixXd& moCoefficientsAlpha,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): alpha beta then spin densities.
    const Eigen::MatrixXd& moCoefficientsBeta,
    const Eigen::MatrixXd& densityAlpha,
    const Eigen::MatrixXd& densityBeta,
    std::size_t numOccupiedAlpha,
    std::size_t numVirtualAlpha,
    std::size_t numOccupiedBeta,
    std::size_t numVirtualBeta,
    const XcKernelSettings& settings) {
    const std::size_t aoCount = engine.AOCount();
    const std::size_t numOrbitalsAlpha = numOccupiedAlpha + numVirtualAlpha;
    const std::size_t numOrbitalsBeta = numOccupiedBeta + numVirtualBeta;

    if (numOccupiedAlpha == 0 || numVirtualAlpha == 0 || numOccupiedBeta == 0 ||
        numVirtualBeta == 0)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "EvaluateXcSpinKernelDerivativeBlock: every occupied and virtual count must be "
            "nonzero"});
    }

    if (numOrbitalsAlpha > aoCount || numOrbitalsBeta > aoCount)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "EvaluateXcSpinKernelDerivativeBlock: occupied + virtual exceeds AOCount()"});
    }

    if (moCoefficientsAlpha.rows() != static_cast<Eigen::Index>(aoCount) ||
        moCoefficientsAlpha.cols() != static_cast<Eigen::Index>(numOrbitalsAlpha))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "EvaluateXcSpinKernelDerivativeBlock: moCoefficientsAlpha must be AOCount() x "
            "(o_a + v_a)"});
    }

    if (moCoefficientsBeta.rows() != static_cast<Eigen::Index>(aoCount) ||
        moCoefficientsBeta.cols() != static_cast<Eigen::Index>(numOrbitalsBeta))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "EvaluateXcSpinKernelDerivativeBlock: moCoefficientsBeta must be AOCount() x "
            "(o_b + v_b)"});
    }

    for (const Eigen::MatrixXd* density : {&densityAlpha, &densityBeta})
    {
        if (density->rows() != static_cast<Eigen::Index>(aoCount) ||
            density->cols() != static_cast<Eigen::Index>(aoCount))
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "EvaluateXcSpinKernelDerivativeBlock: both spin densities must be AOCount() x "
                "AOCount()"});
        }
    }

    auto symmetric =
        engine.CheckSymmetry("EvaluateXcSpinKernelDerivativeBlock", densityAlpha, densityBeta);

    if (!symmetric.has_value())
    {
        return std::unexpected(symmetric.error());
    }

    const std::span<const ShellEnvelope> envelopes = engine.ShellEnvelopes();

    if (envelopes.size() != engine.Evaluator().ShellRanges().size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "EvaluateXcSpinKernelDerivativeBlock: one envelope per evaluator shell is "
                       "required"});
    }

    auto providerChecked =
        internal::CheckKernelDerivativeProvider(provider, "EvaluateXcSpinKernelDerivativeBlock");

    if (!providerChecked.has_value())
    {
        return std::unexpected(providerChecked.error());
    }

    const excgrid::XcFunctional& functional = engine.Functional();
    auto tierChecked = internal::CheckKernelDerivativeTier(
        functional, "EvaluateXcSpinKernelDerivativeBlock", TierRefusal(functional));

    if (!tierChecked.has_value())
    {
        return std::unexpected(tierChecked.error());
    }

    const std::vector<excgrid::Component> active = ActiveComponents(functional.RequiredMask());
    const std::size_t activeCount = active.size();

    const auto builtAtomOfAo = BuildAtomOfAo(envelopes, aoCount);

    if (!builtAtomOfAo.has_value())
    {
        return std::unexpected(builtAtomOfAo.error());
    }

    const std::vector<std::size_t>& atomOfAo = *builtAtomOfAo;

    // The atoms of the points and of the shells: a grid reduced by symmetry has
    // no points at some atoms.
    std::size_t atomCount = 0;

    for (const ShellEnvelope& shell : envelopes)
    {
        atomCount = std::max(atomCount, shell.atomIndex + 1);
    }

    std::size_t totalPoints = 0;

    for (const excgrid::Block& block : engine.Grid().Blocks())
    {
        if (block.points.size() != block.pointCount || block.weights.size() != block.pointCount ||
            block.atomIndex.size() != block.pointCount)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "EvaluateXcSpinKernelDerivativeBlock: a block's points, weights and "
                           "owning atoms must each hold its point count entries"});
        }

        totalPoints += block.pointCount;

        for (const std::size_t atom : block.atomIndex)
        {
            atomCount = std::max(atomCount, atom + 1);
        }
    }

    if (totalPoints == 0 || atomCount == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "EvaluateXcSpinKernelDerivativeBlock: the grid carries no points"});
    }

    const std::size_t nuclearCoordinateCount = 3 * atomCount;
    const auto weightsAlpha =
        ShellDensityWeights(envelopes, internal::FlattenRowMajor(densityAlpha), aoCount);
    const auto weightsBeta =
        ShellDensityWeights(envelopes, internal::FlattenRowMajor(densityBeta), aoCount);

    if (!weightsAlpha.has_value())
    {
        return std::unexpected(weightsAlpha.error());
    }

    if (!weightsBeta.has_value())
    {
        return std::unexpected(weightsBeta.error());
    }

    std::vector<double> shellWeights(envelopes.size(), 0.0);

    for (std::size_t shell = 0; shell < envelopes.size(); ++shell)
    {
        shellWeights[shell] = std::max((*weightsAlpha)[shell], (*weightsBeta)[shell]);
    }

    XcSpinKernelDerivativeBlocks blocks;
    blocks.numOccupiedAlpha = numOccupiedAlpha;
    blocks.numVirtualAlpha = numVirtualAlpha;
    blocks.numOccupiedBeta = numOccupiedBeta;
    blocks.numVirtualBeta = numVirtualBeta;
    blocks.nuclearCoordinateCount = nuclearCoordinateCount;
    blocks.alphaValues.assign(nuclearCoordinateCount * numOccupiedAlpha * numVirtualAlpha, 0.0);
    blocks.alphaOccupiedOccupied.assign(
        nuclearCoordinateCount * numOccupiedAlpha * numOccupiedAlpha, 0.0);
    blocks.betaValues.assign(nuclearCoordinateCount * numOccupiedBeta * numVirtualBeta, 0.0);
    blocks.betaOccupiedOccupied.assign(nuclearCoordinateCount * numOccupiedBeta * numOccupiedBeta,
                                       0.0);

    excgrid::DerivativeRequest request;
    request.parts = BothParts();
    request.order = excgrid::DerivativeOrder::kFirst;
    request.nuclearCoordinateCount = nuclearCoordinateCount;

    const std::size_t sides =
        std::max<std::size_t>(1, excgrid::kSecondDerivativeCapacity / activeCount);

    SpinChannel alpha;
    alpha.coefficients = &moCoefficientsAlpha;
    alpha.numOccupied = numOccupiedAlpha;
    alpha.numVirtual = numVirtualAlpha;
    alpha.numOrbitals = numOrbitalsAlpha;
    alpha.valueContraction.assign(aoCount, 0.0);
    alpha.gradientContraction.assign(3 * aoCount, 0.0);
    alpha.aoValueDeltaContraction.assign(aoCount, 0.0);
    alpha.aoGradientDeltaContraction.assign(3 * aoCount, 0.0);
    alpha.moValue.assign(numOrbitalsAlpha, 0.0);
    alpha.moGradient.assign(3 * numOrbitalsAlpha, 0.0);
    alpha.displacementMoValue.assign(sides * numOrbitalsAlpha, 0.0);
    alpha.displacementMoGradient.assign(sides * 3 * numOrbitalsAlpha, 0.0);
    alpha.gradientDotMo.assign(numOrbitalsAlpha, 0.0);
    alpha.deltaGradientDotMo.assign(numOrbitalsAlpha, 0.0);
    alpha.gradientDotDeltaMo.assign(numOrbitalsAlpha, 0.0);

    SpinChannel beta;
    beta.coefficients = &moCoefficientsBeta;
    beta.numOccupied = numOccupiedBeta;
    beta.numVirtual = numVirtualBeta;
    beta.numOrbitals = numOrbitalsBeta;
    beta.valueContraction.assign(aoCount, 0.0);
    beta.gradientContraction.assign(3 * aoCount, 0.0);
    beta.aoValueDeltaContraction.assign(aoCount, 0.0);
    beta.aoGradientDeltaContraction.assign(3 * aoCount, 0.0);
    beta.moValue.assign(numOrbitalsBeta, 0.0);
    beta.moGradient.assign(3 * numOrbitalsBeta, 0.0);
    beta.displacementMoValue.assign(sides * numOrbitalsBeta, 0.0);
    beta.displacementMoGradient.assign(sides * 3 * numOrbitalsBeta, 0.0);
    beta.gradientDotMo.assign(numOrbitalsBeta, 0.0);
    beta.deltaGradientDotMo.assign(numOrbitalsBeta, 0.0);
    beta.gradientDotDeltaMo.assign(numOrbitalsBeta, 0.0);

    std::vector<double> values(aoCount, 0.0);
    std::vector<double> gradients(3 * aoCount, 0.0);
    std::vector<double> hessians(6 * aoCount, 0.0);
    std::vector<double> expandedHessian(9 * aoCount, 0.0);
    std::vector<double> aoValueDelta(aoCount, 0.0);
    std::vector<double> aoGradientDelta(3 * aoCount, 0.0);
    std::vector<double> rightHandSide(sides * activeCount, 0.0);
    std::vector<double> displacementRhoAlpha(sides, 0.0);
    std::vector<double> displacementRhoBeta(sides, 0.0);
    std::vector<double> displacementGradientAlpha(sides * 3, 0.0);
    std::vector<double> displacementGradientBeta(sides * 3, 0.0);
    std::vector<double> displacementTauAlpha(sides, 0.0);
    std::vector<double> displacementTauBeta(sides, 0.0);

    std::vector<std::size_t> selectedShells;
    std::vector<std::size_t> selectedAos;
    std::vector<double> positionFirst;
    std::vector<double> weightFirst;

    excgrid::PointInputs inputs;
    excgrid::PointResult pointResult;
    excgrid::PointSecondDerivative second;

    for (const excgrid::Block& gridBlock : engine.Grid().Blocks())
    {
        const excgrid::BlockDerivativeSizes sizes = excgrid::SizeOf(request, gridBlock.pointCount);
        positionFirst.resize(sizes.positionFirst);
        weightFirst.resize(sizes.weightFirst);

        excgrid::BlockDerivatives derivatives;
        derivatives.positionFirst = std::span<double>(positionFirst.data(), sizes.positionFirst);
        derivatives.weightFirst = std::span<double>(weightFirst.data(), sizes.weightFirst);
        derivatives.atomIndex = gridBlock.atomIndex;

        const excgrid::DerivativeStatus status = provider.Evaluate(gridBlock, request, derivatives);

        if (status != excgrid::DerivativeStatus::kOk)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "EvaluateXcSpinKernelDerivativeBlock: the grid derivative provider "
                           "refused a block: " +
                               std::string(DerivativeStatusName(status))});
        }

        for (std::size_t p = 0; p < gridBlock.pointCount; ++p)
        {
            const double weight = gridBlock.weights[p];

            if (weight == 0.0)
            {
                continue;
            }

            selectedShells.clear();
            selectedAos.clear();

            for (std::size_t shell = 0; shell < envelopes.size(); ++shell)
            {
                const ShellEnvelope& envelope = envelopes[shell];

                if (!ShellIsSignificant(envelope,
                                        gridBlock.points[p],
                                        shellWeights[shell],
                                        settings.screeningTolerance))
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

            engine.Evaluator().EvaluateDerivativesSelected(
                gridBlock.points[p], selectedShells, values, gradients, hessians);

            alpha.field = ContractSelectedSpinDensity(densityAlpha,
                                                      values,
                                                      gradients,
                                                      selectedAos,
                                                      alpha.valueContraction,
                                                      alpha.gradientContraction);
            beta.field = ContractSelectedSpinDensity(densityBeta,
                                                     values,
                                                     gradients,
                                                     selectedAos,
                                                     beta.valueContraction,
                                                     beta.gradientContraction);

            // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
            const auto dot3 = [](const std::array<double, 3>& left,
                                 const std::array<double, 3>& right) {
                return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
            };
            const double sigmaAa = dot3(alpha.field.gradient, alpha.field.gradient);
            const double sigmaAb = dot3(alpha.field.gradient, beta.field.gradient);
            const double sigmaBb = dot3(beta.field.gradient, beta.field.gradient);

            for (const std::size_t mu : selectedAos)
            {
                const std::array<double, 9> hessian = ExpandHessian(hessians, mu);

                for (std::size_t entry = 0; entry < 9; ++entry)
                {
                    expandedHessian[9 * mu + entry] = hessian[entry];
                }
            }

            FillOrbitalData(
                alpha, selectedAos, values, gradients, aoValueDelta, aoGradientDelta, 0, false);
            FillOrbitalData(
                beta, selectedAos, values, gradients, aoValueDelta, aoGradientDelta, 0, false);

            inputs = excgrid::PointInputs{};

            for (const excgrid::Component id : active)
            {
                inputs.Set(id,
                           ComponentValue(id, alpha.field, beta.field, sigmaAa, sigmaAb, sigmaBb));
            }

            for (std::size_t start = 0; start < nuclearCoordinateCount; start += sides)
            {
                const std::size_t count = std::min(sides, nuclearCoordinateCount - start);

                for (std::size_t side = 0; side < count; ++side)
                {
                    const std::size_t coordinate = start + side;
                    const std::size_t atom = coordinate / 3;
                    const std::size_t direction = coordinate % 3;

                    for (const std::size_t mu : selectedAos)
                    {
                        const std::size_t base = (p * 3) * nuclearCoordinateCount + coordinate;
                        const double positionX = derivatives.positionFirst[base];
                        const double positionY =
                            derivatives.positionFirst[base + nuclearCoordinateCount];
                        const double positionZ =
                            derivatives.positionFirst[base + 2 * nuclearCoordinateCount];

                        double deltaValue = gradients[3 * mu + 0] * positionX +
                                            gradients[3 * mu + 1] * positionY +
                                            gradients[3 * mu + 2] * positionZ;

                        if (atomOfAo[mu] == atom)
                        {
                            deltaValue -= gradients[3 * mu + direction];
                        }

                        aoValueDelta[mu] = deltaValue;

                        for (std::size_t axis = 0; axis < 3; ++axis)
                        {
                            const double hessianX =
                                expandedHessian[9 * mu + 3 * axis + 0] * positionX +
                                expandedHessian[9 * mu + 3 * axis + 1] * positionY +
                                expandedHessian[9 * mu + 3 * axis + 2] * positionZ;

                            double deltaGradientAxis = hessianX;

                            if (atomOfAo[mu] == atom)
                            {
                                deltaGradientAxis -= expandedHessian[9 * mu + 3 * axis + direction];
                            }

                            aoGradientDelta[3 * mu + axis] = deltaGradientAxis;
                        }
                    }

                    const auto contractDensity = [&](SpinChannel& channel,
                                                     const Eigen::MatrixXd& density) {
                        for (const std::size_t mu : selectedAos)
                        {
                            double contractedValue = 0.0;
                            std::array<double, 3> contractedGradient{};

                            for (const std::size_t nu : selectedAos)
                            {
                                const double element = density(static_cast<Eigen::Index>(mu),
                                                               static_cast<Eigen::Index>(nu));
                                contractedValue += element * aoValueDelta[nu];

                                for (std::size_t axis = 0; axis < 3; ++axis)
                                {
                                    contractedGradient[axis] +=
                                        element * aoGradientDelta[3 * nu + axis];
                                }
                            }

                            channel.aoValueDeltaContraction[mu] = contractedValue;

                            for (std::size_t axis = 0; axis < 3; ++axis)
                            {
                                channel.aoGradientDeltaContraction[3 * mu + axis] =
                                    contractedGradient[axis];
                            }
                        }
                    };
                    contractDensity(alpha, densityAlpha);
                    contractDensity(beta, densityBeta);

                    const auto fieldDisplacement = [&](const SpinChannel& channel,
                                                       double& deltaRho,
                                                       std::array<double, 3>& deltaGradient,
                                                       double& deltaTau) {
                        deltaRho = 0.0;
                        deltaGradient = {};
                        deltaTau = 0.0;

                        for (const std::size_t mu : selectedAos)
                        {
                            deltaRho += aoValueDelta[mu] * channel.valueContraction[mu] +
                                        values[mu] * channel.aoValueDeltaContraction[mu];

                            for (std::size_t axis = 0; axis < 3; ++axis)
                            {
                                deltaGradient[axis] +=
                                    aoGradientDelta[3 * mu + axis] * channel.valueContraction[mu] +
                                    gradients[3 * mu + axis] * channel.aoValueDeltaContraction[mu] +
                                    aoValueDelta[mu] * channel.gradientContraction[3 * mu + axis] +
                                    values[mu] * channel.aoGradientDeltaContraction[3 * mu + axis];

                                deltaTau +=
                                    0.5 * (aoGradientDelta[3 * mu + axis] *
                                               channel.gradientContraction[3 * mu + axis] +
                                           gradients[3 * mu + axis] *
                                               channel.aoGradientDeltaContraction[3 * mu + axis]);
                            }
                        }
                    };

                    std::array<double, 3> deltaGradientAlpha{};
                    std::array<double, 3> deltaGradientBeta{};
                    double deltaTauAlphaValue = 0.0;
                    double deltaTauBetaValue = 0.0;
                    fieldDisplacement(
                        alpha, displacementRhoAlpha[side], deltaGradientAlpha, deltaTauAlphaValue);
                    fieldDisplacement(
                        beta, displacementRhoBeta[side], deltaGradientBeta, deltaTauBetaValue);

                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        displacementGradientAlpha[3 * side + axis] = deltaGradientAlpha[axis];
                        displacementGradientBeta[3 * side + axis] = deltaGradientBeta[axis];
                    }

                    displacementTauAlpha[side] = deltaTauAlphaValue;
                    displacementTauBeta[side] = deltaTauBetaValue;

                    FillOrbitalData(alpha,
                                    selectedAos,
                                    values,
                                    gradients,
                                    aoValueDelta,
                                    aoGradientDelta,
                                    side,
                                    true);
                    FillOrbitalData(beta,
                                    selectedAos,
                                    values,
                                    gradients,
                                    aoValueDelta,
                                    aoGradientDelta,
                                    side,
                                    true);

                    const double deltaSigmaAa =
                        2.0 * dot3(alpha.field.gradient, deltaGradientAlpha);
                    const double deltaSigmaAb = dot3(alpha.field.gradient, deltaGradientBeta) +
                                                dot3(beta.field.gradient, deltaGradientAlpha);
                    const double deltaSigmaBb = 2.0 * dot3(beta.field.gradient, deltaGradientBeta);

                    for (std::size_t slot = 0; slot < activeCount; ++slot)
                    {
                        rightHandSide[side * activeCount + slot] =
                            ResponseComponent(active[slot],
                                              displacementRhoAlpha[side],
                                              displacementRhoBeta[side],
                                              deltaSigmaAa,
                                              deltaSigmaAb,
                                              deltaSigmaBb,
                                              displacementTauAlpha[side],
                                              displacementTauBeta[side]);
                    }
                }

                const excgrid::KernelStatus kernelStatus =
                    functional.EvaluatePointWithSecondDerivatives(
                        inputs,
                        std::span<const double>(rightHandSide.data(), count * activeCount),
                        pointResult,
                        second);

                if (kernelStatus != excgrid::KernelStatus::kOk)
                {
                    return std::unexpected(
                        qcx::Error{qcx::ErrorCode::kInternalError,
                                   "EvaluateXcSpinKernelDerivativeBlock: the kernel refused a "
                                   "contraction: " +
                                       std::string(excgrid::DescribeStatus(kernelStatus))});
                }

                const auto first = [&pointResult](excgrid::Component id) {
                    return pointResult.mask.Test(id) ? pointResult.first[excgrid::IndexOf(id)]
                                                     : 0.0;
                };

                const double vrhoA = first(excgrid::Component::RhoA);
                const double vrhoB = first(excgrid::Component::RhoB);
                const double vSigmaAa = first(excgrid::Component::SigmaAa);
                const double vSigmaAb = first(excgrid::Component::SigmaAb);
                const double vSigmaBb = first(excgrid::Component::SigmaBb);
                const double vTauA = first(excgrid::Component::TauA);
                const double vTauB = first(excgrid::Component::TauB);

                const std::array<double, 3> gradientScaleA = {
                    2.0 * vSigmaAa * alpha.field.gradient[0] + vSigmaAb * beta.field.gradient[0],
                    2.0 * vSigmaAa * alpha.field.gradient[1] + vSigmaAb * beta.field.gradient[1],
                    2.0 * vSigmaAa * alpha.field.gradient[2] + vSigmaAb * beta.field.gradient[2]};
                const std::array<double, 3> gradientScaleB = {
                    2.0 * vSigmaBb * beta.field.gradient[0] + vSigmaAb * alpha.field.gradient[0],
                    2.0 * vSigmaBb * beta.field.gradient[1] + vSigmaAb * alpha.field.gradient[1],
                    2.0 * vSigmaBb * beta.field.gradient[2] + vSigmaAb * alpha.field.gradient[2]};

                const auto dotWithMoGradient = [&](const SpinChannel& channel,
                                                   const std::array<double, 3>& vector,
                                                   std::vector<double>& target) {
                    for (std::size_t orbital = 0; orbital < channel.numOrbitals; ++orbital)
                    {
                        target[orbital] = vector[0] * channel.moGradient[3 * orbital + 0] +
                                          vector[1] * channel.moGradient[3 * orbital + 1] +
                                          vector[2] * channel.moGradient[3 * orbital + 2];
                    }
                };
                dotWithMoGradient(alpha, gradientScaleA, alpha.gradientDotMo);
                dotWithMoGradient(beta, gradientScaleB, beta.gradientDotMo);

                for (std::size_t side = 0; side < count; ++side)
                {
                    const std::size_t coordinate = start + side;

                    double deltaVrhoA = 0.0;
                    double deltaVrhoB = 0.0;
                    double deltaVSigmaAa = 0.0;
                    double deltaVSigmaAb = 0.0;
                    double deltaVSigmaBb = 0.0;
                    double deltaVTauA = 0.0;
                    double deltaVTauB = 0.0;

                    for (std::size_t slot = 0; slot < activeCount; ++slot)
                    {
                        const double contracted = second.contracted[side * activeCount + slot];

                        switch (active[slot])
                        {
                        case excgrid::Component::RhoA:
                            deltaVrhoA = contracted;
                            break;
                        case excgrid::Component::RhoB:
                            deltaVrhoB = contracted;
                            break;
                        case excgrid::Component::SigmaAa:
                            deltaVSigmaAa = contracted;
                            break;
                        case excgrid::Component::SigmaAb:
                            deltaVSigmaAb = contracted;
                            break;
                        case excgrid::Component::SigmaBb:
                            deltaVSigmaBb = contracted;
                            break;
                        case excgrid::Component::TauA:
                            deltaVTauA = contracted;
                            break;
                        case excgrid::Component::TauB:
                            deltaVTauB = contracted;
                            break;
                        default:
                            break;
                        }
                    }

                    std::array<double, 3> deltaGradientA{};
                    std::array<double, 3> deltaGradientB{};

                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        deltaGradientA[axis] =
                            2.0 * deltaVSigmaAa * alpha.field.gradient[axis] +
                            deltaVSigmaAb * beta.field.gradient[axis] +
                            2.0 * vSigmaAa * displacementGradientAlpha[3 * side + axis] +
                            vSigmaAb * displacementGradientBeta[3 * side + axis];
                        deltaGradientB[axis] =
                            2.0 * deltaVSigmaBb * beta.field.gradient[axis] +
                            deltaVSigmaAb * alpha.field.gradient[axis] +
                            2.0 * vSigmaBb * displacementGradientBeta[3 * side + axis] +
                            vSigmaAb * displacementGradientAlpha[3 * side + axis];
                    }

                    const auto updateOrbitalGradients = [&](SpinChannel& channel,
                                                            const std::array<double, 3>& deltaG) {
                        for (std::size_t orbital = 0; orbital < channel.numOrbitals; ++orbital)
                        {
                            channel.deltaGradientDotMo[orbital] =
                                deltaG[0] * channel.moGradient[3 * orbital + 0] +
                                deltaG[1] * channel.moGradient[3 * orbital + 1] +
                                deltaG[2] * channel.moGradient[3 * orbital + 2];
                        }
                    };
                    updateOrbitalGradients(alpha, deltaGradientA);
                    updateOrbitalGradients(beta, deltaGradientB);

                    const auto updateGradientDeltaMo = [&](SpinChannel& channel,
                                                           const std::array<double, 3>& G) {
                        for (std::size_t orbital = 0; orbital < channel.numOrbitals; ++orbital)
                        {
                            channel.gradientDotDeltaMo[orbital] =
                                G[0] * channel.displacementMoGradient[(side * 3 + 0) *
                                                                          channel.numOrbitals +
                                                                      orbital] +
                                G[1] * channel.displacementMoGradient[(side * 3 + 1) *
                                                                          channel.numOrbitals +
                                                                      orbital] +
                                G[2] * channel.displacementMoGradient[(side * 3 + 2) *
                                                                          channel.numOrbitals +
                                                                      orbital];
                        }
                    };
                    updateGradientDeltaMo(alpha, gradientScaleA);
                    updateGradientDeltaMo(beta, gradientScaleB);

                    const double weightDerivative =
                        derivatives.weightFirst[p * nuclearCoordinateCount + coordinate];

                    for (std::size_t occupied = 0; occupied < numOccupiedAlpha; ++occupied)
                    {
                        for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtualAlpha;
                             ++virtualOrbital)
                        {
                            blocks.alphaValues[coordinate * numOccupiedAlpha * numVirtualAlpha +
                                               occupied * numVirtualAlpha + virtualOrbital] +=
                                PotentialElement(alpha,
                                                 side,
                                                 occupied,
                                                 numOccupiedAlpha + virtualOrbital,
                                                 weight,
                                                 weightDerivative,
                                                 vrhoA,
                                                 vTauA,
                                                 deltaVrhoA,
                                                 deltaVTauA);
                        }
                    }

                    for (std::size_t row = 0; row < numOccupiedAlpha; ++row)
                    {
                        for (std::size_t column = 0; column < numOccupiedAlpha; ++column)
                        {
                            blocks.alphaOccupiedOccupied[coordinate * numOccupiedAlpha *
                                                             numOccupiedAlpha +
                                                         row * numOccupiedAlpha + column] +=
                                PotentialElement(alpha,
                                                 side,
                                                 row,
                                                 column,
                                                 weight,
                                                 weightDerivative,
                                                 vrhoA,
                                                 vTauA,
                                                 deltaVrhoA,
                                                 deltaVTauA);
                        }
                    }

                    for (std::size_t occupied = 0; occupied < numOccupiedBeta; ++occupied)
                    {
                        for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtualBeta;
                             ++virtualOrbital)
                        {
                            blocks.betaValues[coordinate * numOccupiedBeta * numVirtualBeta +
                                              occupied * numVirtualBeta + virtualOrbital] +=
                                PotentialElement(beta,
                                                 side,
                                                 occupied,
                                                 numOccupiedBeta + virtualOrbital,
                                                 weight,
                                                 weightDerivative,
                                                 vrhoB,
                                                 vTauB,
                                                 deltaVrhoB,
                                                 deltaVTauB);
                        }
                    }

                    for (std::size_t row = 0; row < numOccupiedBeta; ++row)
                    {
                        for (std::size_t column = 0; column < numOccupiedBeta; ++column)
                        {
                            blocks.betaOccupiedOccupied[coordinate * numOccupiedBeta *
                                                            numOccupiedBeta +
                                                        row * numOccupiedBeta + column] +=
                                PotentialElement(beta,
                                                 side,
                                                 row,
                                                 column,
                                                 weight,
                                                 weightDerivative,
                                                 vrhoB,
                                                 vTauB,
                                                 deltaVrhoB,
                                                 deltaVTauB);
                        }
                    }
                }
            }
        }
    }

    if (engine.IsReduced())
    {
        auto completed = internal::CompleteOrbitalBlocks(engine.Average(),
                                                         "EvaluateXcSpinKernelDerivativeBlock",
                                                         moCoefficientsAlpha,
                                                         numOccupiedAlpha,
                                                         numVirtualAlpha,
                                                         blocks.alphaValues,
                                                         blocks.alphaOccupiedOccupied);

        if (completed.has_value())
        {
            completed = internal::CompleteOrbitalBlocks(engine.Average(),
                                                        "EvaluateXcSpinKernelDerivativeBlock",
                                                        moCoefficientsBeta,
                                                        numOccupiedBeta,
                                                        numVirtualBeta,
                                                        blocks.betaValues,
                                                        blocks.betaOccupiedOccupied);
        }

        if (!completed.has_value())
        {
            return std::unexpected(completed.error());
        }
    }

    return blocks;
}

} // namespace qcx::grid
