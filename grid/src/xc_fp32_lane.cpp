#include "qcx/grid/xc_fp32_lane.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace qcx::grid {

namespace {

constexpr double kUnitRoundoffSingle = 5.9604644775390625e-8; // 2^-24.
constexpr double kUnitRoundoffDouble = 1.1102230246251565e-16; // 2^-53.

// The per-contribution binary32 rounding constants of the potential
// assembly, in unit-roundoff units of the magnitude bracket
//   Wv * phiMax^2        with Wv = |vrhoA| + |vrhoB|,
//   Ws * |dg| * gradMax * phiMax  with Ws = sum |vsigma| and |dg| the sum of
//                        the absolute binary32 density-gradient components.
// Counted per contribution (after the kernel outputs are cast):
//   rho side (Wv phiMax^2): vrhoRestricted = 0.5*(vrhoA + vrhoB) add and
//     scale (1u); vrhoPhi product+add propagated through term (1u); term's
//     two products and add (1.5u); rho cast (0.5u); product rounding (0.5u);
//     weight cast (0.5u) -> 5.0u.
//   gradient side (Ws |dg| gradMax phiMax): gradientWeight's two adds
//     propagated into the two gradientDot terms (4u); gradientWeightVector's
//     multiplication rounding (2u); gradientDot's three products and two
//     adds, two dots entering term (10u); vrhoPhi's product+add (2u); term's
//     two products and add (6u); sigma casts (2u); product rounding (2u);
//     weight cast (2u) -> 30.0u.
// The bracket factors 6 and 32 cover the counted 5 and 30 with margin for
// the first-order factors; the block accumulation adds the block's k
// roundings, covered by GammaSingle(blockTerms + 2) (one for the
// per-contribution share, one of margin).
constexpr double kPotentialRhoBracketFactor = 6.0;
constexpr double kPotentialGradientBracketFactor = 32.0;
constexpr std::size_t kPotentialBlockSlack = 2;

// The energy side's per-point roundings: the weight cast, the exc cast and
// the product are three, so a block of k accumulations needs k + 3;
// GammaSingle(blockTerms + 4) keeps one unit of margin.
constexpr std::size_t kEnergyBlockSlack = 4;

double GammaFor(std::size_t terms, double unitRoundoff) noexcept {
    const double scaled = static_cast<double>(terms) * unitRoundoff;

    if (scaled >= 1.0)
    {
        return std::numeric_limits<double>::infinity();
    }

    return scaled / (1.0 - scaled);
}

double GammaSingle(std::size_t terms) noexcept {
    return GammaFor(terms, kUnitRoundoffSingle);
}

double GammaDouble(std::size_t terms) noexcept {
    return GammaFor(terms, kUnitRoundoffDouble);
}

} // namespace

qcx::Result<XcFp32LaneResult> EvaluateClosedShellXcFp32Lane(const XcGridEngine& engine,
                                                            const Eigen::MatrixXd& density) {
    const Eigen::Index nSigned = static_cast<Eigen::Index>(engine.AOCount());
    const std::size_t n = engine.AOCount();

    if (density.rows() != nSigned || density.cols() != nSigned)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "XcFp32Lane: density must be AOCount() x AOCount()"});
    }

    if (!density.allFinite())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "XcFp32Lane: the density must be finite"});
    }

    double maximumDensity = 0.0;

    for (Eigen::Index i = 0; i < nSigned; ++i)
    {
        for (Eigen::Index j = 0; j < nSigned; ++j)
        {
            maximumDensity = std::max(maximumDensity, std::abs(density(i, j)));
        }
    }

    for (Eigen::Index i = 0; i < nSigned; ++i)
    {
        for (Eigen::Index j = i + 1; j < nSigned; ++j)
        {
            if (std::abs(density(i, j) - density(j, i)) > 1e-10 * std::max(1.0, maximumDensity))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "XcFp32Lane: the density must be symmetric"});
            }
        }
    }

    const excgrid::XcFunctional& functional = engine.Functional();

    if (functional.RequiredMask().Test(excgrid::Component::TauA) ||
        functional.RequiredMask().Test(excgrid::Component::TauB))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kUnimplemented,
            "XcFp32Lane: a functional that reads the kinetic-energy density is not served by the "
            "fp32 assembly lane"});
    }

    const bool usesGradient = functional.UsesGradient();
    std::vector<float> halfDensity(n * n);

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            halfDensity[mu * n + nu] = static_cast<float>(
                0.5 * density(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)));
        }
    }

    float maximumHalfDensity = 0.0f;

    for (const float value : halfDensity)
    {
        maximumHalfDensity = std::max(maximumHalfDensity, std::abs(value));
    }

    const std::size_t blockCount = engine.Grid().BlockCount();
    const excgrid::BlockGrid& grid = engine.Grid();
    const AoEvaluator& evaluator = engine.Evaluator();
    std::vector<double> values(n, 0.0);
    std::vector<double> gradients(3 * n, 0.0);
    std::vector<float> phi(n, 0.0f);
    std::vector<float> grad(3 * n, 0.0f);
    std::vector<float> blockPotential(n * n, 0.0f);
    Eigen::MatrixXd potential = Eigen::MatrixXd::Zero(nSigned, nSigned);
    double energy = 0.0;
    double energyAssemblyBound = 0.0;
    double potentialAssemblyBound = 0.0;
    double totalEnergyAbs = 0.0;
    double totalPotentialAbs = 0.0;
    double pointQuantityBound = 0.0;
    std::size_t points = 0;

    for (const excgrid::Block& block : grid.Blocks())
    {
        std::fill(blockPotential.begin(), blockPotential.end(), 0.0f);
        float blockEnergy = 0.0f;
        double blockEnergyAbs = 0.0;
        double blockPotentialAbs = 0.0;

        for (std::size_t index = 0; index < block.pointCount; ++index)
        {
            const std::array<double, 3>& point = block.points[index];
            const double weight = block.weights[index];
            const float floatWeight = static_cast<float>(weight);

            if (usesGradient)
            {
                evaluator.EvaluateGradients(point, values, gradients);
            } else
            {
                evaluator.Evaluate(point, values);
            }

            float phiMax = 0.0f;
            float gradMax = 0.0f;

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                phi[mu] = static_cast<float>(values[mu]);
                phiMax = std::max(phiMax, std::abs(phi[mu]));

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    const float value =
                        usesGradient ? static_cast<float>(gradients[3 * mu + axis]) : 0.0f;
                    grad[3 * mu + axis] = value;
                    gradMax = std::max(gradMax, std::abs(value));
                }
            }

            // The point quantities in binary32: rho and the density gradient
            // of half the spin-summed density.
            float rho = 0.0f;
            std::array<float, 3> densityGradient{0.0f, 0.0f, 0.0f};

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                float contractedValue = 0.0f;
                std::array<float, 3> contractedGradient{0.0f, 0.0f, 0.0f};

                for (std::size_t nu = 0; nu < n; ++nu)
                {
                    const float element = halfDensity[mu * n + nu];
                    contractedValue += element * phi[nu];

                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        contractedGradient[axis] += element * grad[3 * nu + axis];
                    }
                }

                rho += phi[mu] * contractedValue;

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    densityGradient[axis] +=
                        grad[3 * mu + axis] * contractedValue + phi[mu] * contractedGradient[axis];
                }
            }

            float sigma = 0.0f;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                sigma += densityGradient[axis] * densityGradient[axis];
            }

            // The rounding estimate of the point quantities themselves (not
            // propagated through the kernel).
            const double pointEstimateRho = GammaSingle(2 * n + 2) * static_cast<double>(n * n) *
                                            static_cast<double>(maximumHalfDensity) *
                                            static_cast<double>(phiMax) *
                                            static_cast<double>(phiMax);
            const double pointEstimateGradient =
                GammaSingle(2 * n + 2) * 2.0 * static_cast<double>(n * n) *
                static_cast<double>(maximumHalfDensity) * static_cast<double>(phiMax) *
                static_cast<double>(gradMax);
            const double pointEstimateSigma =
                6.0 * static_cast<double>(gradMax) * pointEstimateGradient +
                GammaSingle(4) * 3.0 * static_cast<double>(gradMax) * static_cast<double>(gradMax);
            pointQuantityBound =
                std::max(pointQuantityBound, pointEstimateRho + pointEstimateSigma);

            excgrid::PointInputs inputs;
            inputs.Set(excgrid::Component::RhoA, static_cast<double>(rho));
            inputs.Set(excgrid::Component::RhoB, static_cast<double>(rho));
            inputs.Set(excgrid::Component::SigmaAa, static_cast<double>(sigma));
            inputs.Set(excgrid::Component::SigmaAb, static_cast<double>(sigma));
            inputs.Set(excgrid::Component::SigmaBb, static_cast<double>(sigma));
            inputs.Set(excgrid::Component::TauA, 0.0);
            inputs.Set(excgrid::Component::TauB, 0.0);
            excgrid::PointResult result;
            const excgrid::KernelStatus status = functional.EvaluatePoint(inputs, result);

            if (status != excgrid::KernelStatus::kOk)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kUnimplemented,
                    std::string("XcFp32Lane: the functional refused the point inputs (") +
                        std::string(excgrid::DescribeStatus(status)) + ")"});
            }

            const double vrhoADouble = result.first[excgrid::IndexOf(excgrid::Component::RhoA)];
            const double vrhoBDouble = result.first[excgrid::IndexOf(excgrid::Component::RhoB)];
            const double vsigmaAaDouble =
                usesGradient ? result.first[excgrid::IndexOf(excgrid::Component::SigmaAa)] : 0.0;
            const double vsigmaAbDouble =
                usesGradient ? result.first[excgrid::IndexOf(excgrid::Component::SigmaAb)] : 0.0;
            const double vsigmaBbDouble =
                usesGradient ? result.first[excgrid::IndexOf(excgrid::Component::SigmaBb)] : 0.0;
            const float exc = static_cast<float>(result.exc);
            const float vrhoA = static_cast<float>(vrhoADouble);
            const float vrhoB = static_cast<float>(vrhoBDouble);
            const float vsigmaAa = static_cast<float>(vsigmaAaDouble);
            const float vsigmaAb = static_cast<float>(vsigmaAbDouble);
            const float vsigmaBb = static_cast<float>(vsigmaBbDouble);

            blockEnergy += floatWeight * exc;
            blockEnergyAbs +=
                static_cast<double>(std::abs(floatWeight)) * static_cast<double>(std::abs(exc));

            // The restricted potential dE/dD = 1/2 (V_alpha + V_beta) for
            // D_alpha = D_beta = D / 2: the mean density derivative and the
            // summed gradient weight G_r = (vsigma_aa + vsigma_ab + vsigma_bb)
            // grad rho.
            const float vrhoRestricted = 0.5f * (vrhoA + vrhoB);
            const float gradientWeight = vsigmaAa + vsigmaAb + vsigmaBb;
            std::array<float, 3> gradientWeightVector{};

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradientWeightVector[axis] = gradientWeight * densityGradient[axis];
            }

            std::vector<float> gradientDot(n, 0.0f);

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                gradientDot[mu] = gradientWeightVector[0] * grad[3 * mu + 0] +
                                  gradientWeightVector[1] * grad[3 * mu + 1] +
                                  gradientWeightVector[2] * grad[3 * mu + 2];
            }

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                const float valueMu = phi[mu];
                const float vrhoPhi = vrhoRestricted * valueMu + gradientDot[mu];

                for (std::size_t nu = 0; nu < n; ++nu)
                {
                    const float term = vrhoPhi * phi[nu] + valueMu * gradientDot[nu];
                    blockPotential[mu * n + nu] += floatWeight * term;
                }
            }

            // The per-contribution magnitude bracket of the binary32
            // assembly rounding, derived above: the kernel outputs' casts,
            // the restricted-potential arithmetic, the product and the
            // weight cast, all bounded through the two rank-2 terms by the
            // robust sums Wv and Ws.
            const double weightMagnitude = std::abs(weight);
            const double rhoMagnitude = std::abs(vrhoADouble) + std::abs(vrhoBDouble);
            const double sigmaMagnitude =
                std::abs(vsigmaAaDouble) + std::abs(vsigmaAbDouble) + std::abs(vsigmaBbDouble);
            const double gradientInputMagnitude =
                static_cast<double>(std::abs(densityGradient[0])) +
                static_cast<double>(std::abs(densityGradient[1])) +
                static_cast<double>(std::abs(densityGradient[2]));
            const double phiMagnitude = static_cast<double>(phiMax);
            const double gradMagnitude = static_cast<double>(gradMax);
            const double termBound =
                weightMagnitude *
                (kPotentialRhoBracketFactor * rhoMagnitude * phiMagnitude * phiMagnitude +
                 kPotentialGradientBracketFactor * sigmaMagnitude * gradientInputMagnitude *
                     gradMagnitude * phiMagnitude);
            blockPotentialAbs += termBound;
            ++points;
        }

        const std::size_t blockTerms = std::max<std::size_t>(block.pointCount, 1);
        energy += static_cast<double>(blockEnergy);
        energyAssemblyBound += GammaSingle(blockTerms + kEnergyBlockSlack) * blockEnergyAbs;
        totalEnergyAbs += blockEnergyAbs;
        potentialAssemblyBound +=
            GammaSingle(blockTerms + kPotentialBlockSlack) * blockPotentialAbs;
        totalPotentialAbs += blockPotentialAbs;

        for (std::size_t mu = 0; mu < n; ++mu)
        {
            for (std::size_t nu = 0; nu < n; ++nu)
            {
                potential(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) +=
                    static_cast<double>(blockPotential[mu * n + nu]);
            }
        }
    }

    const std::size_t reductionTerms = std::max<std::size_t>(blockCount, 1) + 1;
    energyAssemblyBound += GammaDouble(reductionTerms) * totalEnergyAbs;
    potentialAssemblyBound += GammaDouble(reductionTerms) * totalPotentialAbs;

    XcFp32LaneResult laneResult;
    laneResult.energy = energy;
    laneResult.potential = std::move(potential);
    laneResult.energyAssemblyBound = energyAssemblyBound;
    laneResult.potentialAssemblyBound = potentialAssemblyBound;
    laneResult.pointQuantityBound = pointQuantityBound;
    laneResult.points = points;
    return laneResult;
}

} // namespace qcx::grid
