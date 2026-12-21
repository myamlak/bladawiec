#include "qcx/response/transition_properties.hpp"

#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

inline constexpr double kNtoWeightFloor = 1e-12;
inline constexpr double kDominantPairWeight = 0.1;

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(columns));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                tensor(row, column);
        }
    }

    return matrix;
}

// The full-layout vector: active-index lists are expanded into the full
// rotation space.
qcx::Result<std::vector<double>> ExpandToFull(const RotationSpace& space,
                                              const std::vector<double>& vector) {
    if (vector.size() != space.Dimension())
    {
        return std::unexpected(
            Invalid("transition properties: a state vector does not hold the space dimension"));
    }

    if (space.activeIndices.empty())
    {
        return vector;
    }

    std::vector<double> full(space.FullDimension(), 0.0);

    for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
    {
        full[space.activeIndices[entry]] = vector[entry];
    }

    return full;
}

// One spin block's amplitude matrix, occupied rows by virtual columns, from
// the flattened occupied-major layout starting at fullOffset.
Eigen::MatrixXd BlockOf(const std::vector<double>& full,
                        std::size_t occupied,
                        std::size_t virtuals,
                        std::size_t fullOffset) {
    Eigen::MatrixXd block = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(occupied),
                                                  static_cast<Eigen::Index>(virtuals));

    for (std::size_t i = 0; i < occupied; ++i)
    {
        for (std::size_t a = 0; a < virtuals; ++a)
        {
            block(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a)) =
                full[fullOffset + i * virtuals + a];
        }
    }

    return block;
}

Eigen::MatrixXd MoBlock(const SpinBlocks& blocks, const Eigen::MatrixXd& aoOperator) {
    return blocks.occupied.transpose() * aoOperator * blocks.virtuals;
}

void AppendDominantPairs(const Eigen::MatrixXd& amplitudes,
                         double total,
                         std::uint8_t spin,
                         std::vector<DominantPair>& pairs) {
    if (!(total > 0.0))
    {
        return;
    }

    for (Eigen::Index i = 0; i < amplitudes.rows(); ++i)
    {
        for (Eigen::Index a = 0; a < amplitudes.cols(); ++a)
        {
            const double weight = amplitudes(i, a) * amplitudes(i, a) / total;

            if (weight >= kDominantPairWeight)
            {
                pairs.push_back(DominantPair{
                    static_cast<std::size_t>(i), static_cast<std::size_t>(a), spin, weight});
            }
        }
    }
}

// The <S^2> of a Tamm-Dancoff state on an unrestricted reference, from the
// spin-density transition amplitudes and the alpha-beta orbital overlap.
// With the alpha orbitals as the common spatial basis, P is the projector
// onto the occupied beta orbitals, A the projector onto the occupied alpha
// orbitals, X and Y the alpha and beta amplitude matrices in that basis
// (Y = T_V X_beta^T T_O^T), and N the Tamm-Dancoff norm,
//     <S^2> = M_s(M_s + 1) + n_beta - Q / N,
//     Q = Tr(AP) N + Tr(X^T P X) - Tr(X P X^T)
//         + Tr(Y^T A Y) - Tr(Y A Y^T) + 2 sum_pq X_pq Y_pq.
qcx::Result<double> UnrestrictedSpinSquared(const Eigen::MatrixXd& overlap,
                                            const SpinBlocks& alphaBlocks,
                                            const SpinBlocks& betaBlocks,
                                            const Eigen::MatrixXd& xAlpha,
                                            const Eigen::MatrixXd& xBeta) {
    const Eigen::Index numBasis = overlap.rows();
    const Eigen::Index occupiedAlpha = alphaBlocks.occupied.cols();
    const Eigen::Index occupiedBeta = betaBlocks.occupied.cols();

    if (alphaBlocks.virtuals.cols() + occupiedAlpha != numBasis ||
        betaBlocks.virtuals.cols() + occupiedBeta != numBasis)
    {
        return std::unexpected(Invalid(
            "transition properties: the unrestricted spin-squared formula needs the complete "
            "orbital sets (occupied plus virtual = numBasisFunctions)"));
    }

    const double norm = xAlpha.squaredNorm() + xBeta.squaredNorm();

    if (!(norm > 0.0))
    {
        return std::unexpected(
            Invalid("transition properties: a zero state vector has no transition properties"));
    }

    Eigen::MatrixXd coefficientsAlpha(numBasis, numBasis);
    coefficientsAlpha.leftCols(occupiedAlpha) = alphaBlocks.occupied;
    coefficientsAlpha.rightCols(numBasis - occupiedAlpha) = alphaBlocks.virtuals;
    Eigen::MatrixXd coefficientsBeta(numBasis, numBasis);
    coefficientsBeta.leftCols(occupiedBeta) = betaBlocks.occupied;
    coefficientsBeta.rightCols(numBasis - occupiedBeta) = betaBlocks.virtuals;

    const Eigen::MatrixXd transfer = coefficientsAlpha.transpose() * overlap * coefficientsBeta;
    const Eigen::MatrixXd betaOccupied = transfer.leftCols(occupiedBeta);
    const Eigen::MatrixXd betaVirtual = transfer.rightCols(numBasis - occupiedBeta);
    const Eigen::MatrixXd betaOccupiedProjector = betaOccupied * betaOccupied.transpose();

    Eigen::MatrixXd x = Eigen::MatrixXd::Zero(numBasis, numBasis);
    x.block(occupiedAlpha, 0, numBasis - occupiedAlpha, occupiedAlpha) = xAlpha.transpose();
    const Eigen::MatrixXd y = betaVirtual * xBeta.transpose() * betaOccupied.transpose();

    const double occupiedOverlap =
        betaOccupiedProjector.topLeftCorner(occupiedAlpha, occupiedAlpha).trace();
    const double q = occupiedOverlap * norm + (x.transpose() * betaOccupiedProjector * x).trace() -
                     (x * betaOccupiedProjector * x.transpose()).trace() +
                     y.topRows(occupiedAlpha).squaredNorm() -
                     y.leftCols(occupiedAlpha).squaredNorm() + 2.0 * (x.array() * y.array()).sum();

    const double spinProjection = 0.5 * static_cast<double>(occupiedAlpha - occupiedBeta);
    return spinProjection * (spinProjection + 1.0) + static_cast<double>(occupiedBeta) - q / norm;
}

} // namespace

qcx::Result<TransitionProperties> ComputeTransitionProperties(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const ResponseReference& reference,
    const RotationSpace& space,
    const ExcitedState& state) {
    if (space.coupling == SpinCoupling::kSpinFlip)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCombinationUnserved,
                        "transition properties: spin-flip states are not served by this entry"));
    }

    if (!(state.energy > 0.0))
    {
        return std::unexpected(
            Invalid("transition properties: the excitation energy must be positive; the state "
                    "carries " +
                    std::to_string(state.energy)));
    }

    auto expandedX = ExpandToFull(space, state.x);

    if (!expandedX.has_value())
    {
        return std::unexpected(expandedX.error());
    }

    std::vector<double> expandedY;

    if (state.y.empty())
    {
        expandedY.assign(expandedX->size(), 0.0);
    } else
    {
        auto expanded = ExpandToFull(space, state.y);

        if (!expanded.has_value())
        {
            return std::unexpected(expanded.error());
        }

        expandedY = std::move(*expanded);
    }

    const bool unrestricted = space.coupling == SpinCoupling::kUnrestricted;
    const bool singlet = space.coupling == SpinCoupling::kSinglet;
    const bool triplet = space.coupling == SpinCoupling::kTriplet;
    const std::size_t occupiedAlpha = space.occupiedAlpha;
    const std::size_t virtualAlpha = space.virtualAlpha;
    const std::size_t fullAlpha = occupiedAlpha * virtualAlpha;

    if (unrestricted && !reference.beta.has_value())
    {
        return std::unexpected(
            Invalid("transition properties: the unrestricted coupling needs the reference's "
                    "beta blocks"));
    }

    if (!unrestricted && reference.beta.has_value())
    {
        return std::unexpected(
            Invalid("transition properties: the singlet and triplet couplings expect a "
                    "closed-shell reference without beta blocks"));
    }

    const Eigen::MatrixXd xAlpha = BlockOf(*expandedX, occupiedAlpha, virtualAlpha, 0);
    const Eigen::MatrixXd yAlpha = BlockOf(expandedY, occupiedAlpha, virtualAlpha, 0);
    const Eigen::MatrixXd mAlpha = xAlpha + yAlpha;
    const Eigen::MatrixXd dAlpha = xAlpha - yAlpha;

    Eigen::MatrixXd xBeta;
    Eigen::MatrixXd yBeta;
    Eigen::MatrixXd mBeta;
    Eigen::MatrixXd dBeta;

    if (unrestricted)
    {
        const std::size_t occupiedBeta = space.occupiedBeta;
        const std::size_t virtualBeta = space.virtualBeta;

        if (occupiedBeta == 0 || virtualBeta == 0)
        {
            return std::unexpected(
                Invalid("transition properties: the unrestricted coupling needs non-empty beta "
                        "occupied and virtual blocks"));
        }

        xBeta = BlockOf(*expandedX, occupiedBeta, virtualBeta, fullAlpha);
        yBeta = BlockOf(expandedY, occupiedBeta, virtualBeta, fullAlpha);
        mBeta = xBeta + yBeta;
        dBeta = xBeta - yBeta;
    }

    if (xAlpha.squaredNorm() + (unrestricted ? xBeta.squaredNorm() : 0.0) == 0.0)
    {
        return std::unexpected(
            Invalid("transition properties: a zero state vector has no transition properties"));
    }

    auto dipoleTensors = qcx::integrals::BuildDipoleMatrix(molecule, basisSet);

    if (!dipoleTensors.has_value())
    {
        return std::unexpected(dipoleTensors.error());
    }

    auto momentumTensors = qcx::integrals::BuildMomentumMatrix(molecule, basisSet);

    if (!momentumTensors.has_value())
    {
        return std::unexpected(momentumTensors.error());
    }

    TransitionProperties properties;
    const double lengthFactor = singlet ? std::numbers::sqrt2 : (triplet ? 0.0 : 1.0);
    const double velocityFactor = lengthFactor;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const Eigen::MatrixXd dipoleAo = MatrixOf((*dipoleTensors)[axis]);
        const Eigen::MatrixXd momentumAo = MatrixOf((*momentumTensors)[axis]);
        double length = 0.0;
        double velocity = 0.0;

        if (!triplet)
        {
            const Eigen::MatrixXd dipoleMo = MoBlock(reference.alpha, dipoleAo);
            const Eigen::MatrixXd momentumMo = MoBlock(reference.alpha, momentumAo);
            length += -(dipoleMo.array() * mAlpha.array()).sum();
            velocity += (momentumMo.array() * dAlpha.array()).sum();

            if (unrestricted)
            {
                const Eigen::MatrixXd dipoleBeta = MoBlock(*reference.beta, dipoleAo);
                const Eigen::MatrixXd momentumBeta = MoBlock(*reference.beta, momentumAo);
                length += -(dipoleBeta.array() * mBeta.array()).sum();
                velocity += (momentumBeta.array() * dBeta.array()).sum();
            }
        }

        properties.lengthDipole(static_cast<Eigen::Index>(axis)) = lengthFactor * length;
        properties.velocityDipole(static_cast<Eigen::Index>(axis)) = velocityFactor * velocity;
    }

    properties.oscillatorStrengthLength =
        (2.0 / 3.0) * state.energy * properties.lengthDipole.squaredNorm();
    properties.oscillatorStrengthVelocity =
        (2.0 / 3.0) * properties.velocityDipole.squaredNorm() / state.energy;

    if (singlet)
    {
        properties.spinSquared = 0.0;
    } else if (triplet)
    {
        properties.spinSquared = 2.0;
    } else if (!state.y.empty())
    {
        // The unrestricted formula is the Tamm-Dancoff one; an RPA state
        // carries Y amplitudes and its spin-squared expectation is left
        // uncomputed rather than evaluated with a formula that does not
        // apply.
        properties.spinSquaredComputed = false;
    } else
    {
        auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basisSet);

        if (!overlap.has_value())
        {
            return std::unexpected(overlap.error());
        }

        auto spinSquared = UnrestrictedSpinSquared(
            MatrixOf(*overlap), reference.alpha, *reference.beta, xAlpha, xBeta);

        if (!spinSquared.has_value())
        {
            return std::unexpected(spinSquared.error());
        }

        properties.spinSquared = *spinSquared;
    }

    // The natural transition orbitals: the closed-shell SVD of the MO
    // amplitude matrix, and the Loewdin-metric SVD of the spin-summed AO
    // transition density for the unrestricted coupling.
    if (unrestricted)
    {
        const Eigen::MatrixXd transitionAo =
            reference.alpha.occupied * mAlpha * reference.alpha.virtuals.transpose() +
            reference.beta->occupied * mBeta * reference.beta->virtuals.transpose();
        const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basisSet);

        if (!overlap.has_value())
        {
            return std::unexpected(overlap.error());
        }

        const Eigen::MatrixXd overlapMatrix = MatrixOf(*overlap);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlapSolver(overlapMatrix);

        if (overlapSolver.info() != Eigen::Success || overlapSolver.eigenvalues()(0) <= 0.0)
        {
            return std::unexpected(
                Invalid("transition properties: the AO overlap matrix is not positive definite"));
        }

        Eigen::VectorXd rootValues = overlapSolver.eigenvalues();
        Eigen::VectorXd inverseRootValues = rootValues;

        for (Eigen::Index index = 0; index < rootValues.size(); ++index)
        {
            rootValues(index) = std::sqrt(rootValues(index));
            inverseRootValues(index) = 1.0 / rootValues(index);
        }

        const Eigen::MatrixXd rootOverlap = overlapSolver.eigenvectors() * rootValues.asDiagonal() *
                                            overlapSolver.eigenvectors().transpose();
        const Eigen::MatrixXd inverseRootOverlap = overlapSolver.eigenvectors() *
                                                   inverseRootValues.asDiagonal() *
                                                   overlapSolver.eigenvectors().transpose();
        const Eigen::MatrixXd metricAmplitude = rootOverlap * transitionAo * rootOverlap;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(metricAmplitude,
                                              Eigen::ComputeFullU | Eigen::ComputeFullV);
        const Eigen::VectorXd singular = svd.singularValues();
        double squaredSum = 0.0;

        for (Eigen::Index index = 0; index < singular.size(); ++index)
        {
            squaredSum += singular(index) * singular(index);
        }

        if (squaredSum > 0.0)
        {
            std::vector<Eigen::Index> kept;

            for (Eigen::Index index = 0; index < singular.size(); ++index)
            {
                const double weight = singular(index) * singular(index) / squaredSum;

                if (weight >= kNtoWeightFloor)
                {
                    kept.push_back(index);
                    properties.nto.weights.push_back(weight);
                }
            }

            const auto count = static_cast<Eigen::Index>(kept.size());
            properties.nto.holes.resize(transitionAo.rows(), count);
            properties.nto.particles.resize(transitionAo.rows(), count);

            for (Eigen::Index column = 0; column < count; ++column)
            {
                const auto source =
                    static_cast<Eigen::Index>(kept[static_cast<std::size_t>(column)]);
                properties.nto.holes.col(column) = inverseRootOverlap * svd.matrixU().col(source);
                properties.nto.particles.col(column) =
                    inverseRootOverlap * svd.matrixV().col(source);
            }
        } else
        {
            properties.nto.holes.resize(transitionAo.rows(), 0);
            properties.nto.particles.resize(transitionAo.rows(), 0);
        }
    } else
    {
        const Eigen::MatrixXd transitionMo = mAlpha;
        const double transitionNorm = transitionMo.squaredNorm();

        if (transitionNorm > 0.0)
        {
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(transitionMo,
                                                  Eigen::ComputeFullU | Eigen::ComputeFullV);
            const Eigen::VectorXd singular = svd.singularValues();
            double squaredSum = 0.0;

            for (Eigen::Index index = 0; index < singular.size(); ++index)
            {
                squaredSum += singular(index) * singular(index);
            }

            std::vector<Eigen::Index> kept;

            for (Eigen::Index index = 0; index < singular.size(); ++index)
            {
                const double weight = singular(index) * singular(index) / squaredSum;

                if (weight >= kNtoWeightFloor)
                {
                    kept.push_back(index);
                    properties.nto.weights.push_back(weight);
                }
            }

            const auto count = static_cast<Eigen::Index>(kept.size());
            properties.nto.holes.resize(reference.alpha.occupied.rows(), count);
            properties.nto.particles.resize(reference.alpha.virtuals.rows(), count);

            for (Eigen::Index column = 0; column < count; ++column)
            {
                const auto source =
                    static_cast<Eigen::Index>(kept[static_cast<std::size_t>(column)]);
                properties.nto.holes.col(column) =
                    reference.alpha.occupied * svd.matrixU().col(source);
                properties.nto.particles.col(column) =
                    reference.alpha.virtuals * svd.matrixV().col(source);
            }
        } else
        {
            properties.nto.holes.resize(reference.alpha.occupied.rows(), 0);
            properties.nto.particles.resize(reference.alpha.virtuals.rows(), 0);
        }
    }

    const double amplitudeTotal = mAlpha.squaredNorm() + (unrestricted ? mBeta.squaredNorm() : 0.0);

    if (amplitudeTotal > 0.0)
    {
        AppendDominantPairs(
            mAlpha, amplitudeTotal, static_cast<std::uint8_t>(0), properties.dominantPairs);

        if (unrestricted)
        {
            AppendDominantPairs(
                mBeta, amplitudeTotal, static_cast<std::uint8_t>(1), properties.dominantPairs);
        }

        std::stable_sort(properties.dominantPairs.begin(),
                         properties.dominantPairs.end(),
                         [](const DominantPair& left, const DominantPair& right) {
                             return left.weight > right.weight;
                         });
    }

    return properties;
}

} // namespace qcx::response
