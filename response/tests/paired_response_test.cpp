// The paired response seam's tests (paired_response.hpp): the rotation
// space's dimension and vector layout per spin coupling and frozen core, the
// reference aggregate's defaults, and one dense implementation of the
// operator interface driven through ApplyMany and Diagonal, so the seam is
// exercised the way a solver consumes it.

#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

// A dense operator over a vector space: the test's stand-in for a physical
// operator, answering (A + B), (A - B) or A on each trial.
class DensePairedOperator final : public PairedResponseOperator {
public:
    DensePairedOperator(const RotationSpace& space, Eigen::MatrixXd a, Eigen::MatrixXd b) :
        _space(space), _a(std::move(a)), _b(std::move(b)) {}

    const RotationSpace& Space() const noexcept override {
        return _space;
    }

    qcx::Result<PairedApplyStats> ApplyMany(ResponseSymmetry symmetry,
                                            std::span<const std::vector<double>> trial,
                                            std::span<std::vector<double>> sigma) const override {
        if (sigma.size() != trial.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "a dense operator needs one output per trial"});
        }

        const auto dimension = static_cast<Eigen::Index>(_space.Dimension());
        PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = trial.size();
        stats.quartetPasses = 1;

        for (std::size_t index = 0; index < trial.size(); ++index)
        {
            if (static_cast<Eigen::Index>(trial[index].size()) != dimension)
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "trial vector has the wrong size"});
            }

            const Eigen::Map<const Eigen::VectorXd> vector(trial[index].data(), dimension);
            Eigen::VectorXd result;

            switch (symmetry)
            {
            case ResponseSymmetry::kPlus:
                result = (_a + _b) * vector;
                break;
            case ResponseSymmetry::kMinus:
                result = (_a - _b) * vector;
                break;
            case ResponseSymmetry::kTamm:
                result = _a * vector;
                break;
            default:
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "the dense operator has no such symmetry"});
            }

            sigma[index].assign(result.data(), result.data() + dimension);
        }

        return stats;
    }

    qcx::Result<std::vector<double>> Diagonal(ResponseSymmetry) const override {
        const auto dimension = static_cast<Eigen::Index>(_space.Dimension());
        std::vector<double> diagonal(static_cast<std::size_t>(dimension), 0.0);

        for (Eigen::Index index = 0; index < dimension; ++index)
        {
            diagonal[static_cast<std::size_t>(index)] = _a(index, index);
        }

        return diagonal;
    }

private:
    RotationSpace _space;
    Eigen::MatrixXd _a;
    Eigen::MatrixXd _b;
};

TEST(PairedResponseTest, TheRotationSpaceDimensionFollowsTheCouplingAndFrozenCore) {
    RotationSpace singlet;
    singlet.occupiedAlpha = 5;
    singlet.virtualAlpha = 2;
    singlet.coupling = SpinCoupling::kSinglet;
    EXPECT_EQ(singlet.Dimension(), 10u);
    singlet.frozenCore = 2;
    EXPECT_EQ(singlet.Dimension(), 6u);
    singlet.frozenCore = 7;
    EXPECT_EQ(singlet.Dimension(), 0u);

    RotationSpace triplet;
    triplet.occupiedAlpha = 5;
    triplet.virtualAlpha = 2;
    triplet.coupling = SpinCoupling::kTriplet;
    triplet.frozenCore = 1;
    EXPECT_EQ(triplet.Dimension(), 8u);

    RotationSpace unrestricted;
    unrestricted.occupiedAlpha = 5;
    unrestricted.virtualAlpha = 2;
    unrestricted.occupiedBeta = 3;
    unrestricted.virtualBeta = 2;
    unrestricted.coupling = SpinCoupling::kUnrestricted;
    EXPECT_EQ(unrestricted.Dimension(), 16u);
    unrestricted.frozenCore = 1;
    EXPECT_EQ(unrestricted.Dimension(), 12u);

    RotationSpace spinFlip;
    spinFlip.occupiedAlpha = 5;
    spinFlip.virtualAlpha = 2;
    spinFlip.occupiedBeta = 3;
    spinFlip.virtualBeta = 2;
    spinFlip.coupling = SpinCoupling::kSpinFlip;
    EXPECT_EQ(spinFlip.Dimension(), 10u);
    spinFlip.frozenCore = 1;
    EXPECT_EQ(spinFlip.Dimension(), 8u);
    EXPECT_FALSE(spinFlip.irrep.has_value());
}

TEST(PairedResponseTest, TheReferenceAggregateCarriesItsDefaults) {
    ResponseReference reference;
    EXPECT_EQ(reference.exchange.fullRange, 1.0);
    EXPECT_EQ(reference.exchange.longRange, 0.0);
    EXPECT_EQ(reference.exchange.omega, 0.0);
    EXPECT_FALSE(reference.beta.has_value());
    EXPECT_EQ(reference.stationarityResidual, 0.0);

    reference.alpha.occupied = Eigen::MatrixXd::Identity(3, 2);
    reference.alpha.virtuals = Eigen::MatrixXd::Identity(3, 1);
    reference.alpha.fockOcc = Eigen::MatrixXd::Zero(2, 2);
    reference.alpha.fockVir = Eigen::MatrixXd::Zero(1, 1);
    reference.densityAlpha = Eigen::MatrixXd::Identity(3, 3);
    reference.densityBeta = Eigen::MatrixXd::Identity(3, 3);
    reference.identity = ResponseReferenceIdentity{11, 29};
    EXPECT_EQ(reference.identity.geometry, 11u);
    EXPECT_EQ(reference.identity.density, 29u);
    EXPECT_EQ(reference.alpha.occupied.rows(), 3);
}

TEST(PairedResponseTest, ADenseOperatorAnswersTheThreeCombinationsAndTheDiagonal) {
    RotationSpace space;
    space.occupiedAlpha = 2;
    space.virtualAlpha = 2;
    space.coupling = SpinCoupling::kSinglet;
    const auto dimension = static_cast<Eigen::Index>(space.Dimension());
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(dimension, dimension);
    Eigen::MatrixXd b = Eigen::MatrixXd::Zero(dimension, dimension);

    for (Eigen::Index row = 0; row < dimension; ++row)
    {
        for (Eigen::Index column = 0; column < dimension; ++column)
        {
            a(row, column) = 0.25 * static_cast<double>(row * dimension + column + 1);
            b(row, column) = 0.125 * static_cast<double>((row + 1) * (column + 2));
        }
    }

    const DensePairedOperator dense(space, a, b);
    ASSERT_EQ(dense.Space().Dimension(), space.Dimension());

    std::vector<std::vector<double>> trials = {{1.0, 0.0, 0.5, -0.25}, {0.0, 2.0, 0.0, 1.0}};
    std::vector<std::vector<double>> sigma(trials.size());
    const std::array<std::pair<ResponseSymmetry, Eigen::MatrixXd>, 3> cases = {
        std::pair{ResponseSymmetry::kPlus, a + b},
        std::pair{ResponseSymmetry::kMinus, a - b},
        std::pair{ResponseSymmetry::kTamm, a}};

    for (const auto& [symmetry, matrix] : cases)
    {
        auto stats = dense.ApplyMany(symmetry, trials, sigma);
        ASSERT_TRUE(stats.has_value()) << stats.error().message;
        EXPECT_EQ(stats->builderCalls, 1u);
        EXPECT_EQ(stats->densities, trials.size());
        EXPECT_EQ(stats->quartetPasses, 1u);

        for (std::size_t index = 0; index < trials.size(); ++index)
        {
            const Eigen::VectorXd expected =
                matrix * Eigen::Map<const Eigen::VectorXd>(trials[index].data(), dimension);
            ASSERT_EQ(static_cast<Eigen::Index>(sigma[index].size()), dimension);

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                EXPECT_NEAR(sigma[index][static_cast<std::size_t>(entry)], expected(entry), 1e-14)
                    << index << " " << entry;
            }
        }
    }

    auto diagonal = dense.Diagonal(ResponseSymmetry::kPlus);
    ASSERT_TRUE(diagonal.has_value()) << diagonal.error().message;
    ASSERT_EQ(static_cast<Eigen::Index>(diagonal->size()), dimension);

    for (Eigen::Index entry = 0; entry < dimension; ++entry)
    {
        EXPECT_EQ((*diagonal)[static_cast<std::size_t>(entry)], a(entry, entry));
    }

    std::vector<std::vector<double>> wrongSize = {{1.0, 2.0}};
    std::vector<std::vector<double>> wrongSigma(1);
    auto refused = dense.ApplyMany(ResponseSymmetry::kPlus, wrongSize, wrongSigma);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);

    std::vector<std::vector<double>> emptySigma;
    auto missing = dense.ApplyMany(ResponseSymmetry::kPlus, trials, emptySigma);
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
} // namespace qcx::response
