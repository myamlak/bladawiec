// The one-shot Bunch-Kaufman inertia factorisation and the public SCF
// curvature certificate seam.

#include "bunch_kaufman.hpp"
#include "qcx/scf/curvature_certificate.hpp"
#include "qcx/scf/refusals.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>

namespace {

Eigen::MatrixXd RotatedDiagonal(const Eigen::VectorXd& eigenvalues) {
    const Eigen::Index n = eigenvalues.size();
    const Eigen::MatrixXd basisMatrix =
        Eigen::MatrixXd::Random(n, n) + Eigen::MatrixXd::Identity(n, n);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(basisMatrix);
    const Eigen::MatrixXd orthogonal = qr.householderQ();
    return orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
}

TEST(BunchKaufmanTest, TwoByTwoPivotIsFoundAndCounted) {
    Eigen::MatrixXd matrix(2, 2);
    matrix << 0.0, 1.0, 1.0, 0.0;
    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
    EXPECT_EQ(factorisation.blockSize[0], 2);
    EXPECT_EQ(factorisation.negativeCount, 1U);
    EXPECT_EQ(factorisation.zeroCount, 0U);
    EXPECT_NEAR(factorisation.offDiagonal[0], 1.0, 1e-15);
    EXPECT_LE(factorisation.residualFrobenius, factorisation.residualBound);
    EXPECT_LT(factorisation.residualBound, 1e-14);
}

TEST(BunchKaufmanTest, InertiaMatchesTheEigenvalueSigns) {
    for (int n = 1; n <= 8; ++n)
    {
        for (int seed = 1; seed <= 6; ++seed)
        {
            const Eigen::MatrixXd basisMatrix =
                Eigen::MatrixXd::Random(n, n) + Eigen::MatrixXd::Identity(n, n);
            const Eigen::HouseholderQR<Eigen::MatrixXd> qr(basisMatrix);
            const Eigen::MatrixXd orthogonal = qr.householderQ();
            Eigen::VectorXd eigenvalues(n);

            for (int i = 0; i < n; ++i)
            {
                const double sign = ((i + seed) % 3 == 0) ? -1.0 : 1.0;
                eigenvalues(i) =
                    sign * (0.2 + 0.1 * static_cast<double>(i) + static_cast<double>(seed));
            }

            const Eigen::MatrixXd matrix =
                orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
            const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
            std::size_t expectedNegative = 0;

            for (int i = 0; i < n; ++i)
            {
                if (eigenvalues(i) < 0.0)
                {
                    ++expectedNegative;
                }
            }

            EXPECT_EQ(factorisation.negativeCount, expectedNegative)
                << "n=" << n << " seed=" << seed;
            EXPECT_EQ(factorisation.zeroCount, 0U);
            EXPECT_LE(factorisation.residualFrobenius, factorisation.residualBound);
            EXPECT_LT(factorisation.residualBound, 1e-12 * matrix.norm());
        }
    }
}

TEST(BunchKaufmanTest, SingularZeroMatrixIsAllZeroPivots) {
    const Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(4, 4);
    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
    EXPECT_EQ(factorisation.negativeCount, 0U);
    EXPECT_EQ(factorisation.zeroCount, 4U);
    EXPECT_LT(factorisation.residualBound, 1e-30);
}

TEST(BunchKaufmanTest, ShiftedFactorisationCertifiesTheLowerBound) {
    constexpr Eigen::Index kDim = 30;
    const Eigen::MatrixXd basisMatrix =
        Eigen::MatrixXd::Random(kDim, kDim) + Eigen::MatrixXd::Identity(kDim, kDim);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(basisMatrix);
    const Eigen::MatrixXd orthogonal = qr.householderQ();
    Eigen::VectorXd eigenvalues(kDim);

    for (Eigen::Index i = 0; i < kDim; ++i)
    {
        eigenvalues(i) = 0.5 + 0.3 * static_cast<double>(i);
    }

    eigenvalues(0) = 0.75;
    const Eigen::MatrixXd matrix = orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
    const double smallest = eigenvalues.minCoeff();
    const double shift = smallest - 1e-3;
    const Eigen::MatrixXd shifted = matrix - shift * Eigen::MatrixXd::Identity(kDim, kDim);
    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(shifted);
    EXPECT_EQ(factorisation.negativeCount, 0U);
    EXPECT_LE(shift - factorisation.residualBound, smallest);
    EXPECT_GE(shift - factorisation.residualBound, smallest - 1e-2);
    EXPECT_LT(factorisation.residualBound, 1e-10);

    const Eigen::MatrixXd above =
        matrix - (smallest + 1e-3) * Eigen::MatrixXd::Identity(kDim, kDim);
    const auto aboveFactorisation = qcx::scf::internal::FactoriseBunchKaufman(above);
    EXPECT_EQ(aboveFactorisation.negativeCount, 1U);
}

TEST(BunchKaufmanTest, ZeroDiagonalMatrixUsesTwoByTwoPivotsAndCertifiesTheResidual) {
    constexpr Eigen::Index kDim = 7;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDim, kDim);

    for (Eigen::Index i = 0; i < kDim; ++i)
    {
        for (Eigen::Index j = i + 1; j < kDim; ++j)
        {
            const double value = 0.3 + 0.2 * static_cast<double>((i + j) % 4);
            matrix(i, j) = value;
            matrix(j, i) = value;
        }
    }

    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
    std::size_t expectedNegative = 0;
    bool hasTwoByTwo = false;

    for (Eigen::Index i = 0; i < kDim; ++i)
    {
        if (solver.eigenvalues()(i) < 0.0)
        {
            ++expectedNegative;
        }
    }

    Eigen::MatrixXd lower = factorisation.lower;
    Eigen::MatrixXd diagonal = Eigen::MatrixXd::Zero(kDim, kDim);
    Eigen::MatrixXd permuted(kDim, kDim);

    for (std::size_t i = 0; i < static_cast<std::size_t>(kDim);)
    {
        const auto ei = static_cast<Eigen::Index>(i);

        if (factorisation.blockSize[i] == 1)
        {
            diagonal(ei, ei) = factorisation.diagonal[i];
            ++i;
        } else
        {
            const auto ej = static_cast<Eigen::Index>(i + 1);
            diagonal(ei, ei) = factorisation.diagonal[i];
            diagonal(ej, ej) = factorisation.diagonal[i + 1];
            diagonal(ei, ej) = factorisation.offDiagonal[i];
            diagonal(ej, ei) = factorisation.offDiagonal[i];
            hasTwoByTwo = true;
            i += 2;
        }
    }

    for (std::size_t i = 0; i < static_cast<std::size_t>(kDim); ++i)
    {
        for (std::size_t j = 0; j < static_cast<std::size_t>(kDim); ++j)
        {
            permuted(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                matrix(static_cast<Eigen::Index>(factorisation.permuted[i]),
                       static_cast<Eigen::Index>(factorisation.permuted[j]));
        }
    }

    const Eigen::MatrixXd residual = permuted - lower * diagonal * lower.transpose();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> residualSolver(residual.transpose() *
                                                                        residual);
    const double spectralNorm = std::sqrt(std::max(0.0, residualSolver.eigenvalues().maxCoeff()));
    EXPECT_TRUE(hasTwoByTwo);
    EXPECT_EQ(factorisation.negativeCount, expectedNegative);
    EXPECT_NEAR(residual.norm(), factorisation.residualFrobenius, 1e-12 * matrix.norm());
    EXPECT_LE(spectralNorm, factorisation.residualBound);
    EXPECT_LT(factorisation.residualBound, 1e-12 * matrix.norm());
}

TEST(BunchKaufmanTest, ExactSignTestsIgnoreRoundingAndUnderflow) {
    const double unit = std::ldexp(1.0, -52);
    const double upper = 1.0 + unit;
    const double lower = 1.0 - unit;
    // The naive determinant rounds to exactly zero; the exact determinant is
    // negative by 2^-104.
    EXPECT_EQ(upper * lower - 1.0, 0.0);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(upper, lower, 1.0), -1);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(3.0, 12.0, 6.0), 0);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(2.0, 3.0, 1.0), 1);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(-2.0, 3.0, 1.0), -1);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(0.0, 5.0, 2.0), -1);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(3.0, 0.0, 2.0), -1);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(0.0, 0.0, 0.0), 0);
    // Products that underflow to zero in binary64 keep their exact order.
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(1e-200, 1e-200, 2e-200), -1);
    EXPECT_EQ(qcx::scf::internal::ExactDeterminantSign(2e-200, 2e-200, 1e-200), 1);
    // Verified trace sign.
    EXPECT_EQ(qcx::scf::internal::ExactSumSign(1.0, -1.0), 0);
    EXPECT_EQ(qcx::scf::internal::ExactSumSign(1.0, -1.0 + std::ldexp(1.0, -53)), 1);
    EXPECT_EQ(qcx::scf::internal::ExactSumSign(-1.0, 1.0 - std::ldexp(1.0, -53)), -1);
    EXPECT_EQ(qcx::scf::internal::ExactSumSign(-0.5, -0.25), -1);
}

TEST(CurvatureCertificateTest, SymmetrisationAndAsymmetryAreRecorded) {
    Eigen::MatrixXd matrix(3, 3);
    matrix << 2.0, 0.25, 0.0, 0.25, 3.0, 0.5, 0.0, 0.5, 4.0;
    const auto symmetric = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(symmetric.has_value()) << symmetric.error().message;
    EXPECT_DOUBLE_EQ(symmetric->asymmetryUpper, 0.0);
    EXPECT_GT(symmetric->symmetrisationErrorUpper, 0.0);
    EXPECT_LT(symmetric->symmetrisationErrorUpper, 1e-14);
    EXPECT_GT(symmetric->shiftRoundingUpper, 0.0);
    EXPECT_LT(symmetric->shiftRoundingUpper, 1e-14);
    EXPECT_GE(symmetric->lowestModeResidual, 0.0);

    constexpr double kAsymmetry = 1e-12;
    Eigen::MatrixXd skewed = matrix;
    skewed(0, 1) += kAsymmetry;
    const auto skewedCertificate = qcx::scf::CertifyCurvature(skewed);
    ASSERT_TRUE(skewedCertificate.has_value()) << skewedCertificate.error().message;
    // ||0.5 (H - H^T)||_2 is |kAsymmetry| / 2; the recorded Frobenius bound
    // encloses it and is at most twice it.
    EXPECT_GE(skewedCertificate->asymmetryUpper, 0.5 * kAsymmetry);
    EXPECT_LT(skewedCertificate->asymmetryUpper, 2.0 * kAsymmetry);
    EXPECT_LE(skewedCertificate->muLowerForRepresentedMatrix,
              skewedCertificate->shiftedPivot - skewedCertificate->factorisationResidualUpper);
}

TEST(CurvatureCertificateTest, KnownSmallestEigenvalueIsCertified) {
    Eigen::VectorXd eigenvalues(6);
    eigenvalues << 0.75, 1.0, 1.5, 2.0, 2.5, 3.0;
    const Eigen::MatrixXd matrix = RotatedDiagonal(eigenvalues);
    const auto certificate = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(certificate.has_value()) << certificate.error().message;
    EXPECT_EQ(certificate->kind, qcx::scf::CurvatureCertificateKind::kCertifiedInertia);
    EXPECT_EQ(certificate->negativePivots, 0U);
    EXPECT_GE(certificate->attempts, 1U);
    EXPECT_LE(certificate->attempts, 2U);
    EXPECT_LE(certificate->muLowerForRepresentedMatrix, 0.75 + 1e-12);
    EXPECT_GE(certificate->muLowerForRepresentedMatrix, 0.75 - 1e-2);
    EXPECT_NEAR(certificate->lowestModeValue, 0.75, 1e-8);
    EXPECT_LT(certificate->lowestModeResidual, 1e-8);
    EXPECT_GT(certificate->lowestModeProducts, 0U);
    EXPECT_GE(certificate->factorisationResidualUpper, 0.0);
    EXPECT_LT(certificate->factorisationResidualUpper, 1e-10);
    EXPECT_GE(certificate->shiftRoundingUpper, 0.0);
    EXPECT_LT(certificate->shiftRoundingUpper, 1e-12);
    EXPECT_GE(certificate->symmetrisationErrorUpper, 0.0);
    EXPECT_LT(certificate->symmetrisationErrorUpper, 1e-12);
    EXPECT_GE(certificate->asymmetryUpper, 0.0);
    EXPECT_LT(certificate->asymmetryUpper, 1e-12);
    EXPECT_LE(certificate->shiftedPivot,
              certificate->lowestModeValue - certificate->lowestModeResidual);
    EXPECT_LE(certificate->muLowerForRepresentedMatrix,
              certificate->shiftedPivot - certificate->factorisationResidualUpper);
    EXPECT_NEAR(certificate->muLowerForRepresentedMatrix,
                certificate->shiftedPivot - certificate->factorisationResidualUpper -
                    certificate->shiftRoundingUpper - certificate->symmetrisationErrorUpper,
                1e-14);
}

TEST(CurvatureCertificateTest, IndefiniteMatrixCertifiesANegativeLowerBound) {
    Eigen::VectorXd eigenvalues(4);
    eigenvalues << -0.5, 0.25, 1.0, 2.0;
    const Eigen::MatrixXd matrix = RotatedDiagonal(eigenvalues);
    const auto certificate = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(certificate.has_value()) << certificate.error().message;
    EXPECT_EQ(certificate->kind, qcx::scf::CurvatureCertificateKind::kCertifiedInertia);
    EXPECT_EQ(certificate->negativePivots, 0U);
    EXPECT_LE(certificate->muLowerForRepresentedMatrix, -0.5 + 1e-12);
    EXPECT_GE(certificate->muLowerForRepresentedMatrix, -0.6);
}

TEST(CurvatureCertificateTest, NearZeroModeKeepsTheLowerBoundBelowTheMode) {
    Eigen::VectorXd eigenvalues(3);
    eigenvalues << 1e-9, 1.0, 2.0;
    const Eigen::MatrixXd matrix = RotatedDiagonal(eigenvalues);
    const auto certificate = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(certificate.has_value()) << certificate.error().message;
    EXPECT_EQ(certificate->kind, qcx::scf::CurvatureCertificateKind::kCertifiedInertia);
    EXPECT_TRUE(std::isfinite(certificate->muLowerForRepresentedMatrix));
    EXPECT_LE(certificate->muLowerForRepresentedMatrix, 1e-9 + 1e-14);
    EXPECT_GE(certificate->muLowerForRepresentedMatrix, -1e-4);
}

TEST(CurvatureCertificateTest, FactorisationResidualPerturbationStaysBelowTheExactMode) {
    Eigen::VectorXd eigenvalues(4);
    eigenvalues << 0.5, 0.8, 1.4, 2.2;
    const Eigen::MatrixXd matrix = RotatedDiagonal(eigenvalues);
    const auto base = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(base.has_value()) << base.error().message;
    EXPECT_NEAR(base->muLowerForRepresentedMatrix,
                base->shiftedPivot - base->factorisationResidualUpper - base->shiftRoundingUpper -
                    base->symmetrisationErrorUpper,
                1e-14);

    constexpr double kPerturbation = 1e-3;
    Eigen::VectorXd direction = Eigen::VectorXd::Ones(4);
    direction.normalize();
    const Eigen::MatrixXd perturbed = matrix + kPerturbation * direction * direction.transpose();
    const auto certificate = qcx::scf::CertifyCurvature(perturbed);
    ASSERT_TRUE(certificate.has_value()) << certificate.error().message;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(perturbed);
    const double exactMinimum = solver.eigenvalues()(0);
    EXPECT_LE(certificate->muLowerForRepresentedMatrix, exactMinimum + 1e-12);
    EXPECT_GE(certificate->muLowerForRepresentedMatrix, exactMinimum - 1e-3);
    EXPECT_LT(certificate->factorisationResidualUpper, 1e-10);
}

TEST(CurvatureCertificateTest, WeylBuildErrorSubtractionIsMonotone) {
    Eigen::VectorXd eigenvalues(3);
    eigenvalues << 1.0, 1.5, 2.0;
    const Eigen::MatrixXd matrix = RotatedDiagonal(eigenvalues);
    const auto certificate = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(certificate.has_value()) << certificate.error().message;
    const auto weylLower = [&certificate](double buildErrorUpper) {
        return certificate->muLowerForRepresentedMatrix - buildErrorUpper;
    };
    const double represented = weylLower(0.0);
    EXPECT_DOUBLE_EQ(represented, certificate->muLowerForRepresentedMatrix);
    double previous = represented;

    for (const double buildError : {1e-8, 1e-5, 1e-3})
    {
        const double current = weylLower(buildError);
        EXPECT_LE(current, previous);
        EXPECT_LT(current, represented);
        previous = current;
    }
}

TEST(CurvatureCertificateTest, ConditionalLowestModeRequiresExplicitSelection) {
    Eigen::VectorXd eigenvalues(3);
    eigenvalues << 1.0, 2.0, 3.0;
    const Eigen::MatrixXd matrix = RotatedDiagonal(eigenvalues);
    const auto certified = qcx::scf::CertifyCurvature(matrix);
    ASSERT_TRUE(certified.has_value()) << certified.error().message;
    EXPECT_EQ(certified->kind, qcx::scf::CurvatureCertificateKind::kCertifiedInertia);

    qcx::scf::CurvatureCertificateOptions options;
    options.allowConditionalDavidson = true;
    const auto conditional = qcx::scf::CertifyCurvature(matrix, options);
    ASSERT_TRUE(conditional.has_value()) << conditional.error().message;
    EXPECT_EQ(conditional->kind, qcx::scf::CurvatureCertificateKind::kConditionalDavidson);
    EXPECT_EQ(conditional->attempts, 0U);
    EXPECT_DOUBLE_EQ(conditional->shiftedPivot, 0.0);
    EXPECT_DOUBLE_EQ(conditional->factorisationResidualUpper, 0.0);
    EXPECT_DOUBLE_EQ(conditional->muLowerForRepresentedMatrix, conditional->lowestModeValue);
    EXPECT_GE(conditional->muLowerForRepresentedMatrix, certified->muLowerForRepresentedMatrix);
    EXPECT_NEAR(conditional->lowestModeValue, 1.0, 1e-8);
}

TEST(CurvatureCertificateTest, FailedInertiaCertificateIsRefusedByName) {
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(3, 3);
    hessian(0, 0) = 3.0;
    hessian(1, 1) = 3.01;
    hessian(2, 2) = 3.01;
    qcx::scf::CurvatureCertificateOptions options;
    options.lowestModeMaxIterations = 1;
    const auto certificate = qcx::scf::CertifyCurvature(hessian, options);
    ASSERT_FALSE(certificate.has_value());
    EXPECT_EQ(certificate.error().id, qcx::scf::refusal::kCurvatureCertificateUnavailable.id);
    EXPECT_EQ(certificate.error().code, qcx::ErrorCode::kConvergenceFailure);

    const Eigen::MatrixXd flat = 3.0 * Eigen::MatrixXd::Identity(3, 3);
    const auto flatCertificate = qcx::scf::CertifyCurvature(flat, options);
    ASSERT_TRUE(flatCertificate.has_value()) << flatCertificate.error().message;
    EXPECT_EQ(flatCertificate->kind, qcx::scf::CurvatureCertificateKind::kCertifiedInertia);
    EXPECT_EQ(flatCertificate->negativePivots, 0U);
    EXPECT_EQ(flatCertificate->attempts, 1U);
    EXPECT_NEAR(flatCertificate->muLowerForRepresentedMatrix, 3.0, 1e-5);
    EXPECT_LE(flatCertificate->muLowerForRepresentedMatrix, 3.0);
}

TEST(CurvatureCertificateTest, InvalidMatricesAndOptionsAreRefused) {
    const Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(3, 3);
    EXPECT_FALSE(qcx::scf::CertifyCurvature(Eigen::MatrixXd::Zero(0, 0)).has_value());
    EXPECT_FALSE(qcx::scf::CertifyCurvature(Eigen::MatrixXd::Zero(2, 3)).has_value());

    Eigen::MatrixXd asymmetric = matrix;
    asymmetric(0, 1) = 1e-3;
    const auto asymmetricResult = qcx::scf::CertifyCurvature(asymmetric);
    ASSERT_FALSE(asymmetricResult.has_value());
    EXPECT_EQ(asymmetricResult.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd nonFinite = matrix;
    nonFinite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto nonFiniteResult = qcx::scf::CertifyCurvature(nonFinite);
    ASSERT_FALSE(nonFiniteResult.has_value());
    EXPECT_EQ(nonFiniteResult.error().code, qcx::ErrorCode::kInvalidArgument);

    qcx::scf::CurvatureCertificateOptions options;
    options.margin = -1.0;
    EXPECT_FALSE(qcx::scf::CertifyCurvature(matrix, options).has_value());
    options = {};
    options.lowestModeTolerance = 0.0;
    EXPECT_FALSE(qcx::scf::CertifyCurvature(matrix, options).has_value());
    options = {};
    options.lowestModeMaxIterations = 0;
    EXPECT_FALSE(qcx::scf::CertifyCurvature(matrix, options).has_value());
    options = {};
    options.dimensionCeiling = 2;
    const auto ceilingResult = qcx::scf::CertifyCurvature(matrix, options);
    ASSERT_FALSE(ceilingResult.has_value());
    EXPECT_EQ(ceilingResult.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
