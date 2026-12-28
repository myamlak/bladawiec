// The outward Hessian-build ledger helpers, audited against gradual underflow,
// shape mismatches, non-finite entries and envelope consistency.

#include "internal/f1_hessian_build_error.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <string>

namespace {

using qcx::properties::internal::AddError;
using qcx::properties::internal::ApplyHessianBuildWeyl;
using qcx::properties::internal::AssembleHessianBuildEnvelope;
using qcx::properties::internal::FrobeniusUpper;
using qcx::properties::internal::HessianBuildAddUp;
using qcx::properties::internal::HessianBuildDivUp;
using qcx::properties::internal::HessianBuildGammaUp;
using qcx::properties::internal::HessianBuildMulUp;
using qcx::properties::internal::HessianBuildSqrtUp;
using qcx::properties::internal::HessianBuildSubDown;
using qcx::properties::internal::HessianBuildTerms;
using qcx::properties::internal::MatrixError;
using qcx::properties::internal::MatrixErrorValid;
using qcx::properties::internal::ProductError;
using qcx::properties::internal::ProductErrorVector;
using qcx::properties::internal::SpectralUpperFromFrobenius;
using qcx::properties::internal::SumSpectralUpper;
using qcx::properties::internal::TermBound;
using qcx::properties::internal::ZeroError;

TermBound CertifiedTerm(double upper) {
    TermBound term;
    term.upper = upper;
    term.certified = true;
    return term;
}

HessianBuildTerms ValidTerms() {
    HessianBuildTerms terms;
    terms.hfEriTransform = CertifiedTerm(0.01);
    terms.hfFockContraction = CertifiedTerm(0.02);
    terms.hfMoBlock = CertifiedTerm(0.03);
    terms.hfHessianAction = CertifiedTerm(0.04);
    terms.xcDerivativeInterval = CertifiedTerm(0.05);
    terms.xcPotentialBlock = CertifiedTerm(0.06);
    terms.xcKernelAction = CertifiedTerm(0.07);
    terms.xcGridAccumulation = CertifiedTerm(0.08);
    terms.aoEvaluation = CertifiedTerm(0.09);
    terms.overlapTransform = CertifiedTerm(0.10);
    terms.hfOrbitalGradient = CertifiedTerm(0.20);
    terms.xcOrbitalGradient = CertifiedTerm(0.30);
    terms.rotationDimension = 10;
    terms.gridPoints = 123;
    terms.unitActions = 10;
    return terms;
}

TEST(F1HessianBuildErrorTest, ScalarHelpersAreOutwardAndFailClosed) {
    EXPECT_EQ(HessianBuildAddUp(0.0, 0.0), 0.0);
    EXPECT_GT(HessianBuildAddUp(1.0, 2.0), 3.0);
    EXPECT_TRUE(std::isinf(HessianBuildAddUp(-1.0, 2.0)));
    EXPECT_TRUE(std::isinf(HessianBuildAddUp(std::numeric_limits<double>::quiet_NaN(), 1.0)));
    EXPECT_LE(HessianBuildSubDown(1.0, 0.25), 0.75);
    EXPECT_LT(HessianBuildSubDown(1.0, 0.25), 0.75);
    EXPECT_EQ(HessianBuildSubDown(1.0, 1.0), 0.0);
    EXPECT_TRUE(std::isinf(HessianBuildSubDown(-1.0, 0.25)));
    EXPECT_EQ(HessianBuildMulUp(0.0, 4.0), 0.0);
    EXPECT_GT(HessianBuildMulUp(2.0, 3.0), 6.0);
    EXPECT_TRUE(std::isinf(HessianBuildMulUp(-1.0, 2.0)));
    EXPECT_GT(HessianBuildMulUp(1e-200, 1e-200), 0.0);
    EXPECT_GT(HessianBuildDivUp(1.0, 3.0), 1.0 / 3.0);
    EXPECT_EQ(HessianBuildDivUp(0.0, 3.0), 0.0);
    EXPECT_TRUE(std::isinf(HessianBuildDivUp(1.0, 0.0)));
    EXPECT_TRUE(std::isinf(HessianBuildDivUp(1.0, -1.0)));
    EXPECT_EQ(HessianBuildSqrtUp(0.0), 0.0);
    EXPECT_GT(HessianBuildSqrtUp(2.0), std::sqrt(2.0));
    EXPECT_TRUE(std::isinf(HessianBuildSqrtUp(-1.0)));

    EXPECT_EQ(HessianBuildGammaUp(0), 0.0);
    EXPECT_GE(HessianBuildGammaUp(1), 1.0 / 9007199254740991.0);

    for (const std::uint64_t k : {2ULL, 17ULL, 1000ULL, 100000ULL})
    {
        const double u = 1.0 / 9007199254740992.0;
        const double expected = (static_cast<double>(k) * u) / (1.0 - static_cast<double>(k) * u);
        EXPECT_GE(HessianBuildGammaUp(k), expected);
    }

    const std::uint64_t maxIndex = 9007199254740991ULL;
    EXPECT_TRUE(std::isfinite(HessianBuildGammaUp(maxIndex)));
    EXPECT_GE(HessianBuildGammaUp(maxIndex), 9007199254740991.0);
    EXPECT_TRUE(std::isinf(HessianBuildGammaUp(maxIndex + 1ULL)));
    EXPECT_TRUE(std::isinf(HessianBuildGammaUp(std::numeric_limits<std::uint64_t>::max())));
}

TEST(F1HessianBuildErrorTest, MatrixErrorsValidateShapesAndNonFiniteEntries) {
    MatrixError zero = ZeroError(2, 3);
    EXPECT_TRUE(MatrixErrorValid(zero));
    EXPECT_EQ(FrobeniusUpper(zero), 0.0);
    EXPECT_FALSE(MatrixErrorValid(ZeroError(-1, 2)));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(ZeroError(-1, 2))));

    MatrixError unset;
    EXPECT_FALSE(MatrixErrorValid(unset));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(unset)));
    EXPECT_TRUE(std::isinf(SpectralUpperFromFrobenius(unset)));

    MatrixError nanError = ZeroError(2, 2);
    nanError.component(0, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(MatrixErrorValid(nanError));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(nanError)));

    MatrixError negativeError = ZeroError(2, 2);
    negativeError.component(1, 0) = -1.0;
    EXPECT_FALSE(MatrixErrorValid(negativeError));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(negativeError)));

    MatrixError mismatch = AddError(ZeroError(2, 2), ZeroError(2, 3));
    EXPECT_FALSE(MatrixErrorValid(mismatch));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(mismatch)));

    MatrixError sum = AddError(ZeroError(2, 2), ZeroError(2, 2));
    EXPECT_TRUE(MatrixErrorValid(sum));
    EXPECT_EQ(FrobeniusUpper(sum), 0.0);

    MatrixError huge = ZeroError(1, 1);
    huge.component(0, 0) = 1e308;
    MatrixError overflowAdd = AddError(huge, huge);
    EXPECT_FALSE(overflowAdd.valid);
    EXPECT_FALSE(MatrixErrorValid(overflowAdd));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(overflowAdd)));
}

TEST(F1HessianBuildErrorTest, ProductErrorCoversPlantedErrorsAndUnderflow) {
    Eigen::MatrixXd a(2, 3);
    a << 1.0, -2.0, 0.5, 0.25, 3.0, -1.5;
    Eigen::MatrixXd b(3, 2);
    b << 0.5, 2.0, -1.0, 0.75, 1.25, -0.5;
    Eigen::MatrixXd da(2, 3);
    da << 1e-9, -2e-9, 3e-9, -4e-9, 5e-9, -6e-9;
    Eigen::MatrixXd db(3, 2);
    db << -1e-9, 2e-9, 3e-9, -4e-9, 5e-9, -6e-9;
    MatrixError errorA = ZeroError(2, 3);
    MatrixError errorB = ZeroError(3, 2);
    errorA.component = da.cwiseAbs();
    errorB.component = db.cwiseAbs();

    MatrixError bound = ProductError(a, errorA, b, errorB, 3);
    ASSERT_TRUE(MatrixErrorValid(bound));
    const Eigen::MatrixXd actual = (a + da) * (b + db) - a * b;
    EXPECT_LE(actual.norm(), FrobeniusUpper(bound));
    EXPECT_LE(actual.norm(), SpectralUpperFromFrobenius(bound));

    for (Eigen::Index row = 0; row < actual.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < actual.cols(); ++col)
        {
            EXPECT_LE(std::abs(actual(row, col)), bound.component(row, col));
        }
    }

    MatrixError mismatch = ProductError(a, errorA, Eigen::MatrixXd::Zero(2, 2), ZeroError(2, 2), 2);
    EXPECT_FALSE(MatrixErrorValid(mismatch));
    EXPECT_TRUE(std::isinf(FrobeniusUpper(mismatch)));

    // A 100-term subnormal dot product has a rounding error of dozens of
    // denorm_min; the ledger must carry the operation-counted allowance.
    const double tiny = std::nextafter(0.0, std::numeric_limits<double>::infinity());
    const Eigen::MatrixXd underA = Eigen::MatrixXd::Constant(1, 100, 1e-160);
    const Eigen::MatrixXd underB = Eigen::MatrixXd::Constant(100, 1, 1e-153);
    MatrixError underZeroA = ZeroError(1, 100);
    MatrixError underZeroB = ZeroError(100, 1);
    MatrixError underBound = ProductError(underA, underZeroA, underB, underZeroB, 100);
    ASSERT_TRUE(MatrixErrorValid(underBound));
    EXPECT_GE(underBound.component(0, 0), 26.0 * tiny);

    const Eigen::VectorXd x = Eigen::VectorXd::Constant(100, 1e-153);
    const Eigen::VectorXd dx = Eigen::VectorXd::Constant(100, 1e-160);
    auto vectorBound = ProductErrorVector(underA, underZeroA, x, dx, 100);
    ASSERT_TRUE(vectorBound.valid);
    EXPECT_GE(vectorBound.component(0), 26.0 * tiny);

    auto invalidVector = ProductErrorVector(underA, underZeroA, Eigen::VectorXd::Zero(2), dx, 2);
    EXPECT_FALSE(invalidVector.valid);
    EXPECT_EQ(invalidVector.component.size(), 0);

    const Eigen::MatrixXd hugeA = Eigen::MatrixXd::Constant(1, 2, 1e308);
    const Eigen::MatrixXd hugeB = Eigen::MatrixXd::Constant(2, 1, 10.0);
    MatrixError overflowProduct = ProductError(hugeA, ZeroError(1, 2), hugeB, ZeroError(2, 1), 2);
    EXPECT_FALSE(overflowProduct.valid);
    EXPECT_TRUE(std::isinf(FrobeniusUpper(overflowProduct)));
    auto overflowVector = ProductErrorVector(
        hugeA, ZeroError(1, 2), Eigen::VectorXd::Constant(2, 10.0), Eigen::VectorXd::Zero(2), 2);
    EXPECT_FALSE(overflowVector.valid);
    EXPECT_EQ(overflowVector.component.size(), 0);
}

TEST(F1HessianBuildErrorTest, EnvelopeAssemblyAndWeylRejectUntrustedValues) {
    const HessianBuildTerms terms = ValidTerms();
    auto assembled = AssembleHessianBuildEnvelope(terms);
    ASSERT_TRUE(assembled.ok);
    EXPECT_TRUE(assembled.envelope.allTermsCertified);
    EXPECT_EQ(assembled.envelope.rotationDimension, 10U);
    EXPECT_EQ(assembled.envelope.gridPoints, 123U);
    EXPECT_EQ(assembled.envelope.unitActions, 10U);
    const double expectedTotal =
        SumSpectralUpper({0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10});
    EXPECT_EQ(assembled.envelope.totalUpper, expectedTotal);
    EXPECT_DOUBLE_EQ(assembled.envelope.hfOrbitalGradientErrorUpper, 0.20);
    EXPECT_DOUBLE_EQ(assembled.envelope.xcOrbitalGradientErrorUpper, 0.30);

    HessianBuildTerms missing = terms;
    missing.xcKernelAction.certified = false;
    missing.xcKernelAction.missingReason = "xc kernel action missing";
    auto missingResult = AssembleHessianBuildEnvelope(missing);
    EXPECT_FALSE(missingResult.ok);
    EXPECT_EQ(missingResult.missingTerm, "xcKernelActionUpper");
    EXPECT_FALSE(missingResult.envelope.allTermsCertified);

    HessianBuildTerms negative = terms;
    negative.hfFockContraction.upper = -0.01;
    EXPECT_FALSE(AssembleHessianBuildEnvelope(negative).ok);
    HessianBuildTerms maybeNan = terms;
    maybeNan.aoEvaluation.upper = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(AssembleHessianBuildEnvelope(maybeNan).ok);
    HessianBuildTerms gradientMissing = terms;
    gradientMissing.xcOrbitalGradient.certified = false;
    EXPECT_FALSE(AssembleHessianBuildEnvelope(gradientMissing).ok);

    EXPECT_TRUE(std::isinf(SumSpectralUpper({0.1, -0.1})));
    EXPECT_TRUE(std::isinf(SumSpectralUpper({0.1, std::numeric_limits<double>::infinity()})));
    EXPECT_EQ(SumSpectralUpper({}), 0.0);
    EXPECT_TRUE(std::isinf(SumSpectralUpper({1e308, 1e308})));

    double muLower = 0.0;
    std::string refusal;
    EXPECT_TRUE(ApplyHessianBuildWeyl(1.0, assembled.envelope, muLower, refusal));
    EXPECT_EQ(muLower, HessianBuildSubDown(1.0, assembled.envelope.totalUpper));
    EXPECT_TRUE(refusal.empty());

    auto forged = assembled.envelope;
    forged.totalUpper = 0.0;
    EXPECT_FALSE(ApplyHessianBuildWeyl(1.0, forged, muLower, refusal));
    EXPECT_FALSE(refusal.empty());

    auto missingField = assembled.envelope;
    missingField.hfEriTransformUpper = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(ApplyHessianBuildWeyl(1.0, missingField, muLower, refusal));

    auto uncertified = assembled.envelope;
    uncertified.allTermsCertified = false;
    EXPECT_FALSE(ApplyHessianBuildWeyl(1.0, uncertified, muLower, refusal));

    auto negativeField = assembled.envelope;
    negativeField.aoEvaluationUpper = -1.0;
    EXPECT_FALSE(ApplyHessianBuildWeyl(1.0, negativeField, muLower, refusal));

    EXPECT_FALSE(ApplyHessianBuildWeyl(
        std::numeric_limits<double>::quiet_NaN(), assembled.envelope, muLower, refusal));
    EXPECT_FALSE(ApplyHessianBuildWeyl(0.0, assembled.envelope, muLower, refusal));
    EXPECT_FALSE(ApplyHessianBuildWeyl(-1.0, assembled.envelope, muLower, refusal));
}

} // namespace
