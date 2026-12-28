// The F1 certificate: HF reduction against the SCF relaxation certificate,
// full non-canonical Fock blocks, the factor-four XC Hessian and energy
// second-difference pin, S-metric V1/C2 path sampling, the XC interval route
// and weighting tests, and the named refusals.

#include "h2o_sto3g.hpp"
#include "internal/f1_enclosures.hpp"
#include "internal/f1_forward_error.hpp"
#include "internal/f1_sha256.hpp"
#include "internal/f1_xc_interval.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/f1_certificate.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/refusals.hpp"
#include "qcx/scf/relaxation_bound.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <excgrid/kernel.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using qcx::properties::CertifyXcCurvature;
using qcx::properties::F1BuilderRoute;
using qcx::properties::F1CertificateOptions;
using qcx::properties::F1CertificateRecord;
using qcx::properties::F1CertificateScope;
using qcx::properties::F1CertificateStatus;
using qcx::properties::F1IterationPrecision;
using qcx::properties::F1MuCertificateKind;
using qcx::properties::F1ReferenceModel;
using qcx::scf::ScfGradientReference;
using qcx::testing::MakeH2oSto3g;
using qcx::testing::MakeH2oSto3gBasis;
using qcx::testing::ToMatrix;
using Tensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;

constexpr std::size_t kOccupied = 5;
constexpr std::size_t kVirtual = 2;
constexpr std::size_t kNumBasis = 7;

qcx::grid::XcGridSettings F1TestGrid() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 10;
    settings.angularPoints = 26;
    settings.radialExponent = 1;
    settings.blockTarget = 256;
    return settings;
}

struct DenseGeometry {
    Eigen::MatrixXd overlap;
    Eigen::MatrixXd core;
    std::unique_ptr<Tensor4> eri;
};

qcx::Result<DenseGeometry> BuildGeometry(const Molecule& molecule,
                                         const qcx::basisset::BasisSet& basis) {
    auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    qcx::integrals::EriDenseOptions eriOptions;
    eriOptions.screen = false;
    auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis, eriOptions);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the F1 test fixture's integrals failed"});
    }

    DenseGeometry geometry;
    geometry.overlap = ToMatrix(*overlap);
    geometry.core = ToMatrix(*kinetic) + ToMatrix(*nuclear);
    geometry.eri = std::make_unique<Tensor4>(std::move(*eri));
    return geometry;
}

qcx::Result<ScfGradientReference> BuildRhfReference(const Molecule& molecule,
                                                    const DenseGeometry& geometry) {
    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    auto result =
        qcx::scf::RunRhfScf(molecule, geometry.overlap, geometry.core, *geometry.eri, options);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (!result->converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the F1 RHF fixture did not converge"});
    }

    return qcx::scf::ExtractGradientReference(*result, kOccupied);
}

Eigen::MatrixXd DenseFock(const DenseGeometry& geometry,
                          const Eigen::MatrixXd& density,
                          double exchangeFraction) {
    const int n = static_cast<int>(density.rows());
    Eigen::MatrixXd fock = geometry.core;

    for (int mu = 0; mu < n; ++mu)
    {
        for (int nu = 0; nu < n; ++nu)
        {
            double value = 0.0;

            for (int lambda = 0; lambda < n; ++lambda)
            {
                for (int sigma = 0; sigma < n; ++sigma)
                {
                    value += density(static_cast<Eigen::Index>(lambda),
                                     static_cast<Eigen::Index>(sigma)) *
                             ((*geometry.eri)(static_cast<std::size_t>(mu),
                                              static_cast<std::size_t>(nu),
                                              static_cast<std::size_t>(lambda),
                                              static_cast<std::size_t>(sigma)) -
                              0.5 * exchangeFraction *
                                  (*geometry.eri)(static_cast<std::size_t>(mu),
                                                  static_cast<std::size_t>(lambda),
                                                  static_cast<std::size_t>(nu),
                                                  static_cast<std::size_t>(sigma)));
                }
            }

            fock(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) += value;
        }
    }

    return fock;
}

qcx::Result<ScfGradientReference> BuildKsReference(const Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basis,
                                                   const DenseGeometry& geometry,
                                                   const Eigen::MatrixXd& initialDensity) {
    auto engine = qcx::grid::XcGridEngine::Create(molecule, basis, "pbe", F1TestGrid());

    if (!engine.has_value())
    {
        return std::unexpected(engine.error());
    }

    const double fraction = engine->Functional().ExchangeFraction();
    Eigen::MatrixXd density = initialDensity;
    Eigen::MatrixXd coefficients = Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(kNumBasis),
                                                             static_cast<Eigen::Index>(kNumBasis));
    Eigen::VectorXd energies = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(kNumBasis));
    int iterations = 0;

    for (int iteration = 0; iteration < 400; ++iteration)
    {
        auto xc = engine->EvaluateClosedShell(density);

        if (!xc.has_value())
        {
            return std::unexpected(xc.error());
        }

        const Eigen::MatrixXd potential = 0.5 * (xc->potentialAlpha + xc->potentialBeta);
        const Eigen::MatrixXd fock = DenseFock(geometry, density, fraction) + potential;
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, geometry.overlap);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError, "the F1 KS eigenproblem failed"});
        }

        coefficients = solver.eigenvectors();
        energies = solver.eigenvalues();
        const Eigen::MatrixXd occupied =
            coefficients.leftCols(static_cast<Eigen::Index>(kOccupied));
        const Eigen::MatrixXd next = 2.0 * occupied * occupied.transpose();
        const double change = (next - density).cwiseAbs().maxCoeff();
        density = 0.5 * next + 0.5 * density;
        iterations = iteration + 1;

        if (change < 1e-10)
        {
            density = next;
            break;
        }
    }

    auto finalXc = engine->EvaluateClosedShell(density);

    if (!finalXc.has_value())
    {
        return std::unexpected(finalXc.error());
    }

    const Eigen::MatrixXd response = DenseFock(geometry, density, fraction) - geometry.core;
    const double electronic = (density.cwiseProduct(geometry.core)).sum() +
                              0.5 * (density.cwiseProduct(response)).sum() + finalXc->energy;

    ScfGradientReference reference;
    reference.numBasisFunctions = kNumBasis;
    reference.numOccupied = kOccupied;
    reference.numVirtual = kVirtual;
    reference.totalEnergy = electronic;
    reference.electronicEnergy = electronic;
    reference.iterations = iterations;
    reference.coefficients = std::move(coefficients);
    reference.orbitalEnergies = std::move(energies);
    reference.density = std::move(density);
    return reference;
}

struct WaterFixture {
    Molecule molecule;
    qcx::basisset::BasisSet basis;
    DenseGeometry geometry;
    ScfGradientReference rhf;

    WaterFixture(Molecule moleculeIn,
                 qcx::basisset::BasisSet basisIn,
                 DenseGeometry geometryIn,
                 ScfGradientReference rhfIn) :
        molecule(std::move(moleculeIn)), basis(std::move(basisIn)), geometry(std::move(geometryIn)),
        rhf(std::move(rhfIn)) {}
};

qcx::Result<std::unique_ptr<WaterFixture>> MakeWaterFixture() {
    auto molecule = MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    auto geometry = BuildGeometry(*molecule, *basis);

    if (!geometry.has_value())
    {
        return std::unexpected(geometry.error());
    }

    auto rhf = BuildRhfReference(*molecule, *geometry);

    if (!rhf.has_value())
    {
        return std::unexpected(rhf.error());
    }

    return std::make_unique<WaterFixture>(
        std::move(*molecule), std::move(*basis), std::move(*geometry), std::move(*rhf));
}

F1CertificateOptions HfOptions() {
    F1CertificateOptions options;
    options.scope = F1CertificateScope::kQcxModel;
    options.functional = "hf";
    options.referenceModel = F1ReferenceModel::kRepresentedFp64Inputs;
    options.provenance.builder = F1BuilderRoute::kDirectExact;
    options.provenance.iterationPrecision = F1IterationPrecision::kFp64;
    options.provenance.basisName = "sto-3g";
    options.provenance.qcxRevision = "qcx-test";
    options.provenance.excgridRevision = "excgrid-test";
    options.provenance.boysRevision = "boys-test";
    options.provenance.compilerAndVersion = "compiler-test";
    options.provenance.libmAndVersion = "libm-test";
    options.provenance.floatingPointMode = "binary64_rn;no_ftz;no_fma";
    options.provenance.integralFamilyAndScreen = "direct_exact_unscreened";
    options.provenance.xcMathBackend = "excgrid_interval_tier_2";
    return options;
}

F1CertificateOptions PbeOptions() {
    F1CertificateOptions options = HfOptions();
    options.functional = "pbe";
    options.grid = F1TestGrid();
    options.stationarityTolerance = 1e-6;
    return options;
}

bool JsonDelimitersBalanced(const std::string& text) {
    int depth = 0;
    bool inString = false;
    bool escaped = false;

    for (const char character : text)
    {
        if (inString)
        {
            if (escaped)
            {
                escaped = false;
            } else if (character == '\\')
            {
                escaped = true;
            } else if (character == '"')
            { inString = false; }

            continue;
        }

        if (character == '"')
        {
            inString = true;
        } else if (character == '{' || character == '[')
        {
            ++depth;
        } else if (character == '}' || character == ']')
        {
            --depth;

            if (depth < 0)
            {
                return false;
            }
        }
    }

    return depth == 0 && !inString && !escaped;
}

TEST(F1CertificateTest, PublicHfRefusesUntilTheReferenceScopeIsSettled) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    const F1CertificateOptions options = HfOptions();
    auto certified = CertifyXcCurvature(fixture.molecule,
                                        fixture.basis,
                                        fixture.rhf,
                                        fixture.geometry.overlap,
                                        fixture.geometry.core,
                                        options);
    ASSERT_TRUE(certified.has_value()) << certified.error().message;
    const F1CertificateRecord& record = *certified;
    ASSERT_EQ(record.status, F1CertificateStatus::kRefused);
    EXPECT_EQ(record.refusalId, qcx::properties::refusal::kF1HessianBuildBoundMissing.id);
    EXPECT_FALSE(record.refusalMessage.empty());
    EXPECT_EQ(record.scope, F1CertificateScope::kQcxModel);
    EXPECT_EQ(record.intervalTierVersion, "excgrid-interval-tier-2");
    EXPECT_FALSE(record.hessianBuildEnvelopeCertified);
    EXPECT_FALSE(record.hessianEnvelope.allTermsCertified);
    EXPECT_EQ(record.hessianEnvelope.rotationDimension, kOccupied * kVirtual);
    EXPECT_EQ(record.hessianEnvelope.gridPoints, 0U);
    EXPECT_EQ(record.hessianEnvelope.unitActions, 0U);
    EXPECT_GT(record.hessianEnvelope.hfEriTransformUpper, 0.0);
    EXPECT_GT(record.hessianEnvelope.hfFockContractionUpper, 0.0);
    EXPECT_GT(record.hessianEnvelope.hfMoBlockUpper, 0.0);
    EXPECT_GT(record.hessianEnvelope.hfHessianActionUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.hfOrbitalGradientErrorUpper > 0.0, true);
    EXPECT_EQ(record.hessianEnvelope.xcOrbitalGradientErrorUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.overlapTransformUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.aoEvaluationUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.xcDerivativeIntervalUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.xcPotentialBlockUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.xcKernelActionUpper, 0.0);
    EXPECT_EQ(record.hessianEnvelope.xcGridAccumulationUpper, 0.0);
    EXPECT_GT(record.hessianEnvelope.totalUpper, 0.0);
    EXPECT_DOUBLE_EQ(record.hessianBuildErrorUpper, record.hessianEnvelope.totalUpper);
    ASSERT_TRUE(record.projectorPath.occupiedRank.has_value());
    EXPECT_EQ(*record.projectorPath.occupiedRank, kOccupied);
    EXPECT_EQ(record.projectorPath.proofVersion, "geodesic-path-v1");
    EXPECT_EQ(record.muLower, 0.0);
    EXPECT_EQ(record.sBox, 0.0);
    EXPECT_EQ(record.s1, 0.0);
    ASSERT_TRUE(record.referenceModel.has_value());
    EXPECT_EQ(*record.referenceModel, F1ReferenceModel::kRepresentedFp64Inputs);
    EXPECT_EQ(record.claimString, "represented_fp64_inputs");
    EXPECT_TRUE(record.hessianEnvelopeAvailable);
    EXPECT_TRUE(record.inputEnclosureCertified);
    ASSERT_TRUE(record.inputLedger.lambdaMinSLower.has_value());
    ASSERT_TRUE(record.inputLedger.epsilonXUpper.has_value());
    ASSERT_TRUE(record.inputLedger.occupiedFrameErrorUpper.has_value());
    ASSERT_TRUE(record.inputLedger.projectorErrorUpper.has_value());
    ASSERT_TRUE(record.inputLedger.oneElectronErrorNorm.has_value());
    EXPECT_GT(*record.inputLedger.lambdaMinSLower, 0.0);
    EXPECT_GT(*record.inputLedger.epsilonXUpper, 0.0);
    EXPECT_LE(*record.inputLedger.epsilonXUpper, 1e-10);
    EXPECT_LE(*record.inputLedger.occupiedFrameErrorUpper, 1e-7);
    EXPECT_LE(*record.inputLedger.projectorErrorUpper, 1e-7);
    EXPECT_FALSE(record.inputLedger.eriExactGaussianErrorBound.has_value());
    EXPECT_FALSE(record.inputLedger.eriE0Max.has_value());
    ASSERT_TRUE(record.inputLedger.contractionRoundingNorm.has_value());
    ASSERT_TRUE(record.inputLedger.hessianInputErrorNorm.has_value());
    EXPECT_GE(*record.inputLedger.contractionRoundingNorm, 0.0);
    EXPECT_GE(*record.inputLedger.hessianInputErrorNorm, 0.0);
    EXPECT_FALSE(record.inputLedger.xcPotentialErrorNorm.has_value());
    EXPECT_EQ(record.inputLedger.eriReferenceValues, "represented_fp64");
    EXPECT_FALSE(record.xcProvenance.has_value());

    for (const std::string* digest : {&record.inputProvenance.basisDigest,
                                      &record.inputProvenance.geometryDigest,
                                      &record.inputProvenance.gridDigest,
                                      &record.inputProvenance.aoValueGradientStreamDigest,
                                      &record.inputProvenance.overlapDigest,
                                      &record.inputProvenance.eriStreamDigest,
                                      &record.inputProvenance.densityOrProjectorDigest})
    {
        EXPECT_EQ(digest->rfind("sha256:", 0), 0U);
        EXPECT_EQ(digest->size(), 7U + 64U);
    }

    EXPECT_EQ(record.inputProvenance.qcxRevision, "qcx-test");
    EXPECT_EQ(record.inputProvenance.xcMathBackend, "excgrid_interval_tier_2");
    ASSERT_TRUE(record.projectorPath.overlapMinEigenvalueLower.has_value());
    ASSERT_TRUE(record.projectorPath.overlapInverseSqrtResidualUpper.has_value());
    ASSERT_TRUE(record.projectorPath.occupiedProjectorResidualUpper.has_value());
    EXPECT_EQ(*record.projectorPath.overlapMinEigenvalueLower, *record.inputLedger.lambdaMinSLower);
    EXPECT_EQ(*record.projectorPath.overlapInverseSqrtResidualUpper,
              *record.inputLedger.epsilonXUpper);
    EXPECT_EQ(*record.projectorPath.occupiedProjectorResidualUpper,
              *record.inputLedger.projectorErrorUpper);
    const std::string json = qcx::properties::F1CertificateRecordToJson(record);
    EXPECT_TRUE(JsonDelimitersBalanced(json));
    EXPECT_NE(json.find("\"schema\":\"qcx.f1-certificate.v1\""), std::string::npos);
    EXPECT_NE(json.find("\"input_digests\":["), std::string::npos);
    EXPECT_EQ(json.find("\"mu_lower\":"), std::string::npos);
    EXPECT_EQ(json.find("\"s_box\":"), std::string::npos);
    EXPECT_NE(json.find("\"density_projector_difference_upper\":"), std::string::npos);
    EXPECT_NE(json.find("\"hessian_envelope\":{"), std::string::npos);
    EXPECT_NE(json.find("\"hessian_build_envelope_certified\":false"), std::string::npos);
    EXPECT_NE(json.find("\"projector_path\":{"), std::string::npos);
    EXPECT_NE(json.find("\"input_enclosure_certified\":true"), std::string::npos);
    EXPECT_NE(json.find("\"xc_provenance_status\":\"not_applicable\""), std::string::npos);
    EXPECT_EQ(json.find("\"xc_certificate_capable\":"), std::string::npos);
    EXPECT_EQ(json.find("nonfinite"), std::string::npos);
    EXPECT_NE(json.find("\"reference_model\":\"represented_fp64_inputs_v1\""), std::string::npos);
    EXPECT_NE(json.find("\"claim_string\":\"represented_fp64_inputs\""), std::string::npos);
    EXPECT_NE(json.find("\"eri_exact_gaussian_error_bound\":null"), std::string::npos);
    EXPECT_NE(json.find("\"eri_reference_values\":\"represented_fp64\""), std::string::npos);

    for (const char* key : {"schema",
                            "reference_model",
                            "claim_string",
                            "status",
                            "scope",
                            "functional",
                            "basis_name",
                            "interval_tier_version",
                            "grid_fingerprint",
                            "refusal_id",
                            "refusal_message",
                            "input_digests",
                            "basis_digest",
                            "geometry_digest",
                            "grid_digest",
                            "ao_value_gradient_stream_digest",
                            "overlap_digest",
                            "eri_stream_digest",
                            "density_or_projector_digest",
                            "qcx_revision",
                            "excgrid_revision",
                            "boys_revision",
                            "compiler_and_version",
                            "libm_and_version",
                            "floating_point_mode",
                            "integral_family_and_screen",
                            "xc_math_backend",
                            "basis_convention",
                            "grid_semantics",
                            "exact_integral_semantics",
                            "overlap_semantics",
                            "xc_semantics",
                            "numerical_environment",
                            "lambda_min_s_lower",
                            "epsilon_x_upper",
                            "occupied_frame_error_upper",
                            "projector_error_upper",
                            "one_electron_error_norm",
                            "contraction_rounding_norm",
                            "hessian_input_error_norm",
                            "eri_exact_gaussian_error_bound",
                            "eri_reference_values",
                            "input_enclosure_certified",
                            "hessian_build_envelope_certified",
                            "hessian_envelope",
                            "hessian_build_error_upper",
                            "density_projector_difference_upper",
                            "projector_path",
                            "xc_provenance_status"})
    {
        const std::string needle = std::string("\"") + key + "\":";
        EXPECT_NE(json.find(needle), std::string::npos) << key;
    }

    ASSERT_EQ(record.inputDigests.size(), 8U);
    EXPECT_EQ(record.inputDigests[0].rfind("geometry=sha256:", 0), 0U);
    EXPECT_EQ(record.inputDigests[6].rfind("grid=sha256:", 0), 0U);
    EXPECT_EQ(record.inputDigests[7].rfind("builder=sha256:", 0), 0U);
    EXPECT_EQ(record.gridFingerprint.rfind("sha256:", 0), 0U);
    EXPECT_GE(record.densityProjectorDifferenceUpper, 0.0);
    EXPECT_TRUE(std::isfinite(record.densityProjectorDifferenceUpper));
    EXPECT_LT(record.densityProjectorDifferenceUpper, 1e-8);
}

TEST(F1CertificateTest, NonCanonicalFockBlocksReachTheFailClosedEnvelope) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    const F1CertificateOptions options = HfOptions();
    auto canonical = CertifyXcCurvature(fixture.molecule,
                                        fixture.basis,
                                        fixture.rhf,
                                        fixture.geometry.overlap,
                                        fixture.geometry.core,
                                        options);
    ASSERT_TRUE(canonical.has_value()) << canonical.error().message;
    ASSERT_EQ(canonical->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(canonical->refusalId, qcx::properties::refusal::kF1HessianBuildBoundMissing.id);
    EXPECT_FALSE(canonical->hessianEnvelope.allTermsCertified);

    // Rotate the occupied and virtual blocks independently: the represented
    // Fock blocks acquire large off-diagonal entries, while the fail-closed
    // envelope remains finite and the record keeps the same refusal.
    Eigen::MatrixXd rotation = Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(kNumBasis),
                                                         static_cast<Eigen::Index>(kNumBasis));
    const double occupiedAngle = 0.7;
    rotation(0, 0) = std::cos(occupiedAngle);
    rotation(0, 1) = -std::sin(occupiedAngle);
    rotation(1, 0) = std::sin(occupiedAngle);
    rotation(1, 1) = std::cos(occupiedAngle);
    const double virtualAngle = 0.4;
    rotation(5, 5) = std::cos(virtualAngle);
    rotation(5, 6) = -std::sin(virtualAngle);
    rotation(6, 5) = std::sin(virtualAngle);
    rotation(6, 6) = std::cos(virtualAngle);

    ScfGradientReference rotated = fixture.rhf;
    rotated.coefficients = fixture.rhf.coefficients * rotation;
    const Eigen::MatrixXd occupied =
        rotated.coefficients.leftCols(static_cast<Eigen::Index>(kOccupied));
    rotated.density = 2.0 * occupied * occupied.transpose();

    auto noncanonical = CertifyXcCurvature(fixture.molecule,
                                           fixture.basis,
                                           rotated,
                                           fixture.geometry.overlap,
                                           fixture.geometry.core,
                                           options);
    ASSERT_TRUE(noncanonical.has_value()) << noncanonical.error().message;
    ASSERT_EQ(noncanonical->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(noncanonical->refusalId, qcx::properties::refusal::kF1HessianBuildBoundMissing.id);
    EXPECT_FALSE(noncanonical->hessianEnvelope.allTermsCertified);
    EXPECT_TRUE(std::isfinite(noncanonical->hessianBuildErrorUpper));
    EXPECT_GT(noncanonical->hessianBuildErrorUpper, 0.0);
    EXPECT_GT(noncanonical->hessianEnvelope.hfMoBlockUpper, 0.0);
}

TEST(F1CertificateTest, DeclaredTablesScopeFailureIsRefusedNotPrototyped) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    F1CertificateOptions options = HfOptions();
    options.scope = F1CertificateScope::kDeclaredTables;
    auto prototype = CertifyXcCurvature(fixture.molecule,
                                        fixture.basis,
                                        fixture.rhf,
                                        fixture.geometry.overlap,
                                        fixture.geometry.core,
                                        options);
    ASSERT_TRUE(prototype.has_value()) << prototype.error().message;
    EXPECT_EQ(prototype->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(prototype->refusalId, qcx::properties::refusal::kF1HessianBuildBoundMissing.id);
    EXPECT_EQ(prototype->scope, F1CertificateScope::kDeclaredTables);
    EXPECT_FALSE(prototype->hessianBuildEnvelopeCertified);
}

TEST(F1CertificateTest, FactorFourIsPinnedByTheXcEnergySecondDifference) {
    auto molecule = MakeH2oSto3g();
    auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value());
    ASSERT_TRUE(basis.has_value());
    auto geometry = BuildGeometry(*molecule, *basis);
    ASSERT_TRUE(geometry.has_value()) << geometry.error().message;
    auto rhf = BuildRhfReference(*molecule, *geometry);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = BuildKsReference(*molecule, *basis, *geometry, rhf->density);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    auto engine = qcx::grid::XcGridEngine::Create(*molecule, *basis, "pbe", F1TestGrid());
    ASSERT_TRUE(engine.has_value()) << engine.error().message;

    const Eigen::Index occupiedIndex = 0;
    const Eigen::Index virtualIndex = static_cast<Eigen::Index>(kOccupied);
    const double h = 1e-4;
    const Eigen::VectorXd occ = reference->coefficients.col(occupiedIndex);
    const Eigen::VectorXd vir = reference->coefficients.col(virtualIndex);
    // The linear density response to a unit occupied-virtual amplitude is
    // D_1 = 2 (C_a C_i^T + C_i C_a^T) for the spin-summed density. The
    // second derivative of E_xc along D_0 + t D_1 is the quadratic kernel
    // form that XcKernelAction reports as one quarter of the Hessian.
    const Eigen::MatrixXd densityResponse = 2.0 * (vir * occ.transpose() + occ * vir.transpose());
    auto zero = engine->EvaluateClosedShell(reference->density);
    auto plus = engine->EvaluateClosedShell(reference->density + h * densityResponse);
    auto minus = engine->EvaluateClosedShell(reference->density - h * densityResponse);
    ASSERT_TRUE(zero.has_value() && plus.has_value() && minus.has_value());
    const double secondDifference = (plus->energy - 2.0 * zero->energy + minus->energy) / (h * h);

    auto action =
        qcx::grid::XcKernelAction::Create(*engine,
                                          reference->coefficients,
                                          reference->density,
                                          kOccupied,
                                          kVirtual,
                                          qcx::grid::XcKernelSettings{.screeningTolerance = 0.0});
    ASSERT_TRUE(action.has_value()) << action.error().message;
    std::vector<double> unit(kOccupied * kVirtual, 0.0);
    std::vector<double> image(kOccupied * kVirtual, 0.0);
    unit[0] = 1.0;
    ASSERT_TRUE(action->Apply(unit, image).has_value());
    const double actionQuadratic = unit[0] * image[0];

    // The true Hessian is four times the action; the second difference of the
    // XC energy along the same occupied-virtual rotation must agree with it.
    EXPECT_GT(std::abs(actionQuadratic), 1e-12);
    EXPECT_NEAR(secondDifference,
                4.0 * actionQuadratic,
                2e-3 *
                    std::max({1.0, std::abs(secondDifference), std::abs(4.0 * actionQuadratic)}));
    EXPECT_GT(std::abs(secondDifference - actionQuadratic), 2.0 * std::abs(actionQuadratic));
}

TEST(F1CertificateTest, PbeCertificateRefusesWithTheIncompleteBuildEnvelope) {
    auto molecule = MakeH2oSto3g();
    auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value());
    ASSERT_TRUE(basis.has_value());
    auto geometry = BuildGeometry(*molecule, *basis);
    ASSERT_TRUE(geometry.has_value()) << geometry.error().message;
    auto rhf = BuildRhfReference(*molecule, *geometry);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto ks = BuildKsReference(*molecule, *basis, *geometry, rhf->density);
    ASSERT_TRUE(ks.has_value()) << ks.error().message;

    const F1CertificateOptions options = PbeOptions();
    auto certified =
        CertifyXcCurvature(*molecule, *basis, *ks, geometry->overlap, geometry->core, options);
    ASSERT_TRUE(certified.has_value()) << certified.error().message;
    ASSERT_EQ(certified->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(certified->refusalId, qcx::properties::refusal::kF1HessianBuildBoundMissing.id);
    EXPECT_FALSE(certified->refusalMessage.empty());
    EXPECT_EQ(certified->functional, "pbe");
    EXPECT_FALSE(certified->hessianBuildEnvelopeCertified);
    EXPECT_FALSE(certified->hessianEnvelope.allTermsCertified);
    EXPECT_EQ(certified->hessianEnvelope.rotationDimension, kOccupied * kVirtual);
    EXPECT_GT(certified->hessianEnvelope.gridPoints, 0U);
    EXPECT_EQ(certified->hessianEnvelope.unitActions, certified->hessianEnvelope.rotationDimension);
    EXPECT_GT(certified->hessianEnvelope.hfEriTransformUpper, 0.0);
    EXPECT_GT(certified->hessianEnvelope.hfFockContractionUpper, 0.0);
    EXPECT_GT(certified->hessianEnvelope.hfMoBlockUpper, 0.0);
    EXPECT_GT(certified->hessianEnvelope.hfHessianActionUpper, 0.0);
    EXPECT_GT(certified->hessianEnvelope.xcDerivativeIntervalUpper, 0.0);
    EXPECT_GT(certified->hessianEnvelope.xcPotentialBlockUpper, 0.0);
    EXPECT_EQ(certified->hessianEnvelope.xcKernelActionUpper, 0.0);
    EXPECT_EQ(certified->hessianEnvelope.xcGridAccumulationUpper, 0.0);
    EXPECT_EQ(certified->hessianEnvelope.overlapTransformUpper, 0.0);
    EXPECT_EQ(certified->hessianEnvelope.aoEvaluationUpper, 0.0);
    EXPECT_GT(certified->hessianEnvelope.totalUpper, 0.0);
    EXPECT_DOUBLE_EQ(certified->hessianBuildErrorUpper, certified->hessianEnvelope.totalUpper);
    EXPECT_EQ(certified->muLower, 0.0);
    EXPECT_EQ(certified->sBox, 0.0);
    EXPECT_EQ(certified->s1, 0.0);
    EXPECT_EQ(certified->pathJetPoints, 0U);
    ASSERT_TRUE(certified->referenceModel.has_value());
    EXPECT_EQ(*certified->referenceModel, F1ReferenceModel::kRepresentedFp64Inputs);
    EXPECT_EQ(certified->claimString, "represented_fp64_inputs");
    ASSERT_TRUE(certified->inputLedger.lambdaMinSLower.has_value());
    ASSERT_TRUE(certified->inputLedger.epsilonXUpper.has_value());
    ASSERT_TRUE(certified->inputLedger.rhoWidthMax.has_value());
    ASSERT_TRUE(certified->inputLedger.sigmaWidthMax.has_value());
    ASSERT_TRUE(certified->inputLedger.aoValueRadiusMax.has_value());
    ASSERT_TRUE(certified->inputLedger.aoGradientRadiusMax.has_value());
    EXPECT_GT(*certified->inputLedger.lambdaMinSLower, 0.0);
    EXPECT_GT(*certified->inputLedger.epsilonXUpper, 0.0);
    EXPECT_GE(*certified->inputLedger.rhoWidthMax, 0.0);
    EXPECT_GE(*certified->inputLedger.sigmaWidthMax, 0.0);
    EXPECT_EQ(*certified->inputLedger.aoValueRadiusMax, 0.0);
    EXPECT_EQ(*certified->inputLedger.aoGradientRadiusMax, 0.0);
    EXPECT_FALSE(certified->xcProvenance.has_value());
    const std::string pbeJson = qcx::properties::F1CertificateRecordToJson(*certified);
    EXPECT_NE(pbeJson.find("\"xc_provenance_status\":\"unavailable\""), std::string::npos);
    EXPECT_EQ(pbeJson.find("\"xc_certificate_capable\":"), std::string::npos);
    EXPECT_EQ(pbeJson.find("\"mu_lower\":"), std::string::npos);
    EXPECT_FALSE(certified->inputProvenance.aoValueGradientStreamDigest.empty());
    EXPECT_FALSE(certified->inputProvenance.eriStreamDigest.empty());
    EXPECT_NE(certified->inputProvenance.aoValueGradientStreamDigest,
              certified->inputProvenance.gridDigest);
}

TEST(F1CertificateTest, NamedRefusalsAreReturnedAsRefusedRecords) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;

    const auto expectRefusal = [&](const ScfGradientReference& reference,
                                   const Eigen::MatrixXd& overlap,
                                   const Eigen::MatrixXd& core,
                                   const F1CertificateOptions& options,
                                   std::string_view expectedId) {
        auto result =
            CertifyXcCurvature(fixture.molecule, fixture.basis, reference, overlap, core, options);
        EXPECT_TRUE(result.has_value());

        if (!result.has_value())
        {
            return;
        }

        EXPECT_EQ(result->status, F1CertificateStatus::kRefused);
        EXPECT_EQ(result->refusalId, expectedId);
        EXPECT_FALSE(result->refusalMessage.empty());
    };

    F1CertificateOptions options = HfOptions();
    options.functional = "tpss";
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1XcIntervalFunctionalUnserved.id);

    options = HfOptions();
    options.functional = "pbe_x";
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1XcIntervalFunctionalUnserved.id);

    options = HfOptions();
    options.provenance.builder = F1BuilderRoute::kRiJ;
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1BuilderRouteUnserved.id);
    options.provenance.builder = F1BuilderRoute::kDisk;
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1DiskUnserved.id);
    options.provenance.builder = F1BuilderRoute::kDevice;
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1DeviceUnserved.id);

    options = HfOptions();
    options.denseEriByteCap = 1;
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1DenseEriLimit.id);

    options = HfOptions();
    options.provenance.iterationPrecision = F1IterationPrecision::kFp32;
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1IterationBuilderBoundMissing.id);

    options = HfOptions();
    options.functional = "pbe";
    options.grid = F1TestGrid();
    options.xcScreeningTolerance = 1e-9;
    expectRefusal(fixture.rhf,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  options,
                  qcx::properties::refusal::kF1XcScreenedGridUnserved.id);

    ScfGradientReference unconverged = fixture.rhf;
    unconverged.iterations = 0;
    expectRefusal(unconverged,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  HfOptions(),
                  qcx::properties::refusal::kF1ReferenceNotConverged.id);

    ScfGradientReference mismatched = fixture.rhf;
    mismatched.density(0, 0) += 1e-3;
    expectRefusal(mismatched,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  HfOptions(),
                  qcx::properties::refusal::kF1ReferenceMismatch.id);

    ScfGradientReference nonstationary = fixture.rhf;
    Eigen::MatrixXd mix = Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(kNumBasis),
                                                    static_cast<Eigen::Index>(kNumBasis));
    const double angle = 0.02;
    mix(0, 0) = std::cos(angle);
    mix(0, 5) = -std::sin(angle);
    mix(5, 0) = std::sin(angle);
    mix(5, 5) = std::cos(angle);
    nonstationary.coefficients = fixture.rhf.coefficients * mix;
    const Eigen::MatrixXd occupied =
        nonstationary.coefficients.leftCols(static_cast<Eigen::Index>(kOccupied));
    nonstationary.density = 2.0 * occupied * occupied.transpose();
    expectRefusal(nonstationary,
                  fixture.geometry.overlap,
                  fixture.geometry.core,
                  HfOptions(),
                  qcx::properties::refusal::kF1ReferenceNotStationary.id);
}

TEST(F1CertificateTest, OpenShellAndFp32BoundsControls) {
    // Open-shell molecules are refused before any reference validation.
    auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto water = MakeH2oSto3g();
    ASSERT_TRUE(water.has_value());
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({3, 3});
    ASSERT_TRUE(coordinates.has_value());

    for (std::size_t atom = 0; atom < 3; ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = water->CoordinatesBohr()(atom, axis);
        }
    }

    coordinates->MarkHostDirty();
    auto triplet = Molecule::Create(std::vector<Atom>{{"H", 1, 0.0}, {"H", 1, 0.0}, {"O", 8, 0.0}},
                                    std::move(*coordinates),
                                    0,
                                    3);
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;
    auto result = CertifyXcCurvature(*triplet,
                                     *basis,
                                     ScfGradientReference{},
                                     Eigen::MatrixXd::Identity(1, 1),
                                     Eigen::MatrixXd::Identity(1, 1),
                                     HfOptions());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(result->refusalId, qcx::properties::refusal::kF1OpenShellUnserved.id);

    // fp32 with all four finite certified bounds is accepted and records them.
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    F1CertificateOptions options = HfOptions();
    options.provenance.iterationPrecision = F1IterationPrecision::kFp32;
    options.provenance.assemblyBounds.certified = true;
    options.provenance.assemblyBounds.jkFockFrobeniusUpper = 1e-6;
    options.provenance.assemblyBounds.xcFockFrobeniusUpper = 2e-6;
    options.provenance.assemblyBounds.jkEnergyUpper = 3e-7;
    options.provenance.assemblyBounds.xcEnergyUpper = 4e-7;
    auto certified = CertifyXcCurvature(fixture.molecule,
                                        fixture.basis,
                                        fixture.rhf,
                                        fixture.geometry.overlap,
                                        fixture.geometry.core,
                                        options);
    ASSERT_TRUE(certified.has_value()) << certified.error().message;
    ASSERT_EQ(certified->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(certified->refusalId, qcx::properties::refusal::kF1HessianBuildBoundMissing.id);
    EXPECT_FALSE(certified->hessianBuildEnvelopeCertified);
    EXPECT_EQ(certified->jkFockAssemblyErrorUpper, 1e-6);
    EXPECT_EQ(certified->xcFockAssemblyErrorUpper, 2e-6);
    EXPECT_EQ(certified->jkEnergyAssemblyErrorUpper, 3e-7);
    EXPECT_EQ(certified->xcEnergyAssemblyErrorUpper, 4e-7);
}

TEST(F1CertificateTest, IntervalRouteC2AndAbsoluteWeightAccumulation) {
    const excgrid::XcFunctional* slater = excgrid::FindFunctional("slater");
    ASSERT_NE(slater, nullptr);
    excgrid::RemainderBoundOptions options;
    options.topOrder = 6;
    options.method = excgrid::kRemainderMethodPathJet;

    const qcx::properties::internal::F1PointRadii point{
        0.7, 0.0, 1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-4, 0.0, 0.05, 0.0};
    const double sChord = 0.05;
    auto scale = qcx::properties::internal::MakeF1GeodesicScale(sChord);
    ASSERT_TRUE(scale.has_value()) << scale.error().message;
    ASSERT_GE(scale->geodesicLengthUpper, std::asin(sChord));
    ASSERT_LT(scale->geodesicLengthUpper, std::asin(sChord) + 1e-14);
    const double length = scale->geodesicLengthUpper;

    qcx::properties::internal::F1XcSums positive;
    ASSERT_TRUE(qcx::properties::internal::AccumulateF1XcPoint(
                    "slater", *slater, 1.0, point, *scale, options, nullptr, positive)
                    .has_value());
    EXPECT_EQ(positive.pathJetPoints, 1U);
    EXPECT_EQ(positive.fallbackPoints, 0U);
    EXPECT_EQ(positive.refusedPoints, 0U);
    EXPECT_GT(positive.c2Numerator, 0.0);
    // Slater LDA closed form for C2: n11 = (2/9)|Cx| rho^(-2/3), evaluated
    // with the geodesic radius L in e = y2 + L^2 y1, not the chord radius.
    const double cx = -0.75 * std::cbrt(3.0 / 3.14159265358979323846);
    const double n11 = (2.0 / 9.0) * std::abs(cx) * std::pow(0.7, -2.0 / 3.0);
    const double e = point.y2Rho + length * length * point.y1Rho;
    const double expectedC2 = n11 * (2.0 * point.y1Rho * e + e * e);
    EXPECT_NEAR(positive.c2Numerator, expectedC2, 1e-10 * expectedC2);
    // Using the chord radius instead of the geodesic length would give a
    // distinguishable smaller term; check the test pins the geodesic choice.
    const double eChord = point.y2Rho + sChord * sChord * point.y1Rho;
    const double chordC2 = n11 * (2.0 * point.y1Rho * eChord + eChord * eChord);
    EXPECT_GT(std::abs(expectedC2 - chordC2), 1e-9 * expectedC2);

    qcx::properties::internal::F1XcSums weighted;
    ASSERT_TRUE(qcx::properties::internal::AccumulateF1XcPoint(
                    "slater", *slater, 1.0, point, *scale, options, nullptr, weighted)
                    .has_value());
    ASSERT_GT(weighted.c3Numerator, 0.0);
    ASSERT_TRUE(qcx::properties::internal::AccumulateF1XcPoint(
                    "slater", *slater, -1.0, point, *scale, options, nullptr, weighted)
                    .has_value());
    // Signed weights must not cancel: both sums use |w| and accumulate
    // outward, so two equal contributions are at least twice one.
    EXPECT_GE(weighted.c3Numerator, 2.0 * positive.c3Numerator);
    EXPECT_LE(weighted.c3Numerator, 2.0 * positive.c3Numerator * (1.0 + 1e-13));
    EXPECT_GE(weighted.c2Numerator, 2.0 * positive.c2Numerator);
    EXPECT_LE(weighted.c2Numerator, 2.0 * positive.c2Numerator * (1.0 + 1e-13));
    EXPECT_EQ(weighted.livePoints, 2U);
    EXPECT_EQ(weighted.negativeWeightPoints, 1U);

    // The legacy centred method is refused before excgrid is called, even
    // though it can return finite numbers.
    excgrid::RemainderBoundOptions centred = options;
    centred.method = excgrid::kRemainderMethodCentred;
    qcx::properties::internal::F1XcSums ignored;
    auto centredResult = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, point, *scale, centred, nullptr, ignored);
    ASSERT_FALSE(centredResult.has_value());
    EXPECT_EQ(centredResult.error().id,
              qcx::properties::refusal::kF1XcIntervalRouteNotCertified.id);

    // A box reaching the density boundary takes route 2 and refuses the
    // certificate; the refused-point count is preserved.
    const qcx::properties::internal::F1PointRadii boundary{
        1e-12, 0.0, 0.02, 0.0, 0.0, 0.02, 0.0, 1e-3, 0.0, 0.05, 0.0};
    auto boundaryScale = qcx::properties::internal::MakeF1GeodesicScale(0.01);
    ASSERT_TRUE(boundaryScale.has_value());
    qcx::properties::internal::F1XcSums refused;
    auto boundaryResult = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, boundary, *boundaryScale, options, nullptr, refused);
    ASSERT_FALSE(boundaryResult.has_value());
    EXPECT_EQ(boundaryResult.error().id, qcx::properties::refusal::kF1XcIntervalRouteRefused.id);
    EXPECT_EQ(refused.refusedPoints, 1U);

    // Non-positive density is refused by name.
    const qcx::properties::internal::F1PointRadii zeroDensity{
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    auto zeroResult = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, zeroDensity, *scale, options, nullptr, refused);
    ASSERT_FALSE(zeroResult.has_value());
    EXPECT_EQ(zeroResult.error().id, qcx::properties::refusal::kF1XcPointNonfinite.id);

    // A crafted zero-radius envelope with nonzero density, a mismatched
    // source norm, or a down-rounded second-order radius is refused instead
    // of asking excgrid for a zero-direction remainder.
    const qcx::properties::internal::F1PointRadii craftedZero{
        0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    auto craftedResult = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, craftedZero, *scale, options, nullptr, refused);
    ASSERT_FALSE(craftedResult.has_value());
    EXPECT_EQ(craftedResult.error().id,
              qcx::properties::refusal::kF1XcCurvatureRadiusUnverified.id);

    const qcx::properties::internal::F1PointRadii underSource{
        0.7, 0.0, 1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-4, 0.0, 0.2, 0.0};
    auto underSourceResult = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, underSource, *scale, options, nullptr, refused);
    ASSERT_FALSE(underSourceResult.has_value());
    EXPECT_EQ(underSourceResult.error().id,
              qcx::properties::refusal::kF1XcCurvatureRadiusUnverified.id);

    const qcx::properties::internal::F1PointRadii downRoundedSecondOrder{
        0.7, 0.0, 1e-3, 0.0, 0.0, 1e-3, 0.0, 2e-5, 0.0, 0.05, 0.0};
    auto downResult = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, downRoundedSecondOrder, *scale, options, nullptr, refused);
    ASSERT_FALSE(downResult.has_value());
    EXPECT_EQ(downResult.error().id, qcx::properties::refusal::kF1XcCurvatureRadiusUnverified.id);
}

TEST(F1CertificateTest, OutwardRadiusAndRelaxationEnergyBounds) {
    const auto radiusBracket = [](double s, double gradientNorm, double mu, double gamma) {
        return mu * s - 4.0 * gradientNorm - 4.0 * gamma * s * s - 6.0 * gamma * s * s * s;
    };

    auto zeroCurvature = qcx::properties::internal::F1CertifiedRelaxationRadius(1.0, 0.1, 0.0);
    ASSERT_TRUE(zeroCurvature.has_value()) << zeroCurvature.error().message;
    EXPECT_GE(*zeroCurvature, 0.4);
    EXPECT_LE(*zeroCurvature, 0.4 + 1e-15);

    const double mu = 1.0;
    const double gradientNorm = 0.1;
    const double gamma = 0.01;
    auto curved = qcx::properties::internal::F1CertifiedRelaxationRadius(mu, gradientNorm, gamma);
    ASSERT_TRUE(curved.has_value()) << curved.error().message;
    EXPECT_GT(*curved, 0.0);
    EXPECT_GE(radiusBracket(*curved, gradientNorm, mu, gamma), -64.0 * 2.220446049250313e-16);
    EXPECT_LE(radiusBracket(*curved, gradientNorm, mu, gamma), 1e-12);
    // Independent bisection reference for the first positive root.
    double low = 0.0;
    double high = 1.0;
    ASSERT_GT(radiusBracket(high, gradientNorm, mu, gamma), 0.0);

    for (int iteration = 0; iteration < 100; ++iteration)
    {
        const double middle = 0.5 * (low + high);

        if (radiusBracket(middle, gradientNorm, mu, gamma) > 0.0)
        {
            high = middle;
        } else
        {
            low = middle;
        }
    }

    EXPECT_GE(*curved, low - 1e-14);
    EXPECT_LE(*curved, high + 1e-14);

    auto infeasible = qcx::properties::internal::F1CertifiedRelaxationRadius(1.0, 100.0, 1.0);
    ASSERT_FALSE(infeasible.has_value());
    EXPECT_EQ(infeasible.error().id, qcx::properties::refusal::kF1RelaxationBoundUnavailable.id);

    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(2, 2);
    hessian(1, 1) = 2.0;
    Eigen::VectorXd gradient(2);
    gradient << 1.0, 0.0;
    auto energy = qcx::properties::internal::F1CertifiedRelaxationEnergyUpper(
        hessian, gradient, gradient.norm(), 2.0, 0.0, 0.1);
    ASSERT_TRUE(energy.has_value()) << energy.error().message;
    EXPECT_GE(*energy, 2.0);
    EXPECT_LE(*energy, 2.0 + 1e-14);

    auto badRadius = qcx::properties::internal::F1CertifiedRelaxationEnergyUpper(
        hessian, gradient, gradient.norm(), 2.0, 0.0, -0.1);
    ASSERT_FALSE(badRadius.has_value());
    EXPECT_EQ(badRadius.error().id, qcx::properties::refusal::kF1RelaxationBoundUnavailable.id);
}

TEST(F1CertificateTest, OutwardPrimitiveContractsAndUnderflow) {
    using qcx::properties::internal::F1Up;
    using qcx::properties::internal::F1UpAdd;
    using qcx::properties::internal::F1UpMul;
    using qcx::properties::internal::F1UpSqrt;

    EXPECT_EQ(F1Up(0.0), 0.0);
    EXPECT_GT(F1Up(1.0), 1.0);
    EXPECT_EQ(F1Up(-2.5), -2.5);
    EXPECT_TRUE(std::isnan(F1Up(std::numeric_limits<double>::quiet_NaN())));
    EXPECT_TRUE(std::isinf(F1Up(std::numeric_limits<double>::infinity())));

    const double denorm = std::nextafter(0.0, std::numeric_limits<double>::infinity());
    EXPECT_EQ(F1UpMul(1e-200, 1e-200), denorm);
    EXPECT_GT(F1UpMul(1.0, 1.0), 1.0);
    EXPECT_GT(F1UpAdd(1.0, 2.0), 3.0);
    EXPECT_GT(F1UpSqrt(2.0), std::sqrt(2.0));

    // Exact gamma_k comparison: outward F1GammaRounding must dominate the
    // exact rational k u / (1 - k u).
    for (const std::size_t k : {1U, 2U, 3U, 5U, 17U, 100U, 1000U})
    {
        const double u = 1.0 / 9007199254740992.0;
        const long double exact =
            static_cast<long double>(k) * static_cast<long double>(u) /
            (1.0L - static_cast<long double>(k) * static_cast<long double>(u));
        EXPECT_GE(static_cast<long double>(qcx::properties::internal::F1GammaRounding(k)), exact);
    }
}

TEST(F1CertificateTest, GeodesicScaleAndRadiiUseAsinOfChord) {
    auto zero = qcx::properties::internal::MakeF1GeodesicScale(0.0);
    ASSERT_TRUE(zero.has_value()) << zero.error().message;
    EXPECT_EQ(zero->sChordUpper, 0.0);
    EXPECT_EQ(zero->geodesicLengthUpper, 0.0);

    const double chord = 0.5;
    auto scale = qcx::properties::internal::MakeF1GeodesicScale(chord);
    ASSERT_TRUE(scale.has_value()) << scale.error().message;
    EXPECT_GE(scale->sChordUpper, chord);
    EXPECT_LT(scale->sChordUpper, chord + 1e-15);
    EXPECT_GE(scale->geodesicLengthUpper, std::asin(chord));
    EXPECT_LT(scale->geodesicLengthUpper, std::asin(chord) + 1e-14);
    EXPECT_GT(scale->geodesicLengthUpper, chord);

    for (const double bad : {1.0,
                             1.5,
                             -0.1,
                             std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()})
    {
        auto refused = qcx::properties::internal::MakeF1GeodesicScale(bad);
        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().id, qcx::properties::refusal::kF1XcCurvatureRadiusUnverified.id);
    }

    // The outward asin bound must dominate the libm value and stay tight over
    // the admissible chord range.
    for (const double sample : {1e-12, 1e-8, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999999})
    {
        auto bounded = qcx::properties::internal::MakeF1GeodesicScale(sample);
        ASSERT_TRUE(bounded.has_value()) << bounded.error().message;
        const double reference = std::asin(sample);
        EXPECT_GE(bounded->geodesicLengthUpper, reference);
        EXPECT_LE(bounded->geodesicLengthUpper, reference + 1e-13) << sample;
        EXPECT_LE(bounded->geodesicLengthUpper, 0.5 * 3.14159265358979323846 + 1e-15);
    }

    // For a unit occupied projector and one AO basis function, psi = phi and
    // the radii are the outward geodesic formulas with L = asin(sChord).
    Eigen::MatrixXd overlap = Eigen::MatrixXd::Identity(2, 2);
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(2, 2);
    density(0, 0) = 2.0;
    Eigen::VectorXd phi(2);
    phi << 0.6, 0.8;
    Eigen::Matrix<double, 3, Eigen::Dynamic> gradPhi(3, 2);
    gradPhi << 0.1, -0.2, 0.3, 0.4, -0.5, 0.6;
    auto radii =
        qcx::properties::internal::MakeF1PointRadii(phi, gradPhi, overlap, density, *scale);
    const double psiNorm = phi.norm();
    const double gradPsiNorm = gradPhi.norm();
    const double expectedA = 2.0 * std::sqrt(2.0) * scale->geodesicLengthUpper * psiNorm * psiNorm;
    const double expectedB =
        4.0 * std::sqrt(2.0) * scale->geodesicLengthUpper * psiNorm * gradPsiNorm;
    const double expectedY2Rho = 2.0 * std::sqrt(2.0) * scale->geodesicLengthUpper *
                                 scale->geodesicLengthUpper * psiNorm * psiNorm;
    const double expectedY2Grad = 4.0 * std::sqrt(2.0) * scale->geodesicLengthUpper *
                                  scale->geodesicLengthUpper * psiNorm * gradPsiNorm;
    EXPECT_GE(radii.a, expectedA);
    EXPECT_LT(radii.a, expectedA * (1.0 + 1e-13));
    EXPECT_GE(radii.b, expectedB);
    EXPECT_LT(radii.b, expectedB * (1.0 + 1e-13));
    EXPECT_EQ(radii.y1Rho, radii.a);
    EXPECT_EQ(radii.y1Grad, radii.b);
    EXPECT_GE(radii.y2Rho, expectedY2Rho);
    EXPECT_LT(radii.y2Rho, expectedY2Rho * (1.0 + 1e-13));
    EXPECT_GE(radii.y2Grad, expectedY2Grad);
    EXPECT_LT(radii.y2Grad, expectedY2Grad * (1.0 + 1e-13));
    const Eigen::Vector3d expectedGradRho = 2.0 * (gradPhi * (density * phi));
    EXPECT_NEAR(radii.rho, phi.dot(density * phi), 1e-14);
    EXPECT_NEAR(radii.sigma, expectedGradRho.squaredNorm(), 1e-12);
    EXPECT_NEAR(radii.gradNorm, std::sqrt(radii.sigma), 1e-14);

    const excgrid::XcFunctional* slater = excgrid::FindFunctional("slater");
    ASSERT_NE(slater, nullptr);
    excgrid::RemainderBoundOptions intervalOptions;
    intervalOptions.topOrder = 6;
    intervalOptions.method = excgrid::kRemainderMethodPathJet;
    auto smallScale = qcx::properties::internal::MakeF1GeodesicScale(0.01);
    ASSERT_TRUE(smallScale.has_value());
    const auto smallRadii =
        qcx::properties::internal::MakeF1PointRadii(phi, gradPhi, overlap, density, *smallScale);
    qcx::properties::internal::F1XcSums sums;
    auto accumulated = qcx::properties::internal::AccumulateF1XcPoint(
        "slater", *slater, 1.0, smallRadii, *smallScale, intervalOptions, nullptr, sums);
    ASSERT_TRUE(accumulated.has_value()) << accumulated.error().message;
    EXPECT_EQ(sums.refusedPoints, 0U);
    EXPECT_GT(sums.c3Numerator, 0.0);
}

TEST(F1CertificateTest, ForwardProductErrorUpperBoundsPlantedPerturbations) {
    Eigen::MatrixXd a(2, 3);
    a << 1.0, -2.0, 0.5, 0.25, 3.0, -1.5;
    Eigen::MatrixXd b(3, 2);
    b << 0.5, 2.0, -1.0, 0.75, 1.25, -0.5;
    Eigen::MatrixXd da(2, 3);
    da << 2e-16, -3e-16, 1e-16, -1e-16, 4e-16, 2e-16;
    Eigen::MatrixXd db(3, 2);
    db << -1e-16, 2e-16, 3e-16, -2e-16, 1e-16, 4e-16;
    const Eigen::MatrixXd ea = da.cwiseAbs();
    const Eigen::MatrixXd eb = db.cwiseAbs();
    const Eigen::MatrixXd sum = a + da;
    const Eigen::MatrixXd right = b + db;
    const Eigen::MatrixXd actual = sum * right - a * b;
    const Eigen::MatrixXd bound = qcx::properties::internal::F1ProductErrorUpper(a, ea, b, eb);
    ASSERT_EQ(bound.rows(), a.rows());
    ASSERT_EQ(bound.cols(), b.cols());

    for (Eigen::Index i = 0; i < bound.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < bound.cols(); ++j)
        {
            EXPECT_GE(bound(i, j), 0.0);
            EXPECT_LE(std::abs(actual(i, j)), bound(i, j));
        }
    }

    EXPECT_GE(qcx::properties::internal::F1ErrorFrobeniusUpper(bound), actual.norm());
    EXPECT_GT(qcx::properties::internal::F1ErrorFrobeniusUpper(bound), 0.0);

    // Zero perturbation still carries the operation-counted rounding term.
    const Eigen::MatrixXd zeroRows = Eigen::MatrixXd::Zero(2, 3);
    const Eigen::MatrixXd zeroCols = Eigen::MatrixXd::Zero(3, 2);
    const Eigen::MatrixXd rounding =
        qcx::properties::internal::F1ProductErrorUpper(a, zeroRows, b, zeroCols);
    const double gamma = qcx::properties::internal::F1GammaRounding(5);
    EXPECT_GT(gamma, 0.0);

    for (Eigen::Index i = 0; i < rounding.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < rounding.cols(); ++j)
        {
            double magnitude = 0.0;

            for (Eigen::Index k = 0; k < a.cols(); ++k)
            {
                magnitude += std::abs(a(i, k)) * std::abs(b(k, j));
            }

            EXPECT_GE(rounding(i, j), gamma * std::abs(magnitude));
        }
    }

    // Shape mismatches are rejected rather than returning a partial bound.
    EXPECT_EQ(
        qcx::properties::internal::F1ProductErrorUpper(a, Eigen::MatrixXd::Zero(2, 2), b, zeroCols)
            .size(),
        0);
    EXPECT_EQ(
        qcx::properties::internal::F1ProductErrorUpper(a, zeroRows, b, Eigen::MatrixXd::Zero(2, 2))
            .size(),
        0);
    EXPECT_EQ(qcx::properties::internal::F1ProductErrorUpper(
                  a, zeroRows, Eigen::MatrixXd::Zero(2, 2), Eigen::MatrixXd::Zero(2, 2))
                  .size(),
              0);
}

TEST(F1CertificateTest, FourHalfTransformPerturbationStaysInsideForwardEnvelope) {
    constexpr Eigen::Index n = 4;
    Eigen::MatrixXd overlap = Eigen::MatrixXd::Identity(n, n);
    overlap(0, 1) = 0.17;
    overlap(1, 0) = 0.17;
    overlap(2, 3) = -0.09;
    overlap(3, 2) = -0.09;
    overlap(1, 2) = 0.04;
    overlap(2, 1) = 0.04;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(overlap);
    ASSERT_EQ(solver.info(), Eigen::Success);
    const Eigen::MatrixXd x = solver.eigenvectors() *
                              solver.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() *
                              solver.eigenvectors().transpose();
    Eigen::MatrixXd dx = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            const double sign = ((i + j) % 2 == 0) ? 1.0 : -1.0;
            dx(i, j) = sign * (1e-15 + 3e-16 * static_cast<double>(i + 2 * j + 1));
        }
    }

    Eigen::MatrixXd tensor = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            tensor(i, j) = 0.3 * static_cast<double>((i + 1) * (j + 2)) / 10.0 +
                           ((i - j) % 2 == 0 ? 0.05 : -0.07);
        }
    }

    Eigen::MatrixXd dtensor = Eigen::MatrixXd::Zero(n, n);
    const double perturbationScale = 7e-16;

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            dtensor(i, j) = perturbationScale * ((i + j) % 3 == 0 ? 1.0 : -1.0) *
                            static_cast<double>(i + j + 1);
        }
    }

    Eigen::MatrixXd represented = tensor;
    Eigen::MatrixXd perturbed = tensor + dtensor;
    Eigen::MatrixXd errorRadius = dtensor.cwiseAbs();
    const Eigen::MatrixXd xActual = x + dx;
    const Eigen::MatrixXd xAbsError = dx.cwiseAbs();
    const Eigen::MatrixXd xt = x.transpose();
    const Eigen::MatrixXd xtActual = xActual.transpose();
    const Eigen::MatrixXd xtAbsError = xAbsError.transpose();

    for (int stage = 0; stage < 4; ++stage)
    {
        const bool right = (stage % 2 == 0);
        const Eigen::MatrixXd& factor = right ? x : xt;
        const Eigen::MatrixXd& factorActual = right ? xActual : xtActual;
        const Eigen::MatrixXd& factorError = right ? xAbsError : xtAbsError;
        errorRadius = qcx::properties::internal::F1ProductErrorUpper(
            represented, errorRadius, factor, factorError);
        represented = represented * factor;
        perturbed = perturbed * factorActual;
    }

    const Eigen::MatrixXd actualError = perturbed - represented;

    for (Eigen::Index i = 0; i < actualError.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < actualError.cols(); ++j)
        {
            EXPECT_GE(errorRadius(i, j), 0.0);
            EXPECT_LE(std::abs(actualError(i, j)), errorRadius(i, j));
        }
    }

    EXPECT_GE(qcx::properties::internal::F1ErrorFrobeniusUpper(errorRadius), actualError.norm());
}

TEST(F1CertificateTest, Sha256CanonicalStreamDigestVectorAndInvalidRejection) {
    qcx::properties::internal::F1Sha256 hasher;
    hasher.Bytes("abc", 3);
    EXPECT_EQ(hasher.Hex(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    qcx::properties::internal::F1Sha256 positiveZero;
    qcx::properties::internal::F1Sha256 negativeZero;
    ASSERT_TRUE(positiveZero.Double(0.0));
    ASSERT_TRUE(negativeZero.Double(-0.0));
    EXPECT_NE(positiveZero.Hex(), negativeZero.Hex());

    qcx::properties::internal::F1Sha256 nanHasher;
    EXPECT_FALSE(nanHasher.Double(std::numeric_limits<double>::quiet_NaN()));
    qcx::properties::internal::F1Sha256 infinityHasher;
    EXPECT_FALSE(infinityHasher.Double(std::numeric_limits<double>::infinity()));

    qcx::properties::internal::F1Sha256 first;
    first.Header("qcx-f1-stream-v1", "matrix");
    Eigen::MatrixXd matrix(2, 2);
    matrix << 1.0, -2.0, 0.5, 3.25;
    ASSERT_TRUE(first.Matrix(matrix));
    qcx::properties::internal::F1Sha256 second;
    second.Header("qcx-f1-stream-v1", "matrix");
    ASSERT_TRUE(second.Matrix(matrix));
    EXPECT_EQ(first.Hex(), second.Hex());
}

TEST(F1CertificateTest, ReferenceModelProvenanceAndJsonControls) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    EXPECT_EQ(qcx::properties::F1ReferenceModelName(F1ReferenceModel::kRepresentedFp64Inputs),
              "represented_fp64_inputs_v1");
    EXPECT_EQ(qcx::properties::F1ClaimString(F1ReferenceModel::kRepresentedFp64Inputs),
              "represented_fp64_inputs");
    EXPECT_EQ(qcx::properties::F1ReferenceModelName(F1ReferenceModel::kExactGaussianFiniteBasis),
              "exact_finite_basis_gaussian");
    EXPECT_EQ(qcx::properties::F1ClaimString(F1ReferenceModel::kExactGaussianFiniteBasis),
              "exact_finite_basis_gaussian");

    F1CertificateOptions options = HfOptions();
    options.referenceModel.reset();
    auto missing = CertifyXcCurvature(fixture.molecule,
                                      fixture.basis,
                                      fixture.rhf,
                                      fixture.geometry.overlap,
                                      fixture.geometry.core,
                                      options);
    ASSERT_TRUE(missing.has_value()) << missing.error().message;
    EXPECT_EQ(missing->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(missing->refusalId, qcx::properties::refusal::kF1ReferenceModelMissing.id);
    EXPECT_EQ(missing->claimString, "");
    EXPECT_FALSE(missing->referenceModel.has_value());
    EXPECT_FALSE(missing->inputProvenance.referenceModel.has_value());
    EXPECT_EQ(missing->gridFingerprint.rfind("sha256:", 0), 0U);
    EXPECT_FALSE(missing->inputDigests.empty());
    EXPECT_EQ(missing->inputProvenance.geometryDigest.rfind("sha256:", 0), 0U);
    EXPECT_FALSE(missing->inputProvenance.basisDigest.empty());
    EXPECT_FALSE(missing->semantics.numericalEnvironment.empty());
    const std::string missingJson = qcx::properties::F1CertificateRecordToJson(*missing);
    EXPECT_NE(missingJson.find("\"reference_model\":null"), std::string::npos);
    EXPECT_EQ(missingJson.find("\"reference_model\":\"represented_fp64_inputs_v1\""),
              std::string::npos);
    auto missingWithClaim = *missing;
    missingWithClaim.claimString = "represented_fp64_inputs";
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(missingWithClaim).has_value());
    EXPECT_EQ(qcx::properties::F1ReferenceModelName(static_cast<F1ReferenceModel>(99)), "");
    EXPECT_EQ(qcx::properties::F1ClaimString(static_cast<F1ReferenceModel>(99)), "");

    options = HfOptions();
    options.referenceModel = F1ReferenceModel::kExactGaussianFiniteBasis;
    auto exact = CertifyXcCurvature(fixture.molecule,
                                    fixture.basis,
                                    fixture.rhf,
                                    fixture.geometry.overlap,
                                    fixture.geometry.core,
                                    options);
    ASSERT_TRUE(exact.has_value()) << exact.error().message;
    EXPECT_EQ(exact->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(exact->refusalId, qcx::properties::refusal::kF1AoEnclosureUnavailable.id);
    ASSERT_TRUE(exact->referenceModel.has_value());
    EXPECT_EQ(*exact->referenceModel, F1ReferenceModel::kExactGaussianFiniteBasis);
    EXPECT_EQ(exact->claimString, "exact_finite_basis_gaussian");
    ASSERT_TRUE(exact->inputProvenance.referenceModel.has_value());
    EXPECT_EQ(*exact->inputProvenance.referenceModel, F1ReferenceModel::kExactGaussianFiniteBasis);
    EXPECT_EQ(exact->gridFingerprint.rfind("sha256:", 0), 0U);

    options = HfOptions();
    options.provenance.qcxRevision.clear();
    auto incomplete = CertifyXcCurvature(fixture.molecule,
                                         fixture.basis,
                                         fixture.rhf,
                                         fixture.geometry.overlap,
                                         fixture.geometry.core,
                                         options);
    ASSERT_TRUE(incomplete.has_value()) << incomplete.error().message;
    EXPECT_EQ(incomplete->status, F1CertificateStatus::kRefused);
    EXPECT_EQ(incomplete->refusalId, qcx::properties::refusal::kF1InputDigestMissing.id);
}

TEST(F1CertificateTest, CheckedSerializerRejectsInvalidAndRoundTripsOfferedRecord) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    auto refusedResult = CertifyXcCurvature(fixture.molecule,
                                            fixture.basis,
                                            fixture.rhf,
                                            fixture.geometry.overlap,
                                            fixture.geometry.core,
                                            HfOptions());
    ASSERT_TRUE(refusedResult.has_value()) << refusedResult.error().message;

    // The refused record carries only present diagnostics and omits uncomputed
    // scalar result fields.
    auto badLedgerNonfinite = *refusedResult;
    badLedgerNonfinite.inputLedger.epsilonXUpper = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badLedgerNonfinite).has_value());
    EXPECT_TRUE(qcx::properties::F1CertificateRecordToJson(badLedgerNonfinite).empty());

    qcx::properties::F1CertificateRecord complete = *refusedResult;
    complete.status = F1CertificateStatus::kOffered;
    complete.refusalId.clear();
    complete.refusalMessage.clear();
    complete.functional = "pbe";
    complete.referenceModel = F1ReferenceModel::kRepresentedFp64Inputs;
    complete.claimString = "represented_fp64_inputs";
    complete.inputProvenance.referenceModel = F1ReferenceModel::kRepresentedFp64Inputs;
    complete.inputLedger.lambdaMinSLower = 1.0;
    complete.inputLedger.epsilonXUpper = 0.0;
    complete.inputLedger.occupiedFrameErrorUpper = 0.0;
    complete.inputLedger.projectorErrorUpper = 0.0;
    complete.inputLedger.aoValueRadiusMax = 0.0;
    complete.inputLedger.aoGradientRadiusMax = 0.0;
    complete.inputLedger.rhoWidthMax = 0.0;
    complete.inputLedger.sigmaWidthMax = 0.0;
    complete.inputLedger.xcPotentialErrorNorm = 0.0;
    complete.inputLedger.xcActionErrorNorm = 0.0;
    complete.inputLedger.oneElectronErrorNorm = 0.0;
    complete.inputLedger.contractionRoundingNorm = 0.0;
    complete.inputLedger.hessianInputErrorNorm = 0.0;
    complete.inputLedger.eriReferenceValues = "represented_fp64";
    complete.inputEnclosureCertified = true;
    complete.xcProvenance = qcx::properties::F1XcProvenance{
        "excgrid-interval-tier-2", "mpfr-directed-v1", "4.2.1", 256U, true, true, true};
    complete.hessianEnvelopeAvailable = true;
    complete.hessianBuildEnvelopeCertified = true;
    complete.hessianEnvelope.allTermsCertified = true;
    complete.hessianEnvelope.hfEriTransformUpper = 0.001;
    complete.hessianEnvelope.hfFockContractionUpper = 0.002;
    complete.hessianEnvelope.hfMoBlockUpper = 0.003;
    complete.hessianEnvelope.hfHessianActionUpper = 0.004;
    complete.hessianEnvelope.xcDerivativeIntervalUpper = 0.005;
    complete.hessianEnvelope.xcPotentialBlockUpper = 0.006;
    complete.hessianEnvelope.xcKernelActionUpper = 0.007;
    complete.hessianEnvelope.xcGridAccumulationUpper = 0.008;
    complete.hessianEnvelope.aoEvaluationUpper = 0.009;
    complete.hessianEnvelope.overlapTransformUpper = 0.010;
    complete.hessianEnvelope.totalUpper = 0.020;
    complete.hessianEnvelope.hfOrbitalGradientErrorUpper = 0.011;
    complete.hessianEnvelope.xcOrbitalGradientErrorUpper = 0.012;
    complete.hessianEnvelope.rotationDimension = kOccupied * kVirtual;
    complete.hessianEnvelope.gridPoints = 17U;
    complete.hessianEnvelope.unitActions = kOccupied * kVirtual;
    complete.hessianBuildErrorUpper = 0.020;
    complete.densityProjectorDifferenceUpper = 0.0;
    complete.projectorPath.sChordUpper = 0.019;
    complete.projectorPath.geodesicLengthUpper = 0.020;
    complete.projectorPath.overlapMinEigenvalueLower = 0.5;
    complete.projectorPath.overlapInverseSqrtResidualUpper = 0.001;
    complete.projectorPath.occupiedProjectorResidualUpper = 0.001;
    complete.projectorPath.occupiedRank = kOccupied;
    complete.projectorPath.proofVersion = "geodesic-path-v1";
    complete.muLower = 1.0;
    complete.gammaUpper = 0.08;
    complete.xcC3Upper = 0.006;
    complete.xcC2Upper = 0.004;
    complete.xcCurvatureUpper = 0.010;
    complete.s1 = 0.010;
    complete.sBox = 0.020;
    complete.densityErrorUpper = 0.020;
    complete.energyErrorUpper = 0.025;
    complete.pathJetPoints = 17U;
    complete.fallbackPoints = 0U;
    complete.refusedPoints = 0U;
    complete.muCertificateKind = F1MuCertificateKind::kCertifiedWeyl;
    complete.gammaJkUpper = 0.070;
    complete.gammaUpper = 0.080;
    complete.fp64EvaluationErrorUpper = 0.005;
    complete.relaxationErrorUpper = 0.020;
    complete.jkFockAssemblyErrorUpper = 0.0;
    complete.xcFockAssemblyErrorUpper = 0.0;
    complete.jkEnergyAssemblyErrorUpper = 0.0;
    complete.xcEnergyAssemblyErrorUpper = 0.0;
    complete.xcToMuRatio = 0.010;
    complete.productionMarginPassed = true;

    auto offered = qcx::properties::TryF1CertificateRecordToJson(complete);
    ASSERT_TRUE(offered.has_value()) << offered.error().message;
    const std::string& json = *offered;
    EXPECT_TRUE(JsonDelimitersBalanced(json));
    EXPECT_EQ(json.back(), '}');

    for (const char* key : {"mu_lower",
                            "gamma_upper",
                            "xc_c3_upper",
                            "xc_c2_upper",
                            "xc_curvature_upper",
                            "s1",
                            "s_box",
                            "density_error_upper",
                            "energy_error_upper",
                            "path_jet_points",
                            "fallback_points",
                            "refused_points",
                            "mu_certificate_kind",
                            "gamma_jk_upper",
                            "hessian_build_error_upper",
                            "fp64_evaluation_error_upper",
                            "relaxation_error_upper",
                            "jk_fock_assembly_error_upper",
                            "xc_fock_assembly_error_upper",
                            "jk_energy_assembly_error_upper",
                            "xc_energy_assembly_error_upper",
                            "xc_to_mu_ratio",
                            "production_margin_passed",
                            "lambda_min_s_lower",
                            "epsilon_x_upper",
                            "occupied_frame_error_upper",
                            "projector_error_upper",
                            "ao_value_radius_max",
                            "ao_gradient_radius_max",
                            "rho_width_max",
                            "sigma_width_max",
                            "xc_potential_error_norm",
                            "xc_action_error_norm",
                            "one_electron_error_norm",
                            "contraction_rounding_norm",
                            "hessian_input_error_norm",
                            "eri_exact_gaussian_error_bound",
                            "eri_reference_values",
                            "input_enclosure_certified",
                            "hessian_build_envelope_certified",
                            "hessian_envelope",
                            "projector_path",
                            "s_chord_upper",
                            "geodesic_length_upper",
                            "overlap_min_eigenvalue_lower",
                            "overlap_inverse_sqrt_residual_upper",
                            "occupied_projector_residual_upper",
                            "occupied_rank",
                            "proof_version",
                            "xc_provenance_status",
                            "xc_interval_program_version",
                            "xc_transcendental_backend",
                            "xc_transcendental_library_version",
                            "xc_transcendental_precision_bits",
                            "xc_correctly_rounded_transcendentals",
                            "xc_ieee_arithmetic_contract_verified",
                            "xc_certificate_capable"})
    {
        const std::string needle = std::string("\"") + key + "\":";
        EXPECT_NE(json.find(needle), std::string::npos) << key;
    }

    EXPECT_NE(json.find("\"claim_string\":\"represented_fp64_inputs\""), std::string::npos);
    EXPECT_EQ(json.find("\"claim\":"), std::string::npos);
    EXPECT_NE(json.find("\"reference_model\":\"represented_fp64_inputs_v1\""), std::string::npos);
    EXPECT_NE(json.find("\"mu_certificate_kind\":\"certified_weyl\""), std::string::npos);
    EXPECT_NE(json.find("\"eri_exact_gaussian_error_bound\":null"), std::string::npos);
    EXPECT_NE(json.find("\"xc_provenance_status\":\"certified\""), std::string::npos);

    auto nonfinite = complete;
    nonfinite.muLower = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(nonfinite).has_value());
    EXPECT_TRUE(qcx::properties::F1CertificateRecordToJson(nonfinite).empty());

    auto badStatus = complete;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    badStatus.status = static_cast<F1CertificateStatus>(99);
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badStatus).has_value());

    auto badKind = complete;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    badKind.muCertificateKind = static_cast<F1MuCertificateKind>(99);
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badKind).has_value());

    auto noXcProvenance = complete;
    noXcProvenance.xcProvenance.reset();
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(noXcProvenance).has_value());

    auto incompleteEnclosure = complete;
    incompleteEnclosure.inputEnclosureCertified = false;
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(incompleteEnclosure).has_value());

    auto badEnvelope = complete;
    badEnvelope.hessianEnvelope.totalUpper = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badEnvelope).has_value());

    auto badPath = complete;
    badPath.projectorPath.sChordUpper = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badPath).has_value());

    auto badBackend = complete;
    badBackend.xcProvenance->transcendentalBackend = "libm-8ulp-empirical";
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badBackend).has_value());

    auto lowPrecision = complete;
    lowPrecision.xcProvenance->precisionBits = 53U;
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(lowPrecision).has_value());

    auto conditional = complete;
    conditional.muCertificateKind = F1MuCertificateKind::kConditionalDavidson;
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(conditional).has_value());

    auto badClaim = complete;
    badClaim.claimString = "wrong_claim";
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badClaim).has_value());

    auto badProvenanceModel = complete;
    badProvenanceModel.inputProvenance.referenceModel = F1ReferenceModel::kExactGaussianFiniteBasis;
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badProvenanceModel).has_value());

    auto badEnvelopeFlag = complete;
    badEnvelopeFlag.hessianEnvelope.allTermsCertified = false;
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badEnvelopeFlag).has_value());

    auto noDigests = complete;
    noDigests.inputDigests.clear();
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(noDigests).has_value());

    auto badRefusedProvenance = *refusedResult;
    badRefusedProvenance.xcProvenance = qcx::properties::F1XcProvenance{
        "excgrid-interval-tier-2", "libm-8ulp-empirical", "platform", 64U, false, false, false};
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badRefusedProvenance).has_value());

    auto badTier = complete;
    badTier.intervalTierVersion = "excgrid-interval-tier-1";
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badTier).has_value());

    auto badXcVersion = complete;
    badXcVersion.xcProvenance->intervalProgramVersion = "other-program";
    EXPECT_FALSE(qcx::properties::TryF1CertificateRecordToJson(badXcVersion).has_value());

    auto hfOffered = complete;
    hfOffered.functional = "hf";
    hfOffered.xcProvenance.reset();
    auto hfJson = qcx::properties::TryF1CertificateRecordToJson(hfOffered);
    ASSERT_TRUE(hfJson.has_value()) << hfJson.error().message;
    EXPECT_NE(hfJson->find("\"xc_provenance_status\":\"not_applicable\""), std::string::npos);
    EXPECT_EQ(hfJson->find("\"xc_certificate_capable\":"), std::string::npos);
}

TEST(F1CertificateTest, VerifiedSpdInverseSqrtAndFrameEnclosures) {
    Eigen::MatrixXd lower(4, 4);
    lower << 2.0, 0.0, 0.0, 0.0, 0.3, 1.5, 0.0, 0.0, -0.2, 0.4, 1.2, 0.0, 0.1, -0.3, 0.5, 1.1;
    const Eigen::MatrixXd overlap = lower * lower.transpose();
    const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(4, 4);
    auto spd = qcx::properties::internal::CertifyPositiveDefinite(overlap, zero);
    ASSERT_TRUE(spd.has_value()) << spd.error().message;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(overlap);
    ASSERT_EQ(solver.info(), Eigen::Success);
    EXPECT_GT(spd->lambdaMinLower, 0.0);
    EXPECT_LE(spd->lambdaMinLower, solver.eigenvalues().minCoeff() + 1e-13);
    EXPECT_LT(spd->factorResidualFrobeniusUpper, 1e-12);
    EXPECT_GT(spd->factorInverseFrobeniusUpper, 0.0);

    const Eigen::MatrixXd xHat = solver.eigenvectors() *
                                 solver.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() *
                                 solver.eigenvectors().transpose();
    auto xCertificate = qcx::properties::internal::CertifyInverseSquareRoot(overlap, zero, xHat);
    ASSERT_TRUE(xCertificate.has_value()) << xCertificate.error().message;
    const Eigen::MatrixXd trueX = solver.eigenvectors() *
                                  solver.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() *
                                  solver.eigenvectors().transpose();
    EXPECT_GT(xCertificate->epsilonXUpper, 0.0);
    EXPECT_LT(xCertificate->epsilonXUpper, 1e-10);
    EXPECT_LE((xCertificate->inverseSquareRoot - trueX).norm(), xCertificate->epsilonXUpper);
    EXPECT_LT(xCertificate->residualFrobeniusUpper, 1e-12);
    EXPECT_LT(xCertificate->symmetrisationErrorUpper, 1e-14);

    const Eigen::MatrixXd scalarOverlap = Eigen::MatrixXd::Constant(1, 1, 0.25);
    const Eigen::MatrixXd scalarZero = Eigen::MatrixXd::Zero(1, 1);
    const Eigen::MatrixXd scalarCandidate = Eigen::MatrixXd::Constant(1, 1, 2.01);
    auto scalarCertificate = qcx::properties::internal::CertifyInverseSquareRoot(
        scalarOverlap, scalarZero, scalarCandidate);
    ASSERT_TRUE(scalarCertificate.has_value()) << scalarCertificate.error().message;
    EXPECT_GE(scalarCertificate->epsilonXUpper, 0.01);
    EXPECT_LT(scalarCertificate->epsilonXUpper, 0.011);

    Eigen::MatrixXd skew = xHat;
    skew(0, 1) += 1e-13;
    auto skewCertificate = qcx::properties::internal::CertifyInverseSquareRoot(overlap, zero, skew);
    ASSERT_TRUE(skewCertificate.has_value()) << skewCertificate.error().message;
    EXPECT_GT(skewCertificate->symmetrisationErrorUpper, 5e-14);
    const Eigen::MatrixXd symmetricSkew = 0.5 * (skew + skew.transpose());
    EXPECT_LE((skew - symmetricSkew).norm(), skewCertificate->symmetrisationErrorUpper + 1e-15);

    auto negativeCandidate =
        qcx::properties::internal::CertifyInverseSquareRoot(overlap, zero, -xHat);
    ASSERT_FALSE(negativeCandidate.has_value());
    EXPECT_EQ(negativeCandidate.error().id, qcx::properties::refusal::kF1InverseSqrtUnverified.id);

    Eigen::MatrixXd indefinite = Eigen::MatrixXd::Identity(3, 3);
    indefinite(1, 1) = -1e-18;
    auto badSpd =
        qcx::properties::internal::CertifyPositiveDefinite(indefinite, Eigen::MatrixXd::Zero(3, 3));
    ASSERT_FALSE(badSpd.has_value());
    EXPECT_EQ(badSpd.error().id, qcx::properties::refusal::kF1OverlapNotPositive.id);

    auto wideBlock = qcx::properties::internal::CertifyPositiveDefinite(
        overlap, Eigen::MatrixXd::Constant(4, 4, 1.0));
    ASSERT_FALSE(wideBlock.has_value());
    EXPECT_EQ(wideBlock.error().id, qcx::properties::refusal::kF1OverlapNotPositive.id);

    Eigen::MatrixXd frameLower(3, 3);
    frameLower << 1.7, 0.0, 0.0, 0.25, 1.3, 0.0, -0.15, 0.2, 1.1;
    const Eigen::MatrixXd frameOverlap = frameLower * frameLower.transpose();
    const Eigen::MatrixXd frameZero = Eigen::MatrixXd::Zero(3, 3);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> frameSolver(frameOverlap);
    ASSERT_EQ(frameSolver.info(), Eigen::Success);
    const Eigen::MatrixXd frameXHat =
        frameSolver.eigenvectors() *
        frameSolver.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() *
        frameSolver.eigenvectors().transpose();
    auto frameXCertificate =
        qcx::properties::internal::CertifyInverseSquareRoot(frameOverlap, frameZero, frameXHat);
    ASSERT_TRUE(frameXCertificate.has_value()) << frameXCertificate.error().message;
    auto seedEnclosure = qcx::properties::internal::EncloseOrthonormalSeed(
        *frameXCertificate, frameOverlap, Eigen::MatrixXd::Identity(3, 3));
    ASSERT_TRUE(seedEnclosure.has_value()) << seedEnclosure.error().message;
    EXPECT_TRUE(seedEnclosure->midpoint.allFinite());
    EXPECT_TRUE(seedEnclosure->radius.allFinite());
    EXPECT_EQ(seedEnclosure->radius.rows(), 3);
    EXPECT_EQ(seedEnclosure->radius.cols(), 3);
    EXPECT_GE(seedEnclosure->radius.minCoeff(), 0.0);
    EXPECT_GT(seedEnclosure->radius.maxCoeff(), 0.0);
    auto frame = qcx::properties::internal::ReorthonormaliseFrame(
        *frameXCertificate, Eigen::MatrixXd::Identity(3, 3), frameOverlap, frameZero, 1);
    ASSERT_TRUE(frame.has_value()) << frame.error().message;
    EXPECT_LT(frame->orthonormalGramResidualUpper, 1e-12);
    EXPECT_LT(frame->orthonormalityResidualUpper, 1e-9);
    EXPECT_LT(frame->occupiedProjectorResidualUpper, 1e-12);
    EXPECT_LT(frame->frameCorrectionUpper, 1e-12);
    EXPECT_EQ(frame->coefficientsEntryRadius.rows(), 3);
    EXPECT_EQ(frame->coefficientsEntryRadius.cols(), 3);
    EXPECT_EQ(frame->orthonormalBasisEntryRadius.rows(), 3);
    EXPECT_EQ(frame->orthonormalBasisEntryRadius.cols(), 3);
    EXPECT_TRUE(frame->coefficientsEntryRadius.allFinite());
    EXPECT_TRUE(frame->orthonormalBasisEntryRadius.allFinite());
    EXPECT_GE(frame->coefficientsEntryRadius.minCoeff(), 0.0);
    EXPECT_GE(frame->orthonormalBasisEntryRadius.minCoeff(), 0.0);
    EXPECT_LE((frame->orthonormalBasis.transpose() * frame->orthonormalBasis -
               Eigen::MatrixXd::Identity(3, 3))
                  .norm(),
              1e-10);
    EXPECT_LE((frame->coefficientsAo.transpose() * frameOverlap * frame->coefficientsAo -
               Eigen::MatrixXd::Identity(3, 3))
                  .norm(),
              1e-10);
    const Eigen::MatrixXd& projector = frame->occupiedProjectorAo;
    EXPECT_LE((projector - projector.transpose()).norm(), 1e-12);
    EXPECT_LE((projector * frameOverlap * projector - projector).norm(), 1e-10);

    auto scaledFrame = qcx::properties::internal::ReorthonormaliseFrame(
        *frameXCertificate, 2.0 * Eigen::MatrixXd::Identity(3, 3), frameOverlap, frameZero, 1);
    ASSERT_TRUE(scaledFrame.has_value()) << scaledFrame.error().message;
    EXPECT_LT(scaledFrame->orthonormalityResidualUpper, 1e-9);

    Eigen::VectorXd energies(3);
    energies << -1.0, -0.5, 0.3;
    auto gap = qcx::properties::internal::CertifyOccupiedGapLower(energies, 2);
    ASSERT_TRUE(gap.has_value()) << gap.error().message;
    EXPECT_GT(*gap, 0.0);
    EXPECT_NEAR(*gap, 0.8, 1e-12);
    Eigen::VectorXd crossing(2);
    crossing << -0.1, -0.2;
    auto badGap = qcx::properties::internal::CertifyOccupiedGapLower(crossing, 1);
    ASSERT_FALSE(badGap.has_value());
    EXPECT_EQ(badGap.error().id, qcx::properties::refusal::kF1OccupiedGapUnresolved.id);
}

TEST(F1CertificateTest, AoPointWrapperAndDensitySigmaBoxes) {
    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    auto evaluator = qcx::grid::AoEvaluator::Create(fixture.molecule, fixture.basis);
    ASSERT_TRUE(evaluator.has_value()) << evaluator.error().message;

    const std::array<double, 3> point{0.08, 0.12, -0.18};
    std::vector<double> values(kNumBasis, 0.0);
    std::vector<double> gradients(3 * kNumBasis, 0.0);
    evaluator->EvaluateGradients(point, std::span<double>(values), std::span<double>(gradients));
    auto ao = qcx::properties::internal::EvaluateGradientsEnclosed(
        *evaluator, point, qcx::properties::internal::AoBoundDomain::kRepresentedFp64Output);
    ASSERT_TRUE(ao.has_value()) << ao.error().message;
    ASSERT_EQ(ao->values.size(), kNumBasis);
    ASSERT_EQ(ao->gradients.size(), kNumBasis);

    for (std::size_t mu = 0; mu < kNumBasis; ++mu)
    {
        EXPECT_DOUBLE_EQ(ao->values[mu].lo, values[mu]);
        EXPECT_DOUBLE_EQ(ao->values[mu].hi, values[mu]);

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_DOUBLE_EQ(ao->gradients[mu][axis].lo, gradients[3 * mu + axis]);
            EXPECT_DOUBLE_EQ(ao->gradients[mu][axis].hi, gradients[3 * mu + axis]);
        }
    }

    auto exactAo = qcx::properties::internal::EvaluateGradientsEnclosed(
        *evaluator, point, qcx::properties::internal::AoBoundDomain::kExactGaussian);
    ASSERT_FALSE(exactAo.has_value());
    EXPECT_EQ(exactAo.error().id, qcx::properties::refusal::kF1AoEnclosureUnavailable.id);
    auto badPoint = qcx::properties::internal::EvaluateGradientsEnclosed(
        *evaluator,
        {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0},
        qcx::properties::internal::AoBoundDomain::kRepresentedFp64Output);
    ASSERT_FALSE(badPoint.has_value());
    EXPECT_EQ(badPoint.error().id, qcx::properties::refusal::kF1AoEnclosureUnavailable.id);

    const Eigen::MatrixXd zeroRadius = Eigen::MatrixXd::Zero(kNumBasis, kNumBasis);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlapSolver(fixture.geometry.overlap);
    ASSERT_EQ(overlapSolver.info(), Eigen::Success);
    const Eigen::MatrixXd xHat =
        overlapSolver.eigenvectors() *
        overlapSolver.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() *
        overlapSolver.eigenvectors().transpose();
    auto xCertificate = qcx::properties::internal::CertifyInverseSquareRoot(
        fixture.geometry.overlap, zeroRadius, xHat);
    ASSERT_TRUE(xCertificate.has_value()) << xCertificate.error().message;
    const Eigen::MatrixXd squareRoot = overlapSolver.eigenvectors() *
                                       overlapSolver.eigenvalues().cwiseSqrt().asDiagonal() *
                                       overlapSolver.eigenvectors().transpose();
    auto frame =
        qcx::properties::internal::ReorthonormaliseFrame(*xCertificate,
                                                         squareRoot * fixture.rhf.coefficients,
                                                         fixture.geometry.overlap,
                                                         zeroRadius,
                                                         kOccupied);
    ASSERT_TRUE(frame.has_value()) << frame.error().message;

    auto box = qcx::properties::internal::ContractDensitySigmaBox(*frame, kOccupied, *ao);
    ASSERT_TRUE(box.has_value()) << box.error().message;
    EXPECT_FALSE(box->exactZeroAoVector);
    EXPECT_EQ(box->occupiedTerms, kOccupied);

    long double rhoReference = 0.0L;
    std::array<long double, 3> gradientReference{0.0L, 0.0L, 0.0L};

    for (std::size_t orbital = 0; orbital < kOccupied; ++orbital)
    {
        long double projection = 0.0L;
        std::array<long double, 3> gradientProjection{0.0L, 0.0L, 0.0L};

        for (std::size_t mu = 0; mu < kNumBasis; ++mu)
        {
            const long double coefficient = static_cast<long double>(frame->coefficientsAo(
                static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(orbital)));
            projection += coefficient * static_cast<long double>(values[mu]);

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradientProjection[axis] +=
                    coefficient * static_cast<long double>(gradients[3 * mu + axis]);
            }
        }

        rhoReference += 2.0L * projection * projection;

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            gradientReference[axis] += 4.0L * projection * gradientProjection[axis];
        }
    }

    long double sigmaReference = 0.0L;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        sigmaReference += gradientReference[axis] * gradientReference[axis];
    }

    EXPECT_LE(static_cast<long double>(box->rho.lo), rhoReference);
    EXPECT_GE(static_cast<long double>(box->rho.hi), rhoReference);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        EXPECT_LE(static_cast<long double>(box->gradRho[axis].lo), gradientReference[axis]);
        EXPECT_GE(static_cast<long double>(box->gradRho[axis].hi), gradientReference[axis]);
    }

    EXPECT_LE(static_cast<long double>(box->sigma.lo), sigmaReference);
    EXPECT_GE(static_cast<long double>(box->sigma.hi), sigmaReference);

    auto zeroAo = *ao;

    for (auto& value : zeroAo.values)
    {
        value = qcx::properties::internal::F1PointInterval(0.0);
    }

    for (auto& gradient : zeroAo.gradients)
    {
        for (auto& axis : gradient)
        {
            axis = qcx::properties::internal::F1PointInterval(0.0);
        }
    }

    auto zeroBox = qcx::properties::internal::ContractDensitySigmaBox(*frame, kOccupied, zeroAo);
    ASSERT_TRUE(zeroBox.has_value()) << zeroBox.error().message;
    EXPECT_TRUE(zeroBox->exactZeroAoVector);
    EXPECT_EQ(zeroBox->rho.lo, 0.0);
    EXPECT_EQ(zeroBox->rho.hi, 0.0);

    qcx::properties::internal::CertifiedOrbitalFrame zeroFrame = *frame;
    zeroFrame.coefficientsAo = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(kNumBasis),
                                                     static_cast<Eigen::Index>(kNumBasis));
    auto lowDensity = qcx::properties::internal::ContractDensitySigmaBox(zeroFrame, kOccupied, *ao);
    ASSERT_FALSE(lowDensity.has_value());
    EXPECT_EQ(lowDensity.error().id, qcx::properties::refusal::kF1DensityBoxInvalid.id);
}

TEST(F1CertificateTest, Q788InverseRootDeltaCriterionAndSpinDensitySeams) {
    const Eigen::MatrixXd identity2 = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::MatrixXd zero2 = Eigen::MatrixXd::Zero(2, 2);
    auto scaledRoot =
        qcx::properties::internal::CertifyInverseSquareRoot(identity2, zero2, 2.0 * identity2);
    ASSERT_FALSE(scaledRoot.has_value());
    EXPECT_EQ(scaledRoot.error().id, qcx::properties::refusal::kF1InverseSqrtUnverified.id);

    auto fixtureResult = MakeWaterFixture();
    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    WaterFixture& fixture = **fixtureResult;
    auto evaluator = qcx::grid::AoEvaluator::Create(fixture.molecule, fixture.basis);
    ASSERT_TRUE(evaluator.has_value()) << evaluator.error().message;
    const std::array<double, 3> point{0.08, 0.12, -0.18};
    auto ao = qcx::properties::internal::EvaluateGradientsEnclosed(
        *evaluator, point, qcx::properties::internal::AoBoundDomain::kRepresentedFp64Output);
    ASSERT_TRUE(ao.has_value()) << ao.error().message;

    qcx::properties::internal::CertifiedOrbitalFrame frame;
    frame.coefficientsAo = Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(kNumBasis),
                                                     static_cast<Eigen::Index>(kNumBasis));
    frame.occupied = kOccupied;

    auto alpha = qcx::properties::internal::ContractOneSpin(*ao, frame, kOccupied);
    ASSERT_TRUE(alpha.has_value()) << alpha.error().message;
    auto betaEmpty = qcx::properties::internal::ContractOneSpin(*ao, frame, 0);
    ASSERT_TRUE(betaEmpty.has_value()) << betaEmpty.error().message;
    EXPECT_EQ(betaEmpty->rho.lo, 0.0);
    EXPECT_EQ(betaEmpty->rho.hi, 0.0);
    EXPECT_EQ(betaEmpty->gradient[0].hi, 0.0);

    auto closed = qcx::properties::internal::ContractClosedShell(*ao, frame, kOccupied);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    auto combined = qcx::properties::internal::CombineTwoSpinChannels(*alpha, *alpha);
    ASSERT_TRUE(combined.has_value()) << combined.error().message;
    EXPECT_NEAR(closed->rho.lo, combined->rho.lo, 1e-14 * (1.0 + std::abs(closed->rho.lo)));
    EXPECT_NEAR(closed->rho.hi, combined->rho.hi, 1e-14 * (1.0 + std::abs(closed->rho.hi)));
    EXPECT_NEAR(closed->rho.lo, 2.0 * alpha->rho.lo, 1e-14 * (1.0 + std::abs(closed->rho.lo)));
    EXPECT_GT(closed->rho.lo, 0.0);

    auto alphaPlusEmpty = qcx::properties::internal::CombineTwoSpinChannels(*alpha, *betaEmpty);
    ASSERT_TRUE(alphaPlusEmpty.has_value()) << alphaPlusEmpty.error().message;
    EXPECT_NEAR(alphaPlusEmpty->rho.lo, alpha->rho.lo, 1e-14 * (1.0 + std::abs(alpha->rho.lo)));
    EXPECT_GT(alphaPlusEmpty->rho.lo, 0.0);

    auto zeroAo = *ao;

    for (auto& value : zeroAo.values)
    {
        value = qcx::properties::internal::F1PointInterval(0.0);
    }

    for (auto& gradient : zeroAo.gradients)
    {
        for (auto& axis : gradient)
        {
            axis = qcx::properties::internal::F1PointInterval(0.0);
        }
    }

    auto zeroSpin = qcx::properties::internal::ContractOneSpin(zeroAo, frame, kOccupied);
    ASSERT_TRUE(zeroSpin.has_value()) << zeroSpin.error().message;
    EXPECT_TRUE(zeroSpin->exactZeroAoVector);
    EXPECT_EQ(zeroSpin->rho.lo, 0.0);
    auto zeroClosed = qcx::properties::internal::ContractClosedShell(zeroAo, frame, kOccupied);
    ASSERT_TRUE(zeroClosed.has_value()) << zeroClosed.error().message;
    EXPECT_TRUE(zeroClosed->exactZeroAoVector);
    EXPECT_EQ(zeroClosed->sigma.lo, 0.0);
    auto zeroCombined = qcx::properties::internal::CombineTwoSpinChannels(*zeroSpin, *zeroSpin);
    ASSERT_TRUE(zeroCombined.has_value()) << zeroCombined.error().message;
    EXPECT_TRUE(zeroCombined->exactZeroAoVector);
    EXPECT_EQ(zeroCombined->rho.lo, 0.0);
    EXPECT_EQ(zeroCombined->sigma.lo, 0.0);
    auto emptyChannel = qcx::properties::internal::ContractOneSpin(*ao, frame, 0);
    ASSERT_TRUE(emptyChannel.has_value()) << emptyChannel.error().message;
    EXPECT_TRUE(emptyChannel->exactZeroAoVector);

    qcx::properties::internal::CertifiedOrbitalFrame emptyFrame = frame;
    emptyFrame.coefficientsAo = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(kNumBasis),
                                                      static_cast<Eigen::Index>(kNumBasis));
    auto zeroProjection = qcx::properties::internal::ContractOneSpin(*ao, emptyFrame, kOccupied);
    ASSERT_FALSE(zeroProjection.has_value());
    EXPECT_EQ(zeroProjection.error().id, qcx::properties::refusal::kF1DensityBoxInvalid.id);

    const Eigen::MatrixXd radius = Eigen::MatrixXd::Constant(
        static_cast<Eigen::Index>(kNumBasis), static_cast<Eigen::Index>(kNumBasis), 1e-13);
    auto widened = qcx::properties::internal::ContractClosedShell(*ao, frame, kOccupied, radius);
    ASSERT_TRUE(widened.has_value()) << widened.error().message;
    EXPECT_LE(widened->rho.lo, closed->rho.lo);
    EXPECT_GE(widened->rho.hi, closed->rho.hi);
    EXPECT_LE(widened->sigma.lo, closed->sigma.lo + 1e-18);
    EXPECT_GE(widened->sigma.hi, closed->sigma.hi - 1e-18);
}

TEST(F1CertificateTest, SmetricRadiiCoverSampledOrbitalRotationPaths) {
    // Identity overlap metric, one occupied and two virtual orbitals. The
    // S-metric envelope is tested against exact projector rotations
    // P(s) = e^{sK} P e^{-sK} at random points and directions.
    constexpr std::size_t n = 3;
    constexpr std::size_t v = 2;
    Eigen::MatrixXd overlap = Eigen::MatrixXd::Identity(n, n);
    Eigen::MatrixXd projector = Eigen::MatrixXd::Zero(n, n);
    projector(0, 0) = 1.0;
    const Eigen::MatrixXd density = 2.0 * projector;
    const double s = 0.2;
    // The chord radius of the rotated projector is sin(s); the geodesic scale
    // maps it back to L <= asin(sin(s)) = s outward.
    auto scale = qcx::properties::internal::MakeF1GeodesicScale(std::sin(s));
    ASSERT_TRUE(scale.has_value()) << scale.error().message;

    Eigen::VectorXd originPhi = Eigen::VectorXd::Zero(n);
    originPhi(0) = 1.0;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> zeroGradient =
        Eigen::Matrix<double, 3, Eigen::Dynamic>::Zero(3, n);
    EXPECT_NEAR(qcx::properties::internal::MakeF1PointRadii(
                    originPhi, zeroGradient, overlap, density, *scale)
                    .rho,
                2.0,
                1e-14);

    std::mt19937_64 generator(20261227ULL);
    const auto randomValue = [&generator]() {
        return static_cast<double>(generator() >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    };
    double worstDensityExcess = 0.0;
    double worstGradientExcess = 0.0;
    double worstSecondDensityExcess = 0.0;
    double worstSecondGradientExcess = 0.0;

    for (int sample = 0; sample < 2000; ++sample)
    {
        Eigen::VectorXd direction(v);

        for (std::size_t a = 0; a < v; ++a)
        {
            direction(static_cast<Eigen::Index>(a)) = randomValue();
        }

        direction.normalize();

        Eigen::MatrixXd generatorMatrix = Eigen::MatrixXd::Zero(n, n);

        for (std::size_t a = 0; a < v; ++a)
        {
            generatorMatrix(static_cast<Eigen::Index>(1 + a), 0) =
                direction(static_cast<Eigen::Index>(a));
            generatorMatrix(0, static_cast<Eigen::Index>(1 + a)) =
                -direction(static_cast<Eigen::Index>(a));
        }

        // exp(s K) by Taylor series; K is antisymmetric, s = 0.2 so a few
        // dozen terms are at machine precision.
        Eigen::MatrixXd exponential = Eigen::MatrixXd::Identity(n, n);
        Eigen::MatrixXd term = Eigen::MatrixXd::Identity(n, n);

        for (int order = 1; order <= 40; ++order)
        {
            term = (s / static_cast<double>(order)) * (generatorMatrix * term);
            exponential += term;
        }

        const Eigen::MatrixXd rotatedProjector = exponential * projector * exponential.transpose();
        const Eigen::MatrixXd rotatedDensity = 2.0 * rotatedProjector;
        const Eigen::MatrixXd firstDensity =
            2.0 * (generatorMatrix * projector - projector * generatorMatrix);

        Eigen::VectorXd phi(n);
        Eigen::Matrix<double, 3, Eigen::Dynamic> gradPhi(3, n);

        for (std::size_t i = 0; i < n; ++i)
        {
            phi(static_cast<Eigen::Index>(i)) = randomValue();

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradPhi(static_cast<Eigen::Index>(axis), static_cast<Eigen::Index>(i)) =
                    randomValue();
            }
        }

        const auto radii =
            qcx::properties::internal::MakeF1PointRadii(phi, gradPhi, overlap, density, *scale);
        const double rho0 = phi.dot(density * phi);
        const Eigen::Vector3d grad0 = 2.0 * (gradPhi * (density * phi));
        const double rhoS = phi.dot(rotatedDensity * phi);
        const Eigen::Vector3d gradS = 2.0 * (gradPhi * (rotatedDensity * phi));
        const double rho1 = phi.dot(firstDensity * phi);
        const Eigen::Vector3d grad1 = 2.0 * (gradPhi * (firstDensity * phi));

        const double densityExcess = std::abs(rhoS - rho0) - radii.a;
        const double gradientExcess = (gradS - grad0).norm() - radii.b;
        const double secondDensityExcess = std::abs(rhoS - rho0 - s * rho1) - radii.y2Rho;
        const double secondGradientExcess = (gradS - grad0 - s * grad1).norm() - radii.y2Grad;
        worstDensityExcess = std::max(worstDensityExcess, densityExcess);
        worstGradientExcess = std::max(worstGradientExcess, gradientExcess);
        worstSecondDensityExcess = std::max(worstSecondDensityExcess, secondDensityExcess);
        worstSecondGradientExcess = std::max(worstSecondGradientExcess, secondGradientExcess);
    }

    const double tolerance = 128.0 * std::numeric_limits<double>::epsilon();
    EXPECT_LE(worstDensityExcess, tolerance);
    EXPECT_LE(worstGradientExcess, tolerance);
    EXPECT_LE(worstSecondDensityExcess, tolerance);
    EXPECT_LE(worstSecondGradientExcess, tolerance);
}

} // namespace
