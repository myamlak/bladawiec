#include "qcx/properties/f1_certificate.hpp"

#include "internal/f1_enclosures.hpp"
#include "internal/f1_forward_error.hpp"
#include "internal/f1_hessian_build_error.hpp"
#include "internal/f1_sha256.hpp"
#include "internal/f1_xc_interval.hpp"
#include "internal/reference_validation.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/linalg/dense_ops.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/curvature_certificate.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <excgrid/grid.hpp>
#include <excgrid/kernel.hpp>
#include <excgrid/xc_remainder.hpp>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qcx::properties {

namespace {

constexpr double kSqrtTwo = 1.4142135623730950488016887242096980785696718753769;
constexpr double kDensityConsistencyTolerance = 1e-8;
constexpr double kOrbitalOrthonormalityTolerance = 1e-6;
constexpr double kMatrixSymmetryTolerance = 1e-10;
constexpr double kOccupiedGramFloor = 1e-10;

std::string FormatNumber(double value) {
    std::ostringstream stream;
    stream.precision(6);
    stream << value;
    return stream.str();
}

double FiniteOrInfinity(double value) noexcept {
    return std::isfinite(value) ? value : std::numeric_limits<double>::infinity();
}

// Outward Frobenius norm of a represented matrix: every square and addition
// is rounded upward and non-finite entries fail the bound closed.
double MatrixFrobeniusUp(const Eigen::MatrixXd& matrix) {
    double sumSquares = 0.0;

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            const double magnitude = std::abs(matrix(row, col));
            sumSquares = internal::HessianBuildAddUp(
                sumSquares, internal::HessianBuildMulUp(magnitude, magnitude));
        }
    }

    return internal::HessianBuildSqrtUp(sumSquares);
}

// Outward Euclidean norm of a represented vector.
double VectorNormUp(const Eigen::VectorXd& vector) {
    double sumSquares = 0.0;

    for (Eigen::Index index = 0; index < vector.size(); ++index)
    {
        const double magnitude = std::abs(vector(index));
        sumSquares = internal::HessianBuildAddUp(sumSquares,
                                                 internal::HessianBuildMulUp(magnitude, magnitude));
    }

    return internal::HessianBuildSqrtUp(sumSquares);
}

// Outward Gershgorin upper bound on the largest eigenvalue of a symmetric
// matrix: the maximum absolute row sum.
double SymmetricSpectralUpper(const Eigen::MatrixXd& matrix) {
    if (matrix.rows() != matrix.cols() || matrix.rows() < 0)
    {
        return std::numeric_limits<double>::infinity();
    }

    double maximum = 0.0;

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        double sum = 0.0;

        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            const double magnitude = std::abs(matrix(row, col));
            sum = internal::HessianBuildAddUp(sum, magnitude);
        }

        if (!std::isfinite(sum))
        {
            return std::numeric_limits<double>::infinity();
        }

        maximum = std::max(maximum, sum);
    }

    return maximum;
}

struct F1Midpoint {
    std::size_t n = 0;
    std::size_t o = 0;
    std::size_t v = 0;
    Eigen::MatrixXd inverseSquareRoot;
    Eigen::MatrixXd occupiedBasis;
    Eigen::MatrixXd virtualBasis;
    Eigen::MatrixXd fullBasisOrth;
    Eigen::MatrixXd fullBasisAo;
    Eigen::MatrixXd occupiedAo;
    Eigen::MatrixXd densityOrth;
    Eigen::MatrixXd spinSummedDensityAo;
    Eigen::MatrixXd coreOrth;
    Eigen::MatrixXd superCoulomb;
    Eigen::MatrixXd superExchange;
    Eigen::MatrixXd fockOrth;
    Eigen::MatrixXd fockOcc;
    Eigen::MatrixXd fockVir;
    Eigen::MatrixXd orbitalGradient;
    double exchangeFraction = 1.0;
    double gradientNorm = 0.0;
    double gammaJkUpper = 0.0;
    double lambdaMaxCoulomb = 0.0;
    double lambdaMaxExchange = 0.0;
    double nuclearRepulsion = 0.0;
    double eriFrobenius = 0.0;
    double eriAoFrobenius = 0.0;
    double hcoreFrobenius = 0.0;
    double overlapTransformDefect = 0.0;
    double basisOrthonormalityDefect = 0.0;
    std::unique_ptr<qcx::grid::XcGridEngine> engine;
    bool hasXc = false;
    F1InputEnclosureLedger inputLedger;
    std::string eriStreamDigest;
    std::string aoStreamDigest;
    internal::CertifiedOrbitalFrame frame;
    std::vector<double> eriOrthError;
    internal::MatrixError coreOrthError;
    internal::MatrixError coulombSuperError;
    internal::MatrixError exchangeSuperError;
    internal::MatrixError hfFockError;
    Eigen::MatrixXd hfFockOrth;
    double hfEriTransformUpper = 0.0;
    double hfCoreTransformUpper = 0.0;
    double hfFockContractionUpper = 0.0;
    double hfMoBlockUpper = 0.0;
    double hfHessianActionUpper = 0.0;
    double hfOrbitalGradientErrorUpper = 0.0;
    std::size_t gridPoints = 0;
};

// Canonical logical content streams for the F1 certificate digests. Doubles
// are encoded by their exact binary64 bit patterns in stream order (signed
// zero preserved); non-finite entries fail the digest and are refused.

constexpr std::string_view kF1StreamVersion = "qcx-f1-stream-v1";

std::string DigestMatrix(const Eigen::MatrixXd& matrix) {
    internal::F1Sha256 digest;
    digest.Header(kF1StreamVersion, "matrix");

    if (!digest.Matrix(matrix))
    {
        return {};
    }

    return digest.PrefixedHex();
}

std::string DigestGeometry(const qcx::molecule::Molecule& molecule) {
    internal::F1Sha256 digest;
    digest.Header(kF1StreamVersion, "geometry");
    digest.U64(static_cast<std::uint64_t>(molecule.AtomCount()));
    digest.Int(molecule.Charge());
    digest.Int(molecule.Multiplicity());
    const auto& coordinates = molecule.CoordinatesBohr();

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        const auto& entry = molecule.Atoms()[atom];
        digest.Int(entry.atomicNumber);
        digest.String(entry.symbol);

        if (!digest.Double(entry.isotopicMass))
        {
            return {};
        }

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if (!digest.Double(coordinates(atom, axis)))
            {
                return {};
            }
        }
    }

    return digest.PrefixedHex();
}

std::string DigestBasis(const qcx::basisset::BasisSet& basisSet) {
    internal::F1Sha256 digest;
    digest.Header(kF1StreamVersion, "basis");
    digest.U64(static_cast<std::uint64_t>(basisSet.Elements().size()));

    for (const auto& element : basisSet.Elements())
    {
        digest.Int(element.atomicNumber);
        digest.String(element.symbol);
        digest.U64(static_cast<std::uint64_t>(element.shells.size()));

        for (const auto& shell : element.shells)
        {
            digest.Int(shell.angularMomentum);
            digest.Bool(shell.isSpherical);
            digest.U64(static_cast<std::uint64_t>(shell.exponents.size()));

            for (const double exponent : shell.exponents)
            {
                if (!digest.Double(exponent))
                {
                    return {};
                }
            }

            digest.U64(static_cast<std::uint64_t>(shell.coefficients.size()));

            for (const auto& contraction : shell.coefficients)
            {
                digest.U64(static_cast<std::uint64_t>(contraction.size()));

                for (const double coefficient : contraction)
                {
                    if (!digest.Double(coefficient))
                    {
                        return {};
                    }
                }
            }
        }
    }

    digest.U64(static_cast<std::uint64_t>(basisSet.Ecps().size()));

    for (const auto& ecp : basisSet.Ecps())
    {
        digest.Int(ecp.atomicNumber);
        digest.Int(ecp.coreElectronCount);
        digest.U64(static_cast<std::uint64_t>(ecp.channels.size()));

        for (const auto& channel : ecp.channels)
        {
            digest.Int(channel.angularMomentum);
            digest.U64(static_cast<std::uint64_t>(channel.terms.size()));

            for (const auto& term : channel.terms)
            {
                digest.Int(term.power);

                if (!digest.Double(term.exponent) || !digest.Double(term.coefficient))
                {
                    return {};
                }
            }
        }
    }

    return digest.PrefixedHex();
}

bool DigestGridSettings(internal::F1Sha256& digest, const qcx::grid::XcGridSettings& settings) {
    digest.U64(static_cast<std::uint64_t>(settings.radialPoints));
    digest.U64(static_cast<std::uint64_t>(settings.angularPoints));
    digest.U64(static_cast<std::uint64_t>(settings.radialExponent));
    digest.U64(static_cast<std::uint64_t>(settings.blockTarget));
    return digest.Double(settings.alpha) && digest.Double(settings.trimWeight);
}

std::string DigestGrid(const F1Midpoint& midpoint,
                       const qcx::properties::F1CertificateOptions& options) {
    internal::F1Sha256 digest;
    digest.Header(kF1StreamVersion, "grid");
    digest.String(options.functional);

    if (!DigestGridSettings(digest, options.grid) || !digest.Double(options.xcScreeningTolerance))
    {
        return {};
    }

    digest.U64(static_cast<std::uint64_t>(options.xcBatch.pointBatch));

    if (midpoint.engine != nullptr)
    {
        const auto& blocks = midpoint.engine->Grid().Blocks();
        digest.U64(static_cast<std::uint64_t>(blocks.size()));

        for (const auto& block : blocks)
        {
            digest.U64(static_cast<std::uint64_t>(block.pointCount));

            for (std::size_t point = 0; point < block.pointCount; ++point)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    if (!digest.Double(block.points[point][axis]))
                    {
                        return {};
                    }
                }

                if (!digest.Double(block.weights[point]))
                {
                    return {};
                }
            }
        }
    } else
    {
        digest.U64(0);
    }

    return digest.PrefixedHex();
}

std::string DigestBuilder(const qcx::properties::F1CertificateOptions& options) {
    internal::F1Sha256 digest;
    digest.Header(kF1StreamVersion, "builder");
    digest.String(options.functional);
    digest.Int(static_cast<int>(options.scope));
    digest.Int(static_cast<int>(
        options.referenceModel.has_value() ? static_cast<int>(*options.referenceModel) : -1));
    digest.Int(static_cast<int>(options.provenance.builder));
    digest.Int(static_cast<int>(options.provenance.iterationPrecision));
    digest.String(options.provenance.basisName);
    digest.String(options.provenance.assemblyBounds.provenance);
    digest.Bool(options.provenance.assemblyBounds.certified);

    if (!digest.Double(options.provenance.assemblyBounds.jkFockFrobeniusUpper) ||
        !digest.Double(options.provenance.assemblyBounds.xcFockFrobeniusUpper) ||
        !digest.Double(options.provenance.assemblyBounds.jkEnergyUpper) ||
        !digest.Double(options.provenance.assemblyBounds.xcEnergyUpper))
    {
        return {};
    }

    digest.String(options.provenance.inputDigest);
    digest.String(options.provenance.qcxRevision);
    digest.String(options.provenance.excgridRevision);
    digest.String(options.provenance.boysRevision);
    digest.String(options.provenance.compilerAndVersion);
    digest.String(options.provenance.libmAndVersion);
    digest.String(options.provenance.floatingPointMode);
    digest.String(options.provenance.integralFamilyAndScreen);
    digest.String(options.provenance.xcMathBackend);

    if (!DigestGridSettings(digest, options.grid) || !digest.Double(options.xcScreeningTolerance) ||
        !digest.Double(options.curvatureMargin) || !digest.Double(options.lowestModeTolerance) ||
        !digest.Double(options.stationarityTolerance))
    {
        return {};
    }

    digest.U64(static_cast<std::uint64_t>(options.xcBatch.pointBatch));
    digest.U64(static_cast<std::uint64_t>(options.rotationDimensionCeiling));
    digest.U64(static_cast<std::uint64_t>(options.denseEriByteCap));
    digest.U64(static_cast<std::uint64_t>(options.lowestModeMaxIterations));
    digest.Bool(options.allowConditionalDavidson);
    digest.Bool(options.requireProductionMargin);
    return digest.PrefixedHex();
}

[[nodiscard]] bool IsValidAssemblyBounds(const F1AssemblyErrorBounds& bounds) noexcept {
    return bounds.certified && std::isfinite(bounds.jkFockFrobeniusUpper) &&
           bounds.jkFockFrobeniusUpper >= 0.0 && std::isfinite(bounds.xcFockFrobeniusUpper) &&
           bounds.xcFockFrobeniusUpper >= 0.0 && std::isfinite(bounds.jkEnergyUpper) &&
           bounds.jkEnergyUpper >= 0.0 && std::isfinite(bounds.xcEnergyUpper) &&
           bounds.xcEnergyUpper >= 0.0;
}

// The orthonormalising basis change of the overlap matrix: X = S^(-1/2) and
// its inverse S^(1/2), from the symmetric eigendecomposition of S.
struct OverlapTransform {
    Eigen::MatrixXd inverseSquareRoot; ///< X = S^(-1/2): AO orbital -> orthonormal basis.
    Eigen::MatrixXd squareRoot; ///< S^(1/2): orthonormal basis -> AO orbital.
};

qcx::Result<OverlapTransform> BuildOverlapTransform(const Eigen::MatrixXd& overlap) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(overlap);

    if (solver.info() != Eigen::Success)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: the overlap matrix could not be diagonalised"});
    }

    const Eigen::VectorXd& eigenvalues = solver.eigenvalues();
    const double largest = eigenvalues.maxCoeff();
    const double smallest = eigenvalues.minCoeff();

    if (largest <= 0.0 || smallest <= kOccupiedGramFloor * largest)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the overlap matrix is linearly dependent (smallest eigenvalue " +
                FormatNumber(smallest) + ", largest " + FormatNumber(largest) + ")"));
    }

    const Eigen::VectorXd inverseRoots = eigenvalues.cwiseInverse().cwiseSqrt();
    const Eigen::VectorXd roots = eigenvalues.cwiseSqrt();
    const Eigen::MatrixXd& vectors = solver.eigenvectors();
    OverlapTransform transform;
    transform.inverseSquareRoot = vectors * inverseRoots.asDiagonal() * vectors.transpose();
    transform.squareRoot = vectors * roots.asDiagonal() * vectors.transpose();
    return transform;
}

// Row-major flattening and reshaping of a general matrix.
Eigen::VectorXd Vectorise(const Eigen::MatrixXd& matrix) {
    const Eigen::Index rows = matrix.rows();
    const Eigen::Index cols = matrix.cols();
    Eigen::VectorXd vector(rows * cols);

    for (Eigen::Index row = 0; row < rows; ++row)
    {
        for (Eigen::Index column = 0; column < cols; ++column)
        {
            vector(row * cols + column) = matrix(row, column);
        }
    }

    return vector;
}

Eigen::MatrixXd Unvectorise(const Eigen::VectorXd& vector, std::size_t n) {
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                vector(static_cast<Eigen::Index>(row * n + column));
        }
    }

    return matrix;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
void UnpackRotationIndex(std::size_t index,
                         std::size_t virtualCount,
                         // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                         std::size_t& occupied,
                         std::size_t& virtualOrbital) {
    occupied = index / virtualCount;
    virtualOrbital = index % virtualCount;
}

// Transforms the dense AO repulsion tensor into the orthonormal basis:
// out(i,j,k,l) = sum X(p,i) X(q,j) X(r,k) X(s,l) eri(p,q,r,s). Four
// half-transforms through dense matrix products, one per AO index.
qcx::Result<qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>> TransformEriToOrthonormal(
    const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri,
    const Eigen::MatrixXd& transform,
    double& inputFrobenius,
    const internal::MatrixError& transformError,
    std::vector<double>& outputError,
    double& transformUpper) {
    const std::size_t n = static_cast<std::size_t>(transform.rows());
    const Eigen::Index n3 = static_cast<Eigen::Index>(n * n * n);
    const Eigen::MatrixXd transpose = transform.transpose();

    if (!internal::MatrixErrorValid(transformError) ||
        transformError.component.rows() != static_cast<Eigen::Index>(n) ||
        transformError.component.cols() != static_cast<Eigen::Index>(n))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the ERI transform operand error matrix is invalid"));
    }

    internal::MatrixError transposeError =
        internal::ZeroError(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    transposeError.component = transformError.component.transpose();

    // Step 1: out1(i, q, r, s) = sum_p X(p, i) eri(p, q, r, s).
    Eigen::MatrixXd packed(static_cast<Eigen::Index>(n), n3);

    double frobeniusSquaresUpper = 0.0;

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    const double value = eri(p, q, r, s);
                    const double magnitude = std::abs(value);
                    frobeniusSquaresUpper = internal::HessianBuildAddUp(
                        frobeniusSquaresUpper, internal::HessianBuildMulUp(magnitude, magnitude));
                    packed(static_cast<Eigen::Index>(p),
                           static_cast<Eigen::Index>((q * n + r) * n + s)) = value;
                }
            }
        }
    }

    inputFrobenius = internal::HessianBuildSqrtUp(frobeniusSquaresUpper);

    auto t1 = qcx::linalg::DenseMultiply(transpose, packed);

    if (!t1.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: orthonormal ERI transform failed: " + t1.error().message});
    }

    internal::MatrixError t1Error =
        internal::ProductError(transpose,
                               transposeError,
                               packed,
                               internal::ZeroError(static_cast<Eigen::Index>(n), n3),
                               n);

    if (!internal::MatrixErrorValid(t1Error))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the first ERI half-transform error matrix is invalid"));
    }

    // Step 2: out2(i, j, r, s) = sum_q X(q, j) out1(i, q, r, s).
    Eigen::MatrixXd fromFirst(static_cast<Eigen::Index>(n), n3);

    for (std::size_t q = 0; q < n; ++q)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    fromFirst(static_cast<Eigen::Index>(q),
                              static_cast<Eigen::Index>((i * n + r) * n + s)) =
                        (*t1)(static_cast<Eigen::Index>(i),
                              static_cast<Eigen::Index>((q * n + r) * n + s));
                }
            }
        }
    }

    internal::MatrixError fromFirstError = internal::ZeroError(static_cast<Eigen::Index>(n), n3);

    for (std::size_t q = 0; q < n; ++q)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    fromFirstError.component(static_cast<Eigen::Index>(q),
                                             static_cast<Eigen::Index>((i * n + r) * n + s)) =
                        t1Error.component(static_cast<Eigen::Index>(i),
                                          static_cast<Eigen::Index>((q * n + r) * n + s));
                }
            }
        }
    }

    auto t2 = qcx::linalg::DenseMultiply(transpose, fromFirst);

    if (!t2.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: orthonormal ERI transform failed: " + t2.error().message});
    }

    internal::MatrixError t2Error =
        internal::ProductError(transpose, transposeError, fromFirst, fromFirstError, n);

    if (!internal::MatrixErrorValid(t2Error))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the second ERI half-transform error matrix is invalid"));
    }

    // Step 3: out3(i, j, k, s) = sum_r X(r, k) out2(i, j, r, s).
    Eigen::MatrixXd fromSecond(static_cast<Eigen::Index>(n), n3);

    for (std::size_t r = 0; r < n; ++r)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    fromSecond(static_cast<Eigen::Index>(r),
                               static_cast<Eigen::Index>((i * n + j) * n + s)) =
                        (*t2)(static_cast<Eigen::Index>(j),
                              static_cast<Eigen::Index>((i * n + r) * n + s));
                }
            }
        }
    }

    internal::MatrixError fromSecondError = internal::ZeroError(static_cast<Eigen::Index>(n), n3);

    for (std::size_t r = 0; r < n; ++r)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    fromSecondError.component(static_cast<Eigen::Index>(r),
                                              static_cast<Eigen::Index>((i * n + j) * n + s)) =
                        t2Error.component(static_cast<Eigen::Index>(j),
                                          static_cast<Eigen::Index>((i * n + r) * n + s));
                }
            }
        }
    }

    auto t3 = qcx::linalg::DenseMultiply(transpose, fromSecond);

    if (!t3.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: orthonormal ERI transform failed: " + t3.error().message});
    }

    internal::MatrixError t3Error =
        internal::ProductError(transpose, transposeError, fromSecond, fromSecondError, n);

    if (!internal::MatrixErrorValid(t3Error))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the third ERI half-transform error matrix is invalid"));
    }

    // Step 4: out(i, j, k, l) = sum_s X(s, l) out3(i, j, k, s).
    Eigen::MatrixXd fromThird(static_cast<Eigen::Index>(n), n3);

    for (std::size_t s = 0; s < n; ++s)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t k = 0; k < n; ++k)
                {
                    fromThird(static_cast<Eigen::Index>(s),
                              static_cast<Eigen::Index>((i * n + j) * n + k)) =
                        (*t3)(static_cast<Eigen::Index>(k),
                              static_cast<Eigen::Index>((i * n + j) * n + s));
                }
            }
        }
    }

    internal::MatrixError fromThirdError = internal::ZeroError(static_cast<Eigen::Index>(n), n3);

    for (std::size_t s = 0; s < n; ++s)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t k = 0; k < n; ++k)
                {
                    fromThirdError.component(static_cast<Eigen::Index>(s),
                                             static_cast<Eigen::Index>((i * n + j) * n + k)) =
                        t3Error.component(static_cast<Eigen::Index>(k),
                                          static_cast<Eigen::Index>((i * n + j) * n + s));
                }
            }
        }
    }

    auto t4 = qcx::linalg::DenseMultiply(transpose, fromThird);

    if (!t4.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: orthonormal ERI transform failed: " + t4.error().message});
    }

    internal::MatrixError t4Error =
        internal::ProductError(transpose, transposeError, fromThird, fromThirdError, n);

    if (!internal::MatrixErrorValid(t4Error))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the fourth ERI half-transform error matrix is invalid"));
    }

    auto result = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>::Create({n, n, n, n});

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t l = 0; l < n; ++l)
                {
                    (*result)(i, j, k, l) = (*t4)(static_cast<Eigen::Index>(l),
                                                  static_cast<Eigen::Index>((i * n + j) * n + k));
                }
            }
        }
    }

    outputError.assign(static_cast<std::size_t>(n) * n * n * n, 0.0);

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t l = 0; l < n; ++l)
                {
                    outputError[((i * n + j) * n + k) * n + l] =
                        t4Error.component(static_cast<Eigen::Index>(l),
                                          static_cast<Eigen::Index>((i * n + j) * n + k));
                }
            }
        }
    }

    transformUpper = internal::SpectralUpperFromFrobenius(t4Error);

    if (!std::isfinite(transformUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the ERI half-transform error norm is non-finite"));
    }

    result->MarkHostDirty();
    return std::move(*result);
}

// The Coulomb and exchange supermatrices in the orthonormal basis:
//   coulomb((mu nu), (l s)) = eri(mu, nu, l, s),
//   exchange((mu nu), (l s)) = eri(mu, l, s, nu).
// The Frobenius norm of either matrix equals the Frobenius norm of eriOrth
// because exchange is a permutation of the tensor's entries.
struct JkSupermatrices {
    Eigen::MatrixXd coulomb;
    Eigen::MatrixXd exchange;
    double eriFrobenius = 0.0;
};

JkSupermatrices BuildJkSupermatrices(
    const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri, std::size_t n) {
    const Eigen::Index eigenN2 = static_cast<Eigen::Index>(n * n);
    Eigen::MatrixXd coulomb = Eigen::MatrixXd::Zero(eigenN2, eigenN2);
    Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(eigenN2, eigenN2);
    double frobeniusSquaresUpper = 0.0;

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            const Eigen::Index row = static_cast<Eigen::Index>(mu * n + nu);

            for (std::size_t l = 0; l < n; ++l)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    const Eigen::Index col = static_cast<Eigen::Index>(l * n + s);
                    const double value = eri(mu, nu, l, s);
                    const double magnitude = std::abs(value);
                    frobeniusSquaresUpper = internal::HessianBuildAddUp(
                        frobeniusSquaresUpper, internal::HessianBuildMulUp(magnitude, magnitude));
                    coulomb(row, col) = value;
                    exchange(row, col) = eri(mu, l, s, nu);
                }
            }
        }
    }

    return {std::move(coulomb),
            std::move(exchange),
            internal::HessianBuildSqrtUp(frobeniusSquaresUpper)};
}

struct F1OrbitalHessian {
    Eigen::MatrixXd symmetricHessian;
    Eigen::VectorXd gradientVector;
    double gradientNorm = 0.0;
    double gammaJkUpper = 0.0;
    double hessianBuildErrorUpper = 0.0;
    double xcPotentialErrorUpper = 0.0;
    bool xcPotentialErrorAvailable = false;
    std::string hessianBuildMissingTerm;
    F1HessianBuildEnvelope envelope;
};

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<void> ValidateF1Inputs(const qcx::molecule::Molecule& molecule,
                                   const qcx::basisset::BasisSet& basisSet,
                                   const qcx::scf::ScfGradientReference& reference,
                                   const Eigen::MatrixXd& overlap,
                                   const Eigen::MatrixXd& coreHamiltonian) {
    if (!internal::IsClosedShellMolecule(molecule))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OpenShellUnserved,
                        "F1 certificate: the first slice supports closed-shell RHF and RKS only"));
    }

    if (reference.iterations <= 0 || !std::isfinite(reference.totalEnergy) ||
        !std::isfinite(reference.electronicEnergy) ||
        !std::isfinite(reference.achievedEnergyDelta) ||
        !std::isfinite(reference.achievedRmsDensityChange))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceNotConverged,
            "F1 certificate: the reference must be a converged SCF result with finite energies"));
    }

    const std::size_t n = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(n);

    if (n < 2 || reference.coefficients.rows() != basis || reference.coefficients.cols() != basis ||
        reference.density.rows() != basis || reference.density.cols() != basis ||
        reference.orbitalEnergies.size() != basis)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: the reference matrices are not n x n with n >= 2"));
    }

    if (reference.numOccupied == 0 || reference.numVirtual == 0 ||
        reference.numOccupied + reference.numVirtual != n)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the occupied/virtual partition does not sum to the orbital number"));
    }

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());

    if (electrons != 2 * reference.numOccupied)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the molecule's electron count does not equal twice the filled "
            "orbital number"));
    }

    auto pairList = qcx::integrals::BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: flattening the basis over the molecule failed: " +
                            pairList.error().message));
    }

    if (pairList->functionCount != n)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the basis spans " + std::to_string(pairList->functionCount) +
                " functions but the reference states " + std::to_string(n)));
    }

    if (overlap.rows() != basis || overlap.cols() != basis || coreHamiltonian.rows() != basis ||
        coreHamiltonian.cols() != basis)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: the overlap and core Hamiltonian must be n x n"));
    }

    if (!overlap.allFinite() || !coreHamiltonian.allFinite() ||
        !reference.coefficients.allFinite() || !reference.density.allFinite() ||
        !reference.orbitalEnergies.allFinite())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: the reference matrices must be finite"));
    }

    const auto symmetricEnough = [](const Eigen::MatrixXd& matrix) {
        return (matrix - matrix.transpose()).norm() <=
               kMatrixSymmetryTolerance * std::max(1.0, matrix.norm());
    };

    if (!symmetricEnough(overlap) || !symmetricEnough(coreHamiltonian) ||
        !symmetricEnough(reference.density))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the overlap, core Hamiltonian and density must equal their "
            "transposes"));
    }

    const Eigen::Index occupied = static_cast<Eigen::Index>(reference.numOccupied);
    const Eigen::MatrixXd occupiedCoefficients = reference.coefficients.leftCols(occupied);
    const double densityResidual =
        (2.0 * occupiedCoefficients * occupiedCoefficients.transpose() - reference.density).norm();

    if (densityResidual > kDensityConsistencyTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the density does not equal twice the filled-orbital outer product "
            "(residual " +
                FormatNumber(densityResidual) + ")"));
    }

    const double orthonormalityResidual =
        (reference.coefficients.transpose() * overlap * reference.coefficients -
         Eigen::MatrixXd::Identity(basis, basis))
            .norm();

    if (orthonormalityResidual > kOrbitalOrthonormalityTolerance)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: the orbitals are not overlap-orthonormal (residual " +
                            FormatNumber(orthonormalityResidual) + ")"));
    }

    // The occupied Gram matrix must be full rank in the overlap metric.
    const Eigen::MatrixXd gram = occupiedCoefficients.transpose() * overlap * occupiedCoefficients;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> gramSolver(gram);

    if (gramSolver.info() != Eigen::Success)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: the occupied Gram matrix could not be diagonalised"});
    }

    const double gramMin = gramSolver.eigenvalues().minCoeff();
    const double gramMax = gramSolver.eigenvalues().maxCoeff();

    if (gramMin <= kOccupiedGramFloor * std::max(1.0, gramMax))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the occupied orbitals are linearly dependent in the overlap metric"));
    }

    return {};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<F1Midpoint> BuildF1Midpoint(const qcx::molecule::Molecule& molecule,
                                        const qcx::basisset::BasisSet& basisSet,
                                        const qcx::scf::ScfGradientReference& reference,
                                        const Eigen::MatrixXd& overlap,
                                        const Eigen::MatrixXd& coreHamiltonian,
                                        const qcx::properties::F1CertificateOptions& options) {
    const std::size_t n = reference.numBasisFunctions;
    const std::size_t o = reference.numOccupied;
    const std::size_t v = reference.numVirtual;
    const Eigen::Index basis = static_cast<Eigen::Index>(n);

    F1Midpoint midpoint;
    midpoint.n = n;
    midpoint.o = o;
    midpoint.v = v;

    auto transform = BuildOverlapTransform(overlap);

    if (!transform.has_value())
    {
        return std::unexpected(transform.error());
    }

    const Eigen::MatrixXd zeroOverlapRadius = Eigen::MatrixXd::Zero(basis, basis);
    auto xCertificate = internal::CertifyInverseSquareRoot(
        overlap, zeroOverlapRadius, transform->inverseSquareRoot);

    if (!xCertificate.has_value())
    {
        return std::unexpected(xCertificate.error());
    }

    midpoint.inverseSquareRoot = xCertificate->inverseSquareRoot;
    midpoint.inputLedger.lambdaMinSLower = xCertificate->overlap.lambdaMinLower;
    midpoint.inputLedger.epsilonXUpper = xCertificate->epsilonXUpper;

    auto seedEnclosure =
        internal::EncloseOrthonormalSeed(*xCertificate, overlap, reference.coefficients);

    if (!seedEnclosure.has_value())
    {
        return std::unexpected(seedEnclosure.error());
    }

    auto certifiedFrame = internal::ReorthonormaliseFrame(*xCertificate,
                                                          seedEnclosure->midpoint,
                                                          overlap,
                                                          zeroOverlapRadius,
                                                          o,
                                                          &seedEnclosure->radius);

    if (!certifiedFrame.has_value())
    {
        return std::unexpected(certifiedFrame.error());
    }

    midpoint.frame = *certifiedFrame;
    midpoint.frame.densityProjectorDifferenceUpper =
        internal::DensityProjectorDifferenceUpper(midpoint.frame, reference.density);

    if (!std::isfinite(midpoint.frame.densityProjectorDifferenceUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 certificate: the density-projector difference bound is non-finite"));
    }

    midpoint.fullBasisOrth = certifiedFrame->orthonormalBasis;
    midpoint.occupiedBasis = midpoint.fullBasisOrth.leftCols(static_cast<Eigen::Index>(o));
    midpoint.virtualBasis = midpoint.fullBasisOrth.rightCols(static_cast<Eigen::Index>(v));

    const Eigen::MatrixXd& x = midpoint.inverseSquareRoot;
    midpoint.fullBasisAo = certifiedFrame->coefficientsAo;
    midpoint.occupiedAo = midpoint.fullBasisAo.leftCols(static_cast<Eigen::Index>(o));
    midpoint.densityOrth = 2.0 * midpoint.occupiedBasis * midpoint.occupiedBasis.transpose();
    midpoint.spinSummedDensityAo = 2.0 * midpoint.occupiedAo * midpoint.occupiedAo.transpose();

    midpoint.inputLedger.occupiedFrameErrorUpper =
        std::max({certifiedFrame->frameCorrectionUpper,
                  certifiedFrame->orthonormalGramResidualUpper,
                  certifiedFrame->orthonormalityResidualUpper});
    midpoint.inputLedger.projectorErrorUpper = certifiedFrame->occupiedProjectorResidualUpper;

    auto occupiedGap = internal::CertifyOccupiedGapLower(reference.orbitalEnergies, o);

    if (!occupiedGap.has_value())
    {
        return std::unexpected(occupiedGap.error());
    }

    const Eigen::MatrixXd overlapDefect = x * overlap * x - Eigen::MatrixXd::Identity(basis, basis);
    midpoint.overlapTransformDefect = overlapDefect.norm();
    const Eigen::MatrixXd fullDefect = midpoint.fullBasisOrth.transpose() * midpoint.fullBasisOrth -
                                       Eigen::MatrixXd::Identity(basis, basis);
    const Eigen::MatrixXd occupiedDefect =
        midpoint.occupiedBasis.transpose() * midpoint.occupiedBasis -
        Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(o), static_cast<Eigen::Index>(o));
    midpoint.basisOrthonormalityDefect = std::max(fullDefect.norm(), occupiedDefect.norm());

    // The exact, un-screened double-precision two-electron integrals in the
    // orthonormal basis. The dense route's byte cap is checked before the
    // engine so an oversize basis is refused by name, not by an allocation
    // failure deep in the build.
    auto pairList = qcx::integrals::BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: flattening the basis over the molecule failed: " +
                            pairList.error().message));
    }

    if (pairList->functionCount != n)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceMismatch,
            "F1 certificate: the basis spans " + std::to_string(pairList->functionCount) +
                " functions but the reference states " + std::to_string(n)));
    }

    const std::size_t denseEstimate =
        qcx::integrals::DenseEriTensorEstimateBytes(n, pairList->pairs.size());

    if (denseEstimate > options.denseEriByteCap)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1DenseEriLimit,
            "F1 certificate: the exact double-precision ERI tensor needs an estimated " +
                std::to_string(denseEstimate) + " bytes, above the cap " +
                std::to_string(options.denseEriByteCap) +
                " bytes; the direct-builder or matrix-free F1 route is not implemented"));
    }

    qcx::integrals::EriDenseOptions denseOptions;
    denseOptions.screen = false;
    denseOptions.maxTensorBytes = options.denseEriByteCap;
    auto eriAo = qcx::integrals::BuildEriTensorGeneral(molecule, basisSet, denseOptions);

    if (!eriAo.has_value())
    {
        return std::unexpected(qcx::WithContext(eriAo.error(), "F1 certificate: "));
    }

    if (eriAo->Shape()[0] != n)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1ReferenceMismatch,
                        "F1 certificate: the basis has " + std::to_string(eriAo->Shape()[0]) +
                            " functions but the reference states " + std::to_string(n)));
    }

    internal::F1Sha256 eriDigest;
    eriDigest.Header(kF1StreamVersion, "eri_quartet_stream");
    eriDigest.String("represented_fp64_inputs_v1");
    eriDigest.U64(static_cast<std::uint64_t>(n));

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    if (!eriDigest.Double((*eriAo)(p, q, r, s)))
                    {
                        return std::unexpected(qcx::Refuse(
                            refusal::kF1InputDigestMissing,
                            "F1 certificate: a represented ERI stream value is non-finite"));
                    }
                }
            }
        }
    }

    midpoint.eriStreamDigest = eriDigest.PrefixedHex();

    double eriAoFrobenius = 0.0;
    internal::MatrixError xError = internal::ZeroError(basis, basis);
    xError.component.setConstant(xCertificate->epsilonXUpper);
    std::vector<double> eriOrthError;
    double hfEriTransformUpper = 0.0;
    auto eriOrth = TransformEriToOrthonormal(
        *eriAo, x, eriAoFrobenius, xError, eriOrthError, hfEriTransformUpper);

    if (!eriOrth.has_value())
    {
        return std::unexpected(eriOrth.error());
    }

    midpoint.eriAoFrobenius = eriAoFrobenius;
    midpoint.eriOrthError = std::move(eriOrthError);
    midpoint.hfEriTransformUpper = hfEriTransformUpper;

    midpoint.hcoreFrobenius = MatrixFrobeniusUp(coreHamiltonian);
    const Eigen::MatrixXd hx = x * coreHamiltonian;
    midpoint.coreOrth = hx * x;
    auto hxError =
        internal::ProductError(x, xError, coreHamiltonian, internal::ZeroError(basis, basis), n);

    if (!internal::MatrixErrorValid(hxError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the core-Hamiltonian first-transform error is invalid"));
    }

    auto coreError = internal::ProductError(hx, hxError, x, xError, n);

    if (!internal::MatrixErrorValid(coreError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the core-Hamiltonian transform error is invalid"));
    }

    midpoint.coreOrthError = std::move(coreError);
    midpoint.hfCoreTransformUpper = internal::SpectralUpperFromFrobenius(midpoint.coreOrthError);
    midpoint.inputLedger.oneElectronErrorNorm = midpoint.hfCoreTransformUpper;
    const JkSupermatrices super = BuildJkSupermatrices(*eriOrth, n);
    midpoint.eriFrobenius = super.eriFrobenius;
    midpoint.superCoulomb = super.coulomb;
    midpoint.superExchange = super.exchange;

    const Eigen::Index n2 = static_cast<Eigen::Index>(n * n);
    internal::MatrixError superCoulombError = internal::ZeroError(n2, n2);
    internal::MatrixError superExchangeError = internal::ZeroError(n2, n2);

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            const Eigen::Index row = static_cast<Eigen::Index>(mu * n + nu);

            for (std::size_t l = 0; l < n; ++l)
            {
                for (std::size_t sIndex = 0; sIndex < n; ++sIndex)
                {
                    const Eigen::Index col = static_cast<Eigen::Index>(l * n + sIndex);
                    superCoulombError.component(row, col) =
                        midpoint.eriOrthError[((mu * n + nu) * n + l) * n + sIndex];
                    superExchangeError.component(row, col) =
                        midpoint.eriOrthError[((mu * n + l) * n + sIndex) * n + nu];
                }
            }
        }
    }

    midpoint.coulombSuperError = std::move(superCoulombError);
    midpoint.exchangeSuperError = std::move(superExchangeError);

    // The exchange fraction and the XC potential come from the functional's
    // own kernel; "hf" is the no-functional pure Hartree-Fock route.
    if (options.functional != "hf")
    {
        auto engine =
            qcx::grid::XcGridEngine::Create(molecule, basisSet, options.functional, options.grid);

        if (!engine.has_value())
        {
            return std::unexpected(engine.error());
        }

        if (engine->AOCount() != n)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kF1ReferenceMismatch,
                "F1 certificate: the grid engine spans " + std::to_string(engine->AOCount()) +
                    " basis functions but the reference states " + std::to_string(n)));
        }

        midpoint.exchangeFraction = engine->Functional().ExchangeFraction();

        if (!(midpoint.exchangeFraction >= 0.0 && midpoint.exchangeFraction <= 1.0))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kF1ReferenceMismatch,
                "F1 certificate: the functional states an invalid exact-exchange fraction"));
        }

        midpoint.hasXc = true;
        midpoint.engine = std::make_unique<qcx::grid::XcGridEngine>(std::move(*engine));
    } else
    {
        midpoint.exchangeFraction = 1.0;
    }

    const Eigen::VectorXd densityVector = Vectorise(midpoint.densityOrth);
    auto jResult = qcx::linalg::DenseMultiply(midpoint.superCoulomb, densityVector);
    auto kResult = qcx::linalg::DenseMultiply(midpoint.superExchange, densityVector);

    if (!jResult.has_value() || !kResult.has_value())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "F1 certificate: the Fock contraction failed"});
    }

    const Eigen::MatrixXd jValues = Unvectorise(*jResult, n);
    const Eigen::MatrixXd kValues = Unvectorise(*kResult, n);
    midpoint.hfFockOrth = midpoint.coreOrth + jValues - 0.5 * midpoint.exchangeFraction * kValues;
    midpoint.fockOrth = midpoint.hfFockOrth;

    const Eigen::MatrixXd& basisEntryRadius = midpoint.frame.orthonormalBasisEntryRadius;

    if (basisEntryRadius.rows() != basis || basisEntryRadius.cols() != basis)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the orthonormal basis entry radius is invalid"));
    }

    internal::MatrixError occupiedBasisError =
        internal::ZeroError(basis, static_cast<Eigen::Index>(o));

    if (!internal::MatrixErrorValid(occupiedBasisError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the occupied basis error matrix is invalid"));
    }

    occupiedBasisError.component = basisEntryRadius.leftCols(static_cast<Eigen::Index>(o));
    internal::MatrixError occupiedBasisTransposeError =
        internal::ZeroError(static_cast<Eigen::Index>(o), basis);

    if (!internal::MatrixErrorValid(occupiedBasisTransposeError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the occupied basis transpose error matrix is invalid"));
    }

    occupiedBasisTransposeError.component = occupiedBasisError.component.transpose();
    const internal::MatrixError densityRoundingProduct =
        internal::ProductError(midpoint.occupiedBasis,
                               internal::ZeroError(basis, static_cast<Eigen::Index>(o)),
                               midpoint.occupiedBasis.transpose(),
                               internal::ZeroError(static_cast<Eigen::Index>(o), basis),
                               o);
    const internal::MatrixError densityErrorProduct =
        internal::ProductError(midpoint.occupiedBasis,
                               occupiedBasisError,
                               midpoint.occupiedBasis.transpose(),
                               occupiedBasisTransposeError,
                               o);

    if (!internal::MatrixErrorValid(densityErrorProduct))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the density contraction error matrix is invalid"));
    }

    internal::MatrixError densityVectorError = internal::ZeroError(n2, 1);

    for (std::size_t element = 0; element < n * n; ++element)
    {
        const Eigen::Index row = static_cast<Eigen::Index>(element / n);
        const Eigen::Index col = static_cast<Eigen::Index>(element % n);
        densityVectorError.component(static_cast<Eigen::Index>(element), 0) =
            internal::HessianBuildMulUp(2.0, densityErrorProduct.component(row, col));
    }

    auto jError = internal::ProductError(
        midpoint.superCoulomb, midpoint.coulombSuperError, densityVector, densityVectorError, n2);
    auto kError = internal::ProductError(
        midpoint.superExchange, midpoint.exchangeSuperError, densityVector, densityVectorError, n2);

    if (!internal::MatrixErrorValid(jError) || !internal::MatrixErrorValid(kError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the J/K contraction error matrix is invalid"));
    }

    const internal::MatrixError jRoundingProduct =
        internal::ProductError(midpoint.superCoulomb,
                               internal::ZeroError(n2, n2),
                               densityVector,
                               internal::ZeroError(n2, 1),
                               n2);
    const internal::MatrixError kRoundingProduct =
        internal::ProductError(midpoint.superExchange,
                               internal::ZeroError(n2, n2),
                               densityVector,
                               internal::ZeroError(n2, 1),
                               n2);
    const double contractionRoundingUpper = internal::SumSpectralUpper(
        {internal::HessianBuildMulUp(2.0, internal::FrobeniusUpper(densityRoundingProduct)),
         internal::FrobeniusUpper(jRoundingProduct),
         internal::FrobeniusUpper(kRoundingProduct)});

    if (!internal::MatrixErrorValid(densityRoundingProduct) ||
        !internal::MatrixErrorValid(jRoundingProduct) ||
        !internal::MatrixErrorValid(kRoundingProduct) || !std::isfinite(contractionRoundingUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the contraction rounding norm is non-finite"));
    }

    midpoint.inputLedger.contractionRoundingNorm = contractionRoundingUpper;

    internal::MatrixError jMatrixError = internal::ZeroError(basis, basis);
    internal::MatrixError kMatrixError = internal::ZeroError(basis, basis);

    for (std::size_t element = 0; element < n * n; ++element)
    {
        const Eigen::Index row = static_cast<Eigen::Index>(element / n);
        const Eigen::Index col = static_cast<Eigen::Index>(element % n);
        jMatrixError.component(row, col) = jError.component(static_cast<Eigen::Index>(element), 0);
        kMatrixError.component(row, col) = kError.component(static_cast<Eigen::Index>(element), 0);
    }

    internal::MatrixError scaledKError = internal::ZeroError(basis, basis);

    for (Eigen::Index row = 0; row < basis; ++row)
    {
        for (Eigen::Index col = 0; col < basis; ++col)
        {
            scaledKError.component(row, col) = internal::HessianBuildMulUp(
                0.5 * std::abs(midpoint.exchangeFraction), kMatrixError.component(row, col));
        }
    }

    internal::MatrixError fockError =
        internal::AddError(midpoint.coreOrthError, internal::AddError(jMatrixError, scaledKError));

    if (!internal::MatrixErrorValid(fockError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the Fock construction error matrix is invalid"));
    }

    for (Eigen::Index row = 0; row < basis; ++row)
    {
        for (Eigen::Index col = 0; col < basis; ++col)
        {
            // Use the sum of term magnitudes, not the cancelled Fock entry.
            const double magnitude = internal::HessianBuildAddUp(
                std::abs(midpoint.coreOrth(row, col)), std::abs(jValues(row, col)));
            const double exchangeMagnitude = internal::HessianBuildMulUp(
                0.5 * std::abs(midpoint.exchangeFraction), std::abs(kValues(row, col)));
            const double totalMagnitude = internal::HessianBuildAddUp(magnitude, exchangeMagnitude);
            fockError.component(row, col) = internal::HessianBuildAddUp(
                fockError.component(row, col),
                internal::HessianBuildMulUp(internal::HessianBuildGammaUp(4), totalMagnitude));
        }
    }

    if (!internal::MatrixErrorValid(fockError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: the Fock construction error matrix is non-finite"));
    }

    midpoint.hfFockError = std::move(fockError);
    midpoint.hfFockContractionUpper = internal::SpectralUpperFromFrobenius(midpoint.hfFockError);

    if (midpoint.hasXc)
    {
        auto xcEvaluation = midpoint.engine->EvaluateClosedShell(midpoint.spinSummedDensityAo);

        if (!xcEvaluation.has_value())
        {
            return std::unexpected(xcEvaluation.error());
        }

        if (xcEvaluation->potentialAlpha.rows() != basis ||
            xcEvaluation->potentialAlpha.cols() != basis ||
            xcEvaluation->potentialBeta.rows() != basis ||
            xcEvaluation->potentialBeta.cols() != basis ||
            !xcEvaluation->potentialAlpha.allFinite() || !xcEvaluation->potentialBeta.allFinite())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "F1 certificate: the grid engine returned an invalid XC potential"});
        }

        const Eigen::MatrixXd potentialAo =
            0.5 * (xcEvaluation->potentialAlpha + xcEvaluation->potentialBeta);
        midpoint.fockOrth += x * potentialAo * x;
    }

    const Eigen::MatrixXd fock = midpoint.fockOrth;
    midpoint.fockOcc = midpoint.occupiedBasis.transpose() * fock * midpoint.occupiedBasis;
    midpoint.fockVir = midpoint.virtualBasis.transpose() * fock * midpoint.virtualBasis;
    midpoint.orbitalGradient = midpoint.occupiedBasis.transpose() * fock * midpoint.virtualBasis;
    midpoint.gradientNorm = VectorNormUp(Vectorise(midpoint.orbitalGradient));

    if (!midpoint.fockOcc.allFinite() || !midpoint.fockVir.allFinite() ||
        !midpoint.orbitalGradient.allFinite())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: the rebuilt Fock blocks are non-finite"});
    }

    const double stationarityResidual = 2.0 * midpoint.orbitalGradient.cwiseAbs().maxCoeff();

    if (!std::isfinite(stationarityResidual) ||
        stationarityResidual > options.stationarityTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1ReferenceNotStationary,
            "F1 certificate: the rebuilt occupied-virtual Fock residual max|2 F_ai| = " +
                FormatNumber(stationarityResidual) + " exceeds the tolerance " +
                FormatNumber(options.stationarityTolerance)));
    }

    // Gershgorin upper bounds on the two supermatrix spectral norms, composed
    // by the triangle inequality for 2 J - c K. This removes the unverified
    // Eigen eigenvalue read from the curvature operator norm and covers the
    // exchange-fraction coefficient instead of taking max(2 lambda_max(J),
    // lambda_max(K)).
    const double coulombErrorUpper = internal::FrobeniusUpper(midpoint.coulombSuperError);
    const double exchangeErrorUpper = internal::FrobeniusUpper(midpoint.exchangeSuperError);

    if (!std::isfinite(coulombErrorUpper) || !std::isfinite(exchangeErrorUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: a two-electron supermatrix error norm is non-finite"));
    }

    midpoint.lambdaMaxCoulomb = internal::HessianBuildAddUp(
        SymmetricSpectralUpper(midpoint.superCoulomb), coulombErrorUpper);
    midpoint.lambdaMaxExchange = internal::HessianBuildAddUp(
        SymmetricSpectralUpper(midpoint.superExchange), exchangeErrorUpper);
    midpoint.gammaJkUpper = internal::HessianBuildAddUp(
        internal::HessianBuildMulUp(2.0, midpoint.lambdaMaxCoulomb),
        internal::HessianBuildMulUp(midpoint.exchangeFraction, midpoint.lambdaMaxExchange));
    midpoint.nuclearRepulsion = qcx::molecule::NuclearRepulsionEnergy(molecule);

    if (midpoint.hasXc)
    {
        const auto& blocks = midpoint.engine->Grid().Blocks();
        const auto& evaluator = midpoint.engine->Evaluator();
        internal::F1Sha256 aoDigest;
        aoDigest.Header(kF1StreamVersion, "ao_value_gradient_stream");
        aoDigest.String("represented_fp64_inputs_v1");
        aoDigest.U64(static_cast<std::uint64_t>(n));
        double valueRadiusMax = 0.0;
        double gradientRadiusMax = 0.0;
        double rhoWidthMax = 0.0;
        double sigmaWidthMax = 0.0;

        for (const excgrid::Block& block : blocks)
        {
            for (std::size_t pointIndex = 0; pointIndex < block.pointCount; ++pointIndex)
            {
                const double weight = block.weights[pointIndex];

                if (weight == 0.0)
                {
                    continue;
                }

                ++midpoint.gridPoints;

                if (!aoDigest.Double(weight))
                {
                    return std::unexpected(
                        qcx::Refuse(refusal::kF1InputDigestMissing,
                                    "F1 certificate: an AO stream weight is non-finite"));
                }

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    if (!aoDigest.Double(block.points[pointIndex][axis]))
                    {
                        return std::unexpected(
                            qcx::Refuse(refusal::kF1InputDigestMissing,
                                        "F1 certificate: an AO stream coordinate is non-finite"));
                    }
                }

                auto enclosure = internal::EvaluateGradientsEnclosed(
                    evaluator,
                    block.points[pointIndex],
                    internal::AoBoundDomain::kRepresentedFp64Output);

                if (!enclosure.has_value())
                {
                    return std::unexpected(enclosure.error());
                }

                aoDigest.U64(static_cast<std::uint64_t>(enclosure->values.size()));

                for (std::size_t mu = 0; mu < enclosure->values.size(); ++mu)
                {
                    const auto& value = enclosure->values[mu];

                    if (!aoDigest.Double(value.lo) || !aoDigest.Double(value.hi))
                    {
                        return std::unexpected(
                            qcx::Refuse(refusal::kF1InputDigestMissing,
                                        "F1 certificate: an AO stream value is non-finite"));
                    }

                    valueRadiusMax = std::max(valueRadiusMax, internal::F1Up(value.hi - value.lo));

                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        const auto& gradient = enclosure->gradients[mu][axis];

                        if (!aoDigest.Double(gradient.lo) || !aoDigest.Double(gradient.hi))
                        {
                            return std::unexpected(
                                qcx::Refuse(refusal::kF1InputDigestMissing,
                                            "F1 certificate: an AO stream gradient is non-finite"));
                        }

                        gradientRadiusMax =
                            std::max(gradientRadiusMax, internal::F1Up(gradient.hi - gradient.lo));
                    }
                }

                auto densityBox = internal::ContractDensitySigmaBox(
                    midpoint.frame, o, *enclosure, midpoint.frame.coefficientsEntryRadius);

                if (!densityBox.has_value())
                {
                    return std::unexpected(densityBox.error());
                }

                if (densityBox->exactZeroAoVector)
                {
                    continue;
                }

                const double rhoWidth = internal::F1Up(densityBox->rho.hi - densityBox->rho.lo);
                const double sigmaWidth =
                    internal::F1Up(densityBox->sigma.hi - densityBox->sigma.lo);

                if (!std::isfinite(rhoWidth) || !std::isfinite(sigmaWidth))
                {
                    return std::unexpected(
                        qcx::Refuse(refusal::kF1DensityBoxInvalid,
                                    "F1 certificate: a density or sigma box width is non-finite"));
                }

                rhoWidthMax = std::max(rhoWidthMax, rhoWidth);
                sigmaWidthMax = std::max(sigmaWidthMax, sigmaWidth);
            }
        }

        midpoint.aoStreamDigest = aoDigest.PrefixedHex();
        midpoint.inputLedger.aoValueRadiusMax = valueRadiusMax;
        midpoint.inputLedger.aoGradientRadiusMax = gradientRadiusMax;
        midpoint.inputLedger.rhoWidthMax = rhoWidthMax;
        midpoint.inputLedger.sigmaWidthMax = sigmaWidthMax;
    } else
    {
        internal::F1Sha256 aoDigest;
        aoDigest.Header(kF1StreamVersion, "ao_value_gradient_stream");
        aoDigest.String("represented_fp64_inputs_v1");
        aoDigest.U64(static_cast<std::uint64_t>(n));
        aoDigest.Bool(false);
        midpoint.aoStreamDigest = aoDigest.PrefixedHex();
    }

    return midpoint;
}

// The derivative-interval and potential-interval envelopes for the assembled
// Hessian, accumulated before the curvature certificate so its Weyl
// subtraction can use them.
qcx::Result<internal::F1XcSums> EvaluateF1XcBuildEnvelope(
    const F1Midpoint& midpoint, const qcx::properties::F1CertificateOptions& options) {
    internal::F1XcSums sums;
    const auto& blocks = midpoint.engine->Grid().Blocks();
    const auto& evaluator = midpoint.engine->Evaluator();
    const std::size_t n = midpoint.n;

    std::vector<double> values(n, 0.0);
    std::vector<double> gradients(3 * n, 0.0);
    Eigen::VectorXd phi(static_cast<Eigen::Index>(n));
    Eigen::Matrix<double, 3, Eigen::Dynamic> gradPhi(3, static_cast<Eigen::Index>(n));
    auto zeroScale = internal::MakeF1GeodesicScale(0.0);

    if (!zeroScale.has_value())
    {
        return std::unexpected(zeroScale.error());
    }

    for (const excgrid::Block& block : blocks)
    {
        for (std::size_t pointIndex = 0; pointIndex < block.pointCount; ++pointIndex)
        {
            const double weight = block.weights[pointIndex];

            if (weight == 0.0)
            {
                continue;
            }

            evaluator.EvaluateGradients(block.points[pointIndex], values, gradients);

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                phi(static_cast<Eigen::Index>(mu)) = values[mu];

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    gradPhi(static_cast<Eigen::Index>(axis), static_cast<Eigen::Index>(mu)) =
                        gradients[3 * mu + axis];
                }
            }

            const internal::F1PointRadii radii = internal::MakeF1PointRadii(
                phi, gradPhi, midpoint.inverseSquareRoot, midpoint.spinSummedDensityAo, *zeroScale);
            const internal::F1PointErrorTerms terms = internal::MakeF1PointErrorTerms(
                phi, gradPhi, midpoint.inverseSquareRoot, midpoint.fullBasisOrth, midpoint.o);
            auto accumulated = internal::AccumulateF1XcBuildEnvelopePoint(
                options.functional, weight, radii, terms, sums);

            if (!accumulated.has_value())
            {
                return std::unexpected(accumulated.error());
            }
        }
    }

    return sums;
}

internal::MatrixError BasisErrorBlock(const Eigen::MatrixXd& entryRadius,
                                      Eigen::Index rows,
                                      Eigen::Index colStart,
                                      Eigen::Index cols) {
    if (rows < 0 || cols < 0 || colStart < 0 || entryRadius.rows() != rows ||
        entryRadius.cols() < colStart + cols)
    {
        return internal::MatrixError{};
    }

    internal::MatrixError error = internal::ZeroError(rows, cols);

    if (!internal::MatrixErrorValid(error))
    {
        return internal::MatrixError{};
    }

    error.component = entryRadius.block(0, colStart, rows, cols);
    return error;
}

internal::MatrixError ProjectBlockError(const Eigen::MatrixXd& leftBasis,
                                        const internal::MatrixError& leftBasisError,
                                        const Eigen::MatrixXd& rightBasis,
                                        const internal::MatrixError& rightBasisError,
                                        const Eigen::MatrixXd& matrix,
                                        const internal::MatrixError& matrixError) {
    if (!internal::MatrixErrorValid(leftBasisError) ||
        !internal::MatrixErrorValid(rightBasisError) ||
        leftBasisError.component.rows() != leftBasis.rows() ||
        leftBasisError.component.cols() != leftBasis.cols() ||
        rightBasisError.component.rows() != rightBasis.rows() ||
        rightBasisError.component.cols() != rightBasis.cols())
    {
        return internal::MatrixError{};
    }

    const Eigen::Index n = matrix.rows();
    const Eigen::Index p = leftBasis.cols();
    internal::MatrixError leftTransposeError = internal::ZeroError(p, n);

    if (!internal::MatrixErrorValid(leftTransposeError))
    {
        return internal::MatrixError{};
    }

    leftTransposeError.component = leftBasisError.component.transpose();
    auto first = internal::ProductError(leftBasis.transpose(),
                                        leftTransposeError,
                                        matrix,
                                        matrixError,
                                        static_cast<std::uint64_t>(n));

    if (!internal::MatrixErrorValid(first))
    {
        return internal::MatrixError{};
    }

    const Eigen::MatrixXd temporary = leftBasis.transpose() * matrix;
    return internal::ProductError(
        temporary, first, rightBasis, rightBasisError, static_cast<std::uint64_t>(n));
}

internal::MatrixError ScaleErrorUp(const internal::MatrixError& error, double scale) {
    if (!internal::MatrixErrorValid(error) || !std::isfinite(scale))
    {
        return internal::MatrixError{};
    }

    internal::MatrixError result =
        internal::ZeroError(error.component.rows(), error.component.cols());

    for (Eigen::Index row = 0; row < error.component.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < error.component.cols(); ++col)
        {
            result.component(row, col) =
                internal::HessianBuildMulUp(std::abs(scale), error.component(row, col));
        }
    }

    return result;
}

internal::HessianBuildTerms ComputeF1HessianTerms(const F1Midpoint& midpoint) {
    const std::size_t n = midpoint.n;
    const std::size_t o = midpoint.o;
    const std::size_t v = midpoint.v;
    const std::size_t dimension = o * v;
    const Eigen::Index basis = static_cast<Eigen::Index>(n);
    const Eigen::Index n2 = static_cast<Eigen::Index>(n * n);

    internal::HessianBuildTerms terms;
    terms.rotationDimension = dimension;
    terms.gridPoints = midpoint.gridPoints;
    terms.unitActions = 0;

    const auto missing = [](const char* reason) {
        internal::TermBound term;
        term.certified = false;
        term.missingReason = reason;
        return term;
    };

    terms.hfEriTransform = {midpoint.hfEriTransformUpper,
                            std::isfinite(midpoint.hfEriTransformUpper) &&
                                midpoint.hfEriTransformUpper >= 0.0,
                            ""};
    terms.hfFockContraction = {midpoint.hfFockContractionUpper,
                               std::isfinite(midpoint.hfFockContractionUpper) &&
                                   midpoint.hfFockContractionUpper >= 0.0,
                               ""};
    terms.hfMoBlock = missing("non-canonical MO block ledger is not available");
    terms.hfHessianAction = missing("Hessian action ledger is not available");
    terms.hfOrbitalGradient = missing("HF orbital-gradient error is not available");
    terms.overlapTransform = missing("the overlap-transform term is not separately isolated from "
                                     "the transformed HF error terms");
    terms.aoEvaluation = {0.0, true, ""};

    if (midpoint.hasXc)
    {
        terms.aoEvaluation = missing("Q-789 AO value and gradient input box enclosure is not "
                                     "available");
    }

    if (!midpoint.hasXc)
    {
        terms.xcDerivativeInterval = {0.0, true, ""};
        terms.xcPotentialBlock = {0.0, true, ""};
        terms.xcKernelAction = {0.0, true, ""};
        terms.xcGridAccumulation = {0.0, true, ""};
        terms.xcOrbitalGradient = {0.0, true, ""};
    } else
    {
        terms.xcDerivativeInterval =
            missing("Q-789 XC input-box derivative enclosure is not available");
        terms.xcPotentialBlock =
            missing("Q-789 XC box evaluation and potential propagation are not available");
        terms.xcKernelAction =
            missing("certified XcEvaluationBoundsBox action propagation is not available");
        terms.xcGridAccumulation =
            missing("signed-weight grid accumulation ledger is not certified");
        terms.xcOrbitalGradient = missing("XC orbital-gradient error is not certified");
    }

    if (!midpoint.hfFockError.valid || !midpoint.coreOrthError.valid ||
        !midpoint.coulombSuperError.valid || !midpoint.exchangeSuperError.valid)
    {
        terms.hfFockContraction.certified = false;
        terms.hfFockContraction.upper = 0.0;
        terms.hfFockContraction.missingReason = "HF Fock input error matrices are missing";
        return terms;
    }

    const internal::MatrixError occupiedBasisError = BasisErrorBlock(
        midpoint.frame.orthonormalBasisEntryRadius, basis, 0, static_cast<Eigen::Index>(o));
    const internal::MatrixError virtualBasisError =
        BasisErrorBlock(midpoint.frame.orthonormalBasisEntryRadius,
                        basis,
                        static_cast<Eigen::Index>(o),
                        static_cast<Eigen::Index>(v));

    if (!internal::MatrixErrorValid(occupiedBasisError) ||
        !internal::MatrixErrorValid(virtualBasisError))
    {
        return terms;
    }

    auto fooError = ProjectBlockError(midpoint.occupiedBasis,
                                      occupiedBasisError,
                                      midpoint.occupiedBasis,
                                      occupiedBasisError,
                                      midpoint.hfFockOrth,
                                      midpoint.hfFockError);
    auto fvvError = ProjectBlockError(midpoint.virtualBasis,
                                      virtualBasisError,
                                      midpoint.virtualBasis,
                                      virtualBasisError,
                                      midpoint.hfFockOrth,
                                      midpoint.hfFockError);
    auto gaiError = ProjectBlockError(midpoint.occupiedBasis,
                                      occupiedBasisError,
                                      midpoint.virtualBasis,
                                      virtualBasisError,
                                      midpoint.hfFockOrth,
                                      midpoint.hfFockError);

    if (!internal::MatrixErrorValid(fooError) || !internal::MatrixErrorValid(fvvError) ||
        !internal::MatrixErrorValid(gaiError))
    {
        return terms;
    }

    const double fooUpper = internal::FrobeniusUpper(fooError);
    const double fvvUpper = internal::FrobeniusUpper(fvvError);
    const double gaiUpper = internal::FrobeniusUpper(gaiError);
    const double moUpper = internal::SumSpectralUpper({fooUpper, fvvUpper});

    if (std::isfinite(moUpper))
    {
        terms.hfMoBlock = {moUpper, true, ""};

        if (midpoint.hasXc)
        {
            terms.hfMoBlock.certified = false;
            terms.hfMoBlock.missingReason =
                "XC potential error is not propagated into the non-canonical MO blocks";
        }
    } else
    {
        terms.hfMoBlock = missing("non-canonical MO block error norm is non-finite");
    }

    if (std::isfinite(gaiUpper))
    {
        terms.hfOrbitalGradient = {gaiUpper, true, ""};
    } else
    {
        terms.hfOrbitalGradient = missing("HF orbital-gradient error norm is non-finite");
    }

    const Eigen::MatrixXd gSuper =
        2.0 * midpoint.superCoulomb - midpoint.exchangeFraction * midpoint.superExchange;
    internal::MatrixError gSuperError = internal::ZeroError(n2, n2);

    for (Eigen::Index row = 0; row < n2; ++row)
    {
        for (Eigen::Index col = 0; col < n2; ++col)
        {
            const double scaledCoulomb =
                internal::HessianBuildMulUp(2.0, midpoint.coulombSuperError.component(row, col));
            const double scaledExchange =
                internal::HessianBuildMulUp(std::abs(midpoint.exchangeFraction),
                                            midpoint.exchangeSuperError.component(row, col));
            const double combined = internal::HessianBuildAddUp(scaledCoulomb, scaledExchange);
            // Sum of the two term magnitudes, not the possibly cancelled 2J - cK.
            const double magnitude = internal::HessianBuildAddUp(
                internal::HessianBuildMulUp(2.0, std::abs(midpoint.superCoulomb(row, col))),
                internal::HessianBuildMulUp(std::abs(midpoint.exchangeFraction),
                                            std::abs(midpoint.superExchange(row, col))));
            gSuperError.component(row, col) = internal::HessianBuildAddUp(
                combined, internal::HessianBuildMulUp(internal::HessianBuildGammaUp(3), magnitude));
        }
    }

    Eigen::MatrixXd deltaVectors(n2, static_cast<Eigen::Index>(dimension));
    internal::MatrixError deltaError =
        internal::ZeroError(n2, static_cast<Eigen::Index>(dimension));

    for (std::size_t k = 0; k < dimension; ++k)
    {
        std::size_t i = 0;
        std::size_t a = 0;
        UnpackRotationIndex(k, v, i, a);
        const Eigen::VectorXd u = midpoint.occupiedBasis.col(static_cast<Eigen::Index>(i));
        const Eigen::VectorXd w = midpoint.virtualBasis.col(static_cast<Eigen::Index>(a));

        for (std::size_t p = 0; p < n; ++p)
        {
            for (std::size_t q = 0; q < n; ++q)
            {
                const Eigen::Index row = static_cast<Eigen::Index>(p * n + q);
                const double first =
                    u(static_cast<Eigen::Index>(p)) * w(static_cast<Eigen::Index>(q));
                const double second =
                    w(static_cast<Eigen::Index>(p)) * u(static_cast<Eigen::Index>(q));
                deltaVectors(row, static_cast<Eigen::Index>(k)) = first + second;
                const auto pIndex = static_cast<Eigen::Index>(p);
                const auto qIndex = static_cast<Eigen::Index>(q);
                const auto iIndex = static_cast<Eigen::Index>(i);
                const auto aIndex = static_cast<Eigen::Index>(a);
                const double magnitude = internal::HessianBuildAddUp(
                    internal::HessianBuildMulUp(std::abs(u(pIndex)), std::abs(w(qIndex))),
                    internal::HessianBuildMulUp(std::abs(w(pIndex)), std::abs(u(qIndex))));
                const double firstPropagation = internal::HessianBuildAddUp(
                    internal::HessianBuildMulUp(occupiedBasisError.component(pIndex, iIndex),
                                                std::abs(w(qIndex))),
                    internal::HessianBuildMulUp(std::abs(u(pIndex)),
                                                virtualBasisError.component(qIndex, aIndex)));
                const double secondPropagation = internal::HessianBuildAddUp(
                    internal::HessianBuildMulUp(virtualBasisError.component(pIndex, aIndex),
                                                std::abs(u(qIndex))),
                    internal::HessianBuildMulUp(std::abs(w(pIndex)),
                                                occupiedBasisError.component(qIndex, iIndex)));
                const double crossPropagation = internal::HessianBuildAddUp(
                    internal::HessianBuildMulUp(occupiedBasisError.component(pIndex, iIndex),
                                                virtualBasisError.component(qIndex, aIndex)),
                    internal::HessianBuildMulUp(virtualBasisError.component(pIndex, aIndex),
                                                occupiedBasisError.component(qIndex, iIndex)));
                deltaError.component(row, static_cast<Eigen::Index>(k)) =
                    internal::HessianBuildAddUp(
                        internal::HessianBuildMulUp(internal::HessianBuildGammaUp(3), magnitude),
                        internal::HessianBuildAddUp(
                            internal::HessianBuildAddUp(firstPropagation, secondPropagation),
                            crossPropagation));
            }
        }
    }

    auto columnsError = internal::ProductError(
        gSuper, gSuperError, deltaVectors, deltaError, static_cast<std::uint64_t>(n2));

    if (!internal::MatrixErrorValid(columnsError))
    {
        return terms;
    }

    internal::MatrixError hessianError = internal::ZeroError(static_cast<Eigen::Index>(dimension),
                                                             static_cast<Eigen::Index>(dimension));

    if (!hessianError.valid)
    {
        return terms;
    }

    Eigen::MatrixXd hessianValues = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                          static_cast<Eigen::Index>(dimension));

    for (std::size_t k = 0; k < dimension; ++k)
    {
        std::size_t i = 0;
        std::size_t a = 0;
        UnpackRotationIndex(k, v, i, a);
        internal::MatrixError gaoError = internal::ZeroError(basis, basis);

        for (std::size_t p = 0; p < n; ++p)
        {
            for (std::size_t q = 0; q < n; ++q)
            {
                gaoError.component(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                    columnsError.component(static_cast<Eigen::Index>(p * n + q),
                                           static_cast<Eigen::Index>(k));
            }
        }

        const Eigen::MatrixXd columnVector =
            gSuper * deltaVectors.col(static_cast<Eigen::Index>(k));
        const Eigen::MatrixXd gao = Unvectorise(columnVector, n);
        const Eigen::MatrixXd exchangeActual =
            midpoint.occupiedBasis.transpose() * gao * midpoint.virtualBasis;
        auto exchangeError = ProjectBlockError(midpoint.occupiedBasis,
                                               occupiedBasisError,
                                               midpoint.virtualBasis,
                                               virtualBasisError,
                                               gao,
                                               gaoError);

        if (!internal::MatrixErrorValid(exchangeError))
        {
            return terms;
        }

        internal::MatrixError columnError = ScaleErrorUp(exchangeError, 2.0);
        const Eigen::Index ei = static_cast<Eigen::Index>(i);
        const Eigen::Index ea = static_cast<Eigen::Index>(a);

        for (std::size_t virtualIndex = 0; virtualIndex < v; ++virtualIndex)
        {
            const Eigen::Index vi = static_cast<Eigen::Index>(virtualIndex);
            columnError.component(ei, vi) = internal::HessianBuildAddUp(
                columnError.component(ei, vi),
                internal::HessianBuildMulUp(2.0, fvvError.component(ea, vi)));
        }

        for (std::size_t occupiedIndex = 0; occupiedIndex < o; ++occupiedIndex)
        {
            const Eigen::Index oi = static_cast<Eigen::Index>(occupiedIndex);
            columnError.component(oi, ea) = internal::HessianBuildAddUp(
                columnError.component(oi, ea),
                internal::HessianBuildMulUp(2.0, fooError.component(oi, ei)));
        }

        for (std::size_t row = 0; row < o; ++row)
        {
            for (std::size_t virtualIndex = 0; virtualIndex < v; ++virtualIndex)
            {
                const Eigen::Index flat = static_cast<Eigen::Index>(row * v + virtualIndex);
                const auto rowIndex = static_cast<Eigen::Index>(row);
                const auto virtualIndexSigned = static_cast<Eigen::Index>(virtualIndex);
                double magnitude = 2.0 * std::abs(exchangeActual(rowIndex, virtualIndexSigned));

                if (rowIndex == ei)
                {
                    magnitude = internal::HessianBuildAddUp(
                        magnitude, 2.0 * std::abs(midpoint.fockVir(ea, virtualIndexSigned)));
                }

                if (virtualIndexSigned == ea)
                {
                    magnitude = internal::HessianBuildAddUp(
                        magnitude, 2.0 * std::abs(midpoint.fockOcc(rowIndex, ei)));
                }

                double valueEntry = 2.0 * exchangeActual(rowIndex, virtualIndexSigned);

                if (rowIndex == ei)
                {
                    valueEntry += 2.0 * midpoint.fockVir(ea, virtualIndexSigned);
                }

                if (virtualIndexSigned == ea)
                {
                    valueEntry -= 2.0 * midpoint.fockOcc(rowIndex, ei);
                }

                hessianValues(flat, static_cast<Eigen::Index>(k)) = valueEntry;
                hessianError.component(flat, static_cast<Eigen::Index>(k)) =
                    internal::HessianBuildAddUp(
                        columnError.component(rowIndex, virtualIndexSigned),
                        internal::HessianBuildMulUp(internal::HessianBuildGammaUp(4), magnitude));
            }
        }
    }

    internal::MatrixError symmetricError = internal::ZeroError(
        static_cast<Eigen::Index>(dimension), static_cast<Eigen::Index>(dimension));

    for (std::size_t row = 0; row < dimension; ++row)
    {
        for (std::size_t col = 0; col < dimension; ++col)
        {
            const Eigen::Index r = static_cast<Eigen::Index>(row);
            const Eigen::Index c = static_cast<Eigen::Index>(col);
            const double propagated = internal::HessianBuildMulUp(
                0.5,
                internal::HessianBuildAddUp(hessianError.component(r, c),
                                            hessianError.component(c, r)));
            const double symmetricMagnitude = internal::HessianBuildAddUp(
                std::abs(hessianValues(r, c)), std::abs(hessianValues(c, r)));
            const double symmetrisationRounding = internal::HessianBuildAddUp(
                internal::HessianBuildMulUp(
                    internal::HessianBuildMulUp(0.5, internal::HessianBuildGammaUp(1)),
                    symmetricMagnitude),
                internal::HessianBuildMulUp(
                    3.0, std::nextafter(0.0, std::numeric_limits<double>::infinity())));
            symmetricError.component(r, c) =
                internal::HessianBuildAddUp(propagated, symmetrisationRounding);
        }
    }

    const double actionUpper = internal::FrobeniusUpper(symmetricError);

    if (std::isfinite(actionUpper))
    {
        terms.hfHessianAction = {actionUpper, true, ""};

        if (midpoint.hasXc)
        {
            terms.hfHessianAction.certified = false;
            terms.hfHessianAction.missingReason =
                "XC potential error is not propagated into the Hessian action";
        }
    } else
    {
        terms.hfHessianAction = missing("Hessian action error norm is non-finite");
    }

    if (midpoint.hasXc)
    {
        terms.hfFockContraction.certified = false;
        terms.hfFockContraction.missingReason =
            "XC potential error is not propagated into the Fock contraction";
        terms.hfMoBlock.certified = false;
        terms.hfMoBlock.missingReason =
            "XC potential error is not propagated into the non-canonical MO blocks";
        terms.hfHessianAction.certified = false;
        terms.hfHessianAction.missingReason =
            "XC potential error is not propagated into the Hessian action";
        terms.hfOrbitalGradient.certified = false;
        terms.hfOrbitalGradient.missingReason =
            "XC potential error is not propagated into the orbital gradient";
    }

    (void)basis;
    return terms;
}

qcx::Result<F1OrbitalHessian> BuildF1OrbitalHessian(
    const F1Midpoint& midpoint, const qcx::properties::F1CertificateOptions& options) {
    const std::size_t n = midpoint.n;
    const std::size_t o = midpoint.o;
    const std::size_t v = midpoint.v;
    const std::size_t dimension = o * v;
    const Eigen::Index dim = static_cast<Eigen::Index>(dimension);

    // The orbital Hessian matrix M in the basis W = E_ia (row-major, i * v +
    // a): W^T M W is the curvature form
    //   2 [Tr(W F_vv W^T) - Tr(W^T F_oo W)] + Tr(Delta_W G(Delta_W)),
    // with Delta_W = C_o W C_v^T + C_v W^T C_o^T and G = 2 J - c_HF K.
    const Eigen::MatrixXd gSuper =
        2.0 * midpoint.superCoulomb - midpoint.exchangeFraction * midpoint.superExchange;
    Eigen::MatrixXd deltaVectors(static_cast<Eigen::Index>(n * n),
                                 static_cast<Eigen::Index>(dimension));

    for (std::size_t k = 0; k < dimension; ++k)
    {
        std::size_t i = 0;
        std::size_t a = 0;
        UnpackRotationIndex(k, v, i, a);
        const Eigen::VectorXd u = midpoint.occupiedBasis.col(static_cast<Eigen::Index>(i));
        const Eigen::VectorXd w = midpoint.virtualBasis.col(static_cast<Eigen::Index>(a));

        for (std::size_t p = 0; p < n; ++p)
        {
            for (std::size_t q = 0; q < n; ++q)
            {
                deltaVectors(static_cast<Eigen::Index>(p * n + q), static_cast<Eigen::Index>(k)) =
                    u(static_cast<Eigen::Index>(p)) * w(static_cast<Eigen::Index>(q)) +
                    w(static_cast<Eigen::Index>(p)) * u(static_cast<Eigen::Index>(q));
            }
        }
    }

    auto twoElectronColumns = qcx::linalg::DenseMultiply(gSuper, deltaVectors);

    if (!twoElectronColumns.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "F1 certificate: the orbital-Hessian two-electron action failed"});
    }

    Eigen::MatrixXd hessian(dim, dim);

    for (std::size_t k = 0; k < dimension; ++k)
    {
        std::size_t i = 0;
        std::size_t a = 0;
        UnpackRotationIndex(k, v, i, a);
        const Eigen::VectorXd columnVector = twoElectronColumns->col(static_cast<Eigen::Index>(k));
        const Eigen::MatrixXd gao = Unvectorise(columnVector, n);
        const Eigen::MatrixXd exchangeColumn =
            midpoint.occupiedBasis.transpose() * gao * midpoint.virtualBasis;
        Eigen::MatrixXd column = 2.0 * exchangeColumn;
        const Eigen::Index ei = static_cast<Eigen::Index>(i);
        const Eigen::Index ea = static_cast<Eigen::Index>(a);

        for (std::size_t virtualIndex = 0; virtualIndex < v; ++virtualIndex)
        {
            column(ei, static_cast<Eigen::Index>(virtualIndex)) +=
                2.0 * midpoint.fockVir(ea, static_cast<Eigen::Index>(virtualIndex));
        }

        for (std::size_t occupiedIndex = 0; occupiedIndex < o; ++occupiedIndex)
        {
            column(static_cast<Eigen::Index>(occupiedIndex), ea) -=
                2.0 * midpoint.fockOcc(static_cast<Eigen::Index>(occupiedIndex), ei);
        }

        for (std::size_t row = 0; row < o; ++row)
        {
            for (std::size_t virtualIndex = 0; virtualIndex < v; ++virtualIndex)
            {
                hessian(static_cast<Eigen::Index>(row * v + virtualIndex),
                        static_cast<Eigen::Index>(k)) =
                    column(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(virtualIndex));
            }
        }
    }

    Eigen::MatrixXd symmetricHessian = 0.5 * (hessian + hessian.transpose());
    internal::HessianBuildTerms terms = ComputeF1HessianTerms(midpoint);
    double xcPotentialErrorUpper = 0.0;
    bool xcPotentialErrorAvailable = false;

    if (midpoint.hasXc)
    {
        auto envelope = EvaluateF1XcBuildEnvelope(midpoint, options);

        if (!envelope.has_value())
        {
            return std::unexpected(envelope.error());
        }

        xcPotentialErrorUpper = envelope->potentialErrorAoUpper;
        xcPotentialErrorAvailable = true;

        const auto normUp = [](const Eigen::MatrixXd& matrix) {
            double sum = 0.0;

            for (Eigen::Index row = 0; row < matrix.rows(); ++row)
            {
                for (Eigen::Index col = 0; col < matrix.cols(); ++col)
                {
                    const double value = std::abs(matrix(row, col));
                    sum = internal::F1UpAdd(sum, internal::F1UpMul(value, value));
                }
            }

            return internal::F1UpSqrt(sum);
        };

        const double normX = normUp(midpoint.inverseSquareRoot);
        const double normX2 = internal::F1UpMul(normX, normX);
        const double derivativePart = internal::F1Up(envelope->derivativeErrorUpper);
        const double potentialOrth =
            internal::F1UpMul(normX2, internal::F1Up(envelope->potentialErrorAoUpper));
        const double projectionNorm = internal::F1UpAdd(internal::F1UpSqrt(static_cast<double>(o)),
                                                        internal::F1UpSqrt(static_cast<double>(v)));
        const double potentialPart =
            internal::F1UpMul(2.0, internal::F1UpMul(projectionNorm, potentialOrth));

        if (!std::isfinite(derivativePart) || !std::isfinite(potentialPart) ||
            derivativePart < 0.0 || potentialPart < 0.0)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kF1HessianBuildBoundMissing,
                "F1 certificate: the XC Hessian derivative-interval envelope is not finite"));
        }

        terms.xcDerivativeInterval.upper = derivativePart;
        terms.xcDerivativeInterval.certified = false;
        terms.xcDerivativeInterval.missingReason =
            "Q-789 XC input-box derivative enclosure is not available";
        terms.xcPotentialBlock.upper = potentialPart;
        terms.xcPotentialBlock.certified = false;
        terms.xcPotentialBlock.missingReason =
            "Q-789 XC box evaluation and potential propagation are not available";
        terms.xcOrbitalGradient.upper = potentialPart;
        terms.xcOrbitalGradient.certified = false;
        terms.xcOrbitalGradient.missingReason = "XC orbital-gradient error is not certified";
        terms.xcKernelAction.upper = 0.0;
        terms.xcKernelAction.certified = false;
        terms.xcKernelAction.missingReason =
            "certified XcEvaluationBoundsBox action propagation is not available";
        terms.xcGridAccumulation.upper = 0.0;
        terms.xcGridAccumulation.certified = false;
        terms.xcGridAccumulation.missingReason =
            "signed-weight grid accumulation ledger is not certified";
        terms.gridPoints = envelope->livePoints;
        terms.unitActions = 0;

        auto action = qcx::grid::XcKernelAction::Create(
            *midpoint.engine,
            midpoint.fullBasisAo,
            midpoint.spinSummedDensityAo,
            o,
            v,
            qcx::grid::XcKernelSettings{.screeningTolerance = 0.0});

        if (!action.has_value())
        {
            return std::unexpected(action.error());
        }

        std::vector<double> unit(dimension, 0.0);
        std::vector<double> image(dimension, 0.0);

        for (std::size_t column = 0; column < dimension; ++column)
        {
            std::fill(unit.begin(), unit.end(), 0.0);
            std::fill(image.begin(), image.end(), 0.0);
            unit[column] = 1.0;
            auto applied = action->Apply(unit, image);

            if (!applied.has_value())
            {
                return std::unexpected(applied.error());
            }

            for (std::size_t row = 0; row < dimension; ++row)
            {
                symmetricHessian(static_cast<Eigen::Index>(row),
                                 static_cast<Eigen::Index>(column)) += 4.0 * image[row];
            }
        }

        terms.unitActions = dimension;
        symmetricHessian = 0.5 * (symmetricHessian + symmetricHessian.transpose());
    }

    const auto assembled = internal::AssembleHessianBuildEnvelope(terms);
    F1HessianBuildEnvelope buildEnvelope;
    buildEnvelope.hfEriTransformUpper = assembled.envelope.hfEriTransformUpper;
    buildEnvelope.hfFockContractionUpper = assembled.envelope.hfFockContractionUpper;
    buildEnvelope.hfMoBlockUpper = assembled.envelope.hfMoBlockUpper;
    buildEnvelope.hfHessianActionUpper = assembled.envelope.hfHessianActionUpper;
    buildEnvelope.xcDerivativeIntervalUpper = assembled.envelope.xcDerivativeIntervalUpper;
    buildEnvelope.xcPotentialBlockUpper = assembled.envelope.xcPotentialBlockUpper;
    buildEnvelope.xcKernelActionUpper = assembled.envelope.xcKernelActionUpper;
    buildEnvelope.xcGridAccumulationUpper = assembled.envelope.xcGridAccumulationUpper;
    buildEnvelope.aoEvaluationUpper = assembled.envelope.aoEvaluationUpper;
    buildEnvelope.overlapTransformUpper = assembled.envelope.overlapTransformUpper;
    buildEnvelope.totalUpper = assembled.envelope.totalUpper;
    buildEnvelope.hfOrbitalGradientErrorUpper = assembled.envelope.hfOrbitalGradientErrorUpper;
    buildEnvelope.xcOrbitalGradientErrorUpper = assembled.envelope.xcOrbitalGradientErrorUpper;
    buildEnvelope.rotationDimension = dimension;
    buildEnvelope.gridPoints = terms.gridPoints;
    buildEnvelope.unitActions = terms.unitActions;
    buildEnvelope.allTermsCertified = assembled.envelope.allTermsCertified;

    const double hessianBuildErrorUpper = buildEnvelope.totalUpper;

    if (!std::isfinite(hessianBuildErrorUpper) || hessianBuildErrorUpper < 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1HessianBuildBoundMissing,
            "F1 certificate: the fp64 midpoint Hessian lacks a finite construction envelope"));
    }

    F1OrbitalHessian result;
    result.symmetricHessian = std::move(symmetricHessian);
    result.gradientVector = Vectorise(midpoint.orbitalGradient);
    const double gradientVectorUpper = VectorNormUp(result.gradientVector);
    result.gradientNorm = (terms.hfOrbitalGradient.certified && terms.xcOrbitalGradient.certified &&
                           std::isfinite(gradientVectorUpper))
                              ? internal::HessianBuildAddUp(
                                    gradientVectorUpper,
                                    internal::HessianBuildAddUp(terms.hfOrbitalGradient.upper,
                                                                terms.xcOrbitalGradient.upper))
                              : std::numeric_limits<double>::infinity();
    result.gammaJkUpper = midpoint.gammaJkUpper;
    result.hessianBuildErrorUpper = hessianBuildErrorUpper;
    result.xcPotentialErrorUpper = xcPotentialErrorUpper;
    result.xcPotentialErrorAvailable = xcPotentialErrorAvailable;
    result.hessianBuildMissingTerm = assembled.missingTerm;
    result.envelope = buildEnvelope;
    return result;
}

// The polynomial f(s) = mu s - 4 |g| - 4 Gamma s^2 - 6 Gamma s^3 whose first
// positive root is the certified radius s1.
// Lower-rounded product of finite non-negative operands (zero is a valid
// lower bound when a positive exact product underflows).
double DownMul(double left, double right) noexcept {
    if (!std::isfinite(left) || !std::isfinite(right) || left < 0.0 || right < 0.0)
    {
        return -std::numeric_limits<double>::infinity();
    }

    if (left == 0.0 || right == 0.0)
    {
        return 0.0;
    }

    const double product = left * right;

    if (!(product > 0.0))
    {
        return 0.0;
    }

    return std::nextafter(product, -std::numeric_limits<double>::infinity());
}

// Lower-rounded addition of finite non-negative quantities.
double DownAdd(double left, double right) noexcept {
    if (!std::isfinite(left) || !std::isfinite(right) || left < 0.0 || right < 0.0)
    {
        return -std::numeric_limits<double>::infinity();
    }

    if (left == 0.0)
    {
        return right;
    }

    if (right == 0.0)
    {
        return left;
    }

    const double sum = left + right;

    if (!std::isfinite(sum))
    {
        return -std::numeric_limits<double>::infinity();
    }

    return std::nextafter(sum, -std::numeric_limits<double>::infinity());
}

// Lower-rounded subtraction of finite quantities.
double DownSub(double left, double right) noexcept {
    if (!std::isfinite(left) || !std::isfinite(right))
    {
        return -std::numeric_limits<double>::infinity();
    }

    const double difference = left - right;

    if (!std::isfinite(difference))
    {
        return -std::numeric_limits<double>::infinity();
    }

    return std::nextafter(difference, -std::numeric_limits<double>::infinity());
}

// Upper-rounded subtraction of finite quantities.
double UpSub(double left, double right) noexcept {
    const double difference = left - right;

    if (!std::isfinite(difference))
    {
        return difference;
    }

    return std::nextafter(difference, std::numeric_limits<double>::infinity());
}

// Outward upper bound on h(s) = 4 |g| s - mu s^2 + 4 Gamma s^3 + 6 Gamma s^4
// at the represented abscissa s.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double BasicIntegrandUpper(double s, double gradientNorm, double mu, double gamma) {
    if (!std::isfinite(s) || !std::isfinite(gradientNorm) || !std::isfinite(mu) ||
        !std::isfinite(gamma) || s < 0.0 || gradientNorm < 0.0 || mu < 0.0 || gamma < 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }

    const double s2Upper = internal::F1UpMul(s, s);
    double positive = internal::F1UpMul(internal::F1UpMul(4.0, gradientNorm), s);
    positive = internal::HessianBuildAddUp(
        positive, internal::F1UpMul(internal::F1UpMul(internal::F1UpMul(4.0, gamma), s2Upper), s));
    positive = internal::HessianBuildAddUp(
        positive,
        internal::F1UpMul(internal::F1UpMul(internal::F1UpMul(6.0, gamma), s2Upper), s2Upper));
    const double negative = DownMul(mu, DownMul(s, s));

    if (!std::isfinite(positive) || !std::isfinite(negative))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double upper = UpSub(positive, negative);
    return upper > 0.0 ? upper : 0.0;
}

// Enclosing interval for h'(s) = 4 |g| - 2 mu s + 12 Gamma s^2 + 24 Gamma s^3
// at the represented non-negative abscissa s.
struct IntegrandDerivativeEnclosure {
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
};

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
IntegrandDerivativeEnclosure BasicIntegrandDerivativeBounds(double s,
                                                            double gradientNorm,
                                                            double mu,
                                                            double gamma) noexcept {
    if (!std::isfinite(s) || !std::isfinite(gradientNorm) || !std::isfinite(mu) ||
        !std::isfinite(gamma) || s < 0.0 || gradientNorm < 0.0 || mu < 0.0 || gamma < 0.0)
    {
        return {};
    }

    const double s2Lower = DownMul(s, s);
    const double s2Upper = internal::F1UpMul(s, s);
    const double s3Lower = DownMul(s2Lower, s);
    const double s3Upper = internal::F1UpMul(s2Upper, s);
    const double positiveLower = DownAdd(
        DownMul(4.0, gradientNorm),
        DownAdd(DownMul(DownMul(12.0, gamma), s2Lower), DownMul(DownMul(24.0, gamma), s3Lower)));
    const double positiveUpper = internal::F1UpAdd(
        internal::F1UpMul(4.0, gradientNorm),
        internal::F1UpAdd(internal::F1UpMul(internal::F1UpMul(12.0, gamma), s2Upper),
                          internal::F1UpMul(internal::F1UpMul(24.0, gamma), s3Upper)));
    const double negativeLower = DownMul(DownMul(2.0, mu), s);
    const double negativeUpper = internal::F1UpMul(internal::F1UpMul(2.0, mu), s);
    const double lower = DownSub(positiveLower, negativeUpper);
    const double upper = UpSub(positiveUpper, negativeLower);

    if (!std::isfinite(lower) || !std::isfinite(upper))
    {
        return {};
    }

    return {lower, upper};
}

// Enclosing interval [lower, upper] for f(s) at the represented non-negative
// abscissa s. Every product, sum and subtraction is rounded outward, and any
// invalid operand fails closed to [-inf, +inf].
struct RadiusBracketEnclosure {
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
};

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
RadiusBracketEnclosure RadiusBracketBounds(double s,
                                           double gradientNorm,
                                           double mu,
                                           double gamma) noexcept {
    if (!std::isfinite(s) || !std::isfinite(gradientNorm) || !std::isfinite(mu) ||
        !std::isfinite(gamma) || s < 0.0 || gradientNorm < 0.0 || mu < 0.0 || gamma < 0.0)
    {
        return {};
    }

    const double positiveLower = DownMul(mu, s);
    const double positiveUpper = internal::F1UpMul(mu, s);
    const double s2Lower = DownMul(s, s);
    const double s2Upper = internal::F1UpMul(s, s);
    const double s3Lower = DownMul(s2Lower, s);
    const double s3Upper = internal::F1UpMul(s2Upper, s);
    const double linearLower = DownMul(4.0, gradientNorm);
    const double linearUpper = internal::F1UpMul(4.0, gradientNorm);
    const double quadraticLower = DownMul(DownMul(4.0, gamma), s2Lower);
    const double quadraticUpper = internal::F1UpMul(internal::F1UpMul(4.0, gamma), s2Upper);
    const double cubicLower = DownMul(DownMul(6.0, gamma), s3Lower);
    const double cubicUpper = internal::F1UpMul(internal::F1UpMul(6.0, gamma), s3Upper);
    const double negativeLower = DownAdd(linearLower, DownAdd(quadraticLower, cubicLower));
    const double negativeUpper =
        internal::F1UpAdd(linearUpper, internal::F1UpAdd(quadraticUpper, cubicUpper));
    const double lower = DownSub(positiveLower, negativeUpper);
    const double upper = UpSub(positiveUpper, negativeLower);

    if (!std::isfinite(lower) || !std::isfinite(upper))
    {
        return {};
    }

    return {lower, upper};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<double> F1Radius(double mu, double gradientNorm, double gamma) {
    if (!std::isfinite(mu) || !(mu > 0.0) || !std::isfinite(gradientNorm) || gradientNorm < 0.0 ||
        !std::isfinite(gamma) || gamma < 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1RelaxationBoundUnavailable,
            "F1 certificate: the radius inputs must be finite with mu > 0 and Gamma >= 0"));
    }

    if (gradientNorm == 0.0)
    {
        return 0.0;
    }

    if (gamma == 0.0)
    {
        const double root =
            internal::HessianBuildDivUp(internal::HessianBuildMulUp(4.0, gradientNorm), mu);

        if (!std::isfinite(root))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kF1RelaxationBoundUnavailable,
                            "F1 certificate: the zero-curvature radius is non-finite"));
        }

        return root;
    }

    // f maximizes at sStar from f'(s) = mu - 8 Gamma s - 18 Gamma s^2 = 0.
    // The stable form 2 mu / (sqrt(64 Gamma^2 + 72 Gamma mu) + 8 Gamma)
    // avoids cancellation; the exact value is only a starting point for the
    // outward bracket search below.
    const double discriminant = std::sqrt(64.0 * gamma * gamma + 72.0 * gamma * mu);
    const double denominator = discriminant + 8.0 * gamma;
    const double sStar = denominator > 0.0 ? 2.0 * mu / denominator : 0.0;
    double high = 0.0;

    if (std::isfinite(sStar) && sStar > 0.0)
    {
        double upward = sStar;
        double downward = sStar;

        for (int offset = 0; offset < 64 && !(high > 0.0); ++offset)
        {
            if (offset > 0)
            {
                upward = std::nextafter(upward, std::numeric_limits<double>::infinity());
                downward = std::nextafter(downward, 0.0);
            }

            if (RadiusBracketBounds(upward, gradientNorm, mu, gamma).lower > 0.0)
            {
                high = upward;
                break;
            }

            if (downward > 0.0 &&
                RadiusBracketBounds(downward, gradientNorm, mu, gamma).lower > 0.0)
            {
                high = downward;
                break;
            }
        }
    }

    if (!(high > 0.0) || !std::isfinite(high))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1RelaxationBoundUnavailable,
                        "F1 certificate: the orbital gradient is too large for a certified radius "
                        "(||g|| = " +
                            FormatNumber(gradientNorm) + ", mu = " + FormatNumber(mu) +
                            ", Gamma = " + FormatNumber(gamma) + ")"));
    }

    double low = 0.0;

    for (int iteration = 0; iteration < 200; ++iteration)
    {
        const double middle = 0.5 * (low + high);

        if (middle == low || middle == high)
        {
            break;
        }

        const RadiusBracketEnclosure enclosure =
            RadiusBracketBounds(middle, gradientNorm, mu, gamma);

        if (enclosure.lower > 0.0)
        {
            high = middle;
        } else if (enclosure.upper < 0.0)
        {
            low = middle;
        } else
        {
            break;
        }
    }

    return high;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<double> ComputeF1RelaxationEnergyUpper(
    const Eigen::MatrixXd& hessian,
    const Eigen::VectorXd& gradientVector,
    double gradientNorm,
    double mu,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    double gamma,
    double radius) {
    if (gradientNorm == 0.0)
    {
        return 0.0;
    }

    if (!std::isfinite(radius) || radius < 0.0)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1RelaxationBoundUnavailable,
                        "F1 certificate: the relaxation bound received an invalid radius"));
    }

    double basicBound = 0.0;

    if (gamma <= 0.0)
    {
        const double sStar = 2.0 * gradientNorm / mu;
        basicBound = BasicIntegrandUpper(sStar, gradientNorm, mu, gamma);
    } else
    {
        const double sMin = (std::sqrt(gamma * gamma + gamma * mu) - gamma) / (6.0 * gamma);
        const double upper = std::min(sMin, radius);
        double maximumPoint = upper;

        if (upper > 0.0)
        {
            const IntegrandDerivativeEnclosure atUpper =
                BasicIntegrandDerivativeBounds(upper, gradientNorm, mu, gamma);

            if (!(atUpper.lower > 0.0))
            {
                double low = 0.0;
                double high = upper;

                for (int iteration = 0; iteration < 200; ++iteration)
                {
                    const double middle = 0.5 * (low + high);

                    if (middle == low || middle == high)
                    {
                        maximumPoint = middle;
                        break;
                    }

                    const IntegrandDerivativeEnclosure enclosure =
                        BasicIntegrandDerivativeBounds(middle, gradientNorm, mu, gamma);

                    if (enclosure.lower > 0.0)
                    {
                        low = middle;
                    } else if (enclosure.upper < 0.0)
                    {
                        high = middle;
                    } else
                    {
                        maximumPoint = middle;
                        break;
                    }

                    maximumPoint = 0.5 * (low + high);
                }
            }
        }

        basicBound = BasicIntegrandUpper(maximumPoint, gradientNorm, mu, gamma);
    }

    const Eigen::PartialPivLU<Eigen::MatrixXd> lu(hessian);
    const Eigen::VectorXd z = lu.solve(gradientVector);
    const Eigen::VectorXd residual = hessian * z - gradientVector;
    const Eigen::VectorXd hessianZ = hessian * z;
    const internal::VectorError hessianZError =
        internal::ProductErrorVector(hessian,
                                     internal::ZeroError(hessian.rows(), hessian.cols()),
                                     z,
                                     Eigen::VectorXd::Zero(z.size()),
                                     static_cast<std::uint64_t>(hessian.cols()));

    if (!hessianZError.valid || hessianZError.component.size() != z.size())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1RelaxationBoundUnavailable,
                        "F1 certificate: the relaxation residual error envelope is invalid"));
    }

    const double subtractionRounding = internal::HessianBuildGammaUp(1);
    const double subnormalAllowance = std::nextafter(0.0, std::numeric_limits<double>::infinity());
    double zHzUpper = 0.0;
    double zResidualUpper = 0.0;
    double residualSquaresUpper = 0.0;

    for (Eigen::Index index = 0; index < z.size(); ++index)
    {
        const double zMagnitude = std::abs(z(index));
        const double hessianZMagnitude =
            internal::HessianBuildAddUp(std::abs(hessianZ(index)), hessianZError.component(index));
        const double residualRounding = internal::HessianBuildAddUp(
            internal::HessianBuildMulUp(
                subtractionRounding,
                internal::HessianBuildAddUp(std::abs(hessianZ(index)),
                                            std::abs(gradientVector(index)))),
            internal::HessianBuildMulUp(3.0, subnormalAllowance));
        const double residualMagnitude = internal::HessianBuildAddUp(
            std::abs(residual(index)),
            internal::HessianBuildAddUp(hessianZError.component(index), residualRounding));
        zHzUpper = internal::HessianBuildAddUp(
            zHzUpper, internal::HessianBuildMulUp(zMagnitude, hessianZMagnitude));
        zResidualUpper = internal::HessianBuildAddUp(
            zResidualUpper, internal::HessianBuildMulUp(zMagnitude, residualMagnitude));
        residualSquaresUpper = internal::HessianBuildAddUp(
            residualSquaresUpper,
            internal::HessianBuildMulUp(residualMagnitude, residualMagnitude));
    }

    const double quadraticInner = internal::HessianBuildAddUp(
        internal::HessianBuildAddUp(zHzUpper, internal::HessianBuildMulUp(2.0, zResidualUpper)),
        internal::HessianBuildDivUp(residualSquaresUpper, mu));
    const double quadratic = internal::HessianBuildMulUp(4.0, quadraticInner);
    const double radius2Upper = internal::F1UpMul(radius, radius);
    const double radius3Upper = internal::F1UpMul(radius2Upper, radius);
    const double radius4Upper = internal::F1UpMul(radius2Upper, radius2Upper);
    const double gradientPlusGamma = internal::HessianBuildAddUp(
        internal::HessianBuildMulUp(4.0, gradientNorm), internal::HessianBuildMulUp(4.0, gamma));
    double refinedBound = internal::HessianBuildAddUp(
        quadratic, internal::HessianBuildMulUp(gradientPlusGamma, radius3Upper));
    refinedBound = internal::HessianBuildAddUp(
        refinedBound,
        internal::HessianBuildMulUp(internal::HessianBuildMulUp(6.0, gamma), radius4Upper));

    if (!std::isfinite(basicBound) || !std::isfinite(refinedBound))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1RelaxationBoundUnavailable,
                                           "F1 certificate: the relaxation bound is non-finite"));
    }

    return std::max(0.0, std::min(basicBound, refinedBound));
}

double ComputeF1EnergyRoundingBound(const F1Midpoint& midpoint) {
    const std::size_t n = midpoint.n;
    const Eigen::VectorXd densityVector = Vectorise(midpoint.densityOrth);
    const Eigen::VectorXd absoluteDensity = densityVector.cwiseAbs();
    const Eigen::Index nSigned = static_cast<Eigen::Index>(n);
    const Eigen::Index n2 = nSigned * nSigned;
    double termSum = internal::F1Up(std::abs(midpoint.nuclearRepulsion));
    const double exchangeWeight =
        internal::HessianBuildMulUp(0.5, std::abs(midpoint.exchangeFraction));

    for (std::size_t element = 0; element < n * n; ++element)
    {
        const auto index = static_cast<Eigen::Index>(element);
        const auto row = static_cast<Eigen::Index>(index / nSigned);
        const auto col = static_cast<Eigen::Index>(index % nSigned);
        double absJ = 0.0;
        double absK = 0.0;

        for (Eigen::Index inner = 0; inner < n2; ++inner)
        {
            const double densityMagnitude = std::abs(absoluteDensity(inner));
            absJ = internal::HessianBuildAddUp(
                absJ,
                internal::HessianBuildMulUp(std::abs(midpoint.superCoulomb(index, inner)),
                                            densityMagnitude));
            absK = internal::HessianBuildAddUp(
                absK,
                internal::HessianBuildMulUp(std::abs(midpoint.superExchange(index, inner)),
                                            densityMagnitude));
        }

        const double coreTerm =
            internal::HessianBuildMulUp(2.0, std::abs(midpoint.coreOrth(row, col)));
        const double inner =
            internal::HessianBuildAddUp(internal::HessianBuildAddUp(coreTerm, absJ),
                                        internal::HessianBuildMulUp(exchangeWeight, absK));
        const double term = internal::HessianBuildMulUp(
            internal::HessianBuildMulUp(0.5, std::abs(absoluteDensity(index))), inner);
        termSum = internal::HessianBuildAddUp(termSum, term);
    }

    return internal::HessianBuildMulUp(internal::F1GammaRounding(3 * n * n + 16), termSum);
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::vector<std::string> ComputeInputDigests(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet,
                                             const qcx::scf::ScfGradientReference& reference,
                                             const Eigen::MatrixXd& overlap,
                                             const Eigen::MatrixXd& coreHamiltonian,
                                             const F1Midpoint& midpoint,
                                             const qcx::properties::F1CertificateOptions& options) {
    std::vector<std::string> digests;
    digests.push_back("geometry=" + DigestGeometry(molecule));
    digests.push_back("basis=" + DigestBasis(basisSet));
    digests.push_back("overlap=" + DigestMatrix(overlap));
    digests.push_back("core_hamiltonian=" + DigestMatrix(coreHamiltonian));
    digests.push_back("coefficients=" + DigestMatrix(reference.coefficients));
    digests.push_back("density=" + DigestMatrix(reference.density));
    digests.push_back("grid=" + DigestGrid(midpoint, options));
    digests.push_back("builder=" + DigestBuilder(options));

    if (!options.provenance.inputDigest.empty())
    {
        digests.push_back("scf_provenance=" + options.provenance.inputDigest);
    }

    return digests;
}

bool IsValidXcProvenance(const F1XcProvenance& provenance) noexcept {
    return !provenance.intervalProgramVersion.empty() &&
           provenance.transcendentalBackend == "mpfr-directed-v1" &&
           !provenance.transcendentalLibraryVersion.empty() && provenance.precisionBits >= 128U &&
           provenance.correctlyRoundedTranscendentals &&
           provenance.ieeeArithmeticContractVerified && provenance.certificateCapable;
}

bool ComputeInputEnclosureCertified(const F1CertificateRecord& record) noexcept {
    if (!record.referenceModel.has_value())
    {
        return false;
    }

    const F1InputEnclosureLedger& ledger = record.inputLedger;
    const auto finiteNonnegative = [](const std::optional<double>& value) {
        return value.has_value() && std::isfinite(*value) && *value >= 0.0;
    };

    if (!finiteNonnegative(ledger.lambdaMinSLower) || !(*ledger.lambdaMinSLower > 0.0) ||
        !finiteNonnegative(ledger.epsilonXUpper) ||
        !finiteNonnegative(ledger.occupiedFrameErrorUpper) ||
        !finiteNonnegative(ledger.projectorErrorUpper) ||
        !finiteNonnegative(ledger.oneElectronErrorNorm) ||
        !finiteNonnegative(ledger.contractionRoundingNorm) ||
        !finiteNonnegative(ledger.hessianInputErrorNorm))
    {
        return false;
    }

    if (*record.referenceModel == F1ReferenceModel::kRepresentedFp64Inputs)
    {
        if (ledger.eriExactGaussianErrorBound.has_value() ||
            ledger.eriReferenceValues != "represented_fp64")
        {
            return false;
        }
    } else
    {
        if (!finiteNonnegative(ledger.eriExactGaussianErrorBound) ||
            ledger.eriReferenceValues.empty() || ledger.eriReferenceValues == "represented_fp64")
        {
            return false;
        }
    }

    if (record.functional != "hf")
    {
        if (!finiteNonnegative(ledger.aoValueRadiusMax) ||
            !finiteNonnegative(ledger.aoGradientRadiusMax) ||
            !finiteNonnegative(ledger.rhoWidthMax) || !finiteNonnegative(ledger.sigmaWidthMax) ||
            !finiteNonnegative(ledger.xcPotentialErrorNorm) ||
            !finiteNonnegative(ledger.xcActionErrorNorm))
        {
            return false;
        }
    }

    return true;
}

qcx::Result<void> BuildF1XcIntervalSums(const F1Midpoint& midpoint,
                                        const qcx::properties::F1CertificateOptions& options,
                                        double sChordUpper,
                                        internal::F1XcSums& sums) {
    auto scale = internal::MakeF1GeodesicScale(sChordUpper);

    if (!scale.has_value())
    {
        return std::unexpected(scale.error());
    }

    const auto& blocks = midpoint.engine->Grid().Blocks();
    const auto& evaluator = midpoint.engine->Evaluator();
    const std::size_t n = midpoint.n;

    excgrid::RemainderBoundOptions remainderOptions;
    remainderOptions.topOrder = 6;
    remainderOptions.method = excgrid::kRemainderMethodPathJet;

    std::vector<double> values(n, 0.0);
    std::vector<double> gradients(3 * n, 0.0);
    Eigen::VectorXd phi(static_cast<Eigen::Index>(n));
    Eigen::Matrix<double, 3, Eigen::Dynamic> gradPhi(3, static_cast<Eigen::Index>(n));

    for (const excgrid::Block& block : blocks)
    {
        for (std::size_t pointIndex = 0; pointIndex < block.pointCount; ++pointIndex)
        {
            const double weight = block.weights[pointIndex];

            if (weight == 0.0)
            {
                continue;
            }

            evaluator.EvaluateGradients(block.points[pointIndex], values, gradients);

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                phi(static_cast<Eigen::Index>(mu)) = values[mu];

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    gradPhi(static_cast<Eigen::Index>(axis), static_cast<Eigen::Index>(mu)) =
                        gradients[3 * mu + axis];
                }
            }

            const internal::F1PointRadii radii = internal::MakeF1PointRadii(
                phi, gradPhi, midpoint.inverseSquareRoot, midpoint.spinSummedDensityAo, *scale);
            auto accumulated = internal::AccumulateF1XcPoint(options.functional,
                                                             midpoint.engine->Functional(),
                                                             weight,
                                                             radii,
                                                             *scale,
                                                             remainderOptions,
                                                             nullptr,
                                                             sums);

            if (!accumulated.has_value())
            {
                return accumulated;
            }
        }
    }

    return {};
}

} // namespace

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<F1CertificateRecord> CertifyXcCurvature(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basisSet,
                                                    const qcx::scf::ScfGradientReference& reference,
                                                    const Eigen::MatrixXd& overlap,
                                                    const Eigen::MatrixXd& coreHamiltonian,
                                                    const F1CertificateOptions& options) {
    F1CertificateRecord out;
    out.scope = options.scope;
    out.functional = options.functional;
    out.basisName = options.provenance.basisName;
    out.intervalTierVersion = std::string(excgrid::XcIntervalTierVersion());

    if (options.rotationDimensionCeiling == 0 || options.denseEriByteCap == 0 ||
        !std::isfinite(options.curvatureMargin) || options.curvatureMargin < 0.0 ||
        !std::isfinite(options.lowestModeTolerance) || options.lowestModeTolerance <= 0.0 ||
        options.lowestModeMaxIterations == 0 || !std::isfinite(options.stationarityTolerance) ||
        options.stationarityTolerance <= 0.0)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "F1 certificate: the ceilings and iteration caps must be positive and the numeric "
            "margins finite with the tolerances positive"});
    }

    auto fail = [&](const qcx::Error& error) -> qcx::Result<F1CertificateRecord> {
        if (!error.id.empty())
        {
            out.status = F1CertificateStatus::kRefused;
            out.refusalId = std::string(error.id);
            out.refusalMessage = error.message;
            return out;
        }

        return std::unexpected(error);
    };

    // Common metadata available before any model, provenance or reference
    // validation: semantic declarations, the supplied run provenance strings
    // and every digest that can be formed from the represented inputs. Early
    // refusals therefore still carry the canonical common fields instead of
    // empty strings and an empty digest list.
    const F1RunProvenance& runProvenance = options.provenance;
    out.semantics.basisConvention =
        "stored_post_parser_contractions; spherical_renormalized; solid_harmonic_schlegel; "
        "cartesian_plain_2zeta_over_pi_3over4";
    out.semantics.gridSemantics =
        "fixed_represented_nodes_and_weights; dense_unscreened; active_weight_nonzero";
    out.semantics.exactIntegralSemantics =
        "represented_fp64_arrays_exact_dyadic; eri_exact_gaussian_error_bound=null";
    out.semantics.overlapSemantics =
        "represented_fp64_overlap_exact_dyadic; verified_lambda_min_and_inverse_sqrt";
    out.semantics.xcSemantics =
        "excgrid_interval_tier_2; closed_shell_spin_summed; path_jet_top_order_6";
    out.semantics.numericalEnvironment =
        "binary64_rn; no_fast_math; no_reassociation; " + runProvenance.floatingPointMode;
    out.inputProvenance.qcxRevision = runProvenance.qcxRevision;
    out.inputProvenance.excgridRevision = runProvenance.excgridRevision;
    out.inputProvenance.boysRevision = runProvenance.boysRevision;
    out.inputProvenance.compilerAndVersion = runProvenance.compilerAndVersion;
    out.inputProvenance.libmAndVersion = runProvenance.libmAndVersion;
    out.inputProvenance.floatingPointMode = runProvenance.floatingPointMode;
    out.inputProvenance.integralFamilyAndScreen = runProvenance.integralFamilyAndScreen;
    out.inputProvenance.xcMathBackend = runProvenance.xcMathBackend;
    out.inputProvenance.basisDigest = DigestBasis(basisSet);
    out.inputProvenance.geometryDigest = DigestGeometry(molecule);
    out.inputProvenance.overlapDigest = DigestMatrix(overlap);
    out.inputProvenance.densityOrProjectorDigest = DigestMatrix(reference.density);
    const F1Midpoint noGrid;
    out.inputProvenance.gridDigest = DigestGrid(noGrid, options);
    out.inputProvenance.aoValueGradientStreamDigest.clear();
    out.inputProvenance.eriStreamDigest.clear();
    out.gridFingerprint = out.inputProvenance.gridDigest;
    const auto appendDigest = [&out](const char* name, const std::string& value) {
        if (!value.empty())
        {
            out.inputDigests.push_back(std::string(name) + "=" + value);
        }
    };
    appendDigest("geometry", out.inputProvenance.geometryDigest);
    appendDigest("basis", out.inputProvenance.basisDigest);
    appendDigest("overlap", out.inputProvenance.overlapDigest);
    appendDigest("core_hamiltonian", DigestMatrix(coreHamiltonian));
    appendDigest("coefficients", DigestMatrix(reference.coefficients));
    appendDigest("density", out.inputProvenance.densityOrProjectorDigest);
    appendDigest("grid", out.inputProvenance.gridDigest);
    appendDigest("builder", DigestBuilder(options));

    if (!options.referenceModel.has_value())
    {
        return fail(qcx::Refuse(refusal::kF1ReferenceModelMissing,
                                "F1 certificate: the options do not declare a reference model"));
    }

    out.referenceModel = options.referenceModel;
    out.claimString = F1ClaimString(*out.referenceModel);
    out.inputProvenance.referenceModel = out.referenceModel;

    if (*out.referenceModel == F1ReferenceModel::kExactGaussianFiniteBasis)
    {
        return fail(qcx::Refuse(
            refusal::kF1AoEnclosureUnavailable,
            "F1 certificate: the exact finite-basis Gaussian reference requires interval AO, "
            "overlap, one-electron and ERI enclosures that are not implemented"));
    }

    if (runProvenance.qcxRevision.empty() || runProvenance.excgridRevision.empty() ||
        runProvenance.boysRevision.empty() || runProvenance.compilerAndVersion.empty() ||
        runProvenance.libmAndVersion.empty() || runProvenance.floatingPointMode.empty() ||
        runProvenance.integralFamilyAndScreen.empty() || runProvenance.xcMathBackend.empty())
    {
        return fail(
            qcx::Refuse(refusal::kF1InputDigestMissing,
                        "F1 certificate: the represented input provenance metadata is incomplete"));
    }

    if (out.intervalTierVersion.empty())
    {
        return fail(qcx::Refuse(
            refusal::kF1XcIntervalTierMissing,
            "F1 certificate: the linked excgrid library exposes no interval tier version"));
    }

    if (out.intervalTierVersion != internal::kF1IntervalTierVersion)
    {
        return fail(qcx::Refuse(refusal::kF1XcIntervalTierVersionMismatch,
                                "F1 certificate: the runtime excgrid interval tier '" +
                                    out.intervalTierVersion +
                                    "' is not the pinned tier-2 contract"));
    }

    if (!internal::IsSupportedF1Functional(options.functional))
    {
        return fail(qcx::Refuse(refusal::kF1XcIntervalFunctionalUnserved,
                                "F1 certificate: the functional '" + options.functional +
                                    "' does not belong to the closed-shell F1 interval manifest"));
    }

    if (options.provenance.builder != F1BuilderRoute::kDirectExact)
    {
        switch (options.provenance.builder)
        {
        case F1BuilderRoute::kDisk:
            return fail(
                qcx::Refuse(refusal::kF1DiskUnserved,
                            "F1 certificate: disk-backed certificate assembly is not implemented"));
        case F1BuilderRoute::kDevice:
            return fail(qcx::Refuse(
                refusal::kF1DeviceUnserved,
                "F1 certificate: device-backed certificate assembly is not implemented"));
        default:
            return fail(qcx::Refuse(
                refusal::kF1BuilderRouteUnserved,
                "F1 certificate: this J/K builder family is not served by the first F1 slice"));
        }
    }

    if (options.provenance.iterationPrecision == F1IterationPrecision::kFp32)
    {
        if (!IsValidAssemblyBounds(options.provenance.assemblyBounds))
        {
            return fail(qcx::Refuse(
                refusal::kF1IterationBuilderBoundMissing,
                "F1 certificate: the fp32 iteration lane supplied no finite certified J/K and XC "
                "assembly bounds"));
        }

        out.jkFockAssemblyErrorUpper = options.provenance.assemblyBounds.jkFockFrobeniusUpper;
        out.xcFockAssemblyErrorUpper = options.provenance.assemblyBounds.xcFockFrobeniusUpper;
        out.jkEnergyAssemblyErrorUpper = options.provenance.assemblyBounds.jkEnergyUpper;
        out.xcEnergyAssemblyErrorUpper = options.provenance.assemblyBounds.xcEnergyUpper;
    } else if (options.provenance.iterationPrecision != F1IterationPrecision::kFp64)
    {
        return fail(
            qcx::Refuse(refusal::kF1IterationBuilderBoundMissing,
                        "F1 certificate: the iteration precision label is not fp64 or fp32"));
    }

    if (options.functional != "hf" && options.xcScreeningTolerance != 0.0)
    {
        return fail(qcx::Refuse(
            refusal::kF1XcScreenedGridUnserved,
            "F1 certificate: the first F1 interval pass requires the full unscreened certificate "
            "grid"));
    }

    auto validated = ValidateF1Inputs(molecule, basisSet, reference, overlap, coreHamiltonian);

    if (!validated.has_value())
    {
        return fail(validated.error());
    }

    auto midpointResult =
        BuildF1Midpoint(molecule, basisSet, reference, overlap, coreHamiltonian, options);

    if (!midpointResult.has_value())
    {
        return fail(midpointResult.error());
    }

    const F1Midpoint& midpoint = *midpointResult;

    out.inputDigests = ComputeInputDigests(
        molecule, basisSet, reference, overlap, coreHamiltonian, midpoint, options);
    out.gridFingerprint = DigestGrid(midpoint, options);
    out.inputProvenance.referenceModel = out.referenceModel;
    out.inputProvenance.basisDigest = DigestBasis(basisSet);
    out.inputProvenance.geometryDigest = DigestGeometry(molecule);
    out.inputProvenance.gridDigest = out.gridFingerprint;
    out.inputProvenance.aoValueGradientStreamDigest = midpoint.aoStreamDigest;
    out.inputProvenance.overlapDigest = DigestMatrix(overlap);
    out.inputProvenance.eriStreamDigest = midpoint.eriStreamDigest;
    out.inputProvenance.densityOrProjectorDigest = DigestMatrix(reference.density);
    out.inputProvenance.qcxRevision = runProvenance.qcxRevision;
    out.inputProvenance.excgridRevision = runProvenance.excgridRevision;
    out.inputProvenance.boysRevision = runProvenance.boysRevision;
    out.inputProvenance.compilerAndVersion = runProvenance.compilerAndVersion;
    out.inputProvenance.libmAndVersion = runProvenance.libmAndVersion;
    out.inputProvenance.floatingPointMode = runProvenance.floatingPointMode;
    out.inputProvenance.integralFamilyAndScreen = runProvenance.integralFamilyAndScreen;
    out.inputProvenance.xcMathBackend = runProvenance.xcMathBackend;

    if (out.inputProvenance.basisDigest.empty() || out.inputProvenance.geometryDigest.empty() ||
        out.inputProvenance.gridDigest.empty() ||
        out.inputProvenance.aoValueGradientStreamDigest.empty() ||
        out.inputProvenance.overlapDigest.empty() || out.inputProvenance.eriStreamDigest.empty() ||
        out.inputProvenance.densityOrProjectorDigest.empty())
    {
        return fail(
            qcx::Refuse(refusal::kF1InputDigestMissing,
                        "F1 certificate: a represented input stream digest could not be formed"));
    }

    out.inputLedger = midpoint.inputLedger;
    out.inputLedger.eriExactGaussianErrorBound = std::nullopt;
    out.inputLedger.eriReferenceValues = "represented_fp64";
    out.inputEnclosureCertified = false;
    out.projectorPath.overlapMinEigenvalueLower = out.inputLedger.lambdaMinSLower;
    out.projectorPath.overlapInverseSqrtResidualUpper = out.inputLedger.epsilonXUpper;
    out.projectorPath.occupiedProjectorResidualUpper = out.inputLedger.projectorErrorUpper;
    out.densityProjectorDifferenceUpper = midpoint.frame.densityProjectorDifferenceUpper;

    auto orbitalResult = BuildF1OrbitalHessian(midpoint, options);

    if (!orbitalResult.has_value())
    {
        return fail(orbitalResult.error());
    }

    const F1OrbitalHessian& orbital = *orbitalResult;
    out.hessianBuildErrorUpper = orbital.hessianBuildErrorUpper;
    out.hessianEnvelope = orbital.envelope;
    out.hessianEnvelopeAvailable = true;
    out.hessianBuildEnvelopeCertified = orbital.envelope.allTermsCertified;
    out.projectorPath.occupiedRank = midpoint.o;
    out.projectorPath.proofVersion = "geodesic-path-v1";

    if (!out.inputLedger.occupiedFrameErrorUpper.has_value() ||
        !out.inputLedger.projectorErrorUpper.has_value() ||
        !out.inputLedger.epsilonXUpper.has_value())
    {
        return fail(
            qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                        "F1 certificate: required frame input radii are missing from the ledger"));
    }

    double hessianInputError = internal::HessianBuildAddUp(
        midpoint.frame.densityProjectorDifferenceUpper,
        internal::HessianBuildAddUp(*out.inputLedger.occupiedFrameErrorUpper,
                                    *out.inputLedger.projectorErrorUpper));
    hessianInputError =
        internal::HessianBuildAddUp(hessianInputError, *out.inputLedger.epsilonXUpper);

    if (midpoint.hasXc)
    {
        if (!out.inputLedger.aoValueRadiusMax.has_value() ||
            !out.inputLedger.aoGradientRadiusMax.has_value() ||
            !out.inputLedger.rhoWidthMax.has_value() || !out.inputLedger.sigmaWidthMax.has_value())
        {
            return fail(qcx::Refuse(
                refusal::kF1HessianBuildBoundMissing,
                "F1 certificate: required AO or density input radii are missing from the ledger"));
        }

        hessianInputError =
            internal::HessianBuildAddUp(hessianInputError, *out.inputLedger.aoValueRadiusMax);
        hessianInputError =
            internal::HessianBuildAddUp(hessianInputError, *out.inputLedger.aoGradientRadiusMax);
        hessianInputError =
            internal::HessianBuildAddUp(hessianInputError, *out.inputLedger.rhoWidthMax);
        hessianInputError =
            internal::HessianBuildAddUp(hessianInputError, *out.inputLedger.sigmaWidthMax);
    }

    if (!std::isfinite(hessianInputError))
    {
        return fail(qcx::Refuse(refusal::kF1HessianBuildBoundMissing,
                                "F1 certificate: the Hessian input error norm is non-finite"));
    }

    out.inputLedger.hessianInputErrorNorm = hessianInputError;

    if (orbital.xcPotentialErrorAvailable && std::isfinite(orbital.xcPotentialErrorUpper) &&
        orbital.xcPotentialErrorUpper >= 0.0)
    {
        out.inputLedger.xcPotentialErrorNorm = orbital.xcPotentialErrorUpper;
    }

    out.inputEnclosureCertified = ComputeInputEnclosureCertified(out);

    if (!std::isfinite(out.hessianBuildErrorUpper) || out.hessianBuildErrorUpper < 0.0)
    {
        return fail(qcx::Refuse(
            refusal::kF1HessianBuildBoundMissing,
            "F1 certificate: the fp64 midpoint Hessian lacks a finite certified construction "
            "envelope"));
    }

    if (!out.hessianBuildEnvelopeCertified)
    {
        return fail(qcx::Refuse(
            refusal::kF1HessianBuildBoundMissing,
            "F1 certificate: the assembled-Hessian build envelope is incomplete at term '" +
                orbital.hessianBuildMissingTerm +
                "'; certified ERI, overlap inverse-square-root, AO, input-point and XC action "
                "propagation enclosures are not yet complete"));
    }

    qcx::scf::CurvatureCertificateOptions curvatureOptions;
    curvatureOptions.dimensionCeiling = options.rotationDimensionCeiling;
    curvatureOptions.margin = options.curvatureMargin;
    curvatureOptions.lowestModeTolerance = options.lowestModeTolerance;
    curvatureOptions.lowestModeMaxIterations = options.lowestModeMaxIterations;
    curvatureOptions.allowConditionalDavidson = options.allowConditionalDavidson;
    auto curvature = qcx::scf::CertifyCurvature(orbital.symmetricHessian, curvatureOptions);

    if (!curvature.has_value())
    {
        if (!curvature.error().id.empty())
        {
            return fail(qcx::Refuse(refusal::kF1CurvatureCertificateUnavailable,
                                    curvature.error().message));
        }

        return fail(curvature.error());
    }

    out.muLower = internal::HessianBuildSubDown(curvature->muLowerForRepresentedMatrix,
                                                out.hessianBuildErrorUpper);

    if (curvature->kind == qcx::scf::CurvatureCertificateKind::kConditionalDavidson)
    {
        out.muCertificateKind = F1MuCertificateKind::kConditionalDavidson;
        return fail(qcx::Refuse(
            refusal::kF1MuConditionalNotAllowed,
            "F1 certificate: a conditional lowest-mode estimate is not a certified production "
            "curvature bound"));
    } else
    {
        // The inertia certificate of the represented matrix reduced by the
        // Hessian-construction Weyl envelope above.
        out.muCertificateKind = F1MuCertificateKind::kCertifiedWeyl;
    }

    if (!(out.muLower > 0.0) || !std::isfinite(out.muLower))
    {
        return fail(qcx::Refuse(
            refusal::kF1MuNotPositive,
            "F1 certificate: the certified lower bound on the occupied-virtual Hessian is "
            "non-positive"));
    }

    out.gammaJkUpper = orbital.gammaJkUpper;

    if (!std::isfinite(out.gammaJkUpper) || out.gammaJkUpper < 0.0)
    {
        return fail(qcx::Refuse(refusal::kF1GammaJkInvalid,
                                "F1 certificate: the J/K Gamma bound is invalid"));
    }

    auto initialRadius = F1Radius(out.muLower, orbital.gradientNorm, out.gammaJkUpper);

    if (!initialRadius.has_value())
    {
        return fail(initialRadius.error());
    }

    const double sBoxChordUpper = *initialRadius;
    auto sBoxScale = internal::MakeF1GeodesicScale(sBoxChordUpper);

    if (!sBoxScale.has_value())
    {
        return fail(sBoxScale.error());
    }

    out.projectorPath.sChordUpper = sBoxChordUpper;
    out.projectorPath.geodesicLengthUpper = sBoxScale->geodesicLengthUpper;
    out.sBox = sBoxScale->geodesicLengthUpper;

    internal::F1XcSums xcSums;

    if (options.functional != "hf" && sBoxChordUpper > 0.0)
    {
        auto accumulated = BuildF1XcIntervalSums(midpoint, options, sBoxChordUpper, xcSums);

        if (!accumulated.has_value())
        {
            out.pathJetPoints = xcSums.pathJetPoints;
            out.fallbackPoints = xcSums.fallbackPoints;
            out.refusedPoints = xcSums.refusedPoints;
            out.fp64EvaluationErrorUpper = internal::HessianBuildAddUp(
                out.fp64EvaluationErrorUpper, xcSums.pointEnergyEvaluationUpper);
            return fail(accumulated.error());
        }

        out.xcC3Upper = internal::HessianBuildDivUp(
            internal::HessianBuildDivUp(xcSums.c3Numerator, sBoxChordUpper), sBoxChordUpper);
        out.xcC2Upper = internal::HessianBuildDivUp(
            internal::HessianBuildDivUp(xcSums.c2Numerator, sBoxChordUpper), sBoxChordUpper);
        out.xcCurvatureUpper = internal::HessianBuildAddUp(out.xcC3Upper, out.xcC2Upper);
        out.pathJetPoints = xcSums.pathJetPoints;
        out.fallbackPoints = xcSums.fallbackPoints;
        out.refusedPoints = xcSums.refusedPoints;
        out.fp64EvaluationErrorUpper = internal::HessianBuildAddUp(
            out.fp64EvaluationErrorUpper, xcSums.pointEnergyEvaluationUpper);
        out.fp64EvaluationErrorUpper = internal::HessianBuildAddUp(
            out.fp64EvaluationErrorUpper,
            internal::HessianBuildMulUp(internal::F1GammaRounding(4 * xcSums.livePoints + 16),
                                        xcSums.energyMagnitudeSum));

        if (!std::isfinite(out.xcC3Upper) || !std::isfinite(out.xcC2Upper) ||
            !std::isfinite(out.xcCurvatureUpper) || out.xcC3Upper < 0.0 || out.xcC2Upper < 0.0)
        {
            return fail(qcx::Refuse(
                refusal::kF1XcIntervalBoxNonfinite,
                "F1 certificate: the XC curvature sums are non-finite or sign-invalid"));
        }
    }

    if (!(out.xcCurvatureUpper < out.muLower))
    {
        return fail(qcx::Refuse(
            refusal::kF1XcCurvatureExceedsMu,
            "F1 certificate: the XC curvature remainder is not strictly below muLower"));
    }

    out.xcToMuRatio = internal::HessianBuildDivUp(out.xcCurvatureUpper, out.muLower);
    out.productionMarginPassed =
        internal::HessianBuildMulUp(2.0, out.xcCurvatureUpper) <= out.muLower;

    if (options.requireProductionMargin && !out.productionMarginPassed)
    {
        return fail(qcx::Refuse(
            refusal::kF1XcCurvatureProductionMargin,
            "F1 certificate: C_xc is below mu but exceeds the required mu/2 production margin"));
    }

    out.gammaUpper = internal::HessianBuildAddUp(out.gammaJkUpper, out.xcCurvatureUpper);
    auto finalRadius = F1Radius(out.muLower, orbital.gradientNorm, out.gammaUpper);

    if (!finalRadius.has_value())
    {
        return fail(finalRadius.error());
    }

    out.s1 = *finalRadius;

    if (!(out.s1 <= sBoxChordUpper))
    {
        return fail(qcx::Refuse(
            refusal::kF1XcCurvatureRadiusNotMonotone,
            "F1 certificate: the final radius exceeds the radius used to evaluate the XC box"));
    }

    out.fp64EvaluationErrorUpper = internal::HessianBuildAddUp(
        out.fp64EvaluationErrorUpper, ComputeF1EnergyRoundingBound(midpoint));

    if (!std::isfinite(out.fp64EvaluationErrorUpper) || out.fp64EvaluationErrorUpper < 0.0)
    {
        return fail(
            qcx::Refuse(refusal::kF1RelaxationBoundUnavailable,
                        "F1 certificate: the fp64 evaluation error envelope is non-finite"));
    }

    auto energy = ComputeF1RelaxationEnergyUpper(orbital.symmetricHessian,
                                                 orbital.gradientVector,
                                                 orbital.gradientNorm,
                                                 out.muLower,
                                                 out.gammaUpper,
                                                 out.s1);

    if (!energy.has_value())
    {
        return fail(energy.error());
    }

    out.relaxationErrorUpper = *energy;
    out.densityErrorUpper = internal::HessianBuildMulUp(internal::F1Up(2.0 * kSqrtTwo), out.s1);
    out.energyErrorUpper =
        internal::HessianBuildAddUp(out.relaxationErrorUpper, out.fp64EvaluationErrorUpper);
    out.inputEnclosureCertified = ComputeInputEnclosureCertified(out);

    if (options.functional != "hf" &&
        (!out.xcProvenance.has_value() || !IsValidXcProvenance(*out.xcProvenance)))
    {
        return fail(qcx::Refuse(
            refusal::kF1XcMathBackendUnverified,
            "F1 certificate: the linked excgrid result does not prove the strict XC backend "
            "contract"));
    }

    if (!out.inputEnclosureCertified)
    {
        return fail(qcx::Refuse(
            refusal::kF1InputEnclosureIncomplete,
            "F1 certificate: the input-enclosure ledger is incomplete for an offered record"));
    }

    out.status = options.scope == F1CertificateScope::kDeclaredTables
                     ? F1CertificateStatus::kPrototype
                     : F1CertificateStatus::kOffered;
    return out;
}

namespace {

std::string JsonEscape(std::string_view text) {
    std::string escaped;
    escaped.reserve(text.size() + 8);

    for (const char character : text)
    {
        switch (character)
        {
        case '\"':
            escaped += "\\\"";
            break;
        case '\\':
            escaped += "\\\\";
            break;
        case '\b':
            escaped += "\\b";
            break;
        case '\f':
            escaped += "\\f";
            break;
        case '\n':
            escaped += "\\n";
            break;
        case '\r':
            escaped += "\\r";
            break;
        case '\t':
            escaped += "\\t";
            break;
        default:

            if (static_cast<unsigned char>(character) < 0x20U)
            {
                char buffer[7] = {};
                std::snprintf(buffer,
                              sizeof(buffer),
                              "\\u%04x",
                              static_cast<unsigned int>(static_cast<unsigned char>(character)));
                escaped += buffer;
            } else
            {
                escaped += character;
            }

            break;
        }
    }

    return escaped;
}

std::string JsonString(std::string_view text) {
    return "\"" + JsonEscape(text) + "\"";
}

std::string JsonNumber(double value) {
    if (!std::isfinite(value))
    {
        return "";
    }

    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

bool ValidStatus(F1CertificateStatus status) noexcept {
    return status == F1CertificateStatus::kOffered || status == F1CertificateStatus::kRefused ||
           status == F1CertificateStatus::kPrototype;
}

bool ValidScope(F1CertificateScope scope) noexcept {
    return scope == F1CertificateScope::kDeclaredTables || scope == F1CertificateScope::kQcxModel;
}

bool ValidMuKind(F1MuCertificateKind kind) noexcept {
    return kind == F1MuCertificateKind::kCertifiedInertia ||
           kind == F1MuCertificateKind::kCertifiedWeyl ||
           kind == F1MuCertificateKind::kConditionalDavidson;
}

std::string StatusName(F1CertificateStatus status) {
    switch (status)
    {
    case F1CertificateStatus::kOffered:
        return "offered";
    case F1CertificateStatus::kRefused:
        return "refused";
    case F1CertificateStatus::kPrototype:
        return "prototype";
    }

    return "";
}

std::string ScopeName(F1CertificateScope scope) {
    switch (scope)
    {
    case F1CertificateScope::kDeclaredTables:
        return "declared_tables";
    case F1CertificateScope::kQcxModel:
        return "qcx_model";
    }

    return "";
}

std::string MuKindName(F1MuCertificateKind kind) {
    switch (kind)
    {
    case F1MuCertificateKind::kCertifiedInertia:
        return "certified_inertia";
    case F1MuCertificateKind::kCertifiedWeyl:
        return "certified_weyl";
    case F1MuCertificateKind::kConditionalDavidson:
        return "conditional_davidson";
    }

    return "";
}

struct JsonObjectWriter {
    std::string text = "{";
    bool first = true;
    bool failed = false;
    std::string failure;

    void Raw(const std::string& member) {
        if (!first)
        {
            text.push_back(',');
        }

        first = false;
        text += member;
    }

    void Fail(const std::string& message) {
        if (!failed)
        {
            failed = true;
            failure = message;
        }
    }

    void String(const char* key, std::string_view value) {
        Raw(JsonString(key) + ":" + JsonString(value));
    }

    void Number(const char* key, double value) {
        if (!std::isfinite(value))
        {
            Fail(std::string("non-finite numeric field ") + key);
            return;
        }

        Raw(JsonString(key) + ":" + JsonNumber(value));
    }

    void OptionalNumber(const char* key, const std::optional<double>& value) {
        if (value.has_value())
        {
            Number(key, *value);
        }
    }

    void Bool(const char* key, bool value) {
        Raw(JsonString(key) + ":" + (value ? "true" : "false"));
    }

    void UInt(const char* key, std::size_t value) {
        Raw(JsonString(key) + ":" + std::to_string(value));
    }

    void Flag(const char* key) {
        Raw(JsonString(key) + ":true");
    }

    void Null(const char* key) {
        Raw(JsonString(key) + ":null");
    }

    void Object(const char* key, const JsonObjectWriter& object) {
        if (object.failed)
        {
            Fail(object.failure);
            return;
        }

        Raw(JsonString(key) + ":" + object.text + "}");
    }

    std::string Finish() {
        text.push_back('}');
        return text;
    }
};

} // namespace

std::string F1ReferenceModelName(F1ReferenceModel model) {
    switch (model)
    {
    case F1ReferenceModel::kRepresentedFp64Inputs:
        return "represented_fp64_inputs_v1";
    case F1ReferenceModel::kExactGaussianFiniteBasis:
        return "exact_finite_basis_gaussian";
    }

    return "";
}

std::string F1ClaimString(F1ReferenceModel model) {
    switch (model)
    {
    case F1ReferenceModel::kRepresentedFp64Inputs:
        return "represented_fp64_inputs";
    case F1ReferenceModel::kExactGaussianFiniteBasis:
        return "exact_finite_basis_gaussian";
    }

    return "";
}

qcx::Result<std::string> TryF1CertificateRecordToJson(const F1CertificateRecord& record) {
    const auto invalid = [](const std::string& message) {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "F1 certificate JSON: " + message});
    };

    if (!ValidStatus(record.status))
    {
        return invalid("unknown certificate status");
    }

    if (!ValidScope(record.scope))
    {
        return invalid("unknown certificate scope");
    }

    if (!ValidMuKind(record.muCertificateKind))
    {
        return invalid("unknown mu_certificate_kind");
    }

    if (record.referenceModel.has_value() && F1ReferenceModelName(*record.referenceModel).empty())
    {
        return invalid("unknown reference_model enum value");
    }

    if (record.inputProvenance.referenceModel.has_value() &&
        F1ReferenceModelName(*record.inputProvenance.referenceModel).empty())
    {
        return invalid("unknown input provenance reference_model enum value");
    }

    const bool refused = record.status == F1CertificateStatus::kRefused;

    if (!record.referenceModel.has_value() && !record.claimString.empty())
    {
        return invalid("claim_string must be empty when reference_model is absent");
    }

    if (record.intervalTierVersion != internal::kF1IntervalTierVersion)
    {
        return invalid("interval_tier_version does not match the certified excgrid tier");
    }

    if (record.referenceModel.has_value() && !record.inputProvenance.referenceModel.has_value())
    {
        return invalid("input provenance reference_model is missing");
    }

    if (record.referenceModel.has_value() &&
        record.claimString != F1ClaimString(*record.referenceModel))
    {
        return invalid("claim_string does not match reference_model");
    }

    if (!record.referenceModel.has_value() && record.inputProvenance.referenceModel.has_value())
    {
        return invalid("input provenance reference_model is set without a selected model");
    }

    if (record.referenceModel.has_value() && record.inputProvenance.referenceModel.has_value() &&
        *record.referenceModel != *record.inputProvenance.referenceModel)
    {
        return invalid("input provenance reference_model disagrees with the selected model");
    }

    if (record.xcProvenance.has_value() && !IsValidXcProvenance(*record.xcProvenance))
    {
        return invalid("xcProvenance is present but does not meet the strict backend contract");
    }

    if (record.xcProvenance.has_value() &&
        record.xcProvenance->intervalProgramVersion != record.intervalTierVersion)
    {
        return invalid(
            "xcProvenance interval program version disagrees with interval_tier_version");
    }

    if (record.functional == "hf" && record.xcProvenance.has_value())
    {
        return invalid("an HF record must not carry XC provenance");
    }

    if (refused)
    {
        if (record.refusalId.empty() || record.refusalMessage.empty())
        {
            return invalid("a refused record requires a refusal_id and refusal_message");
        }
    } else if (!record.refusalId.empty() || !record.refusalMessage.empty())
    { return invalid("a non-refused record must have empty refusal fields"); }

    if (record.status == F1CertificateStatus::kOffered &&
        record.scope != F1CertificateScope::kQcxModel)
    {
        return invalid("an offered record requires the qcx_model scope");
    }

    if (record.status == F1CertificateStatus::kPrototype &&
        record.scope != F1CertificateScope::kDeclaredTables)
    {
        return invalid("a prototype record requires the declared_tables scope");
    }

    if (!refused)
    {
        if (!record.referenceModel.has_value())
        {
            return invalid("an offered record requires an explicit reference model");
        }

        if (*record.referenceModel != F1ReferenceModel::kRepresentedFp64Inputs)
        {
            return invalid("Model A success serialization is not supported");
        }

        if (record.muCertificateKind == F1MuCertificateKind::kConditionalDavidson)
        {
            return invalid("an offered record cannot use a conditional curvature estimate");
        }

        if (!record.hessianEnvelopeAvailable || !record.hessianBuildEnvelopeCertified ||
            !record.hessianEnvelope.allTermsCertified)
        {
            return invalid("an offered record requires a certified Hessian envelope");
        }

        if (record.claimString.empty() || record.inputDigests.empty() ||
            record.gridFingerprint.empty())
        {
            return invalid("an offered record requires claim, digests and grid fingerprint");
        }

        if (!ComputeInputEnclosureCertified(record) || !record.inputEnclosureCertified)
        {
            return invalid("an offered record requires a complete certified input enclosure");
        }

        if (record.functional != "hf" && !record.xcProvenance.has_value())
        {
            return invalid("an offered XC record requires verified strict XC provenance");
        }

        if (record.refusedPoints != 0U)
        {
            return invalid("an offered record requires zero refused grid points");
        }

        const F1ProjectorPathEvidence& path = record.projectorPath;

        if (!path.sChordUpper.has_value() || !path.geodesicLengthUpper.has_value() ||
            !path.overlapMinEigenvalueLower.has_value() ||
            !path.overlapInverseSqrtResidualUpper.has_value() ||
            !path.occupiedProjectorResidualUpper.has_value() || !path.occupiedRank.has_value() ||
            path.proofVersion.empty())
        {
            return invalid("an offered record requires a complete projector_path proof");
        }

        if (!(record.muLower > 0.0) || !(record.xcCurvatureUpper < record.muLower) ||
            !record.productionMarginPassed)
        {
            return invalid("an offered record requires positive mu, C_xc < mu and the margin");
        }
    }

    JsonObjectWriter writer;
    writer.String("schema", "qcx.f1-certificate.v1");

    if (record.referenceModel.has_value())
    {
        writer.String("reference_model", F1ReferenceModelName(*record.referenceModel));
    } else
    {
        writer.Null("reference_model");
    }

    writer.String("claim_string", record.claimString);
    writer.String("status", StatusName(record.status));
    writer.String("scope", ScopeName(record.scope));
    writer.String("functional", record.functional);
    writer.String("basis_name", record.basisName);
    writer.String("interval_tier_version", record.intervalTierVersion);
    writer.String("grid_fingerprint", record.gridFingerprint);
    writer.String("refusal_id", record.refusalId);
    writer.String("refusal_message", record.refusalMessage);

    JsonObjectWriter digestList;
    digestList.text = "[";
    digestList.first = false;

    for (std::size_t index = 0; index < record.inputDigests.size(); ++index)
    {
        if (index > 0)
        {
            digestList.Raw(JsonString(record.inputDigests[index]));
        } else
        {
            digestList.text += JsonString(record.inputDigests[index]);
        }
    }

    digestList.text.push_back(']');
    writer.Raw("\"input_digests\":" + digestList.text);

    const F1InputProvenance& provenance = record.inputProvenance;
    writer.String("basis_digest", provenance.basisDigest);
    writer.String("geometry_digest", provenance.geometryDigest);
    writer.String("grid_digest", provenance.gridDigest);
    writer.String("ao_value_gradient_stream_digest", provenance.aoValueGradientStreamDigest);
    writer.String("overlap_digest", provenance.overlapDigest);
    writer.String("eri_stream_digest", provenance.eriStreamDigest);
    writer.String("density_or_projector_digest", provenance.densityOrProjectorDigest);
    writer.String("qcx_revision", provenance.qcxRevision);
    writer.String("excgrid_revision", provenance.excgridRevision);
    writer.String("boys_revision", provenance.boysRevision);
    writer.String("compiler_and_version", provenance.compilerAndVersion);
    writer.String("libm_and_version", provenance.libmAndVersion);
    writer.String("floating_point_mode", provenance.floatingPointMode);
    writer.String("integral_family_and_screen", provenance.integralFamilyAndScreen);
    writer.String("xc_math_backend", provenance.xcMathBackend);

    const F1RecordSemantics& semantics = record.semantics;
    writer.String("basis_convention", semantics.basisConvention);
    writer.String("grid_semantics", semantics.gridSemantics);
    writer.String("exact_integral_semantics", semantics.exactIntegralSemantics);
    writer.String("overlap_semantics", semantics.overlapSemantics);
    writer.String("xc_semantics", semantics.xcSemantics);
    writer.String("numerical_environment", semantics.numericalEnvironment);

    const F1InputEnclosureLedger& ledger = record.inputLedger;
    writer.OptionalNumber("lambda_min_s_lower", ledger.lambdaMinSLower);
    writer.OptionalNumber("epsilon_x_upper", ledger.epsilonXUpper);
    writer.OptionalNumber("occupied_frame_error_upper", ledger.occupiedFrameErrorUpper);
    writer.OptionalNumber("projector_error_upper", ledger.projectorErrorUpper);
    writer.OptionalNumber("ao_value_radius_max", ledger.aoValueRadiusMax);
    writer.OptionalNumber("ao_gradient_radius_max", ledger.aoGradientRadiusMax);
    writer.OptionalNumber("eri_e0_max", ledger.eriE0Max);
    writer.OptionalNumber("eri_weighted_e0", ledger.eriWeightedE0);
    writer.OptionalNumber("rho_width_max", ledger.rhoWidthMax);
    writer.OptionalNumber("sigma_width_max", ledger.sigmaWidthMax);
    writer.OptionalNumber("xc_potential_error_norm", ledger.xcPotentialErrorNorm);
    writer.OptionalNumber("xc_action_error_norm", ledger.xcActionErrorNorm);
    writer.OptionalNumber("one_electron_error_norm", ledger.oneElectronErrorNorm);
    writer.OptionalNumber("contraction_rounding_norm", ledger.contractionRoundingNorm);
    writer.OptionalNumber("hessian_input_error_norm", ledger.hessianInputErrorNorm);

    if (ledger.eriExactGaussianErrorBound.has_value())
    {
        writer.Number("eri_exact_gaussian_error_bound", *ledger.eriExactGaussianErrorBound);
    } else if (record.referenceModel.has_value() &&
               *record.referenceModel == F1ReferenceModel::kRepresentedFp64Inputs)
    { writer.Null("eri_exact_gaussian_error_bound"); }

    if (!ledger.eriReferenceValues.empty())
    {
        writer.String("eri_reference_values", ledger.eriReferenceValues);
    }

    writer.Bool("input_enclosure_certified", record.inputEnclosureCertified);

    if (record.hessianEnvelopeAvailable || !refused)
    {
        writer.Bool("hessian_build_envelope_certified", record.hessianBuildEnvelopeCertified);
        JsonObjectWriter envelope;
        const F1HessianBuildEnvelope& env = record.hessianEnvelope;
        envelope.Number("hf_eri_transform_upper", env.hfEriTransformUpper);
        envelope.Number("hf_fock_contraction_upper", env.hfFockContractionUpper);
        envelope.Number("hf_mo_block_upper", env.hfMoBlockUpper);
        envelope.Number("hf_hessian_action_upper", env.hfHessianActionUpper);
        envelope.Number("xc_derivative_interval_upper", env.xcDerivativeIntervalUpper);
        envelope.Number("xc_potential_block_upper", env.xcPotentialBlockUpper);
        envelope.Number("xc_kernel_action_upper", env.xcKernelActionUpper);
        envelope.Number("xc_grid_accumulation_upper", env.xcGridAccumulationUpper);
        envelope.Number("ao_evaluation_upper", env.aoEvaluationUpper);
        envelope.Number("overlap_transform_upper", env.overlapTransformUpper);
        envelope.Number("total_upper", env.totalUpper);
        envelope.Number("hf_orbital_gradient_error_upper", env.hfOrbitalGradientErrorUpper);
        envelope.Number("xc_orbital_gradient_error_upper", env.xcOrbitalGradientErrorUpper);
        envelope.UInt("rotation_dimension", env.rotationDimension);
        envelope.UInt("grid_points", env.gridPoints);
        envelope.UInt("unit_actions", env.unitActions);
        envelope.Bool("all_terms_certified", env.allTermsCertified);
        writer.Object("hessian_envelope", envelope);
        writer.Number("hessian_build_error_upper", record.hessianBuildErrorUpper);
    }

    if (record.hessianEnvelopeAvailable || !refused ||
        record.inputLedger.lambdaMinSLower.has_value())
    {
        writer.Number("density_projector_difference_upper", record.densityProjectorDifferenceUpper);
    }

    const F1ProjectorPathEvidence& path = record.projectorPath;
    const bool hasProjectorPath = path.sChordUpper.has_value() ||
                                  path.geodesicLengthUpper.has_value() ||
                                  path.overlapMinEigenvalueLower.has_value() ||
                                  path.overlapInverseSqrtResidualUpper.has_value() ||
                                  path.occupiedProjectorResidualUpper.has_value() ||
                                  path.occupiedRank.has_value() || !path.proofVersion.empty();

    if (hasProjectorPath || !refused)
    {
        JsonObjectWriter projector;
        projector.OptionalNumber("s_chord_upper", path.sChordUpper);
        projector.OptionalNumber("geodesic_length_upper", path.geodesicLengthUpper);
        projector.OptionalNumber("overlap_min_eigenvalue_lower", path.overlapMinEigenvalueLower);
        projector.OptionalNumber("overlap_inverse_sqrt_residual_upper",
                                 path.overlapInverseSqrtResidualUpper);
        projector.OptionalNumber("occupied_projector_residual_upper",
                                 path.occupiedProjectorResidualUpper);

        if (path.occupiedRank.has_value())
        {
            projector.UInt("occupied_rank", *path.occupiedRank);
        }

        if (!path.proofVersion.empty())
        {
            projector.String("proof_version", path.proofVersion);
        }

        writer.Object("projector_path", projector);
    }

    if (!refused)
    {
        writer.Number("mu_lower", record.muLower);
        writer.Number("gamma_upper", record.gammaUpper);
        writer.Number("xc_c3_upper", record.xcC3Upper);
        writer.Number("xc_c2_upper", record.xcC2Upper);
        writer.Number("xc_curvature_upper", record.xcCurvatureUpper);
        writer.Number("s1", record.s1);
        writer.Number("s_box", record.sBox);
        writer.Number("density_error_upper", record.densityErrorUpper);
        writer.Number("energy_error_upper", record.energyErrorUpper);
        writer.UInt("path_jet_points", record.pathJetPoints);
        writer.UInt("fallback_points", record.fallbackPoints);
        writer.UInt("refused_points", record.refusedPoints);
        writer.String("mu_certificate_kind", MuKindName(record.muCertificateKind));
        writer.Number("gamma_jk_upper", record.gammaJkUpper);
        writer.Number("fp64_evaluation_error_upper", record.fp64EvaluationErrorUpper);
        writer.Number("relaxation_error_upper", record.relaxationErrorUpper);
        writer.Number("jk_fock_assembly_error_upper", record.jkFockAssemblyErrorUpper);
        writer.Number("xc_fock_assembly_error_upper", record.xcFockAssemblyErrorUpper);
        writer.Number("jk_energy_assembly_error_upper", record.jkEnergyAssemblyErrorUpper);
        writer.Number("xc_energy_assembly_error_upper", record.xcEnergyAssemblyErrorUpper);
        writer.Number("xc_to_mu_ratio", record.xcToMuRatio);
        writer.Bool("production_margin_passed", record.productionMarginPassed);
    }

    if (record.xcProvenance.has_value())
    {
        writer.String("xc_provenance_status", "certified");
        const F1XcProvenance& xc = *record.xcProvenance;
        writer.String("xc_interval_program_version", xc.intervalProgramVersion);
        writer.String("xc_transcendental_backend", xc.transcendentalBackend);
        writer.String("xc_transcendental_library_version", xc.transcendentalLibraryVersion);
        writer.UInt("xc_transcendental_precision_bits", xc.precisionBits);
        writer.Bool("xc_correctly_rounded_transcendentals", xc.correctlyRoundedTranscendentals);
        writer.Bool("xc_ieee_arithmetic_contract_verified", xc.ieeeArithmeticContractVerified);
        writer.Bool("xc_certificate_capable", xc.certificateCapable);
    } else
    {
        writer.String("xc_provenance_status",
                      record.functional == "hf" ? "not_applicable" : "unavailable");
    }

    if (writer.failed)
    {
        return invalid(writer.failure);
    }

    return writer.Finish();
}

std::string F1CertificateRecordToJson(const F1CertificateRecord& record) {
    auto json = TryF1CertificateRecordToJson(record);
    return json.has_value() ? std::move(*json) : std::string{};
}

namespace internal {

qcx::Result<double> F1CertifiedRelaxationRadius(double mu, double gradientNorm, double gamma) {
    return F1Radius(mu, gradientNorm, gamma);
}

qcx::Result<double> F1CertifiedRelaxationEnergyUpper(const Eigen::MatrixXd& hessian,
                                                     const Eigen::VectorXd& gradient,
                                                     double gradientNorm,
                                                     double mu,
                                                     double gamma,
                                                     double radius) {
    return ComputeF1RelaxationEnergyUpper(hessian, gradient, gradientNorm, mu, gamma, radius);
}

} // namespace internal

} // namespace qcx::properties
