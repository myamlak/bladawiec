#include "qcx/scf/relaxation_bound.hpp"

#include "internal/bunch_kaufman.hpp"
#include "internal/scf_common.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/linalg/dense_ops.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/scf/curvature_certificate.hpp"
#include "qcx/scf/refusals.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::scf {

namespace {

std::string FormatNumber(double value) {
    std::ostringstream stream;
    stream.precision(6);
    stream << value;
    return stream.str();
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
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "scf relaxation bound: the overlap matrix could not be "
                                          "diagonalised"});
    }

    const Eigen::VectorXd& eigenvalues = solver.eigenvalues();
    const double largest = eigenvalues.maxCoeff();
    const double smallest = eigenvalues.minCoeff();

    if (largest <= 0.0 || smallest <= internal::kOverlapEigenvalueFloorTolerance * largest)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf relaxation bound: the overlap matrix is linearly dependent (smallest eigenvalue " +
                FormatNumber(smallest) + ", largest " + FormatNumber(largest) + ")"});
    }

    const Eigen::VectorXd inverseRoots = eigenvalues.cwiseInverse().cwiseSqrt();
    const Eigen::VectorXd roots = eigenvalues.cwiseSqrt();
    const Eigen::MatrixXd& vectors = solver.eigenvectors();
    OverlapTransform transform;
    transform.inverseSquareRoot = vectors * inverseRoots.asDiagonal() * vectors.transpose();
    transform.squareRoot = vectors * roots.asDiagonal() * vectors.transpose();
    return transform;
}

// The rank-1 (o x v) trial rotation matrix W at flattened index k, and its
// occupied and virtual indices.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void UnpackRotationIndex(std::size_t k,
                         std::size_t virtualCount,
                         std::size_t& occupied,
                         std::size_t& virtualOrbital) {
    occupied = k / virtualCount;
    virtualOrbital = k % virtualCount;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// Transforms the dense AO repulsion tensor into the orthonormal basis:
// out(i,j,k,l) = sum X(p,i) X(q,j) X(r,k) X(s,l) eri(p,q,r,s). Four
// half-transforms through dense matrix products, one per AO index.
qcx::Result<qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>> TransformEriToOrthonormal(
    const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri,
    const Eigen::MatrixXd& transform) {
    const std::size_t n = static_cast<std::size_t>(transform.rows());
    const Eigen::Index n3 = static_cast<Eigen::Index>(n * n * n);
    const Eigen::MatrixXd transpose = transform.transpose();

    // Step 1: out1(i, q, r, s) = sum_p X(p, i) eri(p, q, r, s).
    Eigen::MatrixXd packed(static_cast<Eigen::Index>(n), n3);

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    packed(static_cast<Eigen::Index>(p),
                           static_cast<Eigen::Index>((q * n + r) * n + s)) = eri(p, q, r, s);
                }
            }
        }
    }

    auto t1 = qcx::linalg::DenseMultiply(transpose, packed);

    if (!t1.has_value())
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInternalError,
            "scf relaxation bound: orthonormal ERI transform failed: " + t1.error().message});
    }

    // Step 2: out2(i, j, r, s) = sum_q X(q, j) out1(i, q, r, s), packed as
    // rows q and columns (i, r, s).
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

    auto t2 = qcx::linalg::DenseMultiply(transpose, fromFirst);

    if (!t2.has_value())
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInternalError,
            "scf relaxation bound: orthonormal ERI transform failed: " + t2.error().message});
    }

    // Step 3: out3(i, j, k, s) = sum_r X(r, k) out2(i, j, r, s), packed as
    // rows r and columns (i, j, s).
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

    auto t3 = qcx::linalg::DenseMultiply(transpose, fromSecond);

    if (!t3.has_value())
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInternalError,
            "scf relaxation bound: orthonormal ERI transform failed: " + t3.error().message});
    }

    // Step 4: out(i, j, k, l) = sum_s X(s, l) out3(i, j, k, s), packed as
    // rows s and columns (i, j, k).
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

    auto t4 = qcx::linalg::DenseMultiply(transpose, fromThird);

    if (!t4.has_value())
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInternalError,
            "scf relaxation bound: orthonormal ERI transform failed: " + t4.error().message});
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

    result->MarkHostDirty();
    return std::move(*result);
}

Eigen::MatrixXd Unvectorise(const Eigen::VectorXd& vector, std::size_t n) {
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            matrix(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                vector(static_cast<Eigen::Index>(p * n + q));
        }
    }

    return matrix;
}

// Row-major flattening of a general matrix (the square AO matrices and the
// o x v orbital-rotation matrices alike).
Eigen::VectorXd Vectorise(const Eigen::MatrixXd& matrix) {
    const Eigen::Index rows = matrix.rows();
    const Eigen::Index cols = matrix.cols();
    Eigen::VectorXd vector(rows * cols);

    for (Eigen::Index p = 0; p < rows; ++p)
    {
        for (Eigen::Index q = 0; q < cols; ++q)
        {
            vector(p * cols + q) = matrix(p, q);
        }
    }

    return vector;
}

// The polynomial f(s) = mu s - 4 |g| - 4 Gamma s^2 - 6 Gamma s^3 whose first
// positive root is the certified radius s1.
double RadiusBracket(double s, double gradientNorm, double mu, double gamma) {
    return mu * s - 4.0 * gradientNorm - 4.0 * gamma * s * s - 6.0 * gamma * s * s * s;
}

// The basic-bound integrand h(s) = -s f(s).
double BasicIntegrand(double s, double gradientNorm, double mu, double gamma) {
    const double s2 = s * s;
    return 4.0 * gradientNorm * s - mu * s2 + 4.0 * gamma * s2 * s + 6.0 * gamma * s2 * s2;
}

// The derivative of the basic-bound integrand:
// h'(s) = 4 |g| - 2 mu s + 12 Gamma s^2 + 24 Gamma s^3.
double BasicIntegrandDerivative(double s, double gradientNorm, double mu, double gamma) {
    const double s2 = s * s;
    return 4.0 * gradientNorm - 2.0 * mu * s + 12.0 * gamma * s2 + 24.0 * gamma * s2 * s;
}

// Bisects a continuous function known to change sign on [low, high];
// negative at low, positive at high when rising is true, and the reverse
// otherwise. Returns the root.
template <typename Function>
double BisectSignChange(Function function, double low, double high, bool rising) {
    for (int iteration = 0; iteration < 200; ++iteration)
    {
        const double middle = 0.5 * (low + high);

        if (middle == low || middle == high)
        {
            break;
        }

        const double value = function(middle);
        const bool positive = rising ? value > 0.0 : value < 0.0;

        if (positive)
        {
            high = middle;
        } else
        {
            low = middle;
        }
    }

    return 0.5 * (low + high);
}

} // namespace

qcx::Result<RelaxationBound> CertifyRelaxationBound(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basisSet,
                                                    const Eigen::MatrixXd& overlap,
                                                    const Eigen::MatrixXd& coreHamiltonian,
                                                    const Eigen::MatrixXd& occupiedOrbitals,
                                                    const RelaxationBoundOptions& options) {
    if (overlap.rows() < 2 || overlap.rows() != overlap.cols())
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf relaxation bound: the overlap matrix must be square with at least two basis "
            "functions"});
    }

    const auto nSigned = overlap.rows();
    const std::size_t n = static_cast<std::size_t>(nSigned);

    if (!overlap.allFinite())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf relaxation bound: the overlap matrix must be finite"});
    }

    if ((overlap - overlap.transpose()).norm() > 1e-10 * std::max(1.0, overlap.norm()))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "scf relaxation bound: the overlap matrix must be "
                                          "symmetric"});
    }

    if (coreHamiltonian.rows() != nSigned || coreHamiltonian.cols() != nSigned)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf relaxation bound: the core Hamiltonian must match the overlap matrix"});
    }

    if (occupiedOrbitals.rows() != nSigned || occupiedOrbitals.cols() < 1 ||
        occupiedOrbitals.cols() >= nSigned)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf relaxation bound: the occupied orbitals must be n x o with 1 <= o < n; the "
            "request states " +
                std::to_string(occupiedOrbitals.rows()) + " x " +
                std::to_string(occupiedOrbitals.cols())});
    }

    if (!coreHamiltonian.allFinite())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf relaxation bound: the core Hamiltonian must be finite"});
    }

    if (!occupiedOrbitals.allFinite())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf relaxation bound: the occupied orbitals must be finite"});
    }

    if (options.certificateDimensionCeiling == 0 || options.denseEriByteCap == 0 ||
        !std::isfinite(options.curvatureMargin) || options.curvatureMargin < 0.0 ||
        !std::isfinite(options.lowestModeTolerance) || options.lowestModeTolerance <= 0.0 ||
        options.lowestModeMaxIterations == 0)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf relaxation bound: the ceiling, byte cap and iteration cap must be positive, the "
            "margin non-negative and finite, and the lowest-mode tolerance positive and finite"});
    }

    const std::size_t o = static_cast<std::size_t>(occupiedOrbitals.cols());
    const std::size_t v = n - o;
    const std::size_t rotationDimension = o * v;

    if (rotationDimension > options.certificateDimensionCeiling)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "scf relaxation bound: the rotation dimension o * v = " +
                                              std::to_string(rotationDimension) +
                                              " exceeds the certificate's dense ceiling of " +
                                              std::to_string(options.certificateDimensionCeiling)});
    }

    auto transform = BuildOverlapTransform(overlap);

    if (!transform.has_value())
    {
        return std::unexpected(transform.error());
    }

    // The occupied orbitals in the orthonormal basis (C' = S^(1/2) C_ao),
    // re-orthonormalised in the occupied span: C~_o = C' (C'^T C')^(-1/2).
    const Eigen::MatrixXd occupiedOrth = transform->squareRoot * occupiedOrbitals;
    const Eigen::MatrixXd gram = occupiedOrth.transpose() * occupiedOrth;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> gramSolver(gram);

    if (gramSolver.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "scf relaxation bound: the occupied orbitals' Gram "
                                          "matrix could not be diagonalised"});
    }

    const Eigen::VectorXd& gramEigenvalues = gramSolver.eigenvalues();

    if (gramEigenvalues.minCoeff() <= 1e-10 * std::max(1.0, gramEigenvalues.maxCoeff()))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf relaxation bound: the occupied orbitals are linearly dependent in the overlap "
            "metric (smallest Gram eigenvalue " +
                FormatNumber(gramEigenvalues.minCoeff()) + ")"});
    }

    const Eigen::VectorXd gramInverseRoots = gramEigenvalues.cwiseInverse().cwiseSqrt();
    const Eigen::MatrixXd occupiedBasis = occupiedOrth * gramSolver.eigenvectors() *
                                          gramInverseRoots.asDiagonal() *
                                          gramSolver.eigenvectors().transpose();
    const double orthonormalityResidual =
        (occupiedBasis.transpose() * occupiedBasis -
         Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(o), static_cast<Eigen::Index>(o)))
            .norm();

    // A full orthonormal basis with the virtual complement from a Householder
    // QR of the occupied block.
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(occupiedBasis);
    const Eigen::MatrixXd fullBasis =
        qr.householderQ() * Eigen::MatrixXd::Identity(nSigned, nSigned);
    const Eigen::MatrixXd virtualBasis = fullBasis.rightCols(static_cast<Eigen::Index>(v));

    // The exact, un-screened double-precision two-electron integrals in the
    // orthonormal basis. The dense route's byte cap is checked before the
    // engine so an oversize basis is refused by name, not by an allocation
    // failure deep in the build.
    auto pairList = qcx::integrals::BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(qcx::WithContext(pairList.error(), "scf relaxation bound: "));
    }

    if (pairList->functionCount != n)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf relaxation bound: the basis has " + std::to_string(pairList->functionCount) +
                " functions but the overlap matrix has " + std::to_string(n)});
    }

    const std::size_t denseEstimate =
        qcx::integrals::DenseEriTensorEstimateBytes(n, pairList->pairs.size());

    if (denseEstimate > options.denseEriByteCap)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kRelaxationBoundDenseLimit,
            "scf relaxation bound: the exact double-precision ERI tensor of the dense certificate "
            "route needs an estimated " +
                std::to_string(denseEstimate) + " bytes (" + std::to_string(n) +
                " basis functions, " + std::to_string(pairList->pairs.size()) +
                " shell pairs), above the cap " + std::to_string(options.denseEriByteCap) +
                " bytes; the large-system direct-builder route is not implemented"));
    }

    qcx::integrals::EriDenseOptions denseOptions;
    denseOptions.screen = false;
    denseOptions.maxTensorBytes = options.denseEriByteCap;
    auto eriAo = qcx::integrals::BuildEriTensorGeneral(molecule, basisSet, denseOptions);

    if (!eriAo.has_value())
    {
        return std::unexpected(qcx::WithContext(eriAo.error(), "scf relaxation bound: "));
    }

    if (eriAo->Shape()[0] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf relaxation bound: the basis has " + std::to_string(eriAo->Shape()[0]) +
                           " functions but the overlap matrix has " + std::to_string(n)});
    }

    auto eriOrth = TransformEriToOrthonormal(*eriAo, transform->inverseSquareRoot);

    if (!eriOrth.has_value())
    {
        return std::unexpected(eriOrth.error());
    }

    const auto& x = transform->inverseSquareRoot;
    const Eigen::MatrixXd coreOrth = x * coreHamiltonian * x;
    const auto super = internal::BuildJkSupermatrices(*eriOrth, n);

    const Eigen::MatrixXd spatialDensity = occupiedBasis * occupiedBasis.transpose();
    const Eigen::MatrixXd spinDensity = 2.0 * spatialDensity;
    const Eigen::VectorXd densityVector = Vectorise(spinDensity);

    auto jVector = qcx::linalg::DenseMultiply(super.coulomb, densityVector);
    auto kVector = qcx::linalg::DenseMultiply(super.exchange, densityVector);

    if (!jVector.has_value() || !kVector.has_value())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "scf relaxation bound: the Fock contraction failed"});
    }

    const Eigen::VectorXd jValues = *jVector;
    const Eigen::VectorXd kValues = *kVector;
    const Eigen::MatrixXd fock = coreOrth + Unvectorise(jValues, n) - 0.5 * Unvectorise(kValues, n);
    const Eigen::MatrixXd fockOcc = occupiedBasis.transpose() * fock * occupiedBasis;
    const Eigen::MatrixXd fockVir = virtualBasis.transpose() * fock * virtualBasis;
    const Eigen::MatrixXd gradient = occupiedBasis.transpose() * fock * virtualBasis;
    const double gradientNorm = gradient.norm();

    // The orbital Hessian matrix M in the basis W = E_ia (row-major, i * v +
    // a): W^T M W is the curvature form
    //   2 [Tr(W F_vv W^T) - Tr(W^T F_oo W)] + Tr(Delta_W G(Delta_W)),
    // with Delta_W = C_o W C_v^T + C_v W^T C_o^T and G = 2 J - K.
    const Eigen::MatrixXd gSuper = 2.0 * super.coulomb - super.exchange;
    Eigen::MatrixXd deltaVectors(static_cast<Eigen::Index>(n * n),
                                 static_cast<Eigen::Index>(rotationDimension));

    for (std::size_t k = 0; k < rotationDimension; ++k)
    {
        std::size_t i = 0;
        std::size_t a = 0;
        UnpackRotationIndex(k, v, i, a);
        const Eigen::VectorXd u = occupiedBasis.col(static_cast<Eigen::Index>(i));
        const Eigen::VectorXd w = virtualBasis.col(static_cast<Eigen::Index>(a));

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
                       "scf relaxation bound: the orbital-Hessian two-electron action failed"});
    }

    Eigen::MatrixXd hessian(static_cast<Eigen::Index>(rotationDimension),
                            static_cast<Eigen::Index>(rotationDimension));
    const bool orbitalEnergyBlocks =
        options.control == RelaxationBoundControl::kOrbitalEnergyBlocks;
    Eigen::MatrixXd fockOccBlocks = fockOcc;
    Eigen::MatrixXd fockVirBlocks = fockVir;

    if (orbitalEnergyBlocks)
    {
        fockOccBlocks = fockOcc.diagonal().asDiagonal();
        fockVirBlocks = fockVir.diagonal().asDiagonal();
    }

    for (std::size_t k = 0; k < rotationDimension; ++k)
    {
        std::size_t i = 0;
        std::size_t a = 0;
        UnpackRotationIndex(k, v, i, a);
        const Eigen::VectorXd columnVector = twoElectronColumns->col(static_cast<Eigen::Index>(k));
        const Eigen::MatrixXd gao = Unvectorise(columnVector, n);
        const Eigen::MatrixXd exchangeColumn = occupiedBasis.transpose() * gao * virtualBasis;
        Eigen::MatrixXd column = 2.0 * exchangeColumn;
        // 2 (W F_vv - F_oo W) for W = E_ia: row i of F_vv and column a of
        // -F_oo.
        const Eigen::Index ei = static_cast<Eigen::Index>(i);
        const Eigen::Index ea = static_cast<Eigen::Index>(a);

        for (std::size_t virtualIndex = 0; virtualIndex < v; ++virtualIndex)
        {
            column(ei, static_cast<Eigen::Index>(virtualIndex)) +=
                2.0 * fockVirBlocks(ea, static_cast<Eigen::Index>(virtualIndex));
        }

        for (std::size_t occupiedIndex = 0; occupiedIndex < o; ++occupiedIndex)
        {
            column(static_cast<Eigen::Index>(occupiedIndex), ea) -=
                2.0 * fockOccBlocks(static_cast<Eigen::Index>(occupiedIndex), ei);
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

    const Eigen::MatrixXd symmetricHessian = 0.5 * (hessian + hessian.transpose());

    // The two-electron norm: Gamma = max(2 lambda_max(J), lambda_max(K)).
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> coulombSolver(super.coulomb,
                                                                       Eigen::EigenvaluesOnly);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> exchangeSolver(super.exchange,
                                                                        Eigen::EigenvaluesOnly);

    if (coulombSolver.info() != Eigen::Success || exchangeSolver.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "scf relaxation bound: the two-electron supermatrix "
                                          "eigendecomposition failed"});
    }

    const double lambdaMaxCoulomb =
        coulombSolver.eigenvalues()(static_cast<Eigen::Index>(n * n - 1));
    const double lambdaMaxExchange =
        exchangeSolver.eigenvalues()(static_cast<Eigen::Index>(n * n - 1));
    const double gamma = std::max(2.0 * lambdaMaxCoulomb, lambdaMaxExchange);

    // The lowest-mode solve and the curvature certificate.
    CurvatureCertificateOptions curvatureOptions;
    curvatureOptions.dimensionCeiling = options.certificateDimensionCeiling;
    curvatureOptions.margin = options.curvatureMargin;
    curvatureOptions.lowestModeTolerance = options.lowestModeTolerance;
    curvatureOptions.lowestModeMaxIterations = options.lowestModeMaxIterations;
    curvatureOptions.allowConditionalDavidson =
        options.control == RelaxationBoundControl::kUncertifiedLowestMode;
    auto curvature = CertifyCurvature(hessian, curvatureOptions);

    if (!curvature.has_value())
    {
        return std::unexpected(curvature.error());
    }

    const double mu = curvature->muLowerForRepresentedMatrix;

    if (mu <= 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kRelaxationBoundUnavailable,
            "scf relaxation bound: the orbital Hessian is not positive (" +
                std::string(curvature->kind == CurvatureCertificateKind::kCertifiedInertia
                                ? "certified lower bound "
                                : "lowest-mode estimate ") +
                "mu = " + FormatNumber(mu) +
                " <= 0); the point is not a local minimum of the "
                "double-precision energy"));
    }

    // The certified radius s1 and the two bounds.
    const double nuclearRepulsion = qcx::molecule::NuclearRepulsionEnergy(molecule);
    double radius = 0.0;
    double basicBound = 0.0;
    double refinedBound = 0.0;

    if (gradientNorm == 0.0)
    {
        radius = 0.0;
        basicBound = 0.0;
        refinedBound = 0.0;
    } else
    {
        // f maximizes at sStar from f'(s) = mu - 8 Gamma s - 18 Gamma s^2 = 0.
        const double discriminant = std::sqrt(64.0 * gamma * gamma + 72.0 * gamma * mu);
        const double sStar = (-8.0 * gamma + discriminant) / (36.0 * gamma);
        const double fAtStar = RadiusBracket(sStar, gradientNorm, mu, gamma);

        if (fAtStar <= 0.0)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kRelaxationBoundUnavailable,
                "scf relaxation bound: the orbital gradient is too large for a certified radius "
                "(||g|| = " +
                    FormatNumber(gradientNorm) + ", mu = " + FormatNumber(mu) + ", Gamma = " +
                    FormatNumber(gamma) + "; the radius bracket never turns positive)"));
        }

        radius = BisectSignChange(
            [&](double s) { return RadiusBracket(s, gradientNorm, mu, gamma); }, 0.0, sStar, true);

        // h' is positive at 0 and negative at s1; its minimum is at sM where
        // h''(s) = -2 mu + 24 Gamma s + 72 Gamma s^2 = 0.
        const double sMin = (std::sqrt(gamma * gamma + gamma * mu) - gamma) / (6.0 * gamma);
        const double upper = std::min(sMin, radius);
        const double maximumPoint = BisectSignChange(
            [&](double s) { return BasicIntegrandDerivative(s, gradientNorm, mu, gamma); },
            0.0,
            upper,
            false);
        basicBound = std::max(0.0, BasicIntegrand(maximumPoint, gradientNorm, mu, gamma));

        // The refined bound from an approximate solve z of M z = g with the
        // residual r = M z - g evaluated explicitly.
        const Eigen::MatrixXd& m = symmetricHessian;
        const Eigen::PartialPivLU<Eigen::MatrixXd> lu(m);
        const Eigen::VectorXd z = lu.solve(Vectorise(gradient));
        const Eigen::VectorXd r = m * z - Vectorise(gradient);
        const double quadratic = 4.0 * (z.dot(m * z) - 2.0 * z.dot(r) + r.squaredNorm() / mu);
        const double radius2 = radius * radius;
        refinedBound = quadratic + (4.0 * gradientNorm + 4.0 * gamma) * radius2 * radius +
                       6.0 * gamma * radius2 * radius2;
    }

    // The fp64 energy evaluation term: gamma_N * sum |terms| over the Fock
    // build's sums and the trace.
    const Eigen::VectorXd absoluteDensity = densityVector.cwiseAbs();
    const Eigen::VectorXd absJ = super.coulomb.cwiseAbs() * absoluteDensity;
    const Eigen::VectorXd absK = super.exchange.cwiseAbs() * absoluteDensity;
    const std::size_t superDimension = n * n;
    // The two non-negative matrix-vector products are computed in ordinary
    // double precision; this factor encloses their rounding (gamma_{2 m + 2}
    // for a dot of length m = n^2, outward) and the per-dot underflow
    // allowance.
    const double matvecScale =
        internal::AddUp(1.0, internal::GammaRounding(2 * superDimension + 2));
    const double dotUnderflow =
        internal::MulUp(static_cast<double>(superDimension + 1), internal::kDenormMin);
    double termSum = std::abs(nuclearRepulsion);

    for (std::size_t element = 0; element < superDimension; ++element)
    {
        const auto e = static_cast<Eigen::Index>(element);
        const double jUpper = internal::AddUp(internal::MulUp(matvecScale, absJ(e)), dotUnderflow);
        const double kUpper = internal::AddUp(internal::MulUp(matvecScale, absK(e)), dotUnderflow);
        double bracket = internal::MulUp(2.0, std::abs(coreOrth(e / nSigned, e % nSigned)));
        bracket = internal::AddUp(bracket, jUpper);
        bracket = internal::AddUp(bracket, internal::MulUp(0.5, kUpper));
        const double term =
            internal::MulUp(internal::MulUp(0.5, std::abs(absoluteDensity(e))), bracket);
        termSum = internal::AddUp(termSum, term);
    }

    const double summationBound =
        internal::MulUp(internal::GammaRounding(3 * superDimension + 16), termSum);

    RelaxationBound bound;
    bound.status = curvature->kind == CurvatureCertificateKind::kCertifiedInertia
                       ? RelaxationBoundStatus::kCertified
                       : RelaxationBoundStatus::kConditional;
    bound.control = options.control;
    bound.nuclearRepulsion = nuclearRepulsion;
    bound.numBasisFunctions = n;
    bound.numOccupied = o;
    bound.numVirtual = v;
    bound.rotationDimension = rotationDimension;
    bound.orthonormalityResidual = orthonormalityResidual;
    bound.orbitalGradientNorm = gradientNorm;
    bound.gamma = gamma;
    bound.lambdaMaxCoulomb = lambdaMaxCoulomb;
    bound.lambdaMaxExchange = lambdaMaxExchange;
    bound.lowestModeValue = curvature->lowestModeValue;
    bound.lowestModeResidual = curvature->lowestModeResidual;
    bound.curvatureMargin =
        options.curvatureMargin * std::max(1.0, std::abs(curvature->lowestModeValue));
    bound.shiftedPivot = curvature->shiftedPivot;
    bound.lowestModeProducts = curvature->lowestModeProducts;
    bound.factorisationResidual = curvature->factorisationResidualUpper;
    bound.shiftRoundingUpper = curvature->shiftRoundingUpper;
    bound.symmetrisationErrorUpper = curvature->symmetrisationErrorUpper;
    bound.asymmetryUpper = curvature->asymmetryUpper;
    bound.negativePivots = curvature->negativePivots;
    bound.certificateAttempts = curvature->attempts;
    bound.mu = mu;
    bound.radius = radius;
    bound.basicBound = basicBound;
    bound.refinedBound = refinedBound;

    if (options.control == RelaxationBoundControl::kFixedDensityOnly)
    {
        bound.relaxationBound = 0.0;
    } else
    {
        bound.relaxationBound = std::max(0.0, std::min(basicBound, refinedBound));
    }

    bound.electronicEnergy = 0.5 * (spinDensity.cwiseProduct(coreOrth + fock)).sum();
    bound.evaluationBound = summationBound;

    bound.totalEnergy = bound.electronicEnergy + nuclearRepulsion;
    bound.totalBound = bound.relaxationBound + bound.evaluationBound;
    return bound;
}

} // namespace qcx::scf
