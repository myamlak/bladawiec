#include "qcx/scf/curvature_certificate.hpp"

#include "internal/bunch_kaufman.hpp"
#include "qcx/scf/refusals.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace qcx::scf {

namespace {

std::string FormatNumber(double value) {
    std::ostringstream stream;
    stream.precision(6);
    stream << value;
    return stream.str();
}

// A deterministic unit start vector of the lowest-mode solve from a 64-bit
// seed (splitmix64), so a retry is a genuinely fresh start.
Eigen::VectorXd StartVector(Eigen::Index n, std::uint64_t seed) {
    std::uint64_t state = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
    Eigen::VectorXd vector(n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        vector(i) = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) - 1.0;
    }

    const double norm = vector.norm();

    if (norm == 0.0)
    {
        vector.setZero();
        vector(0) = 1.0;
        return vector;
    }

    return vector / norm;
}

// The lowest-mode Lanczos solve of a real symmetric dense matrix: full
// reorthogonalisation, the smallest Ritz pair of the tridiagonal projection,
// and the residual of the Ritz vector evaluated in double precision (one
// extra matrix-vector product, counted).
struct LowestModeResult {
    double value = 0.0; ///< theta, the smallest Ritz value.
    double residualNorm = 0.0; ///< ||H y - theta y||_2.
    std::size_t products = 0; ///< Matrix-vector products, the residual's included.
};

LowestModeResult LowestModeLanczos(const Eigen::MatrixXd& matrix,
                                   std::size_t maxIterations,
                                   double tolerance,
                                   std::uint64_t seed) {
    const std::size_t n = static_cast<std::size_t>(matrix.rows());
    std::vector<Eigen::VectorXd> basis;
    basis.push_back(StartVector(static_cast<Eigen::Index>(n), seed));
    std::vector<double> alpha;
    std::vector<double> beta;
    const std::size_t limit = std::min(n, maxIterations);
    LowestModeResult result;

    for (std::size_t j = 0; j < limit; ++j)
    {
        Eigen::VectorXd w = matrix * basis[j];
        ++result.products;
        const double diagonal = basis[j].dot(w);
        alpha.push_back(diagonal);
        w -= diagonal * basis[j];

        if (j > 0)
        {
            w -= beta[j - 1] * basis[j - 1];
        }

        // Full reorthogonalisation, two passes (the second catches the loss of
        // orthogonality the first pass leaves at convergence).
        for (int pass = 0; pass < 2; ++pass)
        {
            for (const Eigen::VectorXd& previous : basis)
            {
                w -= previous * previous.dot(w);
            }
        }

        const auto m = static_cast<Eigen::Index>(j + 1);
        Eigen::MatrixXd tridiagonal = Eigen::MatrixXd::Zero(m, m);

        for (Eigen::Index t = 0; t < m; ++t)
        {
            tridiagonal(t, t) = alpha[static_cast<std::size_t>(t)];
        }

        for (Eigen::Index t = 1; t < m; ++t)
        {
            const double off = beta[static_cast<std::size_t>(t - 1)];
            tridiagonal(t, t - 1) = off;
            tridiagonal(t - 1, t) = off;
        }

        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(tridiagonal);

        if (solver.info() != Eigen::Success)
        {
            break;
        }

        result.value = solver.eigenvalues()(0);
        const Eigen::VectorXd coefficients = solver.eigenvectors().col(0);
        Eigen::VectorXd y = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));

        for (std::size_t t = 0; t <= j; ++t)
        {
            y += coefficients(static_cast<Eigen::Index>(t)) * basis[t];
        }

        const double yNorm = y.norm();

        if (yNorm > 0.0)
        {
            y /= yNorm;
        }

        const Eigen::VectorXd residualVector = matrix * y - result.value * y;
        ++result.products;
        result.residualNorm = residualVector.norm();

        if (result.residualNorm < tolerance || j + 1 == limit)
        {
            return result;
        }

        const double nextBeta = w.norm();

        if (nextBeta == 0.0)
        {
            return result;
        }

        beta.push_back(nextBeta);
        basis.push_back(w / nextBeta);
    }

    return result;
}

} // namespace

qcx::Result<CurvatureCertificate> CertifyCurvature(const Eigen::MatrixXd& symmetricHessian,
                                                   const CurvatureCertificateOptions& options) {
    const Eigen::Index dimension = symmetricHessian.rows();

    if (dimension == 0 || symmetricHessian.cols() != dimension)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf curvature certificate: the matrix must be square and non-empty"});
    }

    if (!symmetricHessian.allFinite())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "scf curvature certificate: the matrix must be finite"});
    }

    if ((symmetricHessian - symmetricHessian.transpose()).norm() >
        1e-10 * std::max(1.0, symmetricHessian.norm()))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf curvature certificate: the matrix must be symmetric"});
    }

    if (options.dimensionCeiling == 0 || !std::isfinite(options.margin) || options.margin < 0.0 ||
        !std::isfinite(options.lowestModeTolerance) || options.lowestModeTolerance <= 0.0 ||
        options.lowestModeMaxIterations == 0)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "scf curvature certificate: the ceiling and iteration cap must be positive, the "
            "margin non-negative and finite, and the lowest-mode tolerance positive and finite"});
    }

    if (static_cast<std::size_t>(dimension) > options.dimensionCeiling)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "scf curvature certificate: the matrix dimension " +
                                              std::to_string(static_cast<std::size_t>(dimension)) +
                                              " exceeds the dense ceiling of " +
                                              std::to_string(options.dimensionCeiling)});
    }

    const Eigen::MatrixXd hessian = 0.5 * (symmetricHessian + symmetricHessian.transpose());
    CurvatureCertificate certificate;
    LowestModeResult lowest =
        LowestModeLanczos(hessian, options.lowestModeMaxIterations, options.lowestModeTolerance, 1);
    certificate.lowestModeValue = lowest.value;
    certificate.lowestModeResidual = lowest.residualNorm;
    certificate.lowestModeProducts = lowest.products;

    if (options.allowConditionalDavidson)
    {
        certificate.kind = CurvatureCertificateKind::kConditionalDavidson;
        certificate.muLowerForRepresentedMatrix = lowest.value;
        return certificate;
    }

    for (std::size_t attempt = 0; attempt < 2; ++attempt)
    {
        const double margin = options.margin * std::max(1.0, std::abs(lowest.value));
        const double shiftedPivot = lowest.value - lowest.residualNorm - margin;
        const Eigen::MatrixXd shifted =
            hessian - shiftedPivot * Eigen::MatrixXd::Identity(dimension, dimension);
        const internal::BunchKaufmanFactorisation factorisation =
            internal::FactoriseBunchKaufman(shifted);
        certificate.kind = CurvatureCertificateKind::kCertifiedInertia;
        certificate.lowestModeValue = lowest.value;
        certificate.lowestModeResidual = lowest.residualNorm;
        certificate.lowestModeProducts = lowest.products;
        certificate.shiftedPivot = shiftedPivot;
        certificate.negativePivots = factorisation.negativeCount;
        certificate.factorisationResidualUpper = factorisation.residualBound;
        certificate.attempts = attempt + 1;

        if (factorisation.negativeCount == 0)
        {
            certificate.muLowerForRepresentedMatrix = shiftedPivot - factorisation.residualBound;
            return certificate;
        }

        if (attempt + 1 == 2)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kCurvatureCertificateUnavailable,
                            "scf curvature certificate: the inertia certificate of H - tau I "
                            "counted " +
                                std::to_string(factorisation.negativeCount) +
                                " negative direction(s) on attempt " + std::to_string(attempt + 1) +
                                "; the lowest-mode estimate theta = " + FormatNumber(lowest.value) +
                                " with residual " + FormatNumber(lowest.residualNorm) +
                                " is not certified as the bottom of the orbital Hessian"));
        }

        // Retry once from a fresh start vector.
        lowest = LowestModeLanczos(hessian,
                                   options.lowestModeMaxIterations,
                                   options.lowestModeTolerance,
                                   static_cast<std::uint64_t>(attempt) + 2);
    }

    return certificate;
}

} // namespace qcx::scf
