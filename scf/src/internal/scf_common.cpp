// Shared step-function implementations: moved verbatim out of rhf.cpp's
// anonymous namespace so UHF can call them
// across translation units. Pure code motion - no behavior change.
#include "scf_common.hpp"

#include "qcx/linalg/dense_ops.hpp"

#include <utility>

namespace qcx::scf::internal {

JkSupermatrices BuildJkSupermatrices(
    const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri, std::size_t n) {
    // Eigen indices are signed (ptrdiff_t): the supermatrix dimension is
    // cast once here, and every Eigen call below indexes with Eigen::Index.
    const Eigen::Index eigenN2 = static_cast<Eigen::Index>(n * n);
    Eigen::MatrixXd coulomb = Eigen::MatrixXd::Zero(eigenN2, eigenN2);
    Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(eigenN2, eigenN2);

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
                    coulomb(row, col) = eri(mu, nu, l, s);
                    exchange(row, col) = eri(mu, l, s, nu);
                }
            }
        }
    }

    return {std::move(coulomb), std::move(exchange)};
}

// Loewdin symmetric orthogonalization [Lowdin1950] with linear-dependence
// removal: X = U_kept diag(1/sqrt(s_kept)).
//
// SelfAdjointEigenSolver covers the full dense spectrum - the Spectra seam
// (linalg::ComputeLowestEigenpairs) is deliberately not used here: the SCF
// needs every eigenvector, and Spectra targets the lowest few of large
// matrices.
//
// The removal replaces the former abort. 1/sqrt(s) is applied
// unconditionally, so a
// near-singular overlap produces an enormous or infinite orthogonalizer and
// the transformed Fock carries NaN or absurd energies with no signal. The
// old response surfaced that as an error; the response is to DROP the
// offending directions instead, because in a large diffuse basis they are
// expected rather than exceptional. Measured 2026-09-14: aug-cc-pVTZ on
// C24H50 sits at s_min/s_max = 4.92e-09 with one direction below the floor,
// so the old behaviour was that a 74-atom alkane in a diffuse basis simply
// would not run (the threshold is a SYSTEM property - basis and molecule -
// and is not a per-method switch; see the constant's comment).
qcx::Result<Orthogonalization> OrthogonalizeOverlap(const Eigen::MatrixXd& overlap) {
    if (overlap.rows() == 0 || overlap.rows() != overlap.cols())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the overlap matrix must be square and non-empty"});
    }

    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(overlap);

    if (solver.info() != Eigen::Success)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the overlap matrix could not be diagonalized (not symmetric)"});
    }

    const Eigen::VectorXd& eigenvalues = solver.eigenvalues();
    const Eigen::Index n = eigenvalues.size();
    const double largestEigenvalue = eigenvalues.maxCoeff();
    const double floor = kOverlapEigenvalueFloorTolerance * largestEigenvalue;

    // Eigenvalues ascend, so every direction at or below the floor is a
    // PREFIX of the spectrum and the kept ones are the trailing columns.
    Eigen::Index numKept = 0;

    for (Eigen::Index i = 0; i < n; ++i)
    {
        if (eigenvalues(i) >= floor)
        {
            ++numKept;
        }
    }

    if (numKept == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "every overlap eigenvector is below the relative floor; no orthonormal "
                       "space remains"});
    }

    const Eigen::MatrixXd uKept = solver.eigenvectors().rightCols(numKept);
    const Eigen::VectorXd sKept = eigenvalues.tail(numKept);

    Orthogonalization result;
    result.largestEigenvalue = largestEigenvalue;
    result.smallestKeptEigenvalue = sKept.minCoeff();
    result.numRemoved = static_cast<std::size_t>(n - numKept);

    if (result.numRemoved == 0)
    {
        // Nothing to remove: keep the classic SYMMETRIC Loewdin form
        // X = U diag(1/sqrt(s)) U^T exactly as it was. This matters beyond
        // bit-compatibility - X = S^{-1/2} commutes with the point group, so
        // U_b^T X U_b is block-diagonal, and the per-irrep blocked
        // diagonalization is built on that. The rectangular form
        // below is a different orthogonalizer (it differs by a right
        // multiplication by U) and does NOT have that property, so it is
        // used only when directions were actually removed - where the
        // blocked path falls back to the plain solve anyway.
        result.x = uKept * sKept.array().rsqrt().matrix().asDiagonal() * uKept.transpose();
        return result;
    }

    // Directions were removed: X = U_kept diag(1/sqrt(s_kept)) is n x numKept
    // and X^T S X = I_numKept, so the SCF runs in the numKept-dimensional
    // orthonormal space. Callers map back with C_AO = X C_orth and
    // D_AO = X D_orth X^T (n x n, full AO dimension).
    result.x = uKept * sKept.array().rsqrt().matrix().asDiagonal();
    return result;
}

// Diagonalizes the Fock matrix in the orthogonal basis and transforms the
// eigenvectors back to the AO basis: C = X * V, columns ascending by energy.
Eigen::MatrixXd DiagonalizeFock(const Eigen::MatrixXd& fock, const Eigen::MatrixXd& x) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(x.transpose() * fock * x);
    return x * solver.eigenvectors();
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the two window sizes, in phase order.
JointDiisExtrapolator::JointDiisExtrapolator(std::size_t phaseOneLimit, std::size_t phaseTwoLimit) :
    _limit(phaseOneLimit), _phaseOneLimit(phaseOneLimit), _phaseTwoLimit(phaseTwoLimit) {}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the two channels, in name order.
double JointDiisExtrapolator::JointNorm(const DiisErrorFactors& alpha,
                                        const DiisErrorFactors& beta) {
    const double self =
        0.5 *
        (DiisExtrapolator::FactoredInnerProduct(
             alpha.b, alpha.r, alpha.s, alpha.b, alpha.r, alpha.s) +
         DiisExtrapolator::FactoredInnerProduct(beta.b, beta.r, beta.s, beta.b, beta.r, beta.s));
    return std::sqrt(std::max(self, 0.0));
}

void JointDiisExtrapolator::Append(Eigen::MatrixXd fockAlpha,
                                   DiisErrorFactors alpha,
                                   Eigen::MatrixXd fockBeta,
                                   DiisErrorFactors beta,
                                   double jointNorm) {
    if (_fockAlpha.size() == _limit && !_fockAlpha.empty())
    {
        _fockAlpha.erase(_fockAlpha.begin());
        _fockBeta.erase(_fockBeta.begin());
        _errorAlpha.erase(_errorAlpha.begin());
        _errorBeta.erase(_errorBeta.begin());
        // The surviving pairs are old entries 1..limit-1: drop the evicted
        // pair's row and column from the Gram before regrowing it.
        const Eigen::Index survivors = static_cast<Eigen::Index>(_fockAlpha.size());
        _gram = _gram.block(1, 1, survivors, survivors).eval();
    }

    _fockAlpha.push_back(std::move(fockAlpha));
    _fockBeta.push_back(std::move(fockBeta));
    _errorAlpha.push_back(std::move(alpha));
    _errorBeta.push_back(std::move(beta));
    _lastJointNorm = jointNorm;

    if (_inPhaseOne && jointNorm < kPhaseHandoffNorm && _phaseTwoLimit > _limit)
    {
        // The handoff is one-way: the two stored pairs carry over (they are
        // already in lockstep) and only the window grows.
        _limit = _phaseTwoLimit;
        _inPhaseOne = false;
    }

    const Eigen::Index m = static_cast<Eigen::Index>(_fockAlpha.size());
    Eigen::MatrixXd grown = Eigen::MatrixXd::Zero(m, m);

    if (m > 1)
    {
        grown.topLeftCorner(m - 1, m - 1) = _gram;
    }

    for (Eigen::Index i = 0; i < m; ++i)
    {
        const DiisErrorFactors& alphaI = _errorAlpha[static_cast<std::size_t>(i)];
        const DiisErrorFactors& betaI = _errorBeta[static_cast<std::size_t>(i)];
        const double value = 0.5 * (DiisExtrapolator::FactoredInnerProduct(alphaI.b,
                                                                           alphaI.r,
                                                                           alphaI.s,
                                                                           _errorAlpha.back().b,
                                                                           _errorAlpha.back().r,
                                                                           _errorAlpha.back().s) +
                                    DiisExtrapolator::FactoredInnerProduct(betaI.b,
                                                                           betaI.r,
                                                                           betaI.s,
                                                                           _errorBeta.back().b,
                                                                           _errorBeta.back().r,
                                                                           _errorBeta.back().s));
        grown(i, m - 1) = value;
        grown(m - 1, i) = value;
    }

    _gram = std::move(grown);
}

qcx::Result<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> JointDiisExtrapolator::Extrapolate()
    const {
    const auto withCoefficients = ExtrapolateWithCoefficients();

    if (!withCoefficients.has_value())
    {
        return std::unexpected(withCoefficients.error());
    }

    return withCoefficients->first;
}

qcx::Result<std::pair<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, Eigen::VectorXd>>
JointDiisExtrapolator::ExtrapolateWithCoefficients() const {
    if (!Ready())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "DIIS extrapolation needs at least two stored pairs"});
    }

    const Eigen::Index m = static_cast<Eigen::Index>(_fockAlpha.size());
    Eigen::MatrixXd bordered = Eigen::MatrixXd::Zero(m + 1, m + 1);
    bordered.topLeftCorner(m, m) = _gram;

    bordered.row(m).head(m).setConstant(-1.0);
    bordered.col(m).head(m).setConstant(-1.0);

    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m + 1);
    rhs(m) = -1.0;

    const Eigen::VectorXd coefficients = bordered.completeOrthogonalDecomposition().solve(rhs);

    Eigen::MatrixXd extrapolatedAlpha =
        Eigen::MatrixXd::Zero(_fockAlpha.front().rows(), _fockAlpha.front().cols());
    Eigen::MatrixXd extrapolatedBeta =
        Eigen::MatrixXd::Zero(_fockBeta.front().rows(), _fockBeta.front().cols());

    for (Eigen::Index i = 0; i < m; ++i)
    {
        extrapolatedAlpha += coefficients(i) * _fockAlpha[static_cast<std::size_t>(i)];
        extrapolatedBeta += coefficients(i) * _fockBeta[static_cast<std::size_t>(i)];
    }

    return std::make_pair(std::make_pair(std::move(extrapolatedAlpha), std::move(extrapolatedBeta)),
                          Eigen::VectorXd(coefficients.head(m)));
}

void JointDiisExtrapolator::Reset() {
    _fockAlpha.clear();
    _fockBeta.clear();
    _errorAlpha.clear();
    _errorBeta.clear();
    _gram = Eigen::MatrixXd();
    _limit = _phaseOneLimit;
    _inPhaseOne = true;
    _lastJointNorm = 0.0;
}

JointDiisState JointDiisExtrapolator::Snapshot() const {
    return JointDiisState{_fockAlpha, _fockBeta, _errorAlpha, _errorBeta, _limit, _inPhaseOne};
}

qcx::Result<void> JointDiisExtrapolator::Restore(const JointDiisState& state) {
    if (state.fockAlpha.size() != state.fockBeta.size() ||
        state.fockAlpha.size() != state.errorAlpha.size() ||
        state.fockAlpha.size() != state.errorBeta.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the joint DIIS state must keep the spins in lockstep"});
    }

    if (state.fockAlpha.size() > _phaseTwoLimit)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the joint DIIS state exceeds the extrapolator's "
                                          "limit"});
    }

    for (std::size_t i = 0; i < state.fockAlpha.size(); ++i)
    {
        const Eigen::MatrixXd& fockAlpha = state.fockAlpha[i];
        const Eigen::MatrixXd& fockBeta = state.fockBeta[i];

        if (fockAlpha.rows() != fockAlpha.cols() || fockBeta.rows() != fockBeta.cols() ||
            fockAlpha.rows() != fockBeta.rows())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "the joint DIIS Focks must be square and shape-consistent"});
        }
    }

    _fockAlpha = state.fockAlpha;
    _fockBeta = state.fockBeta;
    _errorAlpha = state.errorAlpha;
    _errorBeta = state.errorBeta;
    _limit = state.limit;
    _inPhaseOne = state.inPhaseOne;
    _lastJointNorm = 0.0;

    const Eigen::Index m = static_cast<Eigen::Index>(_fockAlpha.size());
    _gram = Eigen::MatrixXd::Zero(m, m);

    for (Eigen::Index i = 0; i < m; ++i)
    {
        for (Eigen::Index j = 0; j <= i; ++j)
        {
            const DiisErrorFactors& alphaI = _errorAlpha[static_cast<std::size_t>(i)];
            const DiisErrorFactors& alphaJ = _errorAlpha[static_cast<std::size_t>(j)];
            const DiisErrorFactors& betaI = _errorBeta[static_cast<std::size_t>(i)];
            const DiisErrorFactors& betaJ = _errorBeta[static_cast<std::size_t>(j)];
            const double value =
                0.5 * (DiisExtrapolator::FactoredInnerProduct(
                           alphaI.b, alphaI.r, alphaI.s, alphaJ.b, alphaJ.r, alphaJ.s) +
                       DiisExtrapolator::FactoredInnerProduct(
                           betaI.b, betaI.r, betaI.s, betaJ.b, betaJ.r, betaJ.s));
            _gram(i, j) = value;
            _gram(j, i) = value;
        }
    }

    return {};
}

} // namespace qcx::scf::internal
