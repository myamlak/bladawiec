#pragma once

/// \file
/// The one-shot Bunch-Kaufman symmetric-indefinite LDL^T factorisation of the
/// curvature certificate: P A P^T = L D L^T with 1x1 and 2x2 pivots, the
/// exact inertia of the block-diagonal D, and the certified bound on the
/// factorisation residual.

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qcx::scf::internal {

/// The unit roundoff of the binary64 format: 2^-53.
inline constexpr double kUnitRoundoff = 1.1102230246251565e-16;

/// The standard Higham rounding constant gamma_k = k u / (1 - k u) of a
/// summation of k terms in binary64, with u the unit roundoff.
/// \param terms The number of terms k.
/// \returns gamma_k.
inline double GammaRounding(std::size_t terms) noexcept {
    const double x = static_cast<double>(terms) * kUnitRoundoff;
    return x / (1.0 - x);
}

/// One Bunch-Kaufman factorisation P A P^T = L D L^T of a real symmetric
/// matrix.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct BunchKaufmanFactorisation {
    /// The unit lower triangular factor L, n x n.
    Eigen::MatrixXd lower;
    /// The block-diagonal factor D's diagonal entries: a 1x1 block carries
    /// its single value at k; a 2x2 block carries both diagonal entries at k
    /// and k + 1.
    std::vector<double> diagonal;
    /// The subdiagonal entry D(k + 1, k) of a 2x2 block starting at k; zero
    /// for a 1x1 block.
    std::vector<double> offDiagonal;
    /// The block size at each row: 1 or 2 at a block's first row, 0 at the
    /// second row of a 2x2 block.
    std::vector<std::uint8_t> blockSize;
    /// The permutation: permuted[i] is the original row now at position i, so
    /// (P A P^T)(i, j) = A(permuted[i], permuted[j]).
    std::vector<std::size_t> permuted;
    /// The number of negative eigenvalues of D (exact on the 1x1 and 2x2
    /// blocks).
    std::size_t negativeCount = 0;
    /// The number of zero eigenvalues of D.
    std::size_t zeroCount = 0;
    /// ||fl(A_perm - L D L^T)||_F and the certified bound on the factorisation
    /// residual's spectral norm:
    /// ||A_perm - L D L^T||_2 <= ||fl(R)||_F (1 + gamma_{n^2})
    ///                              + gamma_{n + 3} || |A_perm| + |L| |D| |L|^T ||_F.
    double residualFrobenius = 0.0;
    double residualBound = 0.0;
};

/// Bunch-Kaufman LDL^T factorisation with partial pivoting and 1x1 and 2x2
/// pivot blocks (the unblocked lower-triangular algorithm of LAPACK's
/// dsytf2). Only the symmetric part of \p matrix is read.
/// \param matrix The real symmetric matrix, n x n.
/// \returns The factorisation, its exact inertia and its residual bound.
BunchKaufmanFactorisation FactoriseBunchKaufman(const Eigen::MatrixXd& matrix);

} // namespace qcx::scf::internal
