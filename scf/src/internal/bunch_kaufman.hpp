#pragma once

/// \file
/// The one-shot Bunch-Kaufman symmetric-indefinite LDL^T factorisation of the
/// curvature certificate: P A P^T = L D L^T with 1x1 and 2x2 pivots, the
/// exact inertia of the block-diagonal D (with verified 2x2 determinant and
/// trace sign tests), and the certified outward-rounded bound on the
/// factorisation residual.

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace qcx::scf::internal {

/// The unit roundoff of the binary64 format: 2^-53.
inline constexpr double kUnitRoundoff = 1.1102230246251565e-16;

/// The smallest positive binary64 subnormal: 2^-1074.
inline constexpr double kDenormMin = 4.9406564584124654e-324;

/// Outward (upper) sum of two non-negative finite values: the next binary64
/// value above the rounded sum, or infinity when the sum overflows. A zero
/// operand returns the other operand exactly.
/// \param a A non-negative value.
/// \param b A non-negative value.
/// \returns An upper bound on a + b.
inline double AddUp(double a, double b) noexcept {
    if (a == 0.0)
    {
        return b;
    }

    if (b == 0.0)
    {
        return a;
    }

    const double sum = a + b;

    return std::isfinite(sum) ? std::nextafter(sum, std::numeric_limits<double>::infinity()) : sum;
}

/// Outward (lower) difference a - b: the next binary64 value below the
/// rounded difference. Used for the downward-rounded shift. When the finite
/// exact difference overflows positively, the largest finite double is
/// returned (still a lower bound); negative overflow returns -infinity.
/// \param a The minuend.
/// \param b The subtrahend.
/// \returns A lower bound on a - b.
inline double SubDown(double a, double b) noexcept {
    const double difference = a - b;

    if (std::isnan(difference))
    {
        return -std::numeric_limits<double>::infinity();
    }

    if (difference == std::numeric_limits<double>::infinity())
    {
        return std::numeric_limits<double>::max();
    }

    if (difference == -std::numeric_limits<double>::infinity())
    {
        return difference;
    }

    return std::nextafter(difference, -std::numeric_limits<double>::infinity());
}

/// Outward (upper) product of two non-negative finite values.
/// \param a A non-negative value.
/// \param b A non-negative value.
/// \returns An upper bound on a * b.
inline double MulUp(double a, double b) noexcept {
    if (a == 0.0 || b == 0.0)
    {
        return 0.0;
    }

    const double product = a * b;

    return std::isfinite(product) ? std::nextafter(product, std::numeric_limits<double>::infinity())
                                  : product;
}

/// Outward (upper) quotient a / b of a non-negative a and positive finite b.
/// \param a A non-negative value.
/// \param b A positive value.
/// \returns An upper bound on a / b.
inline double DivUp(double a, double b) noexcept {
    if (a == 0.0)
    {
        return 0.0;
    }

    const double quotient = a / b;

    return std::isfinite(quotient)
               ? std::nextafter(quotient, std::numeric_limits<double>::infinity())
               : quotient;
}

/// Outward (upper) square of a non-negative finite value.
/// \param x A non-negative value.
/// \returns An upper bound on x * x.
inline double SquareUp(double x) noexcept {
    if (x == 0.0)
    {
        return 0.0;
    }

    const double square = x * x;

    return std::isfinite(square) ? std::nextafter(square, std::numeric_limits<double>::infinity())
                                 : square;
}

/// Outward (upper) square root of a non-negative finite value.
/// \param x A non-negative value.
/// \returns An upper bound on sqrt(x).
inline double SqrtUp(double x) noexcept {
    if (x <= 0.0)
    {
        return 0.0;
    }

    const double root = std::sqrt(x);

    return std::isfinite(root) ? std::nextafter(root, std::numeric_limits<double>::infinity())
                               : root;
}

/// The standard Higham rounding constant gamma_k = k u / (1 - k u) of a
/// calculation of k rounded operations in binary64, with u the unit roundoff,
/// evaluated as an outward upper bound. A k above 2^52 or k u >= 1 returns
/// infinity.
/// \param terms The number of operations k.
/// \returns An upper bound on gamma_k.
inline double GammaRounding(std::size_t terms) noexcept {
    if (terms == 0)
    {
        return 0.0;
    }

    if (terms > (std::size_t{1} << 52))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double product = MulUp(static_cast<double>(terms), kUnitRoundoff);

    if (product >= 1.0)
    {
        return std::numeric_limits<double>::infinity();
    }

    const double denominator = SubDown(1.0, product);

    if (!(denominator > 0.0))
    {
        return std::numeric_limits<double>::infinity();
    }

    return DivUp(product, denominator);
}

/// The exact sign of the real sum a + b of two finite binary64 values.
/// \param a A finite value.
/// \param b A finite value.
/// \returns -1, 0 or +1 for the exact sign of a + b.
int ExactSumSign(double a, double b) noexcept;

/// The exact sign of the real 2x2 determinant a11 * a22 - a21 * a21 of
/// three finite binary64 values, evaluated with integer mantissa products so
/// no rounding or cancellation can change the sign.
/// \param a11 The (1,1) entry.
/// \param a22 The (2,2) entry.
/// \param a21 The off-diagonal entry (both (1,2) and (2,1)).
/// \returns -1, 0 or +1 for the exact sign of the determinant.
int ExactDeterminantSign(double a11, double a22, double a21) noexcept;

/// A non-negative upper bound on the exact magnitude |a - b| of the
/// difference of two finite binary64 values, using the exact TwoDiff error
/// term. Equal values give zero.
/// \param a A finite value.
/// \param b A finite value.
/// \returns An upper bound on |a - b|.
double AbsDifferenceUpper(double a, double b) noexcept;

/// The exact inertia counts of one represented symmetric 2x2 block
/// [[a11, a21], [a21, a22]], decided by the verified exact determinant and
/// trace signs.
/// \ingroup qcx-scf
struct BlockInertia {
    /// Number of negative eigenvalues (0, 1 or 2).
    std::size_t negative = 0;
    /// Number of zero eigenvalues (0, 1 or 2).
    std::size_t zero = 0;
};

/// The exact inertia of the symmetric 2x2 block [[a11, a21], [a21, a22]].
/// \param a11 The (1,1) entry.
/// \param a22 The (2,2) entry.
/// \param a21 The off-diagonal entry.
/// \returns The negative and zero eigenvalue counts.
BlockInertia InertiaOfTwoByTwoBlock(double a11, double a22, double a21) noexcept;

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
    /// The number of negative eigenvalues of D (exact on the 1x1 blocks and
    /// verified by the exact determinant and trace signs on the 2x2 blocks).
    std::size_t negativeCount = 0;
    /// The number of zero eigenvalues of D (exact on the 1x1 blocks and by the
    /// exact signs on the 2x2 blocks).
    std::size_t zeroCount = 0;
    /// True when every entry of the factorisation is finite; when false the
    /// factorisation is not a certificate.
    bool factorisationFinite = true;
    /// Outward upper bound on ||fl(A_perm - L D L^T)||_F of the computed
    /// residual matrix, and the certified upper bound on the factorisation
    /// residual's spectral norm:
    /// ||A_perm - L D L^T||_2 <= residualFrobenius (1 + gamma_{n^2})
    ///     + gamma_{n + 3} (||A_perm||_F
    ///                      + (1 + gamma_{8 n}) ||fl(|L| |D| |L|^T)||_F),
    /// with every non-negative sum, product, norm and gamma factor evaluated
    /// outward; the (1 + gamma_{8 n}) factor encloses the two rounded Eigen
    /// matrix products of the computed non-negative magnitude matrix.
    double residualFrobenius = 0.0;
    double residualBound = 0.0;
};

/// Bunch-Kaufman LDL^T factorisation with partial pivoting and 1x1 and 2x2
/// pivot blocks (the unblocked lower-triangular algorithm of LAPACK's
/// dsytf2). Only the symmetric part 0.5 * (A + A^T) of \p matrix is read; the
/// residual bound refers to that represented symmetric matrix.
/// \param matrix The real symmetric matrix, n x n.
/// \returns The factorisation, its exact inertia and its outward-rounded
/// residual bound.
BunchKaufmanFactorisation FactoriseBunchKaufman(const Eigen::MatrixXd& matrix);

} // namespace qcx::scf::internal
