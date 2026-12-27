#include "bunch_kaufman.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

namespace qcx::scf::internal {

namespace {

// Exact decomposition of a finite binary64 value x into sign, integer
// mantissa m in [2^52, 2^53) and exponent e with |x| = m * 2^e. Zero is
// returned with sign 0.
struct Decomposed {
    int sign = 0;
    std::uint64_t mantissa = 0;
    int exponent = 0;
};

Decomposed Decompose(double x) noexcept {
    if (x == 0.0)
    {
        return {};
    }

    const int sign = x < 0.0 ? -1 : 1;
    int exponent = 0;
    const double fraction = std::frexp(std::abs(x), &exponent);
    const double scaled = std::ldexp(fraction, 53);

    return {sign, static_cast<std::uint64_t>(scaled), exponent - 53};
}

// An unsigned 128-bit integer as two 64-bit limbs.
struct Unsigned128 {
    std::uint64_t high = 0;
    std::uint64_t low = 0;
};

// The exact 128-bit product of two 64-bit unsigned integers (their values
// here are below 2^53, so the product is below 2^106 and fits).
Unsigned128 Multiply128(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t aLow = a & 0xffffffffULL;
    const std::uint64_t aHigh = a >> 32;
    const std::uint64_t bLow = b & 0xffffffffULL;
    const std::uint64_t bHigh = b >> 32;
    const std::uint64_t p00 = aLow * bLow;
    const std::uint64_t p01 = aLow * bHigh;
    const std::uint64_t p10 = aHigh * bLow;
    const std::uint64_t p11 = aHigh * bHigh;
    const std::uint64_t middle = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    const std::uint64_t low = (middle << 32) | (p00 & 0xffffffffULL);
    const std::uint64_t high = p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);

    return {high, low};
}

int BitLength(std::uint64_t word) noexcept {
    int length = 0;

    while (word != 0)
    {
        ++length;
        word >>= 1;
    }

    return length;
}

int BitLength(const Unsigned128& value) noexcept {
    return value.high != 0 ? 64 + BitLength(value.high) : BitLength(value.low);
}

Unsigned128 ShiftLeft(const Unsigned128& value, int shift) noexcept {
    if (shift <= 0)
    {
        return value;
    }

    if (shift >= 128)
    {
        return {};
    }

    if (shift >= 64)
    {
        return {value.low << (shift - 64), 0};
    }

    return {(value.high << shift) | (value.low >> (64 - shift)), value.low << shift};
}

// An exact signed product a * b of two finite binary64 values as sign,
// unsigned 106-bit integer mantissa and power-of-two exponent: the value is
// sign * mantissa * 2^exponent.
struct ExactProduct {
    int sign = 0;
    Unsigned128 mantissa;
    int exponent = 0;
};

ExactProduct Product(double a, double b) noexcept {
    const Decomposed first = Decompose(a);
    const Decomposed second = Decompose(b);

    if (first.sign == 0 || second.sign == 0)
    {
        return {};
    }

    return {first.sign * second.sign,
            Multiply128(first.mantissa, second.mantissa),
            first.exponent + second.exponent};
}

// Exact comparison of the magnitudes of two non-zero products.
int CompareMagnitude(const ExactProduct& first, const ExactProduct& second) noexcept {
    const int firstBits = BitLength(first.mantissa);
    const int secondBits = BitLength(second.mantissa);
    const int firstTop = first.exponent + firstBits;
    const int secondTop = second.exponent + secondBits;

    if (firstTop != secondTop)
    {
        return firstTop > secondTop ? 1 : -1;
    }

    // Equal top bit: the mantissa bit lengths of 53-bit products differ by at
    // most one, so the exponent alignment shift is at most one bit. The
    // mantissa with the larger power-of-two exponent is shifted left so that
    // both are expressed at the smaller exponent.
    Unsigned128 firstMantissa = first.mantissa;
    Unsigned128 secondMantissa = second.mantissa;
    const int delta = first.exponent - second.exponent;

    if (delta > 0)
    {
        firstMantissa = ShiftLeft(firstMantissa, delta);
    } else if (delta < 0)
    { secondMantissa = ShiftLeft(secondMantissa, -delta); }

    if (firstMantissa.high != secondMantissa.high)
    {
        return firstMantissa.high > secondMantissa.high ? 1 : -1;
    }

    if (firstMantissa.low != secondMantissa.low)
    {
        return firstMantissa.low > secondMantissa.low ? 1 : -1;
    }

    return 0;
}

// Outward upper bound on the Frobenius norm of a finite matrix, treating its
// entries as the represented binary64 values.
double FrobeniusUpper(const Eigen::MatrixXd& matrix) noexcept {
    double sum = 0.0;

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            const double value = std::abs(matrix(row, column));

            if (!std::isfinite(value))
            {
                return std::numeric_limits<double>::infinity();
            }

            sum = AddUp(sum, SquareUp(value));
        }
    }

    return SqrtUp(sum);
}

// Symmetric interchange of rows and columns i and j of the working matrix and
// of the permutation vector.
void SwapSymmetric(Eigen::MatrixXd& a,
                   std::vector<std::size_t>& permuted,
                   std::size_t i,
                   std::size_t j) {
    if (i == j)
    {
        return;
    }

    const Eigen::Index ei = static_cast<Eigen::Index>(i);
    const Eigen::Index ej = static_cast<Eigen::Index>(j);
    const Eigen::Index n = a.rows();

    for (Eigen::Index k = 0; k < n; ++k)
    {
        std::swap(a(ei, k), a(ej, k));
    }

    for (Eigen::Index k = 0; k < n; ++k)
    {
        std::swap(a(k, ei), a(k, ej));
    }

    std::swap(permuted[i], permuted[j]);
}

// The rank-1 trailing update of a 1x1 pivot at position k: the multipliers
// are already divided by the pivot d, and the lower triangle is updated and
// mirrored into the upper.
void UpdateOneByOne(Eigen::MatrixXd& a, std::size_t k, std::size_t n) {
    for (std::size_t j = k + 1; j < n; ++j)
    {
        const double temp = a(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(k)) *
                            a(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k));

        for (std::size_t i = j; i < n; ++i)
        {
            const auto ei = static_cast<Eigen::Index>(i);
            const auto ej = static_cast<Eigen::Index>(j);
            const auto ek = static_cast<Eigen::Index>(k);
            const double value = a(ei, ej) - a(ei, ek) * temp;
            a(ei, ej) = value;
            a(ej, ei) = value;
        }
    }
}

} // namespace

int ExactSumSign(double a, double b) noexcept {
    if (a == 0.0)
    {
        return b == 0.0 ? 0 : (b > 0.0 ? 1 : -1);
    }

    if (b == 0.0)
    {
        return a > 0.0 ? 1 : -1;
    }

    if ((a > 0.0) == (b > 0.0))
    {
        return a > 0.0 ? 1 : -1;
    }

    const double magnitudeA = std::abs(a);
    const double magnitudeB = std::abs(b);

    if (magnitudeA == magnitudeB)
    {
        return 0;
    }

    return magnitudeA > magnitudeB ? (a > 0.0 ? 1 : -1) : (b > 0.0 ? 1 : -1);
}

int ExactDeterminantSign(double a11, double a22, double a21) noexcept {
    if (!std::isfinite(a11) || !std::isfinite(a22) || !std::isfinite(a21))
    {
        return 0;
    }

    const ExactProduct diagonal = Product(a11, a22);
    const ExactProduct square = Product(a21, a21);

    if (diagonal.sign == 0)
    {
        return square.sign == 0 ? 0 : -1;
    }

    if (square.sign == 0)
    {
        return diagonal.sign;
    }

    if (diagonal.sign < 0)
    {
        // -|a11 a22| - a21^2 < 0.
        return -1;
    }

    const int comparison = CompareMagnitude(diagonal, square);

    return comparison > 0 ? 1 : (comparison < 0 ? -1 : 0);
}

BlockInertia InertiaOfTwoByTwoBlock(double a11, double a22, double a21) noexcept {
    const int determinantSign = ExactDeterminantSign(a11, a22, a21);
    const int traceSign = ExactSumSign(a11, a22);
    BlockInertia inertia;

    if (determinantSign < 0)
    {
        inertia.negative = 1;
    } else if (determinantSign > 0)
    {
        if (traceSign < 0)
        {
            inertia.negative = 2;
        }
    } else if (traceSign == 0)
    {
        inertia.zero = 2;
    } else
    {
        inertia.zero = 1;

        if (traceSign < 0)
        {
            inertia.negative = 1;
        }
    }

    return inertia;
}

double AbsDifferenceUpper(double a, double b) noexcept {
    if (a == b)
    {
        return 0.0;
    }

    const double difference = a - b;
    const double bb = difference - a;
    const double error = (a - (difference - bb)) - (b + bb);

    if (!std::isfinite(difference) || !std::isfinite(error))
    {
        return AddUp(std::abs(a), std::abs(b));
    }

    // TwoDiff: difference + error equals a - b exactly for finite normal
    // values; the subnormal term covers gradual-underflow rounding.
    return AddUp(AddUp(std::abs(difference), std::abs(error)), kDenormMin);
}

BunchKaufmanFactorisation FactoriseBunchKaufman(const Eigen::MatrixXd& matrix) {
    BunchKaufmanFactorisation result;
    const Eigen::Index nSigned = matrix.rows();

    if (nSigned == 0 || matrix.cols() != nSigned)
    {
        return result;
    }

    const std::size_t n = static_cast<std::size_t>(nSigned);
    const Eigen::MatrixXd symmetric = 0.5 * (matrix + matrix.transpose());

    if (!symmetric.allFinite())
    {
        result.factorisationFinite = false;
        return result;
    }

    Eigen::MatrixXd a = symmetric;
    std::vector<std::size_t> permuted(n);
    std::iota(permuted.begin(), permuted.end(), 0);
    std::vector<std::uint8_t> blockSize(n, 0);
    const double alpha = (1.0 + std::sqrt(17.0)) / 8.0;

    std::size_t k = 0;

    while (k < n)
    {
        const auto ek = static_cast<Eigen::Index>(k);
        const double absAkk = std::abs(a(ek, ek));
        std::size_t imax = k;
        double colmax = 0.0;

        for (std::size_t i = k + 1; i < n; ++i)
        {
            const double value = std::abs(a(static_cast<Eigen::Index>(i), ek));

            if (value > colmax)
            {
                colmax = value;
                imax = i;
            }
        }

        std::size_t step = 1;
        std::size_t pivot = k;

        if (std::max(absAkk, colmax) == 0.0)
        {
            step = 1;
            pivot = k;
        } else if (absAkk >= alpha * colmax)
        {
            step = 1;
            pivot = k;
        } else
        {
            const auto eimax = static_cast<Eigen::Index>(imax);
            double rowmax = 0.0;

            for (std::size_t j = k; j < n; ++j)
            {
                if (j == imax)
                {
                    continue;
                }

                rowmax = std::max(rowmax, std::abs(a(eimax, static_cast<Eigen::Index>(j))));
            }

            // rowmax >= colmax > 0: the largest off-diagonal of the trailing
            // submatrix in row imax includes the column-k entry itself.
            if (absAkk >= alpha * colmax * (colmax / rowmax))
            {
                step = 1;
                pivot = k;
            } else if (std::abs(a(eimax, eimax)) >= alpha * rowmax)
            {
                step = 1;
                pivot = imax;
            } else
            {
                step = 2;
                pivot = imax;
            }
        }

        bool oneByOne = step == 1;

        if (step == 2)
        {
            if (pivot != k + 1)
            {
                SwapSymmetric(a, permuted, k + 1, pivot);
            }

            const auto ek1 = static_cast<Eigen::Index>(k + 1);
            const double d22 = a(ek, ek);
            const double d21 = a(ek1, ek);
            const double d11 = a(ek1, ek1);
            const double det = d11 * d22 - d21 * d21;
            // The exact sign of the represented 2x2 determinant decides
            // whether the pivot block is rank one; a computed determinant
            // that rounds to zero is also treated as rank one because the
            // inverse cannot be formed.
            const int determinantSign = ExactDeterminantSign(d11, d22, d21);

            if (determinantSign == 0 || det == 0.0)
            {
                // A rank-one 2x2 block: fall back to a 1x1 pivot on the larger
                // diagonal entry, which is nonzero because d21 is.
                if (std::abs(d11) > std::abs(d22))
                {
                    SwapSymmetric(a, permuted, k, k + 1);
                }

                oneByOne = true;
            } else
            {
                blockSize[k] = 2;
                blockSize[k + 1] = 0;
                const double t = 1.0 / det;

                if (!std::isfinite(t))
                {
                    result.factorisationFinite = false;
                    return result;
                }

                for (std::size_t j = k + 2; j < n; ++j)
                {
                    const auto ej = static_cast<Eigen::Index>(j);
                    const double wk = t * (d11 * a(ej, ek) - d21 * a(ej, ek1));
                    const double wkp1 = t * (d22 * a(ej, ek1) - d21 * a(ej, ek));

                    for (std::size_t i = j; i < n; ++i)
                    {
                        const auto ei = static_cast<Eigen::Index>(i);
                        const double value = a(ei, ej) - a(ei, ek) * wk - a(ei, ek1) * wkp1;
                        a(ei, ej) = value;
                        a(ej, ei) = value;
                    }

                    a(ej, ek) = wk;
                    a(ek, ej) = wk;
                    a(ej, ek1) = wkp1;
                    a(ek1, ej) = wkp1;
                }

                k += 2;
            }
        }

        if (oneByOne)
        {
            if (pivot != k && step == 1)
            {
                SwapSymmetric(a, permuted, k, pivot);
            }

            blockSize[k] = 1;
            const double d = a(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k));

            if (d != 0.0)
            {
                if (!std::isfinite(1.0 / d))
                {
                    result.factorisationFinite = false;
                    return result;
                }

                for (std::size_t i = k + 1; i < n; ++i)
                {
                    a(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(k)) /= d;
                }

                UpdateOneByOne(a, k, n);
            }

            ++k;
        }
    }

    result.permuted = permuted;
    result.blockSize = blockSize;
    result.diagonal.assign(n, 0.0);
    result.offDiagonal.assign(n, 0.0);
    Eigen::MatrixXd lower = Eigen::MatrixXd::Identity(nSigned, nSigned);

    for (std::size_t block = 0; block < n;)
    {
        const auto eb = static_cast<Eigen::Index>(block);
        result.diagonal[block] = a(eb, eb);

        if (blockSize[block] == 1)
        {
            ++block;
        } else
        {
            const auto eb1 = static_cast<Eigen::Index>(block + 1);
            result.diagonal[block + 1] = a(eb1, eb1);
            result.offDiagonal[block] = a(eb1, eb);
            block += 2;
        }
    }

    for (std::size_t block = 0; block < n;)
    {
        const std::size_t size = blockSize[block];

        for (std::size_t i = block + size; i < n; ++i)
        {
            for (std::size_t col = block; col < block + size; ++col)
            {
                lower(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(col)) =
                    a(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(col));
            }
        }

        block += size;
    }

    if (!lower.allFinite() ||
        !std::all_of(result.diagonal.begin(),
                     result.diagonal.end(),
                     [](double value) { return std::isfinite(value); }) ||
        !std::all_of(result.offDiagonal.begin(), result.offDiagonal.end(), [](double value) {
            return std::isfinite(value);
        }))
    {
        result.factorisationFinite = false;
        return result;
    }

    Eigen::MatrixXd diagonalMatrix = Eigen::MatrixXd::Zero(nSigned, nSigned);
    std::size_t negativeCount = 0;
    std::size_t zeroCount = 0;

    for (std::size_t block = 0; block < n;)
    {
        const auto eb = static_cast<Eigen::Index>(block);

        if (blockSize[block] == 1)
        {
            const double d = result.diagonal[block];
            diagonalMatrix(eb, eb) = d;

            if (d < 0.0)
            {
                ++negativeCount;
            } else if (d == 0.0)
            { ++zeroCount; }

            ++block;
        } else
        {
            const auto eb1 = static_cast<Eigen::Index>(block + 1);
            const double a11 = result.diagonal[block];
            const double a21 = result.offDiagonal[block];
            const double a22 = result.diagonal[block + 1];
            diagonalMatrix(eb, eb) = a11;
            diagonalMatrix(eb1, eb1) = a22;
            diagonalMatrix(eb, eb1) = a21;
            diagonalMatrix(eb1, eb) = a21;
            // Verified exact inertia of the represented 2x2 block: no
            // ordinary floating-point determinant or sum test, and a zero
            // trace with a zero determinant counts both zero eigenvalues.
            const BlockInertia inertia = InertiaOfTwoByTwoBlock(a11, a22, a21);
            negativeCount += inertia.negative;
            zeroCount += inertia.zero;

            block += 2;
        }
    }

    result.lower = std::move(lower);
    result.negativeCount = negativeCount;
    result.zeroCount = zeroCount;

    Eigen::MatrixXd permutedMatrix(nSigned, nSigned);

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            permutedMatrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = symmetric(
                static_cast<Eigen::Index>(permuted[i]), static_cast<Eigen::Index>(permuted[j]));
        }
    }

    const Eigen::MatrixXd lowerDiagonal = result.lower * diagonalMatrix;
    const Eigen::MatrixXd residual = permutedMatrix - lowerDiagonal * result.lower.transpose();
    const Eigen::MatrixXd absoluteLower = result.lower.cwiseAbs();
    const Eigen::MatrixXd absoluteProduct =
        absoluteLower * diagonalMatrix.cwiseAbs() * absoluteLower.transpose();
    result.residualFrobenius = FrobeniusUpper(residual);

    // Outward-rounded Higham residual bound. The magnitude term is bounded by
    // the triangle inequality over the two non-negative Frobenius norms so no
    // rounded matrix addition enters it; the (1 + gamma_{8 n}) factor encloses
    // the two rounded Eigen matrix products of the non-negative |L| |D| |L|^T
    // magnitude matrix (8 n is conservative for two products of length n).
    const double residualScale = AddUp(1.0, GammaRounding(n * n));
    const double productScale = AddUp(1.0, GammaRounding(8 * n));
    const double magnitudeNorm = AddUp(FrobeniusUpper(permutedMatrix.cwiseAbs()),
                                       MulUp(FrobeniusUpper(absoluteProduct), productScale));
    result.residualBound = AddUp(MulUp(result.residualFrobenius, residualScale),
                                 MulUp(GammaRounding(n + 3), magnitudeNorm));

    if (!std::isfinite(result.residualFrobenius) || !std::isfinite(result.residualBound))
    {
        result.factorisationFinite = false;
    }

    return result;
}

} // namespace qcx::scf::internal
