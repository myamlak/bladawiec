#include "bunch_kaufman.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace qcx::scf::internal {

namespace {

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

BunchKaufmanFactorisation FactoriseBunchKaufman(const Eigen::MatrixXd& matrix) {
    BunchKaufmanFactorisation result;
    const Eigen::Index nSigned = matrix.rows();

    if (nSigned == 0 || matrix.cols() != nSigned)
    {
        return result;
    }

    const std::size_t n = static_cast<std::size_t>(nSigned);
    const Eigen::MatrixXd symmetric = 0.5 * (matrix + matrix.transpose());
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

            if (det == 0.0)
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
            const double det = a11 * a22 - a21 * a21;
            const double trace = a11 + a22;

            if (det < 0.0)
            {
                ++negativeCount;
            } else if (det > 0.0)
            {
                if (trace < 0.0)
                {
                    negativeCount += 2;
                }
            } else
            {
                ++zeroCount;

                if (trace < 0.0)
                {
                    ++negativeCount;
                }
            }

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
    result.residualFrobenius = residual.norm();
    result.residualBound =
        result.residualFrobenius * (1.0 + GammaRounding(n * n)) +
        GammaRounding(n + 3) * (permutedMatrix.cwiseAbs() + absoluteProduct).norm();
    return result;
}

} // namespace qcx::scf::internal
