#pragma once

/// \file
/// Outward norm and lowest-mode residual bounds used by the curvature
/// certificate. Internal to scf; the unit tests call them directly.

#include "bunch_kaufman.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace qcx::scf::internal {

// A lower bound on the exact Euclidean norm of the represented vector: the
// largest absolute entry (exact) and a downward-rounded square-root sum.
inline double NormLowerBound(const Eigen::VectorXd& vector) {
    double sum = 0.0;
    double maximum = 0.0;

    for (Eigen::Index i = 0; i < vector.size(); ++i)
    {
        const double magnitude = std::abs(vector(i));
        maximum = std::max(maximum, magnitude);

        if (magnitude == 0.0)
        {
            continue;
        }

        double square = magnitude * magnitude;

        if (!std::isfinite(square))
        {
            continue;
        }

        if (square > 0.0)
        {
            square = std::nextafter(square, 0.0);
        }

        if (sum == 0.0)
        {
            sum = square;
        } else
        {
            const double next = sum + square;
            sum = next > 0.0 ? std::nextafter(next, 0.0) : 0.0;
        }
    }

    const double root = sum > 0.0 ? std::nextafter(std::sqrt(sum), 0.0) : 0.0;
    return std::max(maximum, root);
}

// An outward upper bound on ||H y - theta y||_2 for the represented matrix H
// and vectors y, theta, given the computed product p = fl(H y), the computed
// scaled vector q = fl(theta y) and the computed residual fl(p - q). Each
// component's rounding is bounded with the standard gamma count and a
// gradual-underflow allowance.
inline double ResidualUpperBound(const Eigen::MatrixXd& matrix,
                                 const Eigen::VectorXd& y,
                                 double theta,
                                 const Eigen::VectorXd& product,
                                 const Eigen::VectorXd& scaled,
                                 const Eigen::VectorXd& residual) {
    const std::size_t n = static_cast<std::size_t>(matrix.rows());
    const double gamma = GammaRounding(2 * n + 2);
    const double underflowPerOperation = kDenormMin;
    const double productUnderflow = MulUp(static_cast<double>(2 * n + 2), underflowPerOperation);
    double residualSum = 0.0;
    double errorSum = 0.0;

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        double rowAbsoluteSum = 0.0;

        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            rowAbsoluteSum =
                AddUp(rowAbsoluteSum, MulUp(std::abs(matrix(row, column)), std::abs(y(column))));
        }

        const double productError = AddUp(MulUp(gamma, rowAbsoluteSum), productUnderflow);
        const double scaledError = AddUp(
            MulUp(kUnitRoundoff, MulUp(std::abs(theta), std::abs(y(row)))), underflowPerOperation);
        const double differenceError =
            AddUp(MulUp(kUnitRoundoff, AddUp(std::abs(product(row)), std::abs(scaled(row)))),
                  underflowPerOperation);
        const double error = AddUp(AddUp(productError, scaledError), differenceError);
        residualSum = AddUp(residualSum, SquareUp(std::abs(residual(row))));
        errorSum = AddUp(errorSum, SquareUp(error));
    }

    return AddUp(SqrtUp(residualSum), SqrtUp(errorSum));
}

} // namespace qcx::scf::internal
