#include "internal/f1_forward_error.hpp"

#include "internal/f1_xc_interval.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace qcx::properties::internal {

Eigen::MatrixXd F1ProductErrorUpper(const Eigen::MatrixXd& a,
                                    const Eigen::MatrixXd& ea,
                                    const Eigen::MatrixXd& b,
                                    const Eigen::MatrixXd& eb) {
    if (a.rows() <= 0 || a.cols() <= 0 || b.rows() <= 0 || b.cols() <= 0 || a.cols() != b.rows() ||
        ea.rows() != a.rows() || ea.cols() != a.cols() || eb.rows() != b.rows() ||
        eb.cols() != b.cols())
    {
        return {};
    }

    for (Eigen::Index i = 0; i < ea.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < ea.cols(); ++j)
        {
            if (!std::isfinite(ea(i, j)) || ea(i, j) < 0.0)
            {
                return {};
            }
        }
    }

    for (Eigen::Index i = 0; i < eb.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < eb.cols(); ++j)
        {
            if (!std::isfinite(eb(i, j)) || eb(i, j) < 0.0)
            {
                return {};
            }
        }
    }

    const std::size_t k = static_cast<std::size_t>(a.cols());
    const double gamma = F1GammaRounding(2 * k - 1);

    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(a.rows(), b.cols());
    const auto absOr = [](double value) { return std::abs(value); };

    for (Eigen::Index i = 0; i < a.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < b.cols(); ++j)
        {
            double sum = 0.0;

            for (Eigen::Index inner = 0; inner < a.cols(); ++inner)
            {
                const double aAbs = absOr(a(i, inner));
                const double bAbs = absOr(b(inner, j));
                const double eaValue = ea(i, inner);
                const double ebValue = eb(inner, j);
                const double aTotal = F1UpAdd(aAbs, eaValue);
                const double bTotal = F1UpAdd(bAbs, ebValue);
                const double term1 = F1UpMul(eaValue, bAbs);
                const double term2 = F1UpMul(aAbs, ebValue);
                const double term3 = F1UpMul(eaValue, ebValue);
                const double term4 = F1UpMul(gamma, F1UpMul(aTotal, bTotal));
                double accumulated = F1UpAdd(term1, term2);
                accumulated = F1UpAdd(accumulated, term3);
                accumulated = F1UpAdd(accumulated, term4);
                sum = F1UpAdd(sum, accumulated);
            }

            result(i, j) = sum;
        }
    }

    return result;
}

double F1ErrorFrobeniusUpper(const Eigen::MatrixXd& errorMatrix) {
    if (errorMatrix.rows() <= 0 || errorMatrix.cols() <= 0)
    {
        return std::numeric_limits<double>::infinity();
    }

    double sumSquares = 0.0;

    for (Eigen::Index i = 0; i < errorMatrix.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < errorMatrix.cols(); ++j)
        {
            const double value = errorMatrix(i, j);

            if (!std::isfinite(value) || value < 0.0)
            {
                return std::numeric_limits<double>::infinity();
            }

            sumSquares = F1UpAdd(sumSquares, F1UpMul(value, value));
        }
    }

    return F1UpSqrt(sumSquares);
}

} // namespace qcx::properties::internal
