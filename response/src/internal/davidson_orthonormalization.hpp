#pragma once

/// \file
/// Orthonormalisation shared by the response Davidson solvers: two-pass
/// modified Gram-Schmidt with an absolute floor and a relative near-dependence
/// test so a direction that is almost in the span cannot be normalised into
/// rounding noise.

#include <cmath>
#include <cstddef>
#include <vector>

namespace qcx::response::internal {

/// Absolute post-projection norm floor, below which a direction is zero at
/// double precision for the response operators.
inline constexpr double kOrthogonalizationFloor = 1e-12;

/// Relative floor against the pre-projection norm: a direction that loses
/// more than ten decades to the projection is numerically dominated by
/// rounding and is dropped.
inline constexpr double kOrthogonalizationRelativeFloor = 1e-10;

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline double Dot(const std::vector<double>& left, const std::vector<double>& right) {
    double sum = 0.0;

    for (std::size_t entry = 0; entry < left.size(); ++entry)
    {
        sum += left[entry] * right[entry];
    }

    return sum;
}

inline double Norm(const std::vector<double>& vector) {
    return std::sqrt(Dot(vector, vector));
}

/// Projects \p vector against one or two orthonormal lists in two passes,
/// then normalises it. The pre-projection norm is retained so a direction
/// whose post-projection norm is at or below the relative floor is rejected
/// rather than normalised from rounding noise.
inline bool Orthonormalize(std::vector<double>& vector,
                           const std::vector<std::vector<double>>& first,
                           const std::vector<std::vector<double>>* second = nullptr) {
    const double originalNorm = Norm(vector);

    if (!(originalNorm > 0.0))
    {
        return false;
    }

    for (std::size_t pass = 0; pass < 2; ++pass)
    {
        for (const std::vector<double>& column : first)
        {
            const double projection = Dot(vector, column);

            for (std::size_t entry = 0; entry < vector.size(); ++entry)
            {
                vector[entry] -= projection * column[entry];
            }
        }

        if (second != nullptr)
        {
            for (const std::vector<double>& column : *second)
            {
                const double projection = Dot(vector, column);

                for (std::size_t entry = 0; entry < vector.size(); ++entry)
                {
                    vector[entry] -= projection * column[entry];
                }
            }
        }
    }

    const double norm = Norm(vector);

    if (!(norm > kOrthogonalizationFloor) || norm <= kOrthogonalizationRelativeFloor * originalNorm)
    {
        return false;
    }

    for (double& entry : vector)
    {
        entry /= norm;
    }

    return true;
}

} // namespace qcx::response::internal
