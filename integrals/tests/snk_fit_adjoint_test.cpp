// Matrix-level oracle for the reverse-mode symmetric-overlap fit adjoint used
// by the semi-numerical exchange gradient: non-commuting S_num and S, a
// non-symmetric Q_s, and directional finite differences for every stage.

#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;

MatrixXd Symmetrize(const MatrixXd& matrix) {
    return 0.5 * (matrix + matrix.transpose());
}

MatrixXd NumericalOverlap(const MatrixXd& x, const VectorXd& weights) {
    const MatrixXd raw = x.transpose() * weights.asDiagonal() * x;
    return Symmetrize(raw);
}

double EnergyFromY(const MatrixXd& y,
                   const VectorXd& weights,
                   const MatrixXd& density,
                   const MatrixXd& potential,
                   double scale) {
    const MatrixXd f = y * density;
    const MatrixXd g = f * potential;
    double sum = 0.0;

    for (Eigen::Index p = 0; p < weights.size(); ++p)
    {
        sum += weights(p) * f.row(p).dot(g.row(p));
    }

    return -0.25 * scale * sum;
}

double EnergyFromQs(const MatrixXd& qs,
                    const MatrixXd& x,
                    const VectorXd& weights,
                    const MatrixXd& density,
                    const MatrixXd& potential,
                    double scale) {
    return EnergyFromY(x * qs, weights, density, potential, scale);
}

bool SymmetricOverlapFit(const MatrixXd& sNum, const MatrixXd& overlaps, MatrixXd* qsOut) {
    const Eigen::LLT<MatrixXd> factor(sNum);

    if (factor.info() != Eigen::Success)
    {
        return false;
    }

    const MatrixXd q = factor.solve(overlaps);
    *qsOut = 0.5 * (MatrixXd::Identity(q.rows(), q.cols()) + q);
    return true;
}

double EnergyFromS(const MatrixXd& overlaps,
                   const MatrixXd& sNum,
                   const MatrixXd& x,
                   const VectorXd& weights,
                   const MatrixXd& density,
                   const MatrixXd& potential,
                   double scale) {
    MatrixXd qs;

    if (!SymmetricOverlapFit(sNum, overlaps, &qs))
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    return EnergyFromQs(qs, x, weights, density, potential, scale);
}

double EnergyFromSnum(const MatrixXd& sNum,
                      const MatrixXd& overlaps,
                      const MatrixXd& x,
                      const VectorXd& weights,
                      const MatrixXd& density,
                      const MatrixXd& potential,
                      double scale) {
    return EnergyFromS(overlaps, sNum, x, weights, density, potential, scale);
}

double EnergyFromXWS(const MatrixXd& x,
                     const VectorXd& weights,
                     const MatrixXd& overlaps,
                     const MatrixXd& density,
                     const MatrixXd& potential,
                     double scale) {
    return EnergyFromSnum(
        NumericalOverlap(x, weights), overlaps, x, weights, density, potential, scale);
}

void ExpectDirectionalClose(double fd, double analytic, const char* label) {
    const double tolerance = 1e-7 * std::max(1.0, std::abs(analytic));
    EXPECT_NEAR(fd, analytic, tolerance) << label;
}

TEST(SnkFitAdjointTest, ReverseModeAdjointMatchesDirectionalFiniteDifferences) {
    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<double> normal(-1.0, 1.0);
    std::uniform_real_distribution<double> positive(0.6, 1.4);

    constexpr Eigen::Index kPoints = 7;
    constexpr Eigen::Index n = 4;
    const double scale = 1.3;

    MatrixXd x(kPoints, n);

    for (Eigen::Index p = 0; p < kPoints; ++p)
    {
        for (Eigen::Index m = 0; m < n; ++m)
        {
            x(p, m) = normal(rng);
        }
    }

    VectorXd weights(kPoints);

    for (Eigen::Index p = 0; p < kPoints; ++p)
    {
        weights(p) = positive(rng);
    }

    MatrixXd overlapRaw(n, n);
    MatrixXd densityRaw(n, n);
    MatrixXd potentialRaw(n, n);

    for (Eigen::Index i = 0; i < n * n; ++i)
    {
        overlapRaw(i) = normal(rng);
        densityRaw(i) = normal(rng);
        potentialRaw(i) = normal(rng);
    }

    const MatrixXd overlaps = Symmetrize(overlapRaw) + 3.0 * MatrixXd::Identity(n, n);
    const MatrixXd density = Symmetrize(densityRaw);
    const MatrixXd potential = Symmetrize(potentialRaw) + 2.0 * MatrixXd::Identity(n, n);

    const MatrixXd sNum = NumericalOverlap(x, weights);
    const Eigen::LLT<MatrixXd> factor(sNum);
    ASSERT_EQ(factor.info(), Eigen::Success);

    const MatrixXd q = factor.solve(overlaps);
    const MatrixXd qs = 0.5 * (MatrixXd::Identity(n, n) + q);
    const MatrixXd commutator = sNum * overlaps - overlaps * sNum;
    EXPECT_GT(commutator.cwiseAbs().maxCoeff(), 1e-4);
    EXPECT_GT((qs - qs.transpose()).cwiseAbs().maxCoeff(), 1e-4);

    const MatrixXd y = x * qs;
    const MatrixXd f = y * density;
    const MatrixXd g = f * potential;

    const MatrixXd b = -0.5 * scale * weights.asDiagonal() * g * density.transpose();
    const MatrixXd barQs = x.transpose() * b;
    const MatrixXd tFit = factor.solve(barQs);
    EXPECT_LE((sNum * tFit - barQs).cwiseAbs().maxCoeff(),
              1e-12 * std::max(1.0, barQs.cwiseAbs().maxCoeff()));

    const MatrixXd barS = 0.5 * Symmetrize(tFit);
    const MatrixXd tq = tFit * q.transpose();
    const MatrixXd barSnum = -0.5 * Symmetrize(tq);
    const MatrixXd barX = b * qs.transpose() + 2.0 * weights.asDiagonal() * x * barSnum;

    VectorXd barW(kPoints);

    for (Eigen::Index p = 0; p < kPoints; ++p)
    {
        const double eg = -0.25 * f.row(p).dot(g.row(p));
        barW(p) = scale * eg + x.row(p) * barSnum * x.row(p).transpose();
    }

    constexpr double kStep = 1e-6;
    auto central = [](auto&& evaluate) {
        return (evaluate(kStep) - evaluate(-kStep)) / (2.0 * kStep);
    };

    MatrixXd dy(kPoints, n);
    MatrixXd dqs(n, n);
    MatrixXd dsym(n, n);
    MatrixXd dx(kPoints, n);

    for (Eigen::Index p = 0; p < kPoints; ++p)
    {
        for (Eigen::Index m = 0; m < n; ++m)
        {
            dy(p, m) = normal(rng);
            dx(p, m) = normal(rng);
        }
    }

    for (Eigen::Index i = 0; i < n * n; ++i)
    {
        dqs(i) = normal(rng);
        dsym(i) = normal(rng);
    }

    dsym = Symmetrize(dsym);
    VectorXd dw(kPoints);

    for (Eigen::Index p = 0; p < kPoints; ++p)
    {
        dw(p) = normal(rng);
    }

    const double fdY = central([&](double step) {
        return EnergyFromY(y + step * dy, weights, density, potential, scale);
    });
    const double analyticY = b.cwiseProduct(dy).sum();
    ExpectDirectionalClose(fdY, analyticY, "adjoint of Y");

    const double fdQs = central([&](double step) {
        return EnergyFromQs(qs + step * dqs, x, weights, density, potential, scale);
    });
    const double analyticQs = barQs.cwiseProduct(dqs).sum();
    ExpectDirectionalClose(fdQs, analyticQs, "adjoint of Q_s");

    const double fdS = central([&](double step) {
        return EnergyFromS(overlaps + step * dsym, sNum, x, weights, density, potential, scale);
    });
    const double analyticS = barS.cwiseProduct(dsym).sum();
    ExpectDirectionalClose(fdS, analyticS, "adjoint of S");

    const double fdSnum = central([&](double step) {
        return EnergyFromSnum(sNum + step * dsym, overlaps, x, weights, density, potential, scale);
    });
    const double analyticSnum = barSnum.cwiseProduct(dsym).sum();
    ExpectDirectionalClose(fdSnum, analyticSnum, "adjoint of S_num");

    const double fdX = central([&](double step) {
        return EnergyFromXWS(x + step * dx, weights, overlaps, density, potential, scale);
    });
    const double analyticX = barX.cwiseProduct(dx).sum();
    ExpectDirectionalClose(fdX, analyticX, "adjoint of X");

    const double fdW = central([&](double step) {
        return EnergyFromXWS(x, weights + step * dw, overlaps, density, potential, scale);
    });
    const double analyticW = barW.dot(dw);
    ExpectDirectionalClose(fdW, analyticW, "adjoint of w");
}

} // namespace
