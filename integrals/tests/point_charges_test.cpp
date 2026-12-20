// The external-source builders (point_charges.hpp): the point-charge matrix
// against the nuclear-attraction builder it generalises, the batching
// against the one-pass sum, the smeared charge's point limit, and every
// analytic derivative against a central finite difference of the quantity it
// differentiates at a fixed density. The basis is cc-pVDZ on a C1 water, so
// d functions on oxygen reach every derivative tier the walks use.

#include "h2o_ccpvdz.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/point_charges.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::PointChargeSet;

// Central difference at h = 1e-5 Bohr: truncation h^2 f'''/6 ~ 1e-11 and
// rounding eps |f| / h ~ 1e-11 for |f| ~ 1, so 1e-8 is two orders above both.
constexpr double kStep = 1e-5;
constexpr double kFdTolerance = 1e-8;

qcx::Result<qcx::molecule::Molecule> MakeWater(const std::array<double, 9>& flat) {
    auto coordinates = CpuTensor2::Create({3, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t i = 0; i < 9; ++i)
    {
        (*coordinates)(i / 3, i % 3) = flat[i];
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        std::vector<qcx::molecule::Atom>{{"H", 1, 0.0}, {"H", 1, 0.0}, {"O", 8, 0.0}},
        std::move(*coordinates),
        0,
        1);
}

// Written in Molecule::Create's canonical order (ascending Z, then x), so
// the flat index of a coordinate is the molecule's own.
constexpr std::array<double, 9> kWater = {
    -1.43, 1.0, 0.437, 1.430428808474167, 1.107157044080814, 0.0, 0.0, 0.0, 0.11};

/// Three charges around the water, one of them smeared when asked.
PointChargeSet MakeCharges(bool smeared) {
    auto set = PointChargeSet::Create({{4.1, -0.7, 0.9}, {-3.2, 2.9, -1.4}, {0.6, -3.8, 2.2}},
                                      {-0.834, 0.417, 0.55},
                                      smeared ? std::vector<double>{0.0, 1.3, 0.0}
                                              : std::vector<double>{});
    EXPECT_TRUE(set.has_value());
    return *set;
}

/// A fixed symmetric density: any symmetric matrix exercises the same walk.
CpuTensor2 MakeDensity(std::size_t n) {
    Eigen::MatrixXd d(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (Eigen::Index i = 0; i < d.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < d.cols(); ++j)
        {
            d(i, j) = 0.3 * std::cos(0.7 * static_cast<double>(i) + 1.3 * static_cast<double>(j)) +
                      0.3 * std::cos(0.7 * static_cast<double>(j) + 1.3 * static_cast<double>(i));
        }

        d(i, i) += 1.0;
    }

    return *qcx::testing::ToTensor(d);
}

double Contract(const CpuTensor2& density, const CpuTensor2& matrix) {
    return (qcx::testing::ToMatrix(density).cwiseProduct(qcx::testing::ToMatrix(matrix))).sum();
}

double PointChargeContraction(const std::array<double, 9>& geometry,
                              const PointChargeSet& charges,
                              const CpuTensor2& density) {
    auto molecule = MakeWater(geometry);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    auto matrix = qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, charges);
    EXPECT_TRUE(matrix.has_value());
    return Contract(density, *matrix);
}

TEST(PointChargeTest, NucleiAsChargesReproduceTheAttractionMatrixBitwise) {
    auto molecule = MakeWater(kWater);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    std::vector<std::array<double, 3>> positions;
    std::vector<double> charges;

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        positions.push_back({molecule->CoordinatesBohr()(atom, 0),
                             molecule->CoordinatesBohr()(atom, 1),
                             molecule->CoordinatesBohr()(atom, 2)});
        charges.push_back(static_cast<double>(molecule->Atoms()[atom].atomicNumber));
    }

    auto set = PointChargeSet::Create(positions, charges);
    ASSERT_TRUE(set.has_value());
    auto asCharges = qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, *set);
    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    ASSERT_TRUE(asCharges.has_value() && nuclear.has_value());
    const Eigen::MatrixXd a = qcx::testing::ToMatrix(*asCharges);
    const Eigen::MatrixXd b = qcx::testing::ToMatrix(*nuclear);
    EXPECT_EQ((a - b).cwiseAbs().maxCoeff(), 0.0);
}

TEST(PointChargeTest, BatchedEqualsOnePassAndCountsItsBatches) {
    auto molecule = MakeWater(kWater);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    const PointChargeSet charges = MakeCharges(true);
    qcx::integrals::PointChargeOptions onePass;
    qcx::integrals::PointChargeOptions perCharge;
    perCharge.chargeBatch = 1;
    qcx::integrals::PointChargeCounters countsOne;
    qcx::integrals::PointChargeCounters countsPer;
    auto a =
        qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, charges, onePass, &countsOne);
    auto b =
        qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, charges, perCharge, &countsPer);
    ASSERT_TRUE(a.has_value() && b.has_value());
    const Eigen::MatrixXd ma = qcx::testing::ToMatrix(*a);
    const Eigen::MatrixXd mb = qcx::testing::ToMatrix(*b);
    // Only the summation order differs: rounding, relative to the largest entry.
    EXPECT_LE((ma - mb).cwiseAbs().maxCoeff(), 1e-14 * ma.cwiseAbs().maxCoeff());
    EXPECT_EQ(countsOne.boysBatches, countsOne.shellPairs);
    EXPECT_EQ(countsPer.boysBatches, 3 * countsPer.shellPairs);
    EXPECT_EQ(countsOne.exactChargeEvaluations, 3 * countsOne.primitivePairs);
}

TEST(PointChargeTest, ASharpGaussianChargeTendsToThePointCharge) {
    auto molecule = MakeWater(kWater);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    auto point = PointChargeSet::Create({{4.1, -0.7, 0.9}}, {-0.834});
    auto sharp = PointChargeSet::Create({{4.1, -0.7, 0.9}}, {-0.834}, {1e14});
    auto broad = PointChargeSet::Create({{4.1, -0.7, 0.9}}, {-0.834}, {0.05});
    auto a = qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, *point);
    auto b = qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, *sharp);
    auto c = qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, *broad);
    ASSERT_TRUE(a.has_value() && b.has_value() && c.has_value());
    const Eigen::MatrixXd ma = qcx::testing::ToMatrix(*a);
    // sqrt(mu/p) - 1 ~ -p / (2 zeta): below 1e-12 for every p < 2e2 here.
    EXPECT_LE((ma - qcx::testing::ToMatrix(*b)).cwiseAbs().maxCoeff(), 1e-10);
    // A broad charge is measurably weaker: the width is not ignored.
    EXPECT_GT((ma - qcx::testing::ToMatrix(*c)).cwiseAbs().maxCoeff(), 1e-3);
}

void CheckChargeGradient(bool smeared) {
    auto molecule = MakeWater(kWater);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const PointChargeSet charges = MakeCharges(smeared);
    auto pairs = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const CpuTensor2 density = MakeDensity(pairs->Shape()[0]);
    auto gradient = qcx::integrals::ComputePointChargeGradient(*molecule, *basis, charges, density);
    ASSERT_TRUE(gradient.has_value());
    EXPECT_NEAR(gradient->contraction, PointChargeContraction(kWater, charges, density), 1e-12);

    for (std::size_t flat = 0; flat < 9; ++flat)
    {
        auto plus = kWater;
        auto minus = kWater;
        plus[flat] += kStep;
        minus[flat] -= kStep;
        const double fd = (PointChargeContraction(plus, charges, density) -
                           PointChargeContraction(minus, charges, density)) /
                          (2.0 * kStep);
        EXPECT_NEAR(gradient->nuclearGradient(static_cast<Eigen::Index>(flat)), fd, kFdTolerance)
            << "nuclear coordinate " << flat;
    }

    for (std::size_t flat = 0; flat < 3 * charges.Count(); ++flat)
    {
        auto plusPosition = charges.PositionsBohr()[flat / 3];
        auto minusPosition = plusPosition;
        plusPosition[flat % 3] += kStep;
        minusPosition[flat % 3] -= kStep;
        const double fd =
            (PointChargeContraction(kWater, charges.WithPosition(flat / 3, plusPosition), density) -
             PointChargeContraction(
                 kWater, charges.WithPosition(flat / 3, minusPosition), density)) /
            (2.0 * kStep);
        EXPECT_NEAR(gradient->chargeGradient(static_cast<Eigen::Index>(flat)), fd, kFdTolerance)
            << "charge coordinate " << flat;
    }

    // Translational invariance of Tr(D V) over basis centers and charges.
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        double sum = 0.0;

        for (std::size_t atom = 0; atom < 3; ++atom)
        {
            sum += gradient->nuclearGradient(static_cast<Eigen::Index>(3 * atom + axis));
        }

        for (std::size_t k = 0; k < charges.Count(); ++k)
        {
            sum += gradient->chargeGradient(static_cast<Eigen::Index>(3 * k + axis));
        }

        EXPECT_NEAR(sum, 0.0, 1e-12) << "axis " << axis;
    }
}

TEST(PointChargeTest, PointChargeGradientMatchesFiniteDifference) {
    CheckChargeGradient(false);
}

TEST(PointChargeTest, SmearedChargeGradientMatchesFiniteDifference) {
    CheckChargeGradient(true);
}

TEST(PointChargeTest, NuclearInteractionGradientMatchesFiniteDifference) {
    for (const bool smeared : {false, true})
    {
        const PointChargeSet charges = MakeCharges(smeared);
        auto molecule = MakeWater(kWater);
        auto interaction = qcx::integrals::ComputePointChargeNuclearInteraction(*molecule, charges);
        ASSERT_TRUE(interaction.has_value());

        for (std::size_t flat = 0; flat < 9; ++flat)
        {
            auto plus = kWater;
            auto minus = kWater;
            plus[flat] += kStep;
            minus[flat] -= kStep;
            const double fd =
                (qcx::integrals::ComputePointChargeNuclearInteraction(*MakeWater(plus), charges)
                     ->energy -
                 qcx::integrals::ComputePointChargeNuclearInteraction(*MakeWater(minus), charges)
                     ->energy) /
                (2.0 * kStep);
            EXPECT_NEAR(interaction->nuclearGradient(static_cast<Eigen::Index>(flat)), fd, 1e-9);
        }

        // Newton's third law, exactly by construction.
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < 3; ++atom)
            {
                sum += interaction->nuclearGradient(static_cast<Eigen::Index>(3 * atom + axis));
            }

            for (std::size_t k = 0; k < charges.Count(); ++k)
            {
                sum += interaction->chargeGradient(static_cast<Eigen::Index>(3 * k + axis));
            }

            EXPECT_NEAR(sum, 0.0, 1e-14);
        }
    }
}

double FieldContraction(const std::array<double, 9>& geometry,
                        const qcx::integrals::UniformField& field,
                        const CpuTensor2& density) {
    auto molecule = MakeWater(geometry);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    auto matrix = qcx::integrals::BuildUniformFieldMatrix(*molecule, *basis, field);
    EXPECT_TRUE(matrix.has_value());
    return Contract(density, *matrix);
}

TEST(PointChargeTest, FieldGradientMatchesFiniteDifferenceAndTheShiftIdentity) {
    auto molecule = MakeWater(kWater);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    const qcx::integrals::UniformField field{{0.011, -0.007, 0.019}, {0.3, -0.2, 0.5}};
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const CpuTensor2 density = MakeDensity(overlap->Shape()[0]);
    auto gradient = qcx::integrals::ComputeUniformFieldGradient(*molecule, *basis, field, density);
    ASSERT_TRUE(gradient.has_value());
    EXPECT_NEAR(gradient->contraction, FieldContraction(kWater, field, density), 1e-13);

    for (std::size_t flat = 0; flat < 9; ++flat)
    {
        auto plus = kWater;
        auto minus = kWater;
        plus[flat] += kStep;
        minus[flat] -= kStep;
        const double fd =
            (FieldContraction(plus, field, density) - FieldContraction(minus, field, density)) /
            (2.0 * kStep);
        EXPECT_NEAR(gradient->electronicGradient(static_cast<Eigen::Index>(flat)), fd, 1e-10);
    }

    // Moving every center by delta adds delta.F Tr(D S): the sum of the
    // electronic gradient over the atoms along d is F_d Tr(D S).
    const double traceDs = Contract(density, *overlap);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        double sum = 0.0;

        for (std::size_t atom = 0; atom < 3; ++atom)
        {
            sum += gradient->electronicGradient(static_cast<Eigen::Index>(3 * atom + axis));
        }

        EXPECT_NEAR(sum, field.fieldAu[axis] * traceDs, 1e-12);
    }
}

TEST(PointChargeTest, TheErfcKernelAndMalformedSetsAreRefusedByName) {
    auto molecule = MakeWater(kWater);
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    qcx::integrals::PointChargeOptions options;
    options.kernel = qcx::integrals::PointChargeKernel::kErfcAttenuated;
    options.attenuation = 0.3;
    auto refused =
        qcx::integrals::BuildPointChargeMatrix(*molecule, *basis, MakeCharges(false), options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refused.error().id, qcx::integrals::refusal::kPointChargeKernelErfc.id);

    auto lengths = PointChargeSet::Create({{0.0, 0.0, 9.0}}, {1.0, 2.0});
    ASSERT_FALSE(lengths.has_value());
    EXPECT_NE(lengths.error().message.find("integrals.point-charge-set-invalid"),
              std::string::npos);
    auto negative = PointChargeSet::Create({{0.0, 0.0, 9.0}}, {1.0}, {-1.0});
    ASSERT_FALSE(negative.has_value());
    auto notFinite = PointChargeSet::Create({{0.0, NAN, 9.0}}, {1.0});
    ASSERT_FALSE(notFinite.has_value());
}

TEST(PointChargeTest, TheDigestSeesEveryField) {
    const PointChargeSet base = MakeCharges(true);
    EXPECT_EQ(base.Digest(), MakeCharges(true).Digest());
    EXPECT_NE(base.Digest(), MakeCharges(false).Digest());
    EXPECT_NE(base.Digest(), base.WithPosition(1, {-3.2, 2.9, -1.4000000000000001}).Digest());
}

} // namespace
