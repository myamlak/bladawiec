// The fixed-density dipole-derivative contraction's tests
// (dipole_derivative.hpp): each axis and coordinate against the central
// finite difference of the dipole matrices built at displaced geometries and
// contracted with the same fixed AO density, the rigid-translation identity,
// and the density-shape refusal.
//
// The fixture is a C1-distorted water/STO-3G geometry so no component
// vanishes by symmetry, with a density built from the core-Hamiltonian
// eigenvectors - fixed in the AO basis while the nuclei move, the convention
// the walk claims.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/dipole_derivative.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

constexpr double kFiniteDifferenceStep = 1e-5;
constexpr double kFiniteDifferenceTolerance = 1e-7;
constexpr double kTranslationTolerance = 1e-12;
constexpr std::array<double, 3> kOrigin{0.3, -0.1, 0.2};

std::string ShortDouble(double value) {
    char text[32] = {};
    std::snprintf(text, sizeof(text), "%.3e", value);
    return text;
}

qcx::Result<qcx::molecule::Molecule> BaseMolecule() {
    auto water = qcx::testing::MakeH2oSto3g();

    if (!water.has_value())
    {
        return std::unexpected(water.error());
    }

    constexpr std::array<double, 9> kShifts{
        0.013, -0.007, 0.019, -0.011, 0.017, -0.023, 0.029, -0.013, 0.011};
    auto coordinates = CpuTensor2::Create({water->AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t atom = 0; atom < water->AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) =
                water->CoordinatesBohr()(atom, axis) + kShifts[3 * atom + axis];
        }
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        water->Atoms(), std::move(*coordinates), water->Charge(), water->Multiplicity());
}

qcx::Result<qcx::molecule::Molecule> Shifted(const qcx::molecule::Molecule& base,
                                             std::size_t flat,
                                             double delta) {
    auto coordinates = CpuTensor2::Create({base.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t atom = 0; atom < base.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = base.CoordinatesBohr()(atom, axis);
        }
    }

    (*coordinates)(flat / 3, flat % 3) += delta;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        base.Atoms(), std::move(*coordinates), base.Charge(), base.Multiplicity());
}

TEST(DipoleDerivativeTest, TheContractionIsTheFiniteDifferenceOfTheDipoleMatrices) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const auto base = BaseMolecule();
    ASSERT_TRUE(base.has_value()) << base.error().message;

    auto overlap = qcx::integrals::BuildOverlapMatrix(*base, *basis);
    auto kinetic = qcx::integrals::BuildKineticMatrix(*base, *basis);
    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*base, *basis);
    ASSERT_TRUE(overlap.has_value() && kinetic.has_value() && nuclear.has_value());
    const Eigen::MatrixXd hamiltonian =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);
    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(hamiltonian, overlapMatrix);
    ASSERT_EQ(solver.info(), Eigen::Success);
    const std::size_t occupied = static_cast<std::size_t>(base->ElectronCount()) / 2;
    const Eigen::MatrixXd occ = solver.eigenvectors().leftCols(static_cast<Eigen::Index>(occupied));
    const Eigen::MatrixXd densityMatrix = 2.0 * occ * occ.transpose();
    const std::size_t numBasis = static_cast<std::size_t>(densityMatrix.rows());
    auto density = CpuTensor2::Create({numBasis, numBasis});
    ASSERT_TRUE(density.has_value());

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            (*density)(row, column) =
                densityMatrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
        }
    }

    density->MarkHostDirty();

    const auto contraction =
        qcx::integrals::ComputeDipoleDerivativeContraction(*base, *basis, *density, kOrigin);
    ASSERT_TRUE(contraction.has_value()) << contraction.error().message;

    double worst = 0.0;
    std::size_t worstCoordinate = 0;

    for (std::size_t flat = 0; flat < 3 * base->AtomCount(); ++flat)
    {
        const auto plus = Shifted(*base, flat, kFiniteDifferenceStep);
        const auto minus = Shifted(*base, flat, -kFiniteDifferenceStep);
        ASSERT_TRUE(plus.has_value() && minus.has_value());
        const auto plusDipole = qcx::integrals::BuildDipoleMatrix(*plus, *basis, kOrigin);
        const auto minusDipole = qcx::integrals::BuildDipoleMatrix(*minus, *basis, kOrigin);
        ASSERT_TRUE(plusDipole.has_value() && minusDipole.has_value());

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const Eigen::MatrixXd plusMatrix = qcx::testing::ToMatrix((*plusDipole)[axis]);
            const Eigen::MatrixXd minusMatrix = qcx::testing::ToMatrix((*minusDipole)[axis]);
            const double numeric = ((densityMatrix.cwiseProduct(plusMatrix)).sum() -
                                    (densityMatrix.cwiseProduct(minusMatrix)).sum()) /
                                   (2.0 * kFiniteDifferenceStep);
            const double deviation =
                std::abs((*contraction)[axis](static_cast<Eigen::Index>(flat)) - numeric);

            if (deviation > worst)
            {
                worst = deviation;
                worstCoordinate = flat;
            }
        }
    }

    ::testing::Test::RecordProperty("worst_deviation", ShortDouble(worst));
    ::testing::Test::RecordProperty("worst_coordinate", std::to_string(worstCoordinate));
    EXPECT_LT(worst, kFiniteDifferenceTolerance) << "coordinate " << worstCoordinate;

    // Rigid translation: the dipole matrix moves by delta_axis * S, so the sum
    // over atoms of each coordinate's derivative is delta_{axis, direction} *
    // Tr(D S).
    const double traceDensityOverlap = (densityMatrix.cwiseProduct(overlapMatrix)).sum();

    for (std::size_t dipoleAxis = 0; dipoleAxis < 3; ++dipoleAxis)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < base->AtomCount(); ++atom)
            {
                sum += (*contraction)[dipoleAxis](static_cast<Eigen::Index>(3 * atom + direction));
            }

            const double expected = dipoleAxis == direction ? traceDensityOverlap : 0.0;
            EXPECT_NEAR(sum, expected, kTranslationTolerance)
                << "dipole axis " << dipoleAxis << " direction " << direction;
        }
    }
}

TEST(DipoleDerivativeTest, ADensityOfTheWrongShapeIsRefused) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const auto base = BaseMolecule();
    ASSERT_TRUE(base.has_value());
    auto wrong = CpuTensor2::Create({2, 2});
    ASSERT_TRUE(wrong.has_value());
    (*wrong)(0, 0) = 1.0;
    (*wrong)(1, 1) = 1.0;
    wrong->MarkHostDirty();
    const auto refused = qcx::integrals::ComputeDipoleDerivativeContraction(*base, *basis, *wrong);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
