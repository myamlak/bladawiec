// The nuclear-repulsion Hessian against the finite difference of the analytic
// nuclear-repulsion gradient and the translation sum rule, on water and
// ammonia.

#include "corpus.hpp"
#include "h2o_sto3g.hpp"
#include "internal/hessian_terms.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Molecule;
using qcx::properties::internal::NuclearRepulsionHessian;

Eigen::VectorXd NuclearRepulsionGradient(const Molecule& molecule) {
    const std::size_t atoms = molecule.AtomCount();
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * atoms));
    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atomA = 0; atomA < atoms; ++atomA)
    {
        for (std::size_t atomB = 0; atomB < atoms; ++atomB)
        {
            if (atomA == atomB)
            {
                continue;
            }

            const double charge = static_cast<double>(molecule.Atoms()[atomA].atomicNumber) *
                                  static_cast<double>(molecule.Atoms()[atomB].atomicNumber);
            Eigen::Vector3d separation;

            for (int axis = 0; axis < 3; ++axis)
            {
                separation(axis) = positions(atomA, static_cast<std::size_t>(axis)) -
                                   positions(atomB, static_cast<std::size_t>(axis));
            }

            const double distance = separation.norm();
            const double inverseCubed = 1.0 / (distance * distance * distance);

            for (int axis = 0; axis < 3; ++axis)
            {
                gradient(static_cast<Eigen::Index>(3 * atomA) + axis) -=
                    charge * separation(axis) * inverseCubed;
            }
        }
    }

    return gradient;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): coordinate and displacement.
qcx::Result<Molecule> DisplacedMolecule(const Molecule& molecule,
                                        std::size_t coordinate,
                                        double delta) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    const std::size_t atoms = molecule.AtomCount();
    auto coordinates =
        qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({atoms, std::size_t{3}});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atom = 0; atom < atoms; ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double value = positions(atom, axis);

            if (3 * atom + axis == coordinate)
            {
                value += delta;
            }

            (*coordinates)(atom, axis) = value;
        }
    }

    coordinates->MarkHostDirty();
    return Molecule::Create(
        molecule.Atoms(), std::move(*coordinates), molecule.Charge(), molecule.Multiplicity());
}

void CheckNuclearHessian(const Molecule& molecule) {
    const std::size_t coordinates = 3 * molecule.AtomCount();
    const Eigen::MatrixXd hessian = NuclearRepulsionHessian(molecule);
    ASSERT_EQ(hessian.rows(), static_cast<Eigen::Index>(coordinates));
    ASSERT_EQ(hessian.cols(), static_cast<Eigen::Index>(coordinates));
    EXPECT_LE((hessian - hessian.transpose()).cwiseAbs().maxCoeff(), 1e-12);

    const double step = 1e-5;
    Eigen::MatrixXd difference = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinates),
                                                       static_cast<Eigen::Index>(coordinates));

    for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate)
    {
        auto plus = DisplacedMolecule(molecule, coordinate, step);
        auto minus = DisplacedMolecule(molecule, coordinate, -step);
        ASSERT_TRUE(plus.has_value());
        ASSERT_TRUE(minus.has_value());
        const Eigen::VectorXd gradientDifference =
            (NuclearRepulsionGradient(*plus) - NuclearRepulsionGradient(*minus)) / (2.0 * step);
        difference.col(static_cast<Eigen::Index>(coordinate)) = gradientDifference;
    }

    EXPECT_LE((hessian - difference).cwiseAbs().maxCoeff(), 1e-9);

    // Translation sum rule: every row of the Hessian sums to zero across each
    // atom's Cartesian block.
    double rowSum = 0.0;

    for (std::size_t row = 0; row < coordinates; ++row)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
            {
                sum += hessian(static_cast<Eigen::Index>(row),
                               static_cast<Eigen::Index>(3 * atom + axis));
            }

            rowSum = std::max(rowSum, std::abs(sum));
        }
    }

    EXPECT_LE(rowSum, 1e-12);
}

TEST(NuclearRepulsionHessianTest, TheHessianIsTheDerivativeOfTheNuclearGradientOnWater) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());
    CheckNuclearHessian(*molecule);
}

TEST(NuclearRepulsionHessianTest, TheHessianIsTheDerivativeOfTheNuclearGradientOnAmmonia) {
    auto molecule = qcx::symmetry::testing::MakeAmmonia();
    ASSERT_TRUE(molecule.has_value());
    CheckNuclearHessian(*molecule);
}

} // namespace
