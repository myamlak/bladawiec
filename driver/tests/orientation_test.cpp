// A molecule whose symmetry axes are not along x, y and z is calculated in a
// turned orientation, and its results are stated for the input.

#include "benzene_sto3g.hpp"
#include "h2o_ccpvdz.hpp"
#include "internal/orientation.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/scf/symmetry_reduction.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

// A turn with no axis near a coordinate axis.
Eigen::Matrix3d AnyRotation() {
    return Eigen::AngleAxisd(0.6, Eigen::Vector3d(1.0, 2.0, -0.7).normalized()).toRotationMatrix();
}

qcx::Result<qcx::molecule::Molecule> Turned(const qcx::molecule::Molecule& molecule,
                                            const Eigen::Matrix3d& rotation) {
    auto coordinates = CpuTensor2::Create({molecule.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        const auto& given = molecule.CoordinatesBohr();
        const Eigen::Vector3d position =
            rotation * Eigen::Vector3d(given(atom, 0), given(atom, 1), given(atom, 2));

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = position(static_cast<Eigen::Index>(axis));
        }
    }

    return qcx::molecule::Molecule::Create(
        molecule.Atoms(), std::move(*coordinates), molecule.Charge(), molecule.Multiplicity());
}

void ExpectFrameRestoresTheGroup(const qcx::molecule::Molecule& molecule,
                                 const qcx::basisset::BasisSet& basis,
                                 std::size_t order) {
    EXPECT_FALSE(qcx::scf::FindSymmetryFrame(molecule).has_value());

    const auto away = Turned(molecule, AnyRotation());
    ASSERT_TRUE(away.has_value());
    const auto frame = qcx::scf::FindSymmetryFrame(*away);
    ASSERT_TRUE(frame.has_value());
    EXPECT_LT((*frame * frame->transpose() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(),
              1e-12);
    EXPECT_NEAR(frame->determinant(), 1.0, 1e-12);

    const auto back = Turned(*away, *frame);
    ASSERT_TRUE(back.has_value());
    const auto reduction = qcx::scf::BuildSymmetryReduction(*back, basis);
    ASSERT_TRUE(reduction.has_value()) << reduction.error().message;
    EXPECT_EQ(reduction->groupOrder, order);
}

TEST(OrientationTest, TheFrameMakesTheWholeGroupUsable) {
    const auto water = qcx::testing::MakeH2oCcpvdz();
    const auto waterBasis = qcx::testing::MakeH2oCcpvdzBasis();
    const auto benzene = qcx::testing::MakeBenzeneSto3g();
    const auto benzeneBasis = qcx::testing::MakeBenzeneSto3gBasis();
    ASSERT_TRUE(water.has_value() && waterBasis.has_value());
    ASSERT_TRUE(benzene.has_value() && benzeneBasis.has_value());
    ExpectFrameRestoresTheGroup(*water, *waterBasis, 4);
    ExpectFrameRestoresTheGroup(*benzene, *benzeneBasis, 8);
}

// An element with one axis leaves the other two directions free.
TEST(OrientationTest, TheFrameOfASingleMirrorPlane) {
    const auto water = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(water.has_value());
    auto coordinates = water->CoordinatesBohr().Clone();
    ASSERT_TRUE(coordinates.has_value());

    // One bond longer: the plane of the molecule is the only symmetry left.
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        (*coordinates)(0, axis) += 0.2 * ((*coordinates)(0, axis) - (*coordinates)(2, axis));
    }

    const auto planar =
        qcx::molecule::Molecule::Create(water->Atoms(), std::move(*coordinates), 0, 1);
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(planar.has_value() && basis.has_value());
    ExpectFrameRestoresTheGroup(*planar, *basis, 2);
}

// An operation that holds only roughly would change the energy, so neither the
// integrals nor the turn use it; the exact ones stay.
TEST(OrientationTest, LeavesOutApproximateOperations) {
    const auto water = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(water.has_value() && basis.has_value());
    const auto exact = qcx::scf::BuildSymmetryReduction(*water, *basis);
    ASSERT_TRUE(exact.has_value()) << exact.error().message;
    ASSERT_EQ(exact->groupOrder, 4u);

    // Every atom off its place by a different length, within the plane of the molecule.
    auto coordinates = CpuTensor2::Create({3, 3});
    ASSERT_TRUE(coordinates.has_value());

    for (std::size_t atom = 0; atom < 3; ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const double given = water->CoordinatesBohr()(atom, axis);
            (*coordinates)(atom, axis) = given * (1.0 + 1e-6 * static_cast<double>(atom));
        }
    }

    const auto moved =
        qcx::molecule::Molecule::Create(water->Atoms(), std::move(*coordinates), 0, 1);
    ASSERT_TRUE(moved.has_value());
    const auto reduction = qcx::scf::BuildSymmetryReduction(*moved, *basis);
    EXPECT_FALSE(qcx::scf::FindSymmetryFrame(*moved).has_value());

    if (reduction.has_value())
    {
        EXPECT_EQ(reduction->groupOrder, 2u);
    } else
    {
        EXPECT_TRUE(qcx::scf::IsSymmetryUnavailable(reduction.error()));
    }
}

constexpr std::array<const char*, 4> kSymbols = {"H", "C", "O", "H"};
constexpr std::array<std::array<double, 3>, 4> kFormaldehydeAngstrom = {
    {{0.0, 0.9345, -0.5880}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.2050}, {0.0, -0.9345, -0.5880}}};

// Formaldehyde turned by a rotation.
std::string FormaldehydeToml(const Eigen::Matrix3d& rotation,
                             std::string_view method,
                             bool reorient) {
    std::ostringstream toml;
    toml.precision(16);
    toml << "[molecule]\ncharge = 0\nmultiplicity = 1\natoms = [";

    for (std::size_t atom = 0; atom < kSymbols.size(); ++atom)
    {
        const Eigen::Vector3d position =
            rotation * Eigen::Map<const Eigen::Vector3d>(kFormaldehydeAngstrom[atom].data());
        toml << (atom == 0 ? "" : ", ") << "[\"" << kSymbols[atom] << "\", " << position.x() << ", "
             << position.y() << ", " << position.z() << "]";
    }

    toml << "]\n[basis]\norbital = \"sto-3g\"\n[method]\n"
         << method
         << "\n[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n"
            "[symmetry]\nreorient = "
         << (reorient ? "true" : "false")
         << "\n[properties]\nhirshfeld = true\ntotal_gradient = true\n";

    return toml.str();
}

qcx::Result<qcx::driver::RunOutcome> RunText(const std::string& toml) {
    const auto input = qcx::io::ParseRunInput(toml);
    return input.has_value() ? qcx::driver::RunDriverOutcome(*input)
                             : std::unexpected(input.error());
}

class OrientationRunTest : public testing::TestWithParam<const char*> {};

// The record of a turned run has, atom by atom of the input, the results of the
// aligned molecule, turned like the molecule.
TEST_P(OrientationRunTest, StatesTheResultsForTheInput) {
    const Eigen::Matrix3d rotation = AnyRotation();
    const auto aligned = RunText(FormaldehydeToml(Eigen::Matrix3d::Identity(), GetParam(), true));
    const auto turned = RunText(FormaldehydeToml(rotation, GetParam(), true));
    ASSERT_TRUE(aligned.has_value()) << aligned.error().message;
    ASSERT_TRUE(turned.has_value()) << turned.error().message;

    EXPECT_FALSE(aligned->result.orientation.has_value());
    ASSERT_TRUE(turned->result.orientation.has_value());
    EXPECT_NE(turned->json.find("\"orientation\""), std::string::npos);
    EXPECT_NEAR(turned->result.totalEnergyHartree, aligned->result.totalEnergyHartree, 1e-9);

    const auto& expected = *aligned->result.properties;
    const auto& actual = *turned->result.properties;
    const auto vectorAt = [](const auto& values, std::size_t offset) {
        return Eigen::Vector3d(values[offset], values[offset + 1], values[offset + 2]);
    };
    EXPECT_LT((vectorAt(actual.moments.dipole, 0) - rotation * vectorAt(expected.moments.dipole, 0))
                  .norm(),
              1e-6);

    Eigen::Matrix3d expectedQuadrupole;
    Eigen::Matrix3d actualQuadrupole;

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            const auto i = static_cast<Eigen::Index>(row);
            const auto j = static_cast<Eigen::Index>(column);
            expectedQuadrupole(i, j) = expected.moments.quadrupole[row][column];
            actualQuadrupole(i, j) = actual.moments.quadrupole[row][column];
        }
    }

    EXPECT_LT((actualQuadrupole - rotation * expectedQuadrupole * rotation.transpose())
                  .cwiseAbs()
                  .maxCoeff(),
              1e-6);

    const auto& expectedOrder = aligned->reportFacts.canonicalAtomOrder;
    const auto& actualOrder = turned->reportFacts.canonicalAtomOrder;
    std::array<std::size_t, 4> atomOfRow{};

    for (std::size_t atom = 0; atom < expectedOrder.size(); ++atom)
    {
        atomOfRow[expectedOrder[atom]] = atom;
    }

    for (std::size_t atom = 0; atom < actualOrder.size(); ++atom)
    {
        const std::size_t same = atomOfRow[actualOrder[atom]];
        SCOPED_TRACE("row " + std::to_string(actualOrder[atom]));
        EXPECT_LT((vectorAt(actual.totalGradient->gradient, 3 * atom) -
                   rotation * vectorAt(expected.totalGradient->gradient, 3 * same))
                      .norm(),
                  1e-6);
        EXPECT_NEAR((*actual.charges->hirshfeld)[atom], (*expected.charges->hirshfeld)[same], 1e-6);
        EXPECT_NEAR(
            actual.populations.mullikenTotal[atom], expected.populations.mullikenTotal[same], 1e-6);
        EXPECT_NEAR(actual.populations.mayerBondOrders[atom][0],
                    expected.populations.mayerBondOrders[same][atomOfRow[actualOrder[0]]],
                    1e-6);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Methods,
    OrientationRunTest,
    testing::Values("type = \"rhf\"\naccuracy = \"kTight\"",
                    "type = \"rks\"\naccuracy = \"kTight\"\nfunctional = \"pbe\""),
    [](const auto& info) { return std::string(info.index == 0 ? "HartreeFock" : "KohnSham"); });

TEST(OrientationTest, TheInputCanKeepItsOrientation) {
    constexpr std::string_view kMethod =
        "type = \"rhf\"\nfock_builder = \"direct\"\naccuracy = \"kTight\"";
    const std::string more = "total_hessian = true\nstatic_polarizability = true\n";
    const auto kept = RunText(FormaldehydeToml(AnyRotation(), kMethod, false) + more);
    const auto turned = RunText(FormaldehydeToml(AnyRotation(), kMethod, true) + more);
    ASSERT_TRUE(kept.has_value()) << kept.error().message;
    ASSERT_TRUE(turned.has_value()) << turned.error().message;
    EXPECT_FALSE(kept->result.orientation.has_value());
    EXPECT_NEAR(kept->result.totalEnergyHartree, turned->result.totalEnergyHartree, 1e-9);

    const auto& expected = kept->result.properties->totalGradient->gradient;
    const auto& actual = turned->result.properties->totalGradient->gradient;
    ASSERT_EQ(actual.size(), expected.size());

    for (std::size_t k = 0; k < expected.size(); ++k)
    {
        EXPECT_NEAR(actual[k], expected[k], 1e-6);
    }

    const auto expectSame = [](const std::vector<std::vector<double>>& left,
                               const std::vector<std::vector<double>>& right,
                               std::size_t size) {
        ASSERT_EQ(left.size(), size);
        ASSERT_EQ(right.size(), size);

        for (std::size_t row = 0; row < size; ++row)
        {
            for (std::size_t column = 0; column < size; ++column)
            {
                EXPECT_NEAR(left[row][column], right[row][column], 1e-5)
                    << "row " << row << " column " << column;
            }
        }
    };

    expectSame(turned->result.properties->totalHessian->hessian,
               kept->result.properties->totalHessian->hessian,
               12);
    expectSame(turned->result.properties->totalHessian->responseContraction,
               kept->result.properties->totalHessian->responseContraction,
               12);
    expectSame(turned->result.properties->staticPolarizability->tensor,
               kept->result.properties->staticPolarizability->tensor,
               3);
}

// The fields no small run fills.
TEST(OrientationTest, TurnsPositionsAndAtomPairsBack) {
    Eigen::Matrix3d rotation;
    rotation << 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0; // x to y, y to -x.
    qcx::io::RunResult result;
    qcx::io::RunProperties properties;
    properties.nalewajski = qcx::io::RunNalewajski{};
    properties.nalewajski->bondOrders = {{0.0, 1.0, 2.0}, {1.0, 0.0, 3.0}, {2.0, 3.0, 0.0}};
    properties.esp = qcx::io::RunEspFit{{10.0, 11.0, 12.0}, 0.0, 0};
    qcx::io::RunQtaim qtaim;
    qtaim.bondCriticalPoints.push_back({.atomA = 0, .atomB = 2, .positionBohr = {0.0, 1.0, 5.0}});
    qtaim.bondCriticalPoints.back().bondPath = {{0.0, 2.0, 0.0}};
    qtaim.unconvergedSeeds = {{-1.0, 0.0, 0.0}};
    properties.qtaim = qtaim;
    result.properties = properties;

    // Atom 0 of the input is atom 1 of the turned molecule, and so on.
    qcx::driver::internal::TurnBack(result, rotation, {1, 2, 0});

    const auto& turned = *result.properties;
    EXPECT_EQ(turned.esp->charges, (std::vector<double>{11.0, 12.0, 10.0}));
    EXPECT_EQ(
        turned.nalewajski->bondOrders,
        (std::vector<std::vector<double>>{{0.0, 3.0, 1.0}, {3.0, 0.0, 2.0}, {1.0, 2.0, 0.0}}));
    EXPECT_EQ(turned.qtaim->bondCriticalPoints[0].atomA, 2u);
    EXPECT_EQ(turned.qtaim->bondCriticalPoints[0].atomB, 1u);
    EXPECT_EQ(turned.qtaim->bondCriticalPoints[0].positionBohr,
              (std::vector<double>{1.0, 0.0, 5.0}));
    EXPECT_EQ(turned.qtaim->bondCriticalPoints[0].bondPath[0],
              (std::vector<double>{2.0, 0.0, 0.0}));
    EXPECT_EQ(turned.qtaim->unconvergedSeeds[0], (std::vector<double>{0.0, 1.0, 0.0}));
    ASSERT_TRUE(result.orientation.has_value());
    EXPECT_EQ(result.orientation->rotation[0][1], -1.0);
}

TEST(OrientationTest, TurnsTheOneBodyGradient) {
    const Eigen::Matrix3d rotation = AnyRotation();
    const std::vector<double> oneBody = {0.7, -0.2, 0.1, 0.3, 0.4, -0.5};
    qcx::io::RunResult result;
    result.properties.emplace();
    result.properties->totalGradient.emplace();
    result.properties->totalGradient->terms.oneBody = oneBody;

    qcx::driver::internal::TurnBack(result, rotation, {0, 1});

    ASSERT_TRUE(result.properties->totalGradient->terms.oneBody.has_value());
    const std::vector<double>& turned = *result.properties->totalGradient->terms.oneBody;
    ASSERT_EQ(turned.size(), oneBody.size());

    for (std::size_t atom = 0; atom < 2; ++atom)
    {
        const Eigen::Vector3d given(
            oneBody[3 * atom], oneBody[3 * atom + 1], oneBody[3 * atom + 2]);
        const Eigen::Vector3d actual(turned[3 * atom], turned[3 * atom + 1], turned[3 * atom + 2]);
        EXPECT_LT((actual - rotation.transpose() * given).norm(), 1e-12);
    }
}

} // namespace
