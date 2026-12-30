// The excited-state gradient of a Kohn-Sham reference (excited_gradient.hpp):
// five-point differences of this library's own energies at 1e-7 Hartree/Bohr
// on a coarse grid, PySCF 2.15.1 on a fine one, and controls without the
// orbital response of the functional's terms.

#include "qcx/grid/refusals.hpp"
#include "qcx/grid/xc_transition_density.hpp"
#include "qcx/properties/excited_gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "spin_test_fixture.hpp"

#include <array>
#include <cmath>
#include <excgrid/kernel.hpp>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace qcx::properties {
namespace {

using response::ExcitationMethod;
using response::SpinCoupling;

constexpr std::size_t kRoot = 1;

struct Case {
    const char* name;
    const char* functional;
    bool openShell;
    SpinCoupling coupling;
    ExcitationMethod method;
};

std::string NameOf(const ::testing::TestParamInfo<Case>& info) {
    return info.param.name;
}

constexpr std::array<double, 9> kWaterAtoms = {
    0.0, 0.0, 0.12, 0.02, 1.45, -0.95, -0.03, -1.40, -1.0};
constexpr std::array<double, 9> kAmidogenAtoms = {
    0.0, 0.0, 0.14, 0.03, 1.52, -1.0, 0.0, -1.50, -0.97};

struct System {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
};

System SystemOf(bool openShell) {
    const std::array<double, 9>& atoms = openShell ? kAmidogenAtoms : kWaterAtoms;
    const std::string heavy = openShell ? "N" : "O";
    return System{*qcx::testing::BuildMolecule({{heavy, openShell ? 7 : 8}, {"H", 1}, {"H", 1}},
                                               {atoms.begin(), atoms.end()},
                                               0,
                                               openShell ? 2 : 1),
                  *qcx::testing::LoadSto3gBasis({heavy, "H"})};
}

struct Solution {
    qcx::scf::SpinGradientReference reference;
    ExcitedStatesResult spectrum;
};

qcx::Result<Solution> Solve(const qcx::molecule::Molecule& molecule,
                            const qcx::basisset::BasisSet& basis,
                            const Case& which,
                            const qcx::grid::XcGridSettings& grid) {
    Solution solution;

    if (which.openShell)
    {
        auto reference = qcx::testing::MakeSpinReference(
            molecule, basis, std::string(which.functional), std::nullopt, grid);

        if (!reference.has_value())
        {
            return std::unexpected(reference.error());
        }

        solution.reference = std::move(*reference);
    } else
    {
        auto reference =
            qcx::testing::MakeClosedShellKsReference(molecule, basis, which.functional, grid);

        if (!reference.has_value())
        {
            return std::unexpected(reference.error());
        }

        solution.reference = qcx::scf::ToSpinGradientReference(*reference);
    }

    ExcitedStatesOptions options;
    options.xc = TotalGradientXcOptions{which.functional, grid, 0.0, {}};
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.method = which.method;
    options.roots = 4;
    options.residualTolerance = 1e-9;
    options.energyTolerance = 1e-10;
    options.transitionProperties = false;
    auto spectrum =
        ComputeExcitedStates(molecule, basis, solution.reference, which.coupling, options);

    if (!spectrum.has_value())
    {
        return std::unexpected(spectrum.error());
    }

    solution.spectrum = std::move(*spectrum);
    return solution;
}

ExcitedGradientOptions GradientOptions(const Case& which, const qcx::grid::XcGridSettings& grid) {
    ExcitedGradientOptions options;
    options.ground.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.ground.eri.screen = false;
    options.ground.useDensityScreening = false;
    options.ground.xc = TotalGradientXcOptions{which.functional, grid, 0.0, {}};
    options.zVectorTolerance = 1e-10;
    return options;
}

qcx::grid::XcGridSettings CoarseGrid() {
    qcx::grid::XcGridSettings grid;
    grid.radialPoints = 30;
    grid.angularPoints = 50;
    return grid;
}

class ExcitedGradientXcTest : public ::testing::TestWithParam<Case> {};

TEST_P(ExcitedGradientXcTest, TheGradientIsTheFivePointDifferenceOfTheEnergy) {
    constexpr double kStep = 4e-3;
    constexpr std::size_t kCoordinate = 4;
    constexpr std::array<double, 4> kOffsets = {-2.0, -1.0, 1.0, 2.0};
    constexpr std::array<double, 4> kWeights = {1.0 / 12.0, -8.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0};
    const Case& which = GetParam();
    const System system = SystemOf(which.openShell);
    // A coarse grid turns the motion of its points and weights into a large
    // part of the gradient, so their loss could not hide.
    const auto grid = CoarseGrid();
    const auto center = Solve(system.molecule, system.basis, which, grid);
    ASSERT_TRUE(center.has_value()) << center.error().message;
    const auto gradient = ComputeExcitedStateGradient(system.molecule,
                                                      system.basis,
                                                      center->reference,
                                                      center->spectrum,
                                                      kRoot,
                                                      GradientOptions(which, grid));
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    EXPECT_NEAR(gradient->reconstructedEnergy, gradient->excitationEnergy, 1e-8);
    EXPECT_LT(gradient->lagrangianAsymmetry, 1e-7);
    double difference = 0.0;
    double excitation = 0.0;

    for (std::size_t point = 0; point < kOffsets.size(); ++point)
    {
        const auto moved =
            qcx::testing::DisplaceMolecule(system.molecule, kCoordinate, kStep * kOffsets[point]);
        ASSERT_TRUE(moved.has_value());
        const auto solution = Solve(*moved, system.basis, which, grid);
        ASSERT_TRUE(solution.has_value()) << solution.error().message;
        const auto match =
            MatchExcitedState(system.basis,
                              {&system.molecule, &center->reference, &center->spectrum},
                              kRoot,
                              {&*moved, &solution->reference, &solution->spectrum});
        ASSERT_TRUE(match.has_value()) << match.error().message;
        const double energy = solution->spectrum.states[match->root].energy;
        excitation += kWeights[point] / kStep * energy;
        difference += kWeights[point] / kStep * (solution->reference.totalEnergy + energy);
    }

    EXPECT_NEAR(gradient->excitationGradient(kCoordinate), excitation, 1e-7);
    EXPECT_NEAR(gradient->gradient(kCoordinate), difference, 1e-7);

    // Controls: without the motion of the weights, or without the functional's
    // part as a whole, the comparison fails by far more than its bar.
    const double without = gradient->excitationGradient(kCoordinate) - excitation;
    EXPECT_GT(std::abs(without - gradient->terms.gridWeights(kCoordinate)), 1e-5);
    EXPECT_GT(std::abs(without - gradient->terms.exchangeCorrelation(kCoordinate)), 1e-3);

    for (Eigen::Index axis = 0; axis < 3; ++axis)
    {
        EXPECT_NEAR(gradient->excitationGradient(axis) + gradient->excitationGradient(axis + 3) +
                        gradient->excitationGradient(axis + 6),
                    0.0,
                    1e-8);
    }
}

INSTANTIATE_TEST_SUITE_P(
    References,
    ExcitedGradientXcTest,
    ::testing::Values(
        Case{
            "SlaterRksSingletTda", "slater", false, SpinCoupling::kSinglet, ExcitationMethod::kTda},
        Case{"PbeRksSingletRpa", "pbe", false, SpinCoupling::kSinglet, ExcitationMethod::kRpa},
        Case{"Pbe0RksTripletTda", "pbe0", false, SpinCoupling::kTriplet, ExcitationMethod::kTda},
        Case{"TpssRksSingletRpa", "tpss", false, SpinCoupling::kSinglet, ExcitationMethod::kRpa},
        Case{"Pbe0UksTda", "pbe0", true, SpinCoupling::kUnrestricted, ExcitationMethod::kTda},
        Case{"PbeUksRpa", "pbe", true, SpinCoupling::kUnrestricted, ExcitationMethod::kRpa}),
    NameOf);

struct PyscfCase {
    Case which;
    double energy;
    std::array<double, 9> gradient;
};

std::string PyscfNameOf(const ::testing::TestParamInfo<PyscfCase>& info) {
    return info.param.which.name;
}

// The row of a listed atom in the molecule, which orders its atoms itself.
std::size_t RowOfAtom(const qcx::molecule::Molecule& molecule, bool openShell, std::size_t atom) {
    const std::array<double, 9>& atoms = openShell ? kAmidogenAtoms : kWaterAtoms;

    for (std::size_t row = 0; row < 3; ++row)
    {
        if (molecule.CoordinatesBohr()(row, 1) == atoms[3 * atom + 1])
        {
            return row;
        }
    }

    ADD_FAILURE() << "the molecule has no such atom";
    return 0;
}

class ExcitedGradientPyscfTest : public ::testing::TestWithParam<PyscfCase> {};

// PySCF leaves the motion of the grid out of the excited-state part, so its
// numbers are good to the grid's error, and so is the bar.
TEST_P(ExcitedGradientPyscfTest, TheGradientMatchesOnAFineGrid) {
    const PyscfCase& expected = GetParam();
    const Case& which = expected.which;
    const System system = SystemOf(which.openShell);
    qcx::grid::XcGridSettings grid;
    grid.radialPoints = 99;
    grid.angularPoints = 434;
    const auto solution = Solve(system.molecule, system.basis, which, grid);
    ASSERT_TRUE(solution.has_value()) << solution.error().message;
    const auto gradient = ComputeExcitedStateGradient(system.molecule,
                                                      system.basis,
                                                      solution->reference,
                                                      solution->spectrum,
                                                      kRoot,
                                                      GradientOptions(which, grid));
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    EXPECT_NEAR(gradient->excitationEnergy, expected.energy, 2e-6);

    for (std::size_t coordinate = 0; coordinate < 9; ++coordinate)
    {
        const auto index = static_cast<Eigen::Index>(
            3 * RowOfAtom(system.molecule, which.openShell, coordinate / 3) + coordinate % 3);
        EXPECT_NEAR(gradient->gradient(index), expected.gradient[coordinate], 2e-5)
            << "coordinate " << coordinate;
    }
}

INSTANTIATE_TEST_SUITE_P(
    References,
    ExcitedGradientPyscfTest,
    ::testing::Values(
        PyscfCase{
            {"PbeRksSingletTda", "pbe", false, SpinCoupling::kSinglet, ExcitationMethod::kTda},
            5.1308821882e-01,
            {-3.1529810122e-03,
             -1.9021694921e-02,
             -5.6818048984e-01,
             -3.0755060109e-03,
             -2.5217293348e-01,
             2.6720694594e-01,
             6.2284471523e-03,
             2.7119452517e-01,
             3.0097350747e-01}},
        PyscfCase{
            {"Pbe0RksSingletRpa", "pbe0", false, SpinCoupling::kSinglet, ExcitationMethod::kRpa},
            5.2728640057e-01,
            {-3.1156864472e-03,
             -2.0413829830e-02,
             -5.5577021016e-01,
             -2.9568041707e-03,
             -2.4352696037e-01,
             2.6071526160e-01,
             6.0724330972e-03,
             2.6394071189e-01,
             2.9505491872e-01}},
        PyscfCase{
            {"Pbe0RksTripletTda", "pbe0", false, SpinCoupling::kTriplet, ExcitationMethod::kTda},
            4.5886317404e-01,
            {-7.5508677227e-04,
             1.9314372049e-02,
             -2.1998431084e-01,
             -5.1829815087e-03,
             -3.2815868857e-01,
             1.0989544478e-01,
             5.9379829808e-03,
             3.0884431810e-01,
             1.1008874119e-01}},
        PyscfCase{
            {"TpssRksSingletRpa", "tpss", false, SpinCoupling::kSinglet, ExcitationMethod::kRpa},
            5.3331770055e-01,
            {-3.2256995312e-03,
             -1.8996620972e-02,
             -5.8313728158e-01,
             -3.0953479315e-03,
             -2.5539762207e-01,
             2.7450641570e-01,
             6.3215277410e-03,
             2.7439539651e-01,
             3.0862919814e-01}},
        PyscfCase{{"Pbe0UksTda", "pbe0", true, SpinCoupling::kUnrestricted, ExcitationMethod::kTda},
                  3.4069482545e-01,
                  {3.9417255501e-03,
                   -1.4204291234e-02,
                   -3.0807254050e-01,
                   -2.5562005688e-03,
                   -6.0246884954e-02,
                   1.4839383579e-01,
                   -1.3853451617e-03,
                   7.4451128252e-02,
                   1.5967862343e-01}},
        PyscfCase{{"PbeUksRpa", "pbe", true, SpinCoupling::kUnrestricted, ExcitationMethod::kRpa},
                  3.3323144058e-01,
                  {4.1607404609e-03,
                   -1.3393831343e-02,
                   -3.2400528068e-01,
                   -2.7841466643e-03,
                   -7.2244041847e-02,
                   1.5672447148e-01,
                   -1.3763857415e-03,
                   8.5637816457e-02,
                   1.6728064424e-01}}),
    PyscfNameOf);

TEST(ExcitedGradientFunctionalTest, UnservedFunctionalsAreRefusedByName) {
    EXPECT_TRUE(CheckExcitedGradientFunctional("pbe0").has_value());
    EXPECT_TRUE(CheckExcitedGradientFunctional("tpss").has_value());
    const auto separated = CheckExcitedGradientFunctional("cam_b3lyp");
    ASSERT_FALSE(separated.has_value());
    EXPECT_EQ(separated.error().id, refusal::kExcitedGradientFunctionalUnserved.id);
    const auto unknown = CheckExcitedGradientFunctional("no_such_functional");
    ASSERT_FALSE(unknown.has_value());
    EXPECT_EQ(unknown.error().code, qcx::ErrorCode::kInvalidArgument);
}

// A stub supplies only the masks, so the tier check is exercised on a known
// partial cover independent of the shipped functionals.
class TierMaskFunctional final : public excgrid::XcFunctional {
public:
    explicit TierMaskFunctional(const excgrid::ComponentMask& third) : _third(third) {}

    [[nodiscard]] bool UsesGradient() const override {
        return false;
    }

    [[nodiscard]] double ExchangeFraction() const override {
        return 0.0;
    }

    [[nodiscard]] excgrid::ComponentMask RequiredMask() const override {
        excgrid::ComponentMask mask;
        mask.Set(excgrid::Component::RhoA);
        mask.Set(excgrid::Component::RhoB);
        return mask;
    }

    [[nodiscard]] excgrid::ComponentMask SecondDerivativeMask() const noexcept override {
        return RequiredMask();
    }

    [[nodiscard]] excgrid::ComponentMask ThirdDerivativeMask() const noexcept override {
        return _third;
    }

    [[nodiscard]] excgrid::KernelStatus EvaluatePoint(const excgrid::PointInputs& inputs,
                                                      excgrid::PointResult& result) const override {
        (void)inputs;
        (void)result;
        return excgrid::KernelStatus::kRefusedUnsupportedCapability;
    }

private:
    excgrid::ComponentMask _third;
};

TEST(ExcitedGradientFunctionalTest, ThirdDerivativeMasksAreCheckedBeforeAdmission) {
    const TierMaskFunctional absent(excgrid::ComponentMask{});
    const auto absentRefused = qcx::grid::CheckXcTransitionTiers(absent);
    ASSERT_FALSE(absentRefused.has_value());
    EXPECT_EQ(absentRefused.error().id, qcx::grid::refusal::kXcTierRefused.id);

    excgrid::ComponentMask partialMask;
    partialMask.Set(excgrid::Component::RhoA);
    const TierMaskFunctional partial(partialMask);
    const auto partialRefused = qcx::grid::CheckXcTransitionTiers(partial);
    ASSERT_FALSE(partialRefused.has_value());
    EXPECT_EQ(partialRefused.error().id, qcx::grid::refusal::kXcTierRefused.id);

    excgrid::ComponentMask fullMask;
    fullMask.Set(excgrid::Component::RhoA);
    fullMask.Set(excgrid::Component::RhoB);
    const TierMaskFunctional full(fullMask);
    EXPECT_TRUE(qcx::grid::CheckXcTransitionTiers(full).has_value());
}

} // namespace
} // namespace qcx::properties
