// The [excited_states] block from an input file to the record and its JSON.
//
// The numbers of the states and gradients are tested in qcx-properties. Here a
// run must hand its own settings to them, state the results for the
// orientation of the input, and refuse what it cannot calculate before the SCF.

#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/refusals.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace {

qcx::Result<qcx::driver::RunOutcome> Calculate(std::string_view toml) {
    auto input = qcx::io::ParseRunInput(toml);

    if (!input.has_value())
    {
        return std::unexpected(input.error());
    }

    const auto validation = qcx::io::ValidateInput(*input);

    if (!validation.IsValid())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "validation: " + validation.issues.front()});
    }

    return qcx::driver::RunDriverOutcome(*input);
}

using Position = std::array<double, 3>;

std::string Atom(std::string_view symbol, const Position& position) {
    return "[\"" + std::string(symbol) + "\", " + std::to_string(position[0]) + ", " +
           std::to_string(position[1]) + ", " + std::to_string(position[2]) + "]";
}

// The finite-difference gradient test differentiates these energies, so the
// SCF gates stay tighter than the ladder's tight rung and are declared in
// tools/gate_sites_allowlist.txt.
// A water molecule without a symmetry axis along a coordinate axis; `shift`
// moves one coordinate of the first hydrogen atom.
std::string Water(std::string_view method, std::string_view blocks, double shift = 0.0) {
    return "[molecule]\nunits = \"bohr\"\natoms = [" + Atom("O", {0.0, 0.0, 0.2}) + ", " +
           Atom("H", {0.1, 1.45 + shift, -0.9}) + ", " + Atom("H", {0.0, -1.4, -0.95}) +
           "]\n[basis]\norbital = \"sto-3g\"\n[method]\nfock_builder = \"direct\"\n"
           "accuracy = \"kTight\"\n" +
           std::string(method) +
           "[scf]\nmax_iterations = 200\nenergy_tolerance = 1e-12\n"
           "density_tolerance = 1e-10\n" +
           std::string(blocks);
}

// The total energy of one state at a displaced geometry.
double StateEnergy(std::string_view method, std::string_view blocks, double shift) {
    auto outcome = Calculate(Water(method, blocks, shift));

    if (!outcome.has_value())
    {
        ADD_FAILURE() << outcome.error().message;
        return 0.0;
    }

    return outcome->result.properties->excitedStates->states.front().totalEnergyHartree;
}

} // namespace

TEST(ExcitedStatesRunTest, TheGradientIsTheDerivativeOfTheRecordedEnergy) {
    constexpr std::string_view kMethod = "type = \"rhf\"\n";
    constexpr std::string_view kStates = "[excited_states]\nroots = 1\nresidual_tolerance = 1e-9\n";
    auto outcome = Calculate(Water(kMethod, std::string(kStates) + "gradient_root = 1\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const auto& excited = *outcome->result.properties->excitedStates;
    ASSERT_TRUE(excited.gradient.has_value());
    EXPECT_NEAR(
        excited.gradient->totalEnergyHartree, excited.states.front().totalEnergyHartree, 1e-9);

    constexpr double kStep = 2.5e-3;
    const double derivative =
        (8.0 * (StateEnergy(kMethod, kStates, kStep) - StateEnergy(kMethod, kStates, -kStep)) -
         (StateEnergy(kMethod, kStates, 2.0 * kStep) -
          StateEnergy(kMethod, kStates, -2.0 * kStep))) /
        (12.0 * kStep);

    // The record sorts its atoms by element and then by coordinates, x first:
    // the displaced atom is the second hydrogen.
    ASSERT_EQ(excited.gradient->gradient.size(), 9u);
    EXPECT_NEAR(excited.gradient->gradient[4], derivative, 1e-7);
}

TEST(ExcitedStatesRunTest, ATurnedRunStatesItsVectorsForTheInput) {
    constexpr std::string_view kBlocks = "[excited_states]\ngradient_root = 1\nroots = 2\n";
    auto turned = Calculate(Water("type = \"rhf\"\n", kBlocks));
    auto asGiven = Calculate(
        Water("type = \"rhf\"\n", std::string(kBlocks) + "[symmetry]\nreorient = false\n"));
    ASSERT_TRUE(turned.has_value()) << turned.error().message;
    ASSERT_TRUE(asGiven.has_value()) << asGiven.error().message;
    const auto& first = *turned->result.properties->excitedStates;
    const auto& second = *asGiven->result.properties->excitedStates;

    for (std::size_t i = 0; i < 9; ++i)
    {
        EXPECT_NEAR(first.gradient->gradient[i], second.gradient->gradient[i], 1e-7) << i;
    }

    // The sign of a wavefunction is arbitrary, the products are not.
    for (std::size_t i = 0; i < 3; ++i)
    {
        EXPECT_NEAR(first.gradient->dipole[i], second.gradient->dipole[i], 1e-7) << i;

        for (std::size_t j = 0; j < 3; ++j)
        {
            const auto& one = first.states.front().transitionDipole;
            const auto& other = second.states.front().transitionDipole;
            EXPECT_NEAR(one[i] * one[j], other[i] * other[j], 1e-7) << i << ' ' << j;
        }
    }
}

TEST(ExcitedStatesRunTest, TheDocumentCarriesTheStates) {
    auto outcome = Calculate(Water("type = \"rhf\"\n",
                                   "[excited_states]\ncoupling = \"triplet\"\nmethod = \"tda\"\n"
                                   "roots = 3\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const auto document = nlohmann::json::parse(outcome->json);
    const auto& block = document.at("excited_states");
    EXPECT_EQ(block.at("coupling"), "triplet");
    EXPECT_EQ(block.at("method"), "tda");
    EXPECT_EQ(block.at("reference_kind"), "closed_shell");
    EXPECT_FALSE(block.contains("gradient"));
    ASSERT_EQ(block.at("states").size(), 3u);

    for (const auto& state : block.at("states"))
    {
        EXPECT_EQ(state.at("multiplicity"), 3);
        EXPECT_NEAR(state.at("spin_squared").get<double>(), 2.0, 1e-10);
        EXPECT_NEAR(state.at("oscillator_strength").get<double>(), 0.0, 1e-12);
        EXPECT_NEAR(state.at("energy_ev").get<double>(),
                    27.211386245988 * state.at("energy_hartree").get<double>(),
                    1e-10);
        ASSERT_FALSE(state.at("pairs").empty());

        // Five occupied orbitals and two virtual ones in this basis.
        EXPECT_LE(state.at("pairs").front().at("occupied"), 5);
        EXPECT_GE(state.at("pairs").front().at("virtual"), 6);
    }
}

TEST(ExcitedStatesRunTest, ARunWithoutTheBlockHasNoStates) {
    auto outcome = Calculate(Water("type = \"rhf\"\n", ""));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    EXPECT_FALSE(outcome->result.properties->excitedStates.has_value());
    EXPECT_FALSE(nlohmann::json::parse(outcome->json).contains("excited_states"));
}

TEST(ExcitedStatesRunTest, SpinFlipOfTheTripletGivesTheSingletOfHydrogen) {
    // Two electrons in two orbitals: the spin-flip states are the full
    // configuration interaction, whose lowest one is a singlet below the
    // triplet.
    for (const std::string_view method : {"rohf", "uhf"})
    {
        const std::string toml =
            "[molecule]\nunits = \"bohr\"\nmultiplicity = 3\n"
            "atoms = [[\"H\", 0.0, 0.0, 0.0], [\"H\", 0.0, 0.0, 1.4]]\n"
            "[basis]\norbital = \"sto-3g\"\n[method]\nfock_builder = \"direct\"\n"
            "accuracy = \"kTight\"\ntype = \"" +
            std::string(method) +
            "\"\n[symmetry]\nfull_group = false\n"
            "[excited_states]\ncoupling = \"spin_flip\"\nroots = 4\n";
        auto outcome = Calculate(toml);
        ASSERT_TRUE(outcome.has_value()) << method << ": " << outcome.error().message;
        const auto& excited = *outcome->result.properties->excitedStates;
        EXPECT_EQ(excited.method, "tda");
        ASSERT_EQ(excited.states.size(), 4u);
        const auto& ground = excited.states.front();
        EXPECT_LT(ground.energyHartree, 0.0);
        EXPECT_EQ(ground.multiplicity, std::optional<int>{1});
        EXPECT_EQ(ground.relativeEnergyHartree, std::optional<double>{0.0});

        // The exact energy in this basis at 1.4 Bohr [Szabo1989].
        EXPECT_NEAR(ground.totalEnergyHartree, -1.1373, 1e-4);
        EXPECT_EQ(ground.pairs.front().spin, "alpha_to_beta");
    }
}

TEST(ExcitedStatesRunTest, KohnShamGradientUsesTheGridOfTheRun) {
    constexpr std::string_view kMethod = "type = \"rks\"\nfunctional = \"pbe0\"\n";
    constexpr std::string_view kStates = "[grid]\nradial_points = 30\nangular_points = 50\n"
                                         "[excited_states]\nmethod = \"tda\"\nroots = 1\n"
                                         "residual_tolerance = 1e-9\n";
    auto outcome = Calculate(Water(kMethod, std::string(kStates) + "gradient_root = 1\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    constexpr double kStep = 2.5e-3;
    const double derivative =
        (8.0 * (StateEnergy(kMethod, kStates, kStep) - StateEnergy(kMethod, kStates, -kStep)) -
         (StateEnergy(kMethod, kStates, 2.0 * kStep) -
          StateEnergy(kMethod, kStates, -2.0 * kStep))) /
        (12.0 * kStep);

    // A coarse grid: only the derivative of the same grid agrees.
    EXPECT_NEAR(outcome->result.properties->excitedStates->gradient->gradient[4], derivative, 1e-7);
}

TEST(ExcitedStatesRunTest, WhatCannotBeCalculatedIsRefused) {
    auto fitted =
        Calculate("[molecule]\natoms = [[\"H\", 0.0, 0.0, 0.0], [\"H\", 0.0, 0.0, 0.74]]\n"
                  "[basis]\norbital = \"sto-3g\"\n[method]\naccuracy = \"kNormal\"\n"
                  "type = \"rhf\"\n"
                  "fock_builder = \"ri_j_link\"\n[excited_states]\nroots = 1\n");
    ASSERT_FALSE(fitted.has_value());
    EXPECT_EQ(fitted.error().id, qcx::properties::refusal::kResponseReferenceRouteUnserved.id);

    // One iteration cannot converge: these refusals come before the SCF.
    constexpr std::string_view kOneIteration = "[scf]\nmax_iterations = 1\n";
    auto longRange =
        Calculate("[molecule]\natoms = [[\"H\", 0.0, 0.0, 0.0], [\"H\", 0.0, 0.0, 0.74]]\n"
                  "[basis]\norbital = \"sto-3g\"\n[method]\naccuracy = \"kNormal\"\n"
                  "type = \"rks\"\n"
                  "functional = \"cam_b3lyp\"\nfock_builder = \"direct\"\n" +
                  std::string(kOneIteration) + "[excited_states]\ngradient_root = 1\n");
    ASSERT_FALSE(longRange.has_value());
    EXPECT_EQ(longRange.error().id,
              qcx::properties::refusal::kExcitedGradientFunctionalUnserved.id);

    auto pure =
        Calculate("[molecule]\nmultiplicity = 3\n"
                  "atoms = [[\"H\", 0.0, 0.0, 0.0], [\"H\", 0.0, 0.0, 0.74]]\n"
                  "[basis]\norbital = \"sto-3g\"\n[method]\naccuracy = \"kNormal\"\n"
                  "type = \"uks\"\n"
                  "functional = \"pbe\"\nfock_builder = \"direct\"\n" +
                  std::string(kOneIteration) + "[excited_states]\ncoupling = \"spin_flip\"\n");
    ASSERT_FALSE(pure.has_value());
    EXPECT_EQ(pure.error().id, qcx::response::refusal::kSpinFlipPureFunctional.id);
}
