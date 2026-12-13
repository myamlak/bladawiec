// The total analytic gradient (schema 46) started from a user's INPUT FILE:
// one .toml on disk, the way `qcx run <file.toml>` starts a run, and the block
// read back both from the structured record and from its JSON text.
//
// The acceptance is six claims. First, an rhf run that asks for the gradient
// records every term of the decomposition, and the terms sum to the total -
// the block cannot disagree with itself. Second, the block is ABSENT when the
// key was not written (the null-honesty rule: absent, never a zero-filled
// block). Third, a [dispersion] block adds the dispersion term and its
// energy, matching the record's own `dispersion` energy - the same
// EvaluateDispersionGradient call - and a run without one carries neither
// key inside the block. Fourth, every refusal the properties entry states is
// refused by name through the driver: a non-converged SCF and a non-stationary
// reference, while a D4 run that asks for the gradient carries the module's
// charge-relaxed term and one that asks for the energy alone carries none.
// Fifth, the run's [method] accuracy reaches the
// assembly: the two-electron derivative walk's screening counts in the block
// move with the preset, so a kLoose run's block carries the kLoose-derived
// figure rather than the kNormal default. Sixth, a restricted Kohn-Sham run
// records the exchange-correlation term beside the Hartree-Fock ones, and its
// analytic gradient agrees with a
// central difference of the run's own total energy - the gradient
// differentiates the energy the run reports.

#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// One unique .toml per call: a row that reused a path would read the previous
// row's bytes if a write ever failed halfway (the ks_input_file_test rule).
std::filesystem::path TempInputPath(std::string_view tag) {
    static int counter = 0;
    return std::filesystem::temp_directory_path() /
           ("qcx-total-gradient-" + std::string(tag) + "-" + std::to_string(counter++) + ".toml");
}

// Writes \p toml to a fresh file and parses THAT, so the run's input is the
// bytes on disk, not the string this file holds.
qcx::Result<qcx::io::RunInput> ParseFile(const std::filesystem::path& path, std::string_view toml) {
    {
        std::ofstream stream(path, std::ios::out | std::ios::binary | std::ios::trunc);

        if (!stream)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kIOError, "cannot write " + path.string()});
        }

        stream << toml;

        if (!stream)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kIOError, "cannot write " + path.string()});
        }
    }

    return qcx::io::ParseRunInputFile(path);
}

// One run from a written file, validated and driven exactly as the command
// line drives it (main.cpp: ParseRunInputFile, ValidateInput, RunDriverOutcome).
qcx::Result<qcx::driver::RunOutcome> RunFile(const std::filesystem::path& path,
                                             std::string_view toml) {
    auto input = ParseFile(path, toml);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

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

// The fixture: hydrogen/STO-3G in Angstrom, with the [method] body a row
// chooses (so the refusal rows can name another method) and an optional
// trailing block. Everything except those two pieces is identical between two
// runs, so whatever separates their records is those two blocks.
std::string HydrogenToml(std::string_view methodBody, std::string_view trailing = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(methodBody) +
           R"(accuracy = "kNormal"
)" + std::string(trailing);
}

// H2 with explicit positions in Angstrom, for the finite-difference rows that
// move one atom at a time.
std::string HydrogenTomlAt(const std::array<std::array<double, 3>, 2>& positions,
                           std::string_view methodBody,
                           std::string_view trailing = {}) {
    std::ostringstream atoms;
    atoms << std::setprecision(17);

    for (std::size_t atom = 0; atom < positions.size(); ++atom)
    {
        atoms << (atom == 0 ? "" : ", ") << "[\"H\", " << positions[atom][0] << ", "
              << positions[atom][1] << ", " << positions[atom][2] << "]";
    }

    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [)") +
           atoms.str() + R"(]

[basis]
orbital = "sto-3g"

[method]
)" + std::string(methodBody) +
           R"(accuracy = "kNormal"
)" + std::string(trailing);
}

// The same water in CANONICAL molecule order, at a caller-chosen geometry.
// Molecule::Create renumbers atoms by (Z, x, y, z), so the record's gradient
// comes back hydrogens first (y decides between them) and oxygen last - not
// necessarily in the order `atoms` was written. A finite-difference row that
// displaces a written coordinate and compares it with `gradient[3 * atom +
// direction]` needs the two orders to coincide, and this fixture is the file
// order that is already canonical. Symbols follow the order: H, H, O.
using WaterAngstromPositions = std::array<std::array<double, 3>, 3>;

std::string CanonicalWaterToml(const WaterAngstromPositions& positions,
                               std::string_view methodBody,
                               std::string_view trailing = {},
                               int charge = 0,
                               int multiplicity = 1) {
    static constexpr std::array<std::string_view, 3> kSymbols{"H", "H", "O"};

    std::ostringstream text;
    text << "[molecule]\ncharge = " << charge << "\nmultiplicity = " << multiplicity
         << "\natoms = [";

    for (std::size_t atom = 0; atom < kSymbols.size(); ++atom)
    {
        // Full round-trip precision, so the coordinates on disk are the ones
        // the caller displaced.
        text << (atom == 0 ? "[\"" : ", [\"") << kSymbols[atom] << "\", " << std::setprecision(17)
             << positions[atom][0] << ", " << positions[atom][1] << ", " << positions[atom][2]
             << "]";
    }

    text << "]\n\n[basis]\norbital = \"sto-3g\"\n\n[method]\n"
         << methodBody << "accuracy = \"kNormal\"\n"
         << trailing;

    return text.str();
}

// Stretched H2 at 5.75 Angstrom: the one off-diagonal canonical quartet's
// density-weighted Schwarz bound sits between the kLoose and kNormal screen
// thresholds, so the two presets' derivative walks count it differently (the
// measured crossings are ~5.2 and ~6.3 Angstrom). The accuracy word is the
// only thing that differs between the two runs this fixture is used for.
std::string StretchedHydrogenToml(std::string_view accuracy) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 5.75]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"
)") + "accuracy = \"" +
           std::string(accuracy) + "\"\n\n" + R"([properties]
total_gradient = true
)";
}

constexpr std::string_view kRhfBody = R"(type = "rhf"
fock_builder = "direct"
)";

constexpr std::string_view kRequest = "[properties]\ntotal_gradient = true\n";

// The Kohn-Sham row's method: PBE on the direct builder. The builder is
// stated rather than left to the auto ladder for the reason the finite-
// difference row gives - a pure functional's ladder resolves to the RI-J
// approximation, whose fitted Coulomb energy is not the operator the gradient
// assembly differentiates.
constexpr std::string_view kKohnShamBody = R"(type = "rks"
functional = "pbe"
fock_builder = "direct"
)";

// The unrestricted lane's method: the direct builder for the same reason as
// the Kohn-Sham row - the spin assembly differentiates the exact operator.
constexpr std::string_view kUnrestrictedBody = R"(type = "uhf"
fock_builder = "direct"
)";

// The restricted open-shell Kohn-Sham lane's method, and the symmetry key
// the validator requires on it: the labeling stage symmetrizes the occupied
// space without preserving the closed/open split the method is built from.
constexpr std::string_view kRestrictedOpenShellKsBody = R"(type = "roks"
functional = "pbe"
fock_builder = "direct"
)";

constexpr std::string_view kNoFullGroup = "[symmetry]\nfull_group = false\n";

// The SCF the finite-difference row needs: the difference divides an SCF
// energy error by 2h, so the operating 1e-8 energy gate would put a ~2.6e-6
// floor under the comparison (h = 1e-3 Angstrom on the first side). At 1e-10
// the floor is 2.6e-8, orders below the bar. The pair is the kTight rung
// (1e-10/1e-8), not a private gate.
constexpr std::string_view kTightScf =
    "[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n";

// The open-shell rows' SCF: the kTight rung with DIIS off. The unrestricted
// lane's returned orbitals with DIIS on sit about 1e-5 off stationary in the
// spin assembly's measure (the extrapolated-Fock carve-out UhfResult
// documents), which the stationarity gate refuses; the plain fixed point is
// stationary. 400 iterations is the cap the module fixture converges the same
// cation within.
constexpr std::string_view kOpenShellScf =
    "[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\nmax_iterations = 400\n"
    "use_diis = false\n";

// The Kohn-Sham row's reference geometry: WaterToml's water, written in the
// canonical atom order (H at y = -0.757, H at y = +0.757, then O).
constexpr WaterAngstromPositions kCanonicalWaterAngstrom{
    {{0.0, -0.757, -0.469}, {0.0, 0.757, -0.469}, {0.0, 0.0, 0.117}}};

// The OH radical in CANONICAL molecule order (H at the origin, O above it;
// Molecule::Create orders H before O by Z). Nine electrons, alpha 5, beta 4:
// a real closed/open split, and a system the roks loop converges from the
// default guess at the tightened tolerances.
using OhAngstromPositions = std::array<std::array<double, 3>, 2>;

std::string CanonicalOhToml(const OhAngstromPositions& positions,
                            std::string_view methodBody,
                            std::string_view trailing = {}) {
    static constexpr std::array<std::string_view, 2> kSymbols{"H", "O"};

    std::ostringstream text;
    text << "[molecule]\ncharge = 0\nmultiplicity = 2\natoms = [";

    for (std::size_t atom = 0; atom < kSymbols.size(); ++atom)
    {
        text << (atom == 0 ? "[\"" : ", [\"") << kSymbols[atom] << "\", " << std::setprecision(17)
             << positions[atom][0] << ", " << positions[atom][1] << ", " << positions[atom][2]
             << "]";
    }

    text << "]\n\n[basis]\norbital = \"sto-3g\"\n\n[method]\n"
         << methodBody << "accuracy = \"kNormal\"\n"
         << trailing;

    return text.str();
}

// OH's reference geometry: H at the origin, O 0.97 Angstrom above it.
constexpr OhAngstromPositions kCanonicalOhAngstrom{{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.97}}};

} // namespace

TEST(TotalGradientTest, InputFileRunRecordsEveryTermAndTheTotal) {
    // The plain operating defaults of the [scf] block: the emission rows are
    // what a user's file does, and measurement says a converged reference
    // from this SCF sits far inside the assembly's stationarity gate (H2 at
    // the default gates: max|2 F_ai| = 5.3e-16 against the 1e-6 gate).
    const auto path = TempInputPath("rhf");
    auto outcome = RunFile(path, HydrogenToml(kRhfBody, kRequest));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value())
        << "the requested total_gradient block is absent from the record";

    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    const std::size_t expected = std::size_t{3} * 2;

    EXPECT_EQ(total.gradient.size(), expected);

    for (const std::vector<double>* term : {&total.terms.oneElectron,
                                            &total.terms.nuclearRepulsion,
                                            &total.terms.coulomb,
                                            &total.terms.exchange,
                                            &total.terms.energyWeighted})
    {
        EXPECT_EQ(term->size(), expected);
    }

    // The dispersion term is absent, not zero-filled, and the energy follows
    // the same rule.
    EXPECT_FALSE(total.terms.dispersion.has_value());
    EXPECT_FALSE(total.energies.dispersion.has_value());

    // The total is the terms summed in the documented order, entry for entry.
    for (std::size_t i = 0; i < expected; ++i)
    {
        EXPECT_DOUBLE_EQ(total.gradient[i],
                         total.terms.oneElectron[i] + total.terms.nuclearRepulsion[i] +
                             total.terms.coulomb[i] + total.terms.exchange[i] +
                             total.terms.energyWeighted[i]);
    }

    // The block's energies are the record's own: the reference SCF energy and
    // the run's total (no correction on this run).
    EXPECT_NEAR(total.energies.electronic, result.electronicEnergyHartree, 1e-12);
    EXPECT_NEAR(total.energies.total, result.totalEnergyHartree, 1e-12);
    EXPECT_NEAR(
        total.energies.total, total.energies.electronic + total.energies.nuclearRepulsion, 1e-12);
    EXPECT_LE(total.stationarityResidual, 1e-6);
    EXPECT_LE(total.energyResidualHartree, 1e-8);

    // The dimensions the assembly reports. No response is solved, so the
    // record carries no solve report (schema 52).
    EXPECT_EQ(total.sizes.atomCount, 2u);
    EXPECT_EQ(total.sizes.numBasisFunctions, 2u);
    EXPECT_EQ(total.sizes.numOccupied, 1u);
    EXPECT_EQ(total.sizes.numVirtual, 1u);

    // Every walk that must visit something did. `quartets` counts the
    // quartets differentiated and `screened_quartets` the ones discarded, so
    // the two are disjoint visits and no order between them holds.
    EXPECT_GT(total.counts.oneElectron.overlapTuples, 0u);
    EXPECT_GT(total.counts.oneElectron.kineticTuples, 0u);
    EXPECT_GT(total.counts.twoElectron.quartets, 0u);

    // Translation invariance: the gradient's Cartesian components sum to zero
    // over the atoms (a rigid translation moves no energy). H2 lies on z, so
    // every x and y component is zero by symmetry as well.
    for (std::size_t d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(total.gradient[d] + total.gradient[3 + d], 0.0, 1e-6) << "direction " << d;
    }

    EXPECT_NEAR(total.gradient[0], 0.0, 1e-10);
    EXPECT_NEAR(total.gradient[1], 0.0, 1e-10);
    EXPECT_NEAR(total.gradient[3], 0.0, 1e-10);
    EXPECT_NEAR(total.gradient[4], 0.0, 1e-10);

    // The JSON round-trip: the document carries the same block, with the same
    // numbers, and the absent dispersion pair stays absent.
    const nlohmann::json document = nlohmann::json::parse(outcome->json);
    ASSERT_TRUE(document.contains("total_gradient"));
    const nlohmann::json& block = document.at("total_gradient");

    EXPECT_EQ(block.at("gradient").size(), expected);
    EXPECT_FALSE(block.at("terms").contains("dispersion"));
    EXPECT_FALSE(block.at("energies").contains("dispersion_hartree"));
    EXPECT_EQ(block.at("sizes").at("atom_count").get<std::size_t>(), 2u);
    EXPECT_EQ(block.at("sizes").at("num_basis_functions").get<std::size_t>(), 2u);
    EXPECT_EQ(block.at("sizes").at("num_occupied").get<std::size_t>(), 1u);
    EXPECT_EQ(block.at("sizes").at("num_virtual").get<std::size_t>(), 1u);
    EXPECT_FALSE(block.contains("response"));
    EXPECT_FALSE(block.contains("right_hand_side_terms"));
    EXPECT_FALSE(block.at("terms").contains("response"));
    EXPECT_DOUBLE_EQ(block.at("gradient").at(0).get<double>(), total.gradient[0]);
    EXPECT_DOUBLE_EQ(block.at("stationarity_residual").get<double>(), total.stationarityResidual);
    EXPECT_DOUBLE_EQ(block.at("energy_residual_hartree").get<double>(),
                     total.energyResidualHartree);

    for (const char* key :
         {"one_electron", "nuclear_repulsion", "coulomb", "exchange", "energy_weighted"})
    {
        EXPECT_TRUE(block.at("terms").contains(key)) << key;
        EXPECT_EQ(block.at("terms").at(key).size(), expected) << key;
    }
}

TEST(TotalGradientTest, TheBlockIsAbsentWhenTheKeyWasNotWritten) {
    // The null-honesty rule: an unrequested analysis is absent from the
    // document, never a zero-filled block a consumer could read as a computed
    // zero gradient.
    const auto path = TempInputPath("no-request");
    auto outcome = RunFile(path, HydrogenToml(kRhfBody));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    ASSERT_TRUE(outcome->result.properties.has_value());
    EXPECT_FALSE(outcome->result.properties->totalGradient.has_value());
    EXPECT_EQ(outcome->json.find("total_gradient"), std::string::npos);
}

TEST(TotalGradientTest, TheMethodAccuracyPresetScreensTheGradientWalk) {
    // The [method] accuracy is the assembly's ONE screening preset, and the
    // driver must hand it to TotalGradientOptions::eri.accuracy, which the
    // two-electron derivative walk reads. The walk's own screened count is
    // therefore the block's evidence of the preset the gradient ran at: the
    // same fixture at the same geometry must report a kLoose-derived split on
    // the kLoose run and a kNormal-derived split on the kNormal one. If the
    // driver dropped the preset (the kNormal default), the kLoose block would
    // carry kNormal's counts and this row would fail.
    const auto loosePath = TempInputPath("accuracy-kloose");
    auto loose = RunFile(loosePath, StretchedHydrogenToml("kLoose"));
    ASSERT_TRUE(loose.has_value()) << loose.error().message;

    const auto normalPath = TempInputPath("accuracy-knormal");
    auto normal = RunFile(normalPath, StretchedHydrogenToml("kNormal"));
    ASSERT_TRUE(normal.has_value()) << normal.error().message;

    ASSERT_TRUE(loose->result.properties.has_value());
    ASSERT_TRUE(normal->result.properties.has_value());
    ASSERT_TRUE(loose->result.properties->totalGradient.has_value());
    ASSERT_TRUE(normal->result.properties->totalGradient.has_value());

    const qcx::io::RunTotalGradientTwoElectronCounts& looseCounts =
        loose->result.properties->totalGradient->counts.twoElectron;
    const qcx::io::RunTotalGradientTwoElectronCounts& normalCounts =
        normal->result.properties->totalGradient->counts.twoElectron;

    // Same walk, different screen: both runs visit the same canonical
    // quartets, and the preset decides which side of the screen each falls on.
    EXPECT_EQ(looseCounts.quartets + looseCounts.screenedQuartets,
              normalCounts.quartets + normalCounts.screenedQuartets);

    // The kLoose block carries the kLoose-derived figure - one quartet
    // screened - and not the kNormal one (none screened).
    EXPECT_EQ(looseCounts.quartets, 5u);
    EXPECT_EQ(looseCounts.screenedQuartets, 1u);
    EXPECT_EQ(normalCounts.quartets, 6u);
    EXPECT_EQ(normalCounts.screenedQuartets, 0u);
    EXPECT_GT(looseCounts.screenedQuartets, normalCounts.screenedQuartets);
    EXPECT_LT(looseCounts.quartets, normalCounts.quartets);

    // The document carries the same kLoose-derived figures.
    const nlohmann::json document = nlohmann::json::parse(loose->json);
    const nlohmann::json& counted = document.at("total_gradient").at("counts").at("two_electron");

    EXPECT_EQ(counted.at("quartets").get<std::size_t>(), 5u);
    EXPECT_EQ(counted.at("screened_quartets").get<std::size_t>(), 1u);
}

TEST(TotalGradientTest, AD3RequestAddsTheTermAndTheEnergyTheRecordReports) {
    const auto path = TempInputPath("d3");
    auto outcome = RunFile(path,
                           HydrogenToml(kRhfBody,
                                        "[dispersion]\nform = \"d3\"\n"
                                        "[properties]\ntotal_gradient = true\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    ASSERT_TRUE(result.dispersion.has_value());

    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    const std::size_t expected = std::size_t{3} * 2;

    ASSERT_TRUE(total.terms.dispersion.has_value());
    ASSERT_TRUE(total.energies.dispersion.has_value());
    EXPECT_EQ(total.terms.dispersion->size(), expected);

    // The same correction energy the top-level `dispersion` block reports.
    // The two come from different kernels' calls - the block from
    // EvaluateDispersion, the gradient term from EvaluateDispersionGradient -
    // so they agree to the 1e-14 the properties suite measured, not bit for
    // bit.
    EXPECT_NEAR(*total.energies.dispersion, result.dispersion->energyHartree, 1e-14);
    EXPECT_NEAR(total.energies.total,
                total.energies.electronic + total.energies.nuclearRepulsion +
                    *total.energies.dispersion,
                1e-12);

    // The term is a real contribution, not a zero vector.
    double magnitude = 0.0;

    for (const double value : *total.terms.dispersion)
    {
        magnitude += std::abs(value);
    }

    EXPECT_GT(magnitude, 0.0);
    EXPECT_DOUBLE_EQ(total.gradient[0],
                     total.terms.oneElectron[0] + total.terms.nuclearRepulsion[0] +
                         total.terms.coulomb[0] + total.terms.exchange[0] +
                         total.terms.energyWeighted[0] + (*total.terms.dispersion)[0]);

    // The JSON carries both members in this shape.
    const nlohmann::json document = nlohmann::json::parse(outcome->json);
    const nlohmann::json& block = document.at("total_gradient");
    EXPECT_TRUE(block.at("terms").contains("dispersion"));
    EXPECT_TRUE(block.at("energies").contains("dispersion_hartree"));
    // `d3` has one zero-damping derivative, so its record names no tier.
    EXPECT_FALSE(block.contains("dispersion_tier"));
    EXPECT_DOUBLE_EQ(block.at("energies").at("dispersion_hartree").get<double>(),
                     *total.energies.dispersion);
}

TEST(TotalGradientTest, TheD4TermIsTheEnergysDerivative) {
    // The plan's item-4 acceptance: the total gradient with a `d4` correction
    // is the derivative of the total energy the record reports, at 1e-7. The
    // module's own gradient FD is the 1e-6 seam check; this row differentiates
    // the whole surface (SCF plus the charge-relaxed D4 term).
    const std::array<std::array<double, 3>, 2> geometry{std::array<double, 3>{0.0, 0.0, 0.0},
                                                        std::array<double, 3>{0.0, 0.0, 0.74}};
    constexpr std::string_view kTail =
        "[dispersion]\nform = \"d4\"\n[properties]\ntotal_gradient = true\n";

    auto base = RunFile(TempInputPath("d4-fd-base"), HydrogenTomlAt(geometry, kRhfBody, kTail));
    ASSERT_TRUE(base.has_value()) << base.error().message;
    ASSERT_TRUE(base->result.properties.has_value());
    ASSERT_TRUE(base->result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *base->result.properties->totalGradient;
    ASSERT_TRUE(total.terms.dispersion.has_value());

    constexpr double kStepAngstrom = 3e-4;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < geometry.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced = geometry;
                displaced[atom][direction] += side == 0 ? kStepAngstrom : -kStepAngstrom;

                auto run = RunFile(TempInputPath("d4-fd-displaced"),
                                   HydrogenTomlAt(displaced, kRhfBody, kTail));
                ASSERT_TRUE(run.has_value()) << run.error().message;
                energies[side] = run->result.totalEnergyHartree;
            }

            const double difference = (energies[0] - energies[1]) /
                                      (2.0 * kStepAngstrom * qcx::molecule::kAngstromToBohr);
            const auto entry = static_cast<std::size_t>(3 * atom + direction);
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));

            EXPECT_NEAR(total.gradient[entry], difference, 1e-7) << "entry " << entry;
        }
    }

    std::cout << "[d4 gradient] h = " << kStepAngstrom
              << " Angstrom worst |analytic - finite| = " << worst << " Hartree/Bohr\n";
}

TEST(TotalGradientTest, ANonConvergedScfIsRefusedByName) {
    // A last iterate is not the energy's stationary point, so its gradient
    // would differentiate an energy the density is not the minimum of. The
    // refusal names the key and the SCF's own report.
    // One iteration cannot meet the operating default gate (the kNormal
    // rung), so the budget alone produces the non-converged report; the
    // tolerances stay unset and no gate literal is written here.
    const auto path = TempInputPath("non-converged");
    auto outcome = RunFile(path,
                           HydrogenToml(kRhfBody,
                                        "[properties]\ntotal_gradient = true\n"
                                        "[scf]\nmax_iterations = 1\n"));
    ASSERT_FALSE(outcome.has_value()) << "a non-converged reference was differentiated";
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(outcome.error().message.find("properties.total_gradient:"), std::string::npos)
        << outcome.error().message;
    EXPECT_NE(outcome.error().message.find("converged = false"), std::string::npos)
        << outcome.error().message;
}

TEST(TotalGradientTest, ARiJLinkRunIsDifferentiatedOnItsOwnRoute) {
    // Builder-consistent admission. This row used to reach the stationarity
    // gate through ri_j_link: the assembly rebuilt the EXACT Fock on a density
    // converged against the fitted one and refused the run (measured: max|2
    // F_ai| = 3.1e-4 on this water). The assembly now rebuilds the Fock with
    // the SCF's own builder and differentiates the fitted Coulomb energy, so
    // the same run is stationary and admitted, and its energy terms rebuild
    // the run's fitted energy. The gate itself is still pinned by the
    // properties module's swapped-orbital row; through the driver no admitted
    // builder can reach it any more, which is the point of the change. H2
    // rather than the water: the water's J-fit carries oxygen g shells, which
    // a capped class matrix (QCX_INTEGRALS_LMAX < 4) cannot evaluate.
    const auto path = TempInputPath("ri-j-link");
    auto outcome = RunFile(path,
                           HydrogenToml(R"(type = "rhf"
fock_builder = "ri_j_link"
)",
                                        kRequest));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    EXPECT_LE(total.stationarityResidual, 1e-6);
    EXPECT_LE(total.energyResidualHartree, 1e-8);
    EXPECT_NEAR(total.energies.electronic, result.electronicEnergyHartree, 1e-12);
}

TEST(TotalGradientTest, ARiJkRunIsDifferentiatedOnItsOwnRoute) {
    // The composed full-RI family: both halves fitted, the auxiliary set the
    // ri_jk resolution picks (a JK-optimized fit). The gradient's energy terms
    // rebuild the run's fitted energy and its Fock the run's own.
    const auto path = TempInputPath("ri-jk");
    auto outcome = RunFile(path,
                           HydrogenToml(R"(type = "rhf"
fock_builder = "ri_jk"
)",
                                        kRequest));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    EXPECT_LE(total.stationarityResidual, 1e-6);
    EXPECT_LE(total.energyResidualHartree, 1e-8);

    for (std::size_t d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(total.gradient[d] + total.gradient[3 + d], 0.0, 1e-8) << "direction " << d;
    }
}

TEST(TotalGradientTest, AMultipoleRunIsRefusedByName) {
    // A builder with no gradient route is refused by name, before any
    // derivative is evaluated: differentiating the four-index energy in its
    // place would be the gradient of another energy.
    const auto path = TempInputPath("qfmm");
    auto outcome = RunFile(path,
                           HydrogenToml(R"(type = "rhf"
fock_builder = "qfmm"
)",
                                        kRequest));
    ASSERT_FALSE(outcome.has_value()) << "a qfmm reference was differentiated";
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_NE(outcome.error().message.find("properties.gradient-builder-unserved"),
              std::string::npos)
        << outcome.error().message;
}

TEST(TotalGradientTest, ASpinRunOnAFittedBuilderIsRefusedByName) {
    // The closed-shell fitted routes do not exist for the spin assembly yet:
    // a UHF run converged on a fitted builder must be refused by name rather
    // than handed the gradient of the four-index energy it did not converge.
    const auto path = TempInputPath("spin-ri-j-link");
    auto outcome = RunFile(path,
                           HydrogenToml(R"(type = "uhf"
fock_builder = "ri_j_link"
)",
                                        kRequest));
    ASSERT_FALSE(outcome.has_value()) << "a fitted open-shell reference was differentiated";
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_NE(outcome.error().message.find("properties.spin-gradient-fitted-route"),
              std::string::npos)
        << outcome.error().message;
}

TEST(TotalGradientTest, ASpinMultipoleRunIsRefusedByName) {
    // The same admission on the multipole family: no open-shell gradient
    // route exists, and the four-index energy is not the run's.
    const auto path = TempInputPath("spin-qfmm");
    auto outcome = RunFile(path,
                           HydrogenToml(R"(type = "uhf"
fock_builder = "qfmm"
)",
                                        kRequest));
    ASSERT_FALSE(outcome.has_value()) << "a qfmm open-shell reference was differentiated";
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_NE(outcome.error().message.find("properties.gradient-builder-unserved"),
              std::string::npos)
        << outcome.error().message;
}

TEST(TotalGradientTest, AD4GradientIsAssembledWhileTheEnergyAloneStillRuns) {
    // The dispersion module's D4 arm is the charge-relaxed analytic gradient,
    // so a D4 request with total_gradient is a supported run: the term is
    // present exactly when the block was written, and it carries the module's
    // own number rather than a zero-filled vector. A D4 run that asks for the
    // energy alone is schema 41's supported request and carries no gradient.
    const auto gradientPath = TempInputPath("d4-gradient");
    auto gradient = RunFile(gradientPath,
                            HydrogenToml(kRhfBody,
                                         "[dispersion]\nform = \"d4\"\n"
                                         "[properties]\ntotal_gradient = true\n"));
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ASSERT_TRUE(gradient->result.properties->totalGradient.has_value());
    const auto& block = *gradient->result.properties->totalGradient;
    ASSERT_TRUE(block.terms.dispersion.has_value());
    ASSERT_TRUE(block.energies.dispersion.has_value());
    EXPECT_EQ(block.terms.dispersion->size(), 6u);
    ASSERT_TRUE(gradient->result.dispersion.has_value());
    EXPECT_NEAR(*block.energies.dispersion, gradient->result.dispersion->energyHartree, 1e-15);

    // The pair term is along the bond and the two atoms carry equal and
    // opposite vectors, so the net force vanishes; the term itself is not
    // zero, which is what a dropped contribution would look like.
    std::array<double, 3> net{0.0, 0.0, 0.0};
    double magnitude = 0.0;

    for (std::size_t entry = 0; entry < block.terms.dispersion->size(); ++entry)
    {
        net[entry % 3] += (*block.terms.dispersion)[entry];
        magnitude += std::abs((*block.terms.dispersion)[entry]);
    }

    for (const double component : net)
    {
        EXPECT_LT(std::abs(component), 1e-10);
    }

    EXPECT_GT(magnitude, 0.0);

    // The record names the derivative the term was taken at: a `d4` gradient
    // is the charge-relaxed analytic tier, whose C6 and C8 are differentiated
    // through the coordination numbers and the EEQ charges.
    const nlohmann::json document = nlohmann::json::parse(gradient->json);
    EXPECT_EQ(document.at("total_gradient").at("dispersion_tier").get<std::string>(),
              "charge_relaxed");

    const auto energyPath = TempInputPath("d4-energy");
    auto energy = RunFile(energyPath, HydrogenToml(kRhfBody, "[dispersion]\nform = \"d4\"\n"));
    ASSERT_TRUE(energy.has_value()) << energy.error().message;
    ASSERT_TRUE(energy->result.dispersion.has_value());
    EXPECT_EQ(energy->result.dispersion->form, "d4");
    EXPECT_FALSE(energy->result.properties->totalGradient.has_value());
}

TEST(TotalGradientTest, AUhfGradientNamesItsSpinReferenceAndMatchesTheEnergy) {
    // The unrestricted lane through a file: the record carries the spin
    // assembly's block, names the reference it differentiated, reports the
    // beta occupation beside the alpha one, and its gradient agrees with a
    // central difference of the run's own total energy. The spin reference
    // fields are what tells a reader which occupied space the numbers came
    // from; a closed-shell reader must not have to infer it from the method.
    const auto gradientPath = TempInputPath("uhf-gradient");
    auto gradientRun =
        RunFile(gradientPath,
                CanonicalWaterToml(kCanonicalWaterAngstrom,
                                   kUnrestrictedBody,
                                   std::string(kRequest) + std::string(kOpenShellScf),
                                   1,
                                   2));
    ASSERT_TRUE(gradientRun.has_value()) << gradientRun.error().message;

    const qcx::io::RunResult& result = gradientRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    const std::size_t expected = std::size_t{3} * 3;

    ASSERT_EQ(total.gradient.size(), expected);
    ASSERT_TRUE(total.referenceKind.has_value());
    EXPECT_EQ(*total.referenceKind, "unrestricted");
    ASSERT_TRUE(total.numOccupiedBeta.has_value());
    EXPECT_EQ(*total.numOccupiedBeta, 4u);
    ASSERT_TRUE(total.spinSquared.has_value());

    // One unpaired electron: a spin-pure doublet has <S^2> = S(S+1) = 3/4.
    // The run's own value is printed, because the deviation is the spin
    // contamination this reference carries (measured 0.7552 here) and the
    // block must report it rather than the nominal 3/4.
    std::cout << "[uhf gradient] <S^2> = " << *total.spinSquared << '\n';
    EXPECT_NEAR(*total.spinSquared, 0.75, 1e-2);

    for (const std::vector<double>* term : {&total.terms.oneElectron,
                                            &total.terms.nuclearRepulsion,
                                            &total.terms.coulomb,
                                            &total.terms.exchange,
                                            &total.terms.energyWeighted})
    {
        EXPECT_EQ(term->size(), expected);
    }

    EXPECT_FALSE(total.terms.xc.has_value());
    EXPECT_FALSE(total.terms.dispersion.has_value());

    for (std::size_t i = 0; i < expected; ++i)
    {
        EXPECT_DOUBLE_EQ(total.gradient[i],
                         total.terms.oneElectron[i] + total.terms.nuclearRepulsion[i] +
                             total.terms.coulomb[i] + total.terms.exchange[i] +
                             total.terms.energyWeighted[i]);
    }

    EXPECT_NEAR(total.energies.electronic, result.electronicEnergyHartree, 1e-12);
    EXPECT_NEAR(total.energies.total, result.totalEnergyHartree, 1e-12);
    EXPECT_LE(total.stationarityResidual, 1e-6);
    EXPECT_LE(total.energyResidualHartree, 1e-8);

    // Nine electrons, alpha 5, beta 4: the alpha count is the sizes block's
    // `num_occupied` and the virtual space is counted against alpha too.
    EXPECT_EQ(total.sizes.atomCount, 3u);
    EXPECT_EQ(total.sizes.numBasisFunctions, 7u);
    EXPECT_EQ(total.sizes.numOccupied, 5u);
    EXPECT_EQ(total.sizes.numVirtual, 2u);

    EXPECT_GT(total.counts.oneElectron.overlapTuples, 0u);
    EXPECT_GT(total.counts.twoElectron.quartets, 0u);

    // The JSON carries the same block, the spin reference fields included.
    const nlohmann::json document = nlohmann::json::parse(gradientRun->json);
    const nlohmann::json& block = document.at("total_gradient");

    EXPECT_EQ(block.at("reference_kind").get<std::string>(), "unrestricted");
    EXPECT_EQ(block.at("num_occupied_beta").get<std::size_t>(), 4u);
    EXPECT_DOUBLE_EQ(block.at("spin_squared").get<double>(), *total.spinSquared);

    // The finite difference, as in the Kohn-Sham row: first the base
    // geometry's energy alone, which must be the gradient's own.
    const auto basePath = TempInputPath("uhf-energy-base");
    auto base = RunFile(
        basePath,
        CanonicalWaterToml(kCanonicalWaterAngstrom, kUnrestrictedBody, kOpenShellScf, 1, 2));
    ASSERT_TRUE(base.has_value()) << base.error().message;
    EXPECT_NEAR(base->result.totalEnergyHartree, total.energies.total, 1e-12);

    constexpr double kStep = 1e-3;
    constexpr double kAgreement = 2e-6;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < kCanonicalWaterAngstrom.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                WaterAngstromPositions displaced = kCanonicalWaterAngstrom;
                displaced[atom][direction] += side == 0 ? kStep : -kStep;

                const auto path = TempInputPath("uhf-energy-displaced");
                auto energy = RunFile(
                    path, CanonicalWaterToml(displaced, kUnrestrictedBody, kOpenShellScf, 1, 2));
                ASSERT_TRUE(energy.has_value()) << energy.error().message;
                energies[side] = energy->result.totalEnergyHartree;
            }

            const double difference =
                (energies[0] - energies[1]) / (2.0 * kStep * qcx::molecule::kAngstromToBohr);
            const std::size_t entry = 3 * atom + direction;
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));

            EXPECT_NEAR(total.gradient[entry], difference, kAgreement)
                << "atom " << atom << ", direction " << direction;
        }
    }

    std::cout << "[uhf gradient] h = " << kStep << " Angstrom worst |analytic - finite| = " << worst
              << " Hartree/Bohr\n";
}

TEST(TotalGradientTest, ARoksGradientNamesItsSpinReferenceAndMatchesTheEnergy) {
    // The restricted open-shell Kohn-Sham lane through a file: the same spin
    // block with the xc term, a reference kind of its own, and the same
    // finite-difference claim - the closed/open split ROKS is built from
    // must differentiate the energy the run reports, not an approximation
    // of it. `full_group = false` is the validator's requirement on this
    // lane (the labeling stage does not preserve the split). The radiator is
    // OH rather than the water cation: the cation's open shell oscillates
    // unshifted (the level shift that converges it is an SCF setting the
    // input schema does not expose), and OH converges from the default guess.
    const auto gradientPath = TempInputPath("roks-gradient");
    auto gradientRun = RunFile(gradientPath,
                               CanonicalOhToml(kCanonicalOhAngstrom,
                                               kRestrictedOpenShellKsBody,
                                               std::string(kRequest) + std::string(kTightScf) +
                                                   std::string(kNoFullGroup)));
    ASSERT_TRUE(gradientRun.has_value()) << gradientRun.error().message;

    const qcx::io::RunResult& result = gradientRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    const std::size_t expected = std::size_t{3} * 2;

    ASSERT_EQ(total.gradient.size(), expected);
    ASSERT_TRUE(total.referenceKind.has_value());
    EXPECT_EQ(*total.referenceKind, "restricted_open_shell");
    ASSERT_TRUE(total.numOccupiedBeta.has_value());
    EXPECT_EQ(*total.numOccupiedBeta, 4u);
    ASSERT_TRUE(total.spinSquared.has_value());
    EXPECT_NEAR(*total.spinSquared, 0.75, 1e-9);

    ASSERT_TRUE(total.terms.xc.has_value()) << "the roks record carries no xc term";
    EXPECT_EQ(total.terms.xc->size(), expected);

    for (const std::vector<double>* term : {&total.terms.oneElectron,
                                            &total.terms.nuclearRepulsion,
                                            &total.terms.coulomb,
                                            &total.terms.exchange,
                                            &*total.terms.xc,
                                            &total.terms.energyWeighted})
    {
        EXPECT_EQ(term->size(), expected);
    }

    // PBE carries no exact exchange: the term is present and zero.
    for (const double value : total.terms.exchange)
    {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }

    for (std::size_t i = 0; i < expected; ++i)
    {
        EXPECT_DOUBLE_EQ(total.gradient[i],
                         total.terms.oneElectron[i] + total.terms.nuclearRepulsion[i] +
                             total.terms.coulomb[i] + total.terms.exchange[i] +
                             (*total.terms.xc)[i] + total.terms.energyWeighted[i]);
    }

    EXPECT_NEAR(total.energies.electronic, result.electronicEnergyHartree, 1e-12);
    EXPECT_NEAR(total.energies.total, result.totalEnergyHartree, 1e-12);
    EXPECT_LE(total.stationarityResidual, 1e-6);
    EXPECT_LE(total.energyResidualHartree, 1e-8);

    EXPECT_EQ(total.sizes.atomCount, 2u);
    EXPECT_EQ(total.sizes.numBasisFunctions, 6u);
    EXPECT_EQ(total.sizes.numOccupied, 5u);
    EXPECT_EQ(total.sizes.numVirtual, 1u);

    const nlohmann::json document = nlohmann::json::parse(gradientRun->json);
    const nlohmann::json& block = document.at("total_gradient");

    EXPECT_EQ(block.at("reference_kind").get<std::string>(), "restricted_open_shell");
    EXPECT_EQ(block.at("num_occupied_beta").get<std::size_t>(), 4u);
    EXPECT_TRUE(block.at("terms").contains("xc"));

    const auto basePath = TempInputPath("roks-energy-base");
    auto base = RunFile(basePath,
                        CanonicalOhToml(kCanonicalOhAngstrom,
                                        kRestrictedOpenShellKsBody,
                                        std::string(kTightScf) + std::string(kNoFullGroup)));
    ASSERT_TRUE(base.has_value()) << base.error().message;
    EXPECT_NEAR(base->result.totalEnergyHartree, total.energies.total, 1e-12);

    // The bar four times the measured truncation error: max |analytic -
    // central difference| is 1.2e-6 Hartree/Bohr at 1e-3 Angstrom (this row)
    // and 5.4e-7 on the unrestricted row, against an SCF noise floor of
    // ~2.6e-8 at the tightened tolerances.
    constexpr double kStep = 1e-3;
    constexpr double kAgreement = 5e-6;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < kCanonicalOhAngstrom.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                OhAngstromPositions displaced = kCanonicalOhAngstrom;
                displaced[atom][direction] += side == 0 ? kStep : -kStep;

                const auto path = TempInputPath("roks-energy-displaced");
                auto energy =
                    RunFile(path,
                            CanonicalOhToml(displaced,
                                            kRestrictedOpenShellKsBody,
                                            std::string(kTightScf) + std::string(kNoFullGroup)));
                ASSERT_TRUE(energy.has_value()) << energy.error().message;
                energies[side] = energy->result.totalEnergyHartree;
            }

            const double difference =
                (energies[0] - energies[1]) / (2.0 * kStep * qcx::molecule::kAngstromToBohr);
            const std::size_t entry = 3 * atom + direction;
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));

            EXPECT_NEAR(total.gradient[entry], difference, kAgreement)
                << "atom " << atom << ", direction " << direction;
        }
    }

    std::cout << "[roks gradient] h = " << kStep
              << " Angstrom worst |analytic - finite| = " << worst << " Hartree/Bohr\n";
}

TEST(TotalGradientTest, TheKohnShamGradientMatchesTheEnergyItDifferentiates) {
    // The restricted Kohn-Sham lane through a file: the record carries the
    // exchange-correlation term beside the Hartree-Fock ones, the response's
    // right-hand side names the xc contribution, and the analytic gradient
    // agrees with a central difference of the run's own total energy. The
    // difference is the claim no term list can make on its own - one missing
    // or mis-scaled term leaves every individual number plausible and only
    // the sum wrong.
    //
    // Two settings are load-bearing. `fock_builder = "direct"`: a pure
    // functional's auto ladder resolves to the RI-J builder, and the fitted
    // Coulomb energy is not the exact operator the assembly differentiates -
    // the energy gate refuses such a reference (measured 6.9e-5 on this
    // system, the same refusal the rhf lane has always produced). The
    // tightened [scf] tolerances: see kTightScf's comment.
    const auto gradientPath = TempInputPath("rks-gradient");
    auto gradientRun = RunFile(gradientPath,
                               CanonicalWaterToml(kCanonicalWaterAngstrom,
                                                  kKohnShamBody,
                                                  std::string(kRequest) + std::string(kTightScf)));
    ASSERT_TRUE(gradientRun.has_value()) << gradientRun.error().message;

    const qcx::io::RunResult& result = gradientRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    const std::size_t expected = std::size_t{3} * 3;

    ASSERT_EQ(total.gradient.size(), expected);
    ASSERT_TRUE(total.terms.xc.has_value()) << "the rks record carries no xc term";
    EXPECT_EQ(total.terms.xc->size(), expected);

    for (const std::vector<double>* term : {&total.terms.oneElectron,
                                            &total.terms.nuclearRepulsion,
                                            &total.terms.coulomb,
                                            &total.terms.exchange,
                                            &*total.terms.xc,
                                            &total.terms.energyWeighted})
    {
        EXPECT_EQ(term->size(), expected);
    }

    EXPECT_FALSE(total.terms.dispersion.has_value());
    EXPECT_FALSE(total.energies.dispersion.has_value());

    // The total is the terms summed in the documented order, the xc term
    // between exchange and the energy-weighted term.
    for (std::size_t i = 0; i < expected; ++i)
    {
        EXPECT_DOUBLE_EQ(total.gradient[i],
                         total.terms.oneElectron[i] + total.terms.nuclearRepulsion[i] +
                             total.terms.coulomb[i] + total.terms.exchange[i] +
                             (*total.terms.xc)[i] + total.terms.energyWeighted[i]);
    }

    // The xc skeleton is a real contribution, not a zero-filled vector. PBE
    // carries no exact exchange (c_HF = 0), so the exchange term is present
    // and exactly zero - present because the term list is the assembly's
    // shape, zero because the functional scales the exchange by nothing.
    double xcMagnitude = 0.0;

    for (const double value : *total.terms.xc)
    {
        xcMagnitude += std::abs(value);
    }

    EXPECT_GT(xcMagnitude, 1e-3);

    for (const double value : total.terms.exchange)
    {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }

    // The block's energies are the record's own: the reconstruction adds E_xc
    // to the derivative walks' terms and reproduces the reference energy at
    // the reference geometry.
    EXPECT_NEAR(total.energies.electronic, result.electronicEnergyHartree, 1e-12);
    EXPECT_NEAR(total.energies.total, result.totalEnergyHartree, 1e-12);
    EXPECT_NEAR(
        total.energies.total, total.energies.electronic + total.energies.nuclearRepulsion, 1e-12);
    EXPECT_LE(total.stationarityResidual, 1e-6);
    EXPECT_LE(total.energyResidualHartree, 1e-8);

    EXPECT_EQ(total.sizes.atomCount, 3u);
    EXPECT_EQ(total.sizes.numBasisFunctions, 7u);
    EXPECT_EQ(total.sizes.numOccupied, 5u);
    EXPECT_EQ(total.sizes.numVirtual, 2u);

    EXPECT_GT(total.counts.oneElectron.overlapTuples, 0u);
    EXPECT_GT(total.counts.twoElectron.quartets, 0u);

    // The JSON carries the same block, the xc term included.
    const nlohmann::json document = nlohmann::json::parse(gradientRun->json);
    const nlohmann::json& block = document.at("total_gradient");

    EXPECT_TRUE(block.at("terms").contains("xc"));
    EXPECT_EQ(block.at("terms").at("xc").size(), expected);
    EXPECT_FALSE(block.at("terms").contains("dispersion"));
    EXPECT_FALSE(block.contains("right_hand_side_terms"));
    EXPECT_DOUBLE_EQ(block.at("energies").at("total_hartree").get<double>(), total.energies.total);
    EXPECT_DOUBLE_EQ(block.at("stationarity_residual").get<double>(), total.stationarityResidual);

    // The finite difference. First the base geometry's energy alone, which
    // must be the gradient's own: the two runs then read one potential-energy
    // surface, so the comparison below differentiates the energy the record
    // reports.
    const auto basePath = TempInputPath("rks-energy-base");
    auto base =
        RunFile(basePath, CanonicalWaterToml(kCanonicalWaterAngstrom, kKohnShamBody, kTightScf));
    ASSERT_TRUE(base.has_value()) << base.error().message;
    EXPECT_NEAR(base->result.totalEnergyHartree, total.energies.total, 1e-12);

    // One step, and a bar four times the measured truncation error: the
    // observed max |analytic - central difference| is 5.2e-7 Hartree/Bohr at
    // 1e-3 Angstrom, and 2.1e-6 at 2e-3 - the h^2 scaling of a central
    // difference, not SCF noise (whose floor at the tightened tolerances is
    // ~2.6e-8).
    constexpr double kStep = 1e-3;
    constexpr double kAgreement = 2e-6;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < kCanonicalWaterAngstrom.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                WaterAngstromPositions displaced = kCanonicalWaterAngstrom;
                displaced[atom][direction] += side == 0 ? kStep : -kStep;

                const auto path = TempInputPath("rks-energy-displaced");
                auto energy =
                    RunFile(path, CanonicalWaterToml(displaced, kKohnShamBody, kTightScf));
                ASSERT_TRUE(energy.has_value()) << energy.error().message;
                energies[side] = energy->result.totalEnergyHartree;
            }

            const double difference =
                (energies[0] - energies[1]) / (2.0 * kStep * qcx::molecule::kAngstromToBohr);
            const std::size_t entry = 3 * atom + direction;
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));

            EXPECT_NEAR(total.gradient[entry], difference, kAgreement)
                << "atom " << atom << ", direction " << direction;
        }
    }

    // The measured agreement is the number whoever reports this run quotes.
    std::cout << "[kohn-sham gradient] h = " << kStep
              << " Angstrom worst |analytic - finite| = " << worst << " Hartree/Bohr\n";
}
