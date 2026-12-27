// The geometry-optimisation route: input vocabulary, symmetry closure and the
// pre-SCF refusals.

#include "internal/procrustics_symmetry.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/molecule/molecule.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

namespace {

qcx::io::RunAtom Atom(std::string symbol, double x, double y, double z) {
    return qcx::io::RunAtom{std::move(symbol), x, y, z};
}

TEST(GeometryOptimizationTest, OptimizationBlockParsesDefaultsAndValues) {
    const std::string base = R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"
)";
    auto plain = qcx::io::ParseRunInput(base);
    ASSERT_TRUE(plain.has_value()) << plain.error().message;
    EXPECT_FALSE(plain->optimization.run);
    EXPECT_EQ(plain->optimization.target, "minimum");

    auto parsed = qcx::io::ParseRunInput(base + R"(
[optimization]
run = true
target = "minimum"
coordinates = "cartesian"
profile = "loose"
model_hessian = "unit"
max_iterations = 10
trust_radius = 0.2
min_trust_radius = 0.01
max_trust_radius = 0.5
)");
    ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
    EXPECT_TRUE(parsed->optimization.run);
    EXPECT_EQ(parsed->optimization.coordinates, "cartesian");
    EXPECT_EQ(parsed->optimization.profile, "loose");
    EXPECT_EQ(parsed->optimization.modelHessian, "unit");
    EXPECT_EQ(parsed->optimization.maxIterations, 10);
    EXPECT_DOUBLE_EQ(parsed->optimization.trustRadius, 0.2);
    EXPECT_DOUBLE_EQ(parsed->optimization.minTrustRadius, 0.01);
    EXPECT_DOUBLE_EQ(parsed->optimization.maxTrustRadius, 0.5);

    EXPECT_FALSE(
        qcx::io::ParseRunInput(base + "[optimization]\ntarget = \"saddle\"\n").has_value());
    EXPECT_FALSE(qcx::io::ParseRunInput(base + "[optimization]\ntrust_radius = 0.001\n"
                                               "min_trust_radius = 0.01\n")
                     .has_value());
    EXPECT_FALSE(qcx::io::ParseRunInput(base + "[optimization]\nmax_iterations = 0\n").has_value());
}

TEST(GeometryOptimizationTest, ProgrammaticOptimizationValuesAreValidated) {
    auto input = qcx::io::ParseRunInput(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"

[optimization]
run = true
)");
    ASSERT_TRUE(input.has_value()) << input.error().message;
    EXPECT_TRUE(qcx::io::ValidateInput(*input).IsValid());

    input->optimization.maxIterations = 0;
    auto report = qcx::io::ValidateInput(*input);
    EXPECT_FALSE(report.IsValid());
    ASSERT_FALSE(report.issues.empty());
    EXPECT_NE(report.issues.front().find("optimization.max_iterations"), std::string::npos);

    input->optimization.maxIterations = 10;
    input->optimization.minTrustRadius = 0.0;
    report = qcx::io::ValidateInput(*input);
    EXPECT_FALSE(report.IsValid());
    ASSERT_FALSE(report.issues.empty());
    EXPECT_NE(report.issues.front().find("optimization trust radii"), std::string::npos);
}

TEST(GeometryOptimizationTest, WaterClosesToC2vAndBenzeneToD6h) {
    qcx::io::RunMoleculeInput water;
    water.atoms = {
        Atom("O", 0.0, 0.0, 0.0), Atom("H", 0.757, 0.0, 0.586), Atom("H", -0.757, 0.0, 0.586)};
    auto waterSymmetry = qcx::driver::internal::BuildProcrusticsSymmetry(water);
    ASSERT_TRUE(waterSymmetry.has_value()) << waterSymmetry.error().message;
    EXPECT_EQ(waterSymmetry->detectedPointGroup, "C2v");
    EXPECT_TRUE(waterSymmetry->operationsClosed);
    EXPECT_EQ(waterSymmetry->operations.size(), 4U);

    qcx::io::RunMoleculeInput benzene;
    const double rC = 1.40 * qcx::molecule::kAngstromToBohr;
    const double rH = 2.48 * qcx::molecule::kAngstromToBohr;

    for (int k = 0; k < 6; ++k)
    {
        const double angle = static_cast<double>(k) * std::acos(-1.0) / 3.0;
        benzene.atoms.push_back(Atom("C", rC * std::cos(angle), rC * std::sin(angle), 0.0));
    }

    for (int k = 0; k < 6; ++k)
    {
        const double angle = static_cast<double>(k) * std::acos(-1.0) / 3.0;
        benzene.atoms.push_back(Atom("H", rH * std::cos(angle), rH * std::sin(angle), 0.0));
    }

    auto benzeneSymmetry = qcx::driver::internal::BuildProcrusticsSymmetry(benzene);
    ASSERT_TRUE(benzeneSymmetry.has_value()) << benzeneSymmetry.error().message;
    EXPECT_EQ(benzeneSymmetry->detectedPointGroup, "D6h");
    EXPECT_TRUE(benzeneSymmetry->operationsClosed);
    EXPECT_EQ(benzeneSymmetry->operations.size(), 24U);
    EXPECT_EQ(benzeneSymmetry->computationalPointGroup, "D2h");
}

TEST(GeometryOptimizationTest, MinimumSearchWritesRecordAndKeepsTheInputFrame) {
    auto input = qcx::io::ParseRunInput(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"

[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8

[optimization]
run = true
target = "minimum"
coordinates = "cartesian"
profile = "loose"
max_iterations = 20
trust_radius = 0.2
min_trust_radius = 0.01
max_trust_radius = 0.5
)");
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto outcome = qcx::driver::RunDriverOutcome(*input);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    ASSERT_TRUE(outcome->result.optimization.has_value());
    const auto& optimization = *outcome->result.optimization;
    EXPECT_EQ(optimization.status, "converged");
    EXPECT_EQ(optimization.target, "minimum");
    EXPECT_EQ(optimization.finalCoordinatesBohr.size(), 6U);
    EXPECT_EQ(optimization.finalGradientEhPerBohr.size(), 6U);
    EXPECT_FALSE(optimization.trajectory.empty());
    EXPECT_GE(optimization.scfRuns, 1U);
    EXPECT_EQ(optimization.warmStartScfRuns, 0U);
    EXPECT_EQ(optimization.coldStartScfRuns, optimization.scfRuns);
    ASSERT_TRUE(optimization.symmetry.has_value());
    EXPECT_TRUE(optimization.symmetry->operationsClosed);
    EXPECT_GT(optimization.symmetry->operationsUsed, 0U);
    const double expectedCentre = 0.5 * (input->molecule.atoms[0].z + input->molecule.atoms[1].z);
    const double centre =
        0.5 * (optimization.finalCoordinatesBohr[2] + optimization.finalCoordinatesBohr[5]);
    EXPECT_NEAR(centre, expectedCentre, 1e-6);
    EXPECT_FALSE(outcome->json.empty());
}

TEST(GeometryOptimizationTest, TransitionStateLbfgsIsRefusedBeforeScf) {
    auto input = qcx::io::ParseRunInput(R"(
[molecule]
multiplicity = 3
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "uhf"
fock_builder = "direct"

[optimization]
run = true
target = "transition_state"
coordinates = "cartesian_lbfgs"
)");
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto outcome = qcx::driver::RunDriverOutcome(*input);
    ASSERT_FALSE(outcome.has_value());
    EXPECT_EQ(outcome.error().id, qcx::driver::refusal::kGeometryOptimizationTsLbfgsUnserved.id);
}

} // namespace
