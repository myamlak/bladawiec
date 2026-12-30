// Spin-flip states (spin_flip_states.hpp). Methylene in STO-3G is compared
// with a spin-flip matrix assembled in NumPy from PySCF 2.15.1 integrals and
// densities (Hartree-Fock 1e-7 Hartree, PBE0 1e-6 on a (99, 590) grid);
// hydrogen in a minimal basis is compared with full configuration
// interaction, which the method reproduces there.

#include "internal/spin_reference.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/properties/spin_flip_states.hpp"
#include "qcx/response/refusals.hpp"
#include "spin_test_fixture.hpp"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <string>

namespace qcx::properties {
namespace {

using Row = std::array<double, 6>;

constexpr Row kRohfEnergies = {{-3.8428971739818e-03,
                                7.0029842073745e-02,
                                9.9204865928908e-02,
                                2.0528998135281e-01,
                                4.0846573139942e-01,
                                4.4000405799825e-01}};
constexpr Row kRohfSpin = {{1.9992551619236e+00,
                            5.7118868153276e-04,
                            1.1902430672169e-02,
                            3.2429463068356e-02,
                            1.0102734749262e+00,
                            9.9999411344468e-01}};
// The same matrix with a Coulomb term, which a spin-flip block must not have.
constexpr Row kRohfWithCoulomb = {{1.4153951791462e-01,
                                   1.8544079956554e-01,
                                   2.2816728619125e-01,
                                   4.4048445795738e-01,
                                   4.6259394293092e-01,
                                   5.7344602449982e-01}};
constexpr Row kUhfEnergies = {{5.8693888088456e-03,
                               8.0979212957274e-02,
                               1.0967243169666e-01,
                               2.1512990831432e-01,
                               3.9605814694783e-01,
                               4.3361345568062e-01}};
constexpr Row kUhfSpin = {{2.0475480574993e+00,
                           1.9598424641253e-02,
                           3.2808535741109e-02,
                           5.4638494009777e-02,
                           1.0273537819538e+00,
                           1.0129297008821e+00}};
constexpr Row kRoksEnergies = {{1.0697969371352e-01,
                                1.1526378304051e-01,
                                1.4004587679023e-01,
                                1.9162965619018e-01,
                                3.7647138047908e-01,
                                4.0970020906199e-01}};
constexpr Row kRoksSpin = {{1.0533233318496e-05,
                            1.9627195942250e+00,
                            4.1141119076799e-02,
                            1.4312625909748e-02,
                            1.0008395299440e+00,
                            9.9999465511016e-01}};
constexpr Row kUksEnergies = {{1.1126973351301e-01,
                               1.2039282250194e-01,
                               1.4443101222049e-01,
                               1.9683635297638e-01,
                               3.7492626416653e-01,
                               4.1076844317784e-01}};
constexpr Row kUksSpin = {{7.1883446048854e-03,
                           2.0024922506006e+00,
                           1.9168014950848e-02,
                           2.1578593976722e-02,
                           1.0065559819477e+00,
                           1.0046691099207e+00}};

qcx::molecule::Molecule Methylene() {
    return *qcx::testing::BuildMolecule({{"C", 6}, {"H", 1}, {"H", 1}},
                                        {0.0, 0.0, 0.1, 0.0, 1.87, -0.72, 0.05, -1.90, -0.70},
                                        0,
                                        3);
}

qcx::molecule::Molecule Hydrogen(double distance) {
    return *qcx::testing::BuildMolecule(
        {{"H", 1}, {"H", 1}}, {0.0, 0.0, 0.0, 0.0, 0.0, distance}, 0, 3);
}

SpinFlipOptions Options() {
    SpinFlipOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.roots = 6;
    options.residualTolerance = 1e-8;
    options.energyTolerance = 1e-10;
    return options;
}

qcx::grid::XcGridSettings Grid() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 99;
    settings.angularPoints = 434;
    return settings;
}

void ExpectRow(const SpinFlipResult& result,
               const Row& energies,
               const Row& spins,
               double energyBar,
               double spinBar) {
    ASSERT_GE(result.states.size(), energies.size());

    for (std::size_t root = 0; root < energies.size(); ++root)
    {
        EXPECT_NEAR(result.states[root].energy, energies[root], energyBar) << "root " << root;
        EXPECT_NEAR(result.states[root].spinSquared, spins[root], spinBar) << "root " << root;
    }
}

TEST(SpinFlipStatesTest, TheRohfRootsMatchTheNumpyMatrix) {
    const auto molecule = Methylene();
    const auto basis = qcx::testing::LoadSto3gBasis({"C", "H"});
    ASSERT_TRUE(basis.has_value());
    const auto reference = qcx::testing::MakeRestrictedOpenShellReference(molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto result = ComputeSpinFlipStates(molecule, *basis, *reference, Options());
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ExpectRow(*result, kRohfEnergies, kRohfSpin, 1e-7, 1e-6);
    // A root below the reference is an answer here, not an instability.
    EXPECT_LT(result->states[0].energy, 0.0);
    EXPECT_NEAR(result->referenceSpinSquared, 2.0, 1e-10);
    EXPECT_EQ(result->states[0].multiplicity, 3);
    EXPECT_EQ(result->states[1].multiplicity, 1);
    EXPECT_FALSE(result->states[4].multiplicity.has_value());
    EXPECT_DOUBLE_EQ(result->states[1].relativeEnergy,
                     result->states[1].energy - result->states[0].energy);
    EXPECT_GE(result->densities, result->states.size());
    EXPECT_LE(result->builderCalls, result->iterations + 1);

    for (std::size_t root = 0; root < 6; ++root)
    {
        EXPECT_GT(std::abs(result->states[root].energy - kRohfWithCoulomb[root]), 1e-2);
        double weight = 0.0;

        for (const double entry : result->states[root].nto.weights)
        {
            weight += entry;
        }

        EXPECT_NEAR(weight, 1.0, 1e-10);
    }
}

TEST(SpinFlipStatesTest, TheUhfRootsMatchTheNumpyMatrix) {
    const auto molecule = Methylene();
    const auto basis = qcx::testing::LoadSto3gBasis({"C", "H"});
    ASSERT_TRUE(basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto result = ComputeSpinFlipStates(molecule, *basis, *reference, Options());
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ExpectRow(*result, kUhfEnergies, kUhfSpin, 1e-7, 1e-6);
    ASSERT_TRUE(reference->spinSquared.has_value());
    EXPECT_NEAR(result->referenceSpinSquared, *reference->spinSquared, 1e-8);
}

TEST(SpinFlipStatesTest, TheHybridRootsMatchTheNumpyMatrix) {
    const auto molecule = Methylene();
    const auto basis = qcx::testing::LoadSto3gBasis({"C", "H"});
    ASSERT_TRUE(basis.has_value());
    SpinFlipOptions options = Options();
    options.xc = TotalGradientXcOptions{"pbe0", Grid(), 0.0, {}};
    const auto restricted =
        qcx::testing::MakeRestrictedOpenShellReference(molecule, *basis, "pbe0", Grid());
    ASSERT_TRUE(restricted.has_value()) << restricted.error().message;
    const auto roks = ComputeSpinFlipStates(molecule, *basis, *restricted, options);
    ASSERT_TRUE(roks.has_value()) << roks.error().message;
    ExpectRow(*roks, kRoksEnergies, kRoksSpin, 1e-6, 1e-5);
    const auto unrestricted =
        qcx::testing::MakeSpinReference(molecule, *basis, "pbe0", std::nullopt, Grid());
    ASSERT_TRUE(unrestricted.has_value()) << unrestricted.error().message;
    const auto uks = ComputeSpinFlipStates(molecule, *basis, *unrestricted, options);
    ASSERT_TRUE(uks.has_value()) << uks.error().message;
    ExpectRow(*uks, kUksEnergies, kUksSpin, 1e-6, 1e-5);
}

TEST(SpinFlipStatesTest, HydrogenInAMinimalBasisIsFullConfigurationInteraction) {
    for (const double distance : {1.4, 4.0})
    {
        const auto molecule = Hydrogen(distance);
        const auto basis = qcx::testing::LoadSto3gBasis({"H"});
        ASSERT_TRUE(basis.has_value());
        // The high-spin state of two orbitals is fixed by symmetry: g and u.
        const auto operands = qcx::testing::MakeDenseOperands(molecule, *basis);
        ASSERT_TRUE(operands.has_value());
        const double s = operands->overlap(0, 1);
        Eigen::MatrixXd c(2, 2);
        c << 1.0 / std::sqrt(2.0 + 2.0 * s), 1.0 / std::sqrt(2.0 - 2.0 * s),
            1.0 / std::sqrt(2.0 + 2.0 * s), -1.0 / std::sqrt(2.0 - 2.0 * s);
        const auto mo = [&](Eigen::Index p, Eigen::Index q, Eigen::Index r, Eigen::Index t) {
            const Eigen::MatrixXd density = c.col(r) * c.col(t).transpose();
            return c.col(p).dot(
                qcx::testing::CoulombMatrix(*operands->eri, 0.5 * (density + density.transpose())) *
                c.col(q));
        };
        const Eigen::MatrixXd h = c.transpose() * operands->core * c;
        qcx::scf::SpinGradientReference reference;
        reference.kind = qcx::scf::SpinReferenceKind::kRestrictedOpenShell;
        reference.numBasisFunctions = 2;
        reference.numAlpha = 2;
        reference.numBeta = 0;
        reference.coefficientsAlpha = c;
        reference.coefficientsBeta = c;
        reference.densityAlpha = c * c.transpose();
        reference.densityBeta = Eigen::MatrixXd::Zero(2, 2);
        reference.electronicEnergy = h(0, 0) + h(1, 1) + mo(0, 0, 1, 1) - mo(0, 1, 0, 1);
        reference.totalEnergy = reference.electronicEnergy;
        // Every pair is a rotation, so the beta block counts as non-empty only
        // for its virtual orbitals; the alpha block has no virtual one.
        SpinFlipOptions options = Options();
        options.roots = 4;
        const auto result = ComputeSpinFlipStates(molecule, *basis, reference, options);
        ASSERT_TRUE(result.has_value()) << result.error().message;
        ASSERT_EQ(result->states.size(), 4u);
        const double gg = 2.0 * h(0, 0) + mo(0, 0, 0, 0);
        const double uu = 2.0 * h(1, 1) + mo(1, 1, 1, 1);
        const double coupling = mo(0, 1, 0, 1);
        const double root = std::hypot(0.5 * (uu - gg), coupling);
        const double openShell = h(0, 0) + h(1, 1) + mo(0, 0, 1, 1);
        std::array<double, 4> exact = {0.5 * (gg + uu) - root,
                                       0.5 * (gg + uu) + root,
                                       openShell - coupling,
                                       openShell + coupling};
        std::sort(exact.begin(), exact.end());

        for (std::size_t index = 0; index < 4; ++index)
        {
            EXPECT_NEAR(result->states[index].totalEnergy, exact[index], 1e-10)
                << "distance " << distance << " state " << index;
            const double spin = result->states[index].spinSquared;
            EXPECT_NEAR(
                spin, std::abs(exact[index] - (openShell - coupling)) < 1e-12 ? 2.0 : 0.0, 1e-8);
        }

        // Ground state to the ionic singlet of u symmetry: the only allowed
        // dipole transition, along the bond.
        double strongest = 0.0;

        for (const SpinFlipState& state : result->states)
        {
            strongest = std::max(strongest, std::abs(state.transitionDipole(2)));
            EXPECT_NEAR(state.transitionDipole(0), 0.0, 1e-12);

            if (state.multiplicity == 3)
            {
                EXPECT_NEAR(state.transitionDipole.norm(), 0.0, 1e-8);
            }
        }

        EXPECT_GT(strongest, 0.1);
    }
}

TEST(SpinFlipStatesTest, UnservedRequestsAreRefusedByName) {
    const auto molecule = Methylene();
    const auto basis = qcx::testing::LoadSto3gBasis({"C", "H"});
    ASSERT_TRUE(basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(molecule, *basis);
    ASSERT_TRUE(reference.has_value());
    SpinFlipOptions rpa = Options();
    rpa.method = response::ExcitationMethod::kRpa;
    const auto withRpa = ComputeSpinFlipStates(molecule, *basis, *reference, rpa);
    ASSERT_FALSE(withRpa.has_value());
    EXPECT_EQ(withRpa.error().id, response::refusal::kSpinFlipTammDancoffOnly.id);

    SpinFlipOptions pure = Options();
    qcx::grid::XcGridSettings coarse;
    pure.xc = TotalGradientXcOptions{"pbe", coarse, 0.0, {}};
    pure.stationarityTolerance = 10.0; // The refusal under test is the functional's.
    const auto withPbe = ComputeSpinFlipStates(molecule, *basis, *reference, pure);
    ASSERT_FALSE(withPbe.has_value());
    EXPECT_EQ(withPbe.error().id, response::refusal::kSpinFlipPureFunctional.id);

    SpinFlipOptions other = Options();
    other.xc = TotalGradientXcOptions{"pbe0", coarse, 0.0, {}};
    const auto otherFunctional = ComputeSpinFlipStates(molecule, *basis, *reference, other);
    ASSERT_FALSE(otherFunctional.has_value());
    EXPECT_EQ(otherFunctional.error().id, refusal::kResponseReferenceNotStationary.id);

    SpinFlipOptions frozen = Options();
    frozen.frozenCore = 5;
    EXPECT_FALSE(ComputeSpinFlipStates(molecule, *basis, *reference, frozen).has_value());

    const auto closed =
        *qcx::testing::BuildMolecule({{"C", 6}, {"H", 1}, {"H", 1}},
                                     {0.0, 0.0, 0.1, 0.0, 1.87, -0.72, 0.05, -1.90, -0.70},
                                     0,
                                     1);
    const auto rhf = qcx::testing::MakeRhfReference(closed, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    const auto lowSpin =
        ComputeSpinFlipStates(closed, *basis, qcx::scf::ToSpinGradientReference(*rhf), Options());
    ASSERT_FALSE(lowSpin.has_value());
    EXPECT_EQ(lowSpin.error().id, refusal::kSpinFlipReferenceSpin.id);
}

TEST(SpinFlipStatesTest, AFrozenCoreMovesTheRootsByLittleAndLeavesTheCoreRowOut) {
    const auto molecule = Methylene();
    const auto basis = qcx::testing::LoadSto3gBasis({"C", "H"});
    ASSERT_TRUE(basis.has_value());
    const auto reference = qcx::testing::MakeRestrictedOpenShellReference(molecule, *basis);
    ASSERT_TRUE(reference.has_value());
    SpinFlipOptions options = Options();
    options.frozenCore = 1;
    const auto result = ComputeSpinFlipStates(molecule, *basis, *reference, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    EXPECT_EQ(result->space.Dimension(), 4u * 4u);

    for (std::size_t root = 0; root < 4; ++root)
    {
        // A smaller variational space: no root goes down.
        EXPECT_GE(result->states[root].energy, kRohfEnergies[root] - 1e-9);
        EXPECT_LT(result->states[root].energy, kRohfEnergies[root] + 1e-2);

        for (const response::DominantPair& pair : result->states[root].dominantPairs)
        {
            EXPECT_GE(pair.occupied, 1u);
        }
    }
}

} // namespace
} // namespace qcx::properties
