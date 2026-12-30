// The transition-property tests (transition_properties.hpp): the H2/STO-3G
// reference pins the length and velocity transition dipoles, oscillator
// strengths, NTO weights, dominant-pair labels and <S^2> of the singlet and
// triplet Tamm-Dancoff states against pyscf 2.15.1 (TDA, oscillator_strength
// length and velocity gauges, transition_velocity_dipole); the synthetic
// water amplitudes pin the dominant-pair threshold and the NTO weights.

#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/response/transition_properties.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

namespace qcx::response {
namespace {

struct HfFixture {
    Eigen::MatrixXd occupied;
    Eigen::MatrixXd virtuals;
    Eigen::MatrixXd fockOcc;
    Eigen::MatrixXd fockVir;
    Eigen::MatrixXd density;
    ResponseReference reference;
    std::size_t occupiedCount = 0;
    std::size_t virtualCount = 0;
    std::size_t numBasis = 0;
    bool ok = false;
};

HfFixture MakeHfFixture(const qcx::molecule::Molecule& molecule,
                        const qcx::basisset::BasisSet& basis) {
    HfFixture fixture;
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return fixture;
    }

    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    const Eigen::MatrixXd core =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);
    const auto scf = qcx::scf::RunRhfScf(molecule, overlapMatrix, core, *eri);

    if (!scf.has_value() || !scf->converged)
    {
        return fixture;
    }

    const std::size_t n = static_cast<std::size_t>(scf->coefficients.rows());
    const std::size_t occupied = static_cast<std::size_t>(molecule.ElectronCount()) / 2;
    const std::size_t virtuals = n - occupied;
    fixture.numBasis = n;
    fixture.occupiedCount = occupied;
    fixture.virtualCount = virtuals;
    fixture.occupied = scf->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    fixture.virtuals = scf->coefficients.rightCols(static_cast<Eigen::Index>(virtuals));
    fixture.density = 2.0 * fixture.occupied * fixture.occupied.transpose();

    Eigen::MatrixXd fock = core;

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            double coulomb = 0.0;
            double exchange = 0.0;

            for (std::size_t lambda = 0; lambda < n; ++lambda)
            {
                for (std::size_t sigma = 0; sigma < n; ++sigma)
                {
                    coulomb += (*eri)(mu, nu, lambda, sigma) *
                               fixture.density(static_cast<Eigen::Index>(lambda),
                                               static_cast<Eigen::Index>(sigma));
                    exchange += (*eri)(mu, lambda, nu, sigma) *
                                fixture.density(static_cast<Eigen::Index>(lambda),
                                                static_cast<Eigen::Index>(sigma));
                }
            }

            fock(mu, nu) += coulomb - 0.5 * exchange;
        }
    }

    fixture.fockOcc = fixture.occupied.transpose() * fock * fixture.occupied;
    fixture.fockVir = fixture.virtuals.transpose() * fock * fixture.virtuals;
    fixture.reference.alpha.occupied = fixture.occupied;
    fixture.reference.alpha.virtuals = fixture.virtuals;
    fixture.reference.alpha.fockOcc = fixture.fockOcc;
    fixture.reference.alpha.fockVir = fixture.fockVir;
    fixture.reference.densityAlpha = 0.5 * fixture.density;
    fixture.reference.densityBeta = 0.5 * fixture.density;
    fixture.reference.exchange.fullRange = 1.0;
    fixture.ok = true;
    return fixture;
}

TEST(TransitionPropertiesTest, TheH2SingletMatchesPyscfLengthAndVelocityGauges) {
    // pyscf 2.15.1 RHF/STO-3G TDA on H2 at R = 1.4 bohr along x:
    //   w = 0.94742258 Eh, oscillator_strength() (length) = 1.09496427,
    //   oscillator_strength(gauge='velocity') = 0.29842825,
    //   transition_dipole() = (-1.31666029, 0, 0) (pyscf's +r operator;
    //   this entry reports the electronic dipole -r),
    //   transition_velocity_dipole() = (-0.65123459, 0, 0).
    const auto molecule = qcx::testing::MakeH2Sto3g();
    const auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const HfFixture fixture = MakeHfFixture(*molecule, *basis);
    ASSERT_TRUE(fixture.ok);

    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = 1;
    space.coupling = SpinCoupling::kSinglet;
    auto op = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, space);
    ASSERT_TRUE(op.has_value()) << op.error().message;
    ExcitationOptions options;
    options.roots = 1;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(*op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 1u);

    auto properties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, solved->states[0]);
    ASSERT_TRUE(properties.has_value()) << properties.error().message;
    EXPECT_NEAR(solved->states[0].energy, 0.94742258, 1e-7);
    // The overall sign of a transition moment follows the arbitrary phases of
    // the MO coefficients and the solver's state vector; align it on the
    // length dipole so the relative sign of the length and velocity gauges is
    // pinned against pyscf.
    ASSERT_GT(std::abs(properties->lengthDipole(0)), 0.5);
    const double phase = properties->lengthDipole(0) > 0.0 ? 1.0 : -1.0;
    EXPECT_NEAR(properties->lengthDipole(0), phase * 1.31666029, 1e-6);
    EXPECT_NEAR(properties->lengthDipole(1), 0.0, 1e-12);
    EXPECT_NEAR(properties->lengthDipole(2), 0.0, 1e-12);
    EXPECT_NEAR(properties->oscillatorStrengthLength, 1.09496427, 1e-6);
    EXPECT_NEAR(properties->velocityDipole(0), phase * -0.65123459, 1e-6);
    EXPECT_NEAR(properties->velocityDipole(1), 0.0, 1e-12);
    EXPECT_NEAR(properties->velocityDipole(2), 0.0, 1e-12);
    EXPECT_NEAR(properties->oscillatorStrengthVelocity, 0.29842825, 1e-6);
    EXPECT_NEAR(properties->spinSquared, 0.0, 1e-14);

    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value());
    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    ASSERT_EQ(properties->nto.weights.size(), 1u);
    EXPECT_NEAR(properties->nto.weights[0], 1.0, 1e-12);
    EXPECT_EQ(properties->nto.holes.rows(), 2);
    EXPECT_EQ(properties->nto.particles.rows(), 2);
    EXPECT_NEAR(std::abs(properties->nto.holes.col(0).dot(overlapMatrix * fixture.occupied.col(0))),
                1.0,
                1e-10);
    EXPECT_NEAR(
        std::abs(properties->nto.particles.col(0).dot(overlapMatrix * fixture.virtuals.col(0))),
        1.0,
        1e-10);

    ASSERT_EQ(properties->dominantPairs.size(), 1u);
    EXPECT_EQ(properties->dominantPairs[0].occupied, 0u);
    EXPECT_EQ(properties->dominantPairs[0].virtualIndex, 0u);
    EXPECT_EQ(properties->dominantPairs[0].spin, 0);
    EXPECT_NEAR(properties->dominantPairs[0].weight, 1.0, 1e-12);
}

TEST(TransitionPropertiesTest, TheH2TripletIsSpinForbiddenAndHasSpinSquaredTwo) {
    const auto molecule = qcx::testing::MakeH2Sto3g();
    const auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const HfFixture fixture = MakeHfFixture(*molecule, *basis);
    ASSERT_TRUE(fixture.ok);

    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = 1;
    space.coupling = SpinCoupling::kTriplet;
    auto op = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, space);
    ASSERT_TRUE(op.has_value()) << op.error().message;
    ExcitationOptions options;
    options.roots = 1;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(*op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    EXPECT_NEAR(solved->states[0].energy, 0.58490675, 1e-7);

    auto properties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, solved->states[0]);
    ASSERT_TRUE(properties.has_value()) << properties.error().message;
    EXPECT_EQ(properties->lengthDipole, Eigen::Vector3d::Zero());
    EXPECT_EQ(properties->velocityDipole, Eigen::Vector3d::Zero());
    EXPECT_EQ(properties->oscillatorStrengthLength, 0.0);
    EXPECT_EQ(properties->oscillatorStrengthVelocity, 0.0);
    EXPECT_NEAR(properties->spinSquared, 2.0, 1e-14);
    ASSERT_EQ(properties->nto.weights.size(), 1u);
    EXPECT_NEAR(properties->nto.weights[0], 1.0, 1e-12);
    ASSERT_EQ(properties->dominantPairs.size(), 1u);
    EXPECT_NEAR(properties->dominantPairs[0].weight, 1.0, 1e-12);
}

TEST(TransitionPropertiesTest, TheNtoWeightsAndDominantPairsFollowTheAmplitudes) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const HfFixture fixture = MakeHfFixture(*molecule, *basis);
    ASSERT_TRUE(fixture.ok);
    ASSERT_EQ(fixture.occupiedCount, 5u);
    ASSERT_EQ(fixture.virtualCount, 2u);

    RotationSpace space;
    space.occupiedAlpha = 5;
    space.virtualAlpha = 2;
    space.coupling = SpinCoupling::kSinglet;

    // Two occupied-virtual pairs with amplitudes 2 and 1: weights 0.8/0.2.
    ExcitedState state;
    state.energy = 0.4;
    state.x.assign(10, 0.0);
    state.x[0 * 2 + 0] = 2.0;
    state.x[1 * 2 + 1] = 1.0;
    auto properties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, state);
    ASSERT_TRUE(properties.has_value()) << properties.error().message;
    ASSERT_EQ(properties->nto.weights.size(), 2u);
    EXPECT_NEAR(properties->nto.weights[0], 0.8, 1e-10);
    EXPECT_NEAR(properties->nto.weights[1], 0.2, 1e-10);
    ASSERT_EQ(properties->dominantPairs.size(), 2u);
    EXPECT_EQ(properties->dominantPairs[0].occupied, 0u);
    EXPECT_EQ(properties->dominantPairs[0].virtualIndex, 0u);
    EXPECT_NEAR(properties->dominantPairs[0].weight, 0.8, 1e-10);
    EXPECT_EQ(properties->dominantPairs[1].occupied, 1u);
    EXPECT_EQ(properties->dominantPairs[1].virtualIndex, 1u);
    EXPECT_NEAR(properties->dominantPairs[1].weight, 0.2, 1e-10);

    // A 0.4 amplitude pair carries weight 0.16/1.16 = 0.138 above the 0.1
    // threshold; a 0.25 pair carries 0.0625/1.0625 = 0.0588 below it.
    ExcitedState below = state;
    below.x[0 * 2 + 0] = 1.0;
    below.x[1 * 2 + 1] = 0.25;
    auto thresholded =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, below);
    ASSERT_TRUE(thresholded.has_value());
    ASSERT_EQ(thresholded->dominantPairs.size(), 1u);
    EXPECT_EQ(thresholded->dominantPairs[0].occupied, 0u);

    // The dipoles are linear in the amplitudes; the oscillator strength is
    // quadratic in the length dipole.
    ExcitedState first = state;
    ExcitedState second = state;
    second.x.assign(10, 0.0);
    second.x[2 * 2 + 1] = 0.7;
    auto firstProperties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, first);
    auto secondProperties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, second);
    auto sumProperties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, state);
    // state == first; add a third call with the sum of first and second.
    ExcitedState combined = first;

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        combined.x[entry] += second.x[entry];
    }

    auto combinedProperties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, combined);
    ASSERT_TRUE(firstProperties.has_value() && secondProperties.has_value() &&
                sumProperties.has_value() && combinedProperties.has_value());
    const Eigen::Vector3d sumDipole =
        firstProperties->lengthDipole + secondProperties->lengthDipole;
    EXPECT_NEAR((combinedProperties->lengthDipole - sumDipole).norm(), 0.0, 1e-10);
    EXPECT_NEAR(combinedProperties->oscillatorStrengthLength,
                (2.0 / 3.0) * combined.energy * combinedProperties->lengthDipole.squaredNorm(),
                1e-12);
    EXPECT_NEAR(combinedProperties->oscillatorStrengthVelocity,
                (2.0 / 3.0) * combinedProperties->velocityDipole.squaredNorm() / combined.energy,
                1e-12);
}

TEST(TransitionPropertiesTest, ANonPositiveEnergyIsRefused) {
    const auto molecule = qcx::testing::MakeH2Sto3g();
    const auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const HfFixture fixture = MakeHfFixture(*molecule, *basis);
    ASSERT_TRUE(fixture.ok);

    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = 1;
    space.coupling = SpinCoupling::kSinglet;
    ExcitedState state;
    state.energy = 0.0;
    state.x = {1.0};
    auto properties =
        ComputeTransitionProperties(*molecule, *basis, fixture.reference, space, state);
    ASSERT_FALSE(properties.has_value());
    EXPECT_EQ(properties.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
} // namespace qcx::response
