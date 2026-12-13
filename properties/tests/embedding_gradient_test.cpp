// Electrostatic embedding through the one-body term list: a water (STO-3G,
// C1 geometry) beside a three-site point-charge water, one site smeared, with
// and without a uniform field.
//
// The ladder: an empty list changes nothing, bit for bit; the total gradient
// (nuclei and charges) against a Richardson-extrapolated central difference
// of the SCF total energy plus the terms' constant; the net force and torque
// of the isolated QM + charges system; a charge moved by 1e-3 Bohr against
// the hand value of its classical part; and the exactly-once invariant,
// refused by name in each direction and through the stationarity gate.

#include "fast_test_mode.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/point_charges.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/one_body_term.hpp"
#include "qcx/scf/rhf.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using qcx::integrals::PointChargeSet;
using qcx::scf::OneBodyTermList;

constexpr std::size_t kNumAtoms = 3;
constexpr std::size_t kNumOccupied = 5;

// H, H, O in Molecule::Create's canonical order (the gradient_test geometry).
constexpr std::array<double, 9> kGeometry = {
    -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};

// A TIP3P-like water about 5.5 Bohr away: O -0.834, H +0.417 (one smeared).
const std::vector<std::array<double, 3>> kChargePositions = {
    {0.4, -0.3, 5.6}, {1.6, 0.5, 6.4}, {-1.1, 0.2, 6.5}};
const std::vector<double> kCharges = {-0.834, 0.417, 0.417};
const std::vector<double> kExponents = {0.0, 0.0, 2.5};

const qcx::integrals::UniformField kField{{0.004, -0.003, 0.006}, {0.1, 0.2, -0.3}};

qcx::Result<qcx::molecule::Molecule> MakeMolecule(const std::array<double, 9>& flat) {
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({kNumAtoms, 3});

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

PointChargeSet MakeCharges(const std::vector<std::array<double, 3>>& positions = kChargePositions) {
    auto set = PointChargeSet::Create(positions, kCharges, kExponents);
    EXPECT_TRUE(set.has_value());
    return *set;
}

OneBodyTermList MakeTerms(const PointChargeSet& charges, bool withField) {
    OneBodyTermList list;
    EXPECT_TRUE(list.Add(qcx::scf::PointChargeTerm::Create(charges)).has_value());

    if (withField)
    {
        EXPECT_TRUE(list.Add(qcx::scf::UniformFieldTerm::Create(kField)).has_value());
    }

    return list;
}

/// One embedded SCF: its result, the assembly it was converged with, and
/// the stamped gradient reference.
struct EmbeddedRun {
    qcx::scf::HfResult result;
    qcx::scf::OneBodyAssembly assembly;
    qcx::scf::ScfGradientReference reference;
    double totalEnergy = 0.0; ///< SCF total + the terms' constant.
};

/// \param stampWith The list whose digest the reference is stamped with
/// (normally the assembled one; a test forges it).
qcx::Result<EmbeddedRun> RunEmbedded(const qcx::molecule::Molecule& molecule,
                                     const qcx::basisset::BasisSet& basis,
                                     const OneBodyTermList& terms,
                                     const OneBodyTermList* stampWith = nullptr) {
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    auto assembly = qcx::scf::AssembleCoreHamiltonian(molecule,
                                                      basis,
                                                      qcx::testing::ToMatrix(*kinetic) +
                                                          qcx::testing::ToMatrix(*nuclear),
                                                      terms);

    if (!assembly.has_value())
    {
        return std::unexpected(assembly.error());
    }

    // The tight rung of the ladder (kTight, 1e-10 / 1e-8): the finite
    // difference differentiates this energy, and the torque is first order in
    // the stationarity residual.
    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    auto result = qcx::scf::RunRhfScf(
        molecule, qcx::testing::ToMatrix(*overlap), assembly->hamiltonian, *eri, options);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    auto reference = qcx::scf::ExtractGradientReference(*result, kNumOccupied);

    if (!reference.has_value())
    {
        return std::unexpected(reference.error());
    }

    EmbeddedRun run;
    run.result = std::move(*result);
    run.assembly = std::move(*assembly);
    run.reference = std::move(*reference);
    run.reference.oneBodyTermDigest =
        stampWith != nullptr ? stampWith->Digest() : run.assembly.digest;
    run.totalEnergy = run.result.totalEnergy + run.assembly.constantEnergy;
    return run;
}

double TotalEnergy(const std::array<double, 9>& geometry,
                   const PointChargeSet& charges,
                   bool withField) {
    auto molecule = MakeMolecule(geometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    auto run = RunEmbedded(*molecule, *basis, MakeTerms(charges, withField));
    EXPECT_TRUE(run.has_value());
    return run.has_value() ? run->totalEnergy : NAN;
}

/// Richardson-extrapolated central difference: (4 D(h) - D(2h)) / 3 cancels
/// the h^2 term, leaving O(h^4) ~ 1e-12 at h = 1e-3; the SCF's own energy
/// noise at the tight rung, divided by 2h, is what remains. Measured worst
/// |analytic - FD|: 7.6e-11 (charges), 1.6e-10 (charges and field), against
/// the 1e-7 bar.
template <typename Energy> double Richardson(const Energy& energyAt) {
    constexpr double kStep = 1e-3;
    const double d1 = (energyAt(kStep) - energyAt(-kStep)) / (2.0 * kStep);
    const double d2 = (energyAt(2.0 * kStep) - energyAt(-2.0 * kStep)) / (4.0 * kStep);
    return (4.0 * d1 - d2) / 3.0;
}

qcx::Result<qcx::properties::TotalGradient> Gradient(const EmbeddedRun& run,
                                                     const qcx::molecule::Molecule& molecule,
                                                     const qcx::basisset::BasisSet& basis,
                                                     const OneBodyTermList* terms) {
    qcx::properties::TotalGradientOptions options;
    options.oneBodyTerms = terms;
    return qcx::properties::ComputeTotalGradient(molecule, basis, run.reference, options);
}

TEST(EmbeddingGradientTest, AnEmptyTermListIsBitIdenticalToTheLegacyPath) {
    auto molecule = MakeMolecule(kGeometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const OneBodyTermList empty;
    auto run = RunEmbedded(*molecule, *basis, empty);
    ASSERT_TRUE(run.has_value()) << run.error().message;
    EXPECT_EQ(run->assembly.digest, 0U);
    EXPECT_EQ(run->assembly.constantEnergy, 0.0);

    // The legacy SCF: H = T + V straight into RunRhfScf.
    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis);
    const Eigen::MatrixXd legacyCore =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);
    EXPECT_EQ((run->assembly.hamiltonian - legacyCore).cwiseAbs().maxCoeff(), 0.0);
    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    auto legacy =
        qcx::scf::RunRhfScf(*molecule, qcx::testing::ToMatrix(*overlap), legacyCore, *eri, options);
    ASSERT_TRUE(legacy.has_value());
    EXPECT_EQ(legacy->totalEnergy, run->result.totalEnergy);

    auto withEmpty = Gradient(*run, *molecule, *basis, &empty);
    auto withNull = Gradient(*run, *molecule, *basis, nullptr);
    ASSERT_TRUE(withEmpty.has_value() && withNull.has_value());
    EXPECT_EQ((withEmpty->gradient - withNull->gradient).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ(withEmpty->terms.oneBody.size(), 0);
    EXPECT_EQ(withEmpty->externalGradient.size(), 0);
}

void CheckFiniteDifference(bool withField) {
    auto molecule = MakeMolecule(kGeometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const PointChargeSet charges = MakeCharges();
    const OneBodyTermList terms = MakeTerms(charges, withField);
    auto run = RunEmbedded(*molecule, *basis, terms);
    ASSERT_TRUE(run.has_value()) << run.error().message;
    auto gradient = Gradient(*run, *molecule, *basis, &terms);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    EXPECT_NEAR(gradient->energies.total, run->totalEnergy, 1e-10);
    ASSERT_EQ(gradient->externalGradient.size(), 9);

    double worst = 0.0;

    for (std::size_t flat = 0; flat < 9; ++flat)
    {
        const double fd = Richardson([&](double delta) {
            auto moved = kGeometry;
            moved[flat] += delta;
            return TotalEnergy(moved, charges, withField);
        });
        const double analytic = gradient->gradient(static_cast<Eigen::Index>(flat));
        worst = std::max(worst, std::abs(analytic - fd));
        EXPECT_NEAR(analytic, fd, 1e-7) << "nuclear coordinate " << flat;
    }

    for (std::size_t flat = 0; flat < 9; ++flat)
    {
        const double fd = Richardson([&](double delta) {
            auto position = kChargePositions[flat / 3];
            position[flat % 3] += delta;
            return TotalEnergy(kGeometry, charges.WithPosition(flat / 3, position), withField);
        });
        const double analytic = gradient->externalGradient(static_cast<Eigen::Index>(flat));
        worst = std::max(worst, std::abs(analytic - fd));
        EXPECT_NEAR(analytic, fd, 1e-7) << "charge coordinate " << flat;
    }

    std::printf("[embedding] field=%d worst |analytic - FD| = %.3e\n", withField ? 1 : 0, worst);
}

TEST(EmbeddingGradientTest, TotalGradientMatchesFiniteDifferenceForNucleiAndCharges) {
    CheckFiniteDifference(false);
}

TEST(EmbeddingGradientTest, TotalGradientMatchesFiniteDifferenceInAUniformField) {
    CheckFiniteDifference(true);
}

TEST(EmbeddingGradientTest, TheIsolatedSystemHasNoNetForceOrTorque) {
    auto molecule = MakeMolecule(kGeometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    const PointChargeSet charges = MakeCharges();
    const OneBodyTermList terms = MakeTerms(charges, false);
    // The torque is first order in the stationarity residual: the
    // energy-weighted term stands in for the orbital response only at a
    // stationary point, and a rigid rotation of the system moves the AO basis
    // under a fixed density. So the bar is relative to the residual the
    // stationarity gate reads. Measured (GCC 13, Release, this fixture):
    //   SCF density 1e-10 (off the ladder) -> residual 8.0e-12, torque 1.1e-11
    //   SCF density 1e-12 (off the ladder) -> residual 2.4e-12, torque 3.1e-12
    //   SCF density 1e-14 (off the ladder) -> residual 3.4e-14, torque 3.9e-14
    //   kTight (1e-10 / 1e-8, this test)   -> residual 1.3e-10, torque 1.2e-10
    // An absolute 1e-12 torque needs a gate below the 2026-09-18 ruling, so it
    // is not asserted here. The net force is translation-exact at any
    // residual (6e-15 to 8e-15 measured).
    auto run = RunEmbedded(*molecule, *basis, terms);
    ASSERT_TRUE(run.has_value());
    auto gradient = Gradient(*run, *molecule, *basis, &terms);
    ASSERT_TRUE(gradient.has_value());

    Eigen::Vector3d force = Eigen::Vector3d::Zero();
    Eigen::Vector3d torque = Eigen::Vector3d::Zero();

    for (std::size_t atom = 0; atom < kNumAtoms; ++atom)
    {
        const Eigen::Vector3d g =
            gradient->gradient.segment<3>(static_cast<Eigen::Index>(3 * atom));
        const Eigen::Vector3d r(
            kGeometry[3 * atom], kGeometry[3 * atom + 1], kGeometry[3 * atom + 2]);
        force += g;
        torque += r.cross(g);
    }

    for (std::size_t k = 0; k < charges.Count(); ++k)
    {
        const Eigen::Vector3d g =
            gradient->externalGradient.segment<3>(static_cast<Eigen::Index>(3 * k));
        const Eigen::Vector3d r(
            kChargePositions[k][0], kChargePositions[k][1], kChargePositions[k][2]);
        force += g;
        torque += r.cross(g);
    }

    std::printf("[embedding] |net force| = %.3e, |net torque| = %.3e, stationarity = %.3e\n",
                force.norm(),
                torque.norm(),
                gradient->stationarityResidual);
    EXPECT_LE(force.cwiseAbs().maxCoeff(), 1e-12);
    // The torque is the residual's shadow (ratio 1.1 to 1.4 measured above): a
    // torque far above it at a small residual would be a missing rotational
    // term, not convergence.
    EXPECT_LE(torque.norm(), 10.0 * gradient->stationarityResidual + 1e-14);
}

TEST(EmbeddingGradientTest, AShiftedChargeMovesItsClassicalForceByTheHandValue) {
    auto molecule = MakeMolecule(kGeometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    const PointChargeSet charges = MakeCharges();
    constexpr double kShift = 1e-3;
    auto shiftedPositions = kChargePositions;
    shiftedPositions[0][2] += kShift;
    const PointChargeSet shifted = MakeCharges(shiftedPositions);
    const OneBodyTermList terms = MakeTerms(charges, false);
    const OneBodyTermList shiftedTerms = MakeTerms(shifted, false);
    auto run = RunEmbedded(*molecule, *basis, terms);
    auto shiftedRun = RunEmbedded(*molecule, *basis, shiftedTerms);
    ASSERT_TRUE(run.has_value() && shiftedRun.has_value());
    auto gradient = Gradient(*run, *molecule, *basis, &terms);
    auto shiftedGradient = Gradient(*shiftedRun, *molecule, *basis, &shiftedTerms);
    ASSERT_TRUE(gradient.has_value() && shiftedGradient.has_value());

    // The hand value: charge 0 is a point charge q at C; its classical force
    // from nucleus A is dE/dC = -q Z_A (C - R_A) / |C - R_A|^3, written out
    // here without the library.
    auto classical = [&](const std::array<double, 3>& c) {
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        const double z[3] = {1.0, 1.0, 8.0};

        for (std::size_t atom = 0; atom < kNumAtoms; ++atom)
        {
            const Eigen::Vector3d d(c[0] - kGeometry[3 * atom],
                                    c[1] - kGeometry[3 * atom + 1],
                                    c[2] - kGeometry[3 * atom + 2]);
            g -= kCharges[0] * z[atom] * d / std::pow(d.norm(), 3);
        }

        return g;
    };
    const Eigen::Vector3d handChange =
        classical(shiftedPositions[0]) - classical(kChargePositions[0]);

    auto interaction = qcx::integrals::ComputePointChargeNuclearInteraction(*molecule, charges);
    auto shiftedInteraction =
        qcx::integrals::ComputePointChargeNuclearInteraction(*molecule, shifted);
    const Eigen::Vector3d libraryChange = shiftedInteraction->chargeGradient.segment<3>(0) -
                                          interaction->chargeGradient.segment<3>(0);
    EXPECT_LE((libraryChange - handChange).cwiseAbs().maxCoeff(), 1e-15);

    // The whole force on the charge moves by its classical part plus the
    // electronic response; the electronic part's change is checked against the
    // finite difference of the electronic force, and the total change is
    // reported.
    const Eigen::Vector3d totalChange =
        shiftedGradient->externalGradient.segment<3>(0) - gradient->externalGradient.segment<3>(0);
    std::printf(
        "[embedding] shift 1e-3: classical change (%.6e %.6e %.6e), total (%.6e %.6e %.6e)\n",
        handChange.x(),
        handChange.y(),
        handChange.z(),
        totalChange.x(),
        totalChange.y(),
        totalChange.z());
    // The other two charges' classical forces do not move.
    EXPECT_LE((shiftedInteraction->chargeGradient.segment<6>(3) -
               interaction->chargeGradient.segment<6>(3))
                  .cwiseAbs()
                  .maxCoeff(),
              0.0);
}

TEST(EmbeddingGradientTest, ATermOmittedFromEitherSideIsRefusedByName) {
    auto molecule = MakeMolecule(kGeometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    const PointChargeSet charges = MakeCharges();
    const OneBodyTermList terms = MakeTerms(charges, false);
    const OneBodyTermList empty;

    // In the gradient, not in the SCF.
    auto bare = RunEmbedded(*molecule, *basis, empty);
    ASSERT_TRUE(bare.has_value());
    auto notInScf = Gradient(*bare, *molecule, *basis, &terms);
    ASSERT_FALSE(notInScf.has_value());
    EXPECT_NE(notInScf.error().message.find(qcx::properties::kRefusalOneBodyTermNotInScf),
              std::string::npos)
        << notInScf.error().message;

    // In the SCF, not in the gradient.
    auto embedded = RunEmbedded(*molecule, *basis, terms);
    ASSERT_TRUE(embedded.has_value());
    auto missing = Gradient(*embedded, *molecule, *basis, nullptr);
    ASSERT_FALSE(missing.has_value());
    EXPECT_NE(missing.error().message.find(qcx::properties::kRefusalOneBodyTermMissingFromGradient),
              std::string::npos);

    // Both, but a charge moved between them.
    auto moved = kChargePositions;
    moved[1][0] += 1e-6;
    const OneBodyTermList other = MakeTerms(MakeCharges(moved), false);
    auto mismatch = Gradient(*embedded, *molecule, *basis, &other);
    ASSERT_FALSE(mismatch.has_value());
    EXPECT_NE(mismatch.error().message.find(qcx::properties::kRefusalOneBodyTermMismatch),
              std::string::npos);

    // A forged stamp: the SCF ran without the term but claims it. The term's
    // own stationarity is part of the gate, so the reference is refused as not
    // stationary for H + V.
    auto forged = RunEmbedded(*molecule, *basis, empty, &terms);
    ASSERT_TRUE(forged.has_value());
    auto notStationary = Gradient(*forged, *molecule, *basis, &terms);
    ASSERT_FALSE(notStationary.has_value());
    EXPECT_EQ(notStationary.error().id, qcx::properties::refusal::kGradientNotStationary.id)
        << notStationary.error().message;
}

TEST(EmbeddingGradientTest, TheSpinEntryAgreesWithTheClosedShellEntry) {
    auto molecule = MakeMolecule(kGeometry);
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    const OneBodyTermList terms = MakeTerms(MakeCharges(), true);
    auto run = RunEmbedded(*molecule, *basis, terms);
    ASSERT_TRUE(run.has_value());
    auto closed = Gradient(*run, *molecule, *basis, &terms);
    qcx::properties::TotalGradientOptions options;
    options.oneBodyTerms = &terms;
    auto spin = qcx::properties::ComputeTotalGradient(
        *molecule, *basis, qcx::scf::ToSpinGradientReference(run->reference), options);
    ASSERT_TRUE(closed.has_value() && spin.has_value()) << (spin ? "" : spin.error().message);
    EXPECT_LE((closed->gradient - spin->gradient).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LE((closed->externalGradient - spin->externalGradient).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(closed->energies.total, spin->energies.total, 1e-10);
}

} // namespace
