// The run-time half of seams S1 and S13: the Calculation lifetime contract
// and the surface adapter, on systems small enough for every CI leg.

#include "qcx/driver/calculation.hpp"
#include "qcx/driver/calculation_surface.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/response/response_state.hpp"

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// Water/STO-3G with the oxygen written LAST and the hydrogens in the reverse
// of their canonical order, so the input-to-canonical permutation is not the
// identity and every input-order claim below is tested against one that is.
std::string WaterToml(std::string_view method, std::string_view trailing = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.757, -0.469], ["H", 0.0, -0.757, -0.469], ["O", 0.0, 0.0, 0.117]]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(method) +
           "fock_builder = \"direct\"\naccuracy = \"kNormal\"\n"
           "[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n" +
           std::string(trailing);
}

// The same water turned about x, so its C2 axis is not along a coordinate axis.
std::string RotatedWaterToml(std::string_view method) {
    const double c = std::cos(0.4);
    const double s = std::sin(0.4);
    const std::array<std::array<double, 3>, 3> coordinates = {
        {{0.0, 0.757, -0.469}, {0.0, -0.757, -0.469}, {0.0, 0.0, 0.117}}};
    const std::array<const char*, 3> symbols = {"H", "H", "O"};
    std::ostringstream toml;
    toml.precision(16);
    toml << "[molecule]\ncharge = 0\nmultiplicity = 1\natoms = [";

    for (std::size_t atom = 0; atom < coordinates.size(); ++atom)
    {
        const double y = c * coordinates[atom][1] - s * coordinates[atom][2];
        const double z = s * coordinates[atom][1] + c * coordinates[atom][2];
        toml << (atom == 0 ? "" : ", ") << "[\"" << symbols[atom] << "\", " << coordinates[atom][0]
             << ", " << y << ", " << z << "]";
    }

    toml << "]\n[basis]\norbital = \"sto-3g\"\n[method]\n"
         << method
         << "fock_builder = \"direct\"\naccuracy = \"kNormal\"\n"
            "[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n";
    return toml.str();
}

// The water cation (a doublet) for the unrestricted rows.
std::string CationToml(std::string_view method, std::string_view trailing = {}) {
    return std::string(R"(
[molecule]
charge = 1
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.469], ["H", 0.0, -0.757, -0.469]]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(method) +
           "fock_builder = \"direct\"\naccuracy = \"kNormal\"\n" + std::string(trailing);
}

// Measured values go to the test record (--gtest_output) at full precision.
std::string Sci(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.6e", value);
    return buffer;
}

qcx::driver::Calculation MakeCalculation(const std::string& toml) {
    auto input = qcx::io::ParseRunInput(toml);
    EXPECT_TRUE(input.has_value()) << (input ? "" : input.error().message);
    auto calculation = qcx::driver::Calculation::Create(*input);
    EXPECT_TRUE(calculation.has_value()) << (calculation ? "" : calculation.error().message);
    return std::move(*calculation);
}

std::vector<std::array<double, 3>> Rows(const Eigen::MatrixXd& coordinates) {
    std::vector<std::array<double, 3>> rows(static_cast<std::size_t>(coordinates.rows()));

    for (Eigen::Index a = 0; a < coordinates.rows(); ++a)
    {
        rows[static_cast<std::size_t>(a)] = {
            coordinates(a, 0), coordinates(a, 1), coordinates(a, 2)};
    }

    return rows;
}

std::vector<double> RowMajor(const Eigen::MatrixXd& m) {
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(m.size()));

    for (Eigen::Index i = 0; i < m.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < m.cols(); ++j)
        {
            out.push_back(m(i, j));
        }
    }

    return out;
}

// A response state built from a snapshot's own reference: the coordinates in
// the canonical order the state's digest is taken over, the spin-summed
// density, and placeholder Fock and MO integrals (the identity is what the
// contract is about; no solve runs). Its screening digest is the reference's
// own, which ResponseState::Create checks.
qcx::Result<qcx::response::ResponseState> MakeResponseState(
    const qcx::driver::CalculationSnapshot& snapshot) {
    const auto atoms = snapshot.coordinatesBohr.rows();
    Eigen::MatrixXd canonical(atoms, 3);

    for (Eigen::Index c = 0; c < atoms; ++c)
    {
        canonical.row(c) =
            snapshot.coordinatesBohr.row(static_cast<Eigen::Index>(snapshot.canonicalOrder[c]));
    }

    const std::size_t n = snapshot.numBasisFunctions;
    const std::vector<double> coordinates = RowMajor(canonical);
    const std::vector<double> coefficients = RowMajor(snapshot.coefficientsAlpha);
    const std::vector<double> energies(snapshot.orbitalEnergiesAlpha.data(),
                                       snapshot.orbitalEnergiesAlpha.data() + n);
    const std::vector<double> density = RowMajor(snapshot.TotalDensity());
    const Eigen::MatrixXd fockMatrix =
        Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    const std::vector<double> fock = RowMajor(fockMatrix);
    const std::vector<double> moTwoElectron(n * n * n * n, 0.0);

    auto identity = qcx::response::MakeResponseReferenceIdentity(coordinates, density);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    qcx::response::ResponseStateReference reference;
    reference.converged = snapshot.converged;
    reference.numBasisFunctions = n;
    reference.numOccupied = snapshot.numAlpha;
    reference.numVirtual = n - snapshot.numAlpha;
    reference.coordinatesBohr = coordinates;
    reference.moCoefficients = coefficients;
    reference.orbitalEnergies = energies;
    reference.density = density;
    reference.fock = fock;
    reference.moTwoElectron = moTwoElectron;

    qcx::response::ResponseScreening screening;
    screening.geometry = identity->geometry;
    screening.pairValues.assign(n * (n + 1) / 2, 1.0);
    screening.pairDerivativeBounds.assign(n * (n + 1) / 2, 1.0);
    return qcx::response::ResponseState::Create(reference, std::move(screening));
}

TEST(CalculationSeamTest, MoveToKeepsOldSnapshotAndRefusesStaleResponseState) {
    auto calculation = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    EXPECT_EQ(calculation.Generation(), 0U);

    auto first = calculation.Snapshot();
    ASSERT_TRUE(first.has_value()) << first.error().message;
    const std::shared_ptr<const qcx::driver::CalculationSnapshot>& old = *first;
    ASSERT_TRUE(old->converged);
    const Eigen::MatrixXd oldCoefficients = old->coefficientsAlpha;
    const Eigen::MatrixXd oldCoordinates = old->coordinatesBohr;
    const double oldEnergy = old->totalEnergy;

    auto oldState = MakeResponseState(*old);
    ASSERT_TRUE(oldState.has_value()) << oldState.error().message;
    ASSERT_TRUE(calculation.AdmitResponseState(*oldState).has_value());

    // Stretch one O-H bond by 0.05 Bohr (the oxygen is input row 2).
    Eigen::MatrixXd moved = oldCoordinates;
    moved(0, 1) += 0.05;
    ASSERT_TRUE(calculation.MoveTo(Rows(moved)).has_value());
    EXPECT_EQ(calculation.Generation(), 1U);

    // Before the new generation is evaluated there is no reference at all.
    auto early = calculation.AdmitResponseState(*oldState);
    ASSERT_FALSE(early.has_value());
    EXPECT_EQ(early.error().id, qcx::driver::refusal::kCalculationNoReference.id);

    auto second = calculation.Snapshot();
    ASSERT_TRUE(second.has_value()) << second.error().message;
    EXPECT_EQ((*second)->generation, 1U);
    EXPECT_NE((*second)->identity.geometry, old->identity.geometry);
    EXPECT_NE((*second)->totalEnergy, oldEnergy);

    // The old snapshot is the same object with the same bits.
    EXPECT_EQ(old->generation, 0U);
    EXPECT_EQ(old->totalEnergy, oldEnergy);
    EXPECT_EQ(old->coefficientsAlpha, oldCoefficients);
    EXPECT_EQ(old->coordinatesBohr, oldCoordinates);

    // The stale state is refused by its identity, by name; a state built from
    // the new snapshot is admitted.
    auto stale = calculation.AdmitResponseState(*oldState);
    ASSERT_FALSE(stale.has_value());
    EXPECT_EQ(stale.error().id, qcx::driver::refusal::kCalculationStaleResponseState.id);
    EXPECT_EQ(stale.error().id, "driver.calculation.stale-response-state");

    auto fresh = MakeResponseState(**second);
    ASSERT_TRUE(fresh.has_value()) << fresh.error().message;
    EXPECT_TRUE(calculation.AdmitResponseState(*fresh).has_value());
}

TEST(CalculationSeamTest, ASnapshotDensityIsTheProjectorOfItsCoefficients) {
    auto calculation = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    auto snapshot = calculation.Snapshot();
    ASSERT_TRUE(snapshot.has_value()) << snapshot.error().message;
    const auto& s = **snapshot;

    EXPECT_EQ(s.origin, qcx::driver::OrbitalOrigin::kPolished);
    EXPECT_TRUE(s.restricted);
    EXPECT_EQ(s.numAlpha, 5U);
    EXPECT_EQ(s.numBasisFunctions, 7U);

    // Bitwise: the snapshot's density IS the projector of its coefficients.
    const auto occupied = s.coefficientsAlpha.leftCols(5);
    const Eigen::MatrixXd projector = occupied * occupied.transpose();
    EXPECT_EQ(s.densityAlpha, projector);
    EXPECT_EQ(s.densityBeta, s.densityAlpha);
    EXPECT_EQ(s.TotalDensity(), 2.0 * projector);
}

TEST(CalculationSeamTest, TheEnergyIsTheRunDriversToTheBit) {
    const std::string toml = WaterToml("type = \"rhf\"\n");
    auto calculation = MakeCalculation(toml);
    auto energy = calculation.Energy();
    ASSERT_TRUE(energy.has_value()) << energy.error().message;

    auto input = qcx::io::ParseRunInput(toml);
    ASSERT_TRUE(input.has_value());
    auto outcome = qcx::driver::RunDriverOutcome(*input);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    EXPECT_EQ(*energy, outcome->result.totalEnergyHartree);
}

TEST(CalculationSeamTest, ACalculationKeepsTheGivenOrientation) {
    const std::string toml = RotatedWaterToml("type = \"rhf\"\n");
    auto input = qcx::io::ParseRunInput(toml);
    ASSERT_TRUE(input.has_value()) << input.error().message;
    ASSERT_TRUE(input->symmetry.reorient);

    auto turned = qcx::driver::RunDriverOutcome(*input);
    ASSERT_TRUE(turned.has_value()) << turned.error().message;
    ASSERT_TRUE(turned->result.orientation.has_value());

    auto calculation = MakeCalculation(toml);
    auto energy = calculation.Energy();
    ASSERT_TRUE(energy.has_value()) << energy.error().message;
    ASSERT_TRUE(calculation.Record().has_value());
    EXPECT_FALSE(calculation.Record()->orientation.has_value());

    auto asGiven = *input;
    asGiven.symmetry.reorient = false;
    auto unturned = qcx::driver::RunDriverOutcome(asGiven);
    ASSERT_TRUE(unturned.has_value()) << unturned.error().message;
    EXPECT_EQ(*energy, unturned->result.totalEnergyHartree);
}

TEST(CalculationSeamTest, TheGradientIsInInputOrderAndMatchesACentralDifference) {
    auto calculation = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    auto gradient = calculation.Gradient();
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ASSERT_EQ(gradient->size(), 9);

    auto snapshot = calculation.Snapshot();
    ASSERT_TRUE(snapshot.has_value());
    const Eigen::MatrixXd start = (*snapshot)->coordinatesBohr;

    // The oxygen's z component (input row 2, index 8): a central difference of
    // the calculation's own energy. A permutation error would compare it with
    // a hydrogen's component, which differs in sign and size.
    constexpr double kStep = 1e-3;
    Eigen::MatrixXd plus = start;
    Eigen::MatrixXd minus = start;
    plus(2, 2) += kStep;
    minus(2, 2) -= kStep;
    ASSERT_TRUE(calculation.MoveTo(Rows(plus)).has_value());
    auto ePlus = calculation.Energy();
    ASSERT_TRUE(ePlus.has_value());
    ASSERT_TRUE(calculation.MoveTo(Rows(minus)).has_value());
    auto eMinus = calculation.Energy();
    ASSERT_TRUE(eMinus.has_value());

    const double difference = (*ePlus - *eMinus) / (2.0 * kStep);
    RecordProperty("analytic", Sci((*gradient)(8)));
    RecordProperty("centralDifference", Sci(difference));
    EXPECT_NEAR((*gradient)(8), difference, 1e-6);
    EXPECT_GT(std::abs((*gradient)(8)), 1e-3);

    // Translational invariance: the three atoms' gradients sum to zero.
    for (int k = 0; k < 3; ++k)
    {
        EXPECT_NEAR((*gradient)(k) + (*gradient)(3 + k) + (*gradient)(6 + k), 0.0, 1e-8);
    }
}

TEST(CalculationSeamTest, UnrestrictedSnapshotsKeepTheProjectorAndNameTheCarveOut) {
    // UHF: the polished exit. UKS: the seam/KS carve-out, whose orbitals are
    // the loop's own diagonalization - still a projector-consistent pair, so
    // the snapshot is published, and its origin says which kind it is.
    auto uhf = MakeCalculation(CationToml("type = \"uhf\"\n"));
    auto uhfSnapshot = uhf.Snapshot();
    ASSERT_TRUE(uhfSnapshot.has_value()) << uhfSnapshot.error().message;
    EXPECT_FALSE((*uhfSnapshot)->restricted);
    EXPECT_EQ((*uhfSnapshot)->origin, qcx::driver::OrbitalOrigin::kPolished);
    EXPECT_EQ((*uhfSnapshot)->numAlpha, 5U);
    EXPECT_EQ((*uhfSnapshot)->numBeta, 4U);

    auto uks = MakeCalculation(CationToml("type = \"uks\"\nfunctional = \"pbe\"\n"));
    auto uksSnapshot = uks.Snapshot();
    ASSERT_TRUE(uksSnapshot.has_value()) << uksSnapshot.error().message;
    EXPECT_EQ((*uksSnapshot)->origin, qcx::driver::OrbitalOrigin::kLoopDiagonalization);
    RecordProperty("uhfFixedPointResidual", Sci((*uhfSnapshot)->fixedPointResidual));
    RecordProperty("uksFixedPointResidual", Sci((*uksSnapshot)->fixedPointResidual));

    for (const auto* s : {&**uhfSnapshot, &**uksSnapshot})
    {
        const auto a = s->coefficientsAlpha.leftCols(static_cast<Eigen::Index>(s->numAlpha));
        const auto b = s->coefficientsBeta.leftCols(static_cast<Eigen::Index>(s->numBeta));
        EXPECT_EQ(s->densityAlpha, Eigen::MatrixXd(a * a.transpose()));
        EXPECT_EQ(s->densityBeta, Eigen::MatrixXd(b * b.transpose()));
    }
}

TEST(CalculationSeamTest, RksRohfAndRoksPublishTheirSnapshots) {
    struct Case {
        const char* name;
        std::string toml;
        qcx::io::MethodType method;
    };

    const std::array cases{
        Case{"rks", WaterToml("type = \"rks\"\nfunctional = \"pbe\"\n"), qcx::io::MethodType::kRks},
        Case{"rohf",
             CationToml("type = \"rohf\"\n", "[symmetry]\nfull_group = false\n"),
             qcx::io::MethodType::kRohf},
        Case{"roks",
             CationToml("type = \"roks\"\nfunctional = \"pbe\"\n",
                        "[symmetry]\nfull_group = false\n"),
             qcx::io::MethodType::kRoks},
    };

    for (const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        auto calculation = MakeCalculation(c.toml);
        auto snapshot = calculation.Snapshot();
        ASSERT_TRUE(snapshot.has_value()) << snapshot.error().message;
        EXPECT_EQ((*snapshot)->method, c.method);
    }
}

TEST(CalculationSeamTest, RefusedMovesChangeNothing) {
    auto calculation = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    auto before = calculation.Snapshot();
    ASSERT_TRUE(before.has_value());

    const std::vector<std::array<double, 3>> two(2, std::array<double, 3>{0.0, 0.0, 0.0});
    auto wrongCount = calculation.MoveTo(two);
    ASSERT_FALSE(wrongCount.has_value());
    EXPECT_EQ(wrongCount.error().id, qcx::driver::refusal::kCalculationMoveAtomCount.id);

    auto projected = calculation.MoveTo(Rows((*before)->coordinatesBohr),
                                        qcx::driver::GuessPolicy::kProjectPrevious);
    ASSERT_FALSE(projected.has_value());
    EXPECT_EQ(projected.error().id, qcx::driver::refusal::kCalculationGuessProjection.id);
    EXPECT_EQ(projected.error().code, qcx::ErrorCode::kUnimplemented);

    EXPECT_EQ(calculation.Generation(), 0U);
    auto after = calculation.Snapshot();
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(after->get(), before->get()) << "a refused move dropped the snapshot";
}

TEST(CalculationSurfaceSeamTest, EvaluateIsMoveToPlusGradientBitwise) {
    auto calculation = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;

    qcx::molecule::MolecularGeometry geometry = surface->EquilibriumGeometry();
    EXPECT_EQ(geometry.atomicNumbers, (std::vector<int>{1, 1, 8}));
    geometry.coordinatesBohr(1, 2) += 0.02;

    auto point = surface->Evaluate(geometry, qcx::molecule::HarmonicRequest::kGradient);
    ASSERT_TRUE(point.has_value()) << point.error().message;

    auto direct = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    ASSERT_TRUE(direct.MoveTo(Rows(geometry.coordinatesBohr)).has_value());
    auto gradient = direct.Gradient();
    ASSERT_TRUE(gradient.has_value());
    EXPECT_EQ(point->gradient, *gradient);
    EXPECT_TRUE(point->converged);

    auto counted = MakeCalculation(WaterToml("type = \"rhf\"\n"));
    auto countedSurface = qcx::driver::CalculationSurface::Create(counted);
    ASSERT_TRUE(countedSurface.has_value()) << countedSurface.error().message;
    qcx::molecule::MolecularGeometry countedGeometry = countedSurface->EquilibriumGeometry();
    countedGeometry.coordinatesBohr(1, 2) += 0.02;
    const std::size_t before = counted.RunCount();
    auto countedPoint =
        countedSurface->Evaluate(countedGeometry, qcx::molecule::HarmonicRequest::kGradient);
    ASSERT_TRUE(countedPoint.has_value()) << countedPoint.error().message;
    EXPECT_EQ(counted.RunCount(), before + 1)
        << "a gradient surface evaluation must run the driver once";

    auto hessian = surface->Evaluate(geometry, qcx::molecule::HarmonicRequest::kHessian);
    ASSERT_FALSE(hessian.has_value());
    EXPECT_EQ(hessian.error().id, qcx::driver::refusal::kCalculationSurfaceHessian.id);
}

} // namespace
