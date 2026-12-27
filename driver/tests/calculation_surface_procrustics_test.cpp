// The dual-interface CalculationSurface adapter: lazy creation, one SCF per
// combined energy+gradient request, caching and status translation.

#include "qcx/driver/calculation.hpp"
#include "qcx/driver/calculation_surface.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/io/parse_input.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>

namespace {

std::string WaterToml(
    std::string_view scfBlock = "[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n") {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.757, -0.469], ["H", 0.0, -0.757, -0.469], ["O", 0.0, 0.0, 0.117]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"

)") + std::string(scfBlock);
}

qcx::driver::Calculation MakeCalculation(const std::string& toml) {
    auto input = qcx::io::ParseRunInput(toml);
    EXPECT_TRUE(input.has_value()) << (input ? "" : input.error().message);
    auto calculation = qcx::driver::Calculation::Create(*input);
    EXPECT_TRUE(calculation.has_value()) << (calculation ? "" : calculation.error().message);
    return std::move(*calculation);
}

TEST(CalculationSurfaceProcrusticsTest, CreateIsLazy) {
    auto calculation = MakeCalculation(WaterToml());
    const std::uint64_t generation = calculation.Generation();
    ASSERT_EQ(calculation.RunCount(), 0U);

    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    EXPECT_EQ(calculation.RunCount(), 0U);
    EXPECT_EQ(calculation.Generation(), generation);
    EXPECT_EQ(surface->AtomicNumbers(), (std::vector<int>{1, 1, 8}));
    EXPECT_EQ(surface->StartCoordinates().size(), 18U);
    EXPECT_EQ(surface->EquilibriumGeometry().AtomCount(), 3U);
    auto counts = surface->GetCounts();
    EXPECT_EQ(counts.surfaceCalls, 0U);
    EXPECT_EQ(counts.scfRuns, 0U);
    EXPECT_EQ(counts.coldStartScfRuns, 0U);
    EXPECT_EQ(counts.warmStartScfRuns, 0U);
}

TEST(CalculationSurfaceProcrusticsTest, CombinedEnergyGradientUsesOneScf) {
    auto calculation = MakeCalculation(WaterToml());
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;

    procrustics::SurfacePoint point;
    std::string message;
    auto status = surface->Evaluate(surface->StartCoordinates(),
                                    procrustics::Request::kEnergy | procrustics::Request::kGradient,
                                    point,
                                    message);
    ASSERT_EQ(status, procrustics::Status::kOk) << message;
    EXPECT_TRUE(point.converged);
    EXPECT_EQ(point.fulfilled, procrustics::Request::kEnergy | procrustics::Request::kGradient);
    EXPECT_EQ(point.gradient.size(), 18U);
    EXPECT_EQ(calculation.RunCount(), 1U);

    auto energy = calculation.Energy();
    ASSERT_TRUE(energy.has_value());
    EXPECT_EQ(point.energy, *energy);
    EXPECT_EQ(point.fingerprint, calculation.Generation());

    auto counts = surface->GetCounts();
    EXPECT_EQ(counts.surfaceCalls, 1U);
    EXPECT_EQ(counts.scfRuns, 1U);
    EXPECT_EQ(counts.coldStartScfRuns, 1U);
    EXPECT_EQ(counts.warmStartScfRuns, 0U);
}

TEST(CalculationSurfaceProcrusticsTest, SameGeometryIsCached) {
    auto calculation = MakeCalculation(WaterToml());
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    const auto request = procrustics::Request::kEnergy | procrustics::Request::kGradient;

    procrustics::SurfacePoint first;
    std::string message;
    ASSERT_EQ(surface->Evaluate(surface->StartCoordinates(), request, first, message),
              procrustics::Status::kOk)
        << message;
    ASSERT_EQ(calculation.RunCount(), 1U);

    procrustics::SurfacePoint second;
    ASSERT_EQ(surface->Evaluate(surface->StartCoordinates(), request, second, message),
              procrustics::Status::kOk)
        << message;
    EXPECT_EQ(calculation.RunCount(), 1U);
    EXPECT_EQ(second.energy, first.energy);
    EXPECT_EQ(second.gradient, first.gradient);
    auto counts = surface->GetCounts();
    EXPECT_EQ(counts.surfaceCalls, 2U);
    EXPECT_EQ(counts.scfRuns, 1U);
    EXPECT_EQ(counts.coldStartScfRuns, 1U);
}

TEST(CalculationSurfaceProcrusticsTest, MovedPointUsesOneColdScf) {
    auto calculation = MakeCalculation(WaterToml());
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    const auto request = procrustics::Request::kEnergy | procrustics::Request::kGradient;
    procrustics::SurfacePoint startPoint;
    std::string message;
    ASSERT_EQ(surface->Evaluate(surface->StartCoordinates(), request, startPoint, message),
              procrustics::Status::kOk)
        << message;
    ASSERT_EQ(calculation.RunCount(), 1U);

    std::vector<double> moved = surface->StartCoordinates();
    moved[0] += 0.02;
    procrustics::SurfacePoint point;
    ASSERT_EQ(surface->Evaluate(moved, request, point, message), procrustics::Status::kOk)
        << message;
    EXPECT_EQ(calculation.RunCount(), 2U);
    EXPECT_EQ(point.fingerprint, calculation.Generation());
    auto counts = surface->GetCounts();
    EXPECT_EQ(counts.coldStartScfRuns, 2U);
    EXPECT_EQ(counts.warmStartScfRuns, 0U);
}

TEST(CalculationSurfaceProcrusticsTest, BadCoordinatesAreRejected) {
    auto calculation = MakeCalculation(WaterToml());
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    procrustics::SurfacePoint point;
    std::string message;

    std::vector<double> shortCoordinates = surface->StartCoordinates();
    shortCoordinates.pop_back();
    EXPECT_EQ(surface->Evaluate(shortCoordinates, procrustics::Request::kEnergy, point, message),
              procrustics::Status::kInvalidArgument);

    std::vector<double> nanCoordinates = surface->StartCoordinates();
    nanCoordinates[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(surface->Evaluate(nanCoordinates, procrustics::Request::kEnergy, point, message),
              procrustics::Status::kInvalidArgument);

    std::vector<double> infiniteCoordinates = surface->StartCoordinates();
    infiniteCoordinates[1] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(surface->Evaluate(infiniteCoordinates, procrustics::Request::kEnergy, point, message),
              procrustics::Status::kInvalidArgument);
    EXPECT_EQ(calculation.RunCount(), 0U);
}

TEST(CalculationSurfaceProcrusticsTest, HessianRequestIsUnsupported) {
    auto calculation = MakeCalculation(WaterToml());
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    procrustics::SurfacePoint point;
    std::string message;

    EXPECT_EQ(surface->Evaluate(
                  surface->StartCoordinates(), procrustics::Request::kHessian, point, message),
              procrustics::Status::kUnsupported);
    EXPECT_EQ(calculation.RunCount(), 0U);

    qcx::molecule::MolecularGeometry geometry = surface->EquilibriumGeometry();
    auto harmonic = surface->Evaluate(geometry, qcx::molecule::HarmonicRequest::kHessian);
    ASSERT_FALSE(harmonic.has_value());
    EXPECT_EQ(harmonic.error().id, qcx::driver::refusal::kCalculationSurfaceHessian.id);
}

TEST(CalculationSurfaceProcrusticsTest, UnconvergedScfIsSurfaceFailed) {
    auto calculation = MakeCalculation(WaterToml("[scf]\nmax_iterations = 1\n"));
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    procrustics::SurfacePoint point;
    std::string message;

    EXPECT_EQ(surface->Evaluate(surface->StartCoordinates(),
                                procrustics::Request::kEnergy | procrustics::Request::kGradient,
                                point,
                                message),
              procrustics::Status::kSurfaceFailed);
    EXPECT_FALSE(message.empty());
}

TEST(CalculationSurfaceProcrusticsTest, HarmonicInterfaceEnergyAndGradientStaysOneRun) {
    auto calculation = MakeCalculation(WaterToml());
    auto surface = qcx::driver::CalculationSurface::Create(calculation);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    qcx::molecule::MolecularGeometry geometry = surface->EquilibriumGeometry();

    auto point = surface->Evaluate(geometry,
                                   qcx::molecule::HarmonicRequest::kEnergy |
                                       qcx::molecule::HarmonicRequest::kGradient);
    ASSERT_TRUE(point.has_value()) << point.error().message;
    EXPECT_EQ(calculation.RunCount(), 1U);
    EXPECT_TRUE(point->converged);
    EXPECT_EQ(point->gradient.size(), 18);
    EXPECT_TRUE(
        qcx::molecule::HasRequest(point->fulfilled, qcx::molecule::HarmonicRequest::kGradient));
    EXPECT_TRUE(
        qcx::molecule::HasRequest(point->fulfilled, qcx::molecule::HarmonicRequest::kEnergy));

    auto energyOnly = surface->Evaluate(geometry, qcx::molecule::HarmonicRequest::kEnergy);
    ASSERT_TRUE(energyOnly.has_value()) << energyOnly.error().message;
    EXPECT_EQ(calculation.RunCount(), 1U);
    EXPECT_EQ(energyOnly->energy, point->energy);
}

} // namespace
