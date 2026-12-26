// The batched, spin-resolved XC kernel action (xc_kernel_many.hpp).
//
// The checks, in the order the acceptance rests on them:
//   - the singlet AO action against the MO XcKernelAction oracle on the same
//     frozen screen (K1): the contraction of the AO potential with the orbital
//     pair equals twice the MO action's entry (the MO action is one quarter of
//     the energy second derivative);
//   - the second difference of the engine's energy along a linear spin-density
//     path against the AO potential, for the singlet, triplet and unrestricted
//     patterns and an LDA, a GGA and a tau functional (K2);
//   - the triplet pattern computed with the singlet response fails the same
//     finite difference (K3);
//   - a functional whose tier-1 first derivatives are zeroed - the curvature
//     term dropped - fails the same finite difference (K4);
//   - the batch: one grid pass, and a batch equals the single-trial calls;
//   - the documented refusals.
//
// The fixture is the H2O/STO-3G grid on a coarse quadrature: the grid is the
// same on both sides of every comparison, so exactness is irrelevant and only
// consistency is measured.

#include "h2o_sto3g.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/grid/xc_kernel_many.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <excgrid/kernel.hpp>
#include <gtest/gtest.h>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::grid {
namespace {

constexpr std::size_t kRadialPoints = 20;
constexpr std::size_t kAngularPoints = 50;

// Keep every shell: both sides freeze the same screening, so keeping all of
// them makes the freezing invisible to the comparison.
constexpr double kScreeningTolerance = -1.0;

// The second-difference step and its half; the Richardson combination of the
// two steps removes the second-order truncation term.
constexpr double kFiniteDifferenceStep = 2e-3;
constexpr double kFiniteDifferenceTolerance = 1e-6;

// The negative controls' failure bar: dropping the curvature term or using the
// singlet response for a triplet breaks the gate by far more than its bar.
constexpr double kControlFloor = 1e-3;

std::string Scientific(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.6e", value);
    return buffer;
}

Eigen::MatrixXd RotationMatrix(std::size_t size) {
    Eigen::MatrixXd rotation =
        Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));
    double angle = 0.4;

    for (std::size_t left = 0; left < size; ++left)
    {
        for (std::size_t right = left + 1; right < size; ++right)
        {
            const double cosine = std::cos(angle);
            const double sine = std::sin(angle);
            angle += 0.37;

            for (std::size_t row = 0; row < size; ++row)
            {
                const double first =
                    rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(left));
                const double second =
                    rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(right));
                rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(left)) =
                    cosine * first - sine * second;
                rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(right)) =
                    sine * first + cosine * second;
            }
        }
    }

    return rotation;
}

struct KernelFixture {
    XcGridEngine engine;
    Eigen::MatrixXd orbitals; ///< AOCount() x (o + v), occupied columns first.
    Eigen::MatrixXd density; ///< 2 C_o C_o^T (spin-summed).
    Eigen::MatrixXd spinDensity; ///< C_o C_o^T = density / 2.
    std::size_t numOccupied = 0;
    std::size_t numVirtual = 0;
};

std::optional<KernelFixture> MakeKernelFixture(std::string_view functionalName) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::nullopt;
    }

    auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::nullopt;
    }

    XcGridSettings settings;
    settings.radialPoints = kRadialPoints;
    settings.angularPoints = kAngularPoints;
    settings.blockTarget = 256;

    auto engine = XcGridEngine::Create(*molecule, *basis, functionalName, settings);

    if (!engine.has_value())
    {
        return std::nullopt;
    }

    const std::size_t aoCount = engine->Evaluator().AOCount();
    const std::size_t numOccupied = static_cast<std::size_t>(molecule->ElectronCount()) / 2;
    const std::size_t numVirtual = aoCount - numOccupied;

    Eigen::MatrixXd orbitals =
        RotationMatrix(aoCount).leftCols(static_cast<Eigen::Index>(numOccupied + numVirtual));
    const Eigen::MatrixXd occupied = orbitals.leftCols(static_cast<Eigen::Index>(numOccupied));
    const Eigen::MatrixXd density = 2.0 * occupied * occupied.transpose();

    return KernelFixture{
        std::move(*engine), std::move(orbitals), density, 0.5 * density, numOccupied, numVirtual};
}

// The symmetric AO trial matrix of the amplitude x_ai = 1: its spin density
// response is C_a C_i^T + C_i C_a^T.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): occupied and virtual slots.
Eigen::MatrixXd TrialDensity(const KernelFixture& fixture, std::size_t occupied, std::size_t virt) {
    const Eigen::VectorXd virtualColumn =
        fixture.orbitals.col(static_cast<Eigen::Index>(fixture.numOccupied + virt));
    const Eigen::VectorXd occupiedColumn =
        fixture.orbitals.col(static_cast<Eigen::Index>(occupied));
    return virtualColumn * occupiedColumn.transpose() + occupiedColumn * virtualColumn.transpose();
}

// The engine's XC energy along a spin-density path.
double SpinEnergy(const KernelFixture& fixture,
                  const Eigen::MatrixXd& deltaAlpha,
                  const Eigen::MatrixXd& deltaBeta,
                  double t) {
    const auto evaluated = fixture.engine.Evaluate(fixture.spinDensity + t * deltaAlpha,
                                                   fixture.spinDensity + t * deltaBeta);

    if (!evaluated.has_value())
    {
        return std::nan("");
    }

    return evaluated->energy;
}

// The fourth-order central second difference of the energy along the path at
// steps h and h/2.
double SecondDifference(const KernelFixture& fixture,
                        const Eigen::MatrixXd& deltaAlpha,
                        const Eigen::MatrixXd& deltaBeta) {
    const auto second = [&](double step) {
        return (SpinEnergy(fixture, deltaAlpha, deltaBeta, step) -
                2.0 * SpinEnergy(fixture, deltaAlpha, deltaBeta, 0.0) +
                SpinEnergy(fixture, deltaAlpha, deltaBeta, -step)) /
               (step * step);
    };
    const double coarse = second(kFiniteDifferenceStep);
    const double fine = second(0.5 * kFiniteDifferenceStep);
    return (4.0 * fine - coarse) / 3.0;
}

// The inner product of two symmetric AO matrices.
double InnerProduct(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) {
    return left.cwiseProduct(right).sum();
}

// A functional whose first derivatives the test zeroes on the way out: the
// second-derivative contraction is the wrapped functional's, the curvature
// term built from the first derivatives is dropped.
class ZeroFirstDerivativeFunctional final : public excgrid::XcFunctional {
public:
    explicit ZeroFirstDerivativeFunctional(const excgrid::XcFunctional& inner) : _inner(&inner) {}

    [[nodiscard]] bool UsesGradient() const override {
        return _inner->UsesGradient();
    }

    [[nodiscard]] double ExchangeFraction() const override {
        return _inner->ExchangeFraction();
    }

    [[nodiscard]] excgrid::ComponentMask RequiredMask() const override {
        return _inner->RequiredMask();
    }

    [[nodiscard]] excgrid::ComponentMask SecondDerivativeMask() const noexcept override {
        return _inner->SecondDerivativeMask();
    }

    [[nodiscard]] excgrid::KernelStatus EvaluatePoint(const excgrid::PointInputs& inputs,
                                                      excgrid::PointResult& result) const override {
        return _inner->EvaluatePoint(inputs, result);
    }

    [[nodiscard]] excgrid::KernelStatus EvaluatePointWithSecondDerivatives(
        const excgrid::PointInputs& inputs,
        std::span<const double> rightHandSide,
        excgrid::PointResult& result,
        excgrid::PointSecondDerivative& second) const override {
        const excgrid::KernelStatus status =
            _inner->EvaluatePointWithSecondDerivatives(inputs, rightHandSide, result, second);

        if (status == excgrid::KernelStatus::kOk)
        {
            result.first.fill(0.0);
        }

        return status;
    }

private:
    const excgrid::XcFunctional* _inner;
};

// A functional whose masks are the test's: the refusal path reads the
// capability report and nothing else.
class SyntheticFunctional final : public excgrid::XcFunctional {
public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): required and spanned masks.
    SyntheticFunctional(excgrid::ComponentMask required, excgrid::ComponentMask spanned) :
        _required(required), _spanned(spanned) {}

    [[nodiscard]] bool UsesGradient() const override {
        return false;
    }

    [[nodiscard]] double ExchangeFraction() const override {
        return 0.0;
    }

    [[nodiscard]] excgrid::ComponentMask RequiredMask() const override {
        return _required;
    }

    [[nodiscard]] excgrid::ComponentMask SecondDerivativeMask() const noexcept override {
        return _spanned;
    }

    [[nodiscard]] excgrid::KernelStatus EvaluatePoint(const excgrid::PointInputs&,
                                                      excgrid::PointResult&) const override {
        return excgrid::KernelStatus::kOk;
    }

private:
    excgrid::ComponentMask _required;
    excgrid::ComponentMask _spanned;
};

excgrid::ComponentMask DensityAndGradientTier() {
    excgrid::ComponentMask mask;
    mask.Set(excgrid::Component::RhoA);
    mask.Set(excgrid::Component::RhoB);
    mask.Set(excgrid::Component::SigmaAa);
    mask.Set(excgrid::Component::SigmaAb);
    mask.Set(excgrid::Component::SigmaBb);
    return mask;
}

// K1: the AO singlet action on the trial of one orbital amplitude contracted
// into the orbital pair is twice the MO action's entry at that amplitude.
TEST(XcKernelManyTest, TheSingletActionIsTheMoKernelAction) {
    for (const std::string_view name : std::array<std::string_view, 3>{"slater", "pbe", "tau_x"})
    {
        const auto fixture = MakeKernelFixture(name);
        ASSERT_TRUE(fixture.has_value()) << name;

        auto action = XcKernelAction::Create(fixture->engine,
                                             fixture->orbitals,
                                             fixture->density,
                                             fixture->numOccupied,
                                             fixture->numVirtual,
                                             XcKernelSettings{kScreeningTolerance});
        ASSERT_TRUE(action.has_value()) << name << ": " << action.error().message;
        auto many = XcKernelMany::Create(fixture->engine,
                                         fixture->spinDensity,
                                         fixture->spinDensity,
                                         XcKernelSettings{kScreeningTolerance});
        ASSERT_TRUE(many.has_value()) << name << ": " << many.error().message;

        const std::size_t dimension = fixture->numOccupied * fixture->numVirtual;
        const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());
        double worst = 0.0;

        for (std::size_t column = 0; column < dimension; ++column)
        {
            std::vector<double> basisVector(dimension, 0.0);
            basisVector[column] = 1.0;
            std::vector<double> moResult(dimension, 0.0);
            ASSERT_TRUE(action->Apply(basisVector, moResult).has_value());

            const std::size_t occupied = column / fixture->numVirtual;
            const std::size_t virt = column % fixture->numVirtual;
            const Eigen::MatrixXd trial = TrialDensity(*fixture, occupied, virt);

            const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, nullptr}};
            std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
            std::vector<Eigen::MatrixXd> fockBeta;
            auto stats = many->ApplyMany(KernelSpinPattern::kSinglet, trials, fockAlpha, fockBeta);
            ASSERT_TRUE(stats.has_value()) << name << ": " << stats.error().message;
            EXPECT_EQ(stats->gridPasses, 1u);
            EXPECT_EQ(stats->trials, 1u);
            EXPECT_GT(stats->pointsVisited, 0u);

            for (std::size_t row = 0; row < dimension; ++row)
            {
                const Eigen::VectorXd virtualColumn = fixture->orbitals.col(
                    static_cast<Eigen::Index>(fixture->numOccupied + row % fixture->numVirtual));
                const Eigen::VectorXd occupiedColumn =
                    fixture->orbitals.col(static_cast<Eigen::Index>(row / fixture->numVirtual));
                const double aoEntry = virtualColumn.dot(fockAlpha[0] * occupiedColumn);
                worst = std::max(worst, std::abs(aoEntry - 2.0 * moResult[row]));
            }
        }

        RecordProperty(std::string(name) + " oracle deviation", Scientific(worst));
        EXPECT_LT(worst, 1e-10) << name << ": the AO and MO actions disagree";
    }
}

// K2: the second difference of the engine's energy along a spin-density path
// equals the AO potential contracted with the trial, for every pattern.
TEST(XcKernelManyTest, ThePotentialContractedWithTheTrialIsTheEnergySecondDifference) {
    for (const std::string_view name : std::array<std::string_view, 3>{"slater", "pbe", "tau_x"})
    {
        const auto fixture = MakeKernelFixture(name);
        ASSERT_TRUE(fixture.has_value()) << name;
        auto many = XcKernelMany::Create(fixture->engine,
                                         fixture->spinDensity,
                                         fixture->spinDensity,
                                         XcKernelSettings{kScreeningTolerance});
        ASSERT_TRUE(many.has_value()) << name << ": " << many.error().message;
        const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());

        const Eigen::MatrixXd trial = TrialDensity(*fixture, 0, 0);
        const Eigen::MatrixXd other = TrialDensity(*fixture, 1, fixture->numVirtual - 1);
        ASSERT_GT((trial - other).cwiseAbs().maxCoeff(), 1e-2);

        double deviation = 0.0;

        // Singlet: delta D_alpha = delta D_beta = trial.
        {
            const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, nullptr}};
            std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
            std::vector<Eigen::MatrixXd> fockBeta;
            auto stats = many->ApplyMany(KernelSpinPattern::kSinglet, trials, fockAlpha, fockBeta);
            ASSERT_TRUE(stats.has_value()) << stats.error().message;
            const double analytic = InnerProduct(fockAlpha[0], trial);
            const double numeric = SecondDifference(*fixture, trial, trial);
            deviation = std::max(deviation, std::abs(analytic - numeric));
            EXPECT_LT(std::abs(analytic - numeric), kFiniteDifferenceTolerance)
                << name << " singlet: analytic " << analytic << " numeric " << numeric;
        }

        // Triplet: delta D_alpha = trial, delta D_beta = -trial.
        {
            const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, nullptr}};
            std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
            std::vector<Eigen::MatrixXd> fockBeta;
            auto stats = many->ApplyMany(KernelSpinPattern::kTriplet, trials, fockAlpha, fockBeta);
            ASSERT_TRUE(stats.has_value()) << stats.error().message;
            const double analytic = InnerProduct(fockAlpha[0], trial);
            const double numeric = SecondDifference(*fixture, trial, -trial);
            deviation = std::max(deviation, std::abs(analytic - numeric));
            EXPECT_LT(std::abs(analytic - numeric), kFiniteDifferenceTolerance)
                << name << " triplet: analytic " << analytic << " numeric " << numeric;
        }

        // Unrestricted: independent alpha and beta trials.
        {
            const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, &other}};
            std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
            std::vector<Eigen::MatrixXd> fockBeta(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
            auto stats =
                many->ApplyMany(KernelSpinPattern::kUnrestricted, trials, fockAlpha, fockBeta);
            ASSERT_TRUE(stats.has_value()) << stats.error().message;
            const double analytic =
                InnerProduct(fockAlpha[0], trial) + InnerProduct(fockBeta[0], other);
            const double numeric = SecondDifference(*fixture, trial, other);
            deviation = std::max(deviation, std::abs(analytic - numeric));
            EXPECT_LT(std::abs(analytic - numeric), kFiniteDifferenceTolerance)
                << name << " unrestricted: analytic " << analytic << " numeric " << numeric;
        }

        RecordProperty(std::string(name) + " finite-difference deviation", Scientific(deviation));
    }
}

// K3: the negative control - the singlet response used where the triplet one
// was asked for - breaks the finite-difference gate.
TEST(XcKernelManyTest, ATripletRunWithTheSingletResponseFailsTheGate) {
    const auto fixture = MakeKernelFixture("pbe");
    ASSERT_TRUE(fixture.has_value());
    auto many = XcKernelMany::Create(fixture->engine,
                                     fixture->spinDensity,
                                     fixture->spinDensity,
                                     XcKernelSettings{kScreeningTolerance});
    ASSERT_TRUE(many.has_value()) << many.error().message;
    const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());

    const Eigen::MatrixXd trial = TrialDensity(*fixture, 0, 0);
    const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, nullptr}};
    std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
    std::vector<Eigen::MatrixXd> fockBeta;
    ASSERT_TRUE(
        many->ApplyMany(KernelSpinPattern::kSinglet, trials, fockAlpha, fockBeta).has_value());

    const double wrong = InnerProduct(fockAlpha[0], trial);
    const double numeric = SecondDifference(*fixture, trial, -trial);
    RecordProperty("singlet-response triplet control", Scientific(std::abs(wrong - numeric)));
    EXPECT_GT(std::abs(wrong - numeric), kControlFloor);
}

// K4: the negative control - the tier-1 first derivatives zeroed, which drops
// the curvature term - breaks the finite-difference gate on a GGA functional.
TEST(XcKernelManyTest, ADroppedCurvatureTermFailsTheGate) {
    const auto fixture = MakeKernelFixture("pbe");
    ASSERT_TRUE(fixture.has_value());
    const ZeroFirstDerivativeFunctional control(fixture->engine.Functional());
    auto many = XcKernelMany::Create(fixture->engine.Grid().Blocks(),
                                     fixture->engine.Evaluator(),
                                     control,
                                     fixture->engine.ShellEnvelopes(),
                                     fixture->spinDensity,
                                     fixture->spinDensity,
                                     XcKernelSettings{kScreeningTolerance});
    ASSERT_TRUE(many.has_value()) << many.error().message;
    const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());

    const Eigen::MatrixXd trial = TrialDensity(*fixture, 0, 0);
    const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, nullptr}};
    std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
    std::vector<Eigen::MatrixXd> fockBeta;
    ASSERT_TRUE(
        many->ApplyMany(KernelSpinPattern::kSinglet, trials, fockAlpha, fockBeta).has_value());

    const double dropped = InnerProduct(fockAlpha[0], trial);
    const double numeric = SecondDifference(*fixture, trial, trial);
    RecordProperty("dropped-curvature control", Scientific(std::abs(dropped - numeric)));
    EXPECT_GT(std::abs(dropped - numeric), kControlFloor);
}

// The batch: one grid pass serves every trial, and a batch is the single-trial
// calls to the last bit (each trial is accumulated in the same point order).
TEST(XcKernelManyTest, ABatchIsOneGridPassAndTheSingleTrialCalls) {
    const auto fixture = MakeKernelFixture("pbe");
    ASSERT_TRUE(fixture.has_value());
    auto many = XcKernelMany::Create(fixture->engine,
                                     fixture->spinDensity,
                                     fixture->spinDensity,
                                     XcKernelSettings{kScreeningTolerance});
    ASSERT_TRUE(many.has_value()) << many.error().message;
    const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());

    const Eigen::MatrixXd first = TrialDensity(*fixture, 0, 0);
    const Eigen::MatrixXd second = TrialDensity(*fixture, 1, 0);
    const Eigen::MatrixXd third = TrialDensity(*fixture, 0, 1);
    const std::array<KernelTrial, 3> batch = {
        KernelTrial{&first, nullptr}, KernelTrial{&second, nullptr}, KernelTrial{&third, nullptr}};
    std::vector<Eigen::MatrixXd> batched(3, Eigen::MatrixXd::Zero(aoCount, aoCount));
    std::vector<Eigen::MatrixXd> fockBeta;
    auto stats = many->ApplyMany(KernelSpinPattern::kSinglet, batch, batched, fockBeta);
    ASSERT_TRUE(stats.has_value()) << stats.error().message;
    EXPECT_EQ(stats->trials, 3u);
    EXPECT_EQ(stats->gridPasses, 1u);
    EXPECT_GT(stats->pointsVisited, 0u);

    for (std::size_t trial = 0; trial < batch.size(); ++trial)
    {
        const std::array<KernelTrial, 1> single = {batch[trial]};
        std::vector<Eigen::MatrixXd> alone(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
        auto singleStats = many->ApplyMany(KernelSpinPattern::kSinglet, single, alone, fockBeta);
        ASSERT_TRUE(singleStats.has_value()) << singleStats.error().message;
        EXPECT_EQ((batched[trial] - alone[0]).cwiseAbs().maxCoeff(), 0.0) << trial;
    }
}

// The documented refusals: a functional without a tier, a tier that does not
// span the required components, and the shape mismatches.
TEST(XcKernelManyTest, TheEntryNamesItsRefusals) {
    const auto fixture = MakeKernelFixture("slater");
    ASSERT_TRUE(fixture.has_value());
    const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());

    {
        const SyntheticFunctional functional{excgrid::ComponentMask::Collinear(),
                                             excgrid::ComponentMask{}};
        const auto action = XcKernelMany::Create(fixture->engine.Grid().Blocks(),
                                                 fixture->engine.Evaluator(),
                                                 functional,
                                                 fixture->engine.ShellEnvelopes(),
                                                 fixture->spinDensity,
                                                 fixture->spinDensity,
                                                 XcKernelSettings{kScreeningTolerance});
        ASSERT_FALSE(action.has_value());
        EXPECT_EQ(action.error().code, qcx::ErrorCode::kUnimplemented);
        EXPECT_NE(action.error().message.find("no second-derivative tier"), std::string::npos)
            << action.error().message;
    }

    {
        const SyntheticFunctional functional{excgrid::ComponentMask::Collinear(),
                                             DensityAndGradientTier()};
        const auto action = XcKernelMany::Create(fixture->engine.Grid().Blocks(),
                                                 fixture->engine.Evaluator(),
                                                 functional,
                                                 fixture->engine.ShellEnvelopes(),
                                                 fixture->spinDensity,
                                                 fixture->spinDensity,
                                                 XcKernelSettings{kScreeningTolerance});
        ASSERT_FALSE(action.has_value());
        EXPECT_EQ(action.error().code, qcx::ErrorCode::kUnimplemented);
        EXPECT_NE(action.error().message.find("tauA, tauB"), std::string::npos)
            << action.error().message;
    }

    {
        auto action = XcKernelMany::Create(fixture->engine,
                                           Eigen::MatrixXd::Zero(2, 2),
                                           fixture->spinDensity,
                                           XcKernelSettings{kScreeningTolerance});
        ASSERT_FALSE(action.has_value());
        EXPECT_EQ(action.error().code, qcx::ErrorCode::kInvalidArgument);
    }

    auto many = XcKernelMany::Create(fixture->engine,
                                     fixture->spinDensity,
                                     fixture->spinDensity,
                                     XcKernelSettings{kScreeningTolerance});
    ASSERT_TRUE(many.has_value()) << many.error().message;
    const Eigen::MatrixXd trial = TrialDensity(*fixture, 0, 0);
    const std::array<KernelTrial, 1> trials = {KernelTrial{&trial, nullptr}};
    std::vector<Eigen::MatrixXd> fockAlpha(1, Eigen::MatrixXd::Zero(aoCount, aoCount));
    std::vector<Eigen::MatrixXd> fockBeta;

    {
        const std::array<KernelTrial, 1> missing = {KernelTrial{nullptr, nullptr}};
        auto result = many->ApplyMany(KernelSpinPattern::kSinglet, missing, fockAlpha, fockBeta);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
    }

    {
        std::vector<Eigen::MatrixXd> empty;
        auto result = many->ApplyMany(KernelSpinPattern::kSinglet, trials, empty, fockBeta);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
    }

    {
        auto result =
            many->ApplyMany(KernelSpinPattern::kUnrestricted, trials, fockAlpha, fockBeta);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
    }
}

TEST(XcKernelManyTest,
     TheUnrestrictedKernelMatchesTheDisplacedSpinPotentialsOnAnAsymmetricReference) {
    // K5 (item 2.3 cross-spin oracle): a spin-polarised UKS reference has
    // four independent kernel blocks (alpha-alpha, alpha-beta, beta-alpha,
    // beta-beta). Perturbing only alpha and reading BOTH displaced potentials
    // pins the cross-spin block; an implementation that drops it returns a
    // zero beta potential against a nonzero displaced derivative.
    const auto fixture = MakeKernelFixture("pbe");
    ASSERT_TRUE(fixture.has_value());
    const Eigen::MatrixXd alpha = fixture->spinDensity;
    const Eigen::MatrixXd beta = 0.65 * fixture->spinDensity;
    auto many =
        XcKernelMany::Create(fixture->engine, alpha, beta, XcKernelSettings{kScreeningTolerance});
    ASSERT_TRUE(many.has_value()) << many.error().message;

    const auto aoCount = static_cast<Eigen::Index>(fixture->engine.Evaluator().AOCount());
    const Eigen::MatrixXd alphaTrial = TrialDensity(*fixture, 0, 0);
    const Eigen::MatrixXd betaTrial = TrialDensity(*fixture, 1, fixture->numVirtual - 1);
    const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(aoCount, aoCount);
    ASSERT_GT((alphaTrial - betaTrial).cwiseAbs().maxCoeff(), 1e-2);

    const auto derivativeAt =
        [&](const Eigen::MatrixXd& deltaAlpha,
            const Eigen::MatrixXd& deltaBeta,
            double step) -> std::optional<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> {
        auto plus = fixture->engine.Evaluate(alpha + step * deltaAlpha, beta + step * deltaBeta);
        auto minus = fixture->engine.Evaluate(alpha - step * deltaAlpha, beta - step * deltaBeta);

        if (!plus.has_value() || !minus.has_value())
        {
            return std::nullopt;
        }

        return std::make_pair((plus->potentialAlpha - minus->potentialAlpha) / (2.0 * step),
                              (plus->potentialBeta - minus->potentialBeta) / (2.0 * step));
    };
    const auto richardson = [&](const Eigen::MatrixXd& deltaAlpha, const Eigen::MatrixXd& deltaBeta)
        -> std::optional<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> {
        const auto coarse = derivativeAt(deltaAlpha, deltaBeta, kFiniteDifferenceStep);
        const auto fine = derivativeAt(deltaAlpha, deltaBeta, 0.5 * kFiniteDifferenceStep);

        if (!coarse.has_value() || !fine.has_value())
        {
            return std::nullopt;
        }

        return std::make_pair((4.0 * fine->first - coarse->first) / 3.0,
                              (4.0 * fine->second - coarse->second) / 3.0);
    };

    const std::array<KernelTrial, 2> trials = {KernelTrial{&alphaTrial, &zero},
                                               KernelTrial{&zero, &betaTrial}};
    std::vector<Eigen::MatrixXd> fockAlpha(2, Eigen::MatrixXd::Zero(aoCount, aoCount));
    std::vector<Eigen::MatrixXd> fockBeta(2, Eigen::MatrixXd::Zero(aoCount, aoCount));
    auto stats = many->ApplyMany(KernelSpinPattern::kUnrestricted, trials, fockAlpha, fockBeta);
    ASSERT_TRUE(stats.has_value()) << stats.error().message;

    const auto alphaResponse = richardson(alphaTrial, zero);
    const auto betaResponse = richardson(zero, betaTrial);
    ASSERT_TRUE(alphaResponse.has_value());
    ASSERT_TRUE(betaResponse.has_value());

    const double alphaAlphaDeviation = (fockAlpha[0] - alphaResponse->first).cwiseAbs().maxCoeff();
    const double betaAlphaDeviation = (fockBeta[0] - alphaResponse->second).cwiseAbs().maxCoeff();
    const double alphaBetaDeviation = (fockAlpha[1] - betaResponse->first).cwiseAbs().maxCoeff();
    const double betaBetaDeviation = (fockBeta[1] - betaResponse->second).cwiseAbs().maxCoeff();
    RecordProperty("alpha_alpha_deviation", Scientific(alphaAlphaDeviation));
    RecordProperty("beta_alpha_deviation", Scientific(betaAlphaDeviation));
    RecordProperty("alpha_beta_deviation", Scientific(alphaBetaDeviation));
    RecordProperty("beta_beta_deviation", Scientific(betaBetaDeviation));
    EXPECT_LT(alphaAlphaDeviation, kFiniteDifferenceTolerance);
    EXPECT_LT(betaAlphaDeviation, kFiniteDifferenceTolerance);
    EXPECT_LT(alphaBetaDeviation, kFiniteDifferenceTolerance);
    EXPECT_LT(betaBetaDeviation, kFiniteDifferenceTolerance);

    // Both cross-spin blocks are nonzero on this spin-polarised reference:
    // the oracle actually exercises the terms a dropped cross-spin kernel
    // would omit.
    const double crossAlphaOnBeta = alphaResponse->second.cwiseAbs().maxCoeff();
    const double crossBetaOnAlpha = betaResponse->first.cwiseAbs().maxCoeff();
    RecordProperty("cross_alpha_on_beta", Scientific(crossAlphaOnBeta));
    RecordProperty("cross_beta_on_alpha", Scientific(crossBetaOnAlpha));
    EXPECT_GT(crossAlphaOnBeta, 1e-4);
    EXPECT_GT(crossBetaOnAlpha, 1e-4);
}

} // namespace
} // namespace qcx::grid
