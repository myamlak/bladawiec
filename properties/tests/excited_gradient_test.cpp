// The excited-state gradient (excited_gradient.hpp): PySCF 2.15.1 analytic
// gradients at 1e-6 Hartree/Bohr, five-point differences of this library's own
// energies at 1e-7, the relaxed dipole against a finite field, state matching,
// the refusals, and controls that show each check would see a missing term.

#include "qcx/integrals/two_electron.hpp"
#include "qcx/properties/excited_gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "spin_test_fixture.hpp"

#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <vector>

namespace qcx::properties {
namespace {

using response::ExcitationMethod;
using response::SpinCoupling;

struct PyscfRow {
    double energy;
    std::array<double, 9> gradient;
};

constexpr PyscfRow kWaterTdaSinglet = {5.6484319462968e-01,
                                       {-3.0956983088528e-03,
                                        -2.5834070151738e-02,
                                        -5.3269763206247e-01,
                                        -2.7183891212217e-03,
                                        -2.2612729048503e-01,
                                        2.4755654806323e-01,
                                        5.8140874300745e-03,
                                        2.5196136063677e-01,
                                        2.8514108399924e-01}};
constexpr PyscfRow kWaterTdaTriplet = {4.9807085079812e-01,
                                       {-7.9304772190876e-04,
                                        3.4637716032667e-02,
                                        -2.8152583945677e-01,
                                        -5.4343343448625e-03,
                                        -3.5274502352696e-01,
                                        1.4571690048766e-01,
                                        6.2273820667713e-03,
                                        3.1810730749429e-01,
                                        1.3580893896912e-01}};
constexpr PyscfRow kWaterRpaSinglet = {5.6431747677227e-01,
                                       {-3.0917272550917e-03,
                                        -2.5505730891959e-02,
                                        -5.3305226817965e-01,
                                        -2.7253369936994e-03,
                                        -2.2660913327075e-01,
                                        2.4785133347912e-01,
                                        5.8170642487911e-03,
                                        2.5211486416271e-01,
                                        2.8520093470052e-01}};
constexpr PyscfRow kWaterRpaTriplet = {4.8040022053131e-01,
                                       {-8.8199354836807e-04,
                                        4.3027827866545e-02,
                                        -3.2894196624244e-01,
                                        -5.7116522408872e-03,
                                        -3.7607669378758e-01,
                                        1.7189687196040e-01,
                                        6.5936457892553e-03,
                                        3.3304886592103e-01,
                                        1.5704509428203e-01}};
constexpr PyscfRow kAmidogenTda = {3.7382119818705e-01,
                                   {3.4686589013390e-03,
                                    -1.6308623667281e-02,
                                    -2.7392900417221e-01,
                                    -2.0311905597896e-03,
                                    -3.1040238367742e-02,
                                    1.3037156960161e-01,
                                    -1.4374683415494e-03,
                                    4.7348862035024e-02,
                                    1.4355743457059e-01}};
constexpr PyscfRow kAmidogenRpa = {3.7344308907053e-01,
                                   {3.4713057880925e-03,
                                    -1.6279715873103e-02,
                                    -2.7410743470848e-01,
                                    -2.0334470198653e-03,
                                    -3.1135044340684e-02,
                                    1.3047176087429e-01,
                                    -1.4378587682271e-03,
                                    4.7414760213786e-02,
                                    1.4363567383419e-01}};

constexpr std::size_t kRoot = 1;

struct Case {
    const char* name;
    bool openShell;
    SpinCoupling coupling;
    ExcitationMethod method;
    const PyscfRow* pyscf;
};

const std::array<Case, 6> kCases = {{
    {"water singlet TDA", false, SpinCoupling::kSinglet, ExcitationMethod::kTda, &kWaterTdaSinglet},
    {"water triplet TDA", false, SpinCoupling::kTriplet, ExcitationMethod::kTda, &kWaterTdaTriplet},
    {"water singlet RPA", false, SpinCoupling::kSinglet, ExcitationMethod::kRpa, &kWaterRpaSinglet},
    {"water triplet RPA", false, SpinCoupling::kTriplet, ExcitationMethod::kRpa, &kWaterRpaTriplet},
    {"NH2 TDA", true, SpinCoupling::kUnrestricted, ExcitationMethod::kTda, &kAmidogenTda},
    {"NH2 RPA", true, SpinCoupling::kUnrestricted, ExcitationMethod::kRpa, &kAmidogenRpa},
}};

constexpr std::array<double, 9> kWaterAtoms = {
    0.0, 0.0, 0.12, 0.02, 1.45, -0.95, -0.03, -1.40, -1.0};
constexpr std::array<double, 9> kAmidogenAtoms = {
    0.0, 0.0, 0.14, 0.03, 1.52, -1.0, 0.0, -1.50, -0.97};

qcx::molecule::Molecule MoleculeOf(bool openShell) {
    const std::array<double, 9>& atoms = openShell ? kAmidogenAtoms : kWaterAtoms;
    const std::vector<double> coordinates(atoms.begin(), atoms.end());

    if (openShell)
    {
        return *qcx::testing::BuildMolecule({{"N", 7}, {"H", 1}, {"H", 1}}, coordinates, 0, 2);
    }

    return *qcx::testing::BuildMolecule({{"O", 8}, {"H", 1}, {"H", 1}}, coordinates, 0, 1);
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

qcx::Result<qcx::basisset::BasisSet> BasisOf(bool openShell) {
    return qcx::testing::LoadSto3gBasis({openShell ? "N" : "O", "H"});
}

ExcitedStatesOptions SpectrumOptions(ExcitationMethod method) {
    ExcitedStatesOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.method = method;
    options.roots = 4;
    options.residualTolerance = 1e-9;
    options.energyTolerance = 1e-10;
    options.transitionProperties = false;
    return options;
}

ExcitedGradientOptions GradientOptions() {
    ExcitedGradientOptions options;
    options.ground.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.ground.eri.screen = false;
    options.ground.useDensityScreening = false;
    options.zVectorTolerance = 1e-10;
    return options;
}

struct Solution {
    qcx::scf::SpinGradientReference reference;
    ExcitedStatesResult spectrum;
};

qcx::Result<Solution> Solve(const qcx::molecule::Molecule& molecule,
                            const qcx::basisset::BasisSet& basis,
                            const Case& which,
                            const std::optional<Eigen::MatrixXd>& perturbation = std::nullopt) {
    Solution solution;

    if (which.openShell)
    {
        auto reference =
            qcx::testing::MakeSpinReference(molecule, basis, std::nullopt, perturbation);

        if (!reference.has_value())
        {
            return std::unexpected(reference.error());
        }

        solution.reference = std::move(*reference);
    } else
    {
        auto reference = qcx::testing::MakeRhfReference(molecule, basis, perturbation);

        if (!reference.has_value())
        {
            return std::unexpected(reference.error());
        }

        solution.reference = qcx::scf::ToSpinGradientReference(*reference);
    }

    if (perturbation.has_value())
    {
        return solution;
    }

    auto spectrum = ComputeExcitedStates(
        molecule, basis, solution.reference, which.coupling, SpectrumOptions(which.method));

    if (!spectrum.has_value())
    {
        return std::unexpected(spectrum.error());
    }

    solution.spectrum = std::move(*spectrum);
    return solution;
}

TEST(ExcitedGradientTest, TheGradientsMatchPyscf) {
    for (const Case& which : kCases)
    {
        SCOPED_TRACE(which.name);
        const auto molecule = MoleculeOf(which.openShell);
        const auto basis = BasisOf(which.openShell);
        ASSERT_TRUE(basis.has_value());
        const auto solution = Solve(molecule, *basis, which);
        ASSERT_TRUE(solution.has_value()) << solution.error().message;
        const auto gradient = ComputeExcitedStateGradient(
            molecule, *basis, solution->reference, solution->spectrum, kRoot, GradientOptions());
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
        EXPECT_NEAR(gradient->excitationEnergy, which.pyscf->energy, 1e-7);
        EXPECT_NEAR(gradient->reconstructedEnergy, gradient->excitationEnergy, 1e-9);
        EXPECT_LT(gradient->lagrangianAsymmetry, 1e-7);

        for (std::size_t coordinate = 0; coordinate < 9; ++coordinate)
        {
            const auto index = static_cast<Eigen::Index>(
                3 * RowOfAtom(molecule, which.openShell, coordinate / 3) + coordinate % 3);
            EXPECT_NEAR(gradient->gradient(index), which.pyscf->gradient[coordinate], 1e-6)
                << "coordinate " << coordinate;
        }

        // No force on the molecule as a whole, and a difference density that
        // holds no electrons.
        for (Eigen::Index axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(gradient->gradient(axis) + gradient->gradient(axis + 3) +
                            gradient->gradient(axis + 6),
                        0.0,
                        1e-8);
        }

        const auto overlap = qcx::testing::MakeDenseOperands(molecule, *basis)->overlap;
        EXPECT_NEAR(gradient->relaxedDifferenceAlpha.cwiseProduct(overlap).sum(), 0.0, 1e-9);
        EXPECT_NEAR(gradient->relaxedDifferenceBeta.cwiseProduct(overlap).sum(), 0.0, 1e-9);
        EXPECT_NEAR(gradient->unrelaxedDifferenceAlpha.cwiseProduct(overlap).sum(), 0.0, 1e-9);
    }
}

TEST(ExcitedGradientTest, TheGradientsAreTheFivePointDifferencesOfTheEnergies) {
    constexpr double kStep = 4e-3;
    constexpr std::size_t kCoordinate = 4; // A hydrogen along the bond's main axis.
    constexpr std::array<double, 4> kOffsets = {-2.0, -1.0, 1.0, 2.0};
    constexpr std::array<double, 4> kWeights = {1.0 / 12.0, -8.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0};

    for (const Case& which : kCases)
    {
        SCOPED_TRACE(which.name);
        const auto molecule = MoleculeOf(which.openShell);
        const auto basis = BasisOf(which.openShell);
        ASSERT_TRUE(basis.has_value());
        const auto center = Solve(molecule, *basis, which);
        ASSERT_TRUE(center.has_value()) << center.error().message;
        const auto gradient = ComputeExcitedStateGradient(
            molecule, *basis, center->reference, center->spectrum, kRoot, GradientOptions());
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
        double difference = 0.0;

        for (std::size_t point = 0; point < kOffsets.size(); ++point)
        {
            const auto moved =
                qcx::testing::DisplaceMolecule(molecule, kCoordinate, kStep * kOffsets[point]);
            ASSERT_TRUE(moved.has_value());
            const auto solution = Solve(*moved, *basis, which);
            ASSERT_TRUE(solution.has_value()) << solution.error().message;
            const auto match =
                MatchExcitedState(*basis,
                                  {&molecule, &center->reference, &center->spectrum},
                                  kRoot,
                                  {&*moved, &solution->reference, &solution->spectrum});
            ASSERT_TRUE(match.has_value()) << match.error().message;
            EXPECT_GT(match->overlap, 0.99);
            difference +=
                kWeights[point] / kStep *
                (solution->reference.totalEnergy + solution->spectrum.states[match->root].energy);
        }

        EXPECT_NEAR(gradient->gradient(kCoordinate), difference, 1e-7);

        // Controls: the same comparison without one term fails by far more
        // than the bar. The overlap term is dropped here, the X - Y pairs
        // below; the orbital response is dropped in the dipole test.
        const double withoutOverlap =
            gradient->gradient(kCoordinate) - gradient->terms.energyWeighted(kCoordinate);
        EXPECT_GT(std::abs(withoutOverlap - difference), 1e-3);
    }
}

// The transition densities C_occ (X +- Y) C_vir^T of a closed-shell singlet
// per spin, before any symmetrisation.
std::array<Eigen::MatrixXd, 2> SingletTransitionDensities(const Solution& solution) {
    const auto& state = solution.spectrum.states[kRoot];
    const auto occupied = static_cast<Eigen::Index>(solution.reference.numAlpha);
    const Eigen::Index virtuals = solution.reference.coefficientsAlpha.cols() - occupied;
    Eigen::MatrixXd plus(occupied, virtuals);
    Eigen::MatrixXd minus(occupied, virtuals);

    for (Eigen::Index i = 0; i < occupied; ++i)
    {
        for (Eigen::Index a = 0; a < virtuals; ++a)
        {
            const auto entry = static_cast<std::size_t>(i * virtuals + a);
            const double y = state.y.empty() ? 0.0 : state.y[entry];
            plus(i, a) = (state.x[entry] + y) / std::sqrt(2.0);
            minus(i, a) = (state.x[entry] - y) / std::sqrt(2.0);
        }
    }

    const auto left = solution.reference.coefficientsAlpha.leftCols(occupied);
    const auto right = solution.reference.coefficientsAlpha.rightCols(virtuals).transpose();
    return {left * plus * right, left * minus * right};
}

TEST(ExcitedGradientTest, TheExchangeWalkNeedsBothSymmetryPartsOfATransitionDensity) {
    const auto molecule = MoleculeOf(false);
    const auto basis = BasisOf(false);
    ASSERT_TRUE(basis.has_value());
    const auto solution = Solve(molecule, *basis, kCases[2]);
    ASSERT_TRUE(solution.has_value()) << solution.error().message;
    const auto operands = qcx::testing::MakeDenseOperands(molecule, *basis);
    ASSERT_TRUE(operands.has_value());
    const Eigen::MatrixXd full = SingletTransitionDensities(*solution)[1];
    const Eigen::MatrixXd symmetric = 0.5 * (full + full.transpose());
    const Eigen::MatrixXd antisymmetric = 0.5 * (full - full.transpose());
    const Eigen::Index n = full.rows();
    std::vector<double> screen;

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index column = 0; column < n; ++column)
        {
            screen.push_back(solution->reference.coefficientsAlpha(row, column));
        }
    }

    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.useDensityScreening = false;
    const auto walk = [&](const std::vector<const Eigen::MatrixXd*>& densities) {
        std::vector<qcx::integrals::TwoElectronDensityPair> pairs;

        for (const Eigen::MatrixXd* density : densities)
        {
            pairs.push_back({density, nullptr, 0.0, 2.0});
        }

        return qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
            molecule, *basis, pairs, screen, static_cast<std::size_t>(n), options);
    };
    // sum (ml|ns) P_mn P_ls, the definition, from the dense tensor.
    const double exact =
        full.cwiseProduct(qcx::testing::ExchangeMatrix(*operands->eri, full.transpose())).sum();
    const double exactAlternative = [&] {
        double sum = 0.0;

        for (std::size_t m = 0; m < static_cast<std::size_t>(n); ++m)
        {
            for (std::size_t v = 0; v < static_cast<std::size_t>(n); ++v)
            {
                for (std::size_t l = 0; l < static_cast<std::size_t>(n); ++l)
                {
                    for (std::size_t s = 0; s < static_cast<std::size_t>(n); ++s)
                    {
                        sum += (*operands->eri)(m, l, v, s) *
                               full(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(v)) *
                               full(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(s));
                    }
                }
            }
        }

        return sum;
    }();
    const auto both = walk({&symmetric, &antisymmetric});
    const auto symmetricOnly = walk({&symmetric});
    ASSERT_TRUE(both.has_value() && symmetricOnly.has_value());
    EXPECT_NEAR(both->exchangeEnergy, exactAlternative, 1e-10);
    // Controls: the symmetrised density alone, and the transposed one in one
    // of the two places, are different numbers.
    EXPECT_GT(std::abs(symmetricOnly->exchangeEnergy - exactAlternative), 1e-2);
    EXPECT_GT(std::abs(exact - exactAlternative), 1e-2);

    // The skeleton is the derivative of that energy at fixed densities.
    constexpr double kStep = 4e-3;
    constexpr std::size_t kCoordinate = 4;
    double difference = 0.0;
    const std::array<double, 4> offsets = {-2.0, -1.0, 1.0, 2.0};
    const std::array<double, 4> weights = {1.0 / 12.0, -8.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0};

    for (std::size_t point = 0; point < 4; ++point)
    {
        const auto moved =
            qcx::testing::DisplaceMolecule(molecule, kCoordinate, kStep * offsets[point]);
        ASSERT_TRUE(moved.has_value());
        const std::vector<qcx::integrals::TwoElectronDensityPair> pairs = {
            {&symmetric, nullptr, 0.0, 2.0}, {&antisymmetric, nullptr, 0.0, 2.0}};
        const auto value = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
            *moved, *basis, pairs, screen, static_cast<std::size_t>(n), options);
        ASSERT_TRUE(value.has_value());
        difference += weights[point] / kStep * value->exchangeEnergy;
    }

    EXPECT_NEAR(both->exchangeSkeleton(kCoordinate), difference, 1e-8);
    EXPECT_GT(std::abs(symmetricOnly->exchangeSkeleton(kCoordinate) - difference), 1e-4);
}

// The excitation energy from dense A + B and A - B matrices with an arbitrary
// core Hamiltonian: the independent route the finite-field test differentiates.
double DenseExcitationEnergy(const qcx::testing::DenseOperands& operands,
                             const Eigen::MatrixXd& core,
                             const qcx::scf::SpinGradientReference& reference,
                             SpinCoupling coupling,
                             ExcitationMethod method) {
    const Eigen::MatrixXd coulomb =
        qcx::testing::CoulombMatrix(*operands.eri, reference.TotalDensity());

    struct Spin {
        Eigen::MatrixXd occupied;
        Eigen::MatrixXd virtuals;
        Eigen::MatrixXd fock;
    };

    std::vector<Spin> spins;
    const bool unrestricted = coupling == SpinCoupling::kUnrestricted;

    for (const bool alpha : {true, false})
    {
        if (!alpha && !unrestricted)
        {
            break;
        }

        const Eigen::MatrixXd& c = alpha ? reference.coefficientsAlpha : reference.coefficientsBeta;
        const auto count =
            static_cast<Eigen::Index>(alpha ? reference.numAlpha : reference.numBeta);
        const Eigen::MatrixXd& density = alpha ? reference.densityAlpha : reference.densityBeta;
        spins.push_back({c.leftCols(count),
                         c.rightCols(c.cols() - count),
                         core + coulomb - qcx::testing::ExchangeMatrix(*operands.eri, density)});
    }

    std::vector<std::array<Eigen::Index, 3>> labels;

    for (std::size_t spin = 0; spin < spins.size(); ++spin)
    {
        for (Eigen::Index i = 0; i < spins[spin].occupied.cols(); ++i)
        {
            for (Eigen::Index a = 0; a < spins[spin].virtuals.cols(); ++a)
            {
                labels.push_back({static_cast<Eigen::Index>(spin), i, a});
            }
        }
    }

    const auto dimension = static_cast<Eigen::Index>(labels.size());
    const double coulombWeight =
        unrestricted ? 1.0 : (coupling == SpinCoupling::kSinglet ? 2.0 : 0.0);
    Eigen::MatrixXd plus(dimension, dimension);
    Eigen::MatrixXd minus(dimension, dimension);

    for (Eigen::Index column = 0; column < dimension; ++column)
    {
        const auto& [sj, j, b] = labels[static_cast<std::size_t>(column)];
        const Spin& ket = spins[static_cast<std::size_t>(sj)];
        const Eigen::MatrixXd density = ket.occupied.col(j) * ket.virtuals.col(b).transpose();
        const Eigen::MatrixXd symmetric = 0.5 * (density + density.transpose());
        const Eigen::MatrixXd j2 = qcx::testing::CoulombMatrix(*operands.eri, symmetric);
        // sum (ml|sn) P_ls: the exchange of the transposed density.
        const Eigen::MatrixXd kA = qcx::testing::ExchangeMatrix(*operands.eri, density);
        const Eigen::MatrixXd kB = qcx::testing::ExchangeMatrix(*operands.eri, density.transpose());

        for (Eigen::Index row = 0; row < dimension; ++row)
        {
            const auto& [si, i, a] = labels[static_cast<std::size_t>(row)];
            const Spin& bra = spins[static_cast<std::size_t>(si)];
            const auto block = [&](const Eigen::MatrixXd& matrix) {
                return bra.occupied.col(i).dot(matrix * bra.virtuals.col(a));
            };
            double one = 0.0;

            if (si == sj)
            {
                one += i == j ? bra.virtuals.col(a).dot(bra.fock * bra.virtuals.col(b)) : 0.0;
                one -= a == b ? bra.occupied.col(i).dot(bra.fock * bra.occupied.col(j)) : 0.0;
            }

            const double exchangeA = si == sj ? block(kA) : 0.0;
            const double exchangeB = si == sj ? block(kB) : 0.0;
            const double aElement = one + coulombWeight * block(j2) - exchangeA;
            const double bElement = coulombWeight * block(j2) - exchangeB;
            plus(row, column) = aElement + bElement;
            minus(row, column) = aElement - bElement;
        }
    }

    if (method == ExcitationMethod::kTda)
    {
        const Eigen::MatrixXd tamm = 0.5 * (plus + minus);
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(tamm);
        return solver.eigenvalues()(static_cast<Eigen::Index>(kRoot));
    }

    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> metric(minus);
    const Eigen::MatrixXd root = metric.operatorSqrt();
    const Eigen::MatrixXd squared = root * plus * root;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(squared);
    return std::sqrt(solver.eigenvalues()(static_cast<Eigen::Index>(kRoot)));
}

TEST(ExcitedGradientTest, TheRelaxedDipoleIsTheFieldDerivativeOfTheEnergy) {
    constexpr double kField = 1e-3;
    constexpr std::array<double, 4> kOffsets = {-2.0, -1.0, 1.0, 2.0};
    constexpr std::array<double, 4> kWeights = {1.0 / 12.0, -8.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0};

    for (const Case& which : {kCases[0], kCases[3], kCases[5]})
    {
        SCOPED_TRACE(which.name);
        const auto molecule = MoleculeOf(which.openShell);
        const auto basis = BasisOf(which.openShell);
        ASSERT_TRUE(basis.has_value());
        const auto center = Solve(molecule, *basis, which);
        ASSERT_TRUE(center.has_value()) << center.error().message;
        const auto gradient = ComputeExcitedStateGradient(
            molecule, *basis, center->reference, center->spectrum, kRoot, GradientOptions());
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
        const auto dipoles = qcx::integrals::BuildDipoleMatrix(molecule, *basis);
        const auto operands = qcx::testing::MakeDenseOperands(molecule, *basis);
        ASSERT_TRUE(dipoles.has_value() && operands.has_value());
        const Eigen::MatrixXd z = qcx::testing::ToMatrix((*dipoles)[2]);
        double excitation = 0.0;

        for (std::size_t point = 0; point < 4; ++point)
        {
            // The spectrum entry rebuilds the field-free core, so the
            // perturbed excitation energy comes from the dense matrices.
            const Eigen::MatrixXd field = kField * kOffsets[point] * z;
            const auto perturbed = Solve(molecule, *basis, which, field);
            ASSERT_TRUE(perturbed.has_value()) << perturbed.error().message;
            const double energy = DenseExcitationEnergy(*operands,
                                                        operands->core + field,
                                                        perturbed->reference,
                                                        which.coupling,
                                                        which.method);
            excitation += kWeights[point] / kField * energy;
        }

        // E(F) carries + F z for the electrons, so the electronic dipole is
        // minus the derivative.
        const double relaxed = gradient->relaxedDipole(2) - gradient->groundDipole(2);
        const double unrelaxed = gradient->unrelaxedDipole(2) - gradient->groundDipole(2);
        EXPECT_NEAR(relaxed, -excitation, 1e-6);
        // Control: without the Z-vector the dipole is another number.
        EXPECT_GT(std::abs(unrelaxed + excitation), 1e-3);
    }
}

TEST(ExcitedGradientTest, UnservedAndInconsistentRequestsAreRefused) {
    const auto molecule = MoleculeOf(false);
    const auto basis = BasisOf(false);
    ASSERT_TRUE(basis.has_value());
    const auto solution = Solve(molecule, *basis, kCases[2]);
    ASSERT_TRUE(solution.has_value()) << solution.error().message;
    const auto run = [&](const qcx::molecule::Molecule& where,
                         const qcx::scf::SpinGradientReference& reference,
                         const ExcitedStatesResult& spectrum,
                         std::size_t root,
                         const ExcitedGradientOptions& options) {
        return ComputeExcitedStateGradient(where, *basis, reference, spectrum, root, options);
    };

    const auto moved = qcx::testing::DisplaceMolecule(molecule, 0, 1e-6);
    ASSERT_TRUE(moved.has_value());
    const auto elsewhere =
        run(*moved, solution->reference, solution->spectrum, kRoot, GradientOptions());
    ASSERT_FALSE(elsewhere.has_value());
    EXPECT_EQ(elsewhere.error().id, refusal::kExcitedGradientReferenceMismatch.id);

    ExcitedStatesResult degenerate = solution->spectrum;
    degenerate.states[kRoot + 1].energy = degenerate.states[kRoot].energy + 1e-7;
    const auto pair = run(molecule, solution->reference, degenerate, kRoot, GradientOptions());
    ASSERT_FALSE(pair.has_value());
    EXPECT_EQ(pair.error().id, refusal::kExcitedGradientDegenerateRoot.id);

    ExcitedGradientOptions functional = GradientOptions();
    functional.ground.xc = TotalGradientXcOptions{"cam_b3lyp", {}, 0.0, {}};
    const auto kohnSham = run(molecule, solution->reference, solution->spectrum, kRoot, functional);
    ASSERT_FALSE(kohnSham.has_value());
    EXPECT_EQ(kohnSham.error().id, refusal::kExcitedGradientFunctionalUnserved.id);

    qcx::scf::SpinGradientReference embedded = solution->reference;
    embedded.oneBodyTermDigest = 7;
    const auto terms = run(molecule, embedded, solution->spectrum, kRoot, GradientOptions());
    ASSERT_FALSE(terms.has_value());
    EXPECT_EQ(terms.error().id, refusal::kExcitedGradientOneBodyTerms.id);

    EXPECT_FALSE(
        run(molecule, solution->reference, solution->spectrum, 99, GradientOptions()).has_value());

    // Dropping Y from an RPA state leaves amplitudes that do not give the
    // state's energy, and the walks notice.
    ExcitedStatesResult withoutY = solution->spectrum;
    withoutY.states[kRoot].y.clear();
    ExcitedGradientOptions strict = GradientOptions();
    const auto dropped = run(molecule, solution->reference, withoutY, kRoot, strict);
    ASSERT_FALSE(dropped.has_value());
    EXPECT_NE(dropped.error().message.find("against the state's"), std::string::npos);

    // Nothing in a spectrum continues a state of another symmetry when the
    // minimum is above one.
    const auto match = MatchExcitedState(*basis,
                                         {&molecule, &solution->reference, &solution->spectrum},
                                         kRoot,
                                         {&molecule, &solution->reference, &solution->spectrum},
                                         1.5);
    ASSERT_FALSE(match.has_value());
    EXPECT_EQ(match.error().id, refusal::kExcitedStateMatchAmbiguous.id);
}

} // namespace
} // namespace qcx::properties
