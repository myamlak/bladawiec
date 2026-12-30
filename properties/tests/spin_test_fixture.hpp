#pragma once

// Shared fixtures for the spin-resolved Hessian, polarizability and stability
// tests: STO-3G molecules built from the basis corpus, dense AO integral
// operands, and converged UHF/UKS references through the seam SCF loop.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "qcx/scf/rohf.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "qcx/scf/uhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::testing {

using Tensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using Tensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;

inline qcx::Result<qcx::basisset::BasisSet> LoadSto3gBasis(
    const std::vector<std::string>& symbols) {
    if (symbols.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "the STO-3G loader needs an element"});
    }

    auto merged = qcx::basisset::ParseNwchemFile(std::string(QcxBasisDataDir) + "/sto-3g/" +
                                                 symbols.front() + ".nwchem");

    if (!merged.has_value())
    {
        return std::unexpected(merged.error());
    }

    for (std::size_t index = 1; index < symbols.size(); ++index)
    {
        auto element = qcx::basisset::ParseNwchemFile(std::string(QcxBasisDataDir) + "/sto-3g/" +
                                                      symbols[index] + ".nwchem");

        if (!element.has_value())
        {
            return std::unexpected(element.error());
        }

        auto mergeResult = merged->Merge(*element);

        if (!mergeResult.has_value())
        {
            return std::unexpected(mergeResult.error());
        }
    }

    return std::move(*merged);
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline qcx::Result<qcx::molecule::Molecule> BuildMolecule(
    const std::vector<std::pair<std::string, int>>& atoms,
    const std::vector<double>& coordinates,
    int charge,
    int multiplicity) {
    const std::size_t atomCount = atoms.size();
    auto tensor = Tensor2::Create({atomCount, std::size_t{3}});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t atom = 0; atom < atomCount; ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*tensor)(atom, axis) = coordinates[3 * atom + axis];
        }
    }

    tensor->MarkHostDirty();
    std::vector<qcx::molecule::Atom> entries;
    entries.reserve(atomCount);

    for (const auto& [symbol, atomicNumber] : atoms)
    {
        entries.push_back(qcx::molecule::Atom{symbol, atomicNumber, 0.0});
    }

    return qcx::molecule::Molecule::Create(
        std::move(entries), std::move(*tensor), charge, multiplicity);
}

inline qcx::Result<qcx::molecule::Molecule> DisplaceMolecule(
    const qcx::molecule::Molecule& molecule, std::size_t coordinate, double delta) {
    auto tensor = Tensor2::Create({molecule.AtomCount(), std::size_t{3}});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double value = positions(atom, axis);

            if (3 * atom + axis == coordinate)
            {
                value += delta;
            }

            (*tensor)(atom, axis) = value;
        }
    }

    tensor->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        molecule.Atoms(), std::move(*tensor), molecule.Charge(), molecule.Multiplicity());
}

struct DenseOperands {
    Eigen::MatrixXd overlap;
    Eigen::MatrixXd core;
    std::unique_ptr<Tensor4> eri;
};

inline qcx::Result<DenseOperands> MakeDenseOperands(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basis) {
    auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    return DenseOperands{ToMatrix(*overlap),
                         ToMatrix(*kinetic) + ToMatrix(*nuclear),
                         std::make_unique<Tensor4>(std::move(*eri))};
}

inline Eigen::MatrixXd CoulombMatrix(const Tensor4& eri, const Eigen::MatrixXd& density) {
    const Eigen::Index n = density.rows();
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index mu = 0; mu < n; ++mu)
    {
        for (Eigen::Index nu = 0; nu < n; ++nu)
        {
            double sum = 0.0;

            for (Eigen::Index lambda = 0; lambda < n; ++lambda)
            {
                for (Eigen::Index sigma = 0; sigma < n; ++sigma)
                {
                    sum += density(lambda, sigma) * eri(static_cast<std::size_t>(mu),
                                                        static_cast<std::size_t>(nu),
                                                        static_cast<std::size_t>(lambda),
                                                        static_cast<std::size_t>(sigma));
                }
            }

            result(mu, nu) = sum;
        }
    }

    return result;
}

inline Eigen::MatrixXd ExchangeMatrix(const Tensor4& eri, const Eigen::MatrixXd& density) {
    const Eigen::Index n = density.rows();
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index mu = 0; mu < n; ++mu)
    {
        for (Eigen::Index nu = 0; nu < n; ++nu)
        {
            double sum = 0.0;

            for (Eigen::Index lambda = 0; lambda < n; ++lambda)
            {
                for (Eigen::Index sigma = 0; sigma < n; ++sigma)
                {
                    sum += density(lambda, sigma) * eri(static_cast<std::size_t>(mu),
                                                        static_cast<std::size_t>(lambda),
                                                        static_cast<std::size_t>(sigma),
                                                        static_cast<std::size_t>(nu));
                }
            }

            result(mu, nu) = sum;
        }
    }

    return result;
}

inline qcx::Result<qcx::scf::ScfGradientReference> MakeRhfReference(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const std::optional<Eigen::MatrixXd>& corePerturbation = std::nullopt) {
    auto operands = MakeDenseOperands(molecule, basis);

    if (!operands.has_value())
    {
        return std::unexpected(operands.error());
    }

    // The finite-difference Hessian and polarizability tests differentiate
    // these references; this tight gate keeps the difference noise below the
    // tested bars (the closed-shell counterpart of the declared open-shell
    // spin-gradient fixture gate).
    qcx::scf::RhfOptions options;
    options.maxIterations = 400;
    options.energyTolerance = 1e-12;
    options.densityTolerance = 1e-11;
    Eigen::MatrixXd core = operands->core;

    if (corePerturbation.has_value())
    {
        core += *corePerturbation;
    }

    auto result = qcx::scf::RunRhfScf(molecule, operands->overlap, core, *operands->eri, options);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (!result->converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's RHF did not converge"});
    }

    const std::size_t occupied = static_cast<std::size_t>(molecule.ElectronCount()) / 2;
    return qcx::scf::ExtractGradientReference(*result, occupied);
}

// Spin-resolved self-consistent field for the fixture: a Pulay DIIS loop over
// the two spin Focks with a regularised error overlap, used for both the
// unrestricted Hartree-Fock and Kohn-Sham open-shell references (the seam
// loop's joint DIIS oscillates on the coarse open-shell PBE grid).
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline qcx::Result<qcx::scf::UhfResult> RunFixtureSpinScf(const qcx::molecule::Molecule& molecule,
                                                          const Eigen::MatrixXd& overlap,
                                                          const Eigen::MatrixXd& core,
                                                          const Tensor4& eri,
                                                          const qcx::grid::XcGridEngine* engine,
                                                          double exchangeFraction,
                                                          std::size_t numAlpha,
                                                          std::size_t numBeta) {
    const Eigen::Index n = overlap.rows();

    const auto diagonalize = [&overlap](const Eigen::MatrixXd& fock)
        -> qcx::Result<std::pair<Eigen::MatrixXd, Eigen::VectorXd>> {
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, overlap);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                              "the fixture's spin SCF eigenproblem failed"});
        }

        return std::make_pair(Eigen::MatrixXd(solver.eigenvectors()),
                              Eigen::VectorXd(solver.eigenvalues()));
    };
    const auto densityOf = [](const Eigen::MatrixXd& coefficients,
                              std::size_t occupied) -> Eigen::MatrixXd {
        const Eigen::MatrixXd block = coefficients.leftCols(static_cast<Eigen::Index>(occupied));
        return block * block.transpose();
    };

    struct SpinPoint {
        Eigen::MatrixXd fockAlpha;
        Eigen::MatrixXd fockBeta;
        double electronicEnergy = 0.0;
    };

    const auto build = [&](const Eigen::MatrixXd& alpha,
                           const Eigen::MatrixXd& beta) -> qcx::Result<SpinPoint> {
        const Eigen::MatrixXd total = alpha + beta;
        const Eigen::MatrixXd coulomb = CoulombMatrix(eri, total);
        Eigen::MatrixXd fockAlpha = core + coulomb;
        Eigen::MatrixXd fockBeta = fockAlpha;
        double exchangeEnergy = 0.0;

        if (exchangeFraction != 0.0)
        {
            const Eigen::MatrixXd exchangeAlpha = ExchangeMatrix(eri, alpha);
            const Eigen::MatrixXd exchangeBeta = ExchangeMatrix(eri, beta);
            fockAlpha -= exchangeFraction * exchangeAlpha;
            fockBeta -= exchangeFraction * exchangeBeta;
            exchangeEnergy = -exchangeFraction * (0.5 * alpha.cwiseProduct(exchangeAlpha).sum() +
                                                  0.5 * beta.cwiseProduct(exchangeBeta).sum());
        }

        double xcEnergy = 0.0;

        if (engine != nullptr)
        {
            auto evaluation = engine->Evaluate(alpha, beta);

            if (!evaluation.has_value())
            {
                return std::unexpected(evaluation.error());
            }

            fockAlpha += evaluation->potentialAlpha;
            fockBeta += evaluation->potentialBeta;
            xcEnergy = evaluation->energy;
        }

        const double electronic = total.cwiseProduct(core).sum() +
                                  0.5 * total.cwiseProduct(coulomb).sum() + xcEnergy +
                                  exchangeEnergy;
        return SpinPoint{std::move(fockAlpha), std::move(fockBeta), electronic};
    };

    const auto initial = diagonalize(core);

    if (!initial.has_value())
    {
        return std::unexpected(initial.error());
    }

    Eigen::MatrixXd coefficientsAlpha = initial->first;
    Eigen::MatrixXd coefficientsBeta = initial->first;
    Eigen::VectorXd energiesAlpha = initial->second;
    Eigen::VectorXd energiesBeta = initial->second;
    // An unpolarised start (both spins seeded with the same average-occupancy
    // density): for an open-shell reference a spin-polarised core start can
    // lock the per-spin DIIS into a degenerate-orbital oscillation (O2/STO-3G
    // never converges from it).
    const std::size_t initialOccupied = (numAlpha + numBeta) / 2;
    const Eigen::MatrixXd startDensity = densityOf(coefficientsAlpha, initialOccupied);
    Eigen::MatrixXd densityAlpha = startDensity;
    Eigen::MatrixXd densityBeta = startDensity;

    constexpr std::size_t kHistory = 8;
    constexpr std::size_t kMaxIterations = 500;
    std::vector<Eigen::MatrixXd> historyFockAlpha;
    std::vector<Eigen::MatrixXd> historyFockBeta;
    std::vector<Eigen::VectorXd> historyError;
    bool converged = false;
    int iterations = 0;

    for (std::size_t iteration = 0; iteration < kMaxIterations; ++iteration)
    {
        auto point = build(densityAlpha, densityBeta);

        if (!point.has_value())
        {
            return std::unexpected(point.error());
        }

        Eigen::MatrixXd fockAlpha = point->fockAlpha;
        Eigen::MatrixXd fockBeta = point->fockBeta;
        const auto errorOf = [&](const Eigen::MatrixXd& fock, const Eigen::MatrixXd& density) {
            const Eigen::MatrixXd commutator = fock * density * overlap - overlap * density * fock;
            Eigen::VectorXd flat(commutator.size());

            for (Eigen::Index row = 0; row < n; ++row)
            {
                for (Eigen::Index column = 0; column < n; ++column)
                {
                    flat(row * n + column) = commutator(row, column);
                }
            }

            return flat;
        };
        Eigen::VectorXd error(2 * n * n);
        error.head(n * n) = errorOf(fockAlpha, densityAlpha);
        error.tail(n * n) = errorOf(fockBeta, densityBeta);
        historyFockAlpha.push_back(fockAlpha);
        historyFockBeta.push_back(fockBeta);
        historyError.push_back(std::move(error));

        if (historyError.size() > kHistory)
        {
            historyFockAlpha.erase(historyFockAlpha.begin());
            historyFockBeta.erase(historyFockBeta.begin());
            historyError.erase(historyError.begin());
        }

        const std::size_t history = historyError.size();

        if (history >= 2)
        {
            Eigen::MatrixXd diis = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(history + 1),
                                                         static_cast<Eigen::Index>(history + 1));
            double largestDiagonal = 0.0;

            for (std::size_t row = 0; row < history; ++row)
            {
                for (std::size_t column = 0; column <= row; ++column)
                {
                    const double value = historyError[row].dot(historyError[column]);
                    diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) = value;
                    diis(static_cast<Eigen::Index>(column), static_cast<Eigen::Index>(row)) = value;
                }

                largestDiagonal =
                    std::max(largestDiagonal,
                             diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(row)));
            }

            const double regularization = 1e-12 * std::max(1.0, largestDiagonal);

            for (std::size_t row = 0; row < history; ++row)
            {
                diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(row)) +=
                    regularization;
                diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(history)) = 1.0;
                diis(static_cast<Eigen::Index>(history), static_cast<Eigen::Index>(row)) = 1.0;
            }

            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(history + 1));
            rhs(static_cast<Eigen::Index>(history)) = 1.0;
            Eigen::FullPivLU<Eigen::MatrixXd> lu(diis);
            const Eigen::VectorXd coefficients = lu.solve(rhs);
            const double largestCoefficient =
                coefficients.head(static_cast<Eigen::Index>(history)).cwiseAbs().maxCoeff();

            if (lu.isInvertible() && coefficients.allFinite() && largestCoefficient < 1e3)
            {
                fockAlpha.setZero();
                fockBeta.setZero();

                for (std::size_t entry = 0; entry < history; ++entry)
                {
                    const double coefficient = coefficients(static_cast<Eigen::Index>(entry));
                    fockAlpha += coefficient * historyFockAlpha[entry];
                    fockBeta += coefficient * historyFockBeta[entry];
                }
            } else
            {
                historyFockAlpha.clear();
                historyFockBeta.clear();
                historyError.clear();
            }
        }

        auto orbitalsAlpha = diagonalize(fockAlpha);

        if (!orbitalsAlpha.has_value())
        {
            return std::unexpected(orbitalsAlpha.error());
        }

        auto orbitalsBeta = diagonalize(fockBeta);

        if (!orbitalsBeta.has_value())
        {
            return std::unexpected(orbitalsBeta.error());
        }

        coefficientsAlpha = std::move(orbitalsAlpha->first);
        energiesAlpha = std::move(orbitalsAlpha->second);
        coefficientsBeta = std::move(orbitalsBeta->first);
        energiesBeta = std::move(orbitalsBeta->second);
        const Eigen::MatrixXd nextAlpha = densityOf(coefficientsAlpha, numAlpha);
        const Eigen::MatrixXd nextBeta = densityOf(coefficientsBeta, numBeta);
        const double change =
            ((nextAlpha - densityAlpha).norm() + (nextBeta - densityBeta).norm()) /
            static_cast<double>(n);
        densityAlpha = nextAlpha;
        densityBeta = nextBeta;
        iterations = static_cast<int>(iteration) + 1;

        if (change < 1e-13)
        {
            converged = true;
            break;
        }
    }

    if (!converged)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the fixture's spin SCF did not converge in " +
                                              std::to_string(kMaxIterations) + " iterations"});
    }

    auto finalPoint = build(densityAlpha, densityBeta);

    if (!finalPoint.has_value())
    {
        return std::unexpected(finalPoint.error());
    }

    qcx::scf::UhfResult result;
    result.converged = true;
    result.iterations = iterations;
    result.electronicEnergy = finalPoint->electronicEnergy;
    result.totalEnergy =
        finalPoint->electronicEnergy + qcx::molecule::NuclearRepulsionEnergy(molecule);
    result.densityAlpha = std::move(densityAlpha);
    result.densityBeta = std::move(densityBeta);
    result.coefficientsAlpha = std::move(coefficientsAlpha);
    result.coefficientsBeta = std::move(coefficientsBeta);
    result.orbitalEnergiesAlpha = std::move(energiesAlpha);
    result.orbitalEnergiesBeta = std::move(energiesBeta);
    return result;
}

inline qcx::Result<qcx::scf::SpinGradientReference> MakeSpinReference(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const std::optional<std::string>& functional = std::nullopt,
    const std::optional<Eigen::MatrixXd>& corePerturbation = std::nullopt,
    const qcx::grid::XcGridSettings& grid = qcx::grid::XcGridSettings{}) {
    auto operands = MakeDenseOperands(molecule, basis);

    if (!operands.has_value())
    {
        return std::unexpected(operands.error());
    }

    std::optional<qcx::grid::XcGridEngine> engine;
    double exchangeFraction = 1.0;

    if (functional.has_value())
    {
        auto created = qcx::grid::XcGridEngine::Create(molecule, basis, *functional, grid);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        engine.emplace(std::move(*created));
        exchangeFraction = engine->ExchangeFraction();
    }

    Eigen::MatrixXd core = operands->core;

    if (corePerturbation.has_value())
    {
        core += *corePerturbation;
    }

    const Tensor4& eri = *operands->eri;
    const qcx::grid::XcGridEngine* xc = engine.has_value() ? &*engine : nullptr;

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());
    const std::size_t unpaired = static_cast<std::size_t>(molecule.Multiplicity() - 1);
    const std::size_t numAlpha = (electrons + unpaired) / 2;
    const std::size_t numBeta = (electrons - unpaired) / 2;

    if (!functional.has_value())
    {
        // The production UHF loop has the two-phase/joint DIIS and level-shift
        // controls the fixture loop lacks; seed it with an unpolarised density
        // (the open-shell O2 reference converges from an unpolarised start,
        // and the polarised core start stalls in a degenerate-orbital
        // oscillation). The tolerances match the fixture loop's own tight
        // rung so the returned reference is stationary for the gradient gate.
        qcx::scf::UhfOptions options;
        options.maxIterations = 400;
        options.energyTolerance = 1e-12;
        options.densityTolerance = 1e-11;
        auto guess = qcx::scf::BuildGwhGuess(
            operands->overlap, core, static_cast<int>(numAlpha), static_cast<int>(numBeta));

        if (guess.has_value())
        {
            const Eigen::MatrixXd unpolarized = 0.5 * (guess->first + guess->second);
            options.initialDensityAlpha = unpolarized;
            options.initialDensityBeta = unpolarized;
        }

        for (const bool useDiis : {true, false})
        {
            options.useDiis = useDiis;
            auto result = qcx::scf::RunUhfScf(molecule, operands->overlap, core, eri, options);

            if (result.has_value() && result->converged)
            {
                return qcx::scf::ExtractSpinGradientReference(
                    *result, qcx::scf::SpinReferenceKind::kUnrestricted, numAlpha, numBeta);
            }
        }
    }

    auto result = RunFixtureSpinScf(
        molecule, operands->overlap, core, eri, xc, exchangeFraction, numAlpha, numBeta);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    return qcx::scf::ExtractSpinGradientReference(
        *result, qcx::scf::SpinReferenceKind::kUnrestricted, numAlpha, numBeta);
}

/// A restricted open-shell reference, Hartree-Fock or Kohn-Sham, converged
/// with the module's own loop on dense operands.
inline qcx::Result<qcx::scf::SpinGradientReference> MakeRestrictedOpenShellReference(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const std::optional<std::string>& functional = std::nullopt,
    const qcx::grid::XcGridSettings& grid = qcx::grid::XcGridSettings{}) {
    auto operands = MakeDenseOperands(molecule, basis);

    if (!operands.has_value())
    {
        return std::unexpected(operands.error());
    }

    std::optional<qcx::grid::XcGridEngine> engine;
    double fraction = 1.0;

    if (functional.has_value())
    {
        auto created = qcx::grid::XcGridEngine::Create(molecule, basis, *functional, grid);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        engine.emplace(std::move(*created));
        fraction = engine->ExchangeFraction();
    }

    const DenseOperands& ops = *operands;
    const qcx::scf::UhfFockBuilderFn focks = [&](const Eigen::MatrixXd& alpha,
                                                 const Eigen::MatrixXd& beta)
        -> qcx::Result<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> {
        const Eigen::MatrixXd common = ops.core + CoulombMatrix(*ops.eri, alpha + beta);
        Eigen::MatrixXd fockAlpha = common - fraction * ExchangeMatrix(*ops.eri, alpha);
        Eigen::MatrixXd fockBeta = common - fraction * ExchangeMatrix(*ops.eri, beta);

        if (engine.has_value())
        {
            auto evaluation = engine->Evaluate(alpha, beta);

            if (!evaluation.has_value())
            {
                return std::unexpected(evaluation.error());
            }

            fockAlpha += evaluation->potentialAlpha;
            fockBeta += evaluation->potentialBeta;
        }

        return std::pair{std::move(fockAlpha), std::move(fockBeta)};
    };
    const qcx::scf::CoulombFn coulomb =
        [&](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
        return CoulombMatrix(*ops.eri, density);
    };
    const qcx::scf::UhfEnergyContributionFn contribution =
        [&](const Eigen::MatrixXd& alpha, const Eigen::MatrixXd& beta) -> qcx::Result<double> {
        double energy = -0.5 * fraction *
                        (alpha.cwiseProduct(ExchangeMatrix(*ops.eri, alpha)).sum() +
                         beta.cwiseProduct(ExchangeMatrix(*ops.eri, beta)).sum());

        if (engine.has_value())
        {
            auto evaluation = engine->Evaluate(alpha, beta);

            if (!evaluation.has_value())
            {
                return std::unexpected(evaluation.error());
            }

            energy += evaluation->energy;
        }

        return energy;
    };
    const auto electrons = static_cast<std::size_t>(molecule.ElectronCount());
    const auto unpaired = static_cast<std::size_t>(molecule.Multiplicity() - 1);
    // The finite-difference spin-flip and excited-gradient tests differentiate
    // these references; this declared tight gate keeps the difference noise
    // below the tested bars (the ROHF counterpart of the fixture gates above).
    qcx::scf::RohfOptions options;
    options.maxIterations = 400;
    options.energyTolerance = 1e-12;
    options.densityTolerance = 1e-11;
    options.useLevelShift = true;
    options.levelShiftOpen = 0.3;
    options.levelShiftVirtual = 0.6;
    auto result = qcx::scf::RunRohfScf(
        molecule, ops.overlap, ops.core, options, focks, coulomb, contribution);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    return qcx::scf::ExtractSpinGradientReference(*result,
                                                  qcx::scf::SpinReferenceKind::kRestrictedOpenShell,
                                                  (electrons + unpaired) / 2,
                                                  (electrons - unpaired) / 2);
}

inline qcx::Result<qcx::scf::ScfGradientReference> MakeClosedShellKsReference(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const std::string& functional,
    const qcx::grid::XcGridSettings& grid,
    const std::optional<Eigen::MatrixXd>& corePerturbation = std::nullopt,
    double screeningTolerance = 0.0) {
    auto operands = MakeDenseOperands(molecule, basis);

    if (!operands.has_value())
    {
        return std::unexpected(operands.error());
    }

    Eigen::MatrixXd core = operands->core;

    if (corePerturbation.has_value())
    {
        core += *corePerturbation;
    }

    auto engine =
        qcx::grid::XcGridEngine::Create(molecule,
                                        basis,
                                        functional,
                                        grid,
                                        {},
                                        excgrid::ConsumerSupport{/*rangeSeparatedExchange=*/true});

    if (!engine.has_value())
    {
        return std::unexpected(engine.error());
    }

    const double fraction = engine->ExchangeFraction();
    const excgrid::ExactExchange exchangeParts = engine->Functional().ExactExchangeParts();
    const bool rangeSeparated = exchangeParts.longRange != 0.0;
    const std::size_t numOccupied = static_cast<std::size_t>(molecule.ElectronCount()) / 2;
    const std::size_t n = static_cast<std::size_t>(operands->overlap.rows());
    const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri = *operands->eri;

    // The finite-difference Hessian and polarizability tests differentiate
    // these references; this tight gate keeps the difference noise below the
    // tested bars (the closed-shell counterpart of the declared open-shell
    // spin-gradient fixture gate).
    qcx::scf::RhfOptions rhfOptions;
    rhfOptions.maxIterations = 400;
    rhfOptions.energyTolerance = 1e-12;
    rhfOptions.densityTolerance = 1e-11;
    auto rhf = qcx::scf::RunRhfScf(molecule, operands->overlap, core, eri, rhfOptions);

    if (!rhf.has_value())
    {
        return std::unexpected(rhf.error());
    }

    if (!rhf->converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's RHF did not converge"});
    }

    auto initial = qcx::scf::ExtractGradientReference(*rhf, numOccupied);

    if (!initial.has_value())
    {
        return std::unexpected(initial.error());
    }

    Eigen::MatrixXd density = initial->density;

    std::optional<Tensor4> kernelEri;

    if (rangeSeparated)
    {
        std::vector<qcx::integrals::KernelTerm> terms;

        if (exchangeParts.fullRange != 0.0)
        {
            terms.push_back(qcx::integrals::KernelTerm{
                qcx::integrals::KernelKind::kCoulomb, exchangeParts.fullRange, 0.0});
        }

        terms.push_back(qcx::integrals::KernelTerm{
            qcx::integrals::KernelKind::kErf, exchangeParts.longRange, exchangeParts.omega});
        auto kernel = qcx::integrals::TwoElectronKernel::Create(std::move(terms));

        if (!kernel.has_value())
        {
            return std::unexpected(kernel.error());
        }

        qcx::integrals::EriDenseOptions denseOptions;
        denseOptions.accuracy = qcx::integrals::AccuracyPreset::kTight;
        denseOptions.screen = true;
        denseOptions.kernel = std::move(*kernel);
        auto built = qcx::integrals::BuildEriTensorGeneral(molecule, basis, denseOptions);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        kernelEri.emplace(std::move(*built));
    }

    const auto twoElectronFock = [&](const Eigen::MatrixXd& currentDensity) -> Eigen::MatrixXd {
        Eigen::MatrixXd result =
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

        for (Eigen::Index mu = 0; mu < static_cast<Eigen::Index>(n); ++mu)
        {
            for (Eigen::Index nu = 0; nu < static_cast<Eigen::Index>(n); ++nu)
            {
                double value = 0.0;

                for (Eigen::Index lambda = 0; lambda < static_cast<Eigen::Index>(n); ++lambda)
                {
                    for (Eigen::Index sigma = 0; sigma < static_cast<Eigen::Index>(n); ++sigma)
                    {
                        const double exchangeElement =
                            rangeSeparated ? (*kernelEri)(static_cast<std::size_t>(mu),
                                                          static_cast<std::size_t>(lambda),
                                                          static_cast<std::size_t>(nu),
                                                          static_cast<std::size_t>(sigma))
                                           : fraction * eri(static_cast<std::size_t>(mu),
                                                            static_cast<std::size_t>(lambda),
                                                            static_cast<std::size_t>(nu),
                                                            static_cast<std::size_t>(sigma));
                        value +=
                            currentDensity(lambda, sigma) * (eri(static_cast<std::size_t>(mu),
                                                                 static_cast<std::size_t>(nu),
                                                                 static_cast<std::size_t>(lambda),
                                                                 static_cast<std::size_t>(sigma)) -
                                                             0.5 * exchangeElement);
                    }
                }

                result(mu, nu) = value;
            }
        }

        return result;
    };

    Eigen::MatrixXd coefficients =
        Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    Eigen::VectorXd energies = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
    int iterations = 0;
    bool converged = false;
    // The differentiated references use the tight gate. A screened grid
    // evaluation selects its point set from the current density, so the
    // screening tolerance puts a noise floor under the commutator; the
    // range-separated excited-state fixtures built on it keep the looser gate.
    const bool screened = screeningTolerance > 0.0;
    const double changeGate = screened ? 1e-9 : 1e-11;
    const double commutatorGate = screened ? 1e-7 : 1e-9;
    constexpr std::size_t kHistory = 8;
    std::vector<Eigen::MatrixXd> historyFock;
    std::vector<Eigen::VectorXd> historyError;

    for (int iteration = 0; iteration < 400; ++iteration)
    {
        auto xc = screeningTolerance > 0.0
                      ? engine->EvaluateClosedShellScreened(density, screeningTolerance)
                      : engine->EvaluateClosedShell(density);

        if (!xc.has_value())
        {
            return std::unexpected(xc.error());
        }

        const Eigen::MatrixXd potential = 0.5 * (xc->potentialAlpha + xc->potentialBeta);
        Eigen::MatrixXd fock = core + twoElectronFock(density) + potential;
        const Eigen::MatrixXd commutator =
            fock * density * operands->overlap - operands->overlap * density * fock;
        Eigen::VectorXd error(commutator.size());

        for (Eigen::Index row = 0; row < static_cast<Eigen::Index>(n); ++row)
        {
            for (Eigen::Index column = 0; column < static_cast<Eigen::Index>(n); ++column)
            {
                error(row * static_cast<Eigen::Index>(n) + column) = commutator(row, column);
            }
        }

        historyFock.push_back(fock);
        historyError.push_back(std::move(error));

        if (historyFock.size() > kHistory)
        {
            historyFock.erase(historyFock.begin());
            historyError.erase(historyError.begin());
        }

        const std::size_t history = historyError.size();

        if (history >= 2)
        {
            Eigen::MatrixXd diis = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(history + 1),
                                                         static_cast<Eigen::Index>(history + 1));
            double largestDiagonal = 0.0;

            for (std::size_t row = 0; row < history; ++row)
            {
                for (std::size_t column = 0; column <= row; ++column)
                {
                    const double value = historyError[row].dot(historyError[column]);
                    diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) = value;
                    diis(static_cast<Eigen::Index>(column), static_cast<Eigen::Index>(row)) = value;
                }

                largestDiagonal =
                    std::max(largestDiagonal,
                             diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(row)));
            }

            const double regularization = 1e-12 * std::max(1.0, largestDiagonal);

            for (std::size_t row = 0; row < history; ++row)
            {
                diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(row)) +=
                    regularization;
                diis(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(history)) = 1.0;
                diis(static_cast<Eigen::Index>(history), static_cast<Eigen::Index>(row)) = 1.0;
            }

            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(history + 1));
            rhs(static_cast<Eigen::Index>(history)) = 1.0;
            Eigen::FullPivLU<Eigen::MatrixXd> lu(diis);
            const Eigen::VectorXd weights = lu.solve(rhs);
            const double largestWeight =
                weights.head(static_cast<Eigen::Index>(history)).cwiseAbs().maxCoeff();

            if (lu.isInvertible() && weights.allFinite() && largestWeight < 1e3)
            {
                fock.setZero();

                for (std::size_t entry = 0; entry < history; ++entry)
                {
                    fock += weights(static_cast<Eigen::Index>(entry)) * historyFock[entry];
                }
            } else
            {
                historyFock.clear();
                historyError.clear();
            }
        }

        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, operands->overlap);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's KS eigenproblem failed"});
        }

        coefficients = solver.eigenvectors();
        energies = solver.eigenvalues();
        const Eigen::MatrixXd occupiedBlock =
            coefficients.leftCols(static_cast<Eigen::Index>(numOccupied));
        const Eigen::MatrixXd next = 2.0 * occupiedBlock * occupiedBlock.transpose();
        const double change = (next - density).cwiseAbs().maxCoeff();
        density = next;
        iterations = iteration + 1;

        if (change < changeGate && commutator.cwiseAbs().maxCoeff() < commutatorGate)
        {
            converged = true;
            break;
        }
    }

    if (!converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's KS SCF did not converge"});
    }

    auto finalXc = screeningTolerance > 0.0
                       ? engine->EvaluateClosedShellScreened(density, screeningTolerance)
                       : engine->EvaluateClosedShell(density);

    if (!finalXc.has_value())
    {
        return std::unexpected(finalXc.error());
    }

    const Eigen::MatrixXd finalTwoElectron = twoElectronFock(density);
    const double electronic = (density.cwiseProduct(core)).sum() +
                              0.5 * (density.cwiseProduct(finalTwoElectron)).sum() +
                              finalXc->energy;
    qcx::scf::ScfGradientReference reference;
    reference.numBasisFunctions = n;
    reference.numOccupied = numOccupied;
    reference.numVirtual = n - numOccupied;
    reference.totalEnergy = electronic + qcx::molecule::NuclearRepulsionEnergy(molecule);
    reference.electronicEnergy = electronic;
    reference.iterations = iterations;
    reference.coefficients = std::move(coefficients);
    reference.orbitalEnergies = std::move(energies);
    reference.density = std::move(density);
    return reference;
}

inline qcx::grid::XcGridSettings TestGridSettings() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 20;
    settings.angularPoints = 50;
    settings.blockTarget = 256;
    return settings;
}

} // namespace qcx::testing
