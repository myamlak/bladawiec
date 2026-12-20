// The certified relaxation-error bound, the one-shot Bunch-Kaufman curvature
// certificate and the certified mixed-precision energy evaluation.
//
// The gate cases follow the published prototype: a reduced-precision
// closed-shell RHF lane rounds the orthonormal-basis integrals, the density
// and the lane's Fock output to 18 mantissa bits; the certificate
// re-orthonormalises the resulting orbitals into P~ and bounds
// E(P~) - E(P#); the observed relaxation is E(P~) - E(P*) of the converged
// double-precision run.

#include "bunch_kaufman.hpp"
#include "curvature_certificate.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fp32_fock_lane.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/scf/mixed_energy.hpp"
#include "qcx/scf/refusals.hpp"
#include "qcx/scf/relaxation_bound.hpp"
#include "qcx/scf/rhf.hpp"
#include "scf_common.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using CpuTensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;

struct AtomPlacement {
    const char* symbol;
    int atomicNumber;
    double x;
    double y;
    double z;
};

qcx::Result<qcx::molecule::Molecule> MakeMolecule(std::initializer_list<AtomPlacement> placements) {
    std::vector<qcx::molecule::Atom> atoms;
    auto coordinates = CpuTensor2::Create({placements.size(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    std::size_t row = 0;

    for (const AtomPlacement& placement : placements)
    {
        atoms.push_back(qcx::molecule::Atom{placement.symbol, placement.atomicNumber, 0.0});
        (*coordinates)(row, 0) = placement.x * qcx::molecule::kAngstromToBohr;
        (*coordinates)(row, 1) = placement.y * qcx::molecule::kAngstromToBohr;
        (*coordinates)(row, 2) = placement.z * qcx::molecule::kAngstromToBohr;
        ++row;
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(std::move(atoms), std::move(*coordinates), 0, 1);
}

qcx::Result<qcx::basisset::BasisSet> MakeCorpusBasis(const std::string& directory) {
    return qcx::basisset::ParseNwchemDirectory(std::string(QcxBasisDataDir) + "/" + directory);
}

qcx::Result<CpuTensor2> BuildCoreHamiltonian(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet) {
    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclear.has_value())
    {
        return std::unexpected(nuclear.error());
    }

    const std::size_t n = kinetic->Shape()[0];

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*kinetic)(i, j) += (*nuclear)(i, j);
        }
    }

    kinetic->MarkHostDirty();
    return std::move(*kinetic);
}

Eigen::VectorXd Vectorise(const Eigen::MatrixXd& matrix) {
    const Eigen::Index n = matrix.rows();
    Eigen::VectorXd vector(n * n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            vector(i * n + j) = matrix(i, j);
        }
    }

    return vector;
}

Eigen::MatrixXd Unvectorise(const Eigen::VectorXd& vector, Eigen::Index n) {
    Eigen::MatrixXd matrix(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            matrix(i, j) = vector(i * n + j);
        }
    }

    return matrix;
}

double RoundToBits(double value, int bits) {
    if (value == 0.0)
    {
        return value;
    }

    int exponent = 0;
    const double mantissa = std::frexp(value, &exponent);
    const double scale = std::ldexp(1.0, bits);
    return std::ldexp(std::nearbyint(mantissa * scale) / scale, exponent);
}

Eigen::MatrixXd RoundMatrix(const Eigen::MatrixXd& matrix, int bits) {
    Eigen::MatrixXd rounded(matrix.rows(), matrix.cols());

    for (Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < matrix.cols(); ++j)
        {
            rounded(i, j) = RoundToBits(matrix(i, j), bits);
        }
    }

    return rounded;
}

qcx::Result<CpuTensor4> RoundTensor(const CpuTensor4& tensor, int bits) {
    const std::size_t n = tensor.Shape()[0];
    auto rounded = CpuTensor4::Create({n, n, n, n});

    if (!rounded.has_value())
    {
        return std::unexpected(rounded.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t l = 0; l < n; ++l)
                {
                    (*rounded)(i, j, k, l) = RoundToBits(tensor(i, j, k, l), bits);
                }
            }
        }
    }

    rounded->MarkHostDirty();
    return std::move(*rounded);
}

qcx::Result<CpuTensor4> TransformEri(const CpuTensor4& eri, const Eigen::MatrixXd& transform) {
    const std::size_t n = static_cast<std::size_t>(transform.rows());
    auto first = CpuTensor4::Create({n, n, n, n});

    if (!first.has_value())
    {
        return std::unexpected(first.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t p = 0; p < n; ++p)
                    {
                        sum +=
                            transform(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(i)) *
                            eri(p, q, r, s);
                    }

                    (*first)(i, q, r, s) = sum;
                }
            }
        }
    }

    auto second = CpuTensor4::Create({n, n, n, n});

    if (!second.has_value())
    {
        return std::unexpected(second.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t q = 0; q < n; ++q)
                    {
                        sum +=
                            transform(static_cast<Eigen::Index>(q), static_cast<Eigen::Index>(j)) *
                            (*first)(i, q, r, s);
                    }

                    (*second)(i, j, r, s) = sum;
                }
            }
        }
    }

    auto third = CpuTensor4::Create({n, n, n, n});

    if (!third.has_value())
    {
        return std::unexpected(third.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t r = 0; r < n; ++r)
                    {
                        sum +=
                            transform(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(k)) *
                            (*second)(i, j, r, s);
                    }

                    (*third)(i, j, k, s) = sum;
                }
            }
        }
    }

    auto result = CpuTensor4::Create({n, n, n, n});

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t l = 0; l < n; ++l)
                {
                    double sum = 0.0;

                    for (std::size_t s = 0; s < n; ++s)
                    {
                        sum +=
                            transform(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(l)) *
                            (*third)(i, j, k, s);
                    }

                    (*result)(i, j, k, l) = sum;
                }
            }
        }
    }

    result->MarkHostDirty();
    return std::move(*result);
}

// The reduced-precision RHF lane of the prototype: the orthonormal-basis
// integrals and the lane's Fock output are rounded to `bits` mantissa bits,
// the density is rounded before the contraction, and the loop accelerates
// with an eight-step DIIS. Returns the occupied orbitals in the orthonormal
// basis.
Eigen::MatrixXd RunReducedRhf(const Eigen::MatrixXd& hOrth,
                              const CpuTensor4& eriOrth,
                              std::size_t occupiedCount,
                              int bits,
                              double tolerance) {
    const std::size_t n = static_cast<std::size_t>(hOrth.rows());
    const auto eriBits = RoundTensor(eriOrth, bits);
    const auto super = qcx::scf::internal::BuildJkSupermatrices(*eriBits, n);
    const auto mapFock = [&](const Eigen::MatrixXd& density) {
        const Eigen::MatrixXd roundedDensity = RoundMatrix(density, bits);
        const Eigen::VectorXd vector = Vectorise(roundedDensity);
        const Eigen::VectorXd image = 2.0 * (super.coulomb * vector) - (super.exchange * vector);
        return RoundMatrix(Unvectorise(image, static_cast<Eigen::Index>(n)), bits);
    };
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> initial(hOrth);
    const Eigen::MatrixXd initialCoefficients = initial.eigenvectors();
    const Eigen::MatrixXd occupiedGuess =
        initialCoefficients.leftCols(static_cast<Eigen::Index>(occupiedCount));
    Eigen::MatrixXd density = occupiedGuess * occupiedGuess.transpose();
    std::vector<Eigen::MatrixXd> focks;
    std::vector<Eigen::MatrixXd> errors;
    Eigen::MatrixXd coefficients = initialCoefficients;

    for (int iteration = 0; iteration < 300; ++iteration)
    {
        Eigen::MatrixXd fock = hOrth + mapFock(density);
        focks.push_back(fock);
        errors.push_back(fock * density - density * fock);

        if (focks.size() > 8)
        {
            focks.erase(focks.begin());
            errors.erase(errors.begin());
        }

        if (focks.size() > 1)
        {
            const auto m = static_cast<Eigen::Index>(focks.size());
            Eigen::MatrixXd system = Eigen::MatrixXd::Zero(m + 1, m + 1);
            Eigen::VectorXd rightHandSide = Eigen::VectorXd::Zero(m + 1);

            for (Eigen::Index i = 0; i < m; ++i)
            {
                for (Eigen::Index j = 0; j < m; ++j)
                {
                    system(i, j) = errors[static_cast<std::size_t>(i)]
                                       .cwiseProduct(errors[static_cast<std::size_t>(j)])
                                       .sum();
                }

                system(i, m) = -1.0;
                system(m, i) = -1.0;
            }

            rightHandSide(m) = -1.0;
            const Eigen::PartialPivLU<Eigen::MatrixXd> solver(system);
            const Eigen::VectorXd weights = solver.solve(rightHandSide);

            if (weights.allFinite())
            {
                Eigen::MatrixXd extrapolated = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n),
                                                                     static_cast<Eigen::Index>(n));

                for (Eigen::Index i = 0; i < m; ++i)
                {
                    extrapolated += weights(i) * focks[static_cast<std::size_t>(i)];
                }

                fock = extrapolated;
            }
        }

        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock);
        coefficients = solver.eigenvectors();
        const Eigen::MatrixXd occupied =
            coefficients.leftCols(static_cast<Eigen::Index>(occupiedCount));
        const Eigen::MatrixXd nextDensity = occupied * occupied.transpose();

        if ((nextDensity - density).norm() < tolerance)
        {
            break;
        }

        density = nextDensity;
    }

    return coefficients.leftCols(static_cast<Eigen::Index>(occupiedCount));
}

// The pieces of one molecule the certificate tests share.
struct MolecularInput {
    Eigen::MatrixXd overlap;
    Eigen::MatrixXd coreHamiltonian;
    CpuTensor4 eri;
    Eigen::MatrixXd inverseSquareRoot;
    Eigen::MatrixXd squareRoot;
};

qcx::Result<MolecularInput> BuildMolecularInput(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet) {
    auto overlapTensor = qcx::integrals::BuildOverlapMatrix(molecule, basisSet);

    if (!overlapTensor.has_value())
    {
        return std::unexpected(overlapTensor.error());
    }

    auto coreTensor = BuildCoreHamiltonian(molecule, basisSet);

    if (!coreTensor.has_value())
    {
        return std::unexpected(coreTensor.error());
    }

    qcx::integrals::EriDenseOptions denseOptions;
    denseOptions.screen = false;
    auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basisSet, denseOptions);

    if (!eri.has_value())
    {
        return std::unexpected(eri.error());
    }

    MolecularInput input{qcx::testing::ToMatrix(*overlapTensor),
                         qcx::testing::ToMatrix(*coreTensor),
                         std::move(*eri),
                         Eigen::MatrixXd{},
                         Eigen::MatrixXd{}};
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(input.overlap);
    const Eigen::VectorXd eigenvalues = solver.eigenvalues();
    const Eigen::MatrixXd vectors = solver.eigenvectors();
    input.inverseSquareRoot =
        vectors * eigenvalues.cwiseInverse().cwiseSqrt().asDiagonal() * vectors.transpose();
    input.squareRoot = vectors * eigenvalues.cwiseSqrt().asDiagonal() * vectors.transpose();
    return input;
}

struct System {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    MolecularInput input;
};

qcx::Result<System> MakeSystem(qcx::Result<qcx::molecule::Molecule> moleculeResult,
                               const std::string& basisDirectory) {
    if (!moleculeResult.has_value())
    {
        return std::unexpected(moleculeResult.error());
    }

    auto basis = MakeCorpusBasis(basisDirectory);

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    auto input = BuildMolecularInput(*moleculeResult, *basis);

    if (!input.has_value())
    {
        return std::unexpected(input.error());
    }

    return System{std::move(*moleculeResult), std::move(*basis), std::move(*input)};
}

std::size_t OccupiedCount(const qcx::molecule::Molecule& molecule) {
    return static_cast<std::size_t>(molecule.ElectronCount() / 2);
}

// The converged double-precision RHF result and its occupied orbitals.
qcx::Result<qcx::scf::HfResult> RunFp64Reference(const System& system) {
    // The tight rung of the convergence ladder keeps the reference energy
    // well inside the observed relaxation the bound is checked against.
    qcx::scf::RhfOptions options;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    return qcx::scf::RunRhfScf(system.molecule,
                               system.input.overlap,
                               system.input.coreHamiltonian,
                               system.input.eri,
                               options);
}

struct ReducedCertificate {
    qcx::scf::RelaxationBound bound;
    double minimumEnergy = 0.0;
    double observedRelaxation = 0.0;
};

qcx::Result<ReducedCertificate> CertifyReduced(const System& system,
                                               int bits,
                                               const qcx::scf::RelaxationBoundOptions& options) {
    const Eigen::MatrixXd hOrth = system.input.inverseSquareRoot * system.input.coreHamiltonian *
                                  system.input.inverseSquareRoot;
    auto eriOrth = TransformEri(system.input.eri, system.input.inverseSquareRoot);

    if (!eriOrth.has_value())
    {
        return std::unexpected(eriOrth.error());
    }

    const std::size_t occupiedCount = OccupiedCount(system.molecule);
    const Eigen::MatrixXd occupiedOrth = RunReducedRhf(hOrth, *eriOrth, occupiedCount, bits, 1e-6);
    const Eigen::MatrixXd occupiedAo = system.input.inverseSquareRoot * occupiedOrth;
    auto bound = qcx::scf::CertifyRelaxationBound(system.molecule,
                                                  system.basis,
                                                  system.input.overlap,
                                                  system.input.coreHamiltonian,
                                                  occupiedAo,
                                                  options);

    if (!bound.has_value())
    {
        return std::unexpected(bound.error());
    }

    auto reference = RunFp64Reference(system);

    if (!reference.has_value())
    {
        return std::unexpected(reference.error());
    }

    ReducedCertificate result;
    result.bound = *bound;
    result.minimumEnergy = reference->totalEnergy;
    result.observedRelaxation = bound->totalEnergy - reference->totalEnergy;
    return result;
}

// The STO-3G gate-set geometries of the published prototype, in Angstrom.
qcx::Result<qcx::molecule::Molecule> MakeWater() {
    return MakeMolecule({{"O", 8, 0.0, 0.0, 0.1173},
                         {"H", 1, 0.0, 0.7572, -0.4692},
                         {"H", 1, 0.0, -0.7572, -0.4692}});
}

qcx::Result<qcx::molecule::Molecule> MakeAmmonia() {
    return MakeMolecule({{"N", 7, 0.0, 0.0, 0.1162},
                         {"H", 1, 0.0, 0.9377, -0.2711},
                         {"H", 1, 0.8121, -0.4689, -0.2711},
                         {"H", 1, -0.8121, -0.4689, -0.2711}});
}

qcx::Result<qcx::molecule::Molecule> MakeMethane() {
    return MakeMolecule({{"C", 6, 0.0, 0.0, 0.0},
                         {"H", 1, 0.6276, 0.6276, 0.6276},
                         {"H", 1, -0.6276, -0.6276, 0.6276},
                         {"H", 1, -0.6276, 0.6276, -0.6276},
                         {"H", 1, 0.6276, -0.6276, -0.6276}});
}

qcx::Result<qcx::molecule::Molecule> MakeHydrogenFluoride() {
    return MakeMolecule({{"F", 9, 0.0, 0.0, 0.0}, {"H", 1, 0.0, 0.0, 0.917}});
}

qcx::Result<qcx::molecule::Molecule> MakeCarbonMonoxide() {
    return MakeMolecule({{"C", 6, 0.0, 0.0, 0.0}, {"O", 8, 0.0, 0.0, 1.128}});
}

qcx::Result<qcx::molecule::Molecule> MakeEthylene() {
    return MakeMolecule({{"C", 6, 0.0, 0.0, 0.667},
                         {"C", 6, 0.0, 0.0, -0.667},
                         {"H", 1, 0.0, 0.923, 1.237},
                         {"H", 1, 0.0, -0.923, 1.237},
                         {"H", 1, 0.0, 0.923, -1.237},
                         {"H", 1, 0.0, -0.923, -1.237}});
}

qcx::Result<qcx::molecule::Molecule> MakeFormaldehyde() {
    return MakeMolecule({{"C", 6, 0.0, 0.0, 0.0},
                         {"O", 8, 0.0, 0.0, 1.205},
                         {"H", 1, 0.0, 0.943, -0.587},
                         {"H", 1, 0.0, -0.943, -0.587}});
}

qcx::Result<qcx::molecule::Molecule> MakeNitrogen() {
    return MakeMolecule({{"N", 7, 0.0, 0.0, 0.0}, {"N", 7, 0.0, 0.0, 1.098}});
}

qcx::Result<qcx::molecule::Molecule> MakeStretchedNitrogen() {
    return MakeMolecule({{"N", 7, 0.0, 0.0, 0.0}, {"N", 7, 0.0, 0.0, 1.6}});
}

TEST(BunchKaufmanTest, TwoByTwoPivotIsFoundAndCounted) {
    Eigen::MatrixXd matrix(2, 2);
    matrix << 0.0, 1.0, 1.0, 0.0;
    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
    EXPECT_EQ(factorisation.blockSize[0], 2);
    EXPECT_EQ(factorisation.negativeCount, 1U);
    EXPECT_EQ(factorisation.zeroCount, 0U);
    EXPECT_NEAR(factorisation.offDiagonal[0], 1.0, 1e-15);
    EXPECT_LE(factorisation.residualFrobenius, factorisation.residualBound);
    EXPECT_LT(factorisation.residualBound, 1e-14);
}

TEST(BunchKaufmanTest, InertiaMatchesTheEigenvalueSigns) {
    for (int n = 1; n <= 8; ++n)
    {
        for (int seed = 1; seed <= 6; ++seed)
        {
            const Eigen::MatrixXd basisMatrix =
                Eigen::MatrixXd::Random(n, n) + Eigen::MatrixXd::Identity(n, n);
            const Eigen::HouseholderQR<Eigen::MatrixXd> qr(basisMatrix);
            const Eigen::MatrixXd orthogonal = qr.householderQ();
            Eigen::VectorXd eigenvalues(n);

            for (int i = 0; i < n; ++i)
            {
                const double sign = ((i + seed) % 3 == 0) ? -1.0 : 1.0;
                eigenvalues(i) =
                    sign * (0.2 + 0.1 * static_cast<double>(i) + static_cast<double>(seed));
            }

            const Eigen::MatrixXd matrix =
                orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
            const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
            std::size_t expectedNegative = 0;

            for (int i = 0; i < n; ++i)
            {
                if (eigenvalues(i) < 0.0)
                {
                    ++expectedNegative;
                }
            }

            EXPECT_EQ(factorisation.negativeCount, expectedNegative)
                << "n=" << n << " seed=" << seed;
            EXPECT_EQ(factorisation.zeroCount, 0U);
            EXPECT_LE(factorisation.residualFrobenius, factorisation.residualBound);
            EXPECT_LT(factorisation.residualBound, 1e-12 * matrix.norm());
        }
    }
}

TEST(BunchKaufmanTest, SingularZeroMatrixIsAllZeroPivots) {
    const Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(4, 4);
    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
    EXPECT_EQ(factorisation.negativeCount, 0U);
    EXPECT_EQ(factorisation.zeroCount, 4U);
    EXPECT_LT(factorisation.residualBound, 1e-30);
}

TEST(BunchKaufmanTest, ShiftedFactorisationCertifiesTheLowerBound) {
    constexpr Eigen::Index kDim = 30;
    const Eigen::MatrixXd basisMatrix =
        Eigen::MatrixXd::Random(kDim, kDim) + Eigen::MatrixXd::Identity(kDim, kDim);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(basisMatrix);
    const Eigen::MatrixXd orthogonal = qr.householderQ();
    Eigen::VectorXd eigenvalues(kDim);

    for (Eigen::Index i = 0; i < kDim; ++i)
    {
        eigenvalues(i) = 0.5 + 0.3 * static_cast<double>(i);
    }

    eigenvalues(0) = 0.75;
    const Eigen::MatrixXd matrix = orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
    const double smallest = eigenvalues.minCoeff();
    const double shift = smallest - 1e-3;
    const Eigen::MatrixXd shifted = matrix - shift * Eigen::MatrixXd::Identity(kDim, kDim);
    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(shifted);
    EXPECT_EQ(factorisation.negativeCount, 0U);
    EXPECT_LE(shift - factorisation.residualBound, smallest);
    EXPECT_GE(shift - factorisation.residualBound, smallest - 1e-2);
    EXPECT_LT(factorisation.residualBound, 1e-10);

    const Eigen::MatrixXd above =
        matrix - (smallest + 1e-3) * Eigen::MatrixXd::Identity(kDim, kDim);
    const auto aboveFactorisation = qcx::scf::internal::FactoriseBunchKaufman(above);
    EXPECT_EQ(aboveFactorisation.negativeCount, 1U);
}

TEST(BunchKaufmanTest, ZeroDiagonalMatrixUsesTwoByTwoPivotsAndCertifiesTheResidual) {
    constexpr Eigen::Index kDim = 7;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDim, kDim);

    for (Eigen::Index i = 0; i < kDim; ++i)
    {
        for (Eigen::Index j = i + 1; j < kDim; ++j)
        {
            const double value = 0.3 + 0.2 * static_cast<double>((i + j) % 4);
            matrix(i, j) = value;
            matrix(j, i) = value;
        }
    }

    const auto factorisation = qcx::scf::internal::FactoriseBunchKaufman(matrix);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
    std::size_t expectedNegative = 0;
    bool hasTwoByTwo = false;

    for (Eigen::Index i = 0; i < kDim; ++i)
    {
        if (solver.eigenvalues()(i) < 0.0)
        {
            ++expectedNegative;
        }
    }

    Eigen::MatrixXd lower = factorisation.lower;
    Eigen::MatrixXd diagonal = Eigen::MatrixXd::Zero(kDim, kDim);
    Eigen::MatrixXd permuted(kDim, kDim);

    for (std::size_t i = 0; i < static_cast<std::size_t>(kDim);)
    {
        const auto ei = static_cast<Eigen::Index>(i);

        if (factorisation.blockSize[i] == 1)
        {
            diagonal(ei, ei) = factorisation.diagonal[i];
            ++i;
        } else
        {
            const auto ej = static_cast<Eigen::Index>(i + 1);
            diagonal(ei, ei) = factorisation.diagonal[i];
            diagonal(ej, ej) = factorisation.diagonal[i + 1];
            diagonal(ei, ej) = factorisation.offDiagonal[i];
            diagonal(ej, ei) = factorisation.offDiagonal[i];
            hasTwoByTwo = true;
            i += 2;
        }
    }

    for (std::size_t i = 0; i < static_cast<std::size_t>(kDim); ++i)
    {
        for (std::size_t j = 0; j < static_cast<std::size_t>(kDim); ++j)
        {
            permuted(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                matrix(static_cast<Eigen::Index>(factorisation.permuted[i]),
                       static_cast<Eigen::Index>(factorisation.permuted[j]));
        }
    }

    const Eigen::MatrixXd residual = permuted - lower * diagonal * lower.transpose();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> residualSolver(residual.transpose() *
                                                                        residual);
    const double spectralNorm = std::sqrt(std::max(0.0, residualSolver.eigenvalues().maxCoeff()));
    EXPECT_TRUE(hasTwoByTwo);
    EXPECT_EQ(factorisation.negativeCount, expectedNegative);
    EXPECT_NEAR(residual.norm(), factorisation.residualFrobenius, 1e-12 * matrix.norm());
    EXPECT_LE(spectralNorm, factorisation.residualBound);
    EXPECT_LT(factorisation.residualBound, 1e-12 * matrix.norm());
}

TEST(MixedEnergyTest, ZeroTargetReproducesTheDoublePrecisionEnergy) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ASSERT_TRUE(reference->converged);
    const double oneElectron = reference->density.cwiseProduct(system->input.coreHamiltonian).sum();
    const double referenceTwoElectron = reference->electronicEnergy - oneElectron;
    qcx::scf::MixedEnergyOptions options;
    options.target = 0.0;
    options.maxFp64Fraction = 1.0;
    const auto mixed =
        qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, reference->density, options);
    ASSERT_TRUE(mixed.has_value()) << mixed.error().message;
    EXPECT_EQ(mixed->tailQuartets, 0U);
    EXPECT_GT(mixed->fp64Quartets, 0U);
    EXPECT_DOUBLE_EQ(mixed->fp64Fraction, 1.0);
    EXPECT_DOUBLE_EQ(mixed->tailBound, 0.0);
    EXPECT_NEAR(mixed->energy, referenceTwoElectron, 1e-10);
    EXPECT_GE(mixed->errorBound, mixed->summationBound);
    EXPECT_GT(mixed->summationBound, 0.0);
}

TEST(MixedEnergyTest, CertifiedTailMeetsTheTargetAndBoundsTheError) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const double oneElectron = reference->density.cwiseProduct(system->input.coreHamiltonian).sum();
    const double referenceTwoElectron = reference->electronicEnergy - oneElectron;

    // The certified lane's own per-quartet bounds: the full tail bound and a
    // target that keeps a non-empty prefix inside the cap.
    qcx::scf::MixedEnergyOptions fullOptions;
    fullOptions.target = 1e9;
    fullOptions.maxFp64Fraction = 1.0;
    const auto full = qcx::scf::EvaluateMixedEnergy(
        system->molecule, system->basis, reference->density, fullOptions);
    ASSERT_TRUE(full.has_value()) << full.error().message;
    EXPECT_FALSE(full->relativeModel);
    EXPECT_EQ(full->fp64Quartets, 0U);
    EXPECT_GT(full->tailQuartets, 0U);
    EXPECT_GT(full->tailBound, 0.0);
    EXPECT_LE(std::abs(full->energy - referenceTwoElectron), full->errorBound + 1e-12);

    qcx::scf::MixedEnergyOptions partialOptions;
    partialOptions.target = 0.5 * full->tailBound;
    const auto partial = qcx::scf::EvaluateMixedEnergy(
        system->molecule, system->basis, reference->density, partialOptions);
    ASSERT_TRUE(partial.has_value()) << partial.error().message;
    EXPECT_FALSE(partial->relativeModel);
    EXPECT_LE(partial->fp64Fraction, partialOptions.maxFp64Fraction);
    EXPECT_GT(partial->fp64Fraction, 0.0);
    EXPECT_GT(partial->tailQuartets, 0U);
    EXPECT_LE(partial->tailBound, partialOptions.target);
    EXPECT_LE(std::abs(partial->energy - referenceTwoElectron), partial->errorBound + 1e-12);

    // The rounding-exact relative model at the fp32 unit roundoff reaches the
    // default 1e-6 Eh target inside the 50 per cent cap.
    qcx::scf::MixedEnergyOptions relativeOptions;
    relativeOptions.target = 1e-6;
    relativeOptions.relativeBound = std::ldexp(1.0, -24);
    const auto relative = qcx::scf::EvaluateMixedEnergy(
        system->molecule, system->basis, reference->density, relativeOptions);
    ASSERT_TRUE(relative.has_value()) << relative.error().message;
    EXPECT_TRUE(relative->relativeModel);
    EXPECT_DOUBLE_EQ(relative->relativeBound, std::ldexp(1.0, -24));
    EXPECT_LE(relative->fp64Fraction, relativeOptions.maxFp64Fraction);
    EXPECT_GT(relative->fp64Fraction, 0.0);
    EXPECT_GT(relative->tailQuartets, 0U);
    EXPECT_LE(relative->tailBound, relativeOptions.target);
    EXPECT_LE(std::abs(relative->energy - referenceTwoElectron), relative->errorBound + 1e-12);
}

TEST(MixedEnergyTest, ExceedingTheFp64FractionCapIsRefusedByName) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    qcx::scf::MixedEnergyOptions options;
    options.target = 0.0;
    const auto mixed =
        qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, reference->density, options);
    ASSERT_FALSE(mixed.has_value());
    EXPECT_EQ(mixed.error().id, qcx::scf::refusal::kMixedEvaluationBudget.id);
    EXPECT_EQ(mixed.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(MixedEnergyTest, MisShapedOrInvalidInputsAreRefused) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    qcx::scf::MixedEnergyOptions options;
    options.target = -1.0;
    auto result =
        qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, reference->density, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.target = 1e-6;
    options.maxFp64Fraction = 1.5;
    result =
        qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, reference->density, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.maxFp64Fraction = 0.5;
    Eigen::MatrixXd asymmetric = reference->density;
    asymmetric(0, 1) += 1e-3;
    result = qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, asymmetric, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    const Eigen::MatrixXd small = Eigen::MatrixXd::Identity(2, 2);
    result = qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, small, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.relativeBound = -1e-6;
    result =
        qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, reference->density, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.relativeBound.reset();
    Eigen::MatrixXd nonFinite = reference->density;
    nonFinite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    result = qcx::scf::EvaluateMixedEnergy(system->molecule, system->basis, nonFinite, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(RelaxationBoundTest, ConvergedFp64StateIsCertifiedWithASmallBound) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ASSERT_TRUE(reference->converged);
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    qcx::scf::RelaxationBoundOptions options;
    auto certificate = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                        system->basis,
                                                        system->input.overlap,
                                                        system->input.coreHamiltonian,
                                                        occupiedOrbitals,
                                                        options);
    ASSERT_TRUE(certificate.has_value()) << certificate.error().message;
    EXPECT_EQ(certificate->status, qcx::scf::RelaxationBoundStatus::kCertified);
    EXPECT_EQ(certificate->control, qcx::scf::RelaxationBoundControl::kNone);
    EXPECT_EQ(certificate->negativePivots, 0U);
    EXPECT_EQ(certificate->certificateAttempts, 1U);
    EXPECT_LT(certificate->orthonormalityResidual, 1e-12);
    EXPECT_GT(certificate->mu, 0.9);
    EXPECT_LT(certificate->mu, 1.2);
    EXPECT_NEAR(certificate->gamma, 13.69, 0.2);
    EXPECT_LT(certificate->orbitalGradientNorm, 1e-4);
    EXPECT_GT(certificate->radius, 0.0);
    EXPECT_GT(certificate->relaxationBound, 0.0);
    EXPECT_LE(certificate->relaxationBound, certificate->basicBound);
    EXPECT_LE(certificate->relaxationBound, certificate->refinedBound);
    EXPECT_NEAR(certificate->totalEnergy, reference->totalEnergy, 1e-9);
    EXPECT_NEAR(certificate->electronicEnergy, reference->electronicEnergy, 1e-9);
    EXPECT_NEAR(certificate->totalBound,
                certificate->relaxationBound + certificate->evaluationBound,
                1e-18);
    EXPECT_GT(certificate->evaluationBound, 0.0);
    EXPECT_GE(certificate->totalBound,
              std::max(0.0, certificate->totalEnergy - reference->totalEnergy));
}

TEST(RelaxationBoundTest, EighteenBitDegradationIsCoveredAndTight) {
    using MoleculeBuilder = qcx::Result<qcx::molecule::Molecule> (*)();
    const std::vector<std::pair<std::string, MoleculeBuilder>> cases{
        {"water", MakeWater},
        {"ammonia", MakeAmmonia},
        {"methane", MakeMethane},
        {"hydrogen fluoride", MakeHydrogenFluoride},
        {"carbon monoxide", MakeCarbonMonoxide},
        {"ethylene", MakeEthylene},
    };
    const qcx::scf::RelaxationBoundOptions options;
    std::size_t offered = 0;
    std::size_t covered = 0;
    std::size_t tight = 0;

    for (const auto& [name, builder] : cases)
    {
        auto system = MakeSystem(builder(), "sto-3g");
        ASSERT_TRUE(system.has_value()) << name << ": " << system.error().message;
        auto certified = CertifyReduced(*system, 18, options);
        ASSERT_TRUE(certified.has_value()) << name << ": " << certified.error().message;
        const qcx::scf::RelaxationBound& bound = certified->bound;
        EXPECT_EQ(bound.status, qcx::scf::RelaxationBoundStatus::kCertified) << name;
        EXPECT_EQ(bound.negativePivots, 0U) << name;
        EXPECT_LT(bound.orthonormalityResidual, 1e-12) << name;
        EXPECT_GT(bound.mu, 0.0) << name;
        EXPECT_GT(bound.gamma, 0.0) << name;
        EXPECT_GT(bound.radius, 0.0) << name;
        EXPECT_GT(certified->observedRelaxation, 0.0)
            << name << " relax=" << certified->observedRelaxation;
        ++offered;

        if (bound.totalBound >= certified->observedRelaxation)
        {
            ++covered;
        } else
        {
            ADD_FAILURE() << name << " under-covered: bound " << bound.totalBound << " relaxation "
                          << certified->observedRelaxation;
        }

        if (certified->observedRelaxation > 1e-12)
        {
            const double ratio = bound.relaxationBound / certified->observedRelaxation;

            if (ratio <= 10.0)
            {
                ++tight;
            } else
            {
                ADD_FAILURE() << name << " ratio " << ratio << " above 10";
            }
        }
    }

    EXPECT_EQ(covered, offered);
    EXPECT_GE(tight * 10, offered * 9);
}

TEST(RelaxationBoundTest, NegativeCurvatureIsRefusedByName) {
    // Stretched N2 in STO-3G: the converged restricted solution is a saddle
    // point of the double-precision energy (certified mu < 0).
    auto system = MakeSystem(MakeStretchedNitrogen(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ASSERT_TRUE(reference->converged);
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    qcx::scf::RelaxationBoundOptions options;
    const auto certificate = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                              system->basis,
                                                              system->input.overlap,
                                                              system->input.coreHamiltonian,
                                                              occupiedOrbitals,
                                                              options);
    ASSERT_FALSE(certificate.has_value());
    EXPECT_EQ(certificate.error().id, qcx::scf::refusal::kRelaxationBoundUnavailable.id);
    EXPECT_EQ(certificate.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(RelaxationBoundTest, RadiusFailureIsRefusedByName) {
    auto system = MakeSystem(MakeFormaldehyde(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    const qcx::scf::RelaxationBoundOptions options;
    auto certified = CertifyReduced(*system, 14, options);
    ASSERT_FALSE(certified.has_value());
    EXPECT_EQ(certified.error().id, qcx::scf::refusal::kRelaxationBoundUnavailable.id);
}

TEST(RelaxationBoundTest, ReorthonormalisationIsInvariantUnderColumnScaling) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    Eigen::MatrixXd scaled = occupiedOrbitals;

    for (std::size_t column = 0; column < occupied; ++column)
    {
        scaled.col(static_cast<Eigen::Index>(column)) *= 1.0 + 0.25 * static_cast<double>(column);
    }

    const qcx::scf::RelaxationBoundOptions options;
    auto original = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                     system->basis,
                                                     system->input.overlap,
                                                     system->input.coreHamiltonian,
                                                     occupiedOrbitals,
                                                     options);
    auto rescaled = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                     system->basis,
                                                     system->input.overlap,
                                                     system->input.coreHamiltonian,
                                                     scaled,
                                                     options);
    ASSERT_TRUE(original.has_value()) << original.error().message;
    ASSERT_TRUE(rescaled.has_value()) << rescaled.error().message;
    EXPECT_LT(rescaled->orthonormalityResidual, 1e-12);
    EXPECT_NEAR(rescaled->totalEnergy, original->totalEnergy, 1e-11);
    EXPECT_NEAR(rescaled->mu, original->mu, 1e-8);
    EXPECT_NEAR(rescaled->gamma, original->gamma, 1e-12);
    EXPECT_NEAR(rescaled->orbitalGradientNorm, original->orbitalGradientNorm, 1e-9);
}

TEST(RelaxationBoundTest, FixedDensityOnlyControlUnderCoversMostCases) {
    using MoleculeBuilder = qcx::Result<qcx::molecule::Molecule> (*)();
    const std::vector<std::pair<std::string, MoleculeBuilder>> cases{
        {"water", MakeWater},
        {"ammonia", MakeAmmonia},
        {"methane", MakeMethane},
        {"hydrogen fluoride", MakeHydrogenFluoride},
        {"carbon monoxide", MakeCarbonMonoxide},
        {"ethylene", MakeEthylene},
    };
    qcx::scf::RelaxationBoundOptions options;
    options.control = qcx::scf::RelaxationBoundControl::kFixedDensityOnly;
    std::size_t runs = 0;
    std::size_t underCovered = 0;

    for (const auto& [name, builder] : cases)
    {
        auto system = MakeSystem(builder(), "sto-3g");
        ASSERT_TRUE(system.has_value()) << name << ": " << system.error().message;
        auto certified = CertifyReduced(*system, 18, options);
        ASSERT_TRUE(certified.has_value()) << name << ": " << certified.error().message;
        EXPECT_EQ(certified->bound.control, qcx::scf::RelaxationBoundControl::kFixedDensityOnly);
        EXPECT_DOUBLE_EQ(certified->bound.relaxationBound, 0.0);
        EXPECT_GT(certified->observedRelaxation, 0.0) << name;
        ++runs;

        if (certified->bound.totalBound < certified->observedRelaxation)
        {
            ++underCovered;
        }
    }

    EXPECT_GT(underCovered * 2, runs);
}

TEST(RelaxationBoundTest, UncertifiedLowestModeIsLabelledConditional) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    const qcx::scf::RelaxationBoundOptions options;
    auto certified = CertifyReduced(*system, 18, options);
    ASSERT_TRUE(certified.has_value()) << certified.error().message;
    qcx::scf::RelaxationBoundOptions control = options;
    control.control = qcx::scf::RelaxationBoundControl::kUncertifiedLowestMode;
    auto conditional = CertifyReduced(*system, 18, control);
    ASSERT_TRUE(conditional.has_value()) << conditional.error().message;
    EXPECT_EQ(certified->bound.status, qcx::scf::RelaxationBoundStatus::kCertified);
    EXPECT_EQ(conditional->bound.status, qcx::scf::RelaxationBoundStatus::kConditional);
    EXPECT_EQ(conditional->bound.control, qcx::scf::RelaxationBoundControl::kUncertifiedLowestMode);
    // The Ritz value is not a lower bound: it sits above the certified mu by
    // about the margin and the residual.
    EXPECT_GT(conditional->bound.mu, certified->bound.mu);
    EXPECT_NEAR(conditional->bound.mu, conditional->bound.lowestModeValue, 1e-12);
}

TEST(RelaxationBoundTest, OrbitalEnergyBlocksControlChangesMu) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    const qcx::scf::RelaxationBoundOptions options;
    auto certified = CertifyReduced(*system, 18, options);
    ASSERT_TRUE(certified.has_value()) << certified.error().message;
    qcx::scf::RelaxationBoundOptions control = options;
    control.control = qcx::scf::RelaxationBoundControl::kOrbitalEnergyBlocks;
    auto altered = CertifyReduced(*system, 18, control);
    ASSERT_TRUE(altered.has_value()) << altered.error().message;
    EXPECT_EQ(altered->bound.control, qcx::scf::RelaxationBoundControl::kOrbitalEnergyBlocks);
    EXPECT_GT(std::abs(altered->bound.mu - certified->bound.mu), 1e-8);
}

TEST(RelaxationBoundTest, MixedEnergyModeReportsTheCertifiedEnergy) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    qcx::scf::RelaxationBoundOptions exactOptions;
    auto exact = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                  system->basis,
                                                  system->input.overlap,
                                                  system->input.coreHamiltonian,
                                                  occupiedOrbitals,
                                                  exactOptions);
    ASSERT_TRUE(exact.has_value()) << exact.error().message;
    qcx::scf::RelaxationBoundOptions mixedOptions = exactOptions;
    mixedOptions.mixedEnergyEvaluation = true;
    mixedOptions.mixed.target = 1e-6;
    mixedOptions.mixed.relativeBound = std::ldexp(1.0, -24);
    auto mixed = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                  system->basis,
                                                  system->input.overlap,
                                                  system->input.coreHamiltonian,
                                                  occupiedOrbitals,
                                                  mixedOptions);
    ASSERT_TRUE(mixed.has_value()) << mixed.error().message;
    EXPECT_TRUE(mixed->mixedEnergy);
    EXPECT_FALSE(exact->mixedEnergy);
    EXPECT_LE(mixed->mixedFp64Fraction, mixedOptions.mixed.maxFp64Fraction);
    EXPECT_GT(mixed->mixedFp64Quartets + mixed->mixedTailQuartets, 0U);
    EXPECT_GE(mixed->evaluationBound, mixed->mixedTailBound);
    EXPECT_GE(mixed->evaluationBound, mixed->mixedSummationBound);
    EXPECT_LT(std::abs(mixed->totalEnergy - exact->totalEnergy), mixed->evaluationBound + 1e-12);
    EXPECT_NEAR(mixed->mu, exact->mu, 1e-10);
    EXPECT_NEAR(mixed->gamma, exact->gamma, 1e-12);
    EXPECT_NEAR(mixed->relaxationBound, exact->relaxationBound, 1e-15);
    EXPECT_NEAR(mixed->totalBound, mixed->relaxationBound + mixed->evaluationBound, 1e-18);
}

TEST(RelaxationBoundTest, FailedCurvatureCertificateIsRefusedByName) {
    // A nearly degenerate spectrum with a one-iteration lowest-mode solve:
    // the first Ritz shift lands above the smallest eigenvalue on both start
    // vectors, so both factorisations count a negative pivot and the
    // certificate refuses after the retry.
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(3, 3);
    hessian(0, 0) = 3.0;
    hessian(1, 1) = 3.01;
    hessian(2, 2) = 3.01;
    qcx::scf::RelaxationBoundOptions options;
    options.lowestModeMaxIterations = 1;
    const auto certificate = qcx::scf::internal::CertifyCurvature(hessian, options);
    ASSERT_FALSE(certificate.has_value());
    EXPECT_EQ(certificate.error().id, qcx::scf::refusal::kCurvatureCertificateUnavailable.id);
    EXPECT_EQ(certificate.error().code, qcx::ErrorCode::kConvergenceFailure);

    // A flat spectrum certifies in one attempt: the margin shifts tau just
    // below the repeated eigenvalue.
    const Eigen::MatrixXd flat = 3.0 * Eigen::MatrixXd::Identity(3, 3);
    const auto flatCertificate = qcx::scf::internal::CertifyCurvature(flat, options);
    ASSERT_TRUE(flatCertificate.has_value()) << flatCertificate.error().message;
    EXPECT_EQ(flatCertificate->status, qcx::scf::RelaxationBoundStatus::kCertified);
    EXPECT_EQ(flatCertificate->negativePivots, 0U);
    EXPECT_EQ(flatCertificate->certificateAttempts, 1U);
    EXPECT_NEAR(flatCertificate->mu, 3.0, 1e-5);
    EXPECT_LE(flatCertificate->mu, 3.0);
}

TEST(RelaxationBoundTest, DenseEriCapIsRefusedByName) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    qcx::scf::RelaxationBoundOptions options;
    options.denseEriByteCap = 1024;
    const auto certificate = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                              system->basis,
                                                              system->input.overlap,
                                                              system->input.coreHamiltonian,
                                                              occupiedOrbitals,
                                                              options);
    ASSERT_FALSE(certificate.has_value());
    EXPECT_EQ(certificate.error().id, qcx::scf::refusal::kRelaxationBoundDenseLimit.id);
    EXPECT_EQ(certificate.error().code, qcx::ErrorCode::kUnimplemented);
}

TEST(RelaxationBoundTest, NonFiniteInputsAreRefused) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto reference = RunFp64Reference(*system);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    qcx::scf::RelaxationBoundOptions options;

    Eigen::MatrixXd badOverlap = system->input.overlap;
    badOverlap(0, 0) = nan;
    auto result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                   system->basis,
                                                   badOverlap,
                                                   system->input.coreHamiltonian,
                                                   occupiedOrbitals,
                                                   options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd badCore = system->input.coreHamiltonian;
    badCore(0, 0) = nan;
    result = qcx::scf::CertifyRelaxationBound(
        system->molecule, system->basis, system->input.overlap, badCore, occupiedOrbitals, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd badOrbitals = occupiedOrbitals;
    badOrbitals(0, 0) = nan;
    result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                              system->basis,
                                              system->input.overlap,
                                              system->input.coreHamiltonian,
                                              badOrbitals,
                                              options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.curvatureMargin = nan;
    result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                              system->basis,
                                              system->input.overlap,
                                              system->input.coreHamiltonian,
                                              occupiedOrbitals,
                                              options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.curvatureMargin = 1e-6;
    options.lowestModeTolerance = nan;
    result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                              system->basis,
                                              system->input.overlap,
                                              system->input.coreHamiltonian,
                                              occupiedOrbitals,
                                              options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(RelaxationBoundTest, Fp32FockLaneIterationsAreCoveredByTheCertificate) {
    using MoleculeBuilder = qcx::Result<qcx::molecule::Molecule> (*)();

    struct LaneCase {
        std::string name;
        MoleculeBuilder builder;
        const char* basisDirectory;
    };

    const std::vector<LaneCase> cases{
        {"water", MakeWater, "sto-3g"},
        {"hydrogen fluoride", MakeHydrogenFluoride, "sto-3g"},
        {"water 6-31G*", MakeWater, "6-31g-star"},
    };

    for (const LaneCase& laneCase : cases)
    {
        const std::string& name = laneCase.name;
        auto system = MakeSystem(laneCase.builder(), laneCase.basisDirectory);
        ASSERT_TRUE(system.has_value()) << name << ": " << system.error().message;
        auto reference = RunFp64Reference(*system);
        ASSERT_TRUE(reference.has_value()) << name << ": " << reference.error().message;
        ASSERT_TRUE(reference->converged);
        auto coreTensor = BuildCoreHamiltonian(system->molecule, system->basis);
        ASSERT_TRUE(coreTensor.has_value()) << name << ": " << coreTensor.error().message;

        // The iteration Fock builder: the reduced fp32 lane, fed the SCF's
        // spin-summed density as the spatial density rho = D / 2.
        qcx::scf::FockBuilderFn fp32Builder =
            [&system, &coreTensor](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
            auto spatial = qcx::testing::ToTensor(0.5 * density);

            if (!spatial.has_value())
            {
                return std::unexpected(spatial.error());
            }

            qcx::integrals::FockLaneOptions laneOptions;
            auto built = qcx::integrals::BuildFockLane(system->molecule,
                                                       system->basis,
                                                       *coreTensor,
                                                       *spatial,
                                                       qcx::integrals::FockLanePrecision::kFp32,
                                                       laneOptions);

            if (!built.has_value())
            {
                return std::unexpected(built.error());
            }

            return qcx::testing::ToMatrix(built->fock);
        };
        // The reduced lane's density leg settles at the default gate; its
        // energy trace carries the fp32 Fock's rounding noise (about 1e-6
        // Eh), above the default energy leg, so the loop's converged flag is
        // not required here: the certificate is the accuracy gate of the
        // returned projector, converged or not.
        qcx::scf::RhfOptions scfOptions;
        auto reduced = qcx::scf::RunRhfScf(system->molecule,
                                           system->input.overlap,
                                           system->input.coreHamiltonian,
                                           scfOptions,
                                           fp32Builder);
        ASSERT_TRUE(reduced.has_value()) << name << ": " << reduced.error().message;
        EXPECT_LT(reduced->achievedRmsDensityChange, 1e-5)
            << name << " iterations=" << reduced->iterations
            << " dE=" << reduced->achievedEnergyDelta
            << " rmsD=" << reduced->achievedRmsDensityChange;
        const std::size_t occupied = OccupiedCount(system->molecule);
        const Eigen::MatrixXd occupiedOrbitals =
            reduced->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
        qcx::scf::RelaxationBoundOptions options;
        auto certificate = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                            system->basis,
                                                            system->input.overlap,
                                                            system->input.coreHamiltonian,
                                                            occupiedOrbitals,
                                                            options);
        ASSERT_TRUE(certificate.has_value()) << name << ": " << certificate.error().message;
        EXPECT_EQ(certificate->status, qcx::scf::RelaxationBoundStatus::kCertified) << name;
        const double observedRelaxation = certificate->totalEnergy - reference->totalEnergy;
        EXPECT_GE(observedRelaxation, 0.0) << name;
        EXPECT_GE(certificate->totalBound, observedRelaxation) << name;
        EXPECT_LT(observedRelaxation, 1e-8) << name;
        EXPECT_LT(certificate->orbitalGradientNorm, 1e-2) << name;
    }
}

TEST(RelaxationBoundTest, MisShapedInputsAreRefused) {
    auto system = MakeSystem(MakeWater(), "sto-3g");
    ASSERT_TRUE(system.has_value()) << system.error().message;
    const std::size_t occupied = OccupiedCount(system->molecule);
    const Eigen::MatrixXd occupiedOrbitals =
        Eigen::MatrixXd::Identity(system->input.overlap.rows(), system->input.overlap.rows())
            .leftCols(static_cast<Eigen::Index>(occupied));
    qcx::scf::RelaxationBoundOptions options;
    auto result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                                   system->basis,
                                                   system->input.overlap.leftCols(2),
                                                   system->input.coreHamiltonian,
                                                   occupiedOrbitals,
                                                   options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    const Eigen::MatrixXd tooMany =
        Eigen::MatrixXd::Identity(system->input.overlap.rows(), system->input.overlap.rows());
    result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                              system->basis,
                                              system->input.overlap,
                                              system->input.coreHamiltonian,
                                              tooMany,
                                              options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.certificateDimensionCeiling = 1;
    result = qcx::scf::CertifyRelaxationBound(system->molecule,
                                              system->basis,
                                              system->input.overlap,
                                              system->input.coreHamiltonian,
                                              occupiedOrbitals,
                                              options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
