// The builder families of the response (response_builder.hpp): each one is the
// derivative of its own Fock builder, is self-adjoint, serves densities without
// symmetry, counts its work, and refuses what it cannot do.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/qfmm_hf_build.hpp"
#include "qcx/integrals/ri_full_fock.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/response_builder.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Dense>
#include <Eigen/QR>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <vector>

namespace qcx::response {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

struct Families {
    ResponseCoulomb coulomb;
    ResponseExchange exchange;
};

constexpr std::array<Families, 7> kFamilies = {{
    {ResponseCoulomb::kDirect, ResponseExchange::kDirect},
    {ResponseCoulomb::kRiJ, ResponseExchange::kDirect},
    {ResponseCoulomb::kRiJ, ResponseExchange::kLink},
    {ResponseCoulomb::kRiJ, ResponseExchange::kRiK},
    {ResponseCoulomb::kRiJ, ResponseExchange::kSnK},
    {ResponseCoulomb::kQfmm, ResponseExchange::kDirect},
    {ResponseCoulomb::kDirect, ResponseExchange::kLink},
}};

std::string NameOf(const Families& families) {
    return std::string(ToString(families.coulomb)) + "+" + std::string(ToString(families.exchange));
}

qcx::Result<qcx::basisset::BasisSet> ReadBasis(const std::string& name) {
    const std::string folder = std::string(QcxBasisDataDir) + "/" + name + "/";
    auto merged = qcx::basisset::ParseNwchemFile(folder + "H.nwchem");

    if (!merged.has_value())
    {
        return merged;
    }

    auto oxygen = qcx::basisset::ParseNwchemFile(folder + "O.nwchem");

    if (!oxygen.has_value())
    {
        return oxygen;
    }

    auto done = merged->Merge(*oxygen);

    if (!done.has_value())
    {
        return std::unexpected(done.error());
    }

    return merged;
}

class ResponseBuilderTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto molecule = qcx::testing::MakeH2oSto3g();
        auto basis = ReadBasis("3-21g");
        auto auxiliary = ReadBasis("def2-universal-jkfit");
        ASSERT_TRUE(molecule.has_value() && basis.has_value() && auxiliary.has_value());
        _molecule.emplace(std::move(*molecule));
        _basis.emplace(std::move(*basis));
        _auxiliary.emplace(std::move(*auxiliary));
        integrals::SnkGridBuildOptions gridOptions;
        gridOptions.level = 3;
        auto grid = integrals::BuildSnkGrid(*_molecule, gridOptions);
        ASSERT_TRUE(grid.has_value()) << grid.error().message;
        _grid = grid->grid;
    }

    ResponseBuilderOptions Options(const Families& families) const {
        ResponseBuilderOptions options;
        options.coulomb = families.coulomb;
        options.exchange = families.exchange;
        options.accuracy = integrals::AccuracyPreset::kTight;
        options.coulombAuxiliary = &*_auxiliary;
        options.exchangeAuxiliary = &*_auxiliary;
        options.snkGrid = &_grid;
        options.snk.pairThreshold = 0.0;
        return options;
    }

    std::shared_ptr<const ResponseBuilder> Make(const Families& families) const {
        auto created = CreateResponseBuilder(*_molecule, *_basis, Options(families));
        EXPECT_TRUE(created.has_value()) << (created ? "" : created.error().message);
        return created.has_value() ? *created : nullptr;
    }

    // Orthonormal orbitals of a fixed smooth matrix: any reference serves.
    static Eigen::MatrixXd Orbitals() {
        Eigen::MatrixXd matrix(kBasis, kBasis);

        for (Eigen::Index row = 0; row < kBasis; ++row)
        {
            for (Eigen::Index column = 0; column < kBasis; ++column)
            {
                matrix(row, column) = std::cos(0.2 + 1.3 * static_cast<double>(row * column) +
                                               0.7 * static_cast<double>(row));
            }
        }

        return Eigen::HouseholderQR<Eigen::MatrixXd>(matrix).householderQ();
    }

    static Eigen::MatrixXd Transition(double phase) {
        const Eigen::MatrixXd orbitals = Orbitals();
        Eigen::MatrixXd amplitudes(kOccupied, kBasis - kOccupied);

        for (Eigen::Index row = 0; row < amplitudes.rows(); ++row)
        {
            for (Eigen::Index column = 0; column < amplitudes.cols(); ++column)
            {
                amplitudes(row, column) = std::sin(phase + 2.1 * static_cast<double>(row) -
                                                   1.7 * static_cast<double>(column));
            }
        }

        return orbitals.leftCols(kOccupied) * amplitudes *
               orbitals.rightCols(kBasis - kOccupied).transpose();
    }

    struct Pair {
        Eigen::MatrixXd coulomb;
        Eigen::MatrixXd exchange;
    };

    static Pair BuildOne(const ResponseBuilder& builder,
                         const Eigen::MatrixXd& density,
                         integrals::DensitySymmetry symmetry) {
        auto tensor = qcx::testing::ToTensor(density);
        EXPECT_TRUE(tensor.has_value());
        const integrals::JkRequest request{&*tensor, symmetry, true, true};
        auto built = builder.Build(std::span<const integrals::JkRequest>(&request, 1), nullptr);
        EXPECT_TRUE(built.has_value()) << (built ? "" : built.error().message);

        if (!built.has_value())
        {
            return {};
        }

        return {qcx::testing::ToMatrix(*built->matrices[0].coulomb),
                qcx::testing::ToMatrix(*built->matrices[0].exchange)};
    }

    // 2 J - K of a closed-shell density from the Fock builder of the SCF.
    qcx::Result<Eigen::MatrixXd> FockOf(const Families& families,
                                        const Eigen::MatrixXd& occupied) const {
        auto density = qcx::testing::ToTensor(occupied * occupied.transpose());
        auto core = qcx::testing::ToTensor(Eigen::MatrixXd::Zero(kBasis, kBasis));
        const auto matrix = [](qcx::Result<CpuTensor2> tensor) -> qcx::Result<Eigen::MatrixXd> {
            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            return qcx::testing::ToMatrix(*tensor);
        };
        integrals::RiEngineOptions fitted;
        fitted.accuracy = integrals::AccuracyPreset::kTight;

        if (families.exchange == ResponseExchange::kRiK)
        {
            auto builder = integrals::RiFullFockBuilder::Create(
                *_molecule, *_basis, *_auxiliary, *core, fitted);

            if (!builder.has_value())
            {
                return std::unexpected(builder.error());
            }

            return matrix(builder->BuildFock(*density, occupied));
        }

        if (families.coulomb == ResponseCoulomb::kQfmm)
        {
            integrals::QfmmOptions qfmm;
            qfmm.accuracy = integrals::AccuracyPreset::kTight;
            qfmm.useCertifiedMixedPrecision = false;
            auto builder = integrals::QfmmHfFockBuilder::Create(*_molecule, *_basis, *core, qfmm);

            if (!builder.has_value())
            {
                return std::unexpected(builder.error());
            }

            return matrix(builder->BuildFock(*density));
        }

        if (families.coulomb == ResponseCoulomb::kRiJ)
        {
            if (families.exchange == ResponseExchange::kLink)
            {
                fitted.exchangeScreen = integrals::ExchangeScreen::kLink;
            }

            auto builder =
                integrals::RiJkFockBuilder::Create(*_molecule, *_basis, *_auxiliary, *core, fitted);

            if (!builder.has_value())
            {
                return std::unexpected(builder.error());
            }

            if (families.exchange != ResponseExchange::kSnK)
            {
                return matrix(builder->BuildFock(*density));
            }

            auto coulomb = matrix(builder->BuildCoulombOnly(*density));
            integrals::SnkOptions snk;
            snk.pairThreshold = 0.0;
            auto exchange = matrix(
                integrals::BuildSnkExchangeMatrix(*_molecule, *_basis, *density, _grid, snk));

            if (!coulomb.has_value() || !exchange.has_value())
            {
                return std::unexpected(coulomb.has_value() ? exchange.error() : coulomb.error());
            }

            return Eigen::MatrixXd(*coulomb - 0.5 * (*exchange + exchange->transpose()));
        }

        integrals::FockBuildOptions direct;
        direct.accuracy = integrals::AccuracyPreset::kTight;
        direct.useCertifiedMixedPrecision = false;
        auto builder = integrals::DirectJkFockBuilder::Create(*_molecule, *_basis, *core, direct);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        return matrix(builder->BuildFock(*density));
    }

    ResponseReference Reference() const {
        ResponseReference reference;
        const Eigen::MatrixXd orbitals = Orbitals();
        reference.alpha.occupied = orbitals.leftCols(kOccupied);
        reference.alpha.virtuals = orbitals.rightCols(kBasis - kOccupied);
        reference.alpha.fockOcc = Eigen::VectorXd::LinSpaced(kOccupied, -4.0, -2.0).asDiagonal();
        reference.alpha.fockVir =
            Eigen::VectorXd::LinSpaced(kBasis - kOccupied, 1.0, 3.0).asDiagonal();
        reference.densityAlpha = reference.alpha.occupied * reference.alpha.occupied.transpose();
        reference.densityBeta = reference.densityAlpha;
        return reference;
    }

    static RotationSpace Space() {
        RotationSpace space;
        space.occupiedAlpha = static_cast<std::size_t>(kOccupied);
        space.virtualAlpha = static_cast<std::size_t>(kBasis - kOccupied);
        return space;
    }

    static constexpr Eigen::Index kBasis = 13; // Water in 3-21G.
    static constexpr Eigen::Index kOccupied = 5;
    std::optional<qcx::molecule::Molecule> _molecule;
    std::optional<qcx::basisset::BasisSet> _basis;
    std::optional<qcx::basisset::BasisSet> _auxiliary;
    integrals::SnkGrid _grid;
};

TEST_F(ResponseBuilderTest, EachFamilyIsTheDerivativeOfItsFockBuilder) {
    const Eigen::MatrixXd occupied = Orbitals().leftCols(kOccupied);
    const Eigen::MatrixXd density = occupied * occupied.transpose();

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        const auto builder = Make(families);
        ASSERT_NE(builder, nullptr);
        const Pair pair = BuildOne(*builder, density, integrals::DensitySymmetry::kSymmetric);
        const auto fock = FockOf(families, occupied);
        ASSERT_TRUE(fock.has_value()) << fock.error().message;
        EXPECT_LT((2.0 * pair.coulomb - pair.exchange - *fock).cwiseAbs().maxCoeff(), 1e-10);
    }
}

TEST_F(ResponseBuilderTest, DensitiesWithoutSymmetryMatchTheIntegrals) {
    integrals::EriDenseOptions dense;
    dense.accuracy = integrals::AccuracyPreset::kTight;
    const auto eri = integrals::BuildEriTensorGeneral(*_molecule, *_basis, dense);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    const Eigen::MatrixXd density = Transition(0.4);
    Eigen::MatrixXd coulomb = Eigen::MatrixXd::Zero(kBasis, kBasis);
    Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(kBasis, kBasis);

    for (Eigen::Index m = 0; m < kBasis; ++m)
    {
        for (Eigen::Index n = 0; n < kBasis; ++n)
        {
            for (Eigen::Index l = 0; l < kBasis; ++l)
            {
                for (Eigen::Index s = 0; s < kBasis; ++s)
                {
                    const auto at =
                        [&](Eigen::Index a, Eigen::Index b, Eigen::Index c, Eigen::Index d) {
                            return (*eri)(static_cast<std::size_t>(a),
                                          static_cast<std::size_t>(b),
                                          static_cast<std::size_t>(c),
                                          static_cast<std::size_t>(d));
                        };
                    coulomb(m, n) += at(m, n, l, s) * density(l, s);
                    exchange(m, n) += at(m, l, n, s) * density(l, s);
                }
            }
        }
    }

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        const auto builder = Make(families);
        ASSERT_NE(builder, nullptr);
        const Pair pair = BuildOne(*builder, density, integrals::DensitySymmetry::kAsymmetric);
        // The bars are the known errors of the approximations.
        const double coulombBar = families.coulomb == ResponseCoulomb::kRiJ ? 2e-3 : 1e-9;
        const double exchangeBar = families.exchange == ResponseExchange::kRiK   ? 5e-3
                                   : families.exchange == ResponseExchange::kSnK ? 2e-3
                                                                                 : 1e-9;
        EXPECT_LT((pair.coulomb - coulomb).cwiseAbs().maxCoeff(), coulombBar);
        EXPECT_LT((pair.exchange - exchange).cwiseAbs().maxCoeff(), exchangeBar);
        // Control: the transposed density gives another exchange matrix.
        EXPECT_GT((pair.exchange.transpose() - exchange).cwiseAbs().maxCoeff(), 1e-2);
    }
}

TEST_F(ResponseBuilderTest, EveryFamilyIsSelfAdjoint) {
    const Eigen::MatrixXd first = Transition(0.4);
    const Eigen::MatrixXd second = Transition(1.9);

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        const auto builder = Make(families);
        ASSERT_NE(builder, nullptr);
        const Pair one = BuildOne(*builder, first, integrals::DensitySymmetry::kAsymmetric);
        const Pair two = BuildOne(*builder, second, integrals::DensitySymmetry::kAsymmetric);
        EXPECT_NEAR(
            second.cwiseProduct(one.coulomb).sum(), first.cwiseProduct(two.coulomb).sum(), 1e-10);
        EXPECT_NEAR(
            second.cwiseProduct(one.exchange).sum(), first.cwiseProduct(two.exchange).sum(), 1e-10);
    }
}

TEST_F(ResponseBuilderTest, TheSymmetryOfADensityIsKeptExactly) {
    const Eigen::MatrixXd transition = Transition(0.7);
    const Eigen::MatrixXd antisymmetric = transition - transition.transpose();

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        const auto builder = Make(families);
        ASSERT_NE(builder, nullptr);
        const Pair pair =
            BuildOne(*builder, antisymmetric, integrals::DensitySymmetry::kAntisymmetric);
        EXPECT_EQ(pair.coulomb.cwiseAbs().maxCoeff(), 0.0);
        EXPECT_LT((pair.exchange + pair.exchange.transpose()).cwiseAbs().maxCoeff(), 1e-13);
        EXPECT_GT(pair.exchange.cwiseAbs().maxCoeff(), 1e-2);
    }
}

TEST_F(ResponseBuilderTest, ExcitationEnergiesFollowTheFamily) {
    const ResponseReference reference = Reference();
    ExcitationOptions solver;
    solver.roots = 3;
    std::vector<double> exact;

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        DirectPairedResponseOptions options;
        options.builder = Make(families);
        ASSERT_NE(options.builder, nullptr);
        auto op =
            DirectPairedResponse::Create(*_molecule, *_basis, reference, Space(), nullptr, options);
        ASSERT_TRUE(op.has_value()) << op.error().message;
        auto solved = SolveExcitations(*op, ExcitationMethod::kTda, solver);
        ASSERT_TRUE(solved.has_value()) << solved.error().message;
        ASSERT_GE(solved->states.size(), 3U);

        if (exact.empty())
        {
            for (const ExcitedState& state : solved->states)
            {
                exact.push_back(state.energy);
            }

            continue;
        }

        const bool approximate = families.coulomb == ResponseCoulomb::kRiJ;

        for (std::size_t root = 0; root < 3; ++root)
        {
            const double error = std::abs(solved->states[root].energy - exact[root]);
            EXPECT_LT(error, approximate ? 2e-3 : 1e-8);
        }

        // Control: a fitted operator is not silently replaced by the direct one.
        if (approximate)
        {
            EXPECT_GT(std::abs(solved->states[0].energy - exact[0]), 1e-9);
        }
    }
}

TEST_F(ResponseBuilderTest, ASharedFittedBuilderGivesTheSameOperator) {
    auto core = qcx::testing::ToTensor(Eigen::MatrixXd::Zero(kBasis, kBasis));
    integrals::RiEngineOptions fitted;
    fitted.accuracy = integrals::AccuracyPreset::kTight;
    auto shared =
        integrals::RiJkFockBuilder::Create(*_molecule, *_basis, *_auxiliary, *core, fitted);
    ASSERT_TRUE(shared.has_value());
    const Families families{ResponseCoulomb::kRiJ, ResponseExchange::kDirect};
    ResponseBuilderOptions options = Options(families);
    options.coulombAuxiliary = nullptr;
    options.sharedRiJ = &*shared;
    auto borrowed = CreateResponseBuilder(*_molecule, *_basis, options);
    ASSERT_TRUE(borrowed.has_value()) << borrowed.error().message;
    const Eigen::MatrixXd density = Transition(0.4);
    const Pair one = BuildOne(**borrowed, density, integrals::DensitySymmetry::kAsymmetric);
    const Pair two = BuildOne(*Make(families), density, integrals::DensitySymmetry::kAsymmetric);
    EXPECT_EQ((one.coulomb - two.coulomb).cwiseAbs().maxCoeff(), 0.0);
}

TEST_F(ResponseBuilderTest, TheWorkIsCounted) {
    auto symmetric =
        qcx::testing::ToTensor(Eigen::MatrixXd(Transition(0.4) + Transition(0.4).transpose()));
    auto general = qcx::testing::ToTensor(Transition(0.9));
    const std::array<integrals::JkRequest, 3> requests = {{
        {&*symmetric, integrals::DensitySymmetry::kSymmetric, true, false},
        {&*general, integrals::DensitySymmetry::kAsymmetric, true, true},
        {&*general, integrals::DensitySymmetry::kAsymmetric, false, true},
    }};

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        const auto builder = Make(families);
        ASSERT_NE(builder, nullptr);
        auto built = builder->Build(requests, nullptr);
        ASSERT_TRUE(built.has_value()) << built.error().message;
        ASSERT_EQ(built->matrices.size(), 3U);
        EXPECT_TRUE(built->matrices[0].coulomb.has_value());
        EXPECT_FALSE(built->matrices[0].exchange.has_value());
        EXPECT_FALSE(built->matrices[2].coulomb.has_value());
        EXPECT_TRUE(built->matrices[2].exchange.has_value());
        const ResponseBuilderWork work = builder->Work();
        EXPECT_EQ(work.calls, 1U);
        EXPECT_EQ(work.coulombDensities, 2U);
        EXPECT_EQ(work.exchangeDensities, 2U);
        EXPECT_EQ(work.gridPotentialBlocks > 0, families.exchange == ResponseExchange::kSnK);
        EXPECT_EQ(work.factorColumns, families.exchange == ResponseExchange::kRiK ? 4U : 0U);
        EXPECT_EQ(work.fittedElements > 0, families.coulomb == ResponseCoulomb::kRiJ);
        EXPECT_EQ(built->stats.linkParts, families.exchange == ResponseExchange::kLink ? 2U : 0U);

        if (families.coulomb == ResponseCoulomb::kDirect &&
            families.exchange == ResponseExchange::kDirect)
        {
            EXPECT_EQ(built->stats.quartetPasses, 1U);
        }

        // The same call again counts the same work.
        ASSERT_TRUE(builder->Build(requests, nullptr).has_value());
        EXPECT_EQ(builder->Work().quartets, 2 * work.quartets);
        EXPECT_EQ(builder->Work().fittedElements, 2 * work.fittedElements);
        EXPECT_EQ(builder->Work().gridPotentialBlocks, 2 * work.gridPotentialBlocks);
    }
}

TEST_F(ResponseBuilderTest, WhatAFamilyCannotDoIsRefusedByName) {
    auto kernel = integrals::TwoElectronKernel::Create(
        {integrals::KernelTerm{integrals::KernelKind::kCoulomb, 0.2, 0.0},
         integrals::KernelTerm{integrals::KernelKind::kErf, 0.4, 0.33}});
    ASSERT_TRUE(kernel.has_value());
    auto density = qcx::testing::ToTensor(Transition(0.4));
    const integrals::JkRequest request{
        &*density, integrals::DensitySymmetry::kAsymmetric, false, true};
    const std::span<const integrals::JkRequest> requests(&request, 1);

    for (const Families& families : kFamilies)
    {
        SCOPED_TRACE(NameOf(families));
        const auto builder = Make(families);
        ASSERT_NE(builder, nullptr);
        auto built = builder->Build(requests, &*kernel);

        if (families.exchange == ResponseExchange::kDirect)
        {
            EXPECT_TRUE(built.has_value());
            continue;
        }

        ASSERT_FALSE(built.has_value());
        EXPECT_EQ(built.error().id, refusal::kBuilderKernelUnserved.id);
    }

    ResponseBuilderOptions options = Options({ResponseCoulomb::kRiJ, ResponseExchange::kDirect});
    options.coulombAuxiliary = nullptr;
    auto refused = CreateResponseBuilder(*_molecule, *_basis, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kBuilderAuxiliaryAbsent.id);

    options = Options({ResponseCoulomb::kDirect, ResponseExchange::kRiK});
    options.exchangeAuxiliary = nullptr;
    refused = CreateResponseBuilder(*_molecule, *_basis, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kBuilderAuxiliaryAbsent.id);

    options = Options({ResponseCoulomb::kDirect, ResponseExchange::kSnK});
    options.snkGrid = nullptr;
    refused = CreateResponseBuilder(*_molecule, *_basis, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kBuilderSnkGridAbsent.id);
}

} // namespace
} // namespace qcx::response
