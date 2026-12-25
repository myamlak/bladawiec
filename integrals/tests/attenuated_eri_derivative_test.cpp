// The attenuated two-electron derivative tier: the kernel-aware dual-channel
// value and derivative blocks against the batch value engine and finite
// differences, the channel linearity, the pure-Coulomb bit-identity and the
// zero translation of a one-centre quartet.
#include "h2o_sto3g.hpp"
#include "internal/md_batch.hpp"
#include "internal/md_eri_derivative.hpp"
#include "internal/md_eri_kernel.hpp"
#include "internal/shells_flat.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::EriBatchOptions;
using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::ShellPairList;
using qcx::integrals::ShellQuartet;
using qcx::integrals::TwoElectronKernel;
using qcx::integrals::internal::MdEriDerivativeQuartet;
using qcx::integrals::internal::MdEriDerivativeScratch;
using qcx::integrals::internal::MdEriKernel;
using qcx::integrals::internal::MdShellInput;

constexpr double kValueTolerance = 1e-12;
constexpr double kChannelTolerance = 1e-12;
constexpr double kFirstTolerance = 1e-7;
constexpr double kSecondTolerance = 1e-7;
constexpr double kFirstStep = 1e-3;
constexpr double kSecondStep = 1e-3;

constexpr std::array<double, 9> kShifts = {
    0.013, -0.007, 0.019, -0.011, 0.017, -0.023, 0.029, -0.013, 0.011};

struct Water {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
};

qcx::Result<Water> MakeWater() {
    auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    return Water{std::move(*molecule), std::move(*basis)};
}

qcx::Result<qcx::molecule::Molecule> MakeDisplaced(const qcx::molecule::Molecule& base,
                                                   std::span<const std::size_t> flatCoordinates,
                                                   std::span<const double> deltas) {
    if (flatCoordinates.size() != deltas.size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "displacement list shape mismatch"});
    }

    auto coordinates = CpuTensor2::Create({base.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    const auto& source = base.CoordinatesBohr();
    std::vector<std::array<double, 3>> expected;
    expected.reserve(base.AtomCount());

    for (std::size_t atom = 0; atom < base.AtomCount(); ++atom)
    {
        std::array<double, 3> row{};

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            row[axis] = source(atom, axis);
            (*coordinates)(atom, axis) = source(atom, axis);
        }

        expected.push_back(row);
    }

    for (std::size_t k = 0; k < flatCoordinates.size(); ++k)
    {
        const std::size_t flat = flatCoordinates[k];

        if (flat >= 3 * base.AtomCount())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "displaced coordinate out of range"});
        }

        (*coordinates)(flat / 3, flat % 3) += deltas[k];
        expected[flat / 3][flat % 3] += deltas[k];
    }

    coordinates->MarkHostDirty();
    auto displaced = qcx::molecule::Molecule::Create(
        base.Atoms(), std::move(*coordinates), base.Charge(), base.Multiplicity());

    if (!displaced.has_value())
    {
        return std::unexpected(displaced.error());
    }

    for (std::size_t atom = 0; atom < base.AtomCount(); ++atom)
    {
        if (displaced->Atoms()[atom].atomicNumber != base.Atoms()[atom].atomicNumber ||
            displaced->CoordinatesBohr()(atom, 0) != expected[atom][0] ||
            displaced->CoordinatesBohr()(atom, 1) != expected[atom][1] ||
            displaced->CoordinatesBohr()(atom, 2) != expected[atom][2])
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "the displaced geometry is not the base geometry with one row moved"});
        }
    }

    return displaced;
}

qcx::Result<qcx::molecule::Molecule> LowSymmetry(const Water& water) {
    std::array<std::size_t, 9> coordinates{};
    std::array<double, 9> shifts = kShifts;

    for (std::size_t index = 0; index < coordinates.size(); ++index)
    {
        coordinates[index] = index;
    }

    return MakeDisplaced(water.molecule, coordinates, shifts);
}

struct System {
    Water water;
    ShellPairList pairList;
    std::vector<MdShellInput> shells;
};

qcx::Result<System> MakeSystem(Water water) {
    auto pairList = qcx::integrals::BuildShellPairs(water.molecule, water.basis);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto shells = qcx::integrals::internal::FlattenShells(water.molecule, water.basis, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    return System{std::move(water), std::move(*pairList), std::move(*shells)};
}

MdEriDerivativeQuartet DerivativeQuartet(const System& system, const ShellQuartet& quartet) {
    const std::array<std::size_t, 4> indices = {quartet.i, quartet.j, quartet.k, quartet.l};
    MdEriDerivativeQuartet out;

    for (int slot = 0; slot < 4; ++slot)
    {
        const std::size_t index = indices[static_cast<std::size_t>(slot)];
        out.shells[static_cast<std::size_t>(slot)] = &system.shells[index];
        out.atoms[static_cast<std::size_t>(slot)] = system.pairList.shells[index].atomIndex;
    }

    return out;
}

std::vector<std::size_t> AllCoordinates(std::size_t atomCount) {
    std::vector<std::size_t> coordinates;

    for (std::size_t atom = 0; atom < atomCount; ++atom)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            coordinates.push_back(3 * atom + static_cast<std::size_t>(axis));
        }
    }

    return coordinates;
}

std::vector<std::size_t> AllCoordinatePairs(std::span<const std::size_t> coordinates) {
    std::vector<std::size_t> tuples;
    tuples.reserve(coordinates.size() * coordinates.size() * 2);

    for (const std::size_t first : coordinates)
    {
        for (const std::size_t second : coordinates)
        {
            tuples.push_back(first);
            tuples.push_back(second);
        }
    }

    return tuples;
}

struct BatchBlock {
    ShellQuartet quartet{};
    std::vector<double> values;
};

qcx::Result<BatchBlock> KernelBlock(const qcx::molecule::Molecule& molecule,
                                    const qcx::basisset::BasisSet& basisSet,
                                    const ShellQuartet& request,
                                    const TwoElectronKernel& kernel) {
    EriBatchOptions options;
    options.kernel = kernel;
    auto batch = qcx::integrals::ComputeEriBatch(molecule, basisSet, {request}, options);

    if (!batch.has_value())
    {
        return std::unexpected(batch.error());
    }

    if (batch->computed.size() != 1)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the engine did not evaluate the one quartet"});
    }

    return BatchBlock{batch->computed[0], std::move(batch->values)};
}

qcx::Result<std::vector<double>> DisplacedBlock(const System& system,
                                                const ShellQuartet& request,
                                                const BatchBlock& base,
                                                const TwoElectronKernel& kernel,
                                                std::span<const std::size_t> flatCoordinates,
                                                std::span<const double> deltas) {
    auto displaced = MakeDisplaced(system.water.molecule, flatCoordinates, deltas);

    if (!displaced.has_value())
    {
        return std::unexpected(displaced.error());
    }

    auto block = KernelBlock(*displaced, system.water.basis, request, kernel);

    if (!block.has_value())
    {
        return std::unexpected(block.error());
    }

    if (!(block->quartet == base.quartet))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the displaced geometry canonicalizes the quartet differently"});
    }

    return std::move(block->values);
}

qcx::Result<std::vector<double>> AnalyticValue(const System& system,
                                               const ShellQuartet& quartet,
                                               const MdEriKernel& kernel) {
    const MdEriDerivativeQuartet derivative = DerivativeQuartet(system, quartet);
    std::vector<double> block(qcx::integrals::internal::EriQuartetBlockElements(derivative), 0.0);
    MdEriDerivativeScratch scratch;
    qcx::integrals::internal::BuildEriQuartetValue(derivative, 0, block, scratch, &kernel);
    return block;
}

qcx::Result<std::vector<double>> AnalyticDerivatives(const System& system,
                                                     const ShellQuartet& quartet,
                                                     int order,
                                                     std::span<const std::size_t> coordinates,
                                                     const MdEriKernel& kernel) {
    const MdEriDerivativeQuartet derivative = DerivativeQuartet(system, quartet);
    std::vector<double> block(
        qcx::integrals::internal::MdEriDerivativeBlockCount(derivative, order, coordinates.size()),
        0.0);
    MdEriDerivativeScratch scratch;
    auto built = qcx::integrals::internal::BuildEriQuartetDerivative(
        derivative, order, coordinates, block, scratch, system.water.molecule.AtomCount(), &kernel);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    return block;
}

qcx::Result<std::vector<ShellQuartet>> Families(const System& system) {
    std::vector<std::size_t> hydrogenS;
    std::size_t oxygenP = system.pairList.shells.size();

    for (std::size_t atom = 0; atom < system.water.molecule.AtomCount(); ++atom)
    {
        const int atomicNumber = system.water.molecule.Atoms()[atom].atomicNumber;

        for (std::size_t shell = 0; shell < system.pairList.shells.size(); ++shell)
        {
            const qcx::integrals::ShellInfo& info = system.pairList.shells[shell];

            if (info.atomIndex != atom)
            {
                continue;
            }

            if (atomicNumber == 1 && info.angularMomentum == 0 && hydrogenS.size() < 2)
            {
                hydrogenS.push_back(shell);
            } else if (atomicNumber == 8 && info.angularMomentum == 1 &&
                       oxygenP == system.pairList.shells.size())
            { oxygenP = shell; }
        }
    }

    if (hydrogenS.size() != 2 || oxygenP == system.pairList.shells.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the STO-3G water fixture lacks the s/p shells"});
    }

    return std::vector<ShellQuartet>{
        ShellQuartet{hydrogenS[0], hydrogenS[1], hydrogenS[0], hydrogenS[1]},
        ShellQuartet{oxygenP, hydrogenS[0], oxygenP, hydrogenS[1]}};
}

std::vector<std::size_t> OxygenSQuartet(const System& system) {
    std::vector<std::size_t> oxygenS;

    for (std::size_t atom = 0; atom < system.water.molecule.AtomCount(); ++atom)
    {
        if (system.water.molecule.Atoms()[atom].atomicNumber != 8)
        {
            continue;
        }

        for (std::size_t shell = 0; shell < system.pairList.shells.size(); ++shell)
        {
            const qcx::integrals::ShellInfo& info = system.pairList.shells[shell];

            if (info.atomIndex == atom && info.angularMomentum == 0)
            {
                oxygenS.push_back(shell);
            }
        }
    }

    return oxygenS;
}

double WorstDeviation(std::span<const double> left, std::span<const double> right) {
    double worst = 0.0;

    for (std::size_t i = 0; i < left.size(); ++i)
    {
        worst = std::max(worst, std::abs(left[i] - right[i]));
    }

    return worst;
}

double LargestValue(std::span<const double> values) {
    double largest = 0.0;

    for (const double value : values)
    {
        largest = std::max(largest, std::abs(value));
    }

    return largest;
}

TwoElectronKernel CamKernel() {
    auto kernel = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    return std::move(*kernel);
}

TwoElectronKernel ShortRangeKernel() {
    auto kernel = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 0.33}});
    return std::move(*kernel);
}

TEST(AttenuatedEriDerivativeTest, StableKappaAndAdmissionBounds) {
    const double rho = 0.7;
    const double omega = 0.33;
    const double expected = omega * omega / (omega * omega + rho);
    EXPECT_NEAR(qcx::integrals::internal::StableKappa(rho, omega), expected, 1e-15);
    EXPECT_EQ(qcx::integrals::internal::StableKappa(1.0, 1e200), 1.0);
    EXPECT_TRUE(std::isfinite(qcx::integrals::internal::StableKappa(1.0, 1e-200)));

    auto overflow = TwoElectronKernel::Create({KernelTerm{KernelKind::kCoulomb, 1.0e308, 0.0},
                                               KernelTerm{KernelKind::kErf, 1.0e308, 0.33}});
    EXPECT_FALSE(overflow.has_value());
}

TEST(AttenuatedEriDerivativeTest, KernelValueBlocksMatchTheBatchEngine) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto shifted = LowSymmetry(*water);
    ASSERT_TRUE(shifted.has_value()) << shifted.error().message;
    auto system = MakeSystem(Water{std::move(*shifted), water->basis});
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto families = Families(*system);
    ASSERT_TRUE(families.has_value()) << families.error().message;

    const std::array<TwoElectronKernel, 3> kernels = {
        CamKernel(),
        ShortRangeKernel(),
        std::move(*TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.33}}))};
    const std::array<std::string, 3> names = {"cam", "short-range", "erf-only"};

    for (std::size_t k = 0; k < kernels.size(); ++k)
    {
        auto admitted = qcx::integrals::internal::MakeMdEriKernel(kernels[k]);
        ASSERT_TRUE(admitted.has_value()) << admitted.error().message;

        for (const ShellQuartet& request : *families)
        {
            auto batch =
                KernelBlock(system->water.molecule, system->water.basis, request, kernels[k]);
            ASSERT_TRUE(batch.has_value()) << batch.error().message;
            auto analytic = AnalyticValue(*system, batch->quartet, *admitted);
            ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
            ASSERT_EQ(analytic->size(), batch->values.size());
            const double scale = std::max(1.0, LargestValue(batch->values));
            EXPECT_LE(WorstDeviation(*analytic, batch->values), kValueTolerance * scale)
                << names[k];
        }
    }
}

TEST(AttenuatedEriDerivativeTest, DerivativeBlocksAreLinearInTheKernelChannels) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto shifted = LowSymmetry(*water);
    ASSERT_TRUE(shifted.has_value()) << shifted.error().message;
    auto system = MakeSystem(Water{std::move(*shifted), water->basis});
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto families = Families(*system);
    ASSERT_TRUE(families.has_value()) << families.error().message;

    auto cam = qcx::integrals::internal::MakeMdEriKernel(CamKernel());
    auto coulomb = qcx::integrals::internal::MakeMdEriKernel(TwoElectronKernel::Coulomb());
    auto erf = qcx::integrals::internal::MakeMdEriKernel(
        std::move(*TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.33}})));
    ASSERT_TRUE(cam.has_value() && coulomb.has_value() && erf.has_value());

    const std::vector<std::size_t> coordinates = AllCoordinates(3);

    for (const ShellQuartet& request : *families)
    {
        auto base = KernelBlock(system->water.molecule, system->water.basis, request, CamKernel());
        ASSERT_TRUE(base.has_value()) << base.error().message;

        for (int order : {1, 2})
        {
            const std::vector<std::size_t> tuples =
                order == 1 ? coordinates : AllCoordinatePairs(coordinates);
            auto combined = AnalyticDerivatives(*system, base->quartet, order, tuples, *cam);
            auto coulombBlock =
                AnalyticDerivatives(*system, base->quartet, order, tuples, *coulomb);
            auto erfBlock = AnalyticDerivatives(*system, base->quartet, order, tuples, *erf);
            ASSERT_TRUE(combined.has_value() && coulombBlock.has_value() && erfBlock.has_value());

            for (std::size_t i = 0; i < combined->size(); ++i)
            {
                const double expected = 0.19 * (*coulombBlock)[i] + 0.46 * (*erfBlock)[i];
                EXPECT_NEAR((*combined)[i], expected, kChannelTolerance)
                    << "order " << order << " element " << i;
            }
        }
    }
}

TEST(AttenuatedEriDerivativeTest, FirstDerivativesMatchFivePointFiniteDifferences) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto shifted = LowSymmetry(*water);
    ASSERT_TRUE(shifted.has_value()) << shifted.error().message;
    auto system = MakeSystem(Water{std::move(*shifted), water->basis});
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto families = Families(*system);
    ASSERT_TRUE(families.has_value()) << families.error().message;

    const std::array<TwoElectronKernel, 2> kernels = {CamKernel(), ShortRangeKernel()};
    const std::vector<std::size_t> coordinates = AllCoordinates(3);

    for (const TwoElectronKernel& kernel : kernels)
    {
        auto admitted = qcx::integrals::internal::MakeMdEriKernel(kernel);
        ASSERT_TRUE(admitted.has_value()) << admitted.error().message;

        for (const ShellQuartet& request : *families)
        {
            auto reference =
                KernelBlock(system->water.molecule, system->water.basis, request, kernel);
            ASSERT_TRUE(reference.has_value()) << reference.error().message;
            auto analytic =
                AnalyticDerivatives(*system, reference->quartet, 1, coordinates, *admitted);
            ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

            const std::size_t elements = reference->values.size();

            for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
            {
                const std::size_t flat = coordinates[tuple];
                const std::array<std::size_t, 1> one = {flat};
                const std::array<double, 1> plus = {kFirstStep};
                const std::array<double, 1> minus = {-kFirstStep};
                const std::array<double, 1> plus2 = {2.0 * kFirstStep};
                const std::array<double, 1> minus2 = {-2.0 * kFirstStep};
                auto forward = DisplacedBlock(*system, request, *reference, kernel, one, plus);
                auto backward = DisplacedBlock(*system, request, *reference, kernel, one, minus);
                auto forward2 = DisplacedBlock(*system, request, *reference, kernel, one, plus2);
                auto backward2 = DisplacedBlock(*system, request, *reference, kernel, one, minus2);
                ASSERT_TRUE(forward.has_value() && backward.has_value() && forward2.has_value() &&
                            backward2.has_value());

                double worst = 0.0;

                for (std::size_t element = 0; element < elements; ++element)
                {
                    const double difference = ((*backward2)[element] - 8.0 * (*backward)[element] +
                                               8.0 * (*forward)[element] - (*forward2)[element]) /
                                              (12.0 * kFirstStep);
                    worst = std::max(
                        worst, std::abs((*analytic)[tuple * elements + element] - difference));
                }

                EXPECT_LE(worst, kFirstTolerance) << "coordinate " << flat;
            }
        }
    }
}

TEST(AttenuatedEriDerivativeTest, SecondDerivativesMatchFiniteDifferences) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto shifted = LowSymmetry(*water);
    ASSERT_TRUE(shifted.has_value()) << shifted.error().message;
    auto system = MakeSystem(Water{std::move(*shifted), water->basis});
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto families = Families(*system);
    ASSERT_TRUE(families.has_value()) << families.error().message;

    const TwoElectronKernel kernel = CamKernel();
    auto admitted = qcx::integrals::internal::MakeMdEriKernel(kernel);
    ASSERT_TRUE(admitted.has_value()) << admitted.error().message;

    const ShellQuartet& request = families->front();
    auto reference = KernelBlock(system->water.molecule, system->water.basis, request, kernel);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::vector<std::size_t> coordinates = AllCoordinates(3);
    std::vector<std::size_t> tuples;

    for (const std::size_t first : coordinates)
    {
        for (const std::size_t second : coordinates)
        {
            tuples.push_back(first);
            tuples.push_back(second);
        }
    }

    auto analytic = AnalyticDerivatives(*system, reference->quartet, 2, tuples, *admitted);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

    const std::size_t elements = reference->values.size();

    for (std::size_t tuple = 0; tuple < tuples.size() / 2; ++tuple)
    {
        const std::size_t first = tuples[2 * tuple];
        const std::size_t second = tuples[2 * tuple + 1];
        double worst = 0.0;

        if (first == second)
        {
            const std::array<std::size_t, 1> one = {first};
            const std::array<double, 1> plus = {kSecondStep};
            const std::array<double, 1> minus = {-kSecondStep};
            const std::array<double, 1> plus2 = {2.0 * kSecondStep};
            const std::array<double, 1> minus2 = {-2.0 * kSecondStep};
            auto p1 = DisplacedBlock(*system, request, *reference, kernel, one, plus);
            auto m1 = DisplacedBlock(*system, request, *reference, kernel, one, minus);
            auto p2 = DisplacedBlock(*system, request, *reference, kernel, one, plus2);
            auto m2 = DisplacedBlock(*system, request, *reference, kernel, one, minus2);
            ASSERT_TRUE(p1.has_value() && m1.has_value() && p2.has_value() && m2.has_value());

            for (std::size_t element = 0; element < elements; ++element)
            {
                const double difference =
                    (-(*p2)[element] + 16.0 * (*p1)[element] - 30.0 * reference->values[element] +
                     16.0 * (*m1)[element] - (*m2)[element]) /
                    (12.0 * kSecondStep * kSecondStep);
                worst =
                    std::max(worst, std::abs((*analytic)[tuple * elements + element] - difference));
            }
        } else
        {
            const std::array<std::size_t, 2> two = {first, second};
            const std::array<double, 2> pp = {kSecondStep, kSecondStep};
            const std::array<double, 2> pm = {kSecondStep, -kSecondStep};
            const std::array<double, 2> mp = {-kSecondStep, kSecondStep};
            const std::array<double, 2> mm = {-kSecondStep, -kSecondStep};
            auto ppBlock = DisplacedBlock(*system, request, *reference, kernel, two, pp);
            auto pmBlock = DisplacedBlock(*system, request, *reference, kernel, two, pm);
            auto mpBlock = DisplacedBlock(*system, request, *reference, kernel, two, mp);
            auto mmBlock = DisplacedBlock(*system, request, *reference, kernel, two, mm);
            ASSERT_TRUE(ppBlock.has_value() && pmBlock.has_value() && mpBlock.has_value() &&
                        mmBlock.has_value());

            for (std::size_t element = 0; element < elements; ++element)
            {
                const double difference = ((*ppBlock)[element] - (*pmBlock)[element] -
                                           (*mpBlock)[element] + (*mmBlock)[element]) /
                                          (4.0 * kSecondStep * kSecondStep);
                worst =
                    std::max(worst, std::abs((*analytic)[tuple * elements + element] - difference));
            }
        }

        EXPECT_LE(worst, kSecondTolerance) << "tuple " << first << "," << second;
    }
}

TEST(AttenuatedEriDerivativeTest, SingleRecurrenceTableMatchesDualChannel) {
    const std::array<MdEriKernel, 4> kernels = {
        MdEriKernel{0.19, 0.46, 0.33},
        MdEriKernel{1.0, -1.0, 0.33},
        MdEriKernel{0.0, 1.0, 0.33},
        MdEriKernel{0.5, -0.2, 0.33},
    };
    const std::array<double, 2> muValues = {0.07, 3.0};
    const std::array<double, 3> omegaValues = {1e-3, 0.33, 10.0};
    const std::array<double, 3> rValues = {0.0, 0.7, 6.0};

    std::vector<double> dual;
    std::vector<double> single;
    std::vector<double> coulombReference;
    std::vector<double> erfReference;
    std::vector<double> sliceA;
    std::vector<double> sliceB;
    std::vector<double> seeds;
    std::vector<double> seedsErf;
    std::vector<double> kernelErf;

    for (const MdEriKernel& templateKernel : kernels)
    {
        for (const double mu : muValues)
        {
            for (const double omega : omegaValues)
            {
                MdEriKernel kernel = templateKernel;
                kernel.omega = omega;

                for (const double radius : rValues)
                {
                    const std::array<double, 3> dP = {radius, 0.0, 0.0};
                    const MdEriKernel coulombDescriptor{1.0, 0.0, 0.0};
                    const MdEriKernel erfDescriptor{0.0, 1.0, omega};

                    for (int lMax = 0; lMax <= 12; ++lMax)
                    {
                        qcx::integrals::internal::BuildEriKernel(
                            lMax, mu, dP, kernel, dual, sliceA, sliceB, seeds, seedsErf, kernelErf);
                        qcx::integrals::internal::BuildEriKernelSingleRecurrence(
                            lMax, mu, dP, kernel, single, sliceA, sliceB, seeds, seedsErf);
                        qcx::integrals::internal::BuildEriKernel(lMax,
                                                                 mu,
                                                                 dP,
                                                                 coulombDescriptor,
                                                                 coulombReference,
                                                                 sliceA,
                                                                 sliceB,
                                                                 seeds,
                                                                 seedsErf,
                                                                 kernelErf);
                        qcx::integrals::internal::BuildEriKernel(lMax,
                                                                 mu,
                                                                 dP,
                                                                 erfDescriptor,
                                                                 erfReference,
                                                                 sliceA,
                                                                 sliceB,
                                                                 seeds,
                                                                 seedsErf,
                                                                 kernelErf);
                        const double scale = std::max(
                            1e-300,
                            std::abs(kernel.fullCoulomb) * LargestValue(coulombReference) +
                                std::abs(kernel.erfCoefficient) * LargestValue(erfReference));
                        EXPECT_LE(WorstDeviation(single, dual), 1e-10 * scale)
                            << "lMax " << lMax << " mu " << mu << " omega " << omega << " R "
                            << radius;
                    }
                }
            }
        }
    }
}

TEST(AttenuatedEriDerivativeTest, PureCoulombKernelKeepsTheLegacyBits) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto system = MakeSystem(std::move(*water));
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto families = Families(*system);
    ASSERT_TRUE(families.has_value()) << families.error().message;
    auto descriptor = qcx::integrals::internal::MakeMdEriKernel(TwoElectronKernel::Coulomb());
    ASSERT_TRUE(descriptor.has_value()) << descriptor.error().message;

    const ShellQuartet& request = families->front();
    auto reference = KernelBlock(
        system->water.molecule, system->water.basis, request, TwoElectronKernel::Coulomb());
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::vector<std::size_t> coordinates = AllCoordinates(3);
    const std::vector<std::size_t> secondCoordinates = AllCoordinatePairs(coordinates);

    auto legacyValue = AnalyticValue(*system, reference->quartet, MdEriKernel{});
    auto kernelValue = AnalyticValue(*system, reference->quartet, *descriptor);
    auto legacyFirst =
        AnalyticDerivatives(*system, reference->quartet, 1, coordinates, MdEriKernel{});
    auto kernelFirst =
        AnalyticDerivatives(*system, reference->quartet, 1, coordinates, *descriptor);
    auto legacySecond =
        AnalyticDerivatives(*system, reference->quartet, 2, secondCoordinates, MdEriKernel{});
    auto kernelSecond =
        AnalyticDerivatives(*system, reference->quartet, 2, secondCoordinates, *descriptor);
    ASSERT_TRUE(legacyValue.has_value() && kernelValue.has_value() && legacyFirst.has_value() &&
                kernelFirst.has_value() && legacySecond.has_value() && kernelSecond.has_value());
    ASSERT_EQ(legacyValue->size(), kernelValue->size());

    for (std::size_t i = 0; i < legacyValue->size(); ++i)
    {
        EXPECT_EQ((*legacyValue)[i], (*kernelValue)[i]);
    }

    for (std::size_t i = 0; i < legacyFirst->size(); ++i)
    {
        EXPECT_EQ((*legacyFirst)[i], (*kernelFirst)[i]);
    }

    for (std::size_t i = 0; i < legacySecond->size(); ++i)
    {
        EXPECT_EQ((*legacySecond)[i], (*kernelSecond)[i]);
    }
}

TEST(AttenuatedEriDerivativeTest, OneCentreQuartetTranslationDerivativeIsZero) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto system = MakeSystem(std::move(*water));
    ASSERT_TRUE(system.has_value()) << system.error().message;
    const std::vector<std::size_t> oxygenS = OxygenSQuartet(*system);
    ASSERT_GE(oxygenS.size(), 2u);
    const ShellQuartet quartet{oxygenS[0], oxygenS[1], oxygenS[0], oxygenS[1]};
    auto descriptor = qcx::integrals::internal::MakeMdEriKernel(CamKernel());
    ASSERT_TRUE(descriptor.has_value()) << descriptor.error().message;

    std::vector<std::size_t> coordinates;
    const std::size_t oxygen = system->pairList.shells[oxygenS[0]].atomIndex;

    for (int axis = 0; axis < 3; ++axis)
    {
        coordinates.push_back(3 * oxygen + static_cast<std::size_t>(axis));
    }

    std::vector<std::size_t> secondCoordinates;

    for (const std::size_t coordinate : coordinates)
    {
        secondCoordinates.push_back(coordinate);
        secondCoordinates.push_back(coordinate);
    }

    auto first = AnalyticDerivatives(*system, quartet, 1, coordinates, *descriptor);
    auto second = AnalyticDerivatives(*system, quartet, 2, secondCoordinates, *descriptor);
    ASSERT_TRUE(first.has_value() && second.has_value());

    for (const double value : *first)
    {
        EXPECT_LE(std::abs(value), 1e-14);
    }

    for (const double value : *second)
    {
        EXPECT_LE(std::abs(value), 1e-14);
    }
}

} // namespace
