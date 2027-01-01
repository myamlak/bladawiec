// The range-separated exact-exchange validation ladder against PySCF: the
// fixed-density layers (overlap/core, J, K channels, pointwise XC, integrated
// XC) on water/aug-cc-pVDZ, the open-shell CH3/cc-pVDZ and long-range
// He2/aug-cc-pVDZ exchange checks, two negative controls, and the
// Fock-is-the-energy-derivative check. The reference values are stored
// fixtures generated with PySCF fed the qcx basis files and the excgrid grid
// points (see driver/tests/data/rsh_*_pyscf.csv); the comparison layers are
// the validation protocol: layer 0 S/H/nuclear at 1e-12, layer 1 J and layer 2
// K at 1e-11 (energy 1e-10), layer 3 pointwise XC relative 1e-12 + 1e-15/rho
// for rho > 1e-8 (the SR-B88 regulariser's measured guard term), layer 4
// electron count/E_xc/V_xc at 1e-11/1e-10/1e-10, layer 5 total energy at
// 1e-8 Eh. Largest qcx basis exponents in the oracle files: aug-cc-pvdz
// H 13.01, O 11720.0, He 38.36; cc-pvdz C 6665.0, H 13.01.

#include "h2o_ccpvdz.hpp"
#include "internal/ks_composition.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/molecule/molecule.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::AccuracyPreset;
using qcx::integrals::DensitySymmetry;
using qcx::integrals::DirectJkFockBuilder;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::JkRequest;
using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::TwoElectronKernel;
using qcx::testing::ToMatrix;
using qcx::testing::ToTensor;

struct PointSample {
    double rhoA = 0.0;
    double rhoB = 0.0;
    double sigmaAA = 0.0;
    double sigmaAB = 0.0;
    double sigmaBB = 0.0;
    double exc = 0.0;
    double vrhoA = 0.0;
    double vrhoB = 0.0;
    double vsigmaAA = 0.0;
    double vsigmaAB = 0.0;
    double vsigmaBB = 0.0;
};

struct Fixture {
    std::map<std::string, double> scalars;
    std::map<std::string, Eigen::MatrixXd> matrices;
    std::vector<PointSample> samples;
};

std::vector<std::string> SplitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream stream(line);

    while (std::getline(stream, field, ','))
    {
        fields.push_back(field);
    }

    return fields;
}

std::optional<Fixture> LoadFixture(const std::string& filename) {
    const std::filesystem::path path =
        std::filesystem::path(QcxSourceDir) / "driver" / "tests" / "data" / filename;
    std::ifstream input(path);

    if (!input)
    {
        return std::nullopt;
    }

    Fixture fixture;
    std::map<std::string, std::vector<std::tuple<int, int, double>>> entries;
    std::string line;

    while (std::getline(input, line))
    {
        if (line.empty() || line[0] == '#')
        {
            continue;
        }

        const std::vector<std::string> fields = SplitCsv(line);

        if (fields[0] == "scalar" && fields.size() == 3)
        {
            fixture.scalars[fields[1]] = std::stod(fields[2]);
        } else if (fields[0] == "matrix" && fields.size() == 5)
        {
            entries[fields[1]].emplace_back(
                std::stoi(fields[2]), std::stoi(fields[3]), std::stod(fields[4]));
        } else if (fields[0] == "sample" && fields.size() == 12)
        {
            PointSample sample;
            sample.rhoA = std::stod(fields[1]);
            sample.rhoB = std::stod(fields[2]);
            sample.sigmaAA = std::stod(fields[3]);
            sample.sigmaAB = std::stod(fields[4]);
            sample.sigmaBB = std::stod(fields[5]);
            sample.exc = std::stod(fields[6]);
            sample.vrhoA = std::stod(fields[7]);
            sample.vrhoB = std::stod(fields[8]);
            sample.vsigmaAA = std::stod(fields[9]);
            sample.vsigmaAB = std::stod(fields[10]);
            sample.vsigmaBB = std::stod(fields[11]);
            fixture.samples.push_back(sample);
        }
    }

    for (const auto& [name, values] : entries)
    {
        int size = 0;

        for (const auto& [row, col, value] : values)
        {
            size = std::max(size, std::max(row, col) + 1);
        }

        Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(size, size);

        for (const auto& [row, col, value] : values)
        {
            matrix(row, col) = value;
        }

        fixture.matrices[name] = matrix;
    }

    return fixture;
}

const std::string& FixtureFile(const std::string& name) {
    static const std::string prefix = "rsh_";
    static const std::string suffix = "_pyscf.csv";
    static std::map<std::string, std::string> cache;
    auto it = cache.find(name);

    if (it == cache.end())
    {
        it = cache.emplace(name, prefix + name + suffix).first;
    }

    return it->second;
}

qcx::Result<qcx::basisset::BasisSet> LoadBasis(std::string_view name,
                                               std::initializer_list<int> elements) {
    const std::filesystem::path root(QcxSourceDir);
    const std::vector<int> z(elements);
    return qcx::basisset::ParseNwchemDirectoryFiltered(
        (root / "data" / "basis" / std::string(name)).string(), z);
}

qcx::Result<qcx::molecule::Molecule> MakeCh3Molecule() {
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({4, 3});
    constexpr double kSqrt3 = 1.7320508075688772935274463415059;
    (*coordinates)(0, 0) = 0.0;
    (*coordinates)(0, 1) = 0.0;
    (*coordinates)(0, 2) = 0.0;
    (*coordinates)(1, 0) = 2.0;
    (*coordinates)(1, 1) = 0.0;
    (*coordinates)(1, 2) = 0.0;
    (*coordinates)(2, 0) = -1.0;
    (*coordinates)(2, 1) = kSqrt3;
    (*coordinates)(2, 2) = 0.0;
    (*coordinates)(3, 0) = -1.0;
    (*coordinates)(3, 1) = -kSqrt3;
    (*coordinates)(3, 2) = 0.0;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        std::vector<qcx::molecule::Atom>{
            {"C", 6, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}},
        std::move(*coordinates),
        0,
        2);
}

qcx::Result<qcx::molecule::Molecule> MakeHe2Molecule() {
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({2, 3});
    (*coordinates)(0, 0) = 0.0;
    (*coordinates)(0, 1) = 0.0;
    (*coordinates)(0, 2) = 0.0;
    (*coordinates)(1, 0) = 0.0;
    (*coordinates)(1, 1) = 0.0;
    (*coordinates)(1, 2) = 10.0;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        std::vector<qcx::molecule::Atom>{{"He", 2, 0.0}, {"He", 2, 0.0}},
        std::move(*coordinates),
        0,
        1);
}

qcx::Result<DirectJkFockBuilder> MakeBuilder(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basis,
                                             AccuracyPreset accuracy) {
    auto pairList = qcx::integrals::BuildShellPairs(molecule, basis);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    const std::size_t n = pairList->functionCount;
    auto zero =
        ToTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));

    if (!zero.has_value())
    {
        return std::unexpected(zero.error());
    }

    FockBuildOptions options;
    options.accuracy = accuracy;
    options.maxParallelChunks = 1;
    options.useCertifiedMixedPrecision = false;
    return DirectJkFockBuilder::Create(molecule, basis, *zero, options);
}

qcx::Result<Eigen::MatrixXd> BuildJ(const DirectJkFockBuilder& builder, const CpuTensor2& density) {
    const JkRequest request{&density, DensitySymmetry::kSymmetric, true, false};
    auto built = builder.BuildJkMany(std::span<const JkRequest>(&request, 1));

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    if (!built->matrices[0].coulomb.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "BuildJkMany returned no J"});
    }

    return ToMatrix(*built->matrices[0].coulomb);
}

qcx::Result<Eigen::MatrixXd> BuildK(const DirectJkFockBuilder& builder,
                                    const CpuTensor2& density,
                                    const TwoElectronKernel& kernel) {
    const JkRequest request{&density, DensitySymmetry::kSymmetric, false, true};
    auto built = builder.BuildJkMany(std::span<const JkRequest>(&request, 1), &kernel);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    if (!built->matrices[0].exchange.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "BuildJkMany returned no K"});
    }

    return ToMatrix(*built->matrices[0].exchange);
}

TwoElectronKernel MakeKernel(std::vector<KernelTerm> terms) {
    auto kernel = TwoElectronKernel::Create(std::move(terms));
    EXPECT_TRUE(kernel.has_value());
    return kernel.has_value() ? std::move(*kernel) : TwoElectronKernel::Coulomb();
}

const Eigen::MatrixXd& MatrixOf(const Fixture& fixture, const std::string& name) {
    static const Eigen::MatrixXd empty;
    auto it = fixture.matrices.find(name);

    if (it == fixture.matrices.end())
    {
        return empty;
    }

    return it->second;
}

double ScalarOf(const Fixture& fixture, const std::string& name) {
    auto it = fixture.scalars.find(name);
    return it == fixture.scalars.end() ? 0.0 : it->second;
}

std::filesystem::path TempInputPath(std::string_view tag) {
    static int counter = 0;
    return std::filesystem::temp_directory_path() /
           ("qcx-rsh-val-" + std::string(tag) + "-" + std::to_string(counter++) + ".toml");
}

qcx::Result<qcx::driver::RunOutcome> RunToml(std::string_view tag, std::string_view text) {
    const std::filesystem::path path = TempInputPath(tag);
    {
        std::ofstream stream(path, std::ios::out | std::ios::binary | std::ios::trunc);

        if (!stream)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kIOError, "cannot write " + path.string()});
        }

        stream << text;
    }

    auto input = qcx::io::ParseRunInputFile(path);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

    if (!input.has_value())
    {
        return std::unexpected(input.error());
    }

    const auto validation = qcx::io::ValidateInput(*input);

    if (!validation.IsValid())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "validation: " + validation.issues.front()});
    }

    return qcx::driver::RunDriverOutcome(*input);
}

std::string WaterAugCcpvdzToml() {
    return R"(
[molecule]
charge = 0
multiplicity = 1
units = "bohr"
atoms = [
    ["O", 0.0, 0.0, 0.0],
    ["H", 1.430428808474167, 1.107157044080814, 0.0],
    ["H", -1.430428808474167, 1.107157044080814, 0.0],
]
[basis]
orbital = "aug-cc-pvdz"
[method]
type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
)";
}

std::string Ch3CcpvdzToml() {
    return R"(
[molecule]
charge = 0
multiplicity = 2
units = "bohr"
atoms = [
    ["C", 0.0, 0.0, 0.0],
    ["H", 2.0, 0.0, 0.0],
    ["H", -1.0, 1.7320508075688772935, 0.0],
    ["H", -1.0, -1.7320508075688772935, 0.0],
]
[basis]
orbital = "cc-pvdz"
[method]
type = "uks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
)";
}

TEST(RshValidationTest, WaterAugCcpvdzMatchesPyscfLayers0To4) {
    const auto fixture = LoadFixture(FixtureFile("water_aug_ccpvdz"));
    ASSERT_TRUE(fixture.has_value());
    auto molecule = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = LoadBasis("aug-cc-pvdz", {1, 8});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value() && kinetic.has_value() && nuclear.has_value());

    const Eigen::MatrixXd core = ToMatrix(*kinetic) + ToMatrix(*nuclear);
    const Eigen::MatrixXd& refS = MatrixOf(*fixture, "S");
    const Eigen::MatrixXd& refH = MatrixOf(*fixture, "H");
    const auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value());
    const std::size_t n = pairList->functionCount;
    ASSERT_EQ(refS.rows(), static_cast<Eigen::Index>(n));

    EXPECT_LE((ToMatrix(*overlap) - refS).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LE((core - refH).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(
        qcx::molecule::NuclearRepulsionEnergy(*molecule), ScalarOf(*fixture, "nuclear"), 1e-12);

    auto builder = MakeBuilder(*molecule, *basis, AccuracyPreset::kTight);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    const Eigen::MatrixXd& D = MatrixOf(*fixture, "D");
    const auto dtensor = ToTensor(D);
    ASSERT_TRUE(dtensor.has_value());

    auto j = BuildJ(*builder, *dtensor);
    ASSERT_TRUE(j.has_value()) << j.error().message;
    EXPECT_LE((*j - MatrixOf(*fixture, "J")).cwiseAbs().maxCoeff(), 1e-11);

    const TwoElectronKernel coulomb = TwoElectronKernel::Coulomb();
    const TwoElectronKernel erf = MakeKernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    const TwoElectronKernel cam = MakeKernel(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});

    auto kc = BuildK(*builder, *dtensor, coulomb);
    auto klr = BuildK(*builder, *dtensor, erf);
    auto kw = BuildK(*builder, *dtensor, cam);
    ASSERT_TRUE(kc.has_value() && klr.has_value() && kw.has_value());
    EXPECT_LE((*kc - MatrixOf(*fixture, "Kc")).cwiseAbs().maxCoeff(), 1e-11);
    EXPECT_LE((*klr - MatrixOf(*fixture, "Klr")).cwiseAbs().maxCoeff(), 1e-11);
    const Eigen::MatrixXd pyWeighted =
        0.19 * MatrixOf(*fixture, "Kc") + 0.46 * MatrixOf(*fixture, "Klr");
    EXPECT_LE((*kw - pyWeighted).cwiseAbs().maxCoeff(), 1e-11);
    const double qcxExchange = -0.25 * (D.cwiseProduct(*kw)).sum();
    EXPECT_NEAR(qcxExchange, ScalarOf(*fixture, "eexact"), 1e-10);

    // Layer 4: the integrated semilocal XC and the electron count on the
    // same grid points and density.
    auto engine = qcx::grid::XcGridEngine::Create(*molecule,
                                                  *basis,
                                                  "cam_b3lyp",
                                                  qcx::grid::XcGridSettings{},
                                                  qcx::grid::XcSymmetry{},
                                                  excgrid::ConsumerSupport{true});
    ASSERT_TRUE(engine.has_value()) << engine.error().message;
    auto evaluation = engine->EvaluateClosedShell(D);
    ASSERT_TRUE(evaluation.has_value()) << evaluation.error().message;
    EXPECT_NEAR(evaluation->energy, ScalarOf(*fixture, "excx"), 1e-10);
    const Eigen::MatrixXd restrictedPotential =
        0.5 * (evaluation->potentialAlpha + evaluation->potentialBeta);
    EXPECT_LE((restrictedPotential - MatrixOf(*fixture, "Vxc")).cwiseAbs().maxCoeff(), 1e-10);

    double electrons = 0.0;
    std::vector<double> values(n);

    for (const auto& block : engine->Grid().Blocks())
    {
        for (std::size_t p = 0; p < block.pointCount; ++p)
        {
            engine->Evaluator().Evaluate(block.points[p], values);
            const Eigen::Map<const Eigen::VectorXd> phi(values.data(),
                                                        static_cast<Eigen::Index>(n));
            const double rho = phi.dot(D * phi);
            electrons += block.weights[p] * rho;
        }
    }

    EXPECT_NEAR(electrons, ScalarOf(*fixture, "nelec"), 1e-11);
}

TEST(RshValidationTest, PointwiseXcMatchesPyscf) {
    const auto fixture = LoadFixture(FixtureFile("pointwise"));
    ASSERT_TRUE(fixture.has_value());
    ASSERT_FALSE(fixture->samples.empty());
    auto molecule = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("aug-cc-pvdz", {1, 8});
    ASSERT_TRUE(basis.has_value());
    auto engine = qcx::grid::XcGridEngine::Create(*molecule,
                                                  *basis,
                                                  "cam_b3lyp",
                                                  qcx::grid::XcGridSettings{},
                                                  qcx::grid::XcSymmetry{},
                                                  excgrid::ConsumerSupport{true});
    ASSERT_TRUE(engine.has_value()) << engine.error().message;
    const excgrid::XcFunctional& functional = engine->Functional();

    for (const PointSample& sample : fixture->samples)
    {
        excgrid::PointInputs inputs;
        inputs.Set(excgrid::Component::RhoA, sample.rhoA);
        inputs.Set(excgrid::Component::RhoB, sample.rhoB);
        inputs.Set(excgrid::Component::SigmaAa, sample.sigmaAA);
        inputs.Set(excgrid::Component::SigmaAb, sample.sigmaAB);
        inputs.Set(excgrid::Component::SigmaBb, sample.sigmaBB);
        excgrid::PointResult result;
        ASSERT_EQ(functional.EvaluatePoint(inputs, result), excgrid::KernelStatus::kOk);
        const double rhoTotal = sample.rhoA + sample.rhoB;

        if (rhoTotal <= 1e-8)
        {
            continue;
        }

        // Relative 1e-12 away from the density guard. The excgrid 0.30.0
        // SR-B88 kernel adds a 1e-16 regularizer to rho in its formulas, so
        // below rho ~ 1e-4 its pointwise derivative differs from Libxc by
        // about 1e-16/rho (measured worst ~5e-16/rho on the stored samples);
        // allow that measured guard term rather than weakening the floor.
        const double tolerance = 1e-12 + 1e-15 / rhoTotal;
        const auto relative = [](double actual, double expected) {
            return std::abs(actual - expected) / std::max(std::abs(expected), 1e-300);
        };
        EXPECT_LE(relative(result.exc, sample.exc), tolerance);
        EXPECT_LE(relative(result.first[excgrid::IndexOf(excgrid::Component::RhoA)], sample.vrhoA),
                  tolerance);
        EXPECT_LE(relative(result.first[excgrid::IndexOf(excgrid::Component::RhoB)], sample.vrhoB),
                  tolerance);
        EXPECT_LE(
            relative(result.first[excgrid::IndexOf(excgrid::Component::SigmaAa)], sample.vsigmaAA),
            tolerance);
        EXPECT_LE(
            relative(result.first[excgrid::IndexOf(excgrid::Component::SigmaAb)], sample.vsigmaAB),
            tolerance);
        EXPECT_LE(
            relative(result.first[excgrid::IndexOf(excgrid::Component::SigmaBb)], sample.vsigmaBB),
            tolerance);
    }
}

TEST(RshValidationTest, WaterAugCcpvdzTotalEnergyMatchesPyscf) {
    const auto fixture = LoadFixture(FixtureFile("water_aug_ccpvdz"));
    ASSERT_TRUE(fixture.has_value());
    auto outcome = RunToml("water-aug", WaterAugCcpvdzToml());
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    EXPECT_TRUE(outcome->result.converged);
    EXPECT_NEAR(outcome->result.totalEnergyHartree, ScalarOf(*fixture, "etotal"), 1e-8);
}

TEST(RshValidationTest, OpenShellCh3MatchesPyscfLayers2And5) {
    const auto fixture = LoadFixture(FixtureFile("ch3_ccpvdz"));
    ASSERT_TRUE(fixture.has_value());
    auto molecule = MakeCh3Molecule();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = LoadBasis("cc-pvdz", {1, 6});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto builder = MakeBuilder(*molecule, *basis, AccuracyPreset::kTight);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    const TwoElectronKernel coulomb = TwoElectronKernel::Coulomb();
    const TwoElectronKernel erf = MakeKernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    const TwoElectronKernel cam = MakeKernel(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});

    const Eigen::MatrixXd& Da = MatrixOf(*fixture, "Da");
    const Eigen::MatrixXd& Db = MatrixOf(*fixture, "Db");
    const auto da = ToTensor(Da);
    const auto db = ToTensor(Db);
    ASSERT_TRUE(da.has_value() && db.has_value());

    const struct SpinCase {
        const CpuTensor2* density;
        const char* kc;
        const char* klr;
    } cases[] = {{&*da, "Kca", "Klra"}, {&*db, "Kcb", "Klrb"}};

    double exchangeEnergy = 0.0;

    for (const SpinCase& spin : cases)
    {
        auto kc = BuildK(*builder, *spin.density, coulomb);
        auto klr = BuildK(*builder, *spin.density, erf);
        auto kw = BuildK(*builder, *spin.density, cam);
        ASSERT_TRUE(kc.has_value() && klr.has_value() && kw.has_value());
        EXPECT_LE((*kc - MatrixOf(*fixture, spin.kc)).cwiseAbs().maxCoeff(), 1e-11);
        EXPECT_LE((*klr - MatrixOf(*fixture, spin.klr)).cwiseAbs().maxCoeff(), 1e-11);
        const Eigen::MatrixXd pyWeighted =
            0.19 * MatrixOf(*fixture, spin.kc) + 0.46 * MatrixOf(*fixture, spin.klr);
        EXPECT_LE((*kw - pyWeighted).cwiseAbs().maxCoeff(), 1e-11);
        const Eigen::MatrixXd density = ToMatrix(*spin.density);
        exchangeEnergy -= 0.5 * (density.cwiseProduct(*kw)).sum();
    }

    EXPECT_NEAR(exchangeEnergy, ScalarOf(*fixture, "eexact"), 1e-10);

    auto outcome = RunToml("ch3", Ch3CcpvdzToml());
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    EXPECT_TRUE(outcome->result.converged);
    EXPECT_NEAR(outcome->result.totalEnergyHartree, ScalarOf(*fixture, "etotal"), 1e-8);
}

TEST(RshValidationTest, LongRangeHe2MatchesPyscfAtTheDefaultScreen) {
    const auto fixture = LoadFixture(FixtureFile("he2_aug_ccpvdz"));
    ASSERT_TRUE(fixture.has_value());
    auto molecule = MakeHe2Molecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("aug-cc-pvdz", {2});
    ASSERT_TRUE(basis.has_value());
    const Eigen::MatrixXd& D = MatrixOf(*fixture, "D");
    const auto dtensor = ToTensor(D);
    ASSERT_TRUE(dtensor.has_value());

    const TwoElectronKernel coulomb = TwoElectronKernel::Coulomb();
    const TwoElectronKernel erf = MakeKernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    const TwoElectronKernel cam = MakeKernel(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    const Eigen::MatrixXd pyWeighted =
        0.19 * MatrixOf(*fixture, "Kc") + 0.46 * MatrixOf(*fixture, "Klr");

    // The exactness layer runs at kTight (screening on, threshold 1e-12).
    // The production default kNormal (threshold 1e-10) is run alongside and
    // its element error must stay inside the screen's own band, 10 tau.
    {
        auto builder = MakeBuilder(*molecule, *basis, AccuracyPreset::kTight);
        ASSERT_TRUE(builder.has_value()) << builder.error().message;
        auto kc = BuildK(*builder, *dtensor, coulomb);
        auto klr = BuildK(*builder, *dtensor, erf);
        auto kw = BuildK(*builder, *dtensor, cam);
        ASSERT_TRUE(kc.has_value() && klr.has_value() && kw.has_value());
        EXPECT_LE((*kc - MatrixOf(*fixture, "Kc")).cwiseAbs().maxCoeff(), 1e-11);
        EXPECT_LE((*klr - MatrixOf(*fixture, "Klr")).cwiseAbs().maxCoeff(), 1e-11);
        EXPECT_LE((*kw - pyWeighted).cwiseAbs().maxCoeff(), 1e-11);
        const double qcxExchange = -0.25 * (D.cwiseProduct(*kw)).sum();
        EXPECT_NEAR(qcxExchange, ScalarOf(*fixture, "eexact"), 1e-10);
    }

    {
        auto builder = MakeBuilder(*molecule, *basis, AccuracyPreset::kNormal);
        ASSERT_TRUE(builder.has_value()) << builder.error().message;
        auto kw = BuildK(*builder, *dtensor, cam);
        ASSERT_TRUE(kw.has_value());
        const double tau = qcx::integrals::DensityThreshold(AccuracyPreset::kNormal);
        EXPECT_LE((*kw - pyWeighted).cwiseAbs().maxCoeff(), 10.0 * tau);
    }
}

TEST(RshValidationTest, RangeSeparatedNegativeControlsMissTheReference) {
    const auto fixture = LoadFixture(FixtureFile("water_aug_ccpvdz"));
    ASSERT_TRUE(fixture.has_value());
    auto molecule = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("aug-cc-pvdz", {1, 8});
    ASSERT_TRUE(basis.has_value());
    auto builder = MakeBuilder(*molecule, *basis, AccuracyPreset::kTight);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    const Eigen::MatrixXd& D = MatrixOf(*fixture, "D");
    const auto dtensor = ToTensor(D);
    ASSERT_TRUE(dtensor.has_value());

    const TwoElectronKernel coulomb = TwoElectronKernel::Coulomb();
    const TwoElectronKernel erf = MakeKernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    const TwoElectronKernel wrongOmega = MakeKernel(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.20}});
    auto kc = BuildK(*builder, *dtensor, coulomb);
    auto klr = BuildK(*builder, *dtensor, erf);
    auto kwrong = BuildK(*builder, *dtensor, wrongOmega);
    ASSERT_TRUE(kc.has_value() && klr.has_value() && kwrong.has_value());

    const double reference = ScalarOf(*fixture, "eexact");
    const Eigen::MatrixXd wrongSplit = 0.65 * *kc + 0.46 * *klr;
    const double splitEnergy = -0.25 * (D.cwiseProduct(wrongSplit)).sum();
    const double omegaEnergy = -0.25 * (D.cwiseProduct(*kwrong)).sum();
    EXPECT_GT(std::abs(splitEnergy - reference), 1e-6);
    EXPECT_GT(std::abs(omegaEnergy - reference), 1e-6);
}

TEST(RshValidationTest, ExchangeFockIsTheEnergyDerivative) {
    const auto fixture = LoadFixture(FixtureFile("water_aug_ccpvdz"));
    ASSERT_TRUE(fixture.has_value());
    auto molecule = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("aug-cc-pvdz", {1, 8});
    ASSERT_TRUE(basis.has_value());
    const Eigen::MatrixXd& D = MatrixOf(*fixture, "D");
    const std::size_t n = static_cast<std::size_t>(D.rows());
    auto builder = MakeBuilder(*molecule, *basis, AccuracyPreset::kTight);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    const TwoElectronKernel cam = MakeKernel(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    const Eigen::MatrixXd core = Eigen::MatrixXd::Zero(n, n);

    const qcx::driver::internal::HalfFockFn coulombHalf =
        [core](const Eigen::MatrixXd&) -> qcx::Result<Eigen::MatrixXd> { return core; };
    const qcx::driver::internal::HalfFockFn exchangeHalf =
        [&builder, &cam, &core](const Eigen::MatrixXd& rho) -> qcx::Result<Eigen::MatrixXd> {
        auto tensor = ToTensor(rho);

        if (!tensor.has_value())
        {
            return std::unexpected(tensor.error());
        }

        auto k = BuildK(*builder, *tensor, cam);

        if (!k.has_value())
        {
            return std::unexpected(k.error());
        }

        return Eigen::MatrixXd(core - *k);
    };
    const qcx::driver::internal::XcEvaluatorFn zeroXc =
        [n](const Eigen::MatrixXd&,
            const Eigen::MatrixXd&) -> qcx::Result<qcx::grid::XcEvaluation> {
        qcx::grid::XcEvaluation evaluation;
        evaluation.energy = 0.0;
        evaluation.potentialAlpha = Eigen::MatrixXd::Zero(n, n);
        evaluation.potentialBeta = Eigen::MatrixXd::Zero(n, n);
        return evaluation;
    };
    const auto seam = qcx::driver::internal::MakeRksSeam(
        coulombHalf, exchangeHalf, core, excgrid::ExactExchange{0.19, 0.46, 0.33}, zeroXc);
    ASSERT_TRUE(seam.has_value()) << seam.error().message;

    Eigen::MatrixXd X(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const double si = std::sin(0.37 * static_cast<double>(i * 13 + j * 7 + 1));
            const double sj = std::sin(0.37 * static_cast<double>(j * 13 + i * 7 + 1));
            X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = 0.5 * (si + sj);
        }
    }

    X /= X.norm();
    constexpr double h = 1e-4;
    auto contribution = [&seam](const Eigen::MatrixXd& density) {
        auto value = seam->contribution(density);
        EXPECT_TRUE(value.has_value());
        return value.has_value() ? *value : 0.0;
    };
    const double central = (contribution(D + h * X) - contribution(D - h * X)) / (2.0 * h);
    auto fock = seam->fock(D);
    ASSERT_TRUE(fock.has_value()) << fock.error().message;
    EXPECT_NEAR(central, fock->cwiseProduct(X).sum(), 1e-9);
}

} // namespace
