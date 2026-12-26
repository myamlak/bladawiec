// Deterministic exact-HF/CIS solver-verification runner.
//
// Reads the small geometry deck written by
// tools/bench/hf_cis_solver_verification.py, runs a closed-shell RHF
// reference and the Tamm-Dancoff approximation in the closed-shell singlet
// and triplet channels with exact four-index integrals (no density fitting
// and no XC grid), and writes the per-molecule / per-state result JSON the
// orchestrator turns into the 26-molecule solver-verification table.
//
// The program is intentionally a plain command-line probe (like the other
// targets in benchmarks/): it has no library-facing API of its own and its
// output is a deterministic record of the protocol parameters, SCF state,
// solved roots, degeneracy metadata and (optionally) AO transition densities
// for the cross-code overlap protocol.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/excited_states.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef QcxBasisDataDir
#define QcxBasisDataDir "data/basis"
#endif

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

constexpr double kEhToEv = 27.211386245988;

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

int AtomicNumber(std::string_view symbol) {
    static const std::map<std::string_view, int> kNumbers{{"H", 1},
                                                          {"He", 2},
                                                          {"Li", 3},
                                                          {"Be", 4},
                                                          {"B", 5},
                                                          {"C", 6},
                                                          {"N", 7},
                                                          {"O", 8},
                                                          {"F", 9},
                                                          {"Ne", 10},
                                                          {"Na", 11},
                                                          {"Mg", 12},
                                                          {"Al", 13},
                                                          {"Si", 14},
                                                          {"P", 15},
                                                          {"S", 16},
                                                          {"Cl", 17},
                                                          {"Ar", 18}};
    const auto found = kNumbers.find(symbol);
    return found == kNumbers.end() ? 0 : found->second;
}

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(columns));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                tensor(row, column);
        }
    }

    return matrix;
}

qcx::Result<CpuTensor2> TensorOf(const Eigen::MatrixXd& matrix) {
    auto tensor = CpuTensor2::Create(
        {static_cast<std::size_t>(matrix.rows()), static_cast<std::size_t>(matrix.cols())});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            (*tensor)(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
                matrix(row, column);
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

std::string EscapeJson(std::string_view text) {
    std::string escaped;
    escaped.reserve(text.size() + 8);

    for (const char character : text)
    {
        switch (character)
        {
        case '"':
            escaped += "\\\"";
            break;
        case '\\':
            escaped += "\\\\";
            break;
        case '\n':
            escaped += "\\n";
            break;
        case '\r':
            escaped += "\\r";
            break;
        case '\t':
            escaped += "\\t";
            break;
        default:
            escaped += character;
            break;
        }
    }

    return escaped;
}

std::string Number(double value) {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

struct Geometry {
    std::string name;
    std::vector<std::string> symbols;
    std::vector<int> atomicNumbers;
    std::vector<std::array<double, 3>> coordinates;
};

qcx::Result<Geometry> ReadGeometry(const std::string& path) {
    std::ifstream input(path);

    if (!input)
    {
        return std::unexpected(
            Invalid("solver verification: cannot open geometry file '" + path + "'"));
    }

    Geometry geometry;
    std::string line;

    while (std::getline(input, line))
    {
        if (line.empty() || line[0] == '#')
        {
            continue;
        }

        std::istringstream tokens(line);
        std::string kind;
        tokens >> kind;

        if (kind == "name")
        {
            std::getline(tokens, geometry.name);
            const auto first = geometry.name.find_first_not_of(" \t");
            geometry.name =
                first == std::string::npos ? std::string{} : geometry.name.substr(first);
            continue;
        }

        if (kind != "atom")
        {
            return std::unexpected(
                Invalid("solver verification: unknown geometry deck line '" + kind + "'"));
        }

        std::string symbol;
        int atomicNumber = 0;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;

        if (!(tokens >> symbol >> atomicNumber >> x >> y >> z))
        {
            return std::unexpected(Invalid("solver verification: malformed atom line"));
        }

        if (AtomicNumber(symbol) != atomicNumber)
        {
            return std::unexpected(
                Invalid("solver verification: atom symbol and atomic number disagree"));
        }

        geometry.symbols.push_back(symbol);
        geometry.atomicNumbers.push_back(atomicNumber);
        geometry.coordinates.push_back(std::array<double, 3>{x, y, z});
    }

    if (geometry.symbols.empty())
    {
        return std::unexpected(Invalid("solver verification: geometry deck has no atoms"));
    }

    return geometry;
}

qcx::Result<qcx::basisset::BasisSet> LoadBasis(const Geometry& geometry,
                                               const std::string& basisDirectory) {
    std::vector<std::string> elements(geometry.symbols.begin(), geometry.symbols.end());
    std::sort(elements.begin(), elements.end());
    elements.erase(std::unique(elements.begin(), elements.end()), elements.end());

    std::optional<qcx::basisset::BasisSet> merged;

    for (const std::string& element : elements)
    {
        const std::string path =
            (std::filesystem::path(basisDirectory) / (element + ".nwchem")).string();
        auto parsed = qcx::basisset::ParseNwchemFile(path);

        if (!parsed.has_value())
        {
            return std::unexpected(parsed.error());
        }

        if (!merged.has_value())
        {
            merged.emplace(std::move(*parsed));
        } else
        {
            auto mergeResult = merged->Merge(*parsed);

            if (!mergeResult.has_value())
            {
                return std::unexpected(mergeResult.error());
            }
        }
    }

    if (!merged.has_value())
    {
        return std::unexpected(Invalid("solver verification: no basis elements"));
    }

    return std::move(*merged);
}

qcx::Result<qcx::molecule::Molecule> BuildMolecule(const Geometry& geometry) {
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create(
        {geometry.symbols.size(), std::size_t{3}});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    std::vector<qcx::molecule::Atom> atoms;
    atoms.reserve(geometry.symbols.size());

    for (std::size_t atom = 0; atom < geometry.symbols.size(); ++atom)
    {
        atoms.push_back(
            qcx::molecule::Atom{geometry.symbols[atom], geometry.atomicNumbers[atom], 0.0});

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = geometry.coordinates[atom][axis];
        }
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(std::move(atoms), std::move(*coordinates), 0, 1);
}

struct Settings {
    std::string geometryPath;
    std::string basisDirectory = QcxBasisDataDir;
    std::string basisName;
    std::string basisSource;
    std::string outputPath;
    std::string aoDirectory;
    std::size_t roots = 6;
    std::size_t guardRoots = 3;
    std::size_t maxIterations = 100;
    std::size_t maxSubspace = 120;
    std::size_t scfMaxIterations = 200;
    double residualTolerance = 1e-11;
    double energyTolerance = 1e-10;
    double degenerateTolerance = 1e-8;
    double scfEnergyTolerance = 1e-10;
    double scfDensityTolerance = 1e-8;
    double stationarityTolerance = 1e-7;
    bool screen = false;
    bool coreGuess = false;
    bool singlet = true;
    bool triplet = true;
    bool transitionProperties = true;
};

qcx::Result<Settings> ParseArguments(int argc, char** argv) {
    Settings settings;

    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        const auto value = [&]() -> std::optional<std::string> {
            if (index + 1 < argc)
            {
                return std::string(argv[++index]);
            }

            return std::nullopt;
        };

        if (argument == "--geometry")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --geometry needs a path"));
            }

            settings.geometryPath = *text;
        } else if (argument == "--basis-dir")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --basis-dir needs a path"));
            }

            settings.basisDirectory = *text;
        } else if (argument == "--basis-name")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --basis-name needs a value"));
            }

            settings.basisName = *text;
        } else if (argument == "--basis-source")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(
                    Invalid("solver verification: --basis-source needs a value"));
            }

            settings.basisSource = *text;
        } else if (argument == "--output")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --output needs a path"));
            }

            settings.outputPath = *text;
        } else if (argument == "--ao-dir")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --ao-dir needs a path"));
            }

            settings.aoDirectory = *text;
        } else if (argument == "--roots")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --roots needs a value"));
            }

            settings.roots = static_cast<std::size_t>(std::stoull(*text));
        } else if (argument == "--guard-roots")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --guard-roots needs a value"));
            }

            settings.guardRoots = static_cast<std::size_t>(std::stoull(*text));
        } else if (argument == "--residual")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --residual needs a value"));
            }

            settings.residualTolerance = std::stod(*text);
        } else if (argument == "--energy-change")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(
                    Invalid("solver verification: --energy-change needs a value"));
            }

            settings.energyTolerance = std::stod(*text);
        } else if (argument == "--degeneracy")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --degeneracy needs a value"));
            }

            settings.degenerateTolerance = std::stod(*text);
        } else if (argument == "--max-iterations")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(
                    Invalid("solver verification: --max-iterations needs a value"));
            }

            settings.maxIterations = static_cast<std::size_t>(std::stoull(*text));
        } else if (argument == "--max-subspace")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(
                    Invalid("solver verification: --max-subspace needs a value"));
            }

            settings.maxSubspace = static_cast<std::size_t>(std::stoull(*text));
        } else if (argument == "--scf-max-iterations")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(
                    Invalid("solver verification: --scf-max-iterations needs a value"));
            }

            settings.scfMaxIterations = static_cast<std::size_t>(std::stoull(*text));
        } else if (argument == "--scf-energy")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --scf-energy needs a value"));
            }

            settings.scfEnergyTolerance = std::stod(*text);
        } else if (argument == "--scf-density")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --scf-density needs a value"));
            }

            settings.scfDensityTolerance = std::stod(*text);
        } else if (argument == "--stationarity")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(
                    Invalid("solver verification: --stationarity needs a value"));
            }

            settings.stationarityTolerance = std::stod(*text);
        } else if (argument == "--scf-guess")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --scf-guess needs a value"));
            }

            const std::string choice = *text;

            if (choice == "core")
            {
                settings.coreGuess = true;
            } else if (choice != "gwh")
            {
                return std::unexpected(
                    Invalid("solver verification: --scf-guess must be core or gwh"));
            }
        } else if (argument == "--screen")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --screen needs a value"));
            }

            settings.screen = (*text == "on" || *text == "true" || *text == "1");
        } else if (argument == "--couplings")
        {
            auto text = value();

            if (!text.has_value())
            {
                return std::unexpected(Invalid("solver verification: --couplings needs a value"));
            }

            settings.singlet = false;
            settings.triplet = false;

            if (text->find("singlet") != std::string::npos)
            {
                settings.singlet = true;
            }

            if (text->find("triplet") != std::string::npos)
            {
                settings.triplet = true;
            }

            if (!settings.singlet && !settings.triplet)
            {
                return std::unexpected(
                    Invalid("solver verification: --couplings names neither channel"));
            }
        } else if (argument == "--no-transition-properties")
        {
            settings.transitionProperties = false;
        } else
        {
            return std::unexpected(
                Invalid("solver verification: unknown argument '" + argument + "'"));
        }
    }

    if (settings.geometryPath.empty() || settings.outputPath.empty())
    {
        return std::unexpected(
            Invalid("solver verification: --geometry and --output are required"));
    }

    if (settings.basisName.empty() || settings.basisSource.empty())
    {
        return std::unexpected(
            Invalid("solver verification: --basis-name and --basis-source are required"));
    }

    return settings;
}

void WriteFailure(const Settings& settings, const qcx::Error& error, const std::string& stage) {
    std::ofstream output(settings.outputPath);

    if (!output)
    {
        return;
    }

    output << "{\"status\":\"failed\",\"stage\":\"" << EscapeJson(stage)
           << "\",\"error_message\":\"" << EscapeJson(error.message) << "\",\"error_id\":\""
           << EscapeJson(std::string(error.id)) << "\"}\n";
}

void WriteAoBinary(const std::string& path, const Eigen::MatrixXd& matrix) {
    std::ofstream output(path, std::ios::binary);

    if (!output)
    {
        return;
    }

    const auto rows = static_cast<std::uint64_t>(matrix.rows());
    const auto columns = static_cast<std::uint64_t>(matrix.cols());
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    output.write(reinterpret_cast<const char*>(&columns), sizeof(columns));

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            const double value = matrix(row, column);
            output.write(reinterpret_cast<const char*>(&value), sizeof(value));
        }
    }
}

void WriteAoMetadata(std::ostream& output,
                     const qcx::molecule::Molecule& molecule,
                     const qcx::integrals::ShellPairList& shellPairs) {
    const auto& atoms = molecule.Atoms();
    const auto& coordinates = molecule.CoordinatesBohr();
    output << "  \"ao_metadata\":{\n";
    output << "    \"convention\":\"qcx canonical atom order (Z, x, y, z); element shells in "
              "BSE file order (SP split into s then p); contraction rows; spherical functions m "
              "ascending -l..+l, cos(m phi) for m >= 0 and sin(m phi) for m < 0; Cartesian "
              "components z-slowest\",\n";
    output << "    \"function_count\":" << shellPairs.functionCount << ",\n";
    output << "    \"atoms\":[";

    for (std::size_t atom = 0; atom < atoms.size(); ++atom)
    {
        if (atom > 0)
        {
            output << ",";
        }

        output << "{\"atomic_number\":" << atoms[atom].atomicNumber << ",\"symbol\":\""
               << EscapeJson(atoms[atom].symbol) << "\",\"coordinates_bohr\":["
               << Number(coordinates(atom, 0)) << "," << Number(coordinates(atom, 1)) << ","
               << Number(coordinates(atom, 2)) << "]}";
    }

    output << "],\n    \"shells\":[";

    for (std::size_t shell = 0; shell < shellPairs.shells.size(); ++shell)
    {
        if (shell > 0)
        {
            output << ",";
        }

        const qcx::integrals::ShellInfo& info = shellPairs.shells[shell];
        output << "{\"atom_index\":" << info.atomIndex
               << ",\"element_shell_index\":" << info.elementShellIndex
               << ",\"angular_momentum\":" << info.angularMomentum
               << ",\"is_spherical\":" << (info.isSpherical ? "true" : "false")
               << ",\"contraction_count\":" << info.contractionCount
               << ",\"function_offset\":" << info.functionOffset << "}";
    }

    output << "]\n  },\n";
}

Eigen::MatrixXd TransitionDensity(const Eigen::MatrixXd& coefficients,
                                  std::size_t occupied,
                                  std::size_t virtuals,
                                  const std::vector<double>& amplitudes) {
    Eigen::MatrixXd x = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(occupied),
                                              static_cast<Eigen::Index>(virtuals));

    for (std::size_t i = 0; i < occupied; ++i)
    {
        for (std::size_t a = 0; a < virtuals; ++a)
        {
            x(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a)) =
                amplitudes[i * virtuals + a];
        }
    }

    const Eigen::MatrixXd occupiedCoefficients =
        coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    const Eigen::MatrixXd virtualCoefficients =
        coefficients.rightCols(static_cast<Eigen::Index>(virtuals));
    return occupiedCoefficients * x * virtualCoefficients.transpose();
}

std::string CouplingName(qcx::response::SpinCoupling coupling) {
    switch (coupling)
    {
    case qcx::response::SpinCoupling::kSinglet:
        return "singlet";
    case qcx::response::SpinCoupling::kTriplet:
        return "triplet";
    default:
        return "unsupported";
    }
}

int Run(const Settings& settings) {
    auto geometry = ReadGeometry(settings.geometryPath);

    if (!geometry.has_value())
    {
        WriteFailure(settings, geometry.error(), "geometry");
        return 2;
    }

    auto basis = LoadBasis(*geometry, settings.basisDirectory);

    if (!basis.has_value())
    {
        WriteFailure(settings, basis.error(), "basis");
        return 2;
    }

    auto molecule = BuildMolecule(*geometry);

    if (!molecule.has_value())
    {
        WriteFailure(settings, molecule.error(), "molecule");
        return 2;
    }

    auto shellPairs = qcx::integrals::BuildShellPairs(*molecule, *basis);

    if (!shellPairs.has_value())
    {
        WriteFailure(settings, shellPairs.error(), "shell-pairs");
        return 2;
    }

    const std::size_t electrons = static_cast<std::size_t>(molecule->ElectronCount());

    if (electrons % 2 != 0)
    {
        WriteFailure(settings, Invalid("solver verification: odd electron count"), "molecule");
        return 2;
    }

    const std::size_t occupied = electrons / 2;

    const auto overlapResult = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const auto kineticResult = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclearResult = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);

    if (!overlapResult.has_value() || !kineticResult.has_value() || !nuclearResult.has_value())
    {
        WriteFailure(settings,
                     Invalid("solver verification: one-electron integral build failed"),
                     "one-electron");
        return 2;
    }

    const Eigen::MatrixXd overlap = MatrixOf(*overlapResult);
    const Eigen::MatrixXd core = MatrixOf(*kineticResult) + MatrixOf(*nuclearResult);
    const std::size_t numBasis = static_cast<std::size_t>(overlap.rows());
    const std::size_t virtuals = numBasis - occupied;

    if (occupied == 0 || virtuals == 0)
    {
        WriteFailure(settings,
                     Invalid("solver verification: the reference has no active occupied or "
                             "virtual space"),
                     "orbital-space");
        return 2;
    }

    auto coreTensor = TensorOf(core);

    if (!coreTensor.has_value())
    {
        WriteFailure(settings, coreTensor.error(), "scf");
        return 2;
    }

    qcx::integrals::FockBuildOptions fockOptions;
    fockOptions.accuracy = qcx::integrals::AccuracyPreset::kTight;
    fockOptions.useDensityScreening = settings.screen;
    fockOptions.usePerElementScreening = settings.screen;
    fockOptions.useCertifiedMixedPrecision = false;
    auto builderResult =
        qcx::integrals::DirectJkFockBuilder::Create(*molecule, *basis, *coreTensor, fockOptions);

    if (!builderResult.has_value())
    {
        WriteFailure(settings, builderResult.error(), "scf");
        return 2;
    }

    const auto builder =
        std::make_shared<qcx::integrals::DirectJkFockBuilder>(std::move(*builderResult));
    const auto fockBuilder =
        [builder](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
        auto half = TensorOf(0.5 * density);

        if (!half.has_value())
        {
            return std::unexpected(half.error());
        }

        auto fock = builder->BuildFock(*half);

        if (!fock.has_value())
        {
            return std::unexpected(fock.error());
        }

        return MatrixOf(*fock);
    };

    qcx::scf::RhfOptions rhfOptions;
    rhfOptions.maxIterations = static_cast<int>(settings.scfMaxIterations);
    rhfOptions.energyTolerance = settings.scfEnergyTolerance;
    rhfOptions.densityTolerance = settings.scfDensityTolerance;

    if (settings.coreGuess)
    {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlapSolver(overlap);

        if (overlapSolver.info() != Eigen::Success || occupied > numBasis)
        {
            WriteFailure(
                settings, Invalid("solver verification: overlap diagonalization failed"), "scf");
            return 2;
        }

        Eigen::MatrixXd x = overlapSolver.eigenvectors() *
                            overlapSolver.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() *
                            overlapSolver.eigenvectors().transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> coreSolver(x.transpose() * core * x);

        if (coreSolver.info() != Eigen::Success)
        {
            WriteFailure(
                settings, Invalid("solver verification: core guess diagonalization failed"), "scf");
            return 2;
        }

        const Eigen::MatrixXd coefficients = x * coreSolver.eigenvectors();
        const Eigen::MatrixXd occupiedOrbitals =
            coefficients.leftCols(static_cast<Eigen::Index>(occupied));
        rhfOptions.initialScfState.density = 2.0 * occupiedOrbitals * occupiedOrbitals.transpose();
    }

    qcx::scf::HfResult scfResult;

    auto directScf =
        qcx::scf::RunRhfScf(*molecule, overlap, core, rhfOptions, fockBuilder, &*basis);

    if (!directScf.has_value())
    {
        WriteFailure(settings, directScf.error(), "scf");
        return 2;
    }

    scfResult = std::move(*directScf);
    auto scf = std::make_shared<qcx::scf::HfResult>(std::move(scfResult));

    if (!scf->converged)
    {
        WriteFailure(
            settings, Invalid("solver verification: the RHF reference did not converge"), "scf");
        return 2;
    }

    auto reference = qcx::scf::ExtractGradientReference(*scf, occupied);

    if (!reference.has_value())
    {
        WriteFailure(settings, reference.error(), "reference");
        return 2;
    }

    qcx::properties::ExcitedStatesOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = settings.screen;
    options.stationarityTolerance = settings.stationarityTolerance;
    options.method = qcx::response::ExcitationMethod::kTda;
    options.roots = settings.roots;
    options.guardRoots = settings.guardRoots;
    options.residualTolerance = settings.residualTolerance;
    options.energyTolerance = settings.energyTolerance;
    options.degenerateTolerance = settings.degenerateTolerance;
    options.maxIterations = settings.maxIterations;
    options.maxSubspace = settings.maxSubspace;
    options.transitionProperties = settings.transitionProperties;

    std::vector<qcx::response::SpinCoupling> couplings;

    if (settings.singlet)
    {
        couplings.push_back(qcx::response::SpinCoupling::kSinglet);
    }

    if (settings.triplet)
    {
        couplings.push_back(qcx::response::SpinCoupling::kTriplet);
    }

    if (!settings.aoDirectory.empty())
    {
        std::error_code error;
        std::filesystem::create_directories(settings.aoDirectory, error);
    }

    std::ostringstream output;
    output << "{\n";
    output << "  \"status\":\"ok\",\n";
    output << "  \"molecule\":\"" << EscapeJson(geometry->name) << "\",\n";
    output << "  \"code\":\"qcx\",\n";
    output << "  \"method\":\"hf-cis-tda\",\n";
    output << "  \"functional\":\"HF\",\n";
    output << "  \"eri_route\":\"exact_four_index_direct\",\n";
    output << "  \"grid\":null,\n";
    output << "  \"basis_name\":\"" << EscapeJson(settings.basisName) << "\",\n";
    output << "  \"basis_source\":\"" << EscapeJson(settings.basisSource) << "\",\n";
    output << "  \"basis_dir\":\"" << EscapeJson(settings.basisDirectory) << "\",\n";
    output << "  \"nao\":" << numBasis << ",\n";
    output << "  \"nocc\":" << occupied << ",\n";
    output << "  \"nvirt\":" << virtuals << ",\n";
    output << "  \"elements\":[";

    {
        std::vector<std::string> elements(geometry->symbols.begin(), geometry->symbols.end());
        std::sort(elements.begin(), elements.end());
        elements.erase(std::unique(elements.begin(), elements.end()), elements.end());

        for (std::size_t index = 0; index < elements.size(); ++index)
        {
            if (index > 0)
            {
                output << ",";
            }

            output << "\"" << EscapeJson(elements[index]) << "\"";
        }
    }

    output << "],\n";
    output << "  \"protocol\":{\"method\":\"hf-cis-tda\",\"functional\":\"HF\","
              "\"exact_exchange\":{\"full_range\":1.0,\"long_range\":0.0,\"omega\":0.0},"
              "\"eri_route\":\"exact_four_index_direct\",\"grid\":null,"
              "\"accuracy\":\"tight\",\"screen\":"
           << (settings.screen ? "true" : "false") << ",\"roots\":" << settings.roots
           << ",\"guard_roots\":" << settings.guardRoots
           << ",\"residual_tolerance\":" << Number(settings.residualTolerance)
           << ",\"energy_tolerance\":" << Number(settings.energyTolerance)
           << ",\"degenerate_tolerance\":" << Number(settings.degenerateTolerance)
           << ",\"max_iterations\":" << settings.maxIterations
           << ",\"max_subspace\":" << settings.maxSubspace
           << ",\"stationarity_tolerance\":" << Number(settings.stationarityTolerance)
           << ",\"scf_energy_tolerance\":" << Number(settings.scfEnergyTolerance)
           << ",\"scf_density_tolerance\":" << Number(settings.scfDensityTolerance)
           << ",\"scf_max_iterations\":" << settings.scfMaxIterations << ",\"scf_guess\":\""
           << (settings.coreGuess ? "core" : "gwh") << "\"},\n";
    output << "  \"scf\":{\"converged\":true,\"iterations\":" << scf->iterations
           << ",\"electronic_energy_hartree\":" << Number(scf->electronicEnergy)
           << ",\"total_energy_hartree\":" << Number(scf->totalEnergy) << "},\n";

    if (!settings.aoDirectory.empty())
    {
        std::filesystem::create_directories(settings.aoDirectory);
        WriteAoBinary((std::filesystem::path(settings.aoDirectory) / "overlap.bin").string(),
                      overlap);
    }

    WriteAoMetadata(output, *molecule, *shellPairs);

    output << "  \"channels\":{\n";
    bool firstChannel = true;

    for (const qcx::response::SpinCoupling coupling : couplings)
    {
        if (!firstChannel)
        {
            output << ",\n";
        }

        firstChannel = false;
        const std::string channel = CouplingName(coupling);
        auto result =
            qcx::properties::ComputeExcitedStates(*molecule, *basis, *reference, coupling, options);

        output << "    \"" << channel << "\":{";

        if (!result.has_value())
        {
            output << "\"status\":\"failed\",\"error_id\":\""
                   << EscapeJson(std::string(result.error().id)) << "\",\"error_message\":\""
                   << EscapeJson(result.error().message) << "\","
                   << "\"roots_requested\":" << settings.roots
                   << ",\"roots_returned\":0,\"roots_completed\":0,"
                   << "\"states\":[]}";
            continue;
        }

        output << "\"status\":\"ok\",\"roots_requested\":" << result->rootsRequested
               << ",\"roots_returned\":" << result->rootsReturned
               << ",\"roots_completed\":" << result->rootsCompleted
               << ",\"reached_rotation_space_end\":"
               << (result->reachedRotationSpaceEnd ? "true" : "false")
               << ",\"iterations\":" << result->iterations
               << ",\"stationarity_residual\":" << Number(result->stationarityResidual)
               << ",\"degenerate_groups\":[";

        for (std::size_t index = 0; index < result->degenerateGroups.size(); ++index)
        {
            const qcx::response::DegenerateRootGroup& group = result->degenerateGroups[index];

            if (index > 0)
            {
                output << ",";
            }

            output << "{\"id\":" << index << ",\"first_root\":" << group.firstRoot
                   << ",\"root_count\":" << group.rootCount
                   << ",\"minimum_energy_hartree\":" << Number(group.minimumEnergy)
                   << ",\"maximum_energy_hartree\":" << Number(group.maximumEnergy) << "}";
        }

        output << "],\"states\":[";

        for (std::size_t stateIndex = 0; stateIndex < result->states.size(); ++stateIndex)
        {
            const qcx::properties::ExcitedStateRecord& state = result->states[stateIndex];

            if (stateIndex > 0)
            {
                output << ",";
            }

            output << "{\"index\":" << stateIndex << ",\"energy_hartree\":" << Number(state.energy)
                   << ",\"energy_ev\":" << Number(state.energy * kEhToEv)
                   << ",\"residual_hartree\":" << Number(state.residual) << ",\"irrep_label\":\""
                   << EscapeJson(state.irrepLabel) << "\",\"irrep_subgroup\":\""
                   << EscapeJson(state.irrepSubgroup) << "\",\"degenerate_group_id\":";

            if (state.degenerateGroupId.has_value())
            {
                output << state.degenerateGroupId.value();
            } else
            {
                output << "null";
            }

            output << ",\"completed_by_degeneracy\":"
                   << (state.completedByDegeneracy ? "true" : "false");

            if (!settings.aoDirectory.empty() && !state.x.empty())
            {
                const Eigen::MatrixXd transition =
                    TransitionDensity(reference->coefficients, occupied, virtuals, state.x);
                const std::string fileName =
                    channel + "_state_" + std::to_string(stateIndex) + "_transition.bin";
                WriteAoBinary((std::filesystem::path(settings.aoDirectory) / fileName).string(),
                              transition);
                output << ",\"ao_transition_file\":\"" << EscapeJson(fileName) << "\"";
            }

            output << "}";
        }

        output << "]}";
    }

    output << "\n  }\n}\n";
    std::ofstream file(settings.outputPath);

    if (!file)
    {
        return 2;
    }

    file << output.str();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    auto settings = ParseArguments(argc, argv);

    if (!settings.has_value())
    {
        std::cerr << settings.error().message << "\n";
        return 1;
    }

    return Run(*settings);
}
