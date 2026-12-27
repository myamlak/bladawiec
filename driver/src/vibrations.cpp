// Harmonic analysis and thermochemistry from the equilibrium analytic Hessian.

#include "internal/vibrations.hpp"

#include "qcx/driver/refusals.hpp"
#include "qcx/molecule/harmonic.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <procrustics/harmonic.hpp>
#include <procrustics/status.hpp>
#include <procrustics/thermochemistry.hpp>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::driver::internal {
namespace {

std::vector<double> FlattenRowMajor(const Eigen::MatrixXd& matrix) {
    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(matrix.size()));

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            values.push_back(matrix(row, col));
        }
    }

    return values;
}

std::vector<double> FlattenCoordinates(const qcx::molecule::MolecularGeometry& geometry) {
    std::vector<double> values;
    values.reserve(3U * geometry.AtomCount());

    for (Eigen::Index atom = 0; atom < geometry.coordinatesBohr.rows(); ++atom)
    {
        for (Eigen::Index axis = 0; axis < 3; ++axis)
        {
            values.push_back(geometry.coordinatesBohr(atom, axis));
        }
    }

    return values;
}

bool HasUnequalSameElementMasses(const qcx::molecule::Molecule& molecule) {
    const auto& atoms = molecule.Atoms();

    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        for (std::size_t j = i + 1; j < atoms.size(); ++j)
        {
            if (atoms[i].atomicNumber != atoms[j].atomicNumber)
            {
                continue;
            }

            const double scale =
                std::max({1.0, std::abs(atoms[i].isotopicMass), std::abs(atoms[j].isotopicMass)});

            if (std::abs(atoms[i].isotopicMass - atoms[j].isotopicMass) > 1.0e-12 * scale)
            {
                return true;
            }
        }
    }

    return false;
}

} // namespace

qcx::Result<std::uint32_t> RotationalSymmetryNumber(
    const qcx::symmetry::SymmetryAnalysis& analysis) {
    std::uint64_t sigma = 1; // identity

    for (const auto& element : analysis.elements)
    {
        if (element.kind == qcx::symmetry::OperationKind::kRotation)
        {
            if (element.order < 2)
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kThermochemistrySymmetryUnresolved,
                    "the symmetry detector returned a proper rotation with order below 2"));
            }

            sigma += static_cast<std::uint64_t>(element.order - 1);
        }
    }

    if (sigma == 0 || sigma > std::numeric_limits<std::uint32_t>::max())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kThermochemistrySymmetryUnresolved,
                        "the rotational symmetry number exceeds the supported integer range"));
    }

    return static_cast<std::uint32_t>(sigma);
}

qcx::Result<VibrationalResults> ComputeVibrationalResults(const qcx::molecule::Molecule& molecule,
                                                          const Eigen::MatrixXd& hessian,
                                                          double totalEnergyHartree,
                                                          const qcx::io::RunInput& input) {
    VibrationalResults results;

    if (!input.frequencies.has_value() && !input.thermochemistry.has_value())
    {
        return results;
    }

    const std::size_t atomCount = molecule.AtomCount();

    if (atomCount == 0 || hessian.rows() != static_cast<Eigen::Index>(3U * atomCount) ||
        hessian.cols() != static_cast<Eigen::Index>(3U * atomCount))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kVibrationHessianNotFullCartesian,
            "vibrations: the equilibrium Hessian is not a full Cartesian 3N by 3N matrix"));
    }

    auto geometry = qcx::molecule::ComputeMolecularGeometry(
        molecule, qcx::molecule::kDefaultLinearityThreshold);

    if (!geometry.has_value())
    {
        return std::unexpected(geometry.error());
    }

    const std::vector<double> coordinates = FlattenCoordinates(*geometry);
    const std::vector<double> flatHessian = FlattenRowMajor(hessian);

    procrustics::HarmonicData harmonic;
    std::string message;
    const auto harmonicStatus = procrustics::ComputeHarmonicData(
        coordinates, geometry->masses, flatHessian, harmonic, message);

    if (harmonicStatus != procrustics::Status::kOk)
    {
        return std::unexpected(qcx::Refuse(refusal::kVibrationHarmonicAnalysisFailed,
                                           "vibrations: the harmonic analysis failed: " + message));
    }

    if (input.frequencies.has_value())
    {
        qcx::io::RunFrequencies block;
        block.harmonicCm = harmonic.frequencies;
        block.imaginary = harmonic.imaginary;
        block.zeroPointEnergyHarmonicHartree = harmonic.zeroPointEnergy;
        block.linear = harmonic.linear;
        results.frequencies = std::move(block);
    }

    if (input.thermochemistry.has_value())
    {
        // Phase 2 thermochemistry policy refuses linear molecules even though
        // the Procrustics entry supports linear rotors.
        if (harmonic.linear)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kThermochemistryLinearMolecule,
                "thermochemistry: the equilibrium geometry is linear, which the current policy "
                "refuses"));
        }

        if (harmonic.imaginaryModeCount != 0U)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kThermochemistryImaginaryMode,
                            "thermochemistry: RRHO requires a minimum without imaginary modes"));
        }

        // The point-group detector matches atoms by atomic number, not by
        // isotope mass. An isotope pattern with unequal masses of one element
        // can lower the true rotational symmetry, so refuse it rather than
        // publish a symmetry number derived from elemental identity alone.
        if (HasUnequalSameElementMasses(molecule))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kThermochemistrySymmetryUnresolved,
                "thermochemistry: unequal isotope masses among atoms of one element are not "
                "resolved by the symmetry detector"));
        }

        auto analysis = qcx::symmetry::DetectPointGroup(molecule);
        auto sigma = RotationalSymmetryNumber(analysis);

        if (!sigma.has_value())
        {
            return std::unexpected(sigma.error());
        }

        procrustics::ThermochemistryOptions options;
        options.temperature = input.thermochemistry->temperature;
        options.pressure = input.thermochemistry->pressureBar * 1.0e5;
        options.symmetryNumber = *sigma;
        options.electronicDegeneracy = 1.0;
        options.quasiRrho = input.thermochemistry->quasiRrho;
        options.quasiRrhoCutoff = input.thermochemistry->quasiRrhoCutoff;
        options.quasiRrhoBav = input.thermochemistry->quasiRrhoBav;

        auto thermochemistry =
            procrustics::ComputeThermochemistry(harmonic, totalEnergyHartree, options);

        if (thermochemistry.status != procrustics::Status::kOk)
        {
            if (thermochemistry.reason == procrustics::Reason::kThermoImaginaryMode)
            {
                return std::unexpected(qcx::Refuse(refusal::kThermochemistryImaginaryMode,
                                                   "thermochemistry: " + thermochemistry.message));
            }

            return std::unexpected(qcx::Refuse(refusal::kThermochemistryFailed,
                                               "thermochemistry: " + thermochemistry.message));
        }

        qcx::io::RunThermochemistry block;
        block.temperatureK = thermochemistry.temperature;
        block.pressurePa = thermochemistry.pressure;
        block.symmetryNumber = thermochemistry.symmetryNumber;
        block.quasiRrho = thermochemistry.quasiRrho;
        block.quasiRrhoCutoffCm = thermochemistry.quasiRrhoCutoff;
        block.quasiRrhoBavKgM2 = thermochemistry.quasiRrhoBav;
        block.electronicEnergyHartree = thermochemistry.electronicEnergy;
        block.zeroPointEnergyHarmonicHartree = harmonic.zeroPointEnergy;
        block.zeroPointEnergyUsedHartree = thermochemistry.zeroPointEnergy;
        block.enthalpyHartree = thermochemistry.enthalpy;
        block.internalEnergyHartree = thermochemistry.internalEnergy;
        block.gibbsFreeEnergyHartree = thermochemistry.gibbsFreeEnergy;
        block.entropyJPerMolK = thermochemistry.entropy;
        block.heatCapacityCvJPerMolK = thermochemistry.heatCapacityCv;
        block.heatCapacityCpJPerMolK = thermochemistry.heatCapacityCp;
        block.translationalEntropyJPerMolK = thermochemistry.translationalEntropy;
        block.rotationalEntropyJPerMolK = thermochemistry.rotationalEntropy;
        block.vibrationalEntropyJPerMolK = thermochemistry.vibrationalEntropy;
        block.electronicEntropyJPerMolK = thermochemistry.electronicEntropy;
        results.thermochemistry = block;
    }

    return results;
}

} // namespace qcx::driver::internal
