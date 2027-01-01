// Harmonic analysis and thermochemistry from the equilibrium analytic Hessian.

#include "internal/vibrations.hpp"

#include "qcx/driver/refusals.hpp"
#include "qcx/molecule/harmonic.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <procrustics/harmonic.hpp>
#include <procrustics/status.hpp>
#include <procrustics/surface.hpp>
#include <procrustics/thermochemistry.hpp>
#include <procrustics/vpt2.hpp>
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

// The Procrustics surface seam over the driver's displaced analytic Hessian
// evaluator. Procrustics asks for energy plus Hessian; the evaluator returns
// both in canonical atom order, and a callback error is kept so the outer
// kernel can propagate the originating qcx refusal instead of flattening it.
class HessianEvaluationSurface final : public procrustics::Surface {
public:
    HessianEvaluationSurface(const DisplacedHessianEvaluator& evaluator, std::size_t atomCount) :
        _evaluator(evaluator), _atomCount(atomCount) {}

    procrustics::Status Evaluate(std::span<const double> coordinates,
                                 procrustics::Request request,
                                 procrustics::SurfacePoint& point,
                                 std::string& message) override {
        if (coordinates.size() != 3U * _atomCount || request == procrustics::Request::kNone)
        {
            message = "vibrations: invalid displaced coordinate size or empty request";
            return procrustics::Status::kInvalidArgument;
        }

        if (procrustics::HasRequest(request, procrustics::Request::kGradient))
        {
            message = "vibrations: displaced-point gradients are not served by the VPT2 surface";
            return procrustics::Status::kUnsupported;
        }

        const auto atomCount = static_cast<Eigen::Index>(_atomCount);
        Eigen::MatrixXd displaced(atomCount, 3);

        for (std::size_t atom = 0; atom < _atomCount; ++atom)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                displaced(static_cast<Eigen::Index>(atom), static_cast<Eigen::Index>(axis)) =
                    coordinates[3U * atom + axis];
            }
        }

        auto evaluated = _evaluator(displaced);

        if (!evaluated.has_value())
        {
            _lastError = evaluated.error();
            message = evaluated.error().message;
            return procrustics::Status::kSurfaceFailed;
        }

        point = {};
        point.converged = true;
        point.energy = evaluated->energyHartree;
        point.fulfilled = procrustics::Request::kNone;

        if (procrustics::HasRequest(request, procrustics::Request::kEnergy))
        {
            point.fulfilled = point.fulfilled | procrustics::Request::kEnergy;
        }

        if (procrustics::HasRequest(request, procrustics::Request::kHessian))
        {
            const auto dimension = static_cast<Eigen::Index>(3U * _atomCount);

            if (evaluated->hessian.rows() != dimension || evaluated->hessian.cols() != dimension)
            {
                message = "vibrations: a displaced Hessian is not full Cartesian 3N by 3N";
                return procrustics::Status::kSurfaceFailed;
            }

            point.hessian = FlattenRowMajor(evaluated->hessian);
            point.fulfilled = point.fulfilled | procrustics::Request::kHessian;
            point.hessianSource = procrustics::HessianSource::kAnalytic;
        }

        if (point.fulfilled != request)
        {
            message = "vibrations: the displaced surface did not fulfill the request";
            return procrustics::Status::kUnsupported;
        }

        return procrustics::Status::kOk;
    }

    const std::optional<qcx::Error>& LastQcxError() const noexcept {
        return _lastError;
    }

private:
    const DisplacedHessianEvaluator& _evaluator;
    std::size_t _atomCount = 0;
    std::optional<qcx::Error> _lastError;
};

std::string ResonanceKindName(procrustics::Vpt2ResonanceKind kind) {
    switch (kind)
    {
    case procrustics::Vpt2ResonanceKind::kFermiType1:
        return "fermi_type_1";
    case procrustics::Vpt2ResonanceKind::kFermiType2:
        return "fermi_type_2";
    case procrustics::Vpt2ResonanceKind::kDarlingDennison11:
        return "darling_dennison_11";
    case procrustics::Vpt2ResonanceKind::kDarlingDennison22:
        return "darling_dennison_22";
    }

    return "unknown";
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

qcx::Result<VibrationalResults> ComputeVibrationalResults(
    const qcx::molecule::Molecule& molecule,
    const Eigen::MatrixXd& hessian,
    double totalEnergyHartree,
    const qcx::io::RunInput& input,
    const DisplacedHessianEvaluator& displacedHessian,
    std::optional<double> centralGradientNormHartreePerBohr) {
    VibrationalResults results;

    if (!input.frequencies.has_value() && !input.vpt2.has_value() &&
        !input.thermochemistry.has_value())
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

    if (input.vpt2.has_value())
    {
        if (atomCount > 5U)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kVibrationSizeLimit,
                "vibrations: semi-numerical quartic force constants are limited to five atoms"));
        }

        if (!centralGradientNormHartreePerBohr.has_value())
        {
            return std::unexpected(
                qcx::Refuse(refusal::kVibrationCentralGradientMissing,
                            "VPT2 requires the full analytic central nuclear gradient"));
        }

        constexpr double kVpt2GradientNormTolerance = 1.0e-5; // Hartree/Bohr.

        if (!std::isfinite(*centralGradientNormHartreePerBohr) ||
            *centralGradientNormHartreePerBohr > kVpt2GradientNormTolerance)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kVibrationNotMinimum,
                "VPT2 requires a stationary molecular geometry; central gradient norm exceeds "
                "1e-5 Hartree/Bohr"));
        }

        if (!displacedHessian)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kVibrationForceConstantEvaluationFailed,
                            "vibrations: no displaced analytic Hessian surface is available"));
        }

        procrustics::CubicQuarticOptions forceConstantOptions;
        forceConstantOptions.step = input.vpt2->step;
        HessianEvaluationSurface surface(displacedHessian, atomCount);
        procrustics::CubicQuarticResult forceConstants;
        std::string forceConstantMessage;
        const auto forceConstantStatus =
            procrustics::ComputeCubicQuarticForceConstants(surface,
                                                           coordinates,
                                                           harmonic,
                                                           forceConstantOptions,
                                                           forceConstants,
                                                           forceConstantMessage);

        if (forceConstantStatus != procrustics::Status::kOk)
        {
            if (surface.LastQcxError().has_value())
            {
                return std::unexpected(*surface.LastQcxError());
            }

            return std::unexpected(qcx::Refuse(
                refusal::kVibrationForceConstantEvaluationFailed,
                "vibrations: cubic/quartic force constants failed: " + forceConstantMessage));
        }

        procrustics::Vpt2Options vpt2Options;
        vpt2Options.deperturbFermi = true;
        vpt2Options.variational = input.vpt2->mode == qcx::io::RunVpt2Mode::kGvpt2;
        vpt2Options.includeDarlingDennison = input.vpt2->includeDarlingDennison;
        vpt2Options.fermiWindow = input.vpt2->fermiWindow;
        vpt2Options.fermiMartinThreshold = input.vpt2->fermiMartinThreshold;
        vpt2Options.darlingDennisonWindow = input.vpt2->darlingDennisonWindow;
        vpt2Options.darlingDennisonThreshold = input.vpt2->darlingDennisonThreshold;

        auto anharmonic = procrustics::ComputeVpt2(harmonic, forceConstants, vpt2Options);

        if (anharmonic.status != procrustics::Status::kOk)
        {
            if (anharmonic.reason == procrustics::Reason::kVpt2NotMinimum)
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kVibrationNotMinimum, anharmonic.message));
            }

            if (anharmonic.reason == procrustics::Reason::kVpt2DegenerateModes)
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kVibrationDegenerateModes, anharmonic.message));
            }

            return std::unexpected(qcx::Refuse(refusal::kVibrationVpt2Failed, anharmonic.message));
        }

        qcx::io::RunVpt2 block;
        block.mode = input.vpt2->mode == qcx::io::RunVpt2Mode::kGvpt2 ? "gvpt2" : "dvpt2";
        block.step = forceConstants.step;
        block.displacedHessianCalls = forceConstants.hessianCalls;
        block.totalHessianCalls = forceConstants.hessianCalls + 1U;
        block.centralGradientNormHartreePerBohr = *centralGradientNormHartreePerBohr;
        block.cubic = forceConstants.cubic;
        block.quartic = forceConstants.quartic;
        block.quarticSemiDiagonal = forceConstants.quarticSemiDiagonal;
        block.chiCm = anharmonic.chi;
        block.chi0Cm = anharmonic.chi0;
        block.fundamentalsDeperturbedCm = anharmonic.fundamentalsDeperturbed;
        block.fundamentalsCm = anharmonic.fundamentals;
        block.overtonesDeperturbedCm = anharmonic.overtonesDeperturbed;
        block.overtonesCm = anharmonic.overtones;
        block.combinationsDeperturbedCm = anharmonic.combinationsDeperturbed;
        block.combinationsCm = anharmonic.combinations;
        block.zeroPointEnergyHarmonicCm = anharmonic.zeroPointEnergyHarmonic;
        block.zeroPointEnergyAnharmonicCm = anharmonic.zeroPointEnergy;
        block.zeroPointEnergyAnharmonicHartree = anharmonic.zeroPointEnergyHartree;
        block.fermiWindowCm = anharmonic.fermiWindow;
        block.fermiMartinThresholdCm = anharmonic.fermiMartinThreshold;
        block.darlingDennisonWindowCm = anharmonic.darlingDennisonWindow;
        block.darlingDennisonThresholdCm = anharmonic.darlingDennisonThreshold;
        block.resonances.reserve(anharmonic.resonances.size());

        for (const auto& resonance : anharmonic.resonances)
        {
            qcx::io::RunVpt2Resonance mapped;
            mapped.kind = ResonanceKindName(resonance.kind);
            mapped.leftModes = resonance.leftModes;
            mapped.rightModes = resonance.rightModes;
            mapped.harmonicGapCm = resonance.harmonicGap;
            mapped.couplingCm = resonance.coupling;
            mapped.martinCm = resonance.martin;
            block.resonances.push_back(std::move(mapped));
        }

        results.vpt2 = std::move(block);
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

        // When VPT2 is present the H/U/G zero-point contribution is the
        // deperturbed anharmonic ZPE; S, Cv and Cp stay harmonic RRHO.
        double enthalpy = thermochemistry.enthalpy;
        double internalEnergy = thermochemistry.internalEnergy;
        double gibbsFreeEnergy = thermochemistry.gibbsFreeEnergy;

        if (results.vpt2.has_value())
        {
            const double deltaZpe =
                results.vpt2->zeroPointEnergyAnharmonicHartree - harmonic.zeroPointEnergy;
            block.zeroPointEnergyUsedHartree = results.vpt2->zeroPointEnergyAnharmonicHartree;
            enthalpy += deltaZpe;
            internalEnergy += deltaZpe;
            gibbsFreeEnergy += deltaZpe;
        } else
        {
            block.zeroPointEnergyUsedHartree = thermochemistry.zeroPointEnergy;
        }

        block.enthalpyHartree = enthalpy;
        block.internalEnergyHartree = internalEnergy;
        block.gibbsFreeEnergyHartree = gibbsFreeEnergy;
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
