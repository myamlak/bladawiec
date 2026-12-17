# Stage 6.6 Plan (Phase 6): Vibrational Analysis

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Harmonic vibrational frequencies, IR intensities, thermochemistry.

Prerequisites
Stage 6.2 (Gradient implementations)

Stage 6.5 (Hessian management)

Properties module (dipole derivatives)

Detailed Work Plan
Week 1: Frequency Analysis
Day 1-2: VibrationalAnalysis

cpp
// qcx/vibrations/frequencies.hpp
class VibrationalAnalysis {
public:
    // Factory
    static Result<std::unique_ptr<VibrationalAnalysis>> Create(
        const Molecule& molecule,
        const Matrix& hessian
    );
    
    // Compute frequencies
    Result<std::vector<double>> ComputeFrequencies();
    
    // Mass-weighted Hessian
    Result<Matrix> MassWeightedHessian(const Matrix& hessian) const;
    
    // Normal modes
    Result<Matrix> NormalModes() const;
    
    // Project rotations/translations
    Result<Matrix> ProjectRotationsTranslations(
        const Matrix& hessian
    ) const;
    
    // Isotopic substitution
    Result<Matrix> IsotopicHessian(
        const Matrix& hessian,
        const std::vector<double>& masses
    ) const;
    
    // Infrared intensities
    Result<std::vector<double>> ComputeIRIntensities(
        const Matrix& dipole_derivatives
    );
    
private:
    Molecule molecule_;
    Matrix hessian_;
    std::vector<double> frequencies_;
    Matrix normal_modes_;
    
    // Helper functions
    Result<Matrix> BuildMassMatrix() const;
    Result<Matrix> BuildEckartProjection() const;
    Result<std::vector<double>> SolveEigenproblem(const Matrix& matrix) const;
};
Day 3-4: IR intensities

cpp
// qcx/vibrations/ir_intensity.hpp
class IRIntensity {
public:
    // Compute dipole derivatives
    static Result<Matrix> ComputeDipoleDerivatives(
        FunctionEvaluator& evaluator,
        const Coordinates& coords
    );
    
    // Finite difference for dipole derivatives
    static Result<Matrix> FiniteDifferenceDipole(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        double step_size = 1e-5
    );
    
    // IR intensity for each mode
    static Result<std::vector<double>> ComputeIntensities(
        const Matrix& normal_modes,
        const Matrix& dipole_derivatives
    );
    
    // Visualization
    static Result<std::vector<double>> ComputeSpectrum(
        const std::vector<double>& frequencies,
        const std::vector<double>& intensities,
        double broadening = 10.0  // cm⁻¹
    );
};
Day 5: Isotopic effects

cpp
// qcx/vibrations/isotopic.hpp
class IsotopicEffects {
public:
    // Compute isotopic shift
    static Result<double> ComputeIsotopicShift(
        const VibrationalAnalysis& vib,
        int atom_index,
        int isotope
    );
    
    // Isotopic substitution
    static Result<VibrationalAnalysis> IsotopicSubstitution(
        const Molecule& molecule,
        const Matrix& hessian,
        const std::vector<int>& isotopes
    );
    
    // Isotopic distribution
    static Result<std::vector<double>> IsotopicDistribution(
        const Molecule& molecule,
        const Matrix& hessian,
        const std::vector<std::vector<int>>& isotope_options
    );
};
Week 2: Thermochemistry
Day 6-7: Thermochemistry

cpp
// qcx/vibrations/thermochemistry.hpp
class Thermochemistry {
public:
    // Factory
    static Result<std::unique_ptr<Thermochemistry>> Create(
        const Molecule& molecule,
        const std::vector<double>& frequencies,
        double temperature = 298.15,
        double pressure = 1.0  // atm
    );
    
    // Internal energy
    Result<double> ComputeInternalEnergy();
    Result<double> ComputeTranslationalEnergy();
    Result<double> ComputeRotationalEnergy();
    Result<double> ComputeVibrationalEnergy();
    
    // Entropy
    Result<double> ComputeEntropy();
    Result<double> ComputeTranslationalEntropy();
    Result<double> ComputeRotationalEntropy();
    Result<double> ComputeVibrationalEntropy();
    
    // Enthalpy
    Result<double> ComputeEnthalpy();
    Result<double> ComputeHeatCapacity();
    
    // Gibbs free energy
    Result<double> ComputeGibbsFreeEnergy();
    
    // Partition functions
    Result<double> ComputePartitionFunction();
    Result<double> ComputeTranslationalPartition();
    Result<double> ComputeRotationalPartition();
    Result<double> ComputeVibrationalPartition();
    
private:
    Molecule molecule_;
    std::vector<double> frequencies_;
    double temperature_;
    double pressure_;
    
    // Constants
    static constexpr double kB = 1.380649e-23;  // J/K
    static constexpr double h = 6.62607015e-34;  // J·s
    static constexpr double c = 299792458;      // m/s
    static constexpr double R = 8.314462618;    // J/(mol·K)
};
Day 8: Scaling factors

cpp
// qcx/vibrations/scaling.hpp
class ScalingFactors {
public:
    // Get scaling factor for method/basis
    static Result<double> GetScalingFactor(
        const std::string& method,
        const std::string& basis
    );
    
    // Scale frequencies
    static Result<std::vector<double>> ScaleFrequencies(
        const std::vector<double>& frequencies,
        double scaling_factor
    );
    
    // Anharmonic corrections (VPT2)
    static Result<std::vector<double>> VPT2Correction(
        const Molecule& molecule,
        const Matrix& hessian,
        const Matrix& cubic_force_constants
    );
    
    // Zero-point energy
    static Result<double> ComputeZPE(
        const std::vector<double>& frequencies,
        bool include_scaling = true
    );
};
Day 9-10: Vibrational spectrum visualization

cpp
// qcx/vibrations/spectrum.hpp
class VibrationalSpectrum {
public:
    // Generate spectrum
    static Result<std::vector<double>> GenerateSpectrum(
        const std::vector<double>& frequencies,
        const std::vector<double>& intensities,
        double min_freq,
        double max_freq,
        double broadening = 10.0,
        int n_points = 1000
    );
    
    // Lorentzian broadening
    static Result<double> Lorentzian(
        double frequency,
        double center,
        double width
    );
    
    // Gaussian broadening
    static Result<double> Gaussian(
        double frequency,
        double center,
        double width
    );
    
    // Save to CSV/XYZ
    static Result<void> SaveSpectrum(
        const std::vector<double>& frequencies,
        const std::vector<double>& intensities,
        const std::string& filename
    );
};
Week 3: Testing and Validation
Day 11-12: Frequency analysis tests

H2O frequencies vs. reference (pyscf/psi4)

H2O thermochemistry vs. reference

Isotopic substitution: H2O vs. D2O

Day 13-14: IR spectrum tests

H2O IR spectrum vs. reference

CO2 IR spectrum vs. reference

Benzene IR spectrum vs. reference

Day 15: Integration and documentation

Vibrational analysis integration

Documentation (theory + API)

Example: H2O frequency calculation

Deliverables Checklist
□ VibrationalAnalysis (frequencies, normal modes)
□ IRIntensity (dipole derivatives, intensities)
□ IsotopicEffects (isotopic substitution)
□ Thermochemistry (entropy, enthalpy, Gibbs)
□ ScalingFactors (scaling, ZPE)
□ VibrationalSpectrum (visualization)
□ Unit tests (frequencies, thermochemistry)
□ Integration tests (H2O, CO2, benzene)
□ Documentation
Acceptance Criteria
Frequencies match reference to 1 cm⁻¹ for H2O

Thermochemistry matches pyscf to 0.1 kJ/mol for H2O

IR intensities match reference to 10% for H2O

Isotopic shifts match reference to 1 cm⁻¹ for H2O/D2O

All tests pass on all platforms
