// A calculation that can be moved, re-evaluated and inspected: the object the
// command line, the Python binding and the geometry optimiser share.
//
// Each evaluation is the run driver's own run (RunDriverOutcome) at the
// current geometry, so a Calculation's energy is the number `qcx run` prints
// for the same input, bit for bit. What a Calculation adds is state that
// outlives one run: immutable snapshots of the converged reference, a
// generation counter that moves with the geometry, and the fingerprint by
// which state computed at another geometry is refused.

#pragma once

#include "qcx/error.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qcx::response {
class ResponseState;
} // namespace qcx::response

namespace qcx::driver {

/// How MoveTo seeds the next SCF.
/// \ingroup qcx-driver
enum class GuessPolicy : std::uint8_t {
    kFresh = 0, ///< The input's own guess, as if the calculation were new.
    kProjectPrevious = 1, ///< The previous converged density, projected onto the moved basis.
};

/// Where a snapshot's orbitals come from.
/// \ingroup qcx-driver
enum class OrbitalOrigin : std::uint8_t {
    kPolished = 0, ///< Eigenvectors of F[D] at the returned density (the Hartree-Fock paths).
    kLoopDiagonalization = 1, ///< The SCF loop's last diagonalization (the seam/KS carve-out):
                              ///< consistent with the density as a projector, but the Fock
                              ///< they diagonalize is the DIIS-extrapolated one.
};

/// The reference identity a snapshot is stamped with: the digests
/// response::MakeResponseReferenceIdentity computes, over the canonical
/// coordinates and the spin-summed density. Equal identities are the same
/// reference to the bit; any move or reconvergence changes them.
/// \ingroup qcx-driver
struct CalculationIdentity {
    std::uint64_t geometry = 0; ///< Digest of the canonical coordinates, Bohr.
    std::uint64_t density = 0; ///< Digest of the spin-summed AO density.

    /// \param other The identity to compare with.
    /// \returns Whether both digests agree.
    bool operator==(const CalculationIdentity& other) const = default;
};

/// One immutable state of a calculation.
///
/// A snapshot is created once, held through `shared_ptr<const ...>`, and never
/// changes; a later MoveTo creates a new snapshot with a larger generation and
/// leaves this one valid for as long as anyone holds it.
///
/// The densities are not stored from the SCF: they are BUILT from the
/// coefficients and occupations when the snapshot is created
/// (`D_sigma = C_sigma,occ C_sigma,occ^T`), so a snapshot's density cannot
/// describe a different state from its coefficients. The SCF's own density is
/// compared with that projector at creation, and a disagreement is refused
/// (`driver.calculation.density-not-projector`) rather than published.
///
/// Matrices are in the AO order of the canonical molecule (atoms renumbered by
/// element, then position); `canonicalOrder` maps it to the input's rows, and
/// the per-atom arrays below are in INPUT order.
/// \ingroup qcx-driver
struct CalculationSnapshot {
    std::uint64_t generation = 0; ///< The MoveTo count at which this state was computed.
    CalculationIdentity identity; ///< Stamped at creation; see CalculationIdentity.
    qcx::io::MethodType method = qcx::io::MethodType::kRhf; ///< The reference method.
    OrbitalOrigin origin = OrbitalOrigin::kPolished; ///< Where the orbitals come from.
    bool restricted = true; ///< One spatial orbital set (beta arrays equal alpha).
    Eigen::MatrixXd coordinatesBohr; ///< Atoms x 3, input order.
    std::vector<std::size_t> canonicalOrder; ///< Element c: the input row of canonical atom c.
    std::size_t numBasisFunctions = 0; ///< AO count n.
    std::size_t numAlpha = 0; ///< Occupied alpha orbitals.
    std::size_t numBeta = 0; ///< Occupied beta orbitals.
    Eigen::MatrixXd coefficientsAlpha; ///< n x n, columns ascending by energy.
    Eigen::MatrixXd coefficientsBeta; ///< n x n; equal to alpha when restricted.
    Eigen::VectorXd orbitalEnergiesAlpha; ///< n, Hartree.
    Eigen::VectorXd orbitalEnergiesBeta; ///< n, Hartree; equal to alpha when restricted.
    Eigen::MatrixXd densityAlpha; ///< C_alpha,occ C_alpha,occ^T, built at creation.
    Eigen::MatrixXd densityBeta; ///< C_beta,occ C_beta,occ^T, built at creation.
    double totalEnergy = 0.0; ///< Hartree, the run record's total energy.
    bool converged = false; ///< The SCF gate's own flag.
    int iterations = 0; ///< SCF iterations spent.
    double fixedPointResidual = 0.0; ///< The SCF's ||D_returned - D_seed||, worst spin.
    std::optional<Eigen::VectorXd> gradient; ///< 3N, Eh/Bohr, input atom order, atom-major.
    /// 3N x 3N analytic Cartesian Hessian, Eh/Bohr^2, input atom order; absent
    /// unless the evaluation requested it.
    std::optional<Eigen::MatrixXd> hessianCartesian;

    /// \returns The spin-summed density D_alpha + D_beta.
    Eigen::MatrixXd TotalDensity() const {
        return densityAlpha + densityBeta;
    }
};

/// A calculation that can be moved, re-evaluated and inspected.
///
/// Lifetime contract (seam S1):
///
/// - The input (method, basis, accuracy, every block but the coordinates) is
///   fixed at Create.
/// - MoveTo replaces the coordinates and increments the generation. It drops
///   the current snapshot; snapshots already handed out stay valid and
///   unchanged.
/// - State derived from a reference (a response state, a gradient's response
///   solves) is admitted only while its identity equals the current
///   snapshot's; AdmitResponseState refuses any other by name.
/// - Energy and Gradient evaluate at most once per generation each: a second
///   call returns the stored value.
///
/// A Calculation is movable and not copyable; it is not thread-safe.
/// \ingroup qcx-driver
class Calculation {
public:
    /// \param input A run input. It is validated here (io::ValidateInput);
    /// the first issue is returned as kInvalidArgument.
    /// \returns The calculation, with no SCF run yet.
    static qcx::Result<Calculation> Create(const qcx::io::RunInput& input);

    /// \param other The calculation to move from; it is left without a state.
    Calculation(Calculation&& other) noexcept;
    /// \param other The calculation to move from; it is left without a state.
    /// \returns This calculation.
    Calculation& operator=(Calculation&& other) noexcept;
    /// Deleted: the state owns a scratch run and is not shared.
    Calculation(const Calculation&) = delete;
    /// Deleted: the state owns a scratch run and is not shared.
    Calculation& operator=(const Calculation&) = delete;
    /// Releases the state.
    ~Calculation();

    /// Moves every atom; invalidates the current snapshot.
    /// \param coordinatesBohr One row per atom, in the input's atom order.
    /// \param policy How the next SCF is seeded.
    /// \returns Nothing, or `driver.calculation.move-atom-count` when the row
    /// count differs from the atom count, or
    /// `driver.calculation.guess-projection` for kProjectPrevious. A refused
    /// move changes nothing.
    qcx::Result<void> MoveTo(std::span<const std::array<double, 3>> coordinatesBohr,
                             GuessPolicy policy = GuessPolicy::kFresh);

    /// \returns The total energy at the current geometry, in Hartree; runs the
    /// driver once per generation. The driver's refusals pass through with
    /// their ids.
    qcx::Result<double> Energy();

    /// \returns The total gradient at the current geometry, 3N in Eh/Bohr,
    /// input atom order. Runs the driver with the total gradient requested
    /// when the current snapshot has none; the driver's gradient refusals
    /// (`properties.gradient.open-shell`, the stationarity gate) pass through.
    qcx::Result<Eigen::VectorXd> Gradient();

    /// \returns The analytic Cartesian Hessian at the current geometry,
    /// 3N x 3N in Eh/Bohr^2, input atom order. Runs the driver with the
    /// in-process Hessian capture requested when the current snapshot has
    /// none; a run whose Hessian was not captured refuses with
    /// `driver.calculation.hessian-not-captured`.
    qcx::Result<Eigen::MatrixXd> Hessian();

    /// \returns The current snapshot, evaluating the energy first when this
    /// generation has none. The pointer stays valid after any later MoveTo.
    qcx::Result<std::shared_ptr<const CalculationSnapshot>> Snapshot();

    /// Admits a response state for use at the current reference.
    /// \param state A response state built from some snapshot's reference.
    /// \returns Nothing when the state's identity equals the current
    /// snapshot's; `driver.calculation.stale-response-state` otherwise, and
    /// `driver.calculation.no-reference` before the first evaluation of this
    /// generation.
    qcx::Result<void> AdmitResponseState(const qcx::response::ResponseState& state) const;

    /// \returns The generation the next snapshot carries (the MoveTo count).
    std::uint64_t Generation() const noexcept;

    /// \returns The number of driver runs performed so far (diagnostics).
    std::size_t RunCount() const noexcept;

    /// \returns The atom count.
    std::size_t AtomCount() const noexcept;

    /// \returns The run input at the current geometry (coordinates in Bohr).
    const qcx::io::RunInput& Input() const noexcept;

    /// \returns The run record of the last evaluation; empty before one.
    const std::optional<qcx::io::RunResult>& Record() const noexcept;

private:
    struct State;
    explicit Calculation(std::unique_ptr<State> state);
    qcx::Result<void> Evaluate(bool withGradient, bool withHessian = false);
    std::unique_ptr<State> _state;
};

} // namespace qcx::driver
