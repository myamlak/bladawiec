#pragma once

/// \file
/// The transition properties of one excited state: the length- and
/// velocity-form transition dipoles, the oscillator strengths, the natural
/// transition orbitals, the state's `<S^2>` and its dominant orbital pairs.
///
/// The transition moments are the matrix elements of the electronic dipole
/// operator `-r` (the multipole convention: minus the coordinate matrix
/// element) and of the real derivative operator `grad` between the reference
/// state and the excited state, in atomic units. The length form contracts
/// the `X + Y` amplitude combination and the velocity form the `X - Y`
/// combination; for a Tamm-Dancoff state `Y` is empty and both reduce to
/// `X`. The spin-adapted closed-shell singlet carries the factor `sqrt(2)`
/// of the singlet excitation operator, a closed-shell triplet has zero
/// transition moments of any spin-independent operator, and an unrestricted
/// state sums the two spin blocks. The length-form oscillator strength is
/// `f_L = (2/3) w |mu|^2` and the velocity-form one is `f_V = (2/3) |v|^2 / w`;
/// the length-velocity gap is a basis-quality diagnostic, not an identity of
/// a finite basis.

#include "qcx/error.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::response {

/// \ingroup qcx-response
/// The natural transition orbitals of one excited state.
///
/// For the closed-shell singlet and triplet couplings the transition
/// amplitude matrix in the occupied-virtual molecular-orbital basis,
///     M = (X + Y)   (o x v),
/// is decomposed by the singular value decomposition `M = U S V^T`; the hole
/// NTOs are the AO columns `C_occ U` and the particle NTOs the AO columns
/// `C_vir V`, orthonormal in the AO overlap metric. For the unrestricted
/// coupling the spin-summed transition density in the AO basis,
///     D = sum_sigma C_occ,sigma (X + Y)_sigma C_vir,sigma^T,
/// is analysed in the Loewdin metric so the orbitals stay orthonormal in the
/// overlap metric `S`: with `S = S^(1/2) S^(1/2)` and `T = S^(1/2) D S^(1/2)`
/// decomposed as `T = U' S' V'^T`, the holes are `S^(-1/2) U'` and the
/// particles `S^(-1/2) V'`. In both cases the weights are the squared
/// singular values of the metric-orthonormal amplitude matrix normalised to
/// sum to one, descending, and pairs whose weight is below 1e-12 are not
/// kept.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct NaturalTransitionOrbitals {
    /// Squared singular values normalised to sum one, descending.
    std::vector<double> weights;
    /// Hole NTOs as AO coefficient columns, numBasisFunctions x weights.size().
    Eigen::MatrixXd holes;
    /// Particle NTOs as AO coefficient columns, numBasisFunctions x weights.size().
    Eigen::MatrixXd particles;
};

/// \ingroup qcx-response
/// One dominant occupied-to-virtual amplitude pair of a state.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct DominantPair {
    /// Occupied orbital index, 0-based, within the active occupied block (the
    /// alpha block for an unrestricted state).
    std::size_t occupied = 0;
    /// Virtual orbital index, 0-based, within the virtual block.
    std::size_t virtualIndex = 0;
    /// 0 for a closed-shell spatial pair or an alpha pair; 1 for a beta pair.
    std::uint8_t spin = 0;
    /// The normalised squared amplitude weight `(X + Y)_ia^2 / sum (X + Y)^2`.
    double weight = 0.0;
};

/// \ingroup qcx-response
/// The transition properties of one excited state.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct TransitionProperties {
    /// The length-form electronic transition dipole `<0|mu|n>`, atomic
    /// units, with the electron charge -1 (minus the coordinate matrix
    /// element); zero for a closed-shell triplet.
    Eigen::Vector3d lengthDipole = Eigen::Vector3d::Zero();
    /// The real velocity-form transition moment `<0|grad|n>`, atomic units;
    /// zero for a closed-shell triplet.
    Eigen::Vector3d velocityDipole = Eigen::Vector3d::Zero();
    /// Length-form oscillator strength `(2/3) w |mu|^2`, dimensionless.
    double oscillatorStrengthLength = 0.0;
    /// Velocity-form oscillator strength `(2/3) |v|^2 / w`, dimensionless.
    double oscillatorStrengthVelocity = 0.0;
    /// `<S^2>` of the state: zero for a closed-shell singlet, two for a
    /// closed-shell triplet, and for an unrestricted Tamm-Dancoff state the
    /// spin-squared expectation computed from its spin densities and the
    /// alpha-beta orbital overlap. Left at zero with `spinSquaredComputed`
    /// false for an unrestricted state carrying Y amplitudes (RPA), where
    /// this entry does not evaluate the spin-squared expectation.
    double spinSquared = 0.0;
    /// Whether `spinSquared` holds a computed expectation value; false only
    /// for an unrestricted state with Y amplitudes.
    bool spinSquaredComputed = true;
    /// Natural transition orbitals from the SVD of the transition amplitude
    /// matrix.
    NaturalTransitionOrbitals nto;
    /// The dominant amplitude pairs with weight at least 0.1, descending.
    std::vector<DominantPair> dominantPairs;
};

/// \ingroup qcx-response
/// Computes the transition properties of one excited state.
///
/// The state vector is read in the rotation space's layout (the
/// `activeIndices` list when the space is restricted, the full layout
/// otherwise). The length dipole contracts the AO dipole matrices with the
/// `(X + Y)` spin blocks, the velocity moment contracts the AO derivative
/// matrices `<mu| d/dr_k |nu>` with the `(X - Y)` blocks; both omit the
/// nuclear term, which has no off-diagonal matrix element.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The paired-response reference the state was solved at:
/// its alpha blocks, plus its beta blocks for the unrestricted coupling.
/// \param space The rotation space the state lives in: its coupling,
/// occupied and virtual counts and active-index list.
/// \param state The excited state: its positive energy and its X (and,
/// for a future RPA state, Y) amplitudes.
/// \returns The transition properties, or an Error: kInvalidArgument for a
/// shape or layout mismatch, a non-positive excitation energy, a zero state
/// vector, an unserved spin coupling or an unrestricted spin-squared request
/// on an incomplete orbital set; the integral builders' own error.
qcx::Result<TransitionProperties> ComputeTransitionProperties(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const ResponseReference& reference,
    const RotationSpace& space,
    const ExcitedState& state);

} // namespace qcx::response
