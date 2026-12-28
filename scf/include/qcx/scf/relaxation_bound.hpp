#pragma once

/// \file
/// The certified relaxation-error bound of a reduced-precision closed-shell
/// Hartree-Fock run.
///
/// The certificate takes the occupied orbitals a reduced-precision run
/// produced, re-orthonormalises them in double precision into an exact
/// projector P~, evaluates the Hartree-Fock energy at P~ in double precision
/// and bounds the remaining relaxation error against the nearest
/// double-precision local minimum P#:
///
///     E(P~) - E(P#) <= B = max over 0 <= s <= s1 of
///                         [4 ||g|| s - mu s^2 + 4 Gamma s^3 + 6 Gamma s^4],
///
/// where s = ||P - P~||_F / sqrt(2), g is the occupied-virtual block of the
/// double-precision Fock matrix at P~, mu is a lower bound on the orbital
/// Hessian at P~ and Gamma bounds the two-electron operator
/// (max(2 lambda_max(J), lambda_max(K))). B2 is the direction-aware refinement
/// from an approximate solve z of H z = g with residual r = H z - g,
///
///     B2 = 4 (z^T H z - 2 z^T r + ||r||^2 / mu)
///          + (4 ||g|| + 4 Gamma) s1^3 + 6 Gamma s1^4,
///
/// and the reported relaxation bound is min(B, B2). The theorem requires
/// mu > 0 and a positive root s1 of
/// mu s - 4 ||g|| - 4 Gamma s^2 - 6 Gamma s^3 = 0, where the bracket is
/// positive just above s1; a point whose orbital Hessian is not positive (a
/// saddle point) or whose orbital gradient is too large for the certified
/// radius is refused by name (`scf.relaxation-bound-unavailable`).
///
/// The curvature certificate is one Bunch-Kaufman LDL^T factorisation of
/// H - tau I at a downward-rounded tau = theta - ||r|| - m max(1, |theta|),
/// where theta is the lowest-mode Ritz value, r is an outward upper bound on
/// the lowest-mode residual of the orbital Hessian H and m is the margin.
/// Zero negative eigenvalues of the block-diagonal D, with the 2x2 pivot
/// inertia decided by verified exact determinant and trace signs, certify
/// lambda_min >= tau - ||E|| - shift rounding - symmetrisation rounding, and
/// mu is that lower bound with every non-negative reduction outward, where
/// ||E|| bounds the factorisation residual. A factorisation that counts a
/// negative eigenvalue retries once from a fresh start vector; a second
/// negative count, or a non-finite factorisation, refuses by name
/// (`scf.curvature-certificate-unavailable`), recording the negative pivot
/// count and the two attempts.
///
/// Everything in the bound is evaluated in double precision at P~. The
/// occupied orbitals are re-orthonormalised in the overlap metric
/// (C_occ (C_occ^T S C_occ)^(-1/2)) and completed to a full orthonormal basis
/// in which the orbital Hessian and its blocks are formed; the two-electron
/// integrals are the exact double-precision shell-quartet integrals
/// (un-screened), so no screening co-term enters the bound. The curvature
/// certificate fields and the evaluationBound summation term are outward
/// upper bounds; the radius bracket, its bisections and the B and B2
/// polynomial arithmetic are evaluated in ordinary binary64 and their
/// rounding is not yet enclosed by an outward envelope.
///
/// Implementation limits: the certificate currently uses the dense,
/// un-screened double-precision ERI tensor, which the integral engine admits
/// within its 2 GiB dense-tensor cap (about 100 basis functions for a
/// contracted basis, a rotation dimension of a few thousand). A basis whose
/// dense tensor estimate exceeds the cap is refused by name
/// (`scf.relaxation-bound-dense-limit`). The direct-builder or matrix-free
/// Hessian route, and the bound conditional on the lowest eigenvalue above
/// the rotation-dimension ceiling, are not implemented yet; the ceiling
/// option therefore guards the dense factorisation only.

#include "qcx/error.hpp"
#include "qcx/integrals/eri_dense.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::scf {

/// The status of the curvature bound a certificate reports.
/// \ingroup qcx-scf
enum class RelaxationBoundStatus : std::uint8_t {
    kCertified = 0, ///< mu is a certified lower bound on lambda_min of the orbital Hessian.
    kConditional = 1, ///< mu is the lowest-mode estimate theta; the bound holds conditional on
                      ///< lambda_min >= mu.
};

/// The broken-control modes of the acceptance tests. kNone is the only mode a
/// real run uses.
/// \ingroup qcx-scf
enum class RelaxationBoundControl : std::uint8_t {
    kNone = 0, ///< The certificate as specified.
    kFixedDensityOnly = 1, ///< Broken control: the reported relaxation bound is dropped and
                           ///< only the energy-evaluation term remains.
    kUncertifiedLowestMode = 2, ///< Broken control: mu is the lowest-mode Ritz value theta
                                ///< without the inertia certificate; the record says
                                ///< conditional.
    kOrbitalEnergyBlocks = 3, ///< Broken control: the diagonal Fock blocks stand in for the
                              ///< non-canonical F_oo and F_vv blocks of the orbital Hessian.
};

/// The relaxation-bound settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-scf
struct RelaxationBoundOptions {
    /// The dimension (o * v) ceiling of the dense curvature certificate; a
    /// rotation space larger than this is refused rather than formed densely.
    /// The dense ERI route bounds the rotation dimension well below this in
    /// practice; the limit that bites first is denseEriByteCap.
    std::size_t certificateDimensionCeiling = 20000;
    /// The byte cap on the exact un-screened double-precision ERI tensor of
    /// the dense certificate route; the default is the integral engine's
    /// dense-tensor cap. A basis whose dense tensor estimate exceeds the cap
    /// is refused by name (`scf.relaxation-bound-dense-limit`).
    std::size_t denseEriByteCap = qcx::integrals::kDenseEriTensorByteCap;
    /// The slack m of the one-shot shift
    /// tau = theta - ||r|| - m max(1, |theta|).
    double curvatureMargin = 1e-6;
    /// The lowest-mode Lanczos solve's residual tolerance.
    double lowestModeTolerance = 1e-7;
    /// The lowest-mode Lanczos solve's iteration cap.
    std::size_t lowestModeMaxIterations = 300;
    /// The broken-control mode; kNone on every real run.
    RelaxationBoundControl control = RelaxationBoundControl::kNone;
};

/// The certified relaxation-error bound and the numbers it was built from.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-scf
struct RelaxationBound {
    /// The status of the curvature bound.
    RelaxationBoundStatus status = RelaxationBoundStatus::kCertified;
    /// The broken-control mode the run used (kNone on a real run).
    RelaxationBoundControl control = RelaxationBoundControl::kNone;

    /// The reported total energy at P~ (electronic plus nuclear repulsion),
    /// Hartree.
    double totalEnergy = 0.0;
    /// The reported electronic energy at P~, Hartree.
    double electronicEnergy = 0.0;
    /// The nuclear repulsion energy, Hartree.
    double nuclearRepulsion = 0.0;
    /// Certified bound on |reported energy - exact double-precision E(P~)|:
    /// the summation term over the Fock build's sums and the trace. The
    /// rounding of building the density matrix from the occupied orbitals is
    /// outside it.
    double evaluationBound = 0.0;

    /// The shape of the reference state.
    std::size_t numBasisFunctions = 0;
    /// Occupied orbitals of the reference state.
    std::size_t numOccupied = 0;
    /// Virtual orbitals of the reference state.
    std::size_t numVirtual = 0;
    /// Orbital rotation dimension o * v.
    std::size_t rotationDimension = 0;
    /// ||C~_o^T C~_o - I||_F of the re-orthonormalised occupied orbitals in
    /// the orthonormal basis.
    double orthonormalityResidual = 0.0;
    /// The Frobenius norm of the orbital gradient g = C_o^T F(P~) C_v.
    double orbitalGradientNorm = 0.0;
    /// The two-electron norm Gamma = max(2 lambdaMaxCoulomb, lambdaMaxExchange).
    double gamma = 0.0;
    /// Largest eigenvalue of the Coulomb supermatrix.
    double lambdaMaxCoulomb = 0.0;
    /// Largest eigenvalue of the exchange supermatrix.
    double lambdaMaxExchange = 0.0;

    /// The lowest-mode Ritz value theta.
    double lowestModeValue = 0.0;
    /// Outward upper bound on the lowest-mode residual norm.
    double lowestModeResidual = 0.0;
    /// The shift margin m max(1, |theta|).
    double curvatureMargin = 0.0;
    /// The downward-rounded shifted pivot tau.
    double shiftedPivot = 0.0;
    /// Hessian-vector products spent in the lowest-mode solve.
    std::size_t lowestModeProducts = 0;
    /// The certified ||E|| bound of the factorisation residual; zero in the
    /// conditional control mode.
    double factorisationResidual = 0.0;
    /// Outward upper bound on the rounding of the shifted matrix H - tau I;
    /// already subtracted from mu and zero in the conditional control mode.
    double shiftRoundingUpper = 0.0;
    /// Outward upper bound on the rounding of the explicit symmetrisation
    /// 0.5 (H + H^T); already subtracted from mu.
    double symmetrisationErrorUpper = 0.0;
    /// Outward upper bound on the asymmetry 0.5 (H - H^T) that the
    /// symmetrisation removes.
    double asymmetryUpper = 0.0;
    /// Negative eigenvalues of D the factorisation counted; zero in the
    /// conditional control mode.
    std::size_t negativePivots = 0;
    /// Factorisations taken: 1, or 2 after the inertia retry; zero in the
    /// conditional control mode.
    std::size_t certificateAttempts = 1;
    /// The curvature lower bound the bounds were built with.
    double mu = 0.0;

    /// The certified radius s1.
    double radius = 0.0;
    /// The basic bound B, Hartree.
    double basicBound = 0.0;
    /// The refined bound B2, Hartree.
    double refinedBound = 0.0;
    /// The reported relaxation bound min(B, B2), Hartree; zero in the
    /// fixed-density-only control.
    double relaxationBound = 0.0;
    /// The reported total bound: relaxationBound + evaluationBound, Hartree.
    double totalBound = 0.0;
};

/// Certifies the relaxation-error bound at the projector of a
/// reduced-precision closed-shell Hartree-Fock state.
///
/// The occupied orbitals are re-orthonormalised in the overlap metric in
/// double precision, forming the exact projector P~; the exact
/// double-precision two-electron integrals of the molecule and basis are
/// built in the orthonormalised basis; the Fock matrix, the orbital gradient,
/// the orbital-Hessian matrix and its curvature certificate are evaluated at
/// P~; and the Theorem-1 bound (basic and refined) is reported, or the run is
/// refused by name.
/// \param molecule The molecule; coordinates in Bohr.
/// \param basisSet The basis the orbitals are expressed in.
/// \param overlap The AO overlap matrix S, n x n.
/// \param coreHamiltonian The AO core Hamiltonian H = T + V, n x n.
/// \param occupiedOrbitals The occupied orbitals the reduced-precision run
/// returned, n x o in the AO basis (the first o columns of its MO
/// coefficient matrix); they need only span the occupied subspace and are
/// re-orthonormalised here.
/// \param options The certificate settings.
/// \returns The bound and its record, or an Error: kInvalidArgument for a
/// shape mismatch, a non-symmetric overlap or a rank-deficient occupied span;
/// the named refusal `scf.relaxation-bound-unavailable` when the orbital
/// Hessian is not positive or the radius condition fails; the named refusal
/// `scf.curvature-certificate-unavailable` when the inertia certificate
/// counts a negative direction on both attempts; the named refusal
/// `scf.relaxation-bound-dense-limit` when the dense ERI tensor estimate
/// exceeds the byte cap; the integral engine's own errors otherwise.
/// \ingroup qcx-scf
qcx::Result<RelaxationBound> CertifyRelaxationBound(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basisSet,
                                                    const Eigen::MatrixXd& overlap,
                                                    const Eigen::MatrixXd& coreHamiltonian,
                                                    const Eigen::MatrixXd& occupiedOrbitals,
                                                    const RelaxationBoundOptions& options = {});

} // namespace qcx::scf
