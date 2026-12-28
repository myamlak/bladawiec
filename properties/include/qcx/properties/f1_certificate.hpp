#pragma once

/// \file
/// The F1 production certificate for the exchange-correlation curvature
/// remainder at a converged closed-shell reference.
///
/// The certificate rebuilds the midpoint Fock matrix and the full
/// occupied-virtual orbital Hessian at the re-orthonormalised occupied
/// projector in double precision, certifies a lower curvature bound by
/// Weyl's inequality, and (for a density functional) bounds the
/// exchange-correlation remainder and point-evaluation error on the
/// certificate grid through excgrid's public interval API. The reported
/// relaxation-energy bound is the Theorem-1 bound of the SCF relaxation
/// certificate extended with the exchange-correlation curvature bound.
///
/// Expected physics or capability refusals are returned as a successful
/// \c qcx::Result holding a record with \c status == \c kRefused, the stable
/// refusal id and its message. Only unexpected internal or allocation
/// failures are returned as a \c qcx::Error.

#include "qcx/error.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/scf/gradient_reference.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties {

/// Whether an F1 certificate record is an offer, a refusal or a prototype
/// declared-table row.
/// \ingroup qcx-properties
enum class F1CertificateStatus : std::uint8_t {
    kOffered = 0, ///< A qcx-model offer for the requested slice.
    kRefused = 1, ///< A named refusal; see F1CertificateRecord::refusalId.
    kPrototype = 2, ///< A declared-table prototype record, never a production offer.
};

/// What the record certifies: a probe of declared external tables or the
/// qcx model itself. Status and scope are independent immutable facts: a
/// declared-tables success is a prototype, a qcx-model success is an offer,
/// and a failure is a refusal in either scope.
/// \ingroup qcx-properties
enum class F1CertificateScope : std::uint8_t {
    kDeclaredTables = 0, ///< A declared-table prototype.
    kQcxModel = 1, ///< The qcx model.
};

/// The reference problem a certificate row evaluates. The two models carry
/// distinct identifiers and claim strings and must never be conflated.
/// \ingroup qcx-properties
enum class F1ReferenceModel : std::uint8_t {
    kRepresentedFp64Inputs = 0, ///< Exact-real evaluation over represented FP64 input arrays.
    kExactGaussianFiniteBasis = 1, ///< Exact finite-basis Gaussian reference.
};

/// How the reported curvature lower bound was certified.
/// \ingroup qcx-properties
enum class F1MuCertificateKind : std::uint8_t {
    kCertifiedInertia = 0, ///< Certified inertia bound of the represented fp64 matrix.
    kCertifiedWeyl = 1, ///< Inertia bound minus the matrix-construction Weyl envelope.
    kConditionalDavidson = 2, ///< Conditional lowest-mode estimate, not a certified bound.
};

/// The J/K builder family that produced the input iteration.
/// \ingroup qcx-properties
enum class F1BuilderRoute : std::uint8_t {
    kDirectExact = 0, ///< Exact four-index direct J and K.
    kRiJ = 1, ///< RI-J Coulomb with four-index exchange.
    kRiJk = 2, ///< RI-J Coulomb and RI-K exchange.
    kLinK = 3, ///< LinK exchange.
    kQfmmJ = 4, ///< QFMM Coulomb.
    kSnK = 5, ///< Screened or seminumerical exchange.
    kDisk = 6, ///< Disk-backed assembly.
    kDevice = 7, ///< Device-backed assembly.
};

/// The floating-point precision of the input SCF iteration.
/// \ingroup qcx-properties
enum class F1IterationPrecision : std::uint8_t {
    kFp64 = 0, ///< Double precision.
    kFp32 = 1, ///< Reduced precision; requires certified assembly bounds.
};

/// The iteration builders' own certified error output. All four bounds are
/// in Hartree at the stated density/reference. They remain separate from the
/// F1 relaxation bound; a consumer may compose them only under a separately
/// proved common functional / norm / unit contract.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1AssemblyErrorBounds {
    bool certified = false; ///< True when all four finite non-negative bounds are supplied.
    double jkFockFrobeniusUpper = 0.0; ///< Eh, Frobenius norm.
    double xcFockFrobeniusUpper = 0.0; ///< Eh, Frobenius norm.
    double jkEnergyUpper = 0.0; ///< Eh, total energy.
    double xcEnergyUpper = 0.0; ///< Eh, total energy.
    std::string provenance; ///< The builder's own provenance text.
};

/// Provenance supplied by the SCF/driver, not inferred from a functional
/// name or a post-run label.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1RunProvenance {
    F1BuilderRoute builder = F1BuilderRoute::kDirectExact; ///< The input builder family.
    F1IterationPrecision iterationPrecision = F1IterationPrecision::kFp64; ///< Input precision.
    F1AssemblyErrorBounds assemblyBounds; ///< Required for a reduced-precision input.
    std::string basisName; ///< The basis name the run used, recorded in the certificate.
    /// Optional content digest of the SCF/driver run's inputs. When
    /// non-empty it is recorded as the `scf_provenance=...` entry of
    /// F1CertificateRecord::inputDigests and hashed into the builder digest;
    /// it is opaque to the certificate.
    std::string inputDigest;
    std::string qcxRevision; ///< Revision of the qcx library used for the run.
    std::string excgridRevision; ///< Revision of the linked excgrid library.
    std::string boysRevision; ///< Revision of the Boys-function backend.
    std::string compilerAndVersion; ///< Compiler and version string.
    std::string libmAndVersion; ///< Math library and version string.
    std::string floatingPointMode; ///< Rounding, underflow and FMA mode description.
    std::string integralFamilyAndScreen; ///< Integral family and screening description.
    std::string xcMathBackend; ///< XC transcendental math backend description.
};

/// Dense inertia / interval settings for F1.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1CertificateOptions {
    F1CertificateScope scope = F1CertificateScope::kQcxModel; ///< The record's scope.
    std::string functional; ///< "hf" or an excgrid interval-supported name.
    grid::XcGridSettings grid; ///< The certificate grid settings.
    double xcScreeningTolerance = 0.0; ///< Must be 0: the certificate grid is dense.
    grid::XcBatchSettings xcBatch; ///< The certificate grid's batch granularity.
    std::size_t rotationDimensionCeiling = 20000; ///< Dense curvature dimension ceiling.
    std::size_t denseEriByteCap = 2ULL * 1024ULL * 1024ULL * 1024ULL; ///< Dense ERI cap, bytes.
    double curvatureMargin = 1e-6; ///< The Bunch-Kaufman shift margin.
    double lowestModeTolerance = 1e-7; ///< The lowest-mode solve residual tolerance.
    std::size_t lowestModeMaxIterations = 300; ///< The lowest-mode solve iteration cap.
    bool allowConditionalDavidson = false; ///< Permit a conditional lowest-mode estimate.
    double stationarityTolerance = 1e-7; ///< The max|2 F_ai| stationarity gate.
    bool requireProductionMargin = true; ///< Require C_xc <= muLower / 2.
    std::optional<F1ReferenceModel> referenceModel; ///< Must be declared explicitly.
    F1RunProvenance provenance; ///< Supplied builder and input provenance.
};

/// The audited component breakdown of the assembled orbital-Hessian
/// construction-error envelope. Hessian-valued fields are in Hartree per
/// squared rotation angle; the two orbital-gradient fields are in Hartree per
/// rotation angle and are kept out of the Hessian Weyl subtraction.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1HessianBuildEnvelope {
    double hfEriTransformUpper = 0.0; ///< Four ERI half-transforms.
    double hfFockContractionUpper = 0.0; ///< J/K supermatrix and Fock contractions.
    double hfMoBlockUpper = 0.0; ///< F_oo, F_vv and G_ai MO block projections.
    double hfHessianActionUpper = 0.0; ///< G(Delta), projections, columns and symmetrisation.
    double xcDerivativeIntervalUpper = 0.0; ///< XC derivative interval envelope.
    double xcPotentialBlockUpper = 0.0; ///< XC potential into the non-canonical blocks.
    double xcKernelActionUpper = 0.0; ///< 4 * XcKernelAction unit-vector columns.
    double xcGridAccumulationUpper = 0.0; ///< |w| grid sum and accumulation rounding.
    double aoEvaluationUpper = 0.0; ///< AO value/gradient input enclosure.
    double overlapTransformUpper = 0.0; ///< S^{-1/2} and occupied-frame enclosure.
    double totalUpper = 0.0; ///< Hessian-only sum used in the Weyl subtraction.
    double hfOrbitalGradientErrorUpper = 0.0; ///< HF G_ai construction error, not in totalUpper.
    double xcOrbitalGradientErrorUpper = 0.0; ///< XC G_ai construction error, not in totalUpper.
    std::size_t rotationDimension = 0; ///< o * v.
    std::size_t gridPoints = 0; ///< Live grid points in the XC walk.
    std::size_t unitActions = 0; ///< Unit-vector XcKernelAction calls.
    bool allTermsCertified = false; ///< True only when every required term is enclosed.
};

/// The geodesic and frame data carried with the fail-closed Part-B radii
/// evidence. Values are outward upper bounds; zeros on a refusal mean the
/// quantity was not reached before the refusal.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1ProjectorPathEvidence {
    std::optional<double> sChordUpper; ///< Chord radius s_ch = ||P - P_0||_F / sqrt(2).
    std::optional<double>
        geodesicLengthUpper; ///< L <= asin(sChordUpper), requiring sChordUpper < 1.
    std::optional<double> overlapMinEigenvalueLower; ///< Lower bound on lambda_min(S).
    std::optional<double> overlapInverseSqrtResidualUpper; ///< Certified S^{-1/2} enclosure.
    std::optional<double> occupiedProjectorResidualUpper; ///< Occupied-frame/projector residual.
    std::optional<std::size_t> occupiedRank; ///< Occupied spatial orbitals.
    std::string proofVersion; ///< The radius proof identifier bound to the record.
};

/// The represented-input provenance fields of an F1 certificate record.
/// The JSON serialization uses the canonical snake_case keys
/// basis_digest, geometry_digest, grid_digest, ao_value_gradient_stream_digest,
/// overlap_digest, eri_stream_digest, density_or_projector_digest,
/// qcx_revision, excgrid_revision, boys_revision, compiler_and_version,
/// libm_and_version, floating_point_mode, integral_family_and_screen and
/// xc_math_backend.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1InputProvenance {
    std::optional<F1ReferenceModel> referenceModel; ///< Selected reference model, if declared.
    std::string basisDigest; ///< basis_digest.
    std::string geometryDigest; ///< geometry_digest.
    std::string gridDigest; ///< grid_digest.
    std::string aoValueGradientStreamDigest; ///< ao_value_gradient_stream_digest.
    std::string overlapDigest; ///< overlap_digest.
    std::string eriStreamDigest; ///< eri_stream_digest.
    std::string densityOrProjectorDigest; ///< density_or_projector_digest.
    std::string qcxRevision; ///< qcx_revision.
    std::string excgridRevision; ///< excgrid_revision.
    std::string boysRevision; ///< boys_revision.
    std::string compilerAndVersion; ///< compiler_and_version.
    std::string libmAndVersion; ///< libm_and_version.
    std::string floatingPointMode; ///< floating_point_mode.
    std::string integralFamilyAndScreen; ///< integral_family_and_screen.
    std::string xcMathBackend; ///< xc_math_backend.
};

/// The semantic declarations of an F1 certificate record. The JSON
/// serialization uses the canonical snake_case keys basis_convention,
/// grid_semantics, exact_integral_semantics, overlap_semantics, xc_semantics
/// and numerical_environment.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1RecordSemantics {
    std::string basisConvention; ///< basis_convention.
    std::string gridSemantics; ///< grid_semantics.
    std::string exactIntegralSemantics; ///< exact_integral_semantics.
    std::string overlapSemantics; ///< overlap_semantics.
    std::string xcSemantics; ///< xc_semantics.
    std::string numericalEnvironment; ///< numerical_environment.
};

/// The strict XC box/provenance declarations carried by an F1 certificate
/// record (empty/false until a strict excgrid box evaluation is consumed).
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1XcProvenance {
    std::string intervalProgramVersion; ///< xc_interval_program_version.
    std::string transcendentalBackend; ///< xc_transcendental_backend.
    std::string transcendentalLibraryVersion; ///< xc_transcendental_library_version.
    std::uint32_t precisionBits = 0; ///< xc_transcendental_precision_bits.
    bool correctlyRoundedTranscendentals = false; ///< xc_correctly_rounded_transcendentals.
    bool ieeeArithmeticContractVerified = false; ///< xc_ieee_arithmetic_contract_verified.
    bool certificateCapable = false; ///< xc_certificate_capable.
};

/// The input-enclosure ledger of an F1 certificate record. The JSON
/// serialization uses the canonical snake_case keys lambda_min_s_lower,
/// epsilon_x_upper, occupied_frame_error_upper, projector_error_upper,
/// ao_value_radius_max, ao_gradient_radius_max, eri_e0_max, eri_weighted_e0,
/// rho_width_max, sigma_width_max, xc_potential_error_norm,
/// xc_action_error_norm, one_electron_error_norm, contraction_rounding_norm,
/// hessian_input_error_norm, eri_exact_gaussian_error_bound and
/// eri_reference_values. Unavailable or unreached terms are std::nullopt and
/// are omitted from the JSON rather than serialized as zero; a present value
/// is a computed bound. inputEnclosureCertified is derived from the present
/// required terms and is false while any required term is absent.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1InputEnclosureLedger {
    std::optional<double> lambdaMinSLower; ///< lambda_min_s_lower.
    std::optional<double> epsilonXUpper; ///< epsilon_x_upper.
    std::optional<double> occupiedFrameErrorUpper; ///< occupied_frame_error_upper.
    std::optional<double> projectorErrorUpper; ///< projector_error_upper.
    std::optional<double> aoValueRadiusMax; ///< ao_value_radius_max.
    std::optional<double> aoGradientRadiusMax; ///< ao_gradient_radius_max.
    std::optional<double> eriE0Max; ///< eri_e0_max; not claimed for Model B.
    std::optional<double> eriWeightedE0; ///< eri_weighted_e0; not claimed for Model B.
    std::optional<double> rhoWidthMax; ///< rho_width_max.
    std::optional<double> sigmaWidthMax; ///< sigma_width_max.
    std::optional<double> xcPotentialErrorNorm; ///< xc_potential_error_norm.
    std::optional<double> xcActionErrorNorm; ///< xc_action_error_norm.
    std::optional<double> oneElectronErrorNorm; ///< one_electron_error_norm.
    std::optional<double> contractionRoundingNorm; ///< contraction_rounding_norm.
    std::optional<double> hessianInputErrorNorm; ///< hessian_input_error_norm.
    std::optional<double> eriExactGaussianErrorBound; ///< null for Model B; E0 bound otherwise.
    std::string eriReferenceValues; ///< eri_reference_values.
};

/// Immutable values emitted by the F1 certificate. All energies and
/// curvatures are in Hartree; s1/sBox are dimensionless projector radii.
/// `densityErrorUpper` is the spin-summed density Frobenius bound in the
/// orthonormal representation, 2 sqrt(2) s1; it is not an unweighted AO
/// Frobenius norm.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct F1CertificateRecord {
    F1CertificateStatus status = F1CertificateStatus::kRefused; ///< Offer, refusal or prototype.
    F1CertificateScope scope = F1CertificateScope::kQcxModel; ///< The record's scope.
    std::string functional; ///< The requested functional name.
    std::string intervalTierVersion; ///< Runtime excgrid interval tier string.
    std::string basisName; ///< The basis name from the provenance.
    std::string gridFingerprint; ///< Canonical content digest of the certificate grid.
    std::vector<std::string> inputDigests; ///< Label=sha256:digest component strings.

    double muLower = 0.0; ///< Certified lower bound on the exact midpoint Hessian curvature.
    double gammaUpper = 0.0; ///< Upper bound on the two-electron + XC curvature norm.
    double xcC3Upper = 0.0; ///< Cubic path-jet remainder upper coefficient, Eh.
    double xcC2Upper = 0.0; ///< Diagonal C2 upper coefficient, Eh.
    double xcCurvatureUpper = 0.0; ///< xcC3Upper + xcC2Upper, Eh.
    double s1 = 0.0; ///< Final certified projector radius.
    double sBox = 0.0; ///< Geodesic box length L = asin(sChordUpper) used by the XC boxes.
    double densityErrorUpper = 0.0; ///< 2 sqrt(2) s1 in the orthonormal representation.
    double energyErrorUpper = 0.0; ///< relaxationErrorUpper + fp64EvaluationErrorUpper.
    std::size_t pathJetPoints = 0; ///< Grid points whose bound took route 3.
    std::size_t fallbackPoints = 0; ///< Grid points whose bound took certified route 1.
    std::size_t refusedPoints = 0; ///< Grid points whose bound was refused.
    std::string refusalId; ///< Empty on success; the named refusal otherwise.

    // Additional audit fields: never fold builder errors into the relaxation
    // bound without a proved unit-consistent composition.
    F1MuCertificateKind muCertificateKind =
        F1MuCertificateKind::kCertifiedInertia; ///< Curvature certificate route.
    double gammaJkUpper = 0.0; ///< J/K-only Gamma upper bound.
    double hessianBuildErrorUpper = 0.0; ///< Weyl envelope of the Hessian construction.
    double densityProjectorDifferenceUpper = 0.0; ///< ||D_ref - 2 P_occ||_F upper bound.
    double fp64EvaluationErrorUpper = 0.0; ///< Midpoint energy evaluation envelope, Eh.
    double relaxationErrorUpper = 0.0; ///< Theorem-1 relaxation envelope, Eh.
    double jkFockAssemblyErrorUpper = 0.0; ///< Input iteration J/K Fock bound, Eh.
    double xcFockAssemblyErrorUpper = 0.0; ///< Input iteration XC Fock bound, Eh.
    double jkEnergyAssemblyErrorUpper = 0.0; ///< Input iteration J/K energy bound, Eh.
    double xcEnergyAssemblyErrorUpper = 0.0; ///< Input iteration XC energy bound, Eh.
    double xcToMuRatio = 0.0; ///< xcCurvatureUpper / muLower.
    bool productionMarginPassed = false; ///< True when xcCurvatureUpper <= muLower / 2.
    std::string refusalMessage; ///< Empty on success; the refusal's human-readable message.
    F1HessianBuildEnvelope hessianEnvelope; ///< Audit breakdown of the Hessian build envelope.
    F1ProjectorPathEvidence projectorPath; ///< Fail-closed geodesic and frame evidence.
    bool hessianEnvelopeAvailable = false; ///< True once the assembled Hessian envelope exists.
    bool hessianBuildEnvelopeCertified =
        false; ///< True only when every envelope term is certified.
    std::optional<F1ReferenceModel> referenceModel; ///< Selected reference model, if declared.
    std::string claimString; ///< Model B or Model A claim string.
    F1InputProvenance inputProvenance; ///< Canonical input provenance fields.
    F1RecordSemantics semantics; ///< Canonical semantic declarations.
    F1InputEnclosureLedger inputLedger; ///< Canonical input-enclosure ledger.
    std::optional<F1XcProvenance> xcProvenance; ///< Strict XC box provenance; null for HF.
    bool inputEnclosureCertified = false; ///< Derived from the present required ledger terms.
};

/// Certifies the F1 curvature and relaxation bound at a converged closed-shell
/// reference.
///
/// The overlap and core Hamiltonian must be the exact matrices used by the
/// SCF run. \p reference must be a validated, converged closed-shell
/// reference. The result contains a record even for an expected named
/// refusal; only unexpected internal / allocation failures return qcx::Error.
/// \param molecule The molecule the reference belongs to.
/// \param basisSet The basis the reference orbitals are expressed in.
/// \param reference The converged closed-shell SCF reference.
/// \param overlap The AO overlap matrix S, numBasisFunctions x numBasisFunctions.
/// \param coreHamiltonian The AO core Hamiltonian H = T + V, same shape.
/// \param options The certificate slice, grid, curvature and provenance settings.
/// \returns The certificate record (offered, prototype or refused), or an
/// Error for an unexpected internal or allocation failure.
/// \ingroup qcx-properties
qcx::Result<F1CertificateRecord> CertifyXcCurvature(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basisSet,
                                                    const qcx::scf::ScfGradientReference& reference,
                                                    const Eigen::MatrixXd& overlap,
                                                    const Eigen::MatrixXd& coreHamiltonian,
                                                    const F1CertificateOptions& options);

/// The canonical reference_model string for a reference model.
/// \param model The reference model.
/// \returns "represented_fp64_inputs_v1", "exact_finite_basis_gaussian", or
/// an empty string for an unknown enum value.
/// \ingroup qcx-properties
std::string F1ReferenceModelName(F1ReferenceModel model);

/// The canonical claim_string for a reference model.
/// \param model The reference model.
/// \returns "represented_fp64_inputs", "exact_finite_basis_gaussian", or an
/// empty string for an unknown enum value.
/// \ingroup qcx-properties
std::string F1ClaimString(F1ReferenceModel model);

/// Checked serialization of a certificate record as a JSON object. Rejects
/// non-finite numeric fields, unknown enum values, missing status-dependent
/// proof blocks and incomplete offered records instead of emitting string
/// sentinels or default values.
/// \param record The certificate record.
/// \returns The UTF-8 JSON object text, or an invalid-argument error.
/// \ingroup qcx-properties
qcx::Result<std::string> TryF1CertificateRecordToJson(const F1CertificateRecord& record);

/// Compatibility wrapper around TryF1CertificateRecordToJson.
/// \param record The certificate record.
/// \returns The UTF-8 JSON object text, or an empty string when the record is
/// rejected by the checked serializer.
/// \ingroup qcx-properties
std::string F1CertificateRecordToJson(const F1CertificateRecord& record);

} // namespace qcx::properties
