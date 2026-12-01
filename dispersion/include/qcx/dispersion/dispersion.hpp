#pragma once

#include "qcx/dispersion/options.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace qcx::dispersion {

/// The resolved D3 parameter values, one member per published key.
/// \ingroup qcx-dispersion
struct D3ParameterValues {
    double s6 = 1.0; ///< Global C6 scale.
    double s8 = 1.0; ///< C8 scale.
    double rs6 = 1.0; ///< The a1 damping scale of the R^6 term.
    double alpha6 = 14.0; ///< The a2 exponent of the R^6 term.
    double rs8 = 1.0; ///< The a1 damping scale of the R^8 term.
    double alpha8 = 16.0; ///< The a2 exponent of the R^8 term.
};

/// The resolved D4 parameter values, one member per published key.
/// \ingroup qcx-dispersion
struct D4ParameterValues {
    double s6 = 1.0; ///< The dipole-dipole scale.
    double s8 = 0.0; ///< The dipole-quadrupole scale.
    double a1 = 0.0; ///< The Becke-Johnson damping scale.
    double a2 = 0.0; ///< The Becke-Johnson damping offset, Bohr.
    double s9 = 1.0; ///< The Axilrod-Teller-Muto three-body scale.
    double alp = 16.0; ///< The three-body zero-damping exponent.
};

/// A dispersion request resolved against its form's parameter table.
/// \ingroup qcx-dispersion
struct ResolvedDispersion {
    DispersionForm form = DispersionForm::kD3; ///< The selected form.
    DispersionParameterSource source = DispersionParameterSource::kMethod; ///< The value source.
    /// The preset name the values came from; absent for kExplicit, where the
    /// input stated every value itself.
    std::optional<std::string> parameterSet;
    /// The values the correction consumes, under the form they were resolved
    /// for.
    std::variant<D3ParameterValues, D4ParameterValues> parameters;
};

/// The input word of a dispersion form.
/// \param form The form.
/// \returns "d3" or "d4".
/// \ingroup qcx-dispersion
std::string_view ToString(DispersionForm form) noexcept;

/// The record word of a parameter source.
/// \param source The source.
/// \returns "method", "preset" or "explicit".
/// \ingroup qcx-dispersion
std::string_view ToString(DispersionParameterSource source) noexcept;

/// Resolves a run's dispersion request into the values the correction will
/// consume.
///
/// Exactly one source is honoured: the complete numeric set when the input
/// wrote one, otherwise the named preset, otherwise the run method's own
/// family looked up in the selected form's table. A name the table does not
/// carry is refused naming the name, the form and the `preset` remedy; a
/// partial numeric set is refused naming every missing key.
/// \param options The request as the parser read it.
/// \param methodFamily The family the no-parameter default reads: the
/// `[method] functional` on the Kohn-Sham lanes, "hf" on rhf/uhf. Empty when
/// the run names none, which makes the default unresolvable.
/// \returns The resolved values, or kInvalidArgument for a request the
/// form's contract does not admit.
/// \ingroup qcx-dispersion
qcx::Result<ResolvedDispersion> ResolveDispersion(const DispersionOptions& options,
                                                  std::string_view methodFamily);

/// Evaluates the resolved correction on a molecule.
///
/// The D3 arm is the zero-damping energy. The D4 arm is the default model's
/// energy: the two-body term plus the Axilrod-Teller-Muto three-body term,
/// with the electronegativity-equilibration charges evaluated at the
/// molecule's own total charge (`excgrid::D4Evaluate`, derivative order 0).
/// \param molecule The molecule, its coordinates in Bohr.
/// \param resolved The resolved form and values.
/// \returns The energy in Hartree (negative for attraction), or an Error: an
/// element the form does not cover is kUnimplemented, and a kernel-level
/// refusal is translated from excgrid.
/// \ingroup qcx-dispersion
qcx::Result<double> EvaluateDispersion(const molecule::Molecule& molecule,
                                       const ResolvedDispersion& resolved);

/// A dispersion correction's energy and its analytic coordinate gradient.
/// \ingroup qcx-dispersion
struct DispersionGradient {
    double energy = 0.0; ///< The correction's energy, Hartree (negative for attraction).
    /// The 3N derivatives in the molecule's atom order, Hartree/Bohr:
    /// `gradient(3 a + d)` differentiates with respect to the `d`-th
    /// Cartesian component of atom `a`. The sum over all atoms is the net
    /// force, which vanishes for an isolated molecule.
    Eigen::VectorXd gradient;
};

/// Evaluates the resolved correction and its analytic coordinate gradient.
///
/// The D3 arm is the zero-damping energy and its analytic gradient, from the
/// same kernel and parameter resolution as EvaluateDispersion. The D4 arm is
/// the **charge-relaxed** coordinate gradient: every geometry dependence of
/// the two-body and three-body coefficients is differentiated, through the
/// weight coordination numbers, the charge coordination numbers and the
/// electronegativity-equilibration charges, with the charge response as one
/// adjoint solve on the energy pass's kept factor (`excgrid::D4Evaluate`,
/// derivative order 1). The gradient is the derivative of the energy
/// EvaluateDispersion returns, not a frozen-coefficient approximation of it.
/// \param molecule The molecule, its coordinates in Bohr.
/// \param resolved The resolved form and values.
/// \returns The energy in Hartree and the 3N gradient in Hartree/Bohr, or an
/// Error: an element the form does not cover or a kernel-level refusal is
/// translated from excgrid.
/// \ingroup qcx-dispersion
qcx::Result<DispersionGradient> EvaluateDispersionGradient(const molecule::Molecule& molecule,
                                                           const ResolvedDispersion& resolved);

/// A dispersion correction's energy and its analytic coordinate Hessian.
/// \ingroup qcx-dispersion
struct DispersionHessian {
    double energy = 0.0; ///< The correction's energy, Hartree (negative for attraction).
    /// The 3N x 3N second derivatives in the molecule's atom order,
    /// Hartree/Bohr^2: `hessian(3 a + d, 3 b + e)` differentiates twice with
    /// respect to the `d`-th and `e`-th Cartesian components of atoms `a` and
    /// `b`. The sum over every atom of one row's 3-vector vanishes, because
    /// the correction depends on interatomic distances alone and a uniform
    /// translation is not a deformation; the matrix is symmetric.
    Eigen::MatrixXd hessian;
};

/// Evaluates the resolved correction and its analytic coordinate Hessian.
///
/// Both arms are analytic derivatives of the energy EvaluateDispersion
/// returns. D3 evaluates the zero-damping Hessian
/// (`excgrid::D3Evaluate`, order 2, the zero-damping scheme the `d3` form
/// ships). D4 evaluates the charge-relaxed Hessian
/// (`excgrid::D4Evaluate`, order 2): the fixed-coefficient pair and triple
/// second derivatives, the mixed and internal-variable blocks through the
/// coordination numbers and the charges, and the charge response as one
/// constrained solve per coordinate direction on the kept factor.
/// \param molecule The molecule, its coordinates in Bohr.
/// \param resolved The resolved form and values.
/// \returns The energy in Hartree and the (3N x 3N) Hessian in
/// Hartree/Bohr^2, or an Error: an element the form does not cover or a
/// kernel-level refusal is translated from excgrid.
/// \ingroup qcx-dispersion
qcx::Result<DispersionHessian> EvaluateDispersionHessian(const molecule::Molecule& molecule,
                                                         const ResolvedDispersion& resolved);

/// The resolved values under the form's own key names.
///
/// The map is what a run record carries, so a reader sees the numbers the
/// correction consumed under the vocabulary the input would use to state
/// them: d3 gives s6, s8, rs6, alpha6, rs8 and alpha8; d4 gives s6, s8, a1,
/// a2, s9 and alp (the last two state the Axilrod-Teller-Muto term the
/// evaluation sums).
/// \param resolved The resolved request.
/// \returns The values, keyed by the form's parameter names.
/// \ingroup qcx-dispersion
std::map<std::string, double> ParameterMap(const ResolvedDispersion& resolved);

} // namespace qcx::dispersion
