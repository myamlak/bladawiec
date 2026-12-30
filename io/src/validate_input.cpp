// Semantic validation of the parsed run input. See
// validate_input.hpp for the parser/validator/driver division of labor.

#include "qcx/io/validate_input.hpp"

#include "qcx/basisset/basis_set.hpp"
#include "qcx/dispersion/dispersion.hpp"
#include "qcx/integrals/aux_basis.hpp"
#include "qcx/molecule/elements.hpp"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::io {
namespace {

// The bundled basis data root: the same compile definition the driver and
// the basisset tests use (io/CMakeLists.txt) - never a hardcoded path.
const std::filesystem::path kDataRoot(QcxBasisDataDir);

// Resolves one basis name exactly as the driver does (ParseNwchemDirectory
// on the bundled data root).
qcx::Result<qcx::basisset::BasisSet> LoadBasis(std::string_view name) {
    return qcx::basisset::ParseNwchemDirectory((kDataRoot / std::string(name)).string());
}

// The unresolved-name message: the name, and the parse's own reason.
std::string UnresolvedBasisMessage(std::string_view name, const qcx::Error& error) {
    return "cannot load basis \"" + std::string(name) + "\": " + error.message;
}

// The effective-core-potential refusal for the ORBITAL basis. The BSE corpus
// carries, per element, whether the basis replaces the core electrons
// (BasisSet::Ecps(), filled by the NWChem parser from `SYMBOL nelec N`), so
// this rule walks that metadata and never matches the basis's own name. Only
// the elements the run contains count: one directory mixes all-electron and
// ECP-carrying entries (def2-SVP is all-electron through Kr and replaces the
// core above), and an element without an ECP entry is an all-electron request
// that is unaffected. The message names the basis, each offending element and
// the core count: with no ECP term in the one-electron Hamiltonian the run
// keeps those core electrons, so its energy and electron count would describe
// a system the basis does not.
std::optional<std::string> EcpBasisIssue(std::string_view name,
                                         const qcx::basisset::BasisSet& basis,
                                         std::span<const int> atomicNumbers) {
    std::string elements;

    for (const qcx::basisset::EcpDefinition& ecp : basis.Ecps())
    {
        if (std::find(atomicNumbers.begin(), atomicNumbers.end(), ecp.atomicNumber) ==
            atomicNumbers.end())
        {
            continue;
        }

        const qcx::molecule::ElementData* element = qcx::molecule::FindElement(ecp.atomicNumber);
        const std::string symbol = element != nullptr ? std::string(element->symbol)
                                                      : "Z=" + std::to_string(ecp.atomicNumber);

        if (!elements.empty())
        {
            elements += ", ";
        }

        elements += symbol + " (core " + std::to_string(ecp.coreElectronCount) + ")";
    }

    if (elements.empty())
    {
        return std::nullopt;
    }

    return "basis \"" + std::string(name) + "\" carries an effective-core potential for " +
           elements +
           "; effective-core potentials are not implemented, so the core electrons are not "
           "removed and the energy and electron count would be wrong (use an all-electron "
           "basis)";
}

// The closed-shell multiplicity rule of one method word, carried by a method
// whose restricted density has no spin polarization (so a multiplicity above
// one would be run as the singlet state and reported as the state that was
// asked for): the method's own word, and the open-shell-native method an
// open-shell request belongs to instead.
struct ClosedShellRule {
    std::string_view word; ///< The [method] word the rule is for.
    std::string_view openShellWord; ///< Where an open-shell request belongs.
};

// The exhaustiveness guard around the classifier below. The diagnostics have
// to be promoted here to be worth anything: MSVC emits C4062/C4061 for an
// unhandled enumerator at neither /W3 nor /W4 (both are off-by-default), GCC
// emits nothing without -Wall, and Clang's -Wswitch is a warning nobody
// reads. C4061 and -Wswitch-enum are the variants that also catch a
// `default:` arm added to silence the check. Only this function is in the
// region; every other switch in the translation unit keeps the project's
// default diagnostic settings.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(error : 4061)
#pragma warning(error : 4062)
#elif defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wswitch"
#pragma clang diagnostic error "-Wswitch-enum"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
#pragma GCC diagnostic error "-Wswitch-enum"
#endif

// The spin rule of one method word, or nullopt for a method that carries the
// unpaired electrons natively (no multiplicity this layer could restrict).
//
// This is the ONE place where a method word's spin rule is decided: the
// closed-shell refusal below reads nothing else. The switch is exhaustive BY
// CONSTRUCTION - no `default:` arm, and the region above makes an unhandled
// enumerator a BUILD FAILURE - so a slice that adds a MethodType enumerator
// cannot leave it unclassified; the compiler stops it. The equality tests
// this replaced could not: `method == kRhf` answers false for every word
// nobody had thought about yet, and false means "no restriction" here, so a
// future closed-shell method would have run an open-shell request as the
// singlet state with nothing downstream able to tell the two apart.
std::optional<ClosedShellRule> ClosedShellRuleFor(MethodType method) {
    switch (method)
    {
    case MethodType::kRhf:
        return ClosedShellRule{"rhf", "uhf"};

    // The unrestricted lanes have no rule to state: the spin polarization
    // their density carries is what an open-shell request needs. They name
    // the answer explicitly instead of inheriting it from a test that
    // happens to answer false for them.
    case MethodType::kUhf:
    case MethodType::kUks:
        return std::nullopt;

    case MethodType::kRks:
        return ClosedShellRule{"rks", "uks"};

    // The restricted open-shell lanes are open-shell NATIVE: their fixed
    // closed/open split is what carries the unpaired electrons, so a
    // multiplicity above one is exactly the request they are for and there is
    // no spin rule this layer could state. They name the answer explicitly
    // rather than inheriting it from a no-restriction default.
    case MethodType::kRohf:
    case MethodType::kRoks:
        return std::nullopt;
    }

    // Reached only by a value no enumerator names (a programmatic caller's
    // out-of-range cast): this layer has no method rule to apply and stays
    // silent on purpose - the driver's own total refusal (ResolveScfPath,
    // the single exhaustive method dispatch) reports that value by number
    // with the words this build runs, so the caller reads one refusal rather
    // than two. DriverErrorTest's unclassified-method row pins that message
    // through RunDriver, which validates first.
    return std::nullopt;
}

// The method word of one MethodType, for refusals that must name what the
// author actually wrote. Exhaustive for the same reason as the classifier
// below: a new enumerator fails the BUILD here rather than putting a number or
// an empty word into a message the reader has to decode.
std::string_view MethodWord(MethodType method) {
    switch (method)
    {
    case MethodType::kRhf:
        return "rhf";

    case MethodType::kUhf:
        return "uhf";

    case MethodType::kRks:
        return "rks";

    case MethodType::kUks:
        return "uks";

    case MethodType::kRohf:
        return "rohf";

    case MethodType::kRoks:
        return "roks";
    }

    return "unknown";
}

// Which optional Kohn-Sham keys one method word admits.
//
// This is the ONE place a method word's Kohn-Sham key policy is decided, and
// the switch is exhaustive BY CONSTRUCTION - no `default:` arm, with the
// region's unhandled-enumerator diagnostics promoted to errors above, so a
// slice that adds a MethodType enumerator cannot leave it unclassified. The
// list this replaced would have: a list answers "takes the keys" for every
// word nobody has thought about yet, so the refusal would silently not fire -
// the same equality-selection weakness that let an unwired method run
// Hartree-Fock under a DFT label.
//
// The policy is a pure function of the method word, which is why it is a
// switch here rather than a condition at the call site.
struct XcKeyPolicy {
    bool takesFunctional = false;
    bool takesScreeningTolerance = false;
    bool takesXcGrid = false;
    bool takesXcGradient = false;
};

std::optional<XcKeyPolicy> XcKeyPolicyFor(MethodType method) {
    switch (method)
    {
    // The Hartree-Fock lanes take no key of this family. A `functional` on one
    // of them means the author expected a DFT run, and running HF under that
    // label is the failure the kRks/kUks refusal exists to prevent; the
    // tolerance, the `[grid]` block and the `[properties] xc_gradient` request
    // are refused with it so all four share one rule rather than presenting a
    // reader with an arbitrary asymmetry (the grid belongs to the family: an
    // rhf/uhf run that wrote a quadrature would silently run the engine's
    // default one, and the record's `xc_grid` - which exists precisely so a
    // grid is never unnamed - would be absent exactly where the file had
    // asked; the gradient is the same term's derivative, and there is no
    // functional on these lanes for it to differentiate). Refused, never
    // ignored (the no-silent-substitution posture).
    case MethodType::kRhf:
    case MethodType::kUhf:
    case MethodType::kRohf:
        return XcKeyPolicy{false, false, false, false};

    case MethodType::kRks:
    case MethodType::kUks:
    case MethodType::kRoks:
        return XcKeyPolicy{true, true, true, true};
    }

    // A value no enumerator names (a programmatic caller's out-of-range cast):
    // this layer has no key policy to apply, so it applies none - returning a
    // refusing policy here would make the comment above false and would double
    // the driver's own total refusal for that value. Same shape and same reason
    // as ClosedShellRuleFor.
    return std::nullopt;
}

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__clang__)
#pragma clang diagnostic pop
#else
#pragma GCC diagnostic pop
#endif

// Appends one key name to the comma-separated list in `list`.
void AppendKeyName(std::string& list, std::string_view name) {
    if (!list.empty())
    {
        list += ", ";
    }

    list += name;
}

// The selected form's numeric keys the block did NOT write, in the form's
// published order; empty when the set is complete. The refusal names every
// missing key, so a reader repairs the block in one edit.
std::string MissingDispersionKeys(const qcx::dispersion::DispersionOptions& options,
                                  qcx::dispersion::DispersionForm form) {
    std::string missing;

    auto consider = [&missing](std::string_view name, bool written) {
        if (!written)
        {
            AppendKeyName(missing, name);
        }
    };

    if (form == qcx::dispersion::DispersionForm::kD3)
    {
        consider("s6", options.d3.s6.has_value());
        consider("s8", options.d3.s8.has_value());
        consider("rs6", options.d3.rs6.has_value());
        consider("alpha6", options.d3.alpha6.has_value());
        consider("rs8", options.d3.rs8.has_value());
        consider("alpha8", options.d3.alpha8.has_value());
    } else
    {
        consider("s6", options.d4.s6.has_value());
        consider("s8", options.d4.s8.has_value());
        consider("a1", options.d4.a1.has_value());
        consider("a2", options.d4.a2.has_value());
    }

    return missing;
}

// The OTHER form's numeric keys the block wrote, in that form's published
// order; empty when the block kept to the selected form. The parser stores a
// shared key (s6, s8) in the selected form's request, so every key listed
// here is one the selected form genuinely does not consume.
std::string CrossFormDispersionKeys(const qcx::dispersion::DispersionOptions& options,
                                    qcx::dispersion::DispersionForm form) {
    std::string written;

    auto consider = [&written](std::string_view name, bool present) {
        if (present)
        {
            AppendKeyName(written, name);
        }
    };

    if (form == qcx::dispersion::DispersionForm::kD3)
    {
        consider("s6", options.d4.s6.has_value());
        consider("s8", options.d4.s8.has_value());
        consider("a1", options.d4.a1.has_value());
        consider("a2", options.d4.a2.has_value());
    } else
    {
        consider("s6", options.d3.s6.has_value());
        consider("s8", options.d3.s8.has_value());
        consider("rs6", options.d3.rs6.has_value());
        consider("alpha6", options.d3.alpha6.has_value());
        consider("rs8", options.d3.rs8.has_value());
        consider("alpha8", options.d3.alpha8.has_value());
    }

    return written;
}

// The rules of the [excited_states] block that need no calculation. The
// functional's derivatives and the Fock builder are the driver's.
void AppendExcitedStatesIssues(const RunInput& input, ValidationReport& report) {
    const RunExcitedStatesInput& request = *input.excitedStates;
    const MethodType method = input.method.method;
    const ExcitedCoupling coupling = ResolveExcitedCoupling(request, method);
    const std::string word(ToString(coupling));
    const bool closedShell = method == MethodType::kRhf || method == MethodType::kRks;
    const bool restrictedOpen = method == MethodType::kRohf || method == MethodType::kRoks;
    const bool closedChannel =
        coupling == ExcitedCoupling::kSinglet || coupling == ExcitedCoupling::kTriplet;

    if (closedShell != closedChannel)
    {
        report.issues.push_back("excited_states.coupling: " + word + " does not go with " +
                                std::string(MethodWord(method)) +
                                (closedShell ? " (a closed shell takes singlet or triplet)"
                                             : " (an open shell takes unrestricted or spin_flip)"));
    } else if (restrictedOpen && coupling != ExcitedCoupling::kSpinFlip)
    {
        report.issues.push_back("excited_states.coupling: " + std::string(MethodWord(method)) +
                                " serves spin_flip only (unrestricted needs uhf or uks)");
    }

    if (coupling == ExcitedCoupling::kSpinFlip)
    {
        if (input.molecule.multiplicity < 3)
        {
            report.issues.push_back(
                "excited_states.coupling: spin_flip starts from a high-spin state with at least "
                "two unpaired electrons (molecule.multiplicity >= 3)");
        }

        if (request.method == ExcitedMethod::kRpa)
        {
            report.issues.push_back("excited_states.method: spin_flip serves tda only");
        }

        if (request.gradientRoot.has_value())
        {
            report.issues.push_back(
                "excited_states.gradient_root: spin_flip states have no gradient");
        }
    }

    if (request.roots < 1)
    {
        report.issues.push_back("excited_states.roots must be >= 1");
    }

    if (request.gradientRoot.has_value() && *request.gradientRoot < 1)
    {
        report.issues.push_back(
            "excited_states.gradient_root must be >= 1 (states are counted from 1)");
    }

    if (request.residualTolerance.has_value() && *request.residualTolerance <= 0.0)
    {
        report.issues.push_back("excited_states.residual_tolerance must be > 0");
    }

    if (request.batch.has_value() && (*request.batch < 1 || *request.batch > 32))
    {
        report.issues.push_back("excited_states.batch must be 1 to 32");
    }

    if (request.storeDirectory.empty() &&
        (request.store == StorageTier::kDisk || request.resume || request.diskLimitGiB != 0.0))
    {
        report.issues.push_back(
            "excited_states.store_directory: store = \"disk\", resume and disk_limit_gib need it");
    }

    if (request.store == StorageTier::kInMemory && request.resume)
    {
        report.issues.push_back(
            "excited_states.resume: a calculation in memory leaves nothing to continue from");
    }

    if (request.diskLimitGiB < 0.0)
    {
        report.issues.push_back("excited_states.disk_limit_gib must be >= 0");
    }
}

} // namespace

ValidationReport ValidateInput(const RunInput& input) {
    ValidationReport report;

    int sumZ = 0;
    bool allSymbolsKnown = true;
    std::vector<int> atomicNumbers;

    for (std::size_t i = 0; i < input.molecule.atoms.size(); ++i)
    {
        const auto& atom = input.molecule.atoms[i];
        const auto* element = qcx::molecule::FindElement(atom.symbol);

        if (element == nullptr)
        {
            report.issues.push_back("molecule.atoms[" + std::to_string(i) +
                                    "]: unknown element symbol \"" + atom.symbol + "\"");
            allSymbolsKnown = false;
            continue;
        }

        sumZ += element->atomicNumber;
        atomicNumbers.push_back(element->atomicNumber);
    }

    // The electron-count checks are only meaningful when every symbol
    // resolved; the symbol errors above are the actionable ones.
    if (allSymbolsKnown)
    {
        const int electronCount = sumZ - input.molecule.charge;

        if (input.molecule.charge > sumZ)
        {
            report.issues.push_back("molecule: charge " + std::to_string(input.molecule.charge) +
                                    " exceeds the sum of atomic numbers " + std::to_string(sumZ));
        } else if (electronCount < 1)
        {
            report.issues.push_back(
                "molecule: no electrons (charge equals the sum of atomic numbers)");
        } else if ((input.molecule.multiplicity % 2 == 1) != (electronCount % 2 == 0))
        {
            report.issues.push_back(
                "molecule: multiplicity " + std::to_string(input.molecule.multiplicity) +
                " is incompatible with " + std::to_string(electronCount) +
                " electrons (multiplicity and electron count must have opposite parity)");
        }
    }

    // The RHF lane is closed-shell by construction (rhf.cpp fills
    // numOccupied = ElectronCount() / 2 and never consults the
    // multiplicity), and the restricted Kohn-Sham lane is closed-shell for
    // the same reason: the restricted density has no spin polarization to
    // carry the unpaired electrons. Either one with multiplicity != 1 would
    // run the singlet state and report it as correct - the parity check
    // above lets such a request with an even electron count through, which
    // is exactly the silent-wrong-spin-state case. Reject it here (the
    // unrestricted lanes handle M > 1 natively). The rule comes from the
    // classifier above, so the word and its open-shell counterpart are
    // stated once, in the arm that states the rule.
    if (const auto closedShell = ClosedShellRuleFor(input.method.method);
        closedShell.has_value() && input.molecule.multiplicity != 1)
    {
        report.issues.push_back(
            "molecule: multiplicity " + std::to_string(input.molecule.multiplicity) +
            " is incompatible with method " + std::string(closedShell->word) + " (" +
            std::string(closedShell->word) + " is closed-shell only; use " +
            std::string(closedShell->openShellWord) + ")");
    }

    // The Kohn-Sham keys on a method word that does not take them.
    // The policy comes from the exhaustive classifier above, so the
    // word and its answer are stated once, in the arm that states the rule.
    // The keys are REFUSED rather than ignored: a `functional` the run silently
    // drops would leave the document asking for one method and the run
    // performing another - the failure mode this whole slice exists to prevent,
    // and the same reason the kRks/kUks words are refused until the run path is
    // wired rather than run as Hartree-Fock. A nullopt policy is a method value
    // no enumerator names: nothing to apply here, the driver reports it.
    const std::optional<XcKeyPolicy> xcKeys = XcKeyPolicyFor(input.method.method);

    if (xcKeys.has_value() && !xcKeys->takesFunctional && input.method.functional.has_value())
    {
        report.issues.push_back(
            "method.functional: " + std::string(MethodWord(input.method.method)) +
            " does not take a functional (the Kohn-Sham methods rks, uks and roks do; "
            "remove the key or change method.type)");
    }

    if (xcKeys.has_value() && !xcKeys->takesScreeningTolerance &&
        input.method.screeningTolerance.has_value())
    {
        report.issues.push_back(
            "method.screening_tolerance: " + std::string(MethodWord(input.method.method)) +
            " does not take a screening tolerance (nothing is evaluated on a grid; the "
            "Kohn-Sham methods rks, uks and roks do)");
    }

    // The `[grid]` block belongs to the same family: the XC integration
    // grid is built by the Kohn-Sham composition, which is the only caller of
    // XcGridEngine::Create, so a grid key on an rhf/uhf run is a request no
    // path can honour. Refused with its two neighbours, for their reason: a
    // silently dropped quadrature is a run on a grid the file did not ask for,
    // and - since schema 34 discloses the grid a run BUILT - the one request
    // the record could not have disclosed as ignored.
    if (xcKeys.has_value() && !xcKeys->takesXcGrid && input.grid.has_value())
    {
        report.issues.push_back(
            "[grid]: " + std::string(MethodWord(input.method.method)) +
            " does not take an XC integration grid (no density functional is integrated, so "
            "nothing is evaluated on a grid; the Kohn-Sham methods rks, uks and roks do)");
    }

    // The [snk] block configures the semi-numerical exchange builder, so it is
    // refused unless the plan's exchange half names sn_k; otherwise the block
    // would be silently dropped.
    if (input.snk.has_value() && input.builder.exchangeHalf != IntegralFamily::kSemiNumericalK)
    {
        report.issues.push_back(
            "[snk]: the block configures the semi-numerical exchange builder, so it needs "
            "builder.exchange_half = \"sn_k\"");
    }

    // `[properties] xc_gradient` is the same family's fourth key: the quantity
    // it asks for is the derivative of the exchange-correlation energy the
    // Kohn-Sham lanes integrate, so a run that names no functional has nothing
    // to differentiate. Refused here rather than ignored for the reason above,
    // and refused HERE rather than in the driver: this is the one place a
    // method word's Kohn-Sham key policy is decided.
    if (xcKeys.has_value() && !xcKeys->takesXcGradient && input.properties.xcGradient)
    {
        report.issues.push_back(
            "properties.xc_gradient: " + std::string(MethodWord(input.method.method)) +
            " does not take an exchange-correlation gradient (no density functional is "
            "differentiated; the Kohn-Sham methods rks, uks and roks do)");
    }

    // `[properties] total_gradient` is admitted on all six SCF methods. The
    // closed-shell lanes (`rhf`, `rks`) take the closed-shell assembly; the
    // unrestricted and restricted open-shell lanes (`uhf`, `uks`, `rohf`,
    // `roks`) take the spin assembly, which differentiates the same
    // converged reference through its per-spin densities. The method-specific
    // admission that remains is the run-time one in the assembly: a
    // non-converged or non-stationary reference is refused there, by name,
    // with the record never silently dropping a requested gradient.

    // The closed-shell and unrestricted property entries (`total_hessian`, `static_polarizability`
    // and `stability`) serve the closed-shell and unrestricted lanes only.
    // A restricted open-shell reference has a different orbital-rotation
    // constraint and is refused before any property assembly runs. The
    // builder route is checked at runtime by the driver, where the resolved
    // builder (auto-selection included) is known, so a fitted, multipole or
    // device SCF is refused by name before these exact-direct assemblies are
    // called.
    if ((input.method.method == MethodType::kRohf || input.method.method == MethodType::kRoks) &&
        (input.properties.totalHessian || input.properties.staticPolarizability ||
         input.properties.stability))
    {
        report.issues.push_back(
            "properties.total_hessian/static_polarizability/stability: " +
            std::string(MethodWord(input.method.method)) +
            " restricted open-shell references are not served (the only served methods are "
            "rhf, rks, uhf and uks)");
    }

    if (input.excitedStates.has_value())
    {
        AppendExcitedStatesIssues(input, report);
    }

    // `[symmetry] full_group` is refused on the restricted open-shell lanes,
    // by name. The labeling stage symmetrizes the occupied space it is handed,
    // and the closed/open split the Roothaan effective Fock is assembled from
    // is exactly what that symmetrization does not preserve: a stage free to
    // rotate within the occupied space can mix a closed orbital into the open
    // set, and the fixed occupation the method states would then describe a
    // different determinant. The stage is a-posteriori on every other lane,
    // which is why it is on by default there; on these two the key must be
    // written false, so the refusal names the key and the value (no silent
    // demotion of a written request).
    if ((input.method.method == MethodType::kRohf || input.method.method == MethodType::kRoks) &&
        input.symmetry.fullGroup)
    {
        report.issues.push_back(
            "[symmetry]: full_group is not available on method " +
            std::string(MethodWord(input.method.method)) +
            " (the labeling stage symmetrizes the occupied space without preserving the "
            "closed/open split the method is built from); write full_group = false");
    }

    // The `[dispersion]` block's cross-key rules. The module resolves a
    // request to numbers; the questions here are about the block's SHAPE,
    // which only this layer can see (it holds the parsed key presence).
    // Dispersion is method-independent - both forms carry an "hf" set - so,
    // unlike the Kohn-Sham keys above, there is deliberately no method-family
    // refusal: an rhf run with a dispersion correction is a supported request.
    if (input.dispersion.has_value())
    {
        const auto& dispersion = *input.dispersion;

        if (!dispersion.form.has_value())
        {
            report.issues.push_back(
                "[dispersion]: form is required when the block is written (d3 | d4); the "
                "block's parameters belong to a form's set, and no form is ever defaulted");
        } else
        {
            const auto form = *dispersion.form;
            const std::string_view formWord = qcx::dispersion::ToString(form);
            const bool selectedAny = form == qcx::dispersion::DispersionForm::kD3
                                         ? dispersion.d3.Any()
                                         : dispersion.d4.Any();
            const bool selectedComplete = form == qcx::dispersion::DispersionForm::kD3
                                              ? dispersion.d3.Complete()
                                              : dispersion.d4.Complete();

            if (dispersion.preset.has_value() && selectedAny)
            {
                report.issues.push_back(
                    "[dispersion]: dispersion.preset and the numeric keys are two parameter "
                    "sources; write the set one way (remove the numeric keys, or remove "
                    "dispersion.preset and state the selected form's complete numeric set)");
            }

            const auto crossForm = CrossFormDispersionKeys(dispersion, form);

            if (!crossForm.empty())
            {
                report.issues.push_back(
                    "[dispersion]: form = \"" + std::string(formWord) + "\" does not take " +
                    crossForm +
                    "; a block writes only the selected form's parameters (d3: s6, s8, rs6, "
                    "alpha6, rs8, alpha8; d4: s6, s8, a1, a2)");
            }

            if (selectedAny && !selectedComplete)
            {
                report.issues.push_back(
                    "[dispersion]: form = \"" + std::string(formWord) +
                    "\" with a partial numeric set; missing " +
                    MissingDispersionKeys(dispersion, form) +
                    " (a numeric set is written whole, or replaced by dispersion.preset, or "
                    "omitted for the method default)");
            }
        }
    }

    const auto orbitalBasis = LoadBasis(input.basis.orbital);

    if (!orbitalBasis.has_value())
    {
        report.issues.push_back("basis.orbital: " +
                                UnresolvedBasisMessage(input.basis.orbital, orbitalBasis.error()));
    } else if (auto ecp = EcpBasisIssue(input.basis.orbital, *orbitalBasis, atomicNumbers);
               ecp.has_value())
    {
        // Refused, never ignored: an ECP basis would run all-electron with a
        // valence-only orbital set, so every energy and the electron count
        // would be those of a different system.
        report.issues.push_back("basis.orbital: " + *ecp);
    }

    // The aux basis is validated when the run puts one in effect, and v1 has
    // exactly TWO such combinations, both RHF: ri_j_link (RI-J with a direct
    // exchange half) and ri_jk (the composed full-RI builder). Both are
    // explicit-only opt-ins: the
    // no-key size ladder (selection_resolution.hpp) resolves to the direct
    // family's lean member at every size and never picks either, so a run with
    // no family word is never a consumer. The absent key AND the within-family
    // "lean" word both resolve to the direct family, whose members wire no
    // aux. A PRESENT aux name is therefore validated exactly when the run can
    // consume it - one rule for every spelling, so explicit "direct" and
    // explicit "lean" (the same family, one carrying a slot word and one not)
    // are treated alike, and an inert aux name stays inert. Nothing here
    // REQUIRES an aux: each wiring refuses its own missing aux with its own
    // naming message, not the static validation. The combination rules fire
    // first for the not-yet-wired ones.
    //
    // What this predicate is, and what it is deliberately not: it is not a
    // dispatch over MethodType, and it
    // is not written as one. The question it answers - does this run put an
    // aux basis in effect - belongs to the builder the driver RESOLVES
    // (ResolveBuilderSelection: size, topology and device dependent), and the
    // driver's own single place for it, AuxNameInEffect (run_driver.cpp), is a
    // function of the builder kind alone. What this line covers is exactly the
    // reachable set: ValidateCombination refuses every UHF builder except
    // direct and qfmm, so the RHF ri_j_link and ri_jk requests are the only
    // combinations that can reach an aux consumer, and this rule and the
    // driver's agree there. A method-only switch cannot express that rule, and
    // a builder-only switch would be worse than this line: ValidateInput runs
    // BEFORE ValidateCombination, so validating the aux for uhf + ri_j_link
    // would replace the driver's actionable combination refusal with a
    // basis.aux message about a name no run reads.
    //
    // ri_jk became the second reachable consumer, which this
    // predicate's own note predicted and required ("If such a consumer becomes
    // reachable, this predicate has to widen with it, and
    // tests/validate_input_test.cpp pins the boundary from the outside"). The
    // widening is therefore not a new rule, it is the sentence above being
    // applied - and the pin moved with it, as it said it would.
    // The EFFECTIVE families the run asks its aux of. Schema 49's half keys
    // REFINE the family axis per half, so the axis's aux rule applies only to
    // the halves it still supplies: a plan whose written halves are both
    // direct consumes no aux even when the axis names an RI family, and
    // judging the axis alone would validate - and could refuse - an inert aux
    // name the plan never reads (the refusal-names-a-family-that-never-runs
    // defect class). The axis is added for each half a key leaves unwritten,
    // and a written half is added directly. The set is a superset of what the
    // plan can consume, never a subset: the one fact it cannot know is the
    // size ladder's pick for a half nobody wrote, and a no-key run's ladder
    // tier is not this rule's business either.
    std::vector<IntegralFamily> auxFamilies;

    const std::optional<IntegralFamily> axisFamily =
        input.method.builder.has_value()
            ? std::optional<IntegralFamily>(
                  AxesOfBuilder(*input.method.builder, input.method.leanDirect).integralFamily)
            : std::nullopt;
    const bool axisSuppliesAHalf =
        !input.builder.coulombHalf.has_value() || !input.builder.exchangeHalf.has_value();

    if (axisFamily.has_value() && axisSuppliesAHalf)
    {
        auxFamilies.push_back(*axisFamily);
    }

    if (input.builder.coulombHalf.has_value())
    {
        auxFamilies.push_back(*input.builder.coulombHalf);
    }

    if (input.builder.exchangeHalf.has_value())
    {
        auxFamilies.push_back(*input.builder.exchangeHalf);
    }

    const auto isAuxConsumingFamily = [](IntegralFamily family) {
        return family == IntegralFamily::kRiJLink || family == IntegralFamily::kRiJk;
    };

    const bool usesAux = input.method.method == MethodType::kRhf &&
                         std::any_of(auxFamilies.begin(), auxFamilies.end(), isAuxConsumingFamily);
    // The full-RI exchange request carries a second rule the ri_j_link one
    // does not: the rule refuses it when the aux IN EFFECT is not a
    // JK-optimized fit, because occ-RI-K contracts the exchange through the
    // same (uv|P) tensor and a J-only fit lands it in a ~10x worse error
    // class. The predicate is over the resolved NAME (integrals
    // IsJkOptimizedAux), not over the orbital prefix and not over the kind
    // asked for - see that function for why both alternatives were ruled out.
    // A half-key plan asking for BOTH an ri_j_link half and an ri_jk half is
    // in the same class as the whole-family ri_jk request: one of its halves
    // contracts through the JK fit.
    const bool isJkRequest =
        usesAux && std::any_of(auxFamilies.begin(), auxFamilies.end(), [](IntegralFamily family) {
            return family == IntegralFamily::kRiJk;
        });

    if (usesAux)
    {
        std::optional<std::string> auxName;

        if (input.basis.aux.has_value())
        {
            if (input.basis.aux->empty())
            {
                report.issues.push_back("basis.aux: must be a non-empty basis name when present");
            } else
            {
                auxName = *input.basis.aux;
            }
        } else
        {
            auto selected = qcx::integrals::SelectAuxBasis(
                input.basis.orbital,
                isJkRequest ? qcx::integrals::FockBuilderKind::kRiJk
                            : qcx::integrals::FockBuilderKind::kDefault);

            if (!selected.has_value())
            {
                report.issues.push_back("basis.aux: no auto-selected aux basis for \"" +
                                        input.basis.orbital + "\"; specify [basis].aux explicitly");
            } else
            {
                auxName = *selected;
            }
        }

        if (auxName.has_value())
        {
            const auto auxBasis = LoadBasis(*auxName);

            if (!auxBasis.has_value())
            {
                report.issues.push_back("basis.aux: " +
                                        UnresolvedBasisMessage(*auxName, auxBasis.error()));
            }

            if (isJkRequest && !qcx::integrals::IsJkOptimizedAux(*auxName))
            {
                report.issues.push_back("basis.aux: " +
                                        qcx::integrals::JkOptimizedAuxRefusal(*auxName));
            }
        }
    }

    return report;
}

} // namespace qcx::io
