// The semantic-validation layer over the parsed run input. The
// messages ARE the contract the CLI prints, so the tests assert them
// verbatim. No SCF work happens here - these run in every mode including
// Debug/ASAN.

#include "qcx/io/parse_input.hpp"
#include "qcx/io/validate_input.hpp"

#include <gtest/gtest.h>
#include <optional>
#include <string>

namespace {

using qcx::io::ValidationReport;

// Parses and validates the fixture TOML. A parse failure is a fixture
// bug: the helper fails the test and returns an empty report, so the
// test's own assertions then fail loudly on it.
ValidationReport Validate(const char* toml) {
    const auto input = qcx::io::ParseRunInput(toml);

    if (!input.has_value())
    {
        ADD_FAILURE() << "fixture must parse: " << input.error().message;
        return {};
    }

    return qcx::io::ValidateInput(*input);
}

constexpr const char* kHeader = R"(
[molecule]
)";

TEST(RunInputValidationTest, ValidH2InputPasses) {
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, ValidAuxAutoSelectionResolves) {
    const auto report = Validate(R"(
[molecule]
atoms = [["C", 0.0, 0.0, 0.0]]
[basis]
orbital = "def2-svp"
[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, UnknownAtomSymbolReported) {
    const auto report = Validate(R"(
[molecule]
atoms = [["Xx", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0], R"(molecule.atoms[0]: unknown element symbol "Xx")");
}

TEST(RunInputValidationTest, EvenElectronCountNeedsOddMultiplicity) {
    // The parity rule is method-independent, so the fixture runs under uhf:
    // under rhf this input would also trip the RHF closed-shell rule
    // (multiplicity != 1), and this test pins the parity rule alone.
    const auto report = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0],
              "molecule: multiplicity 2 is incompatible with 2 electrons "
              "(multiplicity and electron count must have opposite parity)");
}

TEST(RunInputValidationTest, RhfRejectsNonSingletMultiplicity) {
    // The parity check lets RHF + M=3 with an even electron count through
    // (O2 triplet: 16 electrons, multiplicity 3 - opposite parity, valid by
    // the parity rule alone); the RHF lane is closed-shell by construction,
    // so the request must be rejected here instead of silently running the
    // singlet state.
    const auto report = Validate(R"(
[molecule]
multiplicity = 3
atoms = [["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2075]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0],
              "molecule: multiplicity 3 is incompatible with method rhf "
              "(rhf is closed-shell only; use uhf)");
}

TEST(RunInputValidationTest, RksRejectsNonSingletMultiplicity) {
    // The restricted Kohn-Sham lane is closed-shell for the same reason the
    // restricted Hartree-Fock lane is: a restricted density carries no spin
    // polarization, so a triplet request would be run as a singlet and
    // reported as the state that was asked for. The UKS lane is where an
    // open-shell density functional run belongs.
    const auto report = Validate(R"(
[molecule]
multiplicity = 3
atoms = [["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2075]]
[basis]
orbital = "sto-3g"
[method]
type = "rks"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0],
              "molecule: multiplicity 3 is incompatible with method rks "
              "(rks is closed-shell only; use uks)");
}

TEST(RunInputValidationTest, UhfTripletIsNotAValidationError) {
    // The same molecule under uhf is the intended way to run a triplet; the
    // RHF-only restriction must not leak into the UHF lane.
    const auto report = Validate(R"(
[molecule]
multiplicity = 3
atoms = [["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2075]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, RestrictedOpenShellMethodsAcceptNonSingletMultiplicity) {
    // The restricted open-shell lanes are open-shell NATIVE: their fixed
    // closed/open split is what carries the unpaired electrons, so a doublet
    // is exactly the request they are for and the closed-shell rule must not
    // fire. The fixture writes full_group = false because the labeling stage
    // is refused on these lanes (the next test), and this one pins the
    // MULTIPLICITY rule alone.
    const auto rohf = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "rohf"
fock_builder = "direct"
accuracy = "kNormal"
[symmetry]
full_group = false
)");
    EXPECT_TRUE(rohf.IsValid()) << (rohf.issues.empty() ? "" : rohf.issues[0]);

    const auto roks = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "roks"
accuracy = "kNormal"
functional = "pbe"
[symmetry]
full_group = false
)");
    EXPECT_TRUE(roks.IsValid()) << (roks.issues.empty() ? "" : roks.issues[0]);
}

TEST(RunInputValidationTest, RestrictedOpenShellRefusesTheFullGroupLabeling) {
    // The full-group labeling stage symmetrizes the occupied space it is
    // handed, and the closed/open split the restricted open-shell method is
    // built from is exactly what that symmetrization does not preserve. The
    // key is refused by name on both words - full_group defaults to true, so
    // a run that writes no [symmetry] block is refused too - and the refusal
    // says what to write instead.
    const auto rohf = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "rohf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(rohf.issues.size(), 1u);
    EXPECT_EQ(rohf.issues[0],
              "[symmetry]: full_group is not available on method rohf (the labeling stage "
              "symmetrizes the occupied space without preserving the closed/open split the "
              "method is built from); write full_group = false");

    const auto roks = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "roks"
accuracy = "kNormal"
functional = "pbe"
[symmetry]
full_group = true
)");
    ASSERT_EQ(roks.issues.size(), 1u);
    EXPECT_EQ(roks.issues[0],
              "[symmetry]: full_group is not available on method roks (the labeling stage "
              "symmetrizes the occupied space without preserving the closed/open split the "
              "method is built from); write full_group = false");
}

TEST(RunInputValidationTest, OddElectronCountNeedsEvenMultiplicity) {
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0],
              "molecule: multiplicity 1 is incompatible with 1 electrons "
              "(multiplicity and electron count must have opposite parity)");
}

TEST(RunInputValidationTest, OverchargedMoleculeReported) {
    const auto report = Validate(R"(
[molecule]
charge = 2
atoms = [["H", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0], "molecule: charge 2 exceeds the sum of atomic numbers 1");
}

TEST(RunInputValidationTest, ZeroElectronsReported) {
    const auto report = Validate(R"(
[molecule]
charge = 1
atoms = [["H", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0], "molecule: no electrons (charge equals the sum of atomic numbers)");
}

TEST(RunInputValidationTest, UnknownOrbitalBasisReported) {
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3gx"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_NE(report.issues[0].find(R"(basis.orbital: cannot load basis "sto-3gx")"),
              std::string::npos);
}

TEST(RunInputValidationTest, EcpBasisIsRefusedByNameForARunElement) {
    // def2-svp replaces Xe's 28 core electrons with an effective-core
    // potential. The one-electron Hamiltonian has no ECP term, so running it
    // all-electron would report a Xe all-electron energy and a 54-electron
    // count for a basis that describes 26 electrons. The refusal names the
    // basis, the element and the core count, and says what is missing.
    const auto report = Validate(R"(
[molecule]
atoms = [["Xe", 0.0, 0.0, 0.0]]
[basis]
orbital = "def2-svp"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0],
              "basis.orbital: basis \"def2-svp\" carries an effective-core potential for Xe "
              "(core 28); effective-core potentials are not implemented, so the core electrons "
              "are not removed and the energy and electron count would be wrong (use an "
              "all-electron basis)");
}

TEST(RunInputValidationTest, EcpRefusalWalksTheCorpusMetadataNotTheBasisName) {
    // A second basis directory and a different core count prove the rule
    // reads the corpus metadata (BasisSet::Ecps()) rather than matching one
    // basis name: def2-tzvp replaces tungsten's 60 core electrons.
    const auto report = Validate(R"(
[molecule]
atoms = [["W", 0.0, 0.0, 0.0]]
[basis]
orbital = "def2-tzvp"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0],
              "basis.orbital: basis \"def2-tzvp\" carries an effective-core potential for W "
              "(core 60); effective-core potentials are not implemented, so the core electrons "
              "are not removed and the energy and electron count would be wrong (use an "
              "all-electron basis)");
}

TEST(RunInputValidationTest, EcpCarryingBasisIsUnaffectedForAnAllElectronElement) {
    // def2-svp is all-electron for H, so the very directory that carries the
    // Xe ECP above is a valid request for H2: the rule is per element, and a
    // run whose elements have no ECP entry is not refused.
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "def2-svp"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, AllElectronBasisIsUnaffectedForAHeavyElement) {
    // sto-3g is all-electron for Xe, so the element the metadata rule refuses
    // with def2-svp above is accepted with an all-electron basis: the rule
    // keys on the basis's ECP entry, never on the element's Z.
    const auto report = Validate(R"(
[molecule]
atoms = [["Xe", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, UnknownAuxBasisReported) {
    const auto report = Validate(R"(
[molecule]
atoms = [["C", 0.0, 0.0, 0.0]]
[basis]
orbital = "def2-svp"
aux = "x2c-jfit"
[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_NE(report.issues[0].find(R"(basis.aux: cannot load basis "x2c-jfit")"),
              std::string::npos);
}

TEST(RunInputValidationTest, AuxAutoSelectionCoversEveryOrbitalFamily) {
    // This row used to assert the opposite: that an orbital basis no
    // auto-selection rule covered was REPORTED. That premise is gone - the
    // universal-fallback rule ("the aux basis rule becomes a quality tier")
    // replaced the hard error, so sto-3g, the exact basis this row was
    // written against, now resolves the universal J fit and the run
    // validates.
    //
    // The row is kept rather than deleted because the FACT it now records is the
    // one the old row inverted, and it is load-bearing for the aux predicate's
    // reach: the selection is TOTAL over the bundled families, so the only
    // refusal left in it is the empty name (EmptyAuxNameReported).
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, EmptyAuxNameReported) {
    const auto report = Validate(R"(
[molecule]
atoms = [["C", 0.0, 0.0, 0.0]]
[basis]
orbital = "def2-svp"
aux = ""
[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 1u);
    EXPECT_EQ(report.issues[0], "basis.aux: must be a non-empty basis name when present");
}

TEST(RunInputValidationTest, CollectsAllIssuesInOnePass) {
    const auto report = Validate(R"(
[molecule]
atoms = [["Xx", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3gx"
[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)");
    ASSERT_EQ(report.issues.size(), 2u);
    EXPECT_NE(report.issues[0].find("unknown element symbol"), std::string::npos);
    EXPECT_NE(report.issues[1].find("basis.orbital: cannot load basis"), std::string::npos);
    // The third issue this row used to collect was the aux auto-selection
    // refusal for the unloadable orbital name. The universal fallback
    // removed that refusal, so the pass now collects two -
    // and the row still holds what it was written for, which is that the pass
    // reports EVERY independent issue rather than stopping at the first.
}

TEST(RunInputValidationTest, AuxIgnoredForDirectBuilder) {
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
aux = "definitely-not-a-basis"
[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, AuxIsInertWithoutAnExplicitRiJLinkRequest) {
    // Under the lean-direct flip the aux has exactly one consumer,
    // the explicit ri_j_link opt-in - the absent key resolves to the direct
    // family (lean at <= 1000 basis functions, the machinery above) and that
    // family wires no aux, so a PRESENT aux name is inert for every spelling
    // that does not name ri_j_link. One rule for all of them: an explicit
    // "direct" and an explicit "lean" (the same family, the second carrying
    // no slot word) are treated alike - the old asymmetry validated the
    // typo for the auto/lean spellings and ignored it for explicit direct.
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
aux = "definitely-not-a-basis"
[method]
type = "rhf"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, TheDefaultFamilyNeverRequiresAnAux) {
    // The no-key default is the direct family at every size, and no member
    // of that family wires an aux - demanding
    // one up front would veto every ordinary run. A run that DOES need an
    // aux names ri_j_link explicitly, and its own wiring refuses a missing
    // aux with the naming message (never this static pass).
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

// The ri_jk request is the aux predicate's SECOND reachable consumer.
// The cells below hold the widened predicate and the JK-fit rule from the
// outside, at the layer that runs FIRST:
// ValidateInput runs ahead of the driver's ValidateCombination, so a rule stated
// here and not in the wiring (or the reverse) is a run that validates and then
// dies - the disagreement this layer split exists to prevent.
TEST(RunInputValidationTest, TheRiJkRequestResolvesTheJkFitAndValidates) {
    // def2-* is the one family whose kRiJk auto-selection is a JK fit, so this
    // cell proves the predicate widened WITHOUT over-refusing. The KIND the aux
    // resolves for is load-bearing: SelectAuxBasis answers
    // def2-universal-jkfit for kRiJk and def2-universal-jfit for kDefault, so a
    // predicate that kept passing kDefault here would refuse this run, and one
    // that passed kRiJk for the link would refuse ordinary ri_j_link runs.
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "def2-svp"
[method]
type = "rhf"
fock_builder = "ri_jk"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, RiJkAutoSelectionAlwaysResolvesAJkFit) {
    // What the aux rule now guarantees ("the aux basis rule becomes a
    // quality tier"), and the reason the JK-fit rule has only ONE door left.
    //
    // The old rule refused an uncovered orbital basis outright and mapped every
    // cc-* name to a -rifit for both kinds. The new rule answers a JK request
    // with a JK fit for EVERY family: the def2 family's own, and the tier-2
    // universal JK fit for everything else - the cc-* -rifit and the uncovered
    // bases included, because -rifit is a J-only fit and now answers a J request
    // only. So the AUTO door can no longer produce a name the rule would refuse, and
    // only an explicit [basis].aux can (the next cell).
    //
    // This cell pins that guarantee from the outside, on the two shapes the old
    // rule handled differently: a cc-* base (whose own fit is J-only) and an
    // uncovered base (which used to be a hard error at all).
    const auto cc = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "cc-pvdz"
[method]
type = "rhf"
fock_builder = "ri_jk"
accuracy = "kNormal"
)");
    EXPECT_TRUE(cc.IsValid());

    const auto uncovered = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
fock_builder = "ri_jk"
accuracy = "kNormal"
)");
    EXPECT_TRUE(uncovered.IsValid());
}

TEST(RunInputValidationTest, RiJkRefusesAnExplicitAuxThatIsNotAJkFit) {
    // The rule's remaining door, and the one that was always the load-bearing one: a
    // def2-* orbital base, whose own kRiJk mapping IS the JK fit, with a J-only
    // name forced through [basis].aux. An orbital-PREFIX test could not see this
    // at all - the override never touches the prefix - which is why the
    // predicate is over the RESOLVED name.
    //
    // With the tier in place this is the ONLY shape that reaches the
    // predicate: the auto door always answers a JK request with a JK fit.
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "def2-svp"
aux = "def2-universal-jfit"
[method]
type = "rhf"
fock_builder = "ri_jk"
accuracy = "kNormal"
)");
    ASSERT_FALSE(report.IsValid());
    EXPECT_NE(report.issues[0].find("requires a JK-optimized auxiliary basis"), std::string::npos)
        << report.issues[0];
    EXPECT_NE(report.issues[0].find("def2-universal-jfit"), std::string::npos) << report.issues[0];
}

TEST(RunInputValidationTest, HalfKeysJudgeTheEffectiveAuxConsumers) {
    // Schema 49's half keys refine the family axis per half, so the aux rule
    // follows the EFFECTIVE families. Here the axis names ri_jk but both
    // halves are written direct: the plan consumes no aux, so a J-only
    // [basis].aux is inert and the axis's JK rule must not refuse it - that
    // would be a refusal of a request the plan never makes.
    const auto inertAux = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "def2-svp"
aux = "def2-universal-jfit"
[method]
type = "rhf"
accuracy = "kNormal"
[builder]
integral_family = "ri_jk"
coulomb_half = "direct"
exchange_half = "direct"
)");
    EXPECT_TRUE(inertAux.IsValid()) << (inertAux.issues.empty() ? "" : inertAux.issues[0]);

    // The mirror: a written ri_jk half IS a JK consumer, even with no family
    // axis - the half keys reach the rule on their own.
    const auto jkHalf = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "def2-svp"
aux = "def2-universal-jfit"
[method]
type = "rhf"
accuracy = "kNormal"
[builder]
coulomb_half = "direct"
exchange_half = "ri_jk"
)");
    ASSERT_FALSE(jkHalf.IsValid());
    EXPECT_NE(jkHalf.issues[0].find("requires a JK-optimized auxiliary basis"), std::string::npos)
        << jkHalf.issues[0];
}

TEST(RunInputValidationTest, RiJkStaysInertForTheUnrestrictedLeg) {
    // What this cell pins NOW: the aux predicate is scoped to the RHF leg
    // (method.type = "rhf"), so a uhf + ri_jk deck raises no basis.aux issue,
    // and the typo'd name below proves the predicate did not fire. The reason
    // the cell was WRITTEN for is gone, and it is worth stating rather than
    // leaving the old one to be read as current: the driver's UHF whitelist
    // refused every builder but direct and qfmm, so no unrestricted run could
    // read the aux at all - it admits ri_j_link and ri_jk now, and this
    // family's unrestricted runner resolves the aux itself (RunRiJkUhfScf ->
    // AuxNameInEffect), so a typo'd name here is read by a run that refuses it
    // later rather than by no run. The predicate's own note
    // (validate_input.cpp) says it has to widen WITH a reachable consumer;
    // until it does, this cell pins that method clause, not a wiring refusal.
    const auto report = Validate(R"(
[molecule]
multiplicity = 3
atoms = [["O", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
aux = "definitely-not-a-basis"
[method]
type = "uhf"
fock_builder = "ri_jk"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, UnwiredCombinationsAreNotValidationErrors) {
    const auto report = Validate(R"(
[molecule]
multiplicity = 3
atoms = [["O", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
fock_builder = "qfmm"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, AuxStaysInertForACombinationTheWiringRefuses) {
    // The boundary the aux predicate deliberately stops at. ValidateInput runs
    // BEFORE the driver's ValidateCombination, and the driver refuses every UHF
    // builder except direct and qfmm - so validating the aux here for
    // uhf + ri_j_link would replace "UHF is wired with fock_builder = \"direct\"
    // and \"qfmm\" in v1" with a basis.aux message about a name no run would
    // read, and an absent aux would raise the auto-selection issue for a run
    // that is refused anyway. This row holds that boundary in place: widening
    // the predicate to the builder half alone (the shape of the driver's own
    // builder-only AuxNameInEffect rule) makes it fail.
    const auto report = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
aux = "definitely-not-a-basis"
[method]
type = "uhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)");
    EXPECT_TRUE(report.IsValid());
}

TEST(RunInputValidationTest, HartreeFockRefusesTheKohnShamKeys) {
    // The two method-scoped keys are REFUSED on the
    // Hartree-Fock words, not ignored. A `functional` on an rhf run means the
    // author expected a DFT run, and dropping the key would leave the document
    // asking for one method while the run performs another - the failure the
    // kRks/kUks refusal exists to prevent, one layer earlier. The message is
    // pinned verbatim so a later narrowing of the refusal cannot pass quietly.
    const auto functional = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
functional = "pbe"
)");
    ASSERT_EQ(functional.issues.size(), 1u);
    EXPECT_EQ(functional.issues[0],
              "method.functional: rhf does not take a functional (the Kohn-Sham methods rks, uks "
              "and roks do; remove the key or change method.type)");

    // The tolerance is refused on the other Hartree-Fock word, so the rule is
    // shown to come from the classifier rather than from one word's arm.
    const auto tolerance = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
accuracy = "kNormal"
screening_tolerance = 1e-10
)");
    ASSERT_EQ(tolerance.issues.size(), 1u);
    EXPECT_EQ(tolerance.issues[0],
              "method.screening_tolerance: uhf does not take a screening tolerance (nothing is "
              "evaluated on a grid; the Kohn-Sham methods rks, uks and roks do)");

    // And the `[grid]` block, which joins the same family. The XC grid
    // engine is built by the Kohn-Sham composition alone, so a quadrature on an
    // rhf run is a request no path can honour - and the one this validator must
    // not let through silently, because schema 34's `xc_grid` block exists so a
    // grid is never unnamed: absent there, it would read as "no grid was
    // involved", which is true, while the file's own keys vanished without a
    // word.
    const auto grid = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[grid]
radial_points = 40
)");
    ASSERT_EQ(grid.issues.size(), 1u);
    EXPECT_EQ(grid.issues[0],
              "[grid]: rhf does not take an XC integration grid (no density functional is "
              "integrated, so nothing is evaluated on a grid; the Kohn-Sham methods rks, uks and "
              "roks do)");

    // The fourth key of the family is a `[properties]` member rather than a
    // method key, and it is refused by the same classifier: the quantity it
    // asks for is the derivative of the exchange-correlation energy, which a
    // run that names no functional does not have. Refused, not ignored - an
    // absent `xc_gradient` block in the record would otherwise read as "no walk
    // ran", which is true, while the file's own request vanished without a word.
    const auto gradient = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[properties]
xc_gradient = true
)");
    ASSERT_EQ(gradient.issues.size(), 1u);
    EXPECT_EQ(gradient.issues[0],
              "properties.xc_gradient: rhf does not take an exchange-correlation gradient (no "
              "density functional is differentiated; the Kohn-Sham methods rks, uks and roks do)");

    // The same key on the other Hartree-Fock word, so the rule is shown to
    // come from the classifier rather than from one word's arm. The coverage
    // record gives uhf the same kXcGradientRequiresFunctional cell as rhf.
    const auto uhfGradient = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
accuracy = "kNormal"
[properties]
xc_gradient = true
)");
    ASSERT_EQ(uhfGradient.issues.size(), 1u);
    EXPECT_EQ(uhfGradient.issues[0],
              "properties.xc_gradient: uhf does not take an exchange-correlation gradient (no "
              "density functional is differentiated; the Kohn-Sham methods rks, uks and roks do)");
}

TEST(RunInputValidationTest, KohnShamMethodsAcceptTheKohnShamKeys) {
    // The other half of the rule: the keys are legal exactly where they have a
    // consumer. Both Kohn-Sham words accept both keys, so the refusal above is
    // a method rule and not a blanket rejection of the schema.
    const auto rks = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rks"
accuracy = "kNormal"
functional = "pbe"
screening_tolerance = 1e-10
[grid]
radial_points = 40
angular_points = 50
)");
    EXPECT_TRUE(rks.IsValid()) << (rks.issues.empty() ? "" : rks.issues[0]);

    // The gradient request is legal on this lane with its three siblings: it
    // differentiates the functional those keys name, on the grid they configure.
    const auto rksGradient = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rks"
accuracy = "kNormal"
functional = "pbe"
[properties]
xc_gradient = true
)");
    EXPECT_TRUE(rksGradient.IsValid()) << (rksGradient.issues.empty() ? "" : rksGradient.issues[0]);

    const auto uks = Validate(R"(
[molecule]
atoms = [["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2075]]
[basis]
orbital = "sto-3g"
[method]
type = "uks"
accuracy = "kNormal"
functional = "pbe"
screening_tolerance = 0.0
)");
    EXPECT_TRUE(uks.IsValid()) << (uks.issues.empty() ? "" : uks.issues[0]);
}

TEST(RunInputValidationTest, RestrictedOpenShellKeyPolicyFollowsTheFunctional) {
    // The key policy is a pure function of the method word, and the two
    // restricted open-shell words answer OPPOSITELY: rohf runs no functional,
    // so all four keys are refused on it exactly as on rhf, while roks is a
    // Kohn-Sham lane and takes them all - including xc_gradient, whose walk
    // consumes the per-spin pair (the same call uks makes). Both fixtures
    // write full_group = false, the lane's own key rule, so each assertion
    // isolates the key policy.
    const auto rohf = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "rohf"
fock_builder = "direct"
accuracy = "kNormal"
functional = "pbe"
[symmetry]
full_group = false
)");
    ASSERT_EQ(rohf.issues.size(), 1u);
    EXPECT_EQ(rohf.issues[0],
              "method.functional: rohf does not take a functional (the Kohn-Sham methods rks, "
              "uks and roks do; remove the key or change method.type)");

    // The fourth key on the same word, without a functional beside it: the
    // refusal is the classifier's own xc-gradient sentence, whose reason is
    // the absent density functional (the rohf lane runs none). This is the
    // rohf cell of the coverage matrix's xc-gradient row, and the message
    // names the method and the quantity, never the other Kohn-Sham keys.
    const auto rohfGradient = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "rohf"
fock_builder = "direct"
accuracy = "kNormal"
[properties]
xc_gradient = true
[symmetry]
full_group = false
)");
    ASSERT_EQ(rohfGradient.issues.size(), 1u);
    EXPECT_EQ(rohfGradient.issues[0],
              "properties.xc_gradient: rohf does not take an exchange-correlation gradient (no "
              "density functional is differentiated; the Kohn-Sham methods rks, uks and roks do)");

    const auto roks = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "roks"
accuracy = "kNormal"
functional = "pbe"
screening_tolerance = 1e-10
[grid]
radial_points = 40
angular_points = 50
[properties]
xc_gradient = true
[symmetry]
full_group = false
)");
    EXPECT_TRUE(roks.IsValid()) << (roks.issues.empty() ? "" : roks.issues[0]);
}

TEST(RunInputValidationTest, TotalGradientIsAdmittedOnAllSixScfMethods) {
    // The key is admitted on every SCF method: the closed-shell assembly takes
    // `rhf` and `rks`, and the spin assembly takes `uhf`, `uks` and the
    // restricted open-shell pair. The run-time refusals - a non-converged or
    // non-stationary reference - live in the assembly and fail the run by
    // name, so a requested gradient is never silently dropped.
    const auto rhf = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[properties]
total_gradient = true
)");
    EXPECT_TRUE(rhf.IsValid()) << (rhf.issues.empty() ? "" : rhf.issues[0]);

    const auto rks = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rks"
accuracy = "kNormal"
functional = "pbe"
[properties]
total_gradient = true
)");
    EXPECT_TRUE(rks.IsValid()) << (rks.issues.empty() ? "" : rks.issues[0]);

    const auto uhf = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
accuracy = "kNormal"
[properties]
total_gradient = true
)");
    EXPECT_TRUE(uhf.IsValid()) << (uhf.issues.empty() ? "" : uhf.issues[0]);

    const auto uks = Validate(R"(
[molecule]
atoms = [["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2075]]
[basis]
orbital = "sto-3g"
[method]
type = "uks"
accuracy = "kNormal"
functional = "pbe"
[properties]
total_gradient = true
)");
    EXPECT_TRUE(uks.IsValid()) << (uks.issues.empty() ? "" : uks.issues[0]);

    const auto rohf = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "rohf"
fock_builder = "direct"
accuracy = "kNormal"
[properties]
total_gradient = true
[symmetry]
full_group = false
)");
    EXPECT_TRUE(rohf.IsValid()) << (rohf.issues.empty() ? "" : rohf.issues[0]);

    const auto roks = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "roks"
accuracy = "kNormal"
functional = "pbe"
[properties]
total_gradient = true
[symmetry]
full_group = false
)");
    EXPECT_TRUE(roks.IsValid()) << (roks.issues.empty() ? "" : roks.issues[0]);
}

TEST(RunInputValidationTest, ItemTwoPointThreePropertiesAreAdmittedOnClosedAndUnrestricted) {
    // total_hessian, static_polarizability and stability serve rhf, rks, uhf
    // and uks; the exact-direct builder check and the reference gates live in
    // the driver and the property assemblies.
    const auto rhf = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[properties]
total_hessian = true
static_polarizability = true
stability = true
)");
    EXPECT_TRUE(rhf.IsValid()) << (rhf.issues.empty() ? "" : rhf.issues[0]);

    const auto rks = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rks"
accuracy = "kNormal"
functional = "pbe"
[properties]
total_hessian = true
static_polarizability = true
stability = true
)");
    EXPECT_TRUE(rks.IsValid()) << (rks.issues.empty() ? "" : rks.issues[0]);

    const auto uhf = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
accuracy = "kNormal"
[properties]
total_hessian = true
static_polarizability = true
stability = true
)");
    EXPECT_TRUE(uhf.IsValid()) << (uhf.issues.empty() ? "" : uhf.issues[0]);

    const auto uks = Validate(R"(
[molecule]
atoms = [["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2075]]
[basis]
orbital = "sto-3g"
[method]
type = "uks"
accuracy = "kNormal"
functional = "pbe"
[properties]
total_hessian = true
static_polarizability = true
stability = true
)");
    EXPECT_TRUE(uks.IsValid()) << (uks.issues.empty() ? "" : uks.issues[0]);
}

TEST(RunInputValidationTest, ItemTwoPointThreePropertiesRefuseRestrictedOpenShellReferences) {
    // ROHF/ROKS are refused before any property assembly runs; one issue is
    // reported for the requested family.
    const auto rohf = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "rohf"
fock_builder = "direct"
accuracy = "kNormal"
[properties]
total_hessian = true
[symmetry]
full_group = false
)");
    EXPECT_FALSE(rohf.IsValid());
    ASSERT_FALSE(rohf.issues.empty());
    EXPECT_NE(rohf.issues[0].find("restricted open-shell references are not served"),
              std::string::npos)
        << rohf.issues[0];

    const auto roks = Validate(R"(
[molecule]
multiplicity = 2
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.8326]]
[basis]
orbital = "sto-3g"
[method]
type = "roks"
fock_builder = "direct"
accuracy = "kNormal"
functional = "pbe"
screening_tolerance = 1e-10
[grid]
radial_points = 40
angular_points = 50
[properties]
static_polarizability = true
stability = true
[symmetry]
full_group = false
)");
    EXPECT_FALSE(roks.IsValid());
    ASSERT_FALSE(roks.issues.empty());
    EXPECT_NE(roks.issues[0].find("restricted open-shell references are not served"),
              std::string::npos)
        << roks.issues[0];
}

TEST(RunInputValidationTest, DispersionIsMethodIndependent) {
    // Dispersion is geometry, not electronic structure: both forms carry an
    // "hf" parameter set, so an rhf run with a correction is a supported
    // request - deliberately unlike the Kohn-Sham key family above. The same
    // block is legal on each method family, and the parameter source is the
    // module's business (the resolver looks a preset up and the method family
    // up; this layer checks the block's shape only).
    const auto rhfPreset = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[dispersion]
form = "d3"
preset = "b3lyp"
)");
    EXPECT_TRUE(rhfPreset.IsValid()) << (rhfPreset.issues.empty() ? "" : rhfPreset.issues[0]);

    // The method-default request: a form and nothing else. Valid here; what
    // the family resolves to is the resolver's answer, and a family with no
    // entry is refused there by name.
    const auto rhfDefault = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[dispersion]
form = "d3"
)");
    EXPECT_TRUE(rhfDefault.IsValid()) << (rhfDefault.issues.empty() ? "" : rhfDefault.issues[0]);

    // A complete explicit set, on the Kohn-Sham lane this time.
    const auto rksExplicit = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rks"
functional = "pbe"
accuracy = "kNormal"
[dispersion]
form = "d4"
s6 = 1.0
s8 = 0.0
a1 = 0.4
a2 = 4.0
)");
    EXPECT_TRUE(rksExplicit.IsValid()) << (rksExplicit.issues.empty() ? "" : rksExplicit.issues[0]);
}

TEST(RunInputValidationTest, DispersionShapeRefusalsAreNamed) {
    // The five cross-key rules, each pinned verbatim. The block's SHAPE is
    // what this layer can see (the parser preserved per-key presence); the
    // values themselves belong to the module's parameter tables.
    const auto noForm = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[dispersion]
s6 = 1.0
)");
    ASSERT_EQ(noForm.issues.size(), 1u);
    EXPECT_EQ(noForm.issues[0],
              "[dispersion]: form is required when the block is written (d3 | d4); the block's "
              "parameters belong to a form's set, and no form is ever defaulted");

    // A preset and a numeric set are two sources: one set is named, never
    // merged (the contract forbids a second source).
    const auto twoSources = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[dispersion]
form = "d3"
preset = "b3lyp"
s6 = 1.0
s8 = 0.5
rs6 = 1.2
alpha6 = 14.0
rs8 = 1.5
alpha8 = 16.0
)");
    ASSERT_EQ(twoSources.issues.size(), 1u);
    EXPECT_EQ(twoSources.issues[0],
              "[dispersion]: dispersion.preset and the numeric keys are two parameter sources; "
              "write the set one way (remove the numeric keys, or remove dispersion.preset and "
              "state the selected form's complete numeric set)");

    // A key of the other form is refused by name, and the message states both
    // forms' published sets so the repair is one edit.
    const auto crossForm = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[dispersion]
form = "d3"
a1 = 0.4
)");
    ASSERT_EQ(crossForm.issues.size(), 1u);
    EXPECT_EQ(crossForm.issues[0],
              "[dispersion]: form = \"d3\" does not take a1; a block writes only the selected "
              "form's parameters (d3: s6, s8, rs6, alpha6, rs8, alpha8; d4: s6, s8, a1, a2)");

    // A partial numeric set names EVERY missing key, so the block is repaired
    // in one pass rather than one refusal per run.
    const auto partial = Validate(R"(
[molecule]
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]
[basis]
orbital = "sto-3g"
[method]
type = "rhf"
accuracy = "kNormal"
[dispersion]
form = "d4"
s6 = 1.0
s8 = 0.0
a1 = 0.4
)");
    ASSERT_EQ(partial.issues.size(), 1u);
    EXPECT_EQ(partial.issues[0],
              "[dispersion]: form = \"d4\" with a partial numeric set; missing a2 (a numeric set "
              "is written whole, or replaced by dispersion.preset, or omitted for the method "
              "default)");

    // A charged molecule is ADMITTED: the D4 charge model is evaluated at the
    // molecule's own total charge, so the former charge-0-only refusal is gone.
    // (He+ with one electron, multiplicity 2, is a valid unrestricted start.)
    const auto charged = Validate(R"(
[molecule]
charge = 1
multiplicity = 2
atoms = [["He", 0.0, 0.0, 0.0]]
[basis]
orbital = "sto-3g"
[method]
type = "uhf"
accuracy = "kNormal"
[dispersion]
form = "d4"
)");
    EXPECT_TRUE(charged.issues.empty())
        << (charged.issues.empty() ? std::string() : charged.issues.front());
}

// An input with an [excited_states] table.
std::string ExcitedInput(std::string_view method, int multiplicity, std::string_view keys) {
    const bool kohnSham = method == "rks" || method == "uks" || method == "roks";
    return "[molecule]\nmultiplicity = " + std::to_string(multiplicity) +
           "\natoms = [[\"O\", 0.0, 0.0, 0.0], [\"O\", 0.0, 0.0, 1.2]]\n"
           "[basis]\norbital = \"sto-3g\"\n[method]\ntype = \"" +
           std::string(method) + "\"\nfock_builder = \"direct\"\naccuracy = \"kNormal\"\n" +
           (kohnSham ? "functional = \"pbe0\"\n" : "") +
           "[symmetry]\nfull_group = false\n[excited_states]\n" + std::string(keys);
}

TEST(RunInputValidationTest, ExcitedStatesTakeTheChannelsOfTheirReference) {
    struct Row {
        std::string_view method;
        int multiplicity;
        std::string_view keys;
        std::string_view issue; // empty: valid
    };

    constexpr Row kRows[] = {
        {"rhf", 1, "", ""},
        {"rks", 1, "coupling = \"triplet\"\ngradient_root = 2\n", ""},
        {"uhf", 3, "", ""},
        {"uks", 3, "coupling = \"spin_flip\"\n", ""},
        {"rohf", 3, "", ""},
        {"roks", 3, "coupling = \"spin_flip\"\nmethod = \"tda\"\n", ""},
        {"rhf", 1, "coupling = \"unrestricted\"\n", "does not go with rhf"},
        {"uhf", 3, "coupling = \"singlet\"\n", "does not go with uhf"},
        {"rohf", 3, "coupling = \"unrestricted\"\n", "serves spin_flip only"},
        {"uhf", 1, "coupling = \"spin_flip\"\n", "multiplicity >= 3"},
        {"uhf", 3, "coupling = \"spin_flip\"\nmethod = \"rpa\"\n", "serves tda only"},
        {"uhf", 3, "coupling = \"spin_flip\"\ngradient_root = 1\n", "have no gradient"},
        {"rhf", 1, "roots = 0\n", "roots must be >= 1"},
        {"rhf", 1, "gradient_root = 0\n", "gradient_root must be >= 1"},
        {"rhf", 1, "residual_tolerance = 0.0\n", "residual_tolerance must be > 0"},
        {"rhf", 1, "batch = 32\nstore = \"in_memory\"\n", ""},
        {"rhf", 1, "store = \"disk\"\nstore_directory = \"v\"\nresume = true\n", ""},
        {"rhf", 1, "batch = 33\n", "batch must be 1 to 32"},
        {"rhf", 1, "store = \"disk\"\n", "store_directory"},
        {"rhf", 1, "resume = true\n", "store_directory"},
        {"rhf", 1, "disk_limit_gib = 1.0\n", "store_directory"},
        {"rhf",
         1,
         "store = \"in_memory\"\nstore_directory = \"v\"\nresume = true\n",
         "nothing to continue from"},
        {"rhf",
         1,
         "store_directory = \"v\"\ndisk_limit_gib = -1.0\n",
         "disk_limit_gib must be >= 0"},
    };

    for (const Row& row : kRows)
    {
        const auto report = Validate(ExcitedInput(row.method, row.multiplicity, row.keys).c_str());

        if (row.issue.empty())
        {
            EXPECT_TRUE(report.issues.empty())
                << row.method << ' ' << row.keys
                << (report.issues.empty() ? std::string() : report.issues.front());
        } else
        {
            ASSERT_EQ(report.issues.size(), 1u) << row.method << ' ' << row.keys;
            EXPECT_NE(report.issues[0].find(row.issue), std::string::npos) << report.issues[0];
        }
    }
}

TEST(RunInputValidationTest, ExcitedStatesDefaultsFollowTheMethod) {
    using qcx::io::ExcitedCoupling;
    using qcx::io::ExcitedMethod;
    using qcx::io::MethodType;
    const qcx::io::RunExcitedStatesInput empty;
    EXPECT_EQ(ResolveExcitedCoupling(empty, MethodType::kRks), ExcitedCoupling::kSinglet);
    EXPECT_EQ(ResolveExcitedCoupling(empty, MethodType::kUhf), ExcitedCoupling::kUnrestricted);
    EXPECT_EQ(ResolveExcitedCoupling(empty, MethodType::kRoks), ExcitedCoupling::kSpinFlip);
    EXPECT_EQ(ResolveExcitedMethod(empty, ExcitedCoupling::kTriplet), ExcitedMethod::kRpa);
    EXPECT_EQ(ResolveExcitedMethod(empty, ExcitedCoupling::kSpinFlip), ExcitedMethod::kTda);
}

TEST(RunInputValidationTest, UnknownExcitedStatesWordsAreRefused) {
    for (const std::string_view keys :
         {"coupling = \"quintet\"\n", "method = \"cis\"\n", "store = \"tape\"\n"})
    {
        const auto parsed = qcx::io::ParseRunInput(ExcitedInput("rhf", 1, keys));
        ASSERT_FALSE(parsed.has_value()) << keys;
        EXPECT_NE(parsed.error().message.find("excited_states."), std::string::npos)
            << parsed.error().message;
    }
}

} // namespace
