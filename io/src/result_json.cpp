// Result serialization to the JSON schema (the properties and analyzer
// blocks). See
// result_json.hpp for the null-vs-fabricated policy.

#include "qcx/io/result_json.hpp"

#include <cmath>
#include <nlohmann/json.hpp>

namespace qcx::io {
namespace {

// The nullable member policy: an optional unset member emits null, never a
// placeholder number that would read as real output.
nlohmann::json OptionalVector(const std::optional<std::vector<double>>& values) {
    return values.has_value() ? nlohmann::json(*values) : nlohmann::json(nullptr);
}

// The non-finite policy: JSON has no NaN/Infinity literal
// and dump() would silently write null for them - indistinguishable from
// an unset member. Every non-finite number becomes an explicit string
// marker ("nan", "inf", "-inf") so a consumer can tell "not computed"
// (null) from "computed and non-finite".
void MarkNonFiniteNumbers(nlohmann::json& value) {
    if (value.is_number())
    {
        const double number = value.get<double>();

        if (!std::isfinite(number))
        {
            if (std::isnan(number))
            {
                value = "nan";
            } else if (number > 0.0)
            {
                value = "inf";
            } else
            {
                value = "-inf";
            }
        }

        return;
    }

    if (value.is_array())
    {
        for (auto& element : value)
        {
            MarkNonFiniteNumbers(element);
        }

        return;
    }

    if (value.is_object())
    {
        for (auto it = value.begin(); it != value.end(); ++it)
        {
            MarkNonFiniteNumbers(it.value());
        }
    }
}

// The labelling stage's degeneracy check (schema 50): the verdict the run's
// own labels support, the energy-clustering cut it ran under, and every
// irrep-mandated set the check judged. The verdict word is copied through -
// `passed` / `failed` / `no_multiplets` - never re-derived from the
// multiplet records beside it, which are the evidence the reader can check
// the word against.
nlohmann::json SerializeSymmetryDegeneracy(const RunSymmetryDegeneracy& degeneracy) {
    std::vector<nlohmann::json> multiplets;
    multiplets.reserve(degeneracy.multiplets.size());

    for (const auto& record : degeneracy.multiplets)
    {
        multiplets.push_back(nlohmann::json{{"irrep_label", record.irrepLabel},
                                            {"dimension", record.dimension},
                                            {"mo_indices", record.moIndices},
                                            {"spread_hartree", record.spreadHartree},
                                            {"intact", record.intact}});
    }

    return nlohmann::json{{"verdict", degeneracy.verdict},
                          {"tolerance_hartree", degeneracy.toleranceHartree},
                          {"multiplet_count", degeneracy.multipletCount},
                          {"broken_multiplet_count", degeneracy.brokenMultipletCount},
                          {"multiplets", multiplets}};
}

// The full-group labeling block: the per-MO labels, the detected
// full group and the Abelian reduction, the canonicalization/straddle
// records, the finite symmetrization subset, and the degeneracy check the
// labels support. The MO coefficients and the symmetrized density stay out
// of the JSON (the Molden export carries the coefficients); the consumer
// needs the labels, not the matrices.
nlohmann::json SerializeSymmetry(const RunSymmetry& symmetry) {
    std::vector<nlohmann::json> canonicalized;
    canonicalized.reserve(symmetry.canonicalized.size());

    for (const auto& record : symmetry.canonicalized)
    {
        canonicalized.push_back(
            nlohmann::json{{"irrep_label", record.irrepLabel}, {"mo_indices", record.moIndices}});
    }

    std::vector<nlohmann::json> straddled;
    straddled.reserve(symmetry.straddled.size());

    for (const auto& record : symmetry.straddled)
    {
        straddled.push_back(
            nlohmann::json{{"irrep_label", record.irrepLabel}, {"mo_indices", record.moIndices}});
    }

    return nlohmann::json{{"full_group", symmetry.fullGroup},
                          {"abelian_reduction", symmetry.abelianReduction},
                          {"labels", symmetry.labels},
                          {"irrep_indices", symmetry.irrepIndices},
                          {"canonicalized", canonicalized},
                          {"straddled", straddled},
                          {"symmetrization_subset", symmetry.symmetrizationSubset},
                          {"averaged_element_count", symmetry.averagedElementCount},
                          {"degeneracy", SerializeSymmetryDegeneracy(symmetry.degeneracy)}};
}

// The symmetry-blocking disclosure of one spin channel (schema 32): the
// guard's action word and the measurement it was taken on. The action is
// carried through as the word the guard's own enum says - never re-derived
// from the two solve counts beside it, which are evidence for the reader, not
// the source of the verdict.
nlohmann::json SerializeSymmetryBlocking(const RunSymmetryBlocking& blocking) {
    return nlohmann::json{{"action", blocking.action},
                          {"blocked_solve_count", blocking.blockedSolveCount},
                          {"plain_solve_count", blocking.plainSolveCount},
                          {"generator_commutator_norms", blocking.generatorCommutatorNorms},
                          {"max_generator_commutator_norm", blocking.maxGeneratorCommutatorNorm},
                          {"tolerance", blocking.tolerance}};
}

nlohmann::json SerializeExcitedState(const RunExcitedState& state) {
    nlohmann::json block{{"state", state.state},
                         {"energy_hartree", state.energyHartree},
                         {"energy_ev", state.energyEv},
                         {"total_energy_hartree", state.totalEnergyHartree},
                         {"residual", state.residual},
                         {"oscillator_strength", state.oscillatorStrength},
                         {"transition_dipole", state.transitionDipole},
                         {"nto_weights", state.ntoWeights}};

    if (state.relativeEnergyHartree.has_value())
    {
        block["relative_energy_hartree"] = *state.relativeEnergyHartree;
    }

    if (state.oscillatorStrengthVelocity.has_value())
    {
        block["oscillator_strength_velocity"] = *state.oscillatorStrengthVelocity;
    }

    if (state.spinSquared.has_value())
    {
        block["spin_squared"] = *state.spinSquared;
    }

    if (state.multiplicity.has_value())
    {
        block["multiplicity"] = *state.multiplicity;
    }

    if (!state.irrep.empty())
    {
        block["irrep"] = state.irrep;
        block["irrep_group"] = state.irrepGroup;
    }

    std::vector<nlohmann::json> pairs;
    pairs.reserve(state.pairs.size());

    for (const RunExcitedPair& pair : state.pairs)
    {
        pairs.push_back(nlohmann::json{{"spin", pair.spin},
                                       {"occupied", pair.occupied},
                                       {"virtual", pair.virtualOrbital},
                                       {"weight", pair.weight}});
    }

    block["pairs"] = std::move(pairs);
    return block;
}

nlohmann::json SerializeResponseWork(const RunResponseWork& work) {
    return {{"coulomb", work.coulomb},
            {"exchange", work.exchange},
            {"store", work.store},
            {"batch", work.batch},
            {"resumed_iterations", work.resumedIterations},
            {"coulomb_densities", work.coulombDensities},
            {"exchange_densities", work.exchangeDensities},
            {"quartets", work.quartets},
            {"fitted_elements", work.fittedElements},
            {"grid_potential_blocks", work.gridPotentialBlocks},
            {"coulomb_seconds", work.coulombSeconds},
            {"exchange_seconds", work.exchangeSeconds},
            {"vectors_written", work.vectorsWritten},
            {"vectors_read", work.vectorsRead},
            {"bytes_written", work.bytesWritten},
            {"bytes_read", work.bytesRead},
            {"peak_memory_bytes", work.peakMemoryBytes},
            {"peak_disk_bytes", work.peakDiskBytes},
            {"checkpoints", work.checkpoints}};
}

nlohmann::json SerializePlanAxes(const std::vector<RunPlanAxis>& planAxes) {
    std::vector<nlohmann::json> axes;
    axes.reserve(planAxes.size());

    for (const RunPlanAxis& axis : planAxes)
    {
        nlohmann::json item{{"name", axis.name}, {"value", axis.value}, {"source", axis.source}};

        if (axis.predictedSeconds.has_value())
        {
            item["predictedSeconds"] = *axis.predictedSeconds;
        }

        axes.push_back(std::move(item));
    }

    return axes;
}

nlohmann::json SerializePlanResponse(const RunPlanResponse& response) {
    std::vector<nlohmann::json> candidates;
    candidates.reserve(response.candidates.size());

    for (const RunPlanResponseCandidate& candidate : response.candidates)
    {
        nlohmann::json item{{"store", candidate.store},
                            {"batch", candidate.batch},
                            {"memoryBytes", candidate.memoryBytes},
                            {"diskBytes", candidate.diskBytes},
                            {"builderCalls", candidate.builderCalls},
                            {"readBytes", candidate.readBytes},
                            {"writtenBytes", candidate.writtenBytes},
                            {"fits", candidate.fits}};

        if (candidate.predictedSeconds.has_value())
        {
            item["predictedSeconds"] = *candidate.predictedSeconds;
        }

        candidates.push_back(std::move(item));
    }

    return {
        {"axes", SerializePlanAxes(response.axes)},
        {"dimension", response.dimension},
        {"densitiesPerVector", response.densitiesPerVector},
        {"vectorsPerIteration", response.vectorsPerIteration},
        {"calibration",
         response.calibration.has_value() ? nlohmann::json(*response.calibration)
                                          : nlohmann::json(nullptr)},
        {"nIter",
         response.nIter.has_value() ? nlohmann::json(*response.nIter) : nlohmann::json(nullptr)},
        {"candidates", std::move(candidates)},
        {"log", response.log}};
}

nlohmann::json SerializeExcitedStates(const RunExcitedStates& excited) {
    std::vector<nlohmann::json> states;
    states.reserve(excited.states.size());

    for (const RunExcitedState& state : excited.states)
    {
        states.push_back(SerializeExcitedState(state));
    }

    nlohmann::json block{{"coupling", excited.coupling},
                         {"method", excited.method},
                         {"reference_kind", excited.referenceKind},
                         {"residual_tolerance", excited.residualTolerance},
                         {"states", std::move(states)},
                         {"iterations", excited.iterations},
                         {"builder_calls", excited.builderCalls},
                         {"densities", excited.densities},
                         {"kernel_calls", excited.kernelCalls},
                         {"grid_passes", excited.gridPasses},
                         {"stationarity_residual", excited.stationarityResidual},
                         {"response", SerializeResponseWork(excited.response)}};

    if (excited.gradient.has_value())
    {
        const RunExcitedGradient& gradient = *excited.gradient;
        block["gradient"] =
            nlohmann::json{{"state", gradient.state},
                           {"total_energy_hartree", gradient.totalEnergyHartree},
                           {"gradient", gradient.gradient},
                           {"ground_gradient", gradient.groundGradient},
                           {"excitation_gradient", gradient.excitationGradient},
                           {"dipole", gradient.dipole},
                           {"unrelaxed_dipole", gradient.unrelaxedDipole},
                           {"reconstructed_energy_hartree", gradient.reconstructedEnergyHartree},
                           {"lagrangian_asymmetry", gradient.lagrangianAsymmetry},
                           {"z_vector_iterations", gradient.zVectorIterations},
                           {"z_vector_residual", gradient.zVectorResidual}};
    }

    return block;
}

} // namespace

std::string SerializeRunResultJson(const RunResult& result) {
    nlohmann::json document;
    document["schema_version"] = RunResult::kSchemaVersion;
    // The image's ISA identity (schema 52): the tiers this binary carries and
    // the one it selected on this host. It sits beside the schema version
    // because it states what produced every number below - the record's own
    // evidence for the cross-tier claim.
    document["build"] = nlohmann::json{{"isa_tiers_carried", result.build.isaTiersCarried},
                                       {"isa_selected", result.build.isaSelected}};
    // The coordinate unit the run's geometry was READ under (schema 28): the
    // resolved interpretation - "angstrom" for an absent [molecule] units key,
    // which is what every input file meant before the key existed. Always
    // present, so a record is self-describing: a reader holding the JSON can
    // tell whether the molecule was read as Angstrom or Bohr without the input
    // file, which is the check the 2026-09-15 hunt was missing.
    document["molecule_units"] = ToString(result.moleculeUnits);

    if (result.orientation.has_value())
    {
        document["orientation"] = nlohmann::json{{"rotation", result.orientation->rotation}};
    }

    // The run's own physics (schema 34). `method` is always present -
    // every run is one of the four words, and before this key the record named
    // its Fock builder and no physics at all. `functional` and `xc_grid` are
    // written exactly when the run had them: a Kohn-Sham run named a
    // functional and built an XC grid, a Hartree-Fock run did neither, and an
    // absent key is that statement (the null-honesty rule - never a null and
    // never a block of defaults standing in for a grid that never existed).
    document["method"] = ToString(result.method);

    // The initial guess (schema 42): the requested word when the file wrote
    // one, the word the run actually ran, and the checkpoint a restart read.
    // `ran` is always present (every SCF started from a guess); `type` only
    // when [guess] type was written (an absent key is not a request), and
    // `restart_path` only when the run seeded from one - the null-honesty
    // rule, never an empty string standing in for "none".
    {
        nlohmann::json block{{"ran", result.guess.ran}};

        if (result.guess.type.has_value())
        {
            block["type"] = *result.guess.type;
        }

        if (result.guess.restartPath.has_value())
        {
            block["restart_path"] = *result.guess.restartPath;
        }

        document["guess"] = block;
    }

    if (result.functional.has_value())
    {
        document["functional"] = *result.functional;
    }

    if (result.xcGrid.has_value())
    {
        const auto& grid = *result.xcGrid;
        document["xc_grid"] = nlohmann::json{{"radial_points", grid.radialPoints},
                                             {"angular_points", grid.angularPoints},
                                             {"alpha", grid.alpha},
                                             {"radial_exponent", grid.radialExponent},
                                             {"trim_weight", grid.trimWeight},
                                             {"block_target", grid.blockTarget}};
    }

    if (result.exactExchange.has_value())
    {
        const auto& exchange = *result.exactExchange;
        document["exact_exchange"] =
            nlohmann::json{{"full_range", exchange.fullRange},
                           {"long_range", exchange.longRange},
                           {"omega", exchange.omega},
                           {"kernel_fingerprint", exchange.kernelFingerprint},
                           {"coulomb_pair_bound_count", exchange.coulombPairBoundCount},
                           {"exchange_pair_bound_count", exchange.exchangePairBoundCount},
                           {"j_screened_quartets", exchange.jScreenedQuartets},
                           {"j_block_visits", exchange.jBlockVisits},
                           {"k_candidate_quartets", exchange.kCandidateQuartets},
                           {"k_union_quartets", exchange.kUnionQuartets},
                           {"k_quartets_evaluated", exchange.kQuartetsEvaluated},
                           {"coulomb_blocks_evaluated", exchange.coulombBlocksEvaluated},
                           {"erf_blocks_evaluated", exchange.erfBlocksEvaluated},
                           {"k_block_visits", exchange.kBlockVisits},
                           {"kernel_walks", exchange.kernelWalks},
                           {"screening_preset", exchange.screeningPreset},
                           {"screening_threshold", exchange.screeningThreshold}};
    }

    // The exchange-correlation grid's screening counts per SCF iteration
    // (schema 50): the engine's own counters, drained at the loop's
    // iteration boundaries. Written exactly when a Kohn-Sham run performed
    // at least one iteration - a Hartree-Fock run integrates no functional
    // and carries no block (the `xc_grid` presence rule). The keys are
    // COUNTS, valid under any machine load, with the unscreened dense
    // denominators kept beside their screened numerators so the screening's
    // share is a measurement a consumer can form from the record alone.
    if (result.xcScreening.has_value())
    {
        std::vector<nlohmann::json> rows;
        rows.reserve(result.xcScreening->perIteration.size());

        for (const auto& row : result.xcScreening->perIteration)
        {
            rows.push_back(
                nlohmann::json{{"iteration", row.iteration},
                               {"evaluations", row.evaluations},
                               {"points", row.counts.points},
                               {"batches", row.counts.batches},
                               {"density_weight_terms", row.counts.densityWeightTerms},
                               {"shell_tests", row.counts.shellTests},
                               {"shell_keeps", row.counts.shellKeeps},
                               {"ao_fetches", row.counts.aoFetches},
                               {"ao_slots_evaluated", row.counts.aoSlotsEvaluated},
                               {"ao_slots_dense", row.counts.aoSlotsDense},
                               {"contraction_pairs", row.counts.contractionPairs},
                               {"contraction_pairs_dense", row.counts.contractionPairsDense}});
        }

        document["xc_screening"] = nlohmann::json{{"per_iteration", rows}};
    }

    // The dispersion correction (schema 41): the resolved form, the source of
    // its parameters, the values the kernel consumed and the energy it
    // contributed to `total_energy_hartree`. Written exactly when the run
    // applied one - a run that wrote no [dispersion] block has no correction
    // to record, and an absent key is that statement (the null-honesty rule).
    if (result.dispersion.has_value())
    {
        const auto& dispersion = *result.dispersion;
        nlohmann::json block{{"form", dispersion.form},
                             {"parameter_source", dispersion.parameterSource},
                             {"parameters", dispersion.parameters},
                             {"energy_hartree", dispersion.energyHartree}};

        if (dispersion.parameterSet.has_value())
        {
            block["parameter_set"] = *dispersion.parameterSet;
        }

        document["dispersion"] = block;
    }

    document["converged"] = result.converged;
    document["iterations"] = result.iterations;
    // The achieved residuals that qualify `converged` (schema 17): always
    // present, null when no SCF loop filled them - the spin_squared pattern,
    // never a fabricated zero.
    document["energy_delta_hartree"] = result.energyDeltaHartree.has_value()
                                           ? nlohmann::json(*result.energyDeltaHartree)
                                           : nullptr;
    document["rms_density_delta"] =
        result.rmsDensityDelta.has_value() ? nlohmann::json(*result.rmsDensityDelta) : nullptr;
    // The linear-dependence removal's disclosure (schema 27): the same null
    // convention as the two residuals above - a run that filled no SCF loop
    // reports null, never a fabricated zero.
    document["num_removed_overlap_directions"] =
        result.numRemovedOverlapDirections.has_value()
            ? nlohmann::json(*result.numRemovedOverlapDirections)
            : nullptr;
    document["total_energy_hartree"] = result.totalEnergyHartree;
    document["electronic_energy_hartree"] = result.electronicEnergyHartree;
    document["spin_squared"] =
        result.spinSquared.has_value() ? nlohmann::json(*result.spinSquared) : nullptr;

    if (result.properties.has_value())
    {
        const auto& populations = result.properties->populations;
        document["populations"] =
            nlohmann::json{{"mulliken",
                            nlohmann::json{{"alpha", populations.mullikenAlpha},
                                           {"beta", populations.mullikenBeta},
                                           {"total", populations.mullikenTotal},
                                           {"spin", populations.mullikenSpin}}},
                           {"lowdin",
                            nlohmann::json{{"alpha", populations.lowdinAlpha},
                                           {"beta", populations.lowdinBeta},
                                           {"total", populations.lowdinTotal},
                                           {"spin", populations.lowdinSpin}}},
                           {"mayer",
                            nlohmann::json{{"bond_orders", populations.mayerBondOrders},
                                           {"free_valences", populations.mayerFreeValences},
                                           {"total_valences", populations.mayerTotalValences}}},
                           {"gopinathan_jug",
                            nlohmann::json{{"bond_orders", populations.gopinathanJugBondOrders}}}};
        document["moments"] = nlohmann::json{{"dipole", result.properties->moments.dipole},
                                             {"quadrupole", result.properties->moments.quadrupole}};

        // The opt-in analyzer blocks: each emitted block lists
        // its members, with null for an analysis the run did not request.
        if (result.properties->charges.has_value())
        {
            document["charges"] =
                nlohmann::json{{"hirshfeld", OptionalVector(result.properties->charges->hirshfeld)},
                               {"voronoi", OptionalVector(result.properties->charges->voronoi)}};
        }

        if (result.properties->esp.has_value())
        {
            const auto& esp = *result.properties->esp;
            document["esp"] = nlohmann::json{{"charges", esp.charges},
                                             {"rms_error", esp.rmsError},
                                             {"point_count", esp.pointCount}};
        }

        if (result.properties->eddb.has_value())
        {
            const auto& eddb = *result.properties->eddb;
            document["eddb"] =
                nlohmann::json{{"total_population", eddb.totalPopulation},
                               {"atomic_populations", eddb.atomicPopulations},
                               {"nobd_occupations", eddb.nobdOccupations},
                               {"central_atom_count", eddb.centralAtomCount},
                               {"two_center_orbital_count", eddb.twoCenterOrbitalCount}};
        }

        if (result.properties->fukui.has_value())
        {
            const auto& fukui = *result.properties->fukui;
            document["fukui"] = nlohmann::json{{"nucleophilic", fukui.nucleophilic},
                                               {"electrophilic", fukui.electrophilic},
                                               {"radical", fukui.radical}};
        }

        if (result.properties->nalewajski.has_value())
        {
            const auto& nalewajski = *result.properties->nalewajski;
            document["nalewajski"] =
                nlohmann::json{{"bond_orders", nalewajski.bondOrders},
                               {"diatomic_covalent", nalewajski.diatomicCovalent},
                               {"atomic_ionic_valence", nalewajski.atomicIonicValence},
                               {"atomic_covalent_valence", nalewajski.atomicCovalentValence},
                               {"total_valence", nalewajski.totalValence}};
        }

        if (result.properties->nocv.has_value())
        {
            const auto& nocv = *result.properties->nocv;
            document["nocv"] = nlohmann::json{
                {"reference", nocv.reference},
                {"electrostatic", nocv.electrostatic},
                {"pauli", nocv.pauli},
                {"orbital", nocv.orbital},
                {"orbital_unrestricted", nocv.orbitalUnrestricted},
                {"binding_energy", nocv.bindingEnergy},
                {"fragment_energies", nocv.fragmentEnergies},
                {"orbital_components", nocv.orbitalComponents},
                {"nocv_eigenvalues", nocv.nocvEigenvalues},
                {"nocv_eigenvalues_negative", nocv.nocvEigenvaluesNegative},
                {"orbital_components_alpha", nocv.orbitalComponentsAlpha},
                {"orbital_components_beta", nocv.orbitalComponentsBeta},
                {"nocv_eigenvalues_alpha", nocv.nocvEigenvaluesAlpha},
                {"nocv_eigenvalues_alpha_negative", nocv.nocvEigenvaluesAlphaNegative},
                {"nocv_eigenvalues_beta", nocv.nocvEigenvaluesBeta},
                {"nocv_eigenvalues_beta_negative", nocv.nocvEigenvaluesBetaNegative}};
        }

        if (result.properties->densityAtNuclei.has_value())
        {
            document["density_at_nuclei"] =
                nlohmann::json{{"values", result.properties->densityAtNuclei->values}};
        }

        if (result.properties->qtaim.has_value())
        {
            const auto& qtaim = *result.properties->qtaim;
            std::vector<nlohmann::json> bcpRows;
            bcpRows.reserve(qtaim.bondCriticalPoints.size());

            for (const auto& bcp : qtaim.bondCriticalPoints)
            {
                bcpRows.push_back(nlohmann::json{{"atom_a", bcp.atomA},
                                                 {"atom_b", bcp.atomB},
                                                 {"position_bohr", bcp.positionBohr},
                                                 {"density", bcp.density},
                                                 {"laplacian", bcp.laplacian},
                                                 {"ellipticity", bcp.ellipticity},
                                                 {"eigenvalues", bcp.eigenvalues},
                                                 {"bond_path", bcp.bondPath}});
            }

            std::vector<nlohmann::json> ocpRows;
            ocpRows.reserve(qtaim.otherCriticalPoints.size());

            for (const auto& ocp : qtaim.otherCriticalPoints)
            {
                ocpRows.push_back(nlohmann::json{{"position_bohr", ocp.positionBohr},
                                                 {"rank", ocp.rank},
                                                 {"signature_sum", ocp.signatureSum}});
            }

            document["qtaim"] = nlohmann::json{{"bond_critical_points", bcpRows},
                                               {"other_critical_points", ocpRows},
                                               {"unconverged_seeds", qtaim.unconvergedSeeds}};
        }

        if (result.properties->molden.has_value())
        {
            document["molden"] = nlohmann::json{{"file", result.properties->molden->file}};
        }

        // The fixed-density exchange-correlation contribution (schema 40):
        // absent unless the run asked for it, so an absent key is "no walk
        // ran" and never "the contribution was zero".
        if (result.properties->xcGradient.has_value())
        {
            const auto& xcGradient = *result.properties->xcGradient;
            document["xc_gradient"] = nlohmann::json{{"gradient", xcGradient.gradient},
                                                     {"energy_hartree", xcGradient.energyHartree}};
        }

        // The total analytic nuclear gradient (schema 46): absent unless the
        // run asked for it, so an absent key is "no gradient was computed" and
        // never "the gradient was zero". Inside the block, the
        // exchange-correlation skeleton term and the dispersion term and its
        // energy follow the same rule one level down: a term nobody computed
        // or requested is absent, never a zero-filled vector or a fabricated
        // 0.0 that a consumer could read as a computed contribution.
        if (result.properties->totalGradient.has_value())
        {
            const auto& total = *result.properties->totalGradient;

            nlohmann::json terms{{"one_electron", total.terms.oneElectron},
                                 {"nuclear_repulsion", total.terms.nuclearRepulsion},
                                 {"coulomb", total.terms.coulomb},
                                 {"exchange", total.terms.exchange},
                                 {"energy_weighted", total.terms.energyWeighted}};

            if (total.terms.xc.has_value())
            {
                terms["xc"] = *total.terms.xc;
            }

            if (total.terms.dispersion.has_value())
            {
                terms["dispersion"] = *total.terms.dispersion;
            }

            if (total.terms.oneBody.has_value())
            {
                terms["one_body"] = *total.terms.oneBody;
            }

            nlohmann::json energies{
                {"electronic_hartree", total.energies.electronic},
                {"reconstructed_electronic_hartree", total.energies.reconstructedElectronic},
                {"nuclear_repulsion_hartree", total.energies.nuclearRepulsion},
                {"total_hartree", total.energies.total}};

            if (total.energies.dispersion.has_value())
            {
                energies["dispersion_hartree"] = *total.energies.dispersion;
            }

            const nlohmann::json oneElectronCounts{
                {"orbital_pairs", total.counts.oneElectron.orbitalPairs},
                {"overlap_tuples", total.counts.oneElectron.overlapTuples},
                {"kinetic_tuples", total.counts.oneElectron.kineticTuples},
                {"nuclear_tuples", total.counts.oneElectron.nuclearTuples}};
            const nlohmann::json twoElectronCounts{
                {"bra_pairs", total.counts.twoElectron.braPairs},
                {"ket_pairs", total.counts.twoElectron.ketPairs},
                {"quartets", total.counts.twoElectron.quartets},
                {"screened_quartets", total.counts.twoElectron.screenedQuartets}};

            nlohmann::json block{
                {"gradient", total.gradient},
                {"terms", terms},
                {"energies", energies},
                {"sizes",
                 nlohmann::json{{"atom_count", total.sizes.atomCount},
                                {"num_basis_functions", total.sizes.numBasisFunctions},
                                {"num_occupied", total.sizes.numOccupied},
                                {"num_virtual", total.sizes.numVirtual}}},
                {"counts",
                 nlohmann::json{{"one_electron", oneElectronCounts},
                                {"two_electron", twoElectronCounts}}},
                {"stationarity_residual", total.stationarityResidual},
                {"energy_residual_hartree", total.energyResidualHartree}};

            // The derivative tier the dispersion term was taken at (schema
            // 48). Present exactly when a `d4` correction's term was
            // assembled, so a consumer reads the derivative's own name rather
            // than inferring it from the form alone.
            if (total.dispersionTier.has_value())
            {
                block["dispersion_tier"] = *total.dispersionTier;
            }

            // The embedding (schema 56): its own serializer, so the record
            // block and the standalone validator read one shape.
            if (total.embedding.has_value())
            {
                block["embedding"] =
                    nlohmann::json::parse(SerializeEmbeddingRecordJson(*total.embedding));
            }

            // The spin reference's identity (schema 55): present exactly when
            // the gradient was assembled from a spin reference, absent on the
            // closed-shell assembly.
            if (total.referenceKind.has_value())
            {
                block["reference_kind"] = *total.referenceKind;
            }

            if (total.spinSquared.has_value())
            {
                block["spin_squared"] = *total.spinSquared;
            }

            if (total.numOccupiedBeta.has_value())
            {
                block["num_occupied_beta"] = *total.numOccupiedBeta;
            }

            document["total_gradient"] = std::move(block);
        }

        if (result.properties->totalHessian.has_value())
        {
            const auto& total = *result.properties->totalHessian;
            nlohmann::json counts{{"one_electron_pairs", total.counts.oneElectronPairs},
                                  {"two_electron_quartets", total.counts.twoElectronQuartets},
                                  {"response_builder_calls", total.counts.responseBuilderCalls},
                                  {"response_quartet_passes", total.counts.responseQuartetPasses},
                                  {"response_densities", total.counts.responseDensities},
                                  {"response_kernel_calls", total.counts.responseKernelCalls},
                                  {"response_grid_passes", total.counts.responseGridPasses}};
            nlohmann::json block{{"hessian", total.hessian},
                                 {"response_contraction", total.responseContraction},
                                 {"response_asymmetry", total.responseAsymmetry},
                                 {"path", total.path},
                                 {"grid_symmetric", total.gridSymmetric},
                                 {"stationarity_residual", total.stationarityResidual},
                                 {"right_hand_side_skeleton_norm", total.rightHandSideSkeletonNorm},
                                 {"right_hand_side_orbital_norm", total.rightHandSideOrbitalNorm},
                                 {"right_hand_side_density_norm", total.rightHandSideDensityNorm},
                                 {"response_iterations", total.responseIterations},
                                 {"response_residuals", total.responseResiduals},
                                 {"counts", std::move(counts)}};

            if (total.hessianSalc.has_value())
            {
                block["hessian_salc"] = *total.hessianSalc;
            }

            if (!total.irrepLabels.empty())
            {
                block["irrep_labels"] = total.irrepLabels;
                block["irrep_block_sizes"] = total.irrepBlockSizes;
            }

            if (total.referenceKind.has_value())
            {
                block["reference_kind"] = *total.referenceKind;
            }

            if (total.spinSquared.has_value())
            {
                block["spin_squared"] = *total.spinSquared;
            }

            if (total.numOccupiedBeta.has_value())
            {
                block["num_occupied_beta"] = *total.numOccupiedBeta;
            }

            document["total_hessian"] = std::move(block);
        }

        if (result.properties->staticPolarizability.has_value())
        {
            const auto& polar = *result.properties->staticPolarizability;
            nlohmann::json block{{"tensor", polar.tensor},
                                 {"response_asymmetry", polar.responseAsymmetry},
                                 {"response_iterations", polar.responseIterations},
                                 {"response_residuals", polar.responseResiduals},
                                 {"response_builder_calls", polar.responseBuilderCalls},
                                 {"response_densities", polar.responseDensities},
                                 {"response_kernel_calls", polar.responseKernelCalls},
                                 {"response_grid_passes", polar.responseGridPasses}};

            if (polar.referenceKind.has_value())
            {
                block["reference_kind"] = *polar.referenceKind;
            }

            document["static_polarizability"] = std::move(block);
        }

        if (result.properties->stability.has_value())
        {
            std::vector<nlohmann::json> channels;
            channels.reserve(result.properties->stability->size());

            for (const auto& channel : *result.properties->stability)
            {
                channels.push_back(nlohmann::json{{"coupling", channel.coupling},
                                                  {"symmetry", channel.symmetry},
                                                  {"lowest_eigenvalue", channel.lowestEigenvalue},
                                                  {"lowest_eigenvector", channel.lowestEigenvector},
                                                  {"residual", channel.residual},
                                                  {"iterations", channel.iterations},
                                                  {"builder_calls", channel.builderCalls},
                                                  {"densities", channel.densities},
                                                  {"kernel_calls", channel.kernelCalls},
                                                  {"grid_passes", channel.gridPasses}});
            }

            document["stability"] = std::move(channels);
        }

        if (result.properties->excitedStates.has_value())
        {
            document["excited_states"] = SerializeExcitedStates(*result.properties->excitedStates);
        }
    } else
    {
        // Same honesty policy as spin_squared: null means "not computed",
        // not "zero".
        document["populations"] = nullptr;
        document["moments"] = nullptr;
    }

    // The full-group labeling blocks: the single RHF channel, the
    // UHF beta channel. Absent when the stage did not run (a C1 molecule,
    // the [symmetry] full_group = false switch, or an unrealizable group)
    // — never a fabricated C1 record.
    if (result.symmetry.has_value())
    {
        document["symmetry"] = SerializeSymmetry(*result.symmetry);
    }

    if (result.symmetryBeta.has_value())
    {
        document["symmetry_beta"] = SerializeSymmetry(*result.symmetryBeta);
    }

    // The symmetry-blocking disclosure (schema 32): the guard's decision
    // beside the labeling blocks it qualifies. The restricted path (schema
    // 47) writes its ONE report as the object's own body - there is no second
    // channel for a wrapper to disambiguate - while the unrestricted path
    // keeps the alpha/beta pair, written when EITHER channel disclosed
    // anything with a channel that did not disclose null inside it - never a
    // fabricated kUsed, and never a fabricated kNotRequested either: a run
    // that never asked carries no block at all, which is the statement. One
    // shape or the other, never both: the single report is the restricted
    // form, and a result cannot legitimately carry it beside a spin pair.
    if (result.symmetryBlocking.has_value())
    {
        document["symmetry_blocking"] = SerializeSymmetryBlocking(*result.symmetryBlocking);
    } else if (result.symmetryBlockingAlpha.has_value() || result.symmetryBlockingBeta.has_value())
    {
        document["symmetry_blocking"] =
            nlohmann::json{{"alpha",
                            result.symmetryBlockingAlpha.has_value()
                                ? SerializeSymmetryBlocking(*result.symmetryBlockingAlpha)
                                : nlohmann::json(nullptr)},
                           {"beta",
                            result.symmetryBlockingBeta.has_value()
                                ? SerializeSymmetryBlocking(*result.symmetryBlockingBeta)
                                : nlohmann::json(nullptr)}};
    }

    // The term_counters block (run_driver.cpp publishes it on
    // an instrumented ri_j run - the schema doc's exactly-five-ids
    // contract); absent on every other run, never a fabricated block.
    if (result.termCounters.has_value())
    {
        const auto& counters = *result.termCounters;
        document["term_counters"] = nlohmann::json{{"x", counters.x},
                                                   {"p3", counters.p3},
                                                   {"g3", counters.g3},
                                                   {"qx", counters.qx},
                                                   {"gx", counters.gx}};
    }

    // The certified mixed-precision bound block (run_driver.cpp fills
    // it from the direct builder's certifiedBoundSumOut out-parameter on
    // the machinery members); absent wherever no call reported the
    // quantity, never a fabricated block and never a false zero. Schema
    // 16 adds the global budget enforcement's own members: the routed
    // bound sum, the preset-derived budget, and the comparison's verdict.
    // They are one block, not two, because they answer one question (what
    // the fp32 lane delivered and whether the preset's budget allowed it),
    // and a reader must never see the enforcement's numbers without the
    // `enforced` flag that says they were measured.
    if (result.certifiedBound.has_value())
    {
        const auto& bound = *result.certifiedBound;
        document["certified_bound"] = nlohmann::json{{"calls", bound.calls},
                                                     {"last_call_ha", bound.lastCallHa},
                                                     {"max_call_ha", bound.maxCallHa},
                                                     {"enforced", bound.enforced},
                                                     {"demoted", bound.demoted},
                                                     {"budget_ha", bound.budgetHa},
                                                     {"routed_ha", bound.routedHa},
                                                     {"routed_quartets", bound.routedQuartets},
                                                     {"fell_back_to_fp64", bound.fellBackToFp64}};

        // The reason rides the verdict, never on its own (the eri_store
        // block's rule): a reason on a call that was not demoted would be a
        // sentence with nothing to explain.
        if (bound.demoted)
        {
            document["certified_bound"]["demoted_reason"] = bound.demotedReason;
        }
    }

    // The QFMM model block (schema 29): what the composed-QFMM builder's
    // Coulomb half actually ran, mirrored from the engine's own record
    // (QfmmHfFockBuilder::ModelRecord) rather than recomputed from the input,
    // so the document cannot disagree with the build about which model
    // produced the reported energy. Absent on every other family, never a
    // fabricated block.
    //
    // The far field's accuracy budget rides the same block rather than a
    // second one, because it is a fact about the same build and is read
    // beside the same model: the schema-37 members carry the preset budget
    // the far field was held to and the a-priori truncation bound's verdict
    // on it, so a run whose far field missed that budget states the miss
    // instead of leaving a consumer to infer it from an accuracy it cannot
    // see. They are written on every present block, with the arm's own flag
    // as the answer for the builds that did not arm it - the
    // `certified_bound` rule, and the reason none of the seven is omitted.
    // The near-field lane (schema 47) is written on every present block for
    // the same reason: `false` states the lane is off (or the preset's gate),
    // so a consumer never infers the lane's state from an absent key.
    if (result.qfmmModel.has_value())
    {
        const auto& model = *result.qfmmModel;
        document["qfmm_model"] =
            nlohmann::json{{"extent_model", model.extentModel},
                           {"separation_mode", model.separationMode},
                           {"separation_k", model.separationK},
                           {"theta", model.theta},
                           {"error_aware_admission", model.errorAwareAdmission},
                           {"far_field_budget", model.farFieldBudget},
                           {"per_interaction_budget", model.perInteractionBudget},
                           {"geometric_far_pair_count", model.geometricFarPairCount},
                           {"pairs_moved_to_near_field", model.pairsMovedToNearField},
                           {"fell_through_to_cap", model.fellThroughToCap},
                           {"worst_truncation_bound", model.worstTruncationBound},
                           {"certified_near_field_lane", model.certifiedNearFieldLane}};
    }

    // The resources_resolved block: the caps the run applied and the
    // enforcement record; cap_note appears only when the in-process cap
    // was not applied.
    const auto& resources = result.resourcesResolved;
    nlohmann::json resourcesBlock = {{"memory_cap_gib", resources.memoryCapGiB},
                                     {"thread_cap", resources.threadCap},
                                     {"in_process_cap_applied", resources.inProcessCapApplied}};

    if (resources.capNote.has_value())
    {
        resourcesBlock["cap_note"] = *resources.capNote;
    }

    // The ri_j budget path record: the cap-derived
    // workspace budget the engine's Create-time estimate reserved from,
    // and the mode decision with its firing estimate terms. Present only
    // on the budget path (a positive cap); the legacy null-budget path
    // leaves both absent.
    if (resources.workspaceBudget.has_value())
    {
        resourcesBlock["workspace_budget"] =
            nlohmann::json{{"capacity_bytes", resources.workspaceBudget->capacityBytes},
                           {"committed_bytes", resources.workspaceBudget->committedBytes}};
    }

    // The mode-record block of one builder's Create-time decision: shared
    // by the coulomb half (mode_record) and, on UHF runs, the exchange
    // half (exchange_mode_record - the UHF Fock builds from two direct
    // builders, and both admission-gate observations must be visible).
    const auto writeModeRecord = [&resourcesBlock](const char* key, const RunModeRecord& mode) {
        resourcesBlock[key] = nlohmann::json{{"mode", mode.mode},
                                             {"forced_disk", mode.forcedDisk},
                                             {"predicted_bytes", mode.predictedBytes},
                                             {"reserved_bytes", mode.reservedBytes},
                                             {"budget_bytes", mode.budgetBytes},
                                             {"remaining_at_decision", mode.remainingAtDecision},
                                             {"max_batch_bytes", mode.maxBatchBytes},
                                             {"pair_store_bytes", mode.pairStoreBytes},
                                             {"pattern_bytes", mode.patternBytes},
                                             {"scratch_bytes", mode.scratchBytes},
                                             {"structural_bytes", mode.structuralBytes},
                                             {"cache_bytes", mode.cacheBytes},
                                             {"light_store_bytes", mode.lightStoreBytes},
                                             {"chunk_arena_bytes", mode.chunkArenaBytes},
                                             {"chunk_pattern_bytes", mode.chunkPatternBytes},
                                             {"chunk_index_bytes", mode.chunkIndexBytes},
                                             {"light_shells_bytes", mode.lightShellsBytes},
                                             {"chunk_pairs", mode.chunkPairs},
                                             {"disk_bytes", mode.diskBytes},
                                             {"tensor_bytes", mode.tensorBytes},
                                             {"ri_matrix_bytes", mode.riMatrixBytes},
                                             {"task_list_bytes", mode.taskListBytes},
                                             {"metric_bytes", mode.metricBytes},
                                             {"orbital_aux_bytes", mode.orbitalAuxBytes},
                                             {"outer_store_bytes", mode.outerStoreBytes},
                                             {"exchange_bytes", mode.exchangeBytes},
                                             {"exchange_scratch_bytes", mode.exchangeScratchBytes},
                                             {"pattern_excluded", mode.patternExcluded},
                                             {"tensor_excluded", mode.tensorExcluded},
                                             {"class_table_bytes", mode.classTableBytes},
                                             {"class_path_disengaged", mode.classPathDisengaged},
                                             {"concurrent_slots", mode.concurrentSlots},
                                             {"default_team_size", mode.defaultTeamSize}};
    };

    if (resources.modeRecord.has_value())
    {
        writeModeRecord("mode_record", *resources.modeRecord);
    }

    // The RI tensor-mode request record (schema 19, the requested-vs-ran
    // pairing; schema 22 emits it for both request keys): written whenever
    // the input NAMED method.ri_tensor_mode or [diagnostics] force_disk_ri,
    // whatever ran. `reason` is omitted when the outcome is "honoured" (the
    // null honesty policy: the selection record's absent-member rule).
    // `forced` names the KEY that carried the request and is always written.
    if (resources.riTensorMode.has_value())
    {
        const RunRiTensorMode& mode = *resources.riTensorMode;
        nlohmann::json modeBlock = {{"requested", mode.requested},
                                    {"resolved", mode.resolved},
                                    {"outcome", mode.outcome},
                                    {"forced", mode.forced}};

        if (mode.reason.has_value())
        {
            modeBlock["reason"] = *mode.reason;
        }

        resourcesBlock["ri_tensor_mode"] = std::move(modeBlock);
    }

    if (resources.exchangeModeRecord.has_value())
    {
        writeModeRecord("exchange_mode_record", *resources.exchangeModeRecord);
    }

    // The composed full-RI builder's rung record (schema 30): the ri_jk
    // family's own Create-time decision, in ITS vocabulary. Deliberately not
    // written through writeModeRecord above, in either direction: the two
    // records' rung words (kFast/kBlocked against kFastPath/kLightPath) and
    // term decompositions name different rungs and different allocations, so
    // sharing a block would leave every number's meaning to be derived from
    // selection.builder. Absent when no budgeted RI-K builder was created -
    // the no-budget path takes the fast rung without a decision to record.
    if (resources.riJkMode.has_value())
    {
        const RunRiJkMode& rung = *resources.riJkMode;
        resourcesBlock["ri_jk_mode"] =
            nlohmann::json{{"rung", rung.rung},
                           {"predicted_bytes", rung.predictedBytes},
                           {"reserved_bytes", rung.reservedBytes},
                           {"budget_bytes", rung.budgetBytes},
                           {"remaining_at_decision", rung.remainingAtDecision},
                           {"max_batch_bytes", rung.maxBatchBytes},
                           {"structural_bytes", rung.structuralBytes},
                           {"root_bytes", rung.rootBytes},
                           {"tensor_bytes", rung.tensorBytes},
                           {"occ_transform_bytes", rung.occTransformBytes},
                           {"fock_bytes", rung.fockBytes},
                           {"arena_bytes", rung.arenaBytes},
                           {"slice_functions", rung.sliceFunctions},
                           {"slice_count", rung.sliceCount}};
    }

    // The ri_chunk_bytes request record (schema 23): written whenever the
    // input NAMED method.ri_chunk_bytes, whatever ran. The hint's consumption
    // site sits inside the ri_j_link family's disk-rung lambda, so without
    // this block a run that wrote the key and never read it said nothing about
    // it anywhere in the document. `reason` is omitted when the outcome is
    // "honoured" (the null honesty policy, the ri_tensor_mode rule above).
    if (resources.riChunkBytes.has_value())
    {
        const RunRiChunkBytes& chunk = *resources.riChunkBytes;
        nlohmann::json chunkBlock = {{"requested_bytes", chunk.requestedBytes},
                                     {"outcome", chunk.outcome}};

        if (chunk.reason.has_value())
        {
            chunkBlock["reason"] = *chunk.reason;
        }

        resourcesBlock["ri_chunk_bytes"] = std::move(chunkBlock);
    }

    // The ri_orbit_expansion request record (schema 26): written whenever the
    // input NAMED method.ri_orbit_expansion, whatever the family and whatever
    // ran. The key's consumption is one branch deep (the ri_j_link arm) and
    // the engine it drives is inert until that branch hands it a point-group
    // reduction, so a requested-but-inert run and a requested-and-engaged run
    // would otherwise serialize identically. `requested` is always written
    // (a false request is a fact about the input); `reason` is omitted when
    // the outcome is "engaged" (the null honesty policy, the ri_tensor_mode
    // rule above).
    if (resources.riOrbitExpansion.has_value())
    {
        const RunRiOrbitExpansion& orbit = *resources.riOrbitExpansion;
        nlohmann::json orbitBlock = {{"requested", orbit.requested}, {"outcome", orbit.outcome}};

        if (orbit.reason.has_value())
        {
            orbitBlock["reason"] = *orbit.reason;
        }

        resourcesBlock["ri_orbit_expansion"] = std::move(orbitBlock);
    }

    // The eri_store request record (schema 33): written whenever the input
    // NAMED method.eri_cache_store, on BOTH the honoured and the demoted arm,
    // because the block is the demotion's disclosure surface and not only the
    // success path's evidence. The requested path is written in both cases -
    // a disclosure that did not say what was asked for could not be read as a
    // disclosure of anything. `demoted_reason` is omitted when the request was
    // honoured (the null honesty policy, the ri_tensor_mode rule above), and
    // the per-class array is omitted when it is empty rather than written as
    // an empty one (the same rule applied one level down).
    if (resources.eriStore.has_value())
    {
        const RunEriStore& store = *resources.eriStore;
        nlohmann::json storeBlock = {{"path", store.path},
                                     {"engaged", store.engaged},
                                     {"demoted", store.demoted},
                                     {"hit_quartets", store.hitQuartets},
                                     {"miss_quartets", store.missQuartets},
                                     {"read_ms", store.readMs},
                                     {"recompute_ms", store.recomputeMs}};

        if (store.demotedReason.has_value())
        {
            storeBlock["demoted_reason"] = *store.demotedReason;
        }

        if (!store.hitQuartetsByClass.empty())
        {
            nlohmann::json classes = nlohmann::json::array();

            for (const RunEriStoreClassHits& row : store.hitQuartetsByClass)
            {
                classes.push_back(
                    {{"l_bra", row.lBra}, {"l_ket", row.lKet}, {"hit_quartets", row.hitQuartets}});
            }

            storeBlock["hit_quartets_by_class"] = std::move(classes);
        }

        resourcesBlock["eri_store"] = std::move(storeBlock);
    }

    // The eri_cache request record (schema 43): written exactly when the
    // input wrote method.eri_cache_bytes. The requested and granted budgets
    // are always written (a request record that did not say what was asked
    // for could not pair it with what ran); `effective_bytes` is written
    // when the engine made a mode decision, 0 included - a fired budget of
    // 0 is the true "the cache did not engage" reading, never an absence;
    // `clamped` is always written so the comparison is readable without
    // re-deriving it.
    if (resources.eriCache.has_value())
    {
        const RunEriCache& cache = *resources.eriCache;
        nlohmann::json cacheBlock = {{"requested_bytes", cache.requestedBytes},
                                     {"granted_bytes", cache.grantedBytes},
                                     {"clamped", cache.clamped}};

        if (cache.effectiveBytes.has_value())
        {
            cacheBlock["effective_bytes"] = *cache.effectiveBytes;
        }

        resourcesBlock["eri_cache"] = std::move(cacheBlock);
    }

    // The compute-profile block (schema 20): the hardware input the
    // certified fp32 lane's default was resolved against, with the verdict
    // and the threshold it was compared against, so the decision is auditable
    // without the reader re-deriving the rule. Every number is written, not
    // only the ones that fired: a passing gate still emits its readings.
    if (resources.computeProfile.has_value())
    {
        const RunComputeProfile& profile = *resources.computeProfile;
        resourcesBlock["compute_profile"] =
            nlohmann::json{{"source", profile.source},
                           {"fp32_gflops", profile.fp32Gflops},
                           {"fp64_gflops", profile.fp64Gflops},
                           {"ratio", profile.ratio},
                           {"measured", profile.measured},
                           {"simd_lane", profile.simdLane},
                           {"pairs", profile.pairs},
                           {"ratio_spread", profile.ratioSpread},
                           {"certified_lane_default", profile.certifiedLaneDefault},
                           {"certified_lane_forced", profile.certifiedLaneForced},
                           {"certified_lane_min_ratio", profile.certifiedLaneMinRatio}};
    }

    // The selection record serializes LAST in the block:
    // consumers that read only the early keys are unaffected by the schema
    // addition (the schema_version bump says what changed).
    if (resources.selection.has_value())
    {
        const auto& selection = *resources.selection;
        nlohmann::json selectionBlock = {{"builder", std::string(ToString(selection.builder))},
                                         {"reasoning", selection.reasoning}};

        // The within-family member name (schema 15), the additive sibling
        // of `builder`: the family word stays the family word (a lean run
        // reports "direct"), and this key says which member of it ran.
        // Absent when the record never resolved (the null honesty policy).
        if (selection.builderMember.has_value())
        {
            selectionBlock["builder_member"] = *selection.builderMember;
        }

        if (selection.picked.has_value())
        {
            selectionBlock["picked"] = std::string(ToString(*selection.picked));
        }

        if (selection.explicitBuilder.has_value())
        {
            selectionBlock["explicit_builder"] = std::string(ToString(*selection.explicitBuilder));
        }

        if (selection.warning.has_value())
        {
            selectionBlock["warning"] = *selection.warning;
        }

        // The exchange-approximation disclosure (schema 24). Written when an
        // approximate builder was wired OR the aux selection carries a notice
        // (the trigger is wider than that - see RunApproximation's own
        // note). Absence means "exact AND no notice" rather than an unknown, so
        // a consumer never has to guess whether the writer forgot it; the block
        // itself costs the record nothing, because the common case has neither
        // an approximation nor a notice and emits no block at all.
        if (selection.approximation.has_value())
        {
            selectionBlock["approximation"] = {{"exchange", selection.approximation->exchange},
                                               {"aux_basis", selection.approximation->auxBasis}};

            // The aux-selection notice. Omitted when the selection is in
            // no weak region: an absent key is the "no warning" of this field,
            // the same null honesty the block's own absence uses one level up.
            if (selection.approximation->auxNotice.has_value())
            {
                selectionBlock["approximation"]["aux_notice"] = *selection.approximation->auxNotice;
            }

            // The measured-error disclosure (schema 31). Written exactly when the
            // block's `exchange` names an APPROXIMATED contraction, which is a
            // NARROWER rule than the block's own presence (schema 25 keeps the
            // block on an exact-kernel run carrying a notice): on that arm the
            // fitted exchange's error is no error of this run's, so writing it
            // would be a lie about the run rather than a disclosure of it. An
            // absent key is the "not approximated" of this field, the same null
            // honesty the notice beside it uses.
            if (selection.approximation->exchangeError.has_value())
            {
                const auto& exchangeError = *selection.approximation->exchangeError;
                selectionBlock["approximation"]["exchange_error"] = {
                    {"measured_per_atom_hartree", exchangeError.measuredPerAtomHartree},
                    {"bar_per_atom_hartree", exchangeError.barPerAtomHartree},
                    {"bar_preset", exchangeError.barPreset},
                    {"measured_on", exchangeError.measuredOn},
                    {"measured_aux_basis", exchangeError.measuredAuxBasis}};
            }
        }

        // The coefficient-seam provenance block (schema 11). RETIRED
        // PRODUCER: the ranking that filled it died with
        // the lean flip, so no driver path sets `coefficients` and
        // this branch is unreachable in a real run - the serializer keeps
        // the shape for the record's versioned contract and the io tests
        // are its only caller. Absence IS the record's "none".
        if (selection.coefficients.has_value())
        {
            const auto& coefficients = *selection.coefficients;
            nlohmann::json coefficientsBlock = {{"file_version", coefficients.fileVersion},
                                                {"machine_class_key", coefficients.machineClassKey},
                                                {"basis_family_id", coefficients.basisFamilyId},
                                                {"preset_id", coefficients.presetId},
                                                {"borrowed", coefficients.borrowed}};
            nlohmann::json scores = nlohmann::json::array();

            for (const RunSelectionScore& score : coefficients.scores)
            {
                scores.push_back({{"candidate", score.candidate},
                                  {"score_seconds", score.scoreSeconds},
                                  {"source", score.source},
                                  {"selectable", score.selectable}});
            }

            coefficientsBlock["scores"] = std::move(scores);

            if (coefficients.cellKey.has_value())
            {
                coefficientsBlock["cell_key"] = *coefficients.cellKey;
            }

            if (coefficients.inflation.has_value())
            {
                coefficientsBlock["inflation"] = *coefficients.inflation;
            }

            selectionBlock["coefficients"] = std::move(coefficientsBlock);
        }

        resourcesBlock["selection"] = std::move(selectionBlock);
    }

    document["resources_resolved"] = std::move(resourcesBlock);

    document["timings_ms"] = {{"total", result.timingsMs.totalMs},
                              {"scf_loop", result.timingsMs.scfLoopMs}};

    // The RESOLVED builder selection in the orthogonal axis vocabulary (schema
    // 35). Always present - every run resolves a
    // builder, so the triple is always determinable, and an absent block could
    // only mean the driver forgot to fill it. `legacy_spelling` is the absent
    // half and carries the deprecation: it and `deprecated_key` are written
    // exactly when the input named its selection through the deprecated
    // `[method] fock_builder` key, so a reader can see which vocabulary the file
    // was written in. `deprecated_key` names the KEY rather than repeating the
    // deprecation in prose, because a record member that carries an explanation
    // is a second thing to keep current; `requested_by` is what keeps the
    // absence unambiguous - it distinguishes the `[builder]` axes from the size
    // ladder, which `legacy_spelling`'s absence alone cannot.
    {
        const auto& axes = result.builderAxes;
        nlohmann::json axesBlock{{"integral_family", axes.integralFamily},
                                 {"storage_tier", axes.storageTier},
                                 {"execution_backend", axes.executionBackend},
                                 {"requested_by", axes.requestedBy},
                                 {"exchange_screen", axes.exchangeScreen}};

        if (axes.linkThreshold.has_value())
        {
            axesBlock["link_threshold"] = *axes.linkThreshold;
            axesBlock["link_walk_threshold"] = *axes.linkWalkThreshold;
        }

        if (axes.linkQuartets.has_value())
        {
            axesBlock["link_quartets"] = *axes.linkQuartets;
        }

        if (axes.legacySpelling.has_value())
        {
            axesBlock["legacy_spelling"] = *axes.legacySpelling;
            axesBlock["deprecated_key"] = "method.fock_builder";
        }

        // Schema 39: the device the run REQUIRED. Present exactly when the file
        // wrote `[builder] device`, absent otherwise - an omitted key is not a
        // requirement, and writing "host" for it would be the record answering a
        // question the input never asked. It is written at top level of this
        // block rather than nested, because it is a requirement about the
        // SELECTION's placement and not a fourth axis value: `execution_backend`
        // above says the device class, this says which device.
        if (axes.device.has_value())
        {
            axesBlock["device"] = *axes.device;
        }

        document["builder_axes"] = std::move(axesBlock);
    }

    // The Fock-build planner's decision (schema 49). Present exactly when the
    // input wrote a half key; a run whose whole selection the axes above
    // already state carries no block, and the absence is the "no request" the
    // null-honesty rule requires. The provider words are the plan's own - the
    // planner's vocabulary is shared with the input through the family axis -
    // and the accounting word is what keeps a mixed plan's assembled Fock
    // checkable from the document alone.
    if (result.fockPlan.has_value())
    {
        const auto& plan = *result.fockPlan;

        const auto halfBlock = [](const RunFockHalfPlan& half) {
            nlohmann::json block{{"role", half.role},
                                 {"provider", half.provider},
                                 {"provider_class", half.providerClass},
                                 {"kernel", half.kernel},
                                 {"accounting", half.accounting}};

            if (half.auxBasis.has_value())
            {
                block["aux_basis"] = *half.auxBasis;
            }

            return block;
        };

        nlohmann::json planBlock{{"coulomb", halfBlock(plan.coulomb)},
                                 {"same_provider", plan.sameProvider},
                                 {"mixed", plan.mixed},
                                 {"constraints", plan.constraints},
                                 {"reasoning", plan.reasoning}};

        if (plan.exchange.has_value())
        {
            planBlock["exchange"] = halfBlock(*plan.exchange);
        }

        document["fock_plan"] = std::move(planBlock);
    }

    // The algorithm plan (schema 57): the resolved axes and their sources,
    // the planning pass's counted work and the human log line. Prediction
    // keys (per-axis predictedSeconds and estimatedSeconds) are written only
    // when a calibration predicted them; the fallback claims no prediction.
    if (result.plan.has_value())
    {
        const auto& plan = *result.plan;
        nlohmann::json planBlock{{"version", plan.version}, {"source", plan.source}};

        if (plan.calibration.has_value())
        {
            planBlock["calibration"] =
                nlohmann::json{{"id", plan.calibration->id}, {"sha256", plan.calibration->sha256}};
        } else
        {
            planBlock["calibration"] = nullptr;
        }

        planBlock["axes"] = SerializePlanAxes(plan.axes);

        if (plan.estimatedSeconds.has_value())
        {
            planBlock["estimatedSeconds"] = *plan.estimatedSeconds;
        }

        planBlock["nIter"] =
            plan.nIter.has_value() ? nlohmann::json(*plan.nIter) : nlohmann::json(nullptr);
        planBlock["crossoverIterations"] = plan.crossoverIterations.has_value()
                                               ? nlohmann::json(*plan.crossoverIterations)
                                               : nlohmann::json(nullptr);
        planBlock["counts"] = nlohmann::json{{"pairs", plan.counts.pairs},
                                             {"w_q", plan.counts.wQ},
                                             {"visits", plan.counts.visits},
                                             {"w_3c", plan.counts.w3c},
                                             {"farPairs", plan.counts.farPairs},
                                             {"m2l", plan.counts.m2l},
                                             {"storeBytes", plan.counts.storeBytes}};

        nlohmann::json admissible = nlohmann::json::array();

        for (const auto& entry : plan.admissible)
        {
            nlohmann::json item{{"plan", entry.plan}};

            if (entry.predictedSeconds.has_value())
            {
                item["predictedSeconds"] = *entry.predictedSeconds;
            }

            admissible.push_back(std::move(item));
        }

        planBlock["admissible"] = std::move(admissible);
        planBlock["log"] = plan.log;

        if (plan.response.has_value())
        {
            planBlock["response"] = SerializePlanResponse(*plan.response);
        }

        document["plan"] = std::move(planBlock);
    }

    MarkNonFiniteNumbers(document);
    return document.dump(2);
}

} // namespace qcx::io
