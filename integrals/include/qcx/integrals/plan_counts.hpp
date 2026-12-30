#pragma once

/// \file
/// The planner's deterministic counting pass: the counted work of one SCF
/// plan before the SCF runs.
///
/// These functions are pure integer arithmetic over the shell pair list, the
/// Schwarz neighbour list and (for the QFMM forms) the octree and its
/// interaction lists. They perform no timing, read no density and take no
/// thread-dependent path, so the counts are identical across machines,
/// thread counts and runs. The planner prices a plan as a sum of these
/// counts times per-unit rates from one installed calibration record; the
/// counts themselves carry no rates and are recorded on every plan
/// (qcx::integrals::PlanCounts).
///
/// The direct work unit of one canonical quartet q = (a b | c d) is
///
///     w(q) = K_a K_b K_c K_d H(L_ab) H(L_cd),
///
/// where K_x is the primitive count of shell x, L_ab = l_a + l_b and
/// H(L) = (L + 1)(L + 2)(L + 3) / 6 is the McMurchie-Davidson Hermite count.
/// Quartets are bucketed by b = L_a + L_b + L_c + L_d, folded into the top
/// bucket above kPlanWorkBuckets - 1, and each bucket carries the sum of
/// w(q) over its quartets. The RI 3-index work unit is built the same way on
/// a shell triple (a b | P); the QFMM near-field quartets are the direct
/// unit on the near-field candidate list.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/molecule/molecule.hpp"

#include <array>
#include <cstdint>

namespace qcx::integrals {

/// The number of work buckets (b = 0..8; larger L sums fold into bucket 8).
/// \ingroup qcx-integrals
inline constexpr std::size_t kPlanWorkBuckets = 9;

/// The counted work of one planning pass. Every field is an exact integer
/// count; the JSON record's `plan.counts` block carries these under the names
/// noted per field.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct PlanCounts {
    /// Canonical shell pairs (`pairs`).
    std::uint64_t pairs = 0;
    /// Sum of the quartet work unit w(q) over the candidate quartets, per
    /// bucket (`w_q`): direct screened quartets for a direct plan, near-field
    /// near-list quartets for a QFMM plan.
    std::array<std::uint64_t, kPlanWorkBuckets> wQ{};
    /// Visits (`visits`): the candidate quartets of the direct screen, or
    /// the 3-index candidate triples of an RI plan. For a mixed plan
    /// (ri_j_link: fitted Coulomb plus direct exchange) this is the sum of
    /// the RI candidate triples and the direct exchange candidate quartets;
    /// the two terms are separable through w3c and wQ.
    std::uint64_t visits = 0;
    /// Sum of the 3-index work unit over the candidate auxiliary triples, per
    /// bucket (`w_3c`); zero when no auxiliary fit is planned.
    std::array<std::uint64_t, kPlanWorkBuckets> w3c{};
    /// Well-separated node pairs of the QFMM octree (`farPairs`); zero when
    /// no QFMM multi-pole field is planned.
    std::uint64_t farPairs = 0;
    /// M2L translation terms (`m2l`): farPairs x (p + 1)^4, p the preset's
    /// multipole order; zero when no QFMM field is planned.
    std::uint64_t m2l = 0;
    /// The integral-store bytes (`storeBytes`): the dense 8 n_basis^2 n_aux
    /// tensor of a fitted plan; zero for a plan that stores no integral
    /// tensor. These are the counted store bytes only, not a peak-resident
    /// estimate.
    std::uint64_t storeBytes = 0;
};

/// Counts the direct screened plan's work: the canonical shell pairs, the
/// Schwarz neighbour-list candidate quartets and their work-unit histogram.
/// The neighbour list is the one the direct builder builds at \p accuracy
/// (cutoff SchwarzThreshold(accuracy) x kNeighborListSlack), so `visits`
/// equals the `candidateQuartets` a density-screen-off BuildJkMany or
/// BuildFock reports on the same molecule and basis.
/// \param molecule The molecule (atom geometry, Bohr).
/// \param basisSet The orbital basis.
/// \param accuracy The accuracy preset whose Schwarz threshold builds the
/// candidate list.
/// \returns The direct counts, or an Error from the pair list, the shell
/// flattening or the Schwarz bounds.
/// \ingroup qcx-integrals
qcx::Result<PlanCounts> CountDirectWork(const qcx::molecule::Molecule& molecule,
                                        const qcx::basisset::BasisSet& basisSet,
                                        AccuracyPreset accuracy);

/// Counts the density-fitted plan's work: the canonical orbital pairs, the
/// candidate 3-index auxiliary triples (orbital pair x auxiliary shell, kept
/// when the orbital Schwarz bound times the auxiliary self-bound clears the
/// preset's neighbour-list cutoff) and their work-unit histogram, plus the
/// dense (uv|P) store bytes when \p storeIntegralTensor is true.
/// \param molecule The molecule (atom geometry, Bohr).
/// \param orbitalBasis The orbital basis.
/// \param auxBasis The auxiliary basis.
/// \param accuracy The accuracy preset whose Schwarz cutoff screens the
/// candidate triples.
/// \param storeIntegralTensor True when the plan keeps the (uv|P) tensor in
/// the integral store; false charges no store bytes.
/// \returns The fitted-plan counts, or an Error.
/// \ingroup qcx-integrals
qcx::Result<PlanCounts> CountRiWork(const qcx::molecule::Molecule& molecule,
                                    const qcx::basisset::BasisSet& orbitalBasis,
                                    const qcx::basisset::BasisSet& auxBasis,
                                    AccuracyPreset accuracy,
                                    bool storeIntegralTensor);

/// Counts the QFMM plan's work: builds the octree and its interaction lists
/// at the preset's own separation angle (ThetaForPreset), counts the
/// near-field candidate quartets on the leaf-driven near-field domain with
/// the direct builder's cutoff and work unit, and records the far-field pair
/// count, the M2L term count at the preset's multipole order
/// (LMultForPreset) and the canonical pair count.
/// \param molecule The molecule (atom geometry, Bohr).
/// \param basisSet The orbital basis.
/// \param accuracy The accuracy preset resolving the separation angle, the
/// multipole order and the pair-extent cutoff.
/// \returns The QFMM counts, or an Error from the pair list, the pair store,
/// the octree or the interaction lists.
/// \ingroup qcx-integrals
qcx::Result<PlanCounts> CountQfmmWork(const qcx::molecule::Molecule& molecule,
                                      const qcx::basisset::BasisSet& basisSet,
                                      AccuracyPreset accuracy);

} // namespace qcx::integrals
