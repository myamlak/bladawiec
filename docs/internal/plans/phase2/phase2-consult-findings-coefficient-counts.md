Source: the Q-190 gap table from the consult record answered 2026-09-24; gap 2 of that ranking, moved here verbatim on 2026-09-24.

Verified byte-for-byte against the sibling copy in `docs/consult-findings/consult-findings-by-phase.md` (table "The gaps that ARE cheap, ranked", content line 208). That directory was dissolved on 2026-09-24 and the copy survives only in a session transcript: `C:\Users\myaml\.claude\projects\C--Users-myaml-dev-bladawiec\c562d9a3-3951-49f1-ad17-f6d2ad98321a.jsonl`, JSONL line 59582. Repeat the check there.

| rank | gap | brackets | marginal work |
| --- | --- | --- | --- |
| **2** | **the coefficient-count trade-off between rational minimax and Chebyshev for the Boys function at a matched target**, and how narrowing intervals changes it | Vikhamar-Sandberg & Repisky 2026, `10.1063/5.0316073`; **and nothing on the other side** — the answer returned `CANNOT DETERMINE` for the bracketing and named the searches it ran | coefficients and evaluation infrastructure already exist; the unknown is **a table of coefficient counts** |

**Gap 2 is already half-closed and should be closed deliberately.** The library work this week
measured exactly this — rational at **12 stored against Chebyshev's 19** for region B, and **19 → 7**
from width 17.09 to 1/7 — but as an *engineering decision*, not as a reported result. **It is a
fortnight of work already done, needing only to be written as the table the field does not have.**

## The Q-201 consult, answered 2026-09-29 — and what it changed

The question put to the reviewer was whether a published table of this kind exists, and whether
what we hold is a contribution or a datum. Its answer is that **on the evidence as it stands this is
a paragraph and not a full study**, and that the work item is a measurement we have not taken. That
corrects the row above: "needing only to be written as the table the field does not have" is too
generous. The table is not the missing piece — the *crossover curve* is.

- a scaling law that predicts the coefficient ratio from interval width and target accuracy;
- a reason *why* the crossover sits where it does, tied to the approximation theory (a branch point
  near the origin, or the asymptotics of rational versus polynomial best approximation);
- a decision rule a practitioner can apply without re-measuring.

**The deciding measurement** is a curve rather than a point: the Chebyshev and the rational stored
counts as functions of interval width at a *fixed* target, over a range wide enough to show the
crossover. The claim survives only if the rational advantage is smooth and monotonic in width and
still holds after a factor-of-two change of width. A number that appears at one width is a datum;
a curve with a trend is a decision rule. The generator already produces both counts for any width it
is asked for, so this is a parameter sweep and not new mathematics.

**What a comparison would have to contain that we have not described** — the list is worth
keeping even if nothing further is written up, because three of the five are things a reader would
find first:

1. a target accuracy justified by a downstream use, not an arbitrary epsilon;
2. a fairness argument for the comparison: the Chebyshev fit stores one real per coefficient and the
   rational fit stores two, so "stored coefficients" counts different things on the two sides;
3. an argument that stored coefficients is the right cost measure at all — Clenshaw costs two
   additions and a multiplication per step, a rational evaluation costs a denominator recurrence and
   a **division**, and a division is not a multiplication on every architecture;
4. a sensitivity analysis over interval layout, because we chose the widths;
5. a statement of where the region boundaries are and how they were chosen — "region B" is not a
   canonical object, and the counts depend on where it starts and ends.

**A defect in our own package, worth not repeating.** The package asked the reviewer to find
whether the literature holds this comparison while **not telling it that this library already cites
the nearest neighbour** — Vikhamar-Sandberg & Repisky, `10.1063/5.0316073`, is in `CITATION.bib`,
and the tree reads its eqs. 18–23 for the downward recursion's error amplification, its Eqs. 25/13
for the published boundary formula, and its eq. 26 series as the reference the boundary tests
validate against. The reviewer found the paper independently and reported it as the closest
neighbour, which is right — but it spent its search rediscovering something we knew, and it could
not be asked the question that actually matters: **does that paper report stored coefficient counts
for its own rational fits, and does it compare families at a matched target?** If it reports counts
for one family and compares none, our comparison is new; if it reports both, ours is a confirmation.
That is now the open question, and it is a citation-verification task rather than a modelling one.

**Rule for every consult package from here:** state what the asker already knows — the references
already cited, the measurements already taken, the decisions already made — or the answer will
spend its effort on the part that was never in doubt.

## The citation, verified 2026-09-29 — the comparison is genuinely absent

The open question above is now answered, from the article itself rather than from a search result.

**One work, not two.** *Efficient Boys function evaluation using minimax approximation*,
R. Vikhamar-Sandberg and M. Repisky — arXiv:2512.10059 [math.NA], 10 December 2025, and
J. Chem. Phys. **164**, 154111 (2026), DOI `10.1063/5.0316073`. Same title, same two authors, the DOI
resolving to the same work. The reviewer's description of it was accurate.

**What it contains, on the question that matters:**

- It reports coefficients for **one family and compares no families**. Chebyshev appears twice in the
  whole article, both times incidentally. **It states no coefficient counts anywhere** — Appendix D
  publishes 34 tables of coefficient *values*, and a count is only derivable by counting rows.
- It partitions into **three** regions, A = [0, x0), B = [x0, x1), C = [x1, inf), with a 5e-14 target
  and orders F0…F32 — all confirmed verbatim.
- **Its region-B fit stores 12 coefficients** (6 numerator and 6 non-monic denominator rows in its
  Table I). This library stores `kRegionBFitRatStored = 12` against `kRegionBFitChebStored = 19` at
  the same target. **So the rational count is independently corroborated** by a published fit, and
  the pairing that nobody has published is exactly ours.
- **Forward citations: zero.** OpenAlex reports none, and Semantic Scholar does not index the DOI.
- **The boundaries, corrected 2026-09-29 (a later derivation refuted the sentence that stood here).**
  `kX0 = 11.899848152108484` **is** the published per-kmax formula at kmax = 32 — exactly
  `(prod_{n=0..31}(n + 1/2))^(1/32)`, the point where region B's upward recursion has gain exactly 1
  from F_0 to the top order — and that is citation, not coincidence. **`kX1` is not that formula**: no
  integer kmax yields 28.989, and its real law is that region C's body is `0.5*sqrt(pi/x)` with no
  `exp(-x)/2` term, so its error is exactly `E_n(x) = 0.5*x^-(n+1/2)*Gamma(n+1/2, x)` and **X1 is the
  root of `E_32(x) = A`** — verified: `E_32(28.989337738820740) = 5.0000000000000113e-14`. So the
  library agrees with the paper on **one** boundary and derives the other from the same principle the
  paper's target implies. Both statements are worth keeping distinct, because the second is our own
  derivation and the first is the paper's.
  **And the stored X1 sits 1.86e-15 *below* its root** — the wrong rounding direction for a certified
  boundary, since a boundary must round away from the region it certifies or a sliver above it exceeds
  the target. `next_double_above()` already exists in the tree for exactly this. Regeneration-coupled.

**One correction to our own framing, worth carrying.** The per-order fits are in **region A**, in the
paper and in this library alike; region B carries a single F0 seed with the upward recursion. A
region-A comparison against this paper must therefore also state that the paper's region A is **one
interval per order** while this library's is **piecewise** — otherwise the counts compare two
different objects.

**What this makes P18.** The comparison is not in the literature, so the contribution is the
comparison rather than the fit. But the counts alone remain a datum. What turns them into a result is
the **crossover**: the rational family wins at a wide interval, and a narrow enough Chebyshev
partition beats it on stored count — 19 at width 17.09, 12 for the rational pair, 7 at width 1/7. A
crossover that moves with the width, measured as a curve, is a decision rule for anyone choosing a
partition. That is the measurement, and it is a generator sweep.

**Unverified, and stated as such.** The LIBRETA paper exists (J. Zhang, *J. Chem. Theory Comput.*
**14**(2), 572–587, 2018, DOI `10.1021/acs.jctc.7b00788`) but its Supporting Information, where its
Boys treatment lives, was unreachable — ACS returned 403 and would have needed an account. Its
abstract holds no Chebyshev, no rational approximation for the Boys function and no counts by family.
MathSciNet was not reachable, and Shavitt, McMurchie–Davidson and Obara–Saika were not read directly.
Those remain "not found", not "does not exist".
