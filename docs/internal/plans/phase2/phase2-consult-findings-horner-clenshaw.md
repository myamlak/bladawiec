Source: the T2 consult answered 2026-09-29 on workstream **P15**, *the Horner-versus-Clenshaw
inversion between builds* (package `T2/Q-202.md`), and the provenance check run on the same day.

## The claim that was put to the reviewer — and why it was wrong

The package said that across our measurements the ranking of Clenshaw and Horner on one fit
*inverts between builds*, the sign of the difference changing rather than the magnitude.

**The repository does not say that.** Checked against the record on 2026-09-29:

- The record that matches the claim's content is two probe campaigns of **one binary**,
  `sha256 6d3bbf9c4a15ccab`, with `contracts=no` on all four backends. The same binary, not two
  builds.
- What moved sign between those campaigns is the scheme difference at the **narrow** partition:
  +0.1% in campaign A and −0.7% in campaign B — against a documented per-row spread of 4.8–7.4
  points. The "inversion" is **inside the instrument's own spread**.
- It is a **run-to-run** flip, recorded per seed: the sign changes at seed 48 within campaign A
  alone, and three times across campaign B's six runs.

So the claim given to the reviewer was a noise flip promoted to a builds story, and the reviewer
was asked to explain a phenomenon the record does not contain. The lesson is the same one the lane
reports keep teaching, applied to my own words: **a claim handed to a reviewer is a claim about
this repository, and it has to be checked against the repository before it is sent.**

## What the reviewer said, and the part of it that survives

Its mechanism hypothesis was that a ranking inversion is most likely an artefact of the compiler's
floating-point contraction decision rather than a property of the schemes — with a fused
multiply-add, Horner's chain fuses where Clenshaw's recurrence does not fuse as cleanly. **For the
two-campaign record that hypothesis is refuted**: both sides ran the same binary with contraction
off. The reviewer was answering the question it was given, and the question was defective.

**One thread does survive, and it is the reviewer's mechanism.** At the **shipped** partition a
sign inversion *does* track a real build difference: Horner was faster in all four
`avx2 contracts=yes` runs of 2026-09-27, and split Clenshaw was faster in all five `contracts=no`
records. That is a contraction effect and it is the shape the reviewer predicted. It is not yet a
result, because the two sides differ in more than contraction — a simultaneous source revision, and
a probe statistic fix that is itself documented as moving a ranking 6.3 points in favour of the
non-anchor row.

**The library's own header already states the honest position**: `include/boys/accuracy.hpp` calls
the two schemes a tie at the narrow partition and a 20–22% separation at the shipped one. Whatever
is claimed later must be consistent with that sentence.

## Conclusions we act on

1. **P15 does not proceed as a study, and does not proceed on the claim as stated.** The premise was
   a misreading; there is nothing to write up until the shipped-partition effect is measured cleanly.
2. **The one experiment worth running** holds the source revision and the probe statistic fixed and
   varies only the contraction decision, measuring the instruction mix beside the time. That is
   exactly the experiment the reviewer named, and it is now aimed at the partition where an effect
   actually appears rather than at the one where the noise was.
3. **It belongs on CI.** GitHub CI machines are available, they are quiet, they give two
   architectures and two compilers in one run, and a timing taken on a machine that is also
   compiling is not a result. `ci.yml` fires only on `main` or a pull request targeting it, so the
   work goes to the open pull request — a private branch triggers nothing.
4. **The claim's provenance is now closed, as a negative.** Searched `benchmarks/`, `docs/`,
   `.claude/lane-status/`, `tests/data/` and `.probe-logs/` for `BOYS_MULADD_SEPARATE`,
   `-ffp-contract`, "separate", "two-rounding" and the four row names: no file under those paths
   records a timed Horner-versus-Clenshaw comparison taken in a build naming that option, and the
   two `tests/data` CSVs have no time column at all.
5. **A standing rule, earned here.** Before a finding goes into a consult package, a plan row or a
   study plan, its provenance is checked the way a lane's report is checked: which file, which
   revision, which machine, which flags. A number with no provenance is not a small result, it is
   not a result.
