# Stage 19 L1 closing record — build/route evidence and the timing-protocol residue

Recorded 2026-10-19 on branch `myamlak/phase2-pr3` (PR #4) by lane L1 of the Stage 19
remainder. This file is the tracked authority the Stage 19 plan calls for: it carries the
build and route evidence, and the six timing-protocol items whose own records were retired
from the tree with the Phase 1 corpus. It answers
`docs/phase2/phase2-stage19-close-remainder-plan.md` and the Stage 19 entry of
`docs/phase2/carried-forward-from-post-phase-1.md`.

Two vocabularies used throughout. A **screened-in quartet** is one shell quartet `(ij|kl)`
that survives Schwarz screening in a Fock build; the builders count them per call as
`nq64` (the fp64 lane) and `nq32` (the certified fp32 lane). A **clean-machine slot** is a
fired timing block on an idle machine under the amended protocol — the only evidence that
carries a timing claim.

## 1. The machine-state record set

AMENDMENT 8 (2026-09-18) requires five machine-state quantities at the start and at the end
of every paired block. The set is frozen in code, not by convention: in
`tools/bench/fire-window/q087_protocol.py`, `MACHINE_STATE_KEYS` and `MACHINE_STATE_FROZEN`
are asserted equal at import, so the check cannot be made to pass by deleting a probe. The
five are:

| quantity | what it records |
| --- | --- |
| `timestamps` | wall clock, monotonic clock, block id and cell id |
| `cpu_frequency` | the per-logical-core effective frequency, with the amendment's one allowed fallback (the package frequency) |
| `thermal_throttling` | the processor thermal status |
| `process_control` | affinity mask and priority class |
| `competing_load` | the CPU-motion census over the sampling window |

Three state words follow from the coordinator ruling of 2026-09-18, which is recorded beside
the clause. A quantity **absent** from the record is a hard miss and the block is
UNCHECKABLE. A quantity **probed and unreadable for a stated reason** is a declared blind
spot: the block stays checkable-with-declared-blind-spot, the blind spot is printed in the
cell's own output, and a record cannot be improved by deleting its probe.

On this host the readings that are stable across runs are: `cpu_frequency` falls back to
the package frequency (2592 MHz); `process_control` reads affinity mask `0xfff` and
priority class `0x20`; `thermal_throttling` is a declared blind spot — the Windows
`MSAcpi_ThermalZoneTemperature` class is present and the query fails **Access denied**, a
privilege limit rather than a hardware one. The walkthrough output below is the instrument's
own statement of the set for the revision it ran on.

The verbatim `--walkthrough` output, with its command and exit code, is in section 5.

## 2. The quartet denominator and the 4 µs/quartet conversion

The ruled bars are stated in two forms: "400 s per Fock call at 586 BF, equivalently 4 us
per screened quartet", with the reviewer's band (1.5–4 µs/quartet, 180–400 s/call) carried
as an estimate that stays an estimate until an instrument pins it
(`tools/bench/fire-window/run_lean_gate.py`, the calibrated-bars block).

The denominator is the builder's own screened-in count, not a modelled shell-quartet total.
At the 586-BF anchor (c24h50/def2-SVP, lean auto builder, one thread) the MP-1 fire measured
`nq64 = 122,319,961` per call, **identical on the 1-thread and 6-thread legs**
(`.claude/lane-status/archive/mp1-lean-gate-verdict.md`). The same record carries a
built-in arithmetic cross-check: the driver's stats row defines
`xvol = (nq64 + nq32) × exchangeOccupied`, and on the fp64-only lean path `nq32 = 0`, so
`xvol / nq64` must equal the occupied count. The four AVX2 reps record
`nq64 = 122,319,961` and `xvol = 11,865,036,217`; the ratio is exactly **97**, the RHF
occupied count of C24H50 ((24×6 + 50)/2)
(`.claude/lane-status/archive/lean-cost-median-avx2-lane.md`). A denominator that disagreed
with its own row's exchange volume would fail that check.

Converting the ruling's two forms at the measured denominator:

- `400 s / 122,319,961 quartets = 3.27 µs/quartet`, not 4.00;
- `4.00 µs × 122,319,961 quartets = 489 s` per call, not 400 s.

The two forms are therefore not arithmetically interchangeable, and the instrument does not
assert that they are: `run_lean_gate.py` measures both and records the ratio as
`bars.calibration_ratio_us` so a reader sees the ruling's own two forms side by side.
Nothing gates on the conversion; the live bars are the two the ruling states.

The recorded cross-checks, each a real measurement on the machine of its day:

| source | reading | µs per screened quartet |
| --- | --- | --- |
| MP-1, 1 thread | per-call wall ~810–944 s at `nq64` 122,319,961 | ~6.6 |
| MP-1, 6 threads | 225.6 s at the same `nq64` | 1.85 |
| MP-2 Step-0 call 1 | 985.6 s whole call; prep 4.21, kernel 2.94, contraction 0.45 µs | 8.06 (sum of the spans) |

The denominator itself is independently corroborated: the screened count is 6.5% of the
1.88e9 shell quartets (`.claude/lane-status/archive/lean-cost-anomaly-lane.md`), which is
the range a Schwarz-screened direct build at this size produces, and the four AVX2 reps are
bit-identical in work (same `nq64`, same `xvol`).

**The rule for the negative headline.** None of the numbers above is a clean-machine slot.
If a negative headline is ever published — the lean gate's verdicts, or any between-builder
timing claim — it is backed by a fired clean-window block under the amended protocol. A
numeric cross-check of the kind in this section can refute a wrong conversion; it cannot
substitute for that slot, and it must not be cited as if it did.

## 3. The machinery-family column

The Q-055 seam gives every current row family a `total_wall_ms` column: one steady-clock
span around the whole `BuildFock` call on the calling thread, not the per-builder stats
field (the driver's own row-family comment in `driver/src/run_driver.cpp` states both the
column and why it is measured at the seam). The launcher's commentary had not caught up:
it still described the machinery family as the row family with **no** `total_wall_ms`, and
its second read path (wall-column deltas) as "the machinery row family, and any binary
predating the column".

Both statements are corrected in `tools/bench/fire-window/run_ladder_sweep.py`, in the
per-call-wall comment of `_ParseCallRecord`, the `_STATS_COLUMNS` comment and the
`_ParseStatsFile` docstring. The delta path is now stated as what it is: the fallback for a
binary predating the column, and nothing else. No behaviour changed — the parser was
already presence-driven and already preferred `total_wall_ms`; only the telling disagreed
with the tree.

## 4. The unfired T0svp pass — disposition

T0svp is a **side tier**, never a ladder rung, and that is a manifest fact rather than a
scheduling accident: `tools/bench/p10_tiers.json` `tiers_side.T0svp` reads
`"cls": "side"`, `"in_fit": false`, `"ladder_rung": false`, `"min_reps": 3`, on the
c8h18/def2-SVP fixture (26 atoms, 202 contracted functions), with the note that it is the
RI-J family's smallest runnable tier — "a SIDE tier - never a ladder rung, no gate, no fit,
no interpolation; the timing grid stages it at one thread".

The ladder launcher has no T0svp tier at all (its ladder is T0–T5); the ri_jk label at
T0svp is recorded instead, as a cost-floor datum rather than a verdict
(`run_ladder_sweep.py`, `T0SVP_RI_JK_COST_FLOOR`). The timing grid is where the side tier
is staged, and the measured protocol there is the amended one (`q087_protocol.py`).

**Disposition.** The T0svp pass stays UNFIRED. No number is claimed from it, and its empty
cells are not passes. Any firing books the clean-machine queue — the same queue the
profiler-candidate acceptance rides — and replaces every forecast in this area with a
measurement.

## 5. The dry-run walkthrough

The amendment requires a dry-run walkthrough of the whole protocol on a non-scored case
before any confirmatory block. The entry point is
`tools/bench/fire-window/run_timing_blocks.py --walkthrough --mode grid --tier T0svp`
(launches nothing, writes nothing; the times are placeholders and are printed as such, while
the machine-state probes are real readings).

Run once on 2026-10-24 from the repository root (`C:\Users\myaml\dev\bladawiec`) with
CPython 3.14.7 on branch `myamlak/phase2-stage19`, in PowerShell:

```
python tools/bench/fire-window/run_timing_blocks.py --walkthrough --mode grid --tier T0svp
```

Exit code: `0`.

Verbatim output (the first line inside the block is the empty line the tool prints before
the record):

```

AMENDMENT 8 dry-run walkthrough - the complete cell record this protocol produces:
cell T0svp--lean--kLoose: lean--kNormal (R) vs lean--kLoose (V)
  case: {'tier': 'T0svp', 'bf': 202, 'threads': 1, 'cap_gib': 16.0, 'scored': False, 'times': 'PLACEHOLDER values - no call was launched; the machine-state probes are real readings'}
  randomization: seed 20260912, bits {'lean--kLoose': [0, 1, 0]}
  raw times R: [1.0, 1.0, 1.0]  V: [1.01, 1.02, 1.03]
  pair ratios: [1.01, 1.02, 1.03]
  pair log ratios: [0.009950330853168092, 0.01980262729617973, 0.02955880224154443]
  median ratio: 1.02
  observed span, n = 3: 1.01 .. 1.03
  sd_paired: 0.009804274960056243 (observed paired SD, n = 3, not a variance component estimate.)
  machine-state complete: True (checkable-with-declared-blind-spot)
  BLIND SPOT (NOT COVERED): thermal_throttling - package_temperature_c: MSAcpi_ThermalZoneTemperature is PRESENT in root/WMI but the query did not answer: Get-CimInstance : Access denied (elevated=False); prochot_flag: no MSR surface is read for PROCHOT on this host; windows_processor_thermal_status: the Windows processor thermal status needs the performance-counter subsystem, which is unreachable on this host
  ^ this cell is CHECKABLE WITH A DECLARED BLIND SPOT: the quantities above were probed and could not be read, so their coverage is asserted by nothing.
  LABEL: DIRECTION CONSISTENT, n = 3
  This is not a 95 percent confidence interval; n = 3.
  fields populated: 16 of 16 (cell_id, reference_builder, variant_builder, case_params, randomization_sequence, raw_times_r, raw_times_v, pair_ratios, pair_log_ratios, median_ratio, observed_span_n3, sd_paired, machine_state_complete, machine_state_coverage, blind_spots, label)
  machine state start: declared blind spot thermal_throttling
  machine state end: declared blind spot thermal_throttling
AMENDMENT 8 dry-run walkthrough COMPLETE - nothing was launched, nothing was written; a live pass follows exactly this path with measured times.
```

The reading of that output is fixed here so a later reader does not have to re-derive it.
A complete walkthrough populates all 16 print fields, reports the observed span at n = 3,
labels `s_d` as the observed paired SD and not a variance component, and prints the
coverage word — `checkable-with-declared-blind-spot` on this host, with the thermal blind
spot named and its privilege reason attached. A `--dry-run` refusal on a stale executable is
the gate state, not a failure: the walkthrough proves the record shape and the machine
state, the dry-run proves the gate state, and neither stands in for the other.

## 6. Void-protocol data — disposition

The registry is `tools/bench/fire-window/voided_protocol_data.json`, tracked and small. It
implements AMENDMENT 8's exclusion: data collected under the retired tournament protocol is
excluded from confirmatory analysis and usable only as pilot material, labelled as such.

Three corrections and a disposition are recorded here.

1. **Authority repointed.** The registry's `authority.document` named
   `docs/phase1/p10-thresholds-pre-registered.md` section 3 and section 6, a document that
   was retired from the tree with the Phase 1 corpus. It now names this record, which
   restates what survives (sections 1–5) and says which revisions it was read at. The same
   retired path is corrected in `q087_protocol.py`'s `AMENDMENT` authority dict.
2. **Successor runner path corrected.** The registry's `successor.runner` named
   `.claude/tmp/run_timing_blocks.py`, a scratch path that no longer exists. The successor
   lives in the tree at `tools/bench/fire-window/run_timing_blocks.py`.
3. **Disposition object added.** It records: the registry's roots are absent in this
   checkout (`roots_present_here: false` — both entries are `tracked: false` and no copy is
   in the repository); the deletion condition on the first root ("may be deleted once the
   T0 interleaved grid has produced its own Amendment-2 numbers") is **not met**, because
   the T0svp pass has never fired and no such numbers exist; and any surviving copy stays
   outside this repository — it is not to be re-imported, and any consumer handed one passes
   it through `q087_protocol.RefuseConfirmatory` first.

The registry's consumer rule is unchanged and remains the operative one: a consumer or
index that admits a record under a listed root must call
`q087_protocol.RefuseConfirmatory(path)` first, and that call raises on every path the
registry lists.

## Build and route evidence

**OWED — PLACEHOLDER. No build or route run has been charged for this section yet.** Two
local runs are still owed:

1. **gcc-Release** (WSL): the `wsl-gcc-release` preset's build of the routine selection,
   the `footprint_test` run and its ctest summary.
2. **Clang rebuild**: the `wsl-clang` and `wsl-clang-release` preset builds and their
   ctest summaries.

**Slot condition:** a build slot on this host — not a quiet timing slot. It is blocked
while the 12-core re-certification holds the machine. Neither run is a code defect unless
it fails; if the gcc Release footprint case fails locally, this section reopens as a code
lane.

**CUDA state:** no CUDA tree exists in this checkout and there is no CI lane; the rebuild
is the owner's act, and `tools/check_binary_freshness.py` stays a reporter until the drift
reaches zero.
