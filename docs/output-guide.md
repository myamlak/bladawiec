# Result reference


One `qcx run` produces two things: a one-page report written beside the input file, and one JSON
document. Nothing else is written unless the input asks for it — an input that names a trace, a
checkpoint, a density dump or a Molden file gets those as well.

| Destination | What arrives there |
|---|---|
| stdout | the JSON document |
| `<input>.out` | the report, beside the input file |
| stderr | diagnostics, one line per message, prefixed `qcx: ` |

The report's path is the input's own path with its extension replaced: `water.toml` produces
`water.out`, in the same directory. A path with no extension gains one rather than losing its name,
so `qcx run water` produces `water.out` as well.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | the run finished; the JSON is on stdout |
| 1 | a failed run, or an input the reader or the validator refused |
| 2 | a malformed command line |

An input the validator refuses is rejected before any computation starts: every problem it found is
printed on stderr as its own `qcx: ` line, then a closing line giving the count, and the run stops
with exit code 1. No report file is written for such a run.

A run that succeeds can still write to stderr, in two shapes. Before it starts, and when the input
asked for a cap, the hard memory cap prints one line stating the cap it applied and how it landed;
that line is not prefixed with `qcx: `, because it belongs to the cap mechanism rather than to the
run's diagnostics, and it is printed once per process. Separately, a run can warn without failing —
a builder the size ladder demoted (a route that cannot run is skipped for the next one), or a
`trace_file` that recorded no rows at all. A warning carries
the `qcx: warning: ` prefix and leaves the exit code alone.

Writing the report is the last thing a successful run does, and a report that cannot be written
does not turn that run into a failure: the JSON is already on stdout, the exit code stays 0, and
the reason the file is missing goes to stderr.

### The report

```
qcx run report
------------------------------------------------------------------
molecule      H2O        charge 0     multiplicity 1
basis         sto-3g     3 atoms      7 basis functions
method        rhf        accuracy kNormal
builder       direct / lean / cpu    (size ladder)

SCF
  converged          yes          8 iterations
  total energy       -74.9631 Hartree
  |E_n - E_(n-1)|    1.7e-10
  RMS density delta  4.0e-11

Mulliken charges
  O  -0.366     H  0.183     H  0.183

timings       total 3978 ms   (scf loop 2059 ms)
```

The header states what the file asked for. The formula is built from the atom rows in the order a
chemist reads — carbon, hydrogen, then the remaining elements alphabetically — so it does not
depend on the order the file wrote its rows in. The basis name, the method word and the accuracy
preset are the file's own request; the atom and basis-function counts are the run's. The builder
line is what the run resolved, spelled as its three axes, with the vocabulary that chose it in
parentheses: the `[builder]` axes, or the size ladder when the file named no builder at all.

The `SCF` section states the convergence verdict with the iteration count, the total energy in
Hartree to a tenth of a millihartree, and the two residuals the convergence gate actually compared,
in scientific notation. `|E_n - E_(n-1)|` is the energy change between the last two iterations and
`RMS density delta` the root-mean-square change in the density matrix. Those two rows appear only
when the run produced them; a result that no SCF loop filled states the verdict alone rather than a
zero nobody measured.

The Mulliken section holds one entry per atom, four entries to a line, each value to three
decimals. A partial charge is the nuclear charge less the atom's gross population, so the usual
reading is "how much charge sits on this atom": a negative number is an atom that gained electron
density. When the atom symbols and the run's internal atom order can both be resolved the section
is headed `Mulliken charges` and each entry carries its symbol; when they cannot, it is headed
`Mulliken populations` and each entry is labelled `#1`, `#2`, ... by its position, rather than
pairing a symbol with a number that may belong to a different atom.

The last line gives wall times in whole milliseconds: the whole run, and the SCF loop inside it.

A section the run did not compute is left out entirely rather than printed as zeros, so what the
report does not say is as informative as what it does. The report file is opened in binary mode, so
its line endings are LF.

### The JSON document

The same result goes to stdout as one JSON document, indented two spaces, with its keys in
alphabetical order. It carries an integer `schema_version` (59 in this build); read that number
and ignore keys you do not use. The opening entries of one run's document, with the entries
between them left out:

```json
{
  "build": {
    "isa_selected": "avx2",
    "isa_tiers_carried": ["baseline", "avx2"]
  },
  "builder_axes": {
    "execution_backend": "cpu",
    "integral_family": "direct",
    "requested_by": "ladder",
    "storage_tier": "lean"
  },
  "converged": true,
  "method": "rhf",
  "molecule_units": "angstrom",
  "schema_version": 59,
  ...
```

The document has two ways of saying "there is nothing here", and they mean different things.

Some keys are **always present** and carry `null` when the run did not compute them: the SCF keys
`energy_delta_hartree`, `rms_density_delta`, `num_removed_overlap_directions` and `spin_squared`, and
`populations` and `moments` on a run that produced no population block at all. A `null` there is
the record stating that the quantity was not measured — never a fabricated zero.

Other keys are **absent** entirely when the run had nothing to say about them: `functional` and
`xc_grid` on a Hartree-Fock run, `dispersion` when the input wrote no `[dispersion]` block, every
analysis block under `[properties]` that was not asked for, `frequencies`, `vpt2` and `thermochemistry`
when their input tables were not written, the `symmetry` blocks when the labeling
stage did not run, and `term_counters`, `certified_bound` and `qfmm_model` outside the runs that
fill them. Absent `functional` and `xc_grid` mean no density functional was named and no grid was
built; an absent `dispersion` block means no correction was evaluated (not that one evaluated to
zero); an absent `symmetry` block means the labeling stage did not run. Read absence as the
statement, not as a missing value.

| Group | Keys |
|---|---|
| identity | `schema_version`, `build`, `molecule_units`, `method`, `functional`, `xc_grid`, `dispersion` |
| builder | `builder_axes`, `resources_resolved` |
| SCF | `converged`, `iterations`, `total_energy_hartree`, `electronic_energy_hartree`, `energy_delta_hartree`, `rms_density_delta`, `spin_squared`, `num_removed_overlap_directions` |
| symmetry | `symmetry`, `symmetry_beta`, `symmetry_blocking` |
| properties | `populations`, `moments`, `charges`, `esp`, `eddb`, `fukui`, `nalewajski`, `nocv`, `density_at_nuclei`, `qtaim`, `molden`, `xc_gradient` |
| gradient | `total_gradient` |
| vibrations | `frequencies`, `vpt2`, `thermochemistry` |
| integrity | `term_counters`, `certified_bound`, `qfmm_model` |
| timings | `timings_ms` |

`molecule_units` is always present and names the unit the geometry was read in. `build` is always
present and names the image's ISA identity: the tiers it carries and the one it selected on the
host (`isa_selected`), so a record says which instruction-set variant produced its numbers. `method`
is always present and names the run's own physics — the same six method words `[method] type` accepts.
`timings_ms` has two members, `total` and `scf_loop`, in milliseconds.

`builder_axes` is always present and holds the builder the run resolved as its three axes, plus
`requested_by` — the vocabulary the input used, which is what tells the `[builder]` axes
apart from the size ladder. A file written with the single-word `[method] fock_builder` shorthand also
carries `legacy_spelling` and `deprecated_key` there. The resolution's own reasoning lives under `resources_resolved.selection`, beside
the caps that were applied (`memory_cap_gib`, `thread_cap`, `in_process_cap_applied`, and
`cap_note` when the in-process cap was not applied).

`total_energy_hartree` is the electronic energy plus the nuclear repulsion, plus the `dispersion`
correction when the run wrote a `[dispersion]` block. The electronic energy and the convergence
residuals never include it: the SCF loop is dispersion-free, so a correction never changes what the
gate compared. The `dispersion` block records the resolved parameter set the run consumed (form,
parameter source, the source's name and the form's own values) and its own
`energy_hartree` — the number added to the total once.

The SCF keys qualify each other. `converged` is a bare boolean and does not say what it stood on,
so `energy_delta_hartree` and `rms_density_delta` carry the residuals the gate actually compared:
on a converged run both are below the tolerances the input set. `num_removed_overlap_directions`
counts the overlap directions dropped as linearly dependent. Zero is the well-conditioned case; a
nonzero value is not a smaller calculation, since the run happened in the reduced orthonormal space
and was mapped back.

`total_gradient` is present exactly when the input asked for the total analytic gradient
(`[properties] total_gradient`) and the run converged; it is admitted on all six SCF methods — the
closed-shell methods (`rhf`, `rks`) take the closed-shell assembly and the open-shell methods
(`uhf`, `uks`, `rohf`, `roks`) take the spin assembly — and a run that did not ask carries no block rather
than a zero-filled one. Its `terms` are the contributions the assembly summed — one-electron,
nuclear repulsion, Coulomb, exchange, the exchange-correlation term on a Kohn-Sham run, the dispersion
term when a `[dispersion]` block was written, and the orbital term — and `gradient` is their sum
in the documented order. The orbital term is `terms.energy_weighted`, the energy-weighted
density `-Tr(W dS/dR)` with `W = 1/2 D F D` at the reference's own Fock: it is the orbital
response at a stationary point. A spin reference's block also names the reference it
differentiated: `reference_kind` (`"unrestricted"` or `"restricted_open_shell"`),
`spin_squared` and `num_occupied_beta`; those three keys are absent on a closed-shell block.
A `d4` dispersion
term names its derivative tier as
`dispersion_tier = "charge_relaxed"`; a `d3` term has one derivative and names none. The block is
refused by name when the SCF did not converge, when the reference is not stationary
(`stationarity_residual`, the `max|2 F_ai|` the assembly read), or when the derivative walks'
energies do not reproduce the reference's electronic energy (`energy_residual_hartree`). The full
key table, with the term names and units, is `docs/qcx-run-schema.md` §3.4.

`frequencies` is present exactly when the input wrote `[frequencies]`; it
carries the signed harmonic frequencies in cm⁻¹, the per-mode imaginary flags,
the harmonic zero-point energy in Hartree and the linear-geometry flag.
`vpt2` is present exactly when the input wrote `[vpt2]`; it carries the
VPT2/GVPT2 mode, force-constant step and Hessian counts, cubic and
semi-diagonal quartic force constants, anharmonicity matrix, deperturbed and
variational bands, zero-point energies, the four resonance thresholds and the
detected resonances.
`thermochemistry` is present exactly when the input wrote `[thermochemistry]`;
it records the resolved temperature, pressure in Pa, symmetry number,
quasi-RRHO controls, the total energy it was supplied, both harmonic and used
zero-point energies, and H, U, G, S, Cv, Cp and the entropy components. A
`[thermochemistry]` table implies the harmonic analysis but does not emit the
`frequencies` block unless `[frequencies]` was also written; with a `[vpt2]`
table present the used zero-point energy and H, U and G include the deperturbed
anharmonic zero-point energy. The full key table and units are
`docs/qcx-run-schema.md` §2.5 and §3.4.

This page is linked from the project README.
