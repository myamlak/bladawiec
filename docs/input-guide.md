# Input file reference


One run is described by one TOML file. A complete, working example — save it as `water.toml` and
run it with `qcx run water.toml`:

```toml
[molecule]
charge = 0
multiplicity = 1
atoms = [
    ["O", 0.0,  0.0000, 0.0000],
    ["H", 0.0,  0.7570, 0.5870],
    ["H", 0.0, -0.7570, 0.5870],
]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kNormal"

[scf]
max_iterations = 100
energy_tolerance = 1e-8
density_tolerance = 1e-6
use_diis = true
```

The run writes a one-page report to `water.out` and one JSON document to stdout; the result
reference describes both.

### How the file is read

Only the `[molecule]`, `[basis]` and `[method]` tables are required, and inside them only `atoms`,
`orbital`, `type` and `accuracy`. Every other table, and every other key, is optional: an omitted
key keeps the default listed below.

Values are **type-strict**. A key written with the wrong type — `max_iterations = "100"` — is an
error rather than a value the reader coerces. A key the schema does not name is ignored, and so is
a whole table it does not name, so a file may carry notes and settings for other tools. The RI disk
force is an exception to that tolerance: written outside `[diagnostics]`, it is refused by name
rather than ignored (see `[diagnostics]` below).

The parsed file is then validated before any computation starts. Every problem found is printed on
stderr, one `qcx: ` line per problem, followed by a line giving the count; the run is aborted with
exit code 1, and no partial result and no report file are produced.

### `[molecule]` — required

| Key | Type | Default | Meaning |
|---|---|---|---|
| `charge` | integer | `0` | total electric charge |
| `multiplicity` | integer | `1` | spin multiplicity 2S+1; at least 1 |
| `units` | string | `"angstrom"` | the unit the coordinates are written in: `"angstrom"` or `"bohr"` |
| `atoms` | array | — | required; a non-empty array of `[symbol, x, y, z]` rows |

Each `atoms` row is the IUPAC element symbol followed by three numbers, for example
`["O", 0.0, 0.0, 0.0]`. Coordinates are converted to Bohr as the file is read; an absent `units`
key means Angstrom. An unknown word
is refused by name rather than read as Angstrom. The unit that was read is echoed back in the
result as `molecule_units`, so a record says how its own geometry was interpreted.

The validator checks that every symbol is a known element, that the charge does not exceed the sum
of the atomic numbers, that at least one electron is left, and that the multiplicity and the
electron count have opposite parity.

### `[basis]` — required

| Key | Type | Default | Meaning |
|---|---|---|---|
| `orbital` | string | — | required; the orbital basis set, by bundle name |
| `aux` | string | — | auxiliary basis set, for a density-fitted builder |

Orbital basis sets: `sto-3g`, `sto-6g`, `3-21g`, `6-31g-star`, `6-31g-dstar`, `6-311g-dstar`,
`cc-pvdz`, `cc-pvtz`, `aug-cc-pvdz`, `aug-cc-pvtz`, `def2-svp`, `def2-tzvp`, `def2-tzvpd`,
`def2-tzvppd`, `def2-qzvp`, `pcseg-1`.

Auxiliary basis sets: `cc-pvdz-rifit`, `cc-pvtz-rifit`, `cc-pvtz-jkfit`, `aug-cc-pvdz-rifit`,
`aug-cc-pvtz-rifit`, `def2-tzvpd-rifit`, `def2-qzvppd-rifit`, `def2-universal-jfit`,
`def2-universal-jkfit`.

The `aux` name is read by the runs that can consume one — the density-fitted builders. A run that
resolves to the direct family writes no auxiliary fit and does not read the key. Nothing here
requires an aux: a builder that needs one and has none refuses by name, and when the size ladder
reaches that builder it resolves an auxiliary basis itself.

### `[method]` — required

| Key | Type | Default | Meaning |
|---|---|---|---|
| `type` | string | — | required; `rhf`, `uhf`, `rks`, `uks`, `rohf` or `roks` |
| `accuracy` | string | — | required; `kLoose`, `kNormal` or `kTight` |
| `functional` | string | — | the density functional's name, for `rks`, `uks` and `roks` |
| `screening_tolerance` | float | `1e-10` | finite and at least 0; `0.0` selects the dense path |
| `theta` | float | — | finite; the multipole-expansion separation threshold |
| `l_mult` | integer | — | `-1` for the accuracy preset's order, `0`–`8` for an explicit one |
| `max_leaf_size` | integer | — | at least 1 |
| `crossover_basis_function_count` | integer | — | at least 0 |
| `qfmm_near_field_certified_lane` | bool | `true` | the composed QFMM near field's certified lane; `false` runs it in double precision |
| `enforce_certified_bound` | bool | `false` | enforce the certified mixed-precision budget |
| `force_certified_lane` | bool | `false` | force the certified single-precision lane on |
| `ri_tensor_mode` | string | — | `auto` or `disk`; the disk rung of the RI-J ladder |
| `ri_chunk_bytes` | integer | — | at least 1; the disk rung's chunk-size override |
| `ri_orbit_expansion` | bool | `false` | the RI-J orbit-expansion opt-in |
| `eri_cache_store` | string | — | a non-empty path requests the disk-tier ERI store |

The five keys `theta`, `l_mult`, `max_leaf_size`, `crossover_basis_function_count` and
`qfmm_near_field_certified_lane` are the
composed fast-multipole builder's own tuning. They are consumed by the `qfmm` builder
(`[builder] integral_family = "qfmm"`) alone, and a run on any other family that writes one is
refused rather than run with the key dropped:
`theta` is an accuracy control, and a run that discarded it would compute at a screening the file
did not ask for. `qfmm_near_field_certified_lane = false` switches the near field, and the composed
builder's exchange half, from the certified single-precision lane to double precision; the run
record's `qfmm_model.certified_near_field_lane` states which one ran.

`enforce_certified_bound` and `force_certified_lane` are two different switches, not two spellings
of one. The first asks for the budget enforcement over the single-precision lane's routing; the
second asks for the lane itself. Both are off unless the file turns them on, and both are refused
by name on a route that cannot honour them.

An `ri_tensor_mode` value of `"forced_disk"` is refused by name; the force is spelled at
`[diagnostics] force_disk_ri`.

#### Kohn-Sham keys

`rks`, `uks` and `roks` are the Kohn-Sham methods: a Kohn-Sham run folds an
exchange-correlation potential into the Fock build. Such a run needs `functional`, and a run
without one is refused with the list of names this build ships.

Shipped functionals: `slater`, `vwn5`, `vwn3`, `pw92`, `svwn`, `spw92`, `becke88`, `pw91`, `pbe`,
`revpbe`, `rpbe`, `mpw91`, `pbesol`, `lyp`, `pbe_c`, `pw91_c`, `p86`, `b3lyp`, `pbe0`, `b3pw91`,
`mpw1pw91`, `bhandhlyp`, `b3p86`. The first seventeen are pure (non-hybrid) functionals; the last
six are hybrids, and carry a fraction of exact exchange.

`functional`, `screening_tolerance` and the whole `[grid]` block belong to this family. Writing any
of them on an `rhf`, `uhf` or `rohf` run is refused, never ignored: a `functional` on a Hartree-Fock
run means the author expected a density functional run, and running Hartree-Fock under that label is
the failure the refusal exists to prevent.

#### The restricted open-shell methods

`rohf` and `roks` run one spatial orbital set in which the lowest `(electrons - (multiplicity - 1))
/ 2` orbitals are doubly occupied and the next `multiplicity - 1` singly occupied. The unpaired
electrons are the method's own state, so `[molecule] multiplicity` may be anything the electron
count allows; a singlet `rohf` run is the `rhf` run and a singlet `roks` run is the `rks` run.
`roks` takes this family's keys (`functional`, `screening_tolerance`, the `[grid]` block) and reads
`properties.xc_gradient`, exactly as `uks` does; `rohf` refuses them as `rhf` does. The per-spin
refusals apply here for the per-spin reason: `guess restart`, `scf.checkpoint_file`,
the device builder families and the `ri_j_link` disk rungs are all
refused, and `[symmetry] full_group` must be written `false`, because the labeling stage does not
preserve the closed/open split the method is built from. `properties.nocv_fragments` is refused
because the restricted open-shell ETS-NOCV is not served: the restricted reference needs a
transition-state Fock built from the ROHF effective operators `F_c` and `F_o`, and a channel pairing
rule for a spectrum that is not `+-nu` paired, and neither exists. `properties.total_gradient` is
admitted on all six SCF methods: the reference is read as one orbital set with a closed and an open
shell, and the orbital term is the restricted open-shell Lagrangian `sum_s D_s F_s D_s`, so no
response is solved.

### `[builder]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `integral_family` | string | — | `direct`, `ri_j_link`, `ri_jk` or `qfmm` — where the integrals come from |
| `storage_tier` | string | — | `lean` or `in_memory` — where that family's working set lives |
| `execution_backend` | string | — | `cpu`, or `gpu` to run the direct family on the device |
| `coulomb_half` | string | — | the family whose half adapter supplies the Coulomb half |
| `exchange_half` | string | — | the family whose half adapter supplies the exchange half |

The three axes are one request: write at most one word per axis, and the result's
`builder_axes` block records the triple that ran. `[method] fock_builder` is also accepted
as a single-word shorthand for these axes (`direct`, `in_memory`, `lean`, `ri_j_link`,
`ri_jk`, `qfmm` or `gpu`); writing it together with any `[builder]` key is refused. Prefer
the `[builder]` axes; see `docs/qcx-run-schema.md` §8.1.

The two half keys refine the family axis per half, with the same four family
words. An unwritten half takes the family axis's family, or the size ladder's
pick when no family axis is written; a half-only request leaves the whole
selection to the ladder. The role is the key's: `exchange_half = "ri_jk"` asks
for the full-RI family's exchange half (a density-fitted K), while
`exchange_half = "ri_j_link"` asks for the RI-J link family's exchange half,
which is the exact nested direct kernel. A half whose provider cannot supply
what the other half needs — a Kohn-Sham energy seam with no separate J, a
per-spin method with no adapter, no auxiliary basis for a fitted half, the disk
rung, or the device backend — is refused by name. For example, a direct
Coulomb half against a density-fitted exchange half:

```toml
[builder]
coulomb_half = "direct"
exchange_half = "ri_jk"
```

The decision is recorded in the result's `fock_plan` block.

A few further axis words exist but cannot be asked for at these keys, and each is refused by name
rather than quietly resolved to something else. `storage_tier = "disk"` is refused with the key
that owns the disk rung, `[method] ri_tensor_mode`, as its remedy; `storage_tier = "blocked"` names
a rung that has no request surface at all; `execution_backend = "gpu_split"` names a candidate with
no builder to execute.

**When no builder key is written at all, a size ladder decides**, by the number of orbital basis
functions:

| Basis functions | Builder |
|---|---|
| up to 1000 | the direct family's lean member |
| over 1000, up to 2000 | `ri_j_link` |
| above 2000 | `qfmm` |

The ladder is the same for all six methods, with one exception: a Kohn-Sham run whose functional
is **non-hybrid** puts `ri_j_link` ahead of the lean member, because a non-hybrid functional needs
the Coulomb part and no exchange, so the density-fitted route is the cheap one there. A hybrid
functional keeps the shared order because it needs exchange as well. The upper cutoff is a chosen
value: where a fast-multipole build actually overtakes the others is not measured here, so the
number must not be read as a derived one.

The ladder demotes rather than refusing: a tier the run cannot wire is skipped for the tier below,
and the run says so on stderr. A builder key written explicitly is used as written and is never
demoted, so an explicit `ri_j_link` without a usable auxiliary basis keeps its own refusal.

### `[scf]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `max_iterations` | integer | `100` | at least 1 |
| `energy_tolerance` | float | `1e-8` | greater than 0 |
| `density_tolerance` | float | `1e-6` | greater than 0 |
| `use_diis` | bool | `true` | DIIS acceleration |
| `trace_file` | string | `""` | path; one line per Fock build in the main SCF loop is written to `<path>.stats` |
| `density_dump` | string | `""` | path; a binary dump of the iteration sequence, read by offline analysis |
| `checkpoint_file` | string | `""` | path; the last-iterate state, written so a later run can seed from it |
| `checkpoint_converged` | bool | `false` | write that checkpoint on the converged exit too |

An empty path means the write is not requested at all, and an omitted key is the same state. These
are write-only diagnostics: none of them changes a number the run computes.

The trace rows come from the wired builder's own per-call sink, and not every family this build can
wire has one: a run whose family has none records no rows, and such a run warns on stderr rather
than leaving an empty trace that reads like a measurement.

`checkpoint_file` is written when the run exits without converging — the iteration budget spent, so
that a later run can seed from the last iterate instead of starting over. Setting
`checkpoint_converged = true` widens it to the converged exit as well. Both the write and the
`[guess] type = "restart"` read that consumes it are restricted to `rhf`; a per-spin run (`uhf`,
`uks`, `rohf` or `roks`) that writes `checkpoint_file` is refused, because nothing on the
unrestricted side could read the file back. A `density_dump` on a per-spin run is ignored rather
than refused.

### `[guess]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `type` | string | `"core"` | `core`, `gwh`, `sad` or `restart` |
| `restart_path` | string | `""` | the checkpoint file to seed from; required when `type = "restart"` |

`core` and `gwh` are accepted by both a closed-shell and a per-spin run. `sad` builds per-element
atomic fragments, which only the per-spin path does, so it is refused on the closed-shell methods
(`rhf` and `rks`); the atomic-multiplicity table stops at Z = 19. `restart` seeds the restricted
solver, so it is refused on every per-spin method (`uhf`, `uks`, `rohf` and `roks`). An absent
`type` means `core`.

### `[resources]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `memory_cap_gib` | float | `16.0` | hard process-memory ceiling in GiB; finite and at least 0 |
| `thread_cap` | integer | `0` | OpenMP team ceiling; at least 0 |

`memory_cap_gib = 0` means no cap from the input, and `thread_cap = 0` means no ceiling, so every
hardware thread is available; `thread_cap = 1` restricts the run to one.

### `[symmetry]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `full_group` | bool | `true` | the full-group labeling stage; `false` disables it |

With `full_group = true` the run labels its orbitals and states the point group it found. With
`false` the stage does not run at all and the result carries no symmetry block. The `rohf` and
`roks` methods require `false`: the stage does not preserve the closed/open split those methods are
built from, so a `true` there is refused by name rather than run.

### `[grid]`

The exchange-correlation integration grid, read for a Kohn-Sham input. A Hartree-Fock run builds no
grid, and writing this block on one is refused.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `radial_points` | integer | `75` | radial points per atom; at least 1 |
| `angular_points` | integer | `302` | Lebedev size; one of the sizes this build carries |
| `alpha` | float | `0.5` | radial mapping scale, in Bohr; finite and greater than 0 |
| `radial_exponent` | integer | `2` | radial mapping exponent; at least 1 |
| `trim_weight` | float | `1e-15` | finite and at least 0; points whose weight is below it are dropped |
| `block_target` | integer | `1024` | points per spatial block; at least 1 |

The Lebedev sizes this build carries are 6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266,
302, 350 and 434. An unknown size is refused with that list. The Becke partitioning needs a
Bragg-Slater radius; the table covers Z = 1..46 and a heavier atom is refused by name
(`grid.becke-partition.bragg-slater-radius`).

### `[dispersion]`

A geometry-only London dispersion correction added to the total energy. It is method-independent:
both forms ship an `hf` parameter set, so unlike the `functional` key and the `[grid]` block it is
accepted on every method — an `rhf`, `uhf` or `rohf` run may carry it. A block with no keys is the
same as no block: no correction is evaluated and the result carries no `dispersion` block.

| Key | Type | Meaning |
|---|---|---|
| `form` | string | `"d3"` (zero damping) or `"d4"` (the default Becke-Johnson model: the two-body term plus the Axilrod-Teller-Muto three-body term); required when the block is written |
| `preset` | string | a published parameter set of the selected form |
| `s6`, `s8` | float | scale factors, shared by both forms |
| `rs6`, `alpha6`, `rs8`, `alpha8` | float | D3 damping parameters |
| `a1`, `a2` | float | D4 Becke-Johnson damping parameters |

The parameter source is exactly one of three:

- `preset` names a published set. The D3 table carries `b3lyp`, `pbe`, `pbe0`, `bp86`, `blyp`,
  `revpbe`, `pbesol`, `b97d`, `tpss`, `bpbe`, `bhandhlyp`, `b3pw91` and `hf`. The D4 table carries
  its own family names — a separate name space (for example `b3lyp`, `pbe`, `hf`, `wb97x`, and the
  double-hybrid and range-separated families); a name the selected form's table does not carry is
  refused, so a D3 name is not silently reused as a D4 one.
- the selected form's **complete** numeric set: `d3` takes all of `s6, s8, rs6, alpha6, rs8,
  alpha8`; `d4` takes all of `s6, s8, a1, a2`. A partial set is refused, naming every missing key.
- neither, in which case the set defaults to the run method's own family: the `functional` name on
  an `rks`/`uks`/`roks` run, `"hf"` on `rhf`/`uhf`/`rohf`.

Refused rather than silently reinterpreted: a `preset` and numeric keys together (two parameter
sources for one form); a key of the other form (`a1`/`a2` with `form = "d3"`, or `rs6`/`alpha6`/
`rs8`/`alpha8` with `form = "d4"`); `s9` and `alp`, which are the preset-carried three-body
settings rather than input keys (an explicit numeric `d4` set uses the default model's 1.0/16.0,
and the record states them); and a non-finite parameter.

The dispersion energy is a property of the geometry, not of the SCF. The run evaluates it once and
adds it to `total_energy_hartree`; the electronic energy, the convergence criteria and the
residuals are untouched. The result records the resolved set that was used — see the
`dispersion` block in `docs/qcx-run-schema.md` §3.4.

Two limits belong to the tables, not to the interface. D3 covers elements Z = 1..94 (a higher
element is refused by name); D4 covers Z = 1..85 and refuses radon and heavier elements by
name. D4 evaluates its electronegativity-equilibration charges at the
molecule's own total charge, so a charged molecule is evaluated at that charge rather than
refused; `form = "d3"` is charge-independent.

```toml
[dispersion]
form = "d3"
preset = "b3lyp"
```

### `[properties]`

Each key switches one post-SCF analysis on or off; all of them default to off. An analysis that was
not requested is **absent** from the result rather than present as a block of zeros.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `hirshfeld` | bool | `false` | Hirshfeld stockholder charges |
| `voronoi` | bool | `false` | Voronoi cell charges |
| `esp` | string | — | `"chelpg"` or `"mk"` — the electrostatic-potential charge fit |
| `eddb` | bool | `false` | the delocalized-bond analysis |
| `fukui` | bool | `false` | condensed Fukui indices |
| `nalewajski` | bool | `false` | Nalewajski-Mrozek bond orders |
| `density_at_nuclei` | bool | `false` | the density at every nucleus |
| `qtaim` | bool | `false` | Bader bond critical points |
| `molden` | string | `""` | path; the Molden file to write |
| `xc_gradient` | bool | `false` | the exchange-correlation part of the nuclear gradient |
| `total_gradient` | bool | `false` | the total analytic nuclear gradient at a converged reference |
| `total_hessian` | bool | `false` | the analytic nuclear Hessian at a converged reference |
| `static_polarizability` | bool | `false` | the static electric-dipole polarizability |
| `stability` | bool | `false` | the orbital-Hessian stability channels |
| `nocv_fragments` | array | — | atom-index arrays; the ETS-NOCV decomposition |

Several of these cost more than the SCF they follow, because they run SCFs of their own:
`fukui` runs the N+1 and N-1 species at the same geometry, basis and settings as the parent run;
`hirshfeld` builds the promolecular atomic fragments, and `nocv_fragments` runs the fragment SCFs
the decomposition needs. All of them are off by default so that a run stays cheap until one is
asked for.

`density_at_nuclei` reports rho at each nucleus in electrons per Bohr^3; `qtaim` reports the (3,-1)
bond critical points with their bond paths, in Bohr.

For `esp`, omit the key for no fit. An empty string is refused: it is a typo for one of the two
schemes, and treating it as "not requested" would make it indistinguishable in the result from the
omitted key. For `molden`, an empty string is the opposite — it means the file was not requested —
because a path cannot be mistyped into a different valid path.

`nocv_fragments` is an array of arrays of atom indices, each group non-empty and each index
non-negative. The indices count the `atoms` rows as written in the file, starting at 0. The groups
must be disjoint and must cover every atom exactly once. The decomposition runs on `rhf`, `uhf`,
`rks` and `uks`: a Kohn-Sham run decomposes with its own functional, and a per-spin run reports the
two spin channels. It is refused on the restricted open-shell pair (`rohf`, `roks`), whose
restricted reference needs a transition-state Fock built from the ROHF effective operators and a
channel pairing rule for a spectrum that is not `+-nu` paired, and neither exists.

`total_hessian`, `static_polarizability` and `stability` run on the closed-shell and unrestricted methods (`rhf`, `rks`, `uhf`, `uks`); they are refused on the restricted open-shell pair (`rohf`, `roks`). They serve the exact direct four-index route only: a run whose resolved `fock_builder` is fitted, multipole or device is refused by name before any assembly runs. `total_hessian` assembles the analytic nuclear Hessian (including any requested `[dispersion]` correction); `static_polarizability` solves the three static field responses; `stability` reports the supported singlet and triplet channels on `rhf`/`rks` and both `plus` and `minus` unrestricted channels on `uhf`/`uks`.

`xc_gradient` is a Kohn-Sham key and is **refused** on `rhf`, `uhf` and `rohf`, like the
`functional` key and the `[grid]` block: there is no functional on those methods to differentiate. It reports the derivative
of the exchange-correlation energy the run integrated, with respect to the nuclear positions, at the
density the run converged to and on the grid it integrated over. The density is held fixed, so the
density's own response to a displaced nucleus is **not** in it — neither are the one-electron,
Coulomb or exchange terms. It is the exchange-correlation contribution to the nuclear gradient and
never the whole of one. The result block carries three numbers per atom, in Hartree per Bohr, in the
molecule's canonical atom order — the order every per-atom block of the result uses, which is the
renumbering the molecule applies on construction and not necessarily the order the `atoms` rows were
written in.

Two analyses are limited by the element table this version carries: `hirshfeld` needs the atomic
fragments of the SAD guess, which stops at Z = 19, and `nalewajski` needs isolated-atom fragment
SCFs, which stop at Z = 19. Beyond those, the analysis refuses by name.

`fukui` runs on every method word. The N+1 and N-1 species follow the run's own method: on an
`rhf`, `uhf` or `rohf` parent they are Hartree-Fock species (unrestricted on the closed-shell and
unrestricted parents, restricted open-shell on `rohf`), and on an `rks`, `uks` or `roks` parent they
are Kohn-Sham species computed with the run's functional on its grid.

### `[frequencies]`

An empty table — it has no keys. Writing `[frequencies]` requests the harmonic
frequencies of the converged geometry from the analytic Cartesian Hessian and
emits the top-level `frequencies` block in the result. Imaginary modes are
reported as negative signed frequencies with `imaginary = true`; they are not
hidden or refused for the frequency-only request.

### `[thermochemistry]`

A present table requests RRHO thermochemistry at the converged geometry and
implies the same harmonic analysis without requiring `[frequencies]` to be
repeated. It emits the top-level `thermochemistry` block; the `frequencies`
block is emitted only when `[frequencies]` was also written.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `temperature` | number | `298.15` | temperature in K; finite and `> 0` |
| `pressure_bar` | number | `1.0` | standard-state pressure in bar; finite and `> 0`; converted once to Pa when the thermochemistry options are resolved |
| `quasi_rrho` | bool | `false` | Grimme quasi-RRHO interpolation of the vibrational entropy only; enthalpy, internal energy and heat capacities stay harmonic |
| `quasi_rrho_cutoff` | number | `100.0` | the frequency where the quasi-RRHO weight is one half, cm⁻¹; finite and `> 0`, validated even when `quasi_rrho` is false |
| `quasi_rrho_bav` | number | `1.0e-44` | the quasi-RRHO damping moment of inertia, kg m²; finite and `> 0`, validated even when `quasi_rrho` is false |

The rotational symmetry number is derived from the point-group detector's
proper rotations and recorded; there is no input key to override it.
Thermochemistry refuses a linear molecule and an imaginary mode by name, and
refuses unequal isotope masses among same-element atoms because the symmetry
detector matches elements by atomic number.

Both blocks are served on the closed-shell lanes `rhf` and `rks` with the
direct builder family only, on serial runs. Other methods, resolved builder
families and distributed runs are refused by name before any SCF work. The
harmonic frequencies and thermochemistry blocks carry the detail of their
refusals in `docs/qcx-run-schema.md` §2.5 and §3.4.

```toml
[frequencies]

[thermochemistry]
temperature = 298.15
pressure_bar = 1.0
quasi_rrho = false
```

### `[vpt2]`

A present table requests anharmonic VPT2/GVPT2 from the analytic Hessians at the
converged geometry and the `2M` normal-coordinate displaced geometries (plus the
central Hessian, `2M+1` in all). Presence implies the harmonic analysis; the
`frequencies` block is still emitted only when `[frequencies]` was also written.
Default mode is `dvpt2` (Martin-tested Fermi deperturbation, no polyad
diagonalisation); `gvpt2` enables the variational polyad treatment.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `mode` | string | `"dvpt2"` | `dvpt2` (deperturbed VPT2) or `gvpt2` (variational polyads) |
| `step` | number | `0.4` | force-constant normal-coordinate displacement; finite and `> 0` |
| `fermi_window` | number | `200.0` | Fermi resonance window, cm⁻¹; finite and `>= 0` |
| `fermi_martin_threshold` | number | `1.0` | Martin criterion threshold, cm⁻¹; finite and `>= 0` |
| `include_darling_dennison` | bool | `true` | include 1-1 and 2-2 Darling-Dennison couplings in GVPT2 |
| `darling_dennison_window` | number | `100.0` | Darling-Dennison harmonic window, cm⁻¹; finite and `>= 0` |
| `darling_dennison_threshold` | number | `10.0` | Darling-Dennison coupling threshold, cm⁻¹; finite and `>= 0` |

VPT2 is served on the closed-shell lanes `rhf` and `rks` with the direct
builder family only, on serial runs, and for at most five atoms. It requires a
stationary minimum: the full analytic central gradient norm must be at most
`1e-5` Hartree/Bohr, all vibrational frequencies positive and non-degenerate.
Those failures refuse by name (`driver.vibration.vpt2-not-minimum`,
`driver.vibration.degenerate-modes`, `driver.vibration.size-limit`, and the
displaced-point refusal `driver.vibration.force-constant-evaluation-failed`).
A `[vpt2]` table together with `[thermochemistry]` uses the deperturbed
anharmonic zero-point energy in H, U and G (S, Cv and Cp stay harmonic RRHO).
Anharmonic IR intensities, VCI and non-rigid/inversion treatments are not
served. The full key table is `docs/qcx-run-schema.md` §2.5 and §3.4.

```toml
[vpt2]
mode = "gvpt2"
step = 0.4
fermi_window = 200.0
fermi_martin_threshold = 1.0
include_darling_dennison = true
darling_dennison_window = 100.0
darling_dennison_threshold = 10.0
```

### `[memory_instrument]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `false` | per-term allocation attribution |
| `snapshot_interval_ms` | integer | `250` | the watchdog's row cadence in milliseconds; at least 1 |
| `trace_file` | string | `""` | path; each snapshot row is flushed to it as it is taken |

An empty `trace_file` runs the instrument without the watchdog trace: the statistics are collected
and nothing is written to disk.

### `[diagnostics]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `force_disk_ri` | bool | `false` | force the disk-backed route |

A force key makes a mechanism engage that a run would otherwise reach only by its own estimate, so
that a measurement can show the mechanism ran rather than being silently swapped for the default.
It is read where the disk store can be wired. On the `ri_j_link` family with `rhf` the force is
honoured: the disk-backed store is built directly and the result reports the disk mode with
`mode_record.forced_disk = true`. On `ri_j_link` with `uhf`, `uks`, `rohf`, `rks` or `roks` the run
is refused and the refusal names the key, because those legs have no disk route. On every other route the run keeps
its own route and records the reason the force was not taken, so a forced request is never dropped
in silence.

Those three outcomes are what the key does where it belongs. Written anywhere else — under
`[method]`, `[scf]`, `[grid]` or any other table, as a dotted `method.force_disk_ri = true`, or
beside no table at all — it never takes effect and is never ignored: the run stops before any
computation starts, and the message names both the path the key was written at and the one that is
read, `[diagnostics] force_disk_ri`. The key is refused rather than taken as an alias, because one
force keeps one spelling in one place.


This page is linked from the project README.
