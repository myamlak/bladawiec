# The two open device methods, examined against this code

Both were named as genuinely open — no published device implementation. This is the first
examination of whether they are worth pursuing, and it starts from what this code already contains,
because that decides more than the literature does.

---

## What the existing tree implementation already is

Measured at this revision, in `integrals/src/internal/`:

| File | Lines | What it holds |
|---|---|---|
| `qfmm_tree.{hpp,cpp}` | 250 + 432 | The tree, its nodes, its separation tests, and **`BuildInteractionLists`** |
| `qfmm_multipole.{hpp,cpp}` | 361 + 1497 | The multipole and local expansions and their translations |
| `qfmm_tables_gen.hpp` | **53,779** | **Generated translation-operator tables, 4.4 MB** |
| `qfmm_geometry.{hpp,cpp}` | 151 + 218 | The geometry the tree is built over |
| `qfmm_fock_build.cpp`, `qfmm_hf_build.cpp` | ~1100 | The consumers |

**And the fact that matters most for a device port: the traversal is already precomputed.** There is
a `BuildInteractionLists` whose whole purpose is to turn the tree walk into explicit interaction
lists, and there is a separate separation test that bounds which far-field pairs exist. **The tree is
not walked at evaluation time; the walk is done once and its result is a list.**

That changes the port's difficulty by a lot. The standard objection to a device fast-multipole method
is that the traversal is irregular, pointer-chasing and latency-bound. **Here the irregularity has
already been converted into data.** What remains is a batch of translation operations against
precomputed tables — and that is the shape a device is good at.

**A second fact, and it is the one that makes the interesting case concrete: the translation
operators are already dense tables, and they are large.** 4.4 MB of generated tables is not an
accident; it is the standard trade of memory for arithmetic in this method. On a device those tables
want to be resident, and the operations against them are dense matrix-vector or matrix-matrix
products.

### The candidate mapping this suggests

The classical device formulation of a multipole method batches by level: every far-field interaction
at one level is a **block of dense translations against the same table**, so the level becomes a
batched dense linear algebra problem rather than a walk. Expressing it that way is what the existing
`BuildInteractionLists` output already makes possible, because the list is a list of pairs and the
pairs at a level can be grouped by their separation class — of which there is a small fixed set.

**So the honest first question is not "can a tree be walked on a device" — it is "is the batched,
level-wise, table-driven form of this specific method already an unpublished result".** That is what
the consult below asks, because it may well be: the published device multipole work is on point
charges, and a Gaussian shell-pair multipole with a dense generated table set is a different object.

**And the precision question is already partly answered here**: the tables are dense and generated,
so they can be generated at whatever precision the tables are needed at, and the accumulation into the
Coulomb matrix is the part that must stay in the working precision. The code already has a precision
ladder with a double-precision referee, so this is a matter of measuring where the far field sits on
it rather than of inventing a scheme.

---

## The even-workload method

**What is known from the consult that named it:** it is linear-scaling for the Coulomb matrix, with or
without density fitting; it groups close-lying objects — auxiliary shells and shell pairs — into
spheres holding a nearly constant number of objects, so the work distribution is flat; it is
linear-scaling through multipole approximations with a hierarchical treatment that is *not* a tree;
and accuracy to sub-micro-Hartree is demonstrated on systems past two thousand atoms.

**Why it is attractive here, in one line: its defining design property is the property a device
needs.** The consult's own words were that its even workload "is exactly what a GPU needs", and that
it is more device-friendly than any of the four methods examined, *including* the tree method,
because the tree's bulk work is its irregular part while this one's is even.

**What is not known, and is the reason this is not simply scheduled:** the algorithm is published but
its device mapping is not, so the port is original work. And the things that decide whether it is
*feasible* original work rather than a research project are exactly the things this document cannot
answer from the code — how the bubbles are built and whether that construction is the irregular part;
what the near-field and far-field split looks like without a tree; how the density fitting interacts
with the sphere grouping; and what the memory footprint of the sphere structure is.

---

## What is decided, and what is asked

**Decided, from the code:** the tree method's objection is weaker than it looked, because the
traversal is precomputed and the operators are dense tables. **A batched, level-wise, table-driven
device formulation is a plausible engineering target rather than a research gamble** — and whether it
is *published already* is the question that decides if there is an open result in it.

**Asked of the consult:** for both methods — the device mapping, which stage is irregular and what
fraction of the work it is, what published building blocks exist, which of the two is the better bet,
the smallest credible demonstration, and the trap. **And one structural question: are the two the
same method seen twice?**

---

# The answer, 2026-09-20

## The device mapping is more regular than expected, and the irregular part is not the one to port

**The far field is batched dense products** — for each separation class at each level, one shared
dense operator times a batch of source multipoles. Same-level interactions carry the bulk; the
cross-level remainder is smaller and batches separately.

**And the upward and downward passes are not walks either.** Each parent–child translation is a dense
operation against a table indexed by which of the eight child octants the node occupies, so the whole
pass batches by octant label. **"The parent–child relationships are already encoded in your tree
structure, so the irregularity reduces to a gather of parent indices and a scatter of accumulated
multipoles. This is a permutation, not a pointer chase."**

**So the only genuinely irregular stage is the near field** — a variable-length list of shell pairs
per shell pair. And the instruction that follows is the one to act on:

> **If your near field is already fast on the host, do not port it. Port the far field.**

## There is an open result here, and the gap is narrower than "GPU FMM exists or not"

The three claims, separated because they are different:

| Claim | Status |
|---|---|
| Devices have been used for fast multipole methods | **True** — for point charges (the Gumerov–Duraiswami mapping, extended by the ExaFMM line) |
| A device multipole method for a **Gaussian basis** exists | **Not established** |
| The **batched, level-wise, table-driven** formulation for a Gaussian basis exists | **Not established** |

**And the particle literature does not transfer**, for three structural reasons: the expansion is over
shell-pair multipoles rather than point multipoles; the translation tables are indexed by shell-pair
separation classes rather than by particle separation vectors; and the near field involves Gaussian
integrals rather than the simple kernel. **The host-side continuous formulation is established; a
device implementation of it is not.**

**The bar, stated:** *"There is an open result here if you can demonstrate that the device
formulation achieves competitive performance against a host implementation."*

## The even-workload method, and the risk nobody has measured

It is the Bubblepole algorithm (Neese, Colinet, DeSouza, Helmich-Paris, Wennmohs, Becker, *J. Phys.
Chem. A* **129**, 2618 (2025)). Auxiliary shells and basis shell pairs are grouped by a k-means
variant into spheres of a nearly constant object count — about 150 — and the near and far fields are
separated by a bubble-to-bubble distance test rather than by a tree walk. **The construction is the
irregular stage and is fixed for the whole self-consistent run, so its cost is amortised.**

**And here is the finding that decides between the two.** Its error is controlled by three things: the
bubble population, the multipole order, and the separation criterion. **The error is not uniform,
because the bubbles adapt to molecular topology** — a bubble in a dense region has a smaller effective
separation than one in a sparse region at the same population.

> **If the bubble population is held constant while the system grows, the bubbles must shrink in
> dense regions and grow in sparse regions. In dense regions the multipole approximation may need a
> higher order for the same accuracy. If the order is fixed to keep the workload even, the accuracy
> degrades in dense regions as the system grows.**

**The published work reports sub-micro-Hartree accuracy at 700 atoms, and does not report how the
error scales with system size at fixed population and order.** That gap is the risk, and it is
measurable before a season is spent: **compute the error for a series of increasing systems at fixed
population and order; if it grows, the even-workload constraint is fighting the accuracy requirement
and the method will not scale.**

## Are they the same method seen twice?

**No — but they converge on the same device shape, and that is the useful part.** Both reduce the far
field to *gather source multipoles, multiply by a shared dense operator, scatter to target local
expansions*. The difference is only **how the batches are formed**: by tree level and separation class
in the first, by equal-population spheres in the second.

**So the choice between them is which published algorithm to implement, not which device design to
invent** — which makes it a much cheaper decision than it looked.

## The recommendation

**Pursue the tree method first.**

| | Tree method | Even-workload method |
|---|---|---|
| Regularity | High — far field batched; passes batchable by octant | Very high in the far field |
| **Reuse** | **High — the host structure already exists** | **Low — no host implementation exists** |
| Accuracy risk | Low — controlled by order and separation, both understood | **Unknown — and the mechanism above is a real risk** |
| Memory risk | Moderate | Moderate to high |

**Its own words:** *"If you have a season, spend it on the tree method. If the tree method succeeds and
you have time left, port the bubble method as a comparison."*

## The smallest credible demonstration

**Tree method:** 200, 500, 1000 and 2000 atoms on a chain-like series, def2-SVP or def2-TZVP,
compared **element by element against this project's own host implementation**, at an error target of
**1e-8 Hartree** in the Coulomb energy at the default expansion order. **A 5× speedup at 2000 atoms is
a result; 10× is a strong one; and if 3× is not reached at 1000 atoms, the device mapping is not
working.** Plus the scaling result: device time linear in system size at fixed accuracy.

**Even-workload method:** 500 to 4000 atoms, def2-SVP with its fitting basis, error target
**1e-6 Hartree**, and the defining-property result — that per-bubble workload stays constant as the
system grows. A 3× speedup over a host fitting-based implementation at 2000 atoms would be a result.

## The traps, and the numbers that end each

| Method | Trap | Abandon if |
|---|---|---|
| **Tree** | The near field dominates and its irregularity collapses device utilisation | near-field time over **50%** of the total at 1000 atoms |
| **Tree** | The precomputed interaction lists exceed device memory and must be streamed | list memory over **20 GB** at 2000 atoms |
| **Tree** | The separation classes are far more numerous than assumed, so batching by class fails | **more than 100** distinct separation classes |
| **Even-workload** | The construction costs more than the build it accelerates | construction over **10%** of the self-consistent time at 1000 atoms |
| **Even-workload** | **The accuracy degrades as the system grows at fixed population and order** | error at 2000 atoms an **order of magnitude** worse than at 500 |
| **Even-workload** | The bubble hierarchy does not fit on the device | hierarchy memory over **10 GB** at 2000 atoms |

**And the two early measurements that decide each before any implementation:** the tree method's
**same-level against cross-level split of the far-field work** — if cross-level dominates, the batching
is harder than assumed; and the even-workload method's **construction time and error at two system
sizes** — if the construction is not amortised, or the error grows with size, it cannot win.

**Three of these are measurable on this machine, cheaply, before a line of device code exists**: the
separation-class count, the same-level split, and — with the host implementation in hand —
the error's behaviour. **Those three are the next step, not a port.**
