# Which build methods are ready for a device, and which would be original work

Two consults received 2026-09-20: one on how the device kernel should be organised, one on whether
the four alternative ways of building the Coulomb and exchange matrices can be ported. The second is
the more consequential, because it separates engineering from research **and names what is
publishable**.

---

## The device kernel: specialize, but do not group

**The proposal was to group quartets by class — all the (ps|ps) together, and so on — so that each
group runs code specialised to it.** The consult says the proposal **wants the right thing for the
wrong reason.**

**Class divergence does not exist at warp level in the present design.** One block handles one
quartet, so every warp in that block is on the same class; the branch on class is *uniform* across
the block and costs a few instructions. Grouping therefore helps at none of the levels the proposal
assumed — not at the warp, not at the block, not across blocks.

**The costs that are real, and that specialisation does cure:**

| Cost | Why it is there | Cured by |
|---|---|---|
| **Runtime loop bounds** | The angular momenta come from metadata, so the recurrence loops cannot be unrolled | Making the angular momenta compile-time constants |
| **Dynamic indexing of the recurrence intermediate** | Sized or indexed by run-time variables, so it cannot live in registers and spills to local memory | The same |
| **Indirect metadata loads** | Centres, exponents, coefficients read per task | Partly, by the same |
| **Register pressure from the generic path** | Sized for the worst class, so every class pays | The same |

**"In most ERI kernels, the first two dominate. They are fixed by making angular momenta compile-time
constants, i.e. by specialization. Grouping alone does not fix them."**

**And grouping is not free.** One kernel per class means dozens of launches; a class with three
surviving quartets launches three blocks onto a device with many processing units; and the screened
set is **density-dependent**, so the per-class population varies every iteration and a static
per-class launch is fragile. The host-side sort to group them is avoidable, and the compaction cost
is real.

**The design it recommends instead — a single kernel, or a few, carrying inlined specialised paths
selected by class, plus a generic fallback for the small and irregular classes.** That keeps the
specialisation benefit without the launches.

**The numbers to decide with:** keep the generic design if specialisation gives **under about fifteen
percent** overall after launch and grouping costs. Switch if, **for the classes covering over eighty
percent of the evaluation time, specialisation cuts the time per quartet by over thirty percent** —
and the small classes can be batched without losing that.

**The trap named:** group by full class, one specialised kernel per class, and it looks excellent on a
small basis where the classes are few and each is well populated. On a real basis the classes are
many and irregularly populated, and launch overhead and under-utilisation dominate. **The trap is
assuming uniform class populations.**

---

## The four methods: two are already published on a device, two are open

This is the finding that matters, because **"we implemented an existing algorithm on a device and it
is faster" is not publishable in this field today.** The field has moved past it. A contribution now
needs a new algorithmic idea, a new preconditioner, a new decomposition, or a result that was not
previously computable.

| Method | Device port | Verdict |
|---|---|---|
| **Resolution of the identity, Coulomb (RI-J)** | **Published**: Kussmann, Laqua, Ochsenfeld, *J. Chem. Theory Comput.* 2021, 17, 1512. DOI 10.1021/acs.jctc.0c01252 | **Engineering, no new result in it.** The most device-friendly of the four |
| **Seminumerical exchange (sn-LinK)** | **Published**: Laqua, Thompson, Kussmann, Ochsenfeld, *J. Chem. Theory Comput.* 2020, 16, 1456. Up to ×7.0 measured | **Engineering, no new result in it.** Asymptotically linear-scaling, and better than RI-K on every axis |
| **Linear-scaling exchange (LinK)** | **Published**: screening for short-range hybrids on CPU and GPU, *J. Chem. Phys.* 2017, 146, 144108. DOI 10.1063/1.4978476 | **Engineering** for the short-range case. **Partly open for long-range exchange**, where the screening is more diffuse and less sparse |
| **Resolution of the identity, exchange (RI-K)** | **No published GPU work found** | **A real gap, but in the wrong direction**: sn-LinK is asymptotically linear where RI-K is cubic, and it is already published. **Not the first port to do** |
| **Fast multipole for Gaussian shell quartets** | **No published work found.** The published device fast-multipole work is for point charges, not Gaussian basis | **Research.** Original work, not engineering |

**So the owner's instinct was right about the research question, and the answer splits cleanly:**
the two resolution-of-the-identity paths and the exchange paths are engineering with published
precedents; **the tree method for Gaussian basis is genuinely open**, and so is a device port of the
fifth method below.

### The fifth way, which was not on the list

**A linear-scaling Coulomb method whose defining property is an even workload** — it groups
close-lying objects into spheres holding a nearly constant number of them, so the work distribution is
flat. **That is exactly what a device needs**, and the consult notes it is more device-friendly than
any of the four listed, including the tree method, because the tree's bulk work is the irregular part
while this one's is even.

It is **published as an algorithm** (Bubblepole, *J. Phys. Chem. A* 2025, 129, 2618. DOI
10.1021/acs.jpca.4c07415) with accuracy demonstrated to sub-micro-Hartree on systems past two thousand
atoms — **but no device implementation is published. So the GPU mapping would be original work**,
while the algorithm itself is available to implement from.

### The order, if any of this is done

1. **RI-J** — highest confidence, published device description, best mapping, and it converts the
   problem into dense linear algebra. Adds the most per unit of work, and its advantage grows with
   basis size and molecule size.
2. **sn-LinK** — published, asymptotically linear, and it addresses the exchange side, which is where
   the direct build hurts most for hybrids.
3. **LinK**, if a pure linear-scaling exchange is wanted rather than the seminumerical variant.
4. **RI-K** — not first. The gap is real, but the alternative is better.
5. **The tree method** — only as research.

### What would have to be demonstrated

The consult's judgment, recorded because it is the honest bar rather than a comfortable one: **a
system of one to two thousand atoms with a triple-zeta basis; a comparison against the existing host
implementation for accuracy, at micro-Hartree energy differences, and for speed, at a factor of five
to ten; and a demonstration that the method scales linearly with system size on the device.** That is
publishable if the method is new or the result was not previously computable on a single device.

**And the place most likely to hold a real gap is the linear-scaling regime**, where the device
mapping is least settled — which is also where FMM-for-Gaussians and a device port of the even-workload
method both sit.

### Measurement, before any port

- **RI-J**: the integral evaluation time against the dense linear algebra over the auxiliary
  dimension. If the algebra dominates, the device port is worth doing; if the integrals dominate, it
  may not help.
- **sn-LinK**: the screening time against the evaluation and accumulation, and the memory footprint of
  the significant quartets — if that exceeds device memory the port is not viable.
- **LinK**: **the sparsity of the density matrix for the target systems.** The published work warns
  explicitly that large diffuse basis sets reduce that sparsity, which reduces the effectiveness of
  every linear-scaling method here. **This is the critical measurement and it is cheap.**
- **The tree method**: the traversal time against the near-field evaluation. If the traversal
  dominates, a device port is unlikely to help at all.

### The traps

- **RI-J** looks unimpressive on a small basis because the direct build is already fast there; its
  advantage is asymptotic.
- **RI-K** looks regular on a small test and becomes irregular on the real workload.
- **The tree method** looks fine while the near field dominates, and the far field — which is the
  irregular part — takes over exactly where the method is supposed to win.
- **Every linear-scaling method here** depends on a sparse density matrix, and the basis set that
  makes the calculation big is the same one that makes the matrix dense.

---

## What this changes

1. **The quartet-grouping idea should be replaced by specialisation**, in a single kernel with inlined
   specialised paths plus a generic fallback — not by a per-class launch scheme. The idea was right
   about what to fix and wrong about how.
2. **Three of the four ports are engineering with published precedents**, so they are ordinary work
   if they are wanted: RI-J, sn-LinK, and short-range LinK.
3. **Two things are genuinely open** — a device fast-multipole method for Gaussian basis, and a device
   port of the even-workload method. The even-workload one is the more promising because its defining property is the one a device needs.
4. **And the honest bar is recorded**: a straightforward port does not meet the bar, and the linear-scaling
   regime is where a real gap is most likely to be.
