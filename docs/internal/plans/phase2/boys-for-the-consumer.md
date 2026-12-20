# The Boys library, seen from the consumer's side

**Written 2026-09-20.** The library has been developed against its own internal measures — cycles per
evaluation, its accuracy contract, its table layout. **Nobody has measured what it contributes to a
real calculation.** There is exactly one consumer, `bladawiec`, and that makes the measurement cheap
and the answer decisive.

---

## 1. The reframe, which is the actual finding

**Every number the library optimises is a number about the library.** Speed per evaluation, accuracy
per lane, bytes per table — all of them are properties of the thing being optimised, not of the work
it does in a calculation.

**Three questions nobody has asked, and each one can invalidate a whole line of work:**

1. **What share of an integral evaluation is the Boys function at all?** If it is a few percent, then
   a factor of two in the kernel is a few percent overall, and the effort belongs elsewhere.
2. **Which recursion direction does the consumer actually use, and per region?** This decides *which
   order* the accuracy requirement lands on — see §2, and it is not the order the library emphasises.
3. **What call shape does the consumer produce?** One `x` needing all orders up to `L`, or many `x`
   at one order? Those want different kernels, and the library has been built for the first without
   checking.

**These are measurements, not opinions, and they come before any optimisation.**

---

## 2. The accuracy lands on a different order than the design assumes

**For one shell quartet you need `F₀ … F_L` at a single `x`** — the contraction weights them by
`(1/2p)^n / (2n−1)!!`, so the high orders matter less to the integral, but they are still needed.

**And the two recursion directions put the seed error in different places:**

- **upward from `F₀`** — the seed is the *lowest* order, and its error is amplified by every step, so
  the requirement is hardest at high `n`;
- **downward from `F_L`** — the seed is the *highest* order, and the recursion is stable, so the
  requirement is hardest at the seed itself and the low orders come out accurate as a by-product.

**The library's design is dominated by the first picture** — an `F₀` seed, per-order weighted budgets,
region A fitted per order so an upward recursion starts from a good seed. **If the consumer actually
uses a downward recursion for the region that dominates its runtime, then the accuracy discussion has
been aimed at the wrong end of the recurrence.** That is a question with a one-line answer and a large
consequence.

---

## 3. The chemistry's target, and what it buys

**Owner ruling: `1e-14` on the Boys function is enough for quantum chemistry, and the library should
offer it as a selectable tier.** Three consequences, in order of size:

**(a) The shipped table misses its own target, and that is a defect independent of the ruling.** The
first region-A band `[0, 5.9499]` at degree 18 has an a-priori bound of `6.47e-16` — **15.8× the
certified target** — and it misses by *measurement* too. **It needs degree 19 or 20 and nothing else.**
This is small, concrete, and should be done whatever else happens.

**(b) A `1e-14` tier is leaner, and the design rule says by how much.** Inverting the bound gives the
minimum degree for a band, so the tier can be *derived* rather than searched. **Honestly: the saving is
modest** — a few degrees on the seed fit — because the bound goes as `ρ^(−n)` and the target changes by
two and a half orders of magnitude. **Do not oversell it.** Its real value is that it matches what the
chemistry needs instead of what the design can reach.

**(c) The seed fit is not what limits accuracy today.** Every shipped band is **rounding-limited at
1.0–2.4e-16**, while the generator's own fit bar for the region is `2.5e-14` — **three orders looser
than the certified target.** So the certificate describes a term that is not the binding one. **Before
anything is tuned for accuracy, establish which term actually sets the delivered error.**

---

## 4. Reduced precision: the diagnosis was right, my conclusion was wrong

**CORRECTED 2026-09-20 after being pushed on it.** An earlier version of this section concluded that
reduced precision belongs in stored data and not in the kernel. **That was too quick, and it confused
why the current lane is slow with what reduced precision is for.**

**Why the `fp16` lane is slow today has nothing to do with `fp16` being slow.** It converts
`fp32 → fp16 → fp32` *around* the kernel, per call. **The conversion is the cost.** A batch that lives
in half precision end to end has no conversion to pay for.

**And the hardware picture is the opposite of what the lane's framing implies.** Reduced precision on a
GPU pays through **packed arithmetic** — two half-precision values in one register, so one instruction
does the work of two — which is roughly **2× over single precision on any card that supports it**. The
**tensor cores buy nothing here**, because a Chebyshev recurrence is scalar: there is no matrix to
multiply. **So the referee was right that the tensor-core motivation is not served — and the fix is to
re-aim at packed arithmetic, not to abandon half precision.**

**Accuracy: half precision cannot serve the production path, and that is arithmetic, not opinion.** It
carries about eleven bits of mantissa, so roughly `5e-4` relative — against the `1e-14` the chemistry
needs. **No amount of care closes that gap**, and the library should stop implying otherwise.

**Where it genuinely pays for this consumer — and these are real, not hypothetical:**

- **Screening.** Every quartet is first bounded before it is computed. A bound wrong by `1e-3` relative
  is harmless if it is kept conservative, and **the screened pass covers vastly more quartets than the
  computed one.** This is the largest pool of work in the whole calculation and it needs the least
  accuracy.
- **The early self-consistent-field iterations.** The density is far from converged for the first
  several cycles, so an error of `1e-3` in the integrals is invisible to the result. **Mixed precision
  across an SCF is a known technique**, and the special function is on that path.
- **Anything that will be redone in double anyway** — a preconditioner, a trial step, a guess.

**So the recommendation changes shape.** The half-precision lane is not a slower, less accurate
imitation of the double lane, and it should stop being presented as one. **It is the pass that runs on
everything the accurate lane runs on only a small part of** — and the contract it should carry is the
one its own use needs, not a half-ulp statement that cannot fail.

**And the card matters.** The measurement that condemned it was taken on a small Turing laptop part.
Half precision's advantage is a function of the card, so **a verdict on it belongs on hardware chosen
for it, exactly as the double-precision verdict does.**

---

## 5. Two things worth building, in the order I would build them

### 5a. Specialise the kernel on the order

The interesting quantity is not the degree of the seed but **`L`, the highest order wanted.** If the
kernel is templated on `L`, then the recursion unrolls to a known length, the per-order degree table
becomes a compile-time lookup, and `F_n` stays in registers instead of an array. **This is the same
win on the device and on the CPU**, and it is the one optimisation that follows directly from question
3 in §1: real quartets use small `L`, while the library carries `kMaxOrder = 32` through every path.

### 5b. Make the certificate an API

**This is the out-of-the-box one, and it is the only proposal here that nothing else in the field
offers.** The library can already prove an a-priori bound on its own truncation error — that is what
the paper's theorem is. **So let it return that bound alongside the value.**

Then the consumer does not have to reason about the Boys function's error separately: the bound
composes into the consumer's own error budget, and a consumer with a certification culture can carry
one number from the special function to the total energy. **That is worth more to a certified-accuracy
code than any percentage of speed**, and it is precisely what the paper's result makes possible and
what a hand-tuned table cannot offer.

**The cost is small:** the bound is a closed-form function of the band and the degree, both known at
compile time, so it is a table lookup rather than a computation.

---

## 6. What I would actually do first

1. **Measure the Boys function's share of an integral evaluation and of a gradient**, in the consumer,
   on a fixture worth quoting. **Everything else is ranked by this number.**
2. **Establish which recursion direction the consumer uses, per region** (§2). One line of code
   reading; large consequence.
3. **Fix the first band's degree** (§3a). It is a defect regardless.
4. **Add the `1e-14` tier**, derived from the rule rather than searched (§3b).
5. **Then, and only then, choose between specialising on the order (§5a) and exposing the certificate
   (§5b)** — on the measurement from step 1, not on which is more interesting.
