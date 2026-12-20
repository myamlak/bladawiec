# Stage 5 Plan (Phase 4): Dressed TDDFT & Advanced Response

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 3–5 working days
**Source:** DeepSeek planning conversation, 2026-08-29 (the pasted conversation head,
transformed into repo form).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff.

**Goal:** Implement dressed TDDFT for double excitations and range-separated hybrid
functionals for charge-transfer excitations. This extends the response module's capability
to handle challenging excited states.

**Entry Criteria:**
- Stage 1 complete: TDA/TDDFT working with standard functionals.
- Stage 3 complete (or parallel): EOM-CC available for validation.
- `excgrid` (the standalone functional library, D128) provides XC evaluation — symbolic
  codegen, with Libxc verification-only, never wrapped.
- grid module provides quadrature grids (D62).

**Exit Criteria:**
- Dressed TDDFT captures double-excitation character (validated against EOM-CC for
  butadiene).
- Range-separated hybrids (ωB97, CAM-B3LYP) working for charge-transfer excitations.
- Spin-flip TDDFT implemented (stretch goal).
- Advanced methods accessible from the input file.

---

## Stage 5 Detailed Plan

### 5.1 Dressed TDDFT Framework

**Objective:** Implement the dressed TDDFT decorator that adds double-excitation
contributions to the response matrix.

**Tasks:**
- **Dressed TDDFT Theory:** augment the response matrix with the double-excitation block:
  A_dressed = A_singles + ΔA, where ΔA_ia,jb = Σ_klcd ⟨ia||klcd⟩ ⟨klcd||jb⟩ /
  (ω − ε_k − ε_l + ε_c + ε_d) — correlation beyond the adiabatic approximation.
- **Decorator Pattern Implementation:** a DressedResponseDecorator template wrapping the
  base TDDFT solver; the matrix-vector product adds σ_dressed = σ_singles + ΔA · v (shape
  sketch).
- **Dressing Matrix Construction:** double-excitation space |ij^ab⟩; single-double
  coupling integrals ⟨ia||klcd⟩; energy denominators Δε_klcd; frequency dependence
  requires an iterative solution. **Decision:** Option B (perturbative, single pass with
  the TDA energy) initially; Option A (self-consistent dressing) if needed.
- **Validation:** butadiene (STO-3G) S1 has significant double-excitation character;
  dressed TDDFT should move toward the EOM-CC value; dressing preserves symmetry
  (singlet/triplet separation).

**Unit Tests:** H2O (STO-3G) dressing effect small (matches standard TDDFT closely);
  butadiene (STO-3G) dressing lowers S1 toward EOM-CC; the ground state (ω=0) unaffected.

**Outcome:** Dressed TDDFT decorator working; captures double excitations.
**Validation:** 3–4 unit tests in tests/dressed_tddft_test.cpp.

### 5.2 Range-Separated Hybrid Functionals

**Objective:** Implement range-separated exchange-correlation kernels for charge-transfer
excitations.

**Tasks:**
- **Range Separation Theory:** 1/r = [1 − erf(ωr)]/r + erf(ωr)/r — short range via DFT
  exchange, long range via exact exchange; functionals ωB97, ωB97X, CAM-B3LYP, LC-BLYP;
  ω typically 0.2–0.5 a0⁻¹.
- **Libxc Integration:** check Libxc for the range-separated kernels (ωB97, CAM-B3LYP);
  if unavailable, implement analytical forms (Becke 1997 short-range exchange).
- **Exact Exchange Split:** K = K_SR + K_LR; long-range exchange integrals with the
  erf(ωr)/r kernel: (ia|jb)_LR = ∫∫ φ_i(r)φ_a(r) erf(ω|r−r′|)/|r−r′| φ_j(r′)φ_b(r′) dr dr′.
- **XC Kernel for Response:** f_xc = f_xc_SR + c_LR · erf(ωr)/r affecting both A and B
  matrices; grid-based integration with the modified kernel.
- **Charge-Transfer Validation:** a CT test molecule (e.g., N-phenylpyrrole or DMABN);
  range-separated TDDFT correctly describes CT states (unlike standard GGA/hybrid);
  qualitative comparison with experimental excitation energies.

**Unit Tests:** H2O (ωB97X/STO-3G) excitation energies vs pyscf; CT excitation energy
  reasonable (not artificially low); ωB97X vs B3LYP differ significantly for CT states.

**Outcome:** Range-separated hybrid functionals working for charge-transfer excitations.
**Validation:** 3–4 unit tests in tests/range_separated_test.cpp.

### 5.3 Spin-Flip TDDFT (Stretch Goal)

**Objective:** Implement spin-flip TDDFT for diradical systems and bond-breaking processes.

**Tasks:**
- **Spin-Flip Theory:** high-spin triplet/quartet reference (M_s = +1); spin-flip
  transitions (ΔM_s = −1) produce low-spin states; avoids spin contamination in
  bond-breaking.
- **UHF Reference Requirement:** SF-TDDFT requires a UHF/UKS reference — the scf module's
  UHF support (Phase 1 close plan) must be available.
- **Spin-Flip Matrix Construction:** α→α, β→β (spin-conserving) and α→β (spin-flip)
  blocks; matrix-vector products for all blocks.
- **Validation:** H2 dissociation — SF-TDDFT correctly describes the S0/S1 crossing;
  comparison with EOM-CC or (future) CASSCF for small systems.

**Unit Tests (if implemented):** H2 (STO-3G, stretched) SF-TDDFT energies reasonable;
  SF-TDDFT vs standard TDDFT for normal molecules.

**Outcome:** SF-TDDFT working for diradicals (if time permits).
**Validation:** 2–3 unit tests in tests/spin_flip_tddft_test.cpp.

### 5.4 Solvent Effects (Preliminary)

**Objective:** Implement a basic implicit solvent model (COSMO) for excited states.

**Tasks:**
- **Conductor-like Screening Model (COSMO):** simpler than PCM; the solvent affects ground
  state orbitals and excitation energies; linear response: non-equilibrium solvation for
  fast excitations.
- **Implementation:** molecular surface cavity (van der Waals radii); COSMO screening
  charges; solvent reaction field in the SCF Fock matrix; recompute excitation energies
  with solvated orbitals.
- **Validation:** H2O (COSMO, ε=80) excitation energies shift (typically red-shift for
  polar solvents); compare with reference implementations (ORCA, Gaussian).

**Unit Tests (if implemented):** H2O (COSMO/STO-3G) solvated SCF energy vs reference;
  solvated excitation energy reasonable.

**Outcome:** Basic COSMO solvation for excited states (if time permits).
**Validation:** 2–3 unit tests in tests/solvent_response_test.cpp.

### 5.5 Transition Properties Enhancement

**Objective:** Compute additional transition properties beyond dipoles.

**Tasks:**
- **Transition Quadrupole Moments:** Θ_n = ⟨Ψ_0|Θ|Ψ_n⟩ — useful for forbidden transitions
  and spectroscopy.
- **Transition Magnetic Dipole:** m_n = ⟨Ψ_0|m|Ψ_n⟩ with m = (1/2c)(r × p) — enables
  circular dichroism.
- **Two-Photon Absorption Cross-Sections (Stretch):** requires sum-over-states or response
  theory — defer to a later phase.
- **Implementation:** reuse the properties module infrastructure (multipole integrals from
  D52); add to ResponseResult; output in JSON.

**Unit Tests:** H2O (STO-3G) transition quadrupole vs pyscf; symmetry-forbidden transitions
  respect selection rules.

**Outcome:** Enhanced transition properties available.
**Validation:** 2–3 unit tests.

### 5.6 Input/Output Schema Extension

**Objective:** Add advanced methods to the input/output schema.

**Tasks:**
- **TOML Input Schema:** method = "dressed-tddft"/"rs-tddft"/"sf-tddft";
  `[response.dressed]` (double_excitations, self_consistent); `[response.range_separated]`
  (functional, omega); `[response.spin_flip]` (reference).
- **JSON Result Block:** method, excitation_energies, double_excitation_character
  (diagnostic), oscillator_strengths.
- **Validation Tests:** parse test; driver test (dressed TDDFT from qcx run).

**Outcome:** Advanced methods accessible from the input file.
**Validation:** 2–3 driver tests.

### 5.7 Validation & Benchmarking

**Objective:** Comprehensive validation of the advanced methods.

**Tasks:**
- **Test Set:** double excitations — butadiene, hexatriene, acrolein; charge transfer —
  N-phenylpyrrole, DMABN, nitroaniline; diradicals — H2 (stretched), O2, CH2 (methylene).
- **Reference Values:** EOM-CC for small molecules (double excitations); experimental
  values for CT excitations (qualitative); CASSCF or literature values for diradicals.
- **Accuracy Assessment:** dressed TDDFT vs EOM-CC mean absolute error < 0.3 eV;
  range-separated TDDFT vs experiment CT energies within 0.5 eV; spin-flip TDDFT
  qualitative agreement for diradicals.
- **Benchmarks:** record computation times; compare with standard TDDFT performance.

**Outcome:** Documented accuracy and performance for the advanced methods.
**Validation:** Validation report in docs/.

### 5.8 Integration & Regression Testing

**Objective:** Ensure Stage 5 additions don't break existing functionality.

**Tasks:**
- **Cross-Module Consistency:** advanced methods use the standard TDDFT infrastructure —
  verify no regressions; existing methods (TDA, TDDFT, EOM-EE) still work.
- **Regression Pins:** H2O (STO-3G, TDA) unchanged from Stage 1; butadiene (STO-3G,
  dressed TDDFT) pinned.
- **All Tests Green:** MSVC Debug/Release, ASan, WSL gcc/clang; no regressions.

**Outcome:** Stage 5 fully integrated.
**Validation:** Full ctest suite passes.

### 5.9 Documentation & D-Record

**Objective:** Update architecture and decisions.

**Tasks:**
- **Architecture Update:** §5.5 "Dressed TDDFT, range-separated hybrids implemented"; §14
  with the advanced response methods; the decorator pattern for dressed TDDFT documented.
- **D-Records:** perturbative vs self-consistent dressing choice; range-separation
  parameter defaults; spin-flip TDDFT status (if deferred).
- **Doxygen:** document DressedResponseDecorator and the range-separated kernels.

**Outcome:** Documentation current.
**Validation:** docs CI passes.

---

## Stage 5 Exit Criteria Checklist

- [ ] Dressed TDDFT captures double excitations (3+ tests).
- [ ] Range-separated hybrids working for CT excitations (3+ tests).
- [ ] Spin-flip TDDFT implemented or documented as deferred.
- [ ] Solvent effects implemented or documented as deferred.
- [ ] Transition properties enhanced (2+ tests).
- [ ] Input/Output schema extended for advanced methods.
- [ ] Validation against references documented.
- [ ] Full test suite green; no regressions.
- [ ] Architecture and decisions updated.

**Stage 5 Deliverable:** Advanced response methods (dressed TDDFT, range-separated
hybrids) validated against EOM-CC and experimental references.

**Next Step:** Stage 6 — Performance, Parallelization & Hardening.
