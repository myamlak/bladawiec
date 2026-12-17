Source: the consult record for Q-183 to Q-189, answered 2026-09-24; every DOI named below was resolved against Crossref by the author before it was written down.

## Phase 3 — electron correlation

**CONFIRMED DEFECT.** The fixture geometries are Ångström values labelled `bohr`:

```python
("H2", "STO-3G", 0.7414),  # bohr
("HF", "cc-pVDZ", 0.9170),
```

Both are the standard experimental bond lengths **in Ångström**. In bohr: **1.4011** and **1.7330**.
The conversion factor is 1.8897. **The values are wrong by that factor, and the comment makes them
look checked.** This is the single most likely already-wrong number in any plan.

**Numbers called "standard" with no citation, now with their actual provenance:**

| plan says | finding |
| --- | --- |
| SCS-MP2 `1.2 / 0.33` | correct — Grimme, *J. Chem. Phys.* **118**, 9095 (2003) |
| SCS-MI-MP2 `0.17 / 1.19` | correct — same source |
| `double scaling_factor = 1.3; // 1.3 = standard` | **NOT SCS-MP2, and the source could not be determined.** The reviewer's words: *"it may be a scaling factor for a different method or a typo."* **Flagged, not resolved — find what it belongs to or delete it.** |
| CC convergence `1e-7 energy / 1e-6 amplitudes` | a common default **but it does not apply to gradients** — Q-Chem's manual states tighter amplitude convergence is used for gradients and EOM |
| F12 geminal exponent `1.0` | **not universal**, and for **cc-pVDZ-F12 the recommended Slater exponent is ≈0.9 a₀⁻¹**, not 1.0 |
| Laplace 5/7/10 points, errors 1e-4/1e-6/1e-8 | **the five-point table could not be checked term by term** — the original minimax tabulation was not reached. **Unverified.** |
| PAO/OSV thresholds 1e-3 / 1e-5 | *"the pair cutoff 1e-5 is standard"* is **not standard** — the published range is 1e-4 to 1e-6 by method and basis |

**Method authors the plan never names** — originating papers, all resolved: local correlation,
Werner & Pflüger, *Annu. Rep. Comput. Chem.* **2**, 53 (2006), `10.1016/S1574-1400(06)02004-4`;
SCS-MP2, Grimme 2003 (above); F12, Ten-no, *Chem. Phys. Lett.* **398**, 56 (2004),
`10.1016/j.cplett.2004.09.007`; DMRG, White, *Phys. Rev. Lett.* **69**, 2863 (1992),
`10.1103/PhysRevLett.69.2863`.
