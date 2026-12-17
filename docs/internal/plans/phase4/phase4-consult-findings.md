Source: the consult record for Q-183 to Q-189, answered 2026-09-24; every DOI named below was resolved against Crossref by the author before it was written down.

## Phase 4 — response properties

**CONFIRMED DEFECT — an internal contradiction.** The master plan says *"wrap Libxc's kernel
interface carefully"* (`master:145`); the stage plan says *"Libxc verification-only, never wrapped"*
(`stage45:20-21`). **Both live; neither marked as winning.** One posture must be chosen and the
other deleted.

**Libxc's licence is itself ambiguous**: the Debian copyright file lists **LGPL-3+**, the GitLab
repository lists **MPL-2.0**. **Quote the actual terms before wrapping it** — and note the phase is
silent on the licence either way.

**Method authors the plan never names** — all resolved: TDDFT, Runge & Gross, *Phys. Rev. Lett.*
**52**, 997 (1984), `10.1103/PhysRevLett.52.997`; TDA, Hirata & Head-Gordon, *Chem. Phys. Lett.*
**314**, 291 (1999), `10.1016/S0009-2614(99)01149-9`; **dressed TDDFT**, Maitra, Zhang, Cave & Burke,
*J. Chem. Phys.* **120**, 5932 (2004), `10.1063/1.1651060`; EOM-CC, Stanton & Bartlett, *J. Chem.
Phys.* **98**, 7029 (1993), `10.1063/1.464746`.
