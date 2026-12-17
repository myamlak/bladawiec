# Stage 7.5 Plan (Phase 7): Documentation

**Parent Document:** `docs/phase7/phase7-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Comprehensive documentation: theory manual, API reference, tutorials.

Prerequisites
All modules complete

Detailed Work Plan
Week 1: Theory Manual
Day 1-2: Core methods

Hartree-Fock theory (RHF, UHF)

Density functional theory (RKS, UKS)

Basis sets and integrals

Day 3-4: Correlation methods

MP2 theory (conventional, RI)

CCSD and CCSD(T)

F12 methods

Day 5-6: Multireference methods

CASSCF theory

CASPT2 and NEVPT2

DMRG

Day 7-8: Response and properties

TDDFT and EOM-CC

Gradient theory

Property theory

Week 2: API Reference
Day 9-10: Core APIs

Molecule API

BasisSet API

Integrals API

Day 11-12: Method APIs

SCF APIs (RHF, UHF, DFT)

Correlation APIs (MP2, CCSD)

Multireference APIs (CASSCF, CASPT2, NEVPT2)

Day 13-14: Optimization and properties APIs

Optimization APIs

Property APIs

Python API

Day 15: API documentation generation

Doxygen configuration

Sphinx configuration

Build scripts

Week 3: Tutorials and Examples
Day 16-18: Tutorials

Basic: H2O SCF, geometry optimization

Intermediate: MP2, CCSD for H2O

Advanced: CASSCF, CASPT2 for H2O

Expert: DMRG-CASPT2 for Fe-porphyrin

Day 19-20: Examples

10+ example calculations

Example input files

Example output files

Day 21: Documentation review

Proofreading

Technical accuracy

Formatting

Deliverables Checklist
□ Theory manual (all methods)
□ API reference (all modules)
□ Tutorials (beginner to expert)
□ Examples (10+)
□ Doxygen configuration
□ Sphinx configuration
□ Documentation build script
□ Documentation test
Acceptance Criteria
Theory manual covers all methods

API reference complete for all modules

Tutorials run without errors

Examples run without errors

Documentation builds without warnings

Documentation is accurate and up-to-date
