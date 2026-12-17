# Stage 7.6 Plan (Phase 7): Release Preparation

**Parent Document:** `docs/phase7/phase7-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Prepare for first public release of qcx.

Prerequisites
All previous Stage 7 stages complete

Detailed Work Plan
Week 1: Release Checklist
Day 1-2: Testing

Full test suite on all platforms

Performance benchmarks

Memory leak checks

Code coverage analysis

Day 3-4: Packaging

CMake packaging

PyPI package

Conda package

Docker images

Day 5-6: Documentation finalization

API documentation finalization

User guide finalization

Theory manual finalization

Day 7: Versioning

Semantic versioning

Changelog

Release notes

Week 2: Beta Testing
Day 8-10: Internal beta

Core team testing

Bug fixes

Performance tuning

Day 11-12: External beta

Selected collaborators

Feedback collection

Bug fixes

Day 13-14: Final bug fixes

Critical bug fixes

Documentation updates

Performance improvements

Day 15: Release preparation

Tag v1.0.0

Create release packages

Update website

Week 3: Release
Day 16-17: Final testing

Full test suite

Installation tests

Quickstart validation

Day 18: Release

GitHub release

PyPI/conda upload

Announcement

Day 19-20: Post-release

Hotfixes (if needed)

Community engagement

Future planning

Deliverables Checklist
□ Full test suite passing
□ Performance benchmarks met
□ Packages built (source, PyPI, conda, Docker)
□ Version tag created
□ Changelog complete
□ Release notes written
□ Website updated
□ Announcement prepared
Acceptance Criteria
All tests pass on all platforms

Performance benchmarks meet targets

Packages install correctly

Documentation complete and accurate

Beta testers satisfied

Release successful
