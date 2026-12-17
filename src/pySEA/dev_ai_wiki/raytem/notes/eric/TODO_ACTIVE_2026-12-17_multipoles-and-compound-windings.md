# TODO: 6-, 8-, 12-pole multipoles and compound windings

**Branch/worktree:** `claude/project-thread-jn3bkg` in rayTEM (harness-named; slug `multipoles-and-compound-windings`); sea-pearl and sea-prism the same when built.
**Plan:** [PLAN_2026-12-17_multipoles-and-compound-windings.md](PLAN_2026-12-17_multipoles-and-compound-windings.md)
**Status:** awaiting Eric's decision on the element model (plan section 6).

- [ ] rayTEM: rolled quad in `transfer_block` and scaled-wave curvature, tested against the 4x4 ray path
- [ ] rayTEM: `Multipole` linear part (summed n=1 kick, summed n=2 gradient); equals `Dipole`/`Quadrapole` alone
- [ ] rayTEM: n>=3 position-space kick and phase, thin and thick; ray/wave agreement; no focal power needed
- [ ] rayTEM: schema letters (`S`, `O`, `M`), serialization round trip, wiki
- [ ] sea-pearl: scope-map/scope-builder intents and fixtures, then `multipole` part kind, templates, model link
- [ ] sea-prism: E1-E7 as multipole bodies; U200 emulator test and screenshot
