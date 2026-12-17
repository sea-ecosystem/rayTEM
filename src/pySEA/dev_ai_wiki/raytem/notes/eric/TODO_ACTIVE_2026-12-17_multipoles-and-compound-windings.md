# TODO: 6-, 8-, 12-pole multipoles and compound windings

**Branch/worktree:** `claude/project-thread-jn3bkg` in rayTEM (harness-named; slug `multipoles-and-compound-windings`); sea-pearl and sea-prism the same when built.
**Plan:** [PLAN_2026-12-17_multipoles-and-compound-windings.md](PLAN_2026-12-17_multipoles-and-compound-windings.md)
**Status:** decided by Eric 2026-12-17 (plan section 0); rayTEM part built, PR open.

- [ ] rayTEM: rolled quad in `transfer_block` and scaled-wave curvature (deferred: Multipole refuses them as Quadrapole does)
- [x] rayTEM: `Multipole` linear part (summed n=1 kick, summed n=2 gradient); equals `Dipole`/`Quadrapole` alone
- [x] rayTEM: n>=3 position-space kick and phase, thin and thick; ray/wave agreement; no focal power needed
- [x] rayTEM: schema letter `M`, serialization round trip, wiki; matched against sea-prism's Multipole
- [ ] sea-pearl: scope-map/scope-builder intents and fixtures, then `multipole` part kind, templates, model link
- [ ] sea-prism: E1-E7 as multipole bodies; U200 emulator test and screenshot
