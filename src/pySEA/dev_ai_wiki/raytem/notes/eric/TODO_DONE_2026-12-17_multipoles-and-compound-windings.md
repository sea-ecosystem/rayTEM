# TODO: 6-, 8-, 12-pole multipoles and compound windings

**Branch/worktree:** `claude/project-thread-jn3bkg` in rayTEM (harness-named; slug `multipoles-and-compound-windings`); sea-pearl and sea-prism the same when built.
**Plan:** [PLAN_2026-12-17_multipoles-and-compound-windings.md](PLAN_2026-12-17_multipoles-and-compound-windings.md)
**Status:** rayTEM part done: rayTEM PR 22 merged to dev 2026-12-17, and Eric closed this part. The sea-pearl and sea-prism steps continue in those repos' own notes.

- [x] rayTEM: rolled quad in `transfer_block` and scaled-wave curvature: **not done, dropped from this TODO** when Eric closed the rayTEM part (2026-12-17). `Multipole` refuses them exactly as `Quadrapole` does; the fixed-wave, ray and Collins paths carry a rolled quad.
- [x] rayTEM: `Multipole` linear part (summed n=1 kick, summed n=2 gradient); equals `Dipole`/`Quadrapole` alone
- [x] rayTEM: n>=3 position-space kick and phase, thin and thick; ray/wave agreement; no focal power needed
- [x] rayTEM: schema letter `M`, serialization round trip, wiki; matched against sea-prism's Multipole
- [x] sea-pearl: scope-map/scope-builder intents and fixtures, then `multipole` part kind, templates, model link: **moved** to sea-pearl's notes (not started)
- [x] sea-prism: E1-E7 as multipole bodies; U200 emulator test and screenshot: **moved** with the sea-pearl step (not started)
