# TODO: scaled, hybrid and physical wavefields

**Branch/worktree:** `claude/funny-mccarthy-u7vzdv` in rayTEM, sea-pearl and Poseidon (session-required branch; from `dev`).
**Plan:** [PLAN_2026-12-17_physical-wave-analysis.md](PLAN_2026-12-17_physical-wave-analysis.md)

- [x] rayTEM: anisotropic target-grid resampling in `reconstruct_physical_wave`
- [x] rayTEM: `scaled_wave_physical` stack, `physical_wave_node`, `Microscope.physical_wave`, default in `propagate_wave`; tests; wiki
- [x] sea-pearl: `wave-scaled` plain, `wave-hybrid`, `wave-physical`; reuse of the hybrid run; tests; docs
- [x] Poseidon: the three wave kinds in service and renderer; tests
- [x] Poseidon: section scoping by dimension name; tests
- [x] Refresh wikis; LOG outcomes

## Findings while doing it

- A recorded call's output is a private Analysis item, and sea-eco saves the
  private pool, so the scaled set's `.sea` carries the physical wave (2.9 MB →
  13.9 MB on the test column; the emulator's would pass sea-pearl's 128 MB
  export cap). `Analysis.store(..., data=False)` makes no View here: the
  consume-collections path records no artifact state. Added
  `physical_wave(record=False)` for consumers that ship results separately.
- Seven rayTEM tests fail before and after this change (`KeyError: 'payload'`
  on JSON reloads): unrelated, not touched.
- Not done, left for a decision: default detector grid from the scope's first
  CCD (256 px of 2 um is used); retiring Poseidon's per-plane Physical axis
  frame, which the physical wave makes redundant; reusing one hybrid run for
  both the hybrid and physical sessions (each runs its own today).
- Pre-existing test failures left alone: Poseidon renderer (17, same set on
  the base commit), Poseidon Python live-model timing tests (4) and sea-flow
  tests (7, sea-flow not installed here).
