# TODO: scaled, hybrid and physical wavefields

**Branch/worktree:** `claude/funny-mccarthy-u7vzdv` in rayTEM, sea-pearl and Poseidon (session-required branch; from `dev`).
**Plan:** [PLAN_2026-12-17_physical-wave-analysis.md](PLAN_2026-12-17_physical-wave-analysis.md)

- [x] rayTEM: anisotropic target-grid resampling in `reconstruct_physical_wave`
- [x] rayTEM: `scaled_wave_physical` stack, `physical_wave_node`, `Microscope.physical_wave`, default in `propagate_wave`; tests; wiki
- [ ] sea-pearl: `wave-scaled` plain, `wave-hybrid`, `wave-physical`; reuse of the hybrid run; tests; docs
- [ ] Poseidon: the three wave kinds in service and renderer; tests
- [ ] Poseidon: section scoping by dimension name; tests
- [ ] Refresh wikis; LOG outcomes

## Findings while doing it

- A recorded call's output is a private Analysis item, and sea-eco saves the
  private pool, so the scaled set's `.sea` carries the physical wave (2.9 MB →
  13.9 MB on the test column; the emulator's would pass sea-pearl's 128 MB
  export cap). `Analysis.store(..., data=False)` makes no View here: the
  consume-collections path records no artifact state. Added
  `physical_wave(record=False)` for consumers that ship results separately.
- Seven rayTEM tests fail before and after this change (`KeyError: 'payload'`
  on JSON reloads): unrelated, not touched.
