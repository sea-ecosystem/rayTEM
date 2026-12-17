# TODO: wave frame dimensions owned by rayTEM, shown by dimension name

**Branch/worktree:** notes on `claude/funny-mccarthy-u7vzdv` (session branch). Implementation branch to be named `wave-frame-dimensions` in rayTEM and Poseidon (cut from `dev` in Poseidon) when Eric approves.
**Plan:** [PLAN_2026-12-17_wave-frame-dimensions.md](PLAN_2026-12-17_wave-frame-dimensions.md)

- [x] Find why the scaled wavefield looks cropped along xi (Poseidon section scoping by axis position)
- [x] Record what exists in rayTEM and Poseidon, and what Eric asked for
- [ ] Eric answers the open questions in the plan (section 5)
- [ ] A. Poseidon: section scoping by dimension name, with tests
- [ ] Confirm the emulator CL span, and the fix, in the running app
- [ ] B. rayTEM: `frame_of`, frame conversion returning a new Signal, writer guard, tests, wiki
- [ ] C. Poseidon: Physical frame through the rayTEM call; offer it in the main workspace
- [ ] Later: navigation sliders show calibrated values
