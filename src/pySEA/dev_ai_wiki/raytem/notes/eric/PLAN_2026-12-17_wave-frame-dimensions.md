# Plan: wave frame dimensions owned by rayTEM, shown by dimension name

**Date:** 2026-12-17 · **Owner:** Eric · **Status:** draft for discussion, nothing implemented
**TODO:** [TODO_ACTIVE_2026-12-17_wave-frame-dimensions.md](TODO_ACTIVE_2026-12-17_wave-frame-dimensions.md)
**Repos:** rayTEM (machinery), Poseidon (display), possibly sea-eco (shared view logic)

This plan is the handoff for a separate session. It records what was found on
2026-12-17 (rayTEM `e2fa918`, Poseidon `cdcb77a`) and what Eric asked for. Read
it in full before touching code; the open questions at the end need Eric.

## 1. The bug that started it

Tutorial figure `12_wave.png` (Poseidon PR 105): the Instrument window, CL
section dragged into the docked panels, **Scaled wavefield · C**, `U` on
`(plane_z, eta, xi)`. The amplitude is a thin stripe and the xi labels read
`0.25 … 0.375` while eta reads `-1 … 0.99219`.

**Cause (from the code; not reproduced in the app):**
`packages/renderer/src/workbench/ModelPlotPanel.tsx`, `applyPreview`, the step
"Scope a fresh view once to its section". It takes the section's z span
(metres) from the `"<section> ("` Span marker and applies it as axis limits to
`next.axes[1]` for an image, or `next.axes[0]` for a line, chosen **by position**.
For the ray trace that axis is z. For a wave image it is xi (or eta), so CL's
z span, about 0.25 to 0.375 m, crops xi to 0.25 to 0.375 a.u.: 17 of 256 columns,
stretched over the full width. The stripe is about one bright column.

- The data is right: `make_scaled_wave_signalset` gives xi and eta both
  `-1 … 0.9921875` (checked by building one).
- 0.25 and 0.375 are exact grid values (32/128 and 48/128).
- History: the scoping came in `af7e7d632` (2026-10-12, live model plots), when
  every plot's horizontal axis was z. The axis selectors and the
  Pixels/Scaled/Physical frame came the next day in `ce8ef41ac` (2026-10-13), and
  the scoping was never updated. The Physical frame did not cause the bug.
- It only runs in the Calibrated frame, so the Physical frame avoids it.
- Still to check: that the emulator's CL really spans about 0.25 to 0.375 m.

## 2. What exists today

**rayTEM** (owner of the science):
- `seashells.make_scaled_wave_signalset`: U on `(plane_z, eta, xi)`. xi and eta
  are normalised by one reference length `L = nxi·dxi/2` (Eric, 2026-10-13); the
  metres live in companions `s` (or `s_x`/`s_y`), `R`, `tau`, plus metadata
  `dxi_m`, `deta_m`, `reference_half_width_m`, `plane_tags`.
- `seashells.scaled_wave_physical_plane(scaled_wave, plane)`: one plane back in
  metres, `psi = (1/s)·U·exp(ik r²/2R)` on `Δx = |s|·Δξ`. Its docstring states
  the existing rule: **each plane has its own pixel size, so a sequence of
  planes is a sequence of Signals, never one stack.**
- `Microscope.wavefield_at(z, target_dx=None, target_shape=None)`: the same from
  a live model, optionally resampled onto a prescribed grid.
- `scaled_frame_tag`, `scaled_frame_crossover`, `read_scaled_wavefield`: read
  the frame state of a single scaled wavefield.
- Nothing marks a Signal with *which frame its dimensions are in* except the
  units (`a.u.` vs `m`) and the presence of companions.

**Further findings (2026-12-17, second pass):**
- **sea-eco has axis frames, but not this one.** nd-plotting PLOT-12 defines
  `axis_frame` with `calibrated` and `pixels` only. Poseidon's conformance file
  (`docs/conformance/nd-plotting.md`, "Axis frames") records `physical` as
  outside the schema: Poseidon asks the sidecar for rayTEM's one-plane
  reconstruction and draws it like any calibrated image (UI-VW-014). So a frame
  switch available to every viewer starts as a schema change in sea-eco
  (a new PLOT intent and fixtures), with rayTEM as the producer of the
  physical coordinates.
- **A Dimension's values are 1-D.** sea-eco `Dimension.values` must be one
  value per sample along its own axis (`base_structure.py`,
  `_infer_unstructured`, the `values.ndim != 1` checks). A physical x that
  varies with plane_z (`x = s(z)·ξ`) cannot be expressed. The conformance file
  says the same. A whole-stack physical view therefore needs either
  resampling onto one grid, or a sea-eco extension for a coordinate that
  depends on another axis.
- **A rerun builds a new result.** `propagate_wave_scaled` and the hybrid path
  assign a fresh SignalSet to `Microscope.wave_scaled`
  (`_stack_scaled_wavefields`, `assemblies.py` around lines 1175 and 3479); they
  never fill an existing one. So Eric's "wrong dimensions after a rerun" risk
  only appears if a frame switch edits the stored SignalSet in place, or if a
  consumer (the live model publication in sea-pearl and Poseidon, not yet
  checked) appends new planes to a previous result. A switch that returns a
  new Signal avoids it by construction; the guard is still cheap.
- **"Hybrid" is not a separate output.** The hybrid flatten, cross, rediverge
  policy is the scaled walker's frame switching. It writes the same SignalSet,
  plus the `frame` companion and `plane_tags`. One frame mechanism covers both.
- **Inconsistency to fix:** the single-plane `make_scaled_wavefield_signal`
  still writes xi and eta in `m`, unnormalised, while the stack
  (`make_scaled_wave_signalset`) writes them in `a.u.` normalised by `L`
  (2026-10-13). Units alone therefore cannot say which frame a Signal is in,
  which is another reason for an explicit frame key.
- **Sliders:** the plane slider already shows the calibrated value beside the
  index (`1/109 · 0 m`); the eta/xi sliders were not checked.

**Poseidon** (display only):
- The Instrument window's docked plots reuse the main window's viewer
  (`SeaSignalViewer`), header selectors (`SeaNavigationControls`), view state
  (`seaPlotViewModel`) and preview route. The header selectors do decide which
  dimensions are drawn.
- The custom layer `ModelPlotPanel.tsx` adds: (1) section scoping, the bug;
  (2) centring a newly sliced wave axis on calibrated zero, because a slider
  otherwise starts at index 0 (the grid edge); (3) the Pixels/Scaled/Physical
  frame for the scaled wave, which calls rayTEM's
  `scaled_wave_physical_plane` through
  `science/plot_previews.py: canonical_scaled_wave_physical_preview`;
  (4) its own latest-wins preview queue.
- The main workspace lists live model results in Live Data and opens saved
  `.sea` files in the ordinary viewer, which offers **no** Physical frame.
- The "pixels" frame is computed in the renderer (`seaPreviewInAxisFrame`); the
  Physical frame is computed in Python.

## 3. What Eric asked for (2026-12-17, by voice)

1. Visualization in the Instrument window must not be its own system. Which
   axes are shown comes from the header selectors and the dimensions' names,
   never from a hard-coded position.
2. Exceptions only where needed: the scaled and hybrid waves switch between
   the reference (scaled) frame and the real (physical) frame.
3. If that switch needs machinery outside the Instrument window, the machinery
   belongs in **rayTEM**, not Poseidon:
   - a method that swaps a propagated Signal's dimensions between the scaled
     and unscaled frames;
   - a method that reports which frame a Signal's dimensions are in;
   - a guard so a rerun propagation never fills a dataset whose dimensions were
     switched: the data written must match the dimensions it is written under.
4. Later, not now: navigation sliders should show calibrated values, not
   indexes.

## 4. Proposed steps

**A. Poseidon fix, display only (small, can go first).**
Scope a section by dimension name: narrow only the displayed axis that is the
dimension the section Span is bound to (`z` for rays, `plane_z` for waves); if
no displayed axis is that dimension, narrow nothing. Tests: a section-scoped
wave panel keeps xi at full range; a side view with plane_z across the image is
narrowed; the ray trace is unchanged. Consider moving the scoping and the
calibrated-zero centring into the shared view code so the main window behaves
the same.

**B. rayTEM frame machinery.**
- `frame_of(signal)`: returns `"scaled"` or `"physical"` (and per axis if needed),
  read from an explicit metadata key written by the producer, not guessed from
  units.
- A conversion that returns a **new** Signal in the other frame and never edits
  the stored propagation result in place (generalising
  `scaled_wave_physical_plane`).
- The propagation writers (`propagate_wave_scaled`, the hybrid walker,
  `make_scaled_wave_signalset`) assert that the target is in the frame they
  write, and refuse with an actionable error otherwise.
- Tests: round trip scaled → physical → scaled for isotropic and astigmatic
  planes; a rerun into a switched dataset raises.

**C. Poseidon uses B.** The Physical frame asks rayTEM through one call; the
main workspace offers the same frame switch for a scaled wave opened from Live
Data or a `.sea` file.

## 5. Open questions for Eric

0. **Where does the frame switch live?** Proposed: the vocabulary (`axis_frame`
   values, what a viewer must do) in sea-eco's nd-plotting schema; the physical
   coordinates and field (`psi`) computed by rayTEM; Poseidon only draws.

1. **Whole stack or one plane?** The physical extent changes from plane to
   plane, so a `(plane_z, y, x)` stack cannot carry one uniform x axis. Options:
   (a) keep the current rule and convert one plane at a time; (b) resample all
   planes onto one common physical grid (`wavefield_at(target_dx, target_shape)`),
   losing resolution where the beam is small; (c) a per-plane (mesh) x axis,
   which sea-eco's PLOT-11 mesh images may or may not support along a
   navigation axis.
2. Should switching ever change the stored Signal, or always produce a derived
   one? (This plan assumes derived, so the guard in B is a safety net.)
3. Does the Collins wave (`.wave_collins`, lattice with 2×2 curvature) need the
   same frame switch?
4. Should the scoping and centring move into sea-eco's shared view logic rather
   than Poseidon's?

## Rules to keep

- The scaled wave is one method: no one-step Collins/ABCD body inside it.
- Stepping tolerances stay relative (`docs/wave-optics-sampling.md`).
- Poseidon carries no processing: the frame conversion is rayTEM's.
- Keep `seashells` as the only sea_eco seam in rayTEM.
