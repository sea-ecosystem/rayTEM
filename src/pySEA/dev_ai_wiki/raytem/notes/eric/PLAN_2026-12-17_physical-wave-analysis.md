# Plan: scaled, hybrid and physical wavefields, one Signal each

**Date:** 2026-12-17 · **Owner:** Eric · **TODO:** [TODO_ACTIVE_2026-12-17_physical-wave-analysis.md](TODO_ACTIVE_2026-12-17_physical-wave-analysis.md)
**Repos and branch:** rayTEM, sea-pearl, Poseidon, all on `claude/funny-mccarthy-u7vzdv` (the session's required branch, cut from each repo's `dev`).

## Why

The Instrument window drew the scaled wave with xi cropped to a section's z
span: `ModelPlotPanel.tsx` scoped a fresh view by narrowing the axis at a
fixed position (`axes[1]` of an image), which is z for the ray trace but xi
for a wave. Behind it sat a larger gap: the physical (metre) view of a scaled
wave existed only inside the Instrument window, as a per-plane axis frame, so
a scaled wave opened anywhere else could not be seen in metres.

Eric's decisions (2026-12-17, voice):

- Do not change how rayTEM stores the scaled wave.
- The physical wave is an **analysis** of the scaled wave: a pipeline node
  whose data transform is the analytic reconstruction
  (`psi = (1/s)·U·exp(ik r²/2R)`) and whose output dimensions are a fixed
  "virtual detector" grid at every plane: a pixel count and a pixel size, as
  a real camera has. Changeable keywords, recomputable.
- rayTEM exposes it as a **method** (not a mixin) that runs the node, and
  applies it **by default** when a scaled or hybrid propagation creates its
  result, so it sits in the result's Analysis.
- Default grid: the first CCD's, else 256 x 256 or 512 x 512 with pixels of
  1 to 3 µm. Near a crossover the beam may fall in one pixel; that is
  expected (it is why the scaled frame exists).
- Poseidon offers three wave options: **scaled**, **hybrid**, and
  **physical**. Live re-computation follows the normal live model path; no
  new live-update machinery here.

## Design

**rayTEM**
- `waveoptics.reconstruct_physical_wave`: a target grid on an anisotropic
  frame (`s_x != s_y`) resamples each axis with its own pitch instead of
  raising `NotImplementedError` (the band-limited interpolant is separable).
  The isotropic path is unchanged.
- `seashells.scaled_wave_physical(scaled_wave, pixels, pixel_size)`: every
  plane reconstructed onto one fixed grid, returned as the same calibrated
  `(z, y, x)` wavefield Signal the fixed-grid wave uses
  (`make_wavefield_signal`). Reuses `scaled_wave_physical_plane`'s companion
  reading.
- `seashells.physical_wave_node`: a sea-eco `PipelineNode` that consumes the
  scaled-wave SignalSet whole and returns that Signal. On a whole-SignalSet
  input sea-eco records the callable's own Signal (no separate
  `signal_transform` step runs on this path), so the callable builds the
  output's dimensions through `make_wavefield_signal`. Defined in `seashells`,
  the only sea_eco seam.
- `Microscope.physical_detector = {"pixels": 256, "pixel_size": 2e-6}`;
  `None` skips the default analysis.
- `Microscope.physical_wave(pixels=None, pixel_size=None)`: runs the node on
  `wave_scaled` and returns the physical Signal.
- `Microscope.propagate_wave(mode='scaled'|'hybrid')` applies it once and
  stores the Signal on `Microscope.wave_physical` (also in
  `wave_scaled.Analysis`). U's metadata records `propagation_mode`.

**sea-pearl** (live model kinds)
- `wave-scaled` runs the plain scaled propagation, as its name says. It
  raises at a crossover, so on most columns it reports an error that says to
  use hybrid. (It used to run hybrid.)
- New `wave-hybrid` runs hybrid and exports the scaled-wave SignalSet.
- New `wave-physical` exports `Microscope.wave_physical`. It reuses a hybrid
  result computed at the same optics fingerprint instead of propagating again.

**Poseidon**
- Renderer and service accept the two new kinds: `wave-hybrid` draws like
  `wave-scaled`; `wave-physical` draws like `wave`.
- Section scoping narrows the displayed axis that **is** the dimension the
  section marker runs along (`z`, `plane_z`), found by name; none, nothing
  narrows.

## Not in this change

- Picking the default grid from the scope's first CCD (rayTEM cannot see
  sea-pearl's detectors; sea-pearl could set `physical_detector`).
- Retiring Poseidon's per-plane Physical axis frame, now redundant.
- Navigation sliders in calibrated units.
