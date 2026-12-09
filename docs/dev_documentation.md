# Into the SEA-weeds

What exists in rayTEM, why it exists, and the invariants that protect it.
User-facing workflows live in the Guides; this section is for people changing
the framework.

## The mental model

An `Element` declares linear optics (a 6×6 `transfer_matrix`), optional
nonlinear physics (`aberrations`, applied generically — no per-aberration
code), and optional wave physics (`phase_shift`, screens). A
`MicroscopeSection` stacks elements; a `Microscope` stacks sections. All four
propagation modes walk the same hierarchy bottom-up — the Microscope never
reaches inside an Element, and a Section never reaches inside a Microscope.

## Invariants

These are the load-bearing walls (the repository `CLAUDE.md` carries the same
list for agents):

- **Ray columns are geometric**: `convention = ["x","xt","y","yt","z","E"]`.
  Intensity and Larmor rotation are *not* ray columns — they travel as
  parallel `(n_planes, n_rays)` arrays (`.I`, `.R`).
- **Transfer matrices are 6×6**, produced by `fix_mat_dims()`.
- **One plane per element**: propagation logs at element exits, so the
  element list *is* the z sampling. `repair()` therefore keeps the element
  list exactly as written by default (`combine_drifts=False`) and inserts a
  leading drift when a section's first element sits past the section start —
  both learned the hard way (a merged drift pair silently removed sampling;
  a dropped leading offset compressed everything downstream).
- **Currents are amps, stated once**: the `Source`/`Gun` states
  `beam_current`; every other element derives what arrives at it, and the
  derived values are recorded state — they survive a `.sea` round trip.
- **seashells is the sea-eco seam**: all serialization and wavefield-Signal
  construction go through it, and it degrades gracefully without sea-eco.
  On reload, `safeReinstantiate` restores the recorded `__dict__` verbatim —
  the constructor only supplies the class.
- **Wavelength**: `Source(voltage=<kV>)` sets it; `voltage=None` keeps
  ray-only behavior bit-for-bit.
- **The scaled wave is one method**: thick bodies are quadratic-index segments
  crossed with the hybrid flatten → cross → rediverge policy. A failure at a
  crossover is fixed in that machinery, not by a one-step Collins/ABCD
  transform (a recorded decision; see {ref}`the sampling
  page <wave-thick-lens-decision>`).
- **Stepping tolerances are relative**: every comparison in the frame-switching
  loops scales with the lengths it compares. An absolute floor (1 pm once) hides
  a focus on a body's exit face as the steps shrink towards it.

## The scaled-wave engine

The full-column wave mode factorizes the field against a geometric reference
frame and switches frames analytically at crossovers. The subtle parts —
where the frame may flatten, how a crossing inside a lens body is recorded,
how a focus exactly on a body's exit face (an immersion objective's sample
plane) is approached, and how a body that ends mid-restoration hands its
marker to the free-space engine — are documented at the code
(`waveoptics.py`) and pinned by tests;
the companion page [Why full-column electron wave propagation breaks
fixed-grid sampling](wave-optics-sampling.md) derives why the fixed-grid mode
cannot do this job and what the scaled factorization buys.

## Aberrations

Axial wave aberrations are Krivanek `C_{n,m}` coefficients on any element
(`aberrations.py`). One declaration drives both paths: the ray side applies
the eikonal kick `(1/k)∇χ` and the wave side the phase `exp(iχ)` — exact to
all orders and wavelength-free by construction, so no element carries
per-aberration code. Screens generalize this: a real-valued screen is a phase
χ; a complex one is a transmission `T` (amplitude and phase, what a
fabricated plate has). A *supplied* screen is stored (nothing can recompute
it); a derivable one is recomputed on demand.

Aberrations attach at three levels: an element's own `aberrations`, a
stand-alone `AberrationScreen` (a zero-thickness plate with an explicit
pupil power), and a `MicroscopeSection`'s `aberrations` — the section case
synthesizes a transient screen at its exit with the section's composite
focal power as the pupil scale. The low-order terms are power changes, not
phase: see [Terminology](terminology.md) for the strength / focal length /
focal power distinctions and the aberration-power split.

They now reach **all four propagation modes**: the ray path applies the
exact eikonal kick, the wave paths carry χ, the covariance mode closes the
kick's moments analytically on Σ, and the frame/ABCD machinery computes the
**aberrated focal surface in closed form** — `focal_surface(method='frame')`
rebuilds each aberrated element's block with its pupil zone's own power
(`Element.zone_power_shift`) and solves the zone ray's crossing analytically.
On a thin lens the frame surface matches the traced one to machine precision.

## Moments, and the closure seam

The covariance mode carries two moments; a nonlinear element needs more.
Rather than hard-code where they come from, the mode splits the beam state
from the assumption used to extend it — `moments.CovarianceBeam` holds
`{mean, covariance, moment_closure}`, and `moments.MomentClosure` is a
one-method interface (`moment(Sigma, indices)`) that a caller can replace.
`GaussianMomentClosure` answers by Wick pairing at any order.

The nonlinear kick reaches the closure as a *polynomial*, not as per-term
algebra: `Element.aberration_monomials` recovers it by sampling the existing
`deflection_at` on the unit circle and solving for the coefficients of a
homogeneous degree-`n` form, which is legitimate precisely because a Krivanek
term of order `n` deflects by a degree-`n` homogeneous polynomial and
therefore carries no length scale of its own. One consequence worth stating:
**every** order the pupil carries is now closed, rotated terms included, and
adding a term to `KRIVANEK_TERMS` reaches this path with no algebra written by
hand.

Three properties this buys, each of which the previous hand-derived C30
closure lacked:

- **Completeness.** Cross-plane terms (`<x δθ_y>`, `<δθ_x δθ_y>`) are computed,
  not dropped. They vanish for a transversely decoupled beam and are
  emphatically not negligible otherwise — through a Larmor-rotating objective
  an astigmatic source produces cross-plane terms as large as the in-plane
  ones.
- **Positive semidefiniteness by construction.** A complete Gaussian closure is
  the exact pushforward of a Gaussian, so `Σ'` is a real covariance for any
  aberration strength. It is *truncation* that breaks PSD, not strength — which
  is the argument against ever shipping a partial closure, and the reason
  `CovarianceBeam.is_positive_semidefinite` exists as a guard on custom ones.
- **A retained mean shift.** An even-order aberration moves the ensemble mean
  by `<δ(r)>` while the centroid ray, which feels `δ(μ)`, does not move at all.
  `propagate_moments` takes the affine terms from an ideal ray and adds the
  aberration's contributions explicitly, so the shift is reported rather than
  absorbed into the width.

**Chromatic** attaches here as the one non-geometric term:
`Element.chromatic_aberration` (`C_c`) with `Source.energy_spread` seeding
`Σ[E,E]`. It is kept out of `aberrations` on purpose — the Krivanek set is a
function of pupil coordinate alone, whereas chromatic couples the pupil to the
energy column, making the kick bilinear and so not matrix-expressible even
though it is a power change. Its covariance term is exact rather than closed,
because the only fourth moment it needs factorizes under the physical
assumption that energy spread is independent of transverse position.

The honest limit is stated where it is measured rather than buried: a cubic
kick leaves excess kurtosis `γ₂ = 27f²`, with `f` the aberration's share of the
angular variance, so there is no regime in which the aberration matters to Σ
but the induced non-Gaussianity does not. `examples/08_covariancePropagation.py`
prints `f` per element and measures the OL1–OL2 interaction residual directly.

## Display Signals

`Microscope.ray_diagram_signal`, `envelope_signal` and
`wave_cross_section_signal` (the first two also on `MicroscopeSection`)
return the data behind rayTEM's matplotlib figures as calibrated sea-eco
Signals, so another viewer can draw them. Poseidon's live model plots are the
first consumer: the sea-pearl host propagates its hosted model and exports
these views on every change.

| view | shape | dimensions | values | markers |
|---|---|---|---|---|
| ray diagram | `[ray, plane_z]` | `ray` index; `plane_z` unstructured, m | transverse position, m; NaN once blocked | section spans; element, `diff` and `image` lines |
| envelope | `[quantity, z]` | `quantity` categorical (`sigma_x`, `sigma_y`, `sigma_xt`, `sigma_yt`); `z` unstructured, m | RMS width; per-row units in metadata `quantity_units` (m, m, rad, rad) | section spans; element lines |
| cross-section | `[x, z]` | `x` uniform, m (600 samples); `z` unstructured, m | `|ψ(x, 0, z)|`, peak-normalized per plane | element, `crossover` and `image` lines |

Design decisions, and why:

- **Derived, never stored.** Each call builds a new Signal from the stored
  result (`rays`/`I`/`R`, `covariance_matrix`, the scaled planes), following
  `notes/eric/PLAN_2026-08-25_derived-signal-properties.md`: the result is
  the storage, and a second copy would only drift from it. They never
  propagate either; a missing result raises a `RuntimeError` that names the
  call to make.
- **Markers come from the stored result, never from a copy of the column.**
  `conjugate_planes()` deep-copies the column for its reference trace, and a
  hosted sea-pearl model cannot be deep-copied: its backend holds the vendor
  transport. So the ray diagram takes its planes from `findPlanes` on the
  rays it plots, exactly as `plot2D` does; the cross-section takes the hybrid
  run's own `crossovers` and `image_planes`; the envelope, whose moments carry
  no trace, marks sections and elements only. A section marks no planes:
  `findPlanes` on its own rays would choose reference rays at the section
  entrance and report the planes of a different object.
- **z is the last axis of every view.** A PLOT-8 `Line` or `Span` marks the
  plot's horizontal axis, so the axis the markers sit on must be the one
  drawn horizontally. This is why the cross-section is `[x, z]`, in the
  orientation the figure has always had.
- **Markers are named `raytem.<kind>.<nnn>.<label>`.** Kinds are `section`,
  `element`, `diff`, `image` and `crossover`; the label is also the
  annotation's `text`. Spans and lines are built by sea-eco's own
  `mark_axis_span` and `mark_axis_value`, so the stored shape is defined in
  one place. They are drafted on a plain metadata holder and attached when the
  Signal is built: marking a live Signal records one edit per mark, which
  turned a 50 kB ray diagram into 1.7 MB of history.
- **One drawing path.** `show(kind="wave-hybrid")` draws the cross-section
  from `wave_cross_section_signal()`, so the figure and the exported data
  cannot drift. The plotted array is bit-identical to the previous
  implementation; image-plane lines moved by at most 2.2e-16 m, because they
  now come from the run's log rather than a fresh trace.
- **Graceful degradation.** Without sea-eco the factories return a
  `seashells._DisplaySignal` with the same data, axes, markers and metadata,
  and `seashells.read_display_signal` reads either form.

Failure modes worth knowing: `findPlanes` only finds planes when the source
launches its reference rays (on-axis and zero-angle members, as the 5×5
grid source does), and otherwise marks none, as `plot2D` does. The
cross-section's `crossovers` and `image_planes` are whatever the last hybrid
run logged, so a later `mode="scaled"` run does not refresh them.

### Provenance and verification

- **Implementation**: `assemblies.py` (`ray_diagram_signal`,
  `envelope_signal`, `wave_cross_section_signal`, `_ray_diagram_arrays`,
  `_stored_plane_markers`, `_wave_cross_section_arrays`) and `seashells.py`
  (`make_ray_diagram_signal`, `make_envelope_signal`,
  `make_wave_cross_section_signal`, `read_display_signal`).
- **Contract**: sea-eco's `nd-plotting` schema, PLOT-8 (persisted
  annotations), as a data producer; see the Schema section below.
- **Tests**: `src/pySEA/rayTEM/tests/test_display_signals.py`. It covers the
  dimensions and units, ghosting, marker counts, section views, `.sea` round
  trips, the no-sea-eco fallback, a column that refuses `deepcopy`, and the
  cross-section against a frozen copy of the old algorithm.
- **Guide**: Propagation Modes, "Plotting a result somewhere other than
  matplotlib".
- **API**: the methods' and factories' docstrings, in the API Reference.

## High-risk seams

- `elements.py` — `columnByName()` and `fix_mat_dims()` are referenced
  everywhere.
- `seashells.py` — the conditional sea-eco import and the reload path.
- `waveoptics.py` — grid centering and the frame-switch engine; focus and
  aperture positions drift if these lose consistency.
- `AS2.py` — talks to a live instrument.

## Schema

rayTEM does not currently own a schema, nor does it formally implement
sea-eco's `pipeline-editor` or `nd-plotting` schemas — its plotting goes
through matplotlib directly and its sea-eco integration is data-level
(Signals in, Signals out) rather than a backend implementation. The display
Signals above are on the "out" side: they carry PLOT-8 `Span`/`Line`
annotations for whichever renderer draws them, which makes rayTEM a producer
of annotated data, not an nd-plotting backend. This section
exists so that omission is a recorded decision; if a rayTEM surface grows a
second implementation, the contract starts in the owning package's schema
first.

## Provenance and verification

- **Implementation entry points**: `elements.py` (elements, screens,
  aberration application), `assemblies.py` (sections, columns, propagation
  drivers, conjugate planes), `waveoptics.py` (paraxial and scaled-Fresnel
  primitives), `aberrations.py` (the Krivanek model), `moments.py` (the
  covariance state and the closure seam), `seashells.py` (serialization
  seam).
- **Focused tests**: `src/pySEA/rayTEM/tests/` — `test_scaled_fresnel.py`
  (wave engine, screens, aberrations, currents),
  `test_eight_configurations.py` (the operating states as executable
  claims), `test_covariance_propagation.py` (the closure against hand-written
  Isserlis, the kick polynomial against `deflection_at` at every order, and
  the aberrated and chromatic covariance updates against Monte-Carlo rays),
  `test_wave_and_envelope.py`, `test_elements_sections_microscopes.py`,
  `test_display_signals.py` (the display Signals and their markers).
- **User guides**: Getting Started, Propagation Modes, Operating the Column.
- **Executable examples**: `examples/01`–`08`, all headless-runnable; 05 and
  07 are cross-method verification scripts, 08 is the covariance resolution
  study.
- **AI-tool artifacts**: the `dev_ai_wiki/raytem` slice (index, layer map,
  method index), refreshed by `pysea-refresh-wiki`.
- **API coverage**: generated from the NumPy-style docstrings that every
  callable in this repository is required to carry (see API Reference).

## Building the docs

```bash
pip install -r docs/requirements.txt
sphinx-build -d docs/_build/doctrees docs docs/_build/html
```

The API Reference is generated from docstrings at build time — there is no
separate regeneration step. A clean build currently emits eleven known
"duplicate object description" warnings, all from classes re-exported across
modules; anything beyond those is a regression. The built HTML is
**committed** under `docs/_build/html/` so the rendered site travels with
the branch — rebuild and commit it alongside any docs or docstring change.
There are no notebooks to execute; the example scripts run headless via
`MPLBACKEND=Agg` and are exercised by the test suite.
