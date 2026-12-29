# Why full-column electron wave propagation breaks fixed-grid sampling

*(rayTEM developer note — a candidate first page for the "Into the SEA-weeds"
developer docs. Numbers below use the `basic_column` template: 200 kV,
λ = 2.508 pm, beam entering the condenser with σₓ = 2.5 µm and σθ = 0.1 mrad.)*

## Context: what `propagate_wave` does

rayTEM's wave mode is a **fixed-grid, split-step paraxial propagator**: the
wavefunction lives on an `N×N` grid of pitch `dx` (the `basic_column` default is
`W = 20 µm`, `N = 256`, so `dx = 78 nm`), lenses/deflectors act as **thin phase
screens** derived from the same 6×6 transfer matrices as ray tracing, and drifts
are **angular-spectrum (Fresnel) FFT steps**. The grid is fixed once at the
source and reused at every plane.

Any sampled representation of a wave has one hard rule: the local phase must
not change by more than π between neighbouring samples — the grid Nyquist limit
`|∂φ/∂x| < π/dx`.

## The two sampling criteria

**1. Drifts (angular spectrum) — cheap.** The free-space transfer function
`H = exp(−i k⊥² Δz / 2k)` is adequately sampled while

```
Δz  ≲  N·dx² / λ
```

For the current grid that is `256 × (78 nm)² / 2.5 pm ≈ 0.62 m` — comfortably
longer than any drift in the column. **Free-space propagation is not the
problem.**

**2. Lenses (phase screens) — the killer.** A lens of focal length `f` imprints
`φ(x) = −k x² / 2f`, whose gradient at the beam edge is `k·x_max/f`. Sampling it
requires

```
dx  <  π f / (k · x_max)        (equivalently  N > W² k / (2π f) )
```

With `k = 2π/λ = 2.5×10¹² rad/m` and `x_max = 10 µm`:

| lens | f | phase gradient `k·x_max/f` | grid Nyquist `π/dx` | required `dx` | required `N` (per side) |
|---|---|---|---|---|---|
| C1 | 45 mm | 5.6×10⁸ rad/m | 4.0×10⁷ rad/m | < 5.6 nm | ≥ 3 500 |
| OL1 | 8 mm | 3.1×10⁹ rad/m | 4.0×10⁷ rad/m | < 1.0 nm | ≥ 20 000 |

The current 256² grid undersamples the lens phase by **14–78×**. An undersampled
phase screen does not degrade gracefully — it aliases, scattering intensity into
spurious diffraction orders, so everything downstream of the first strong lens
is unphysical.

## Why this is fundamental, not an implementation bug

The grid size demanded by a wave calculation is the **space–bandwidth product**
of the field it must carry:

```
N  ≳  (spatial extent) × (angular extent) / λ      (per axis)
```

Because λ at 200 kV is picometres while beams are micrometres wide and
convergence angles are milliradians, this product is enormous for a real
column:

- The **source alone** (±4σ: 20 µm × 0.8 mrad) needs ≈ 6×10³ resolvable cells
  per axis.
- After a strong lens the angular content grows to `x_max/f` (~1 mrad at OL1),
  and the focused spot shrinks toward `λf/W` (~nm) while the field envelope is
  still tens of µm — the same grid must then resolve nm structure over µm
  extents: `N ~ 10⁴–10⁵` per side *per plane*, with the natural feature size
  zooming by ~10⁶ between a crossover and an image plane.
- The beam is also not one wave: with emittance `σₓσθ = 2.5×10⁻¹⁰ m·rad` it
  contains `σₓσθ / (λ/4π) ≈ 1 250` mutually incoherent transverse modes per
  axis. A single coherent field is the wrong object for the full beam in the
  first place — the covariance mode is the correct transport for that.

This is why **no electron-optics code propagates a sampled wavefunction through
a whole column at true scale**. Field practice splits the problem:

- **Column transport** → matrices (rays / Gaussian moments), exactly what
  `propagate_ray` and `propagate_moments` do at any scale.
- **Wave physics** → applied only where λ matters and the field of view is
  small: multislice through the specimen (nm FOV), the aberration function
  χ(q) applied in the **pupil/diffraction plane** (where the support is mrad,
  not µm), probe formation over 10–100 nm windows.

## What is valid in rayTEM's wave mode today

Use the wave mode when both criteria hold on your grid:

1. every drift satisfies `Δz ≲ N·dx²/λ`, and
2. every phase screen satisfies `dx < πf/(k·x_max)` (aperture edges: the mask
   is binary, so criterion 1 near the aperture governs).

In practice: source-plane fields and their Fourier (qx–qy) planes are exact;
short, weak-lens toy columns work end-to-end (the test suite verifies focusing
at `z = f` and Fresnel Gaussian spreading); the realistic `basic_column`
template is valid at the source plane but not through its cm-focal-length
lenses.

## Scaled Fresnel propagation (implemented): `propagate_wave(mode='scaled'|'hybrid')`

The co-moving / scaled-coordinates remedy is now implemented inside the one
wave method: `propagate_wave(..., mode='scaled')` for a single scaled frame and
`mode='hybrid'` for automatic frame switching through crossovers (dispatcher
kinds `"wave-scaled"` / `"wave-hybrid"`). The wave is factored as

```
ψ(x, y, z) = (1/s(z)) · U(ξ, η, τ) · exp[i k (x² + y²) / 2R(z)],
ξ = x/s,  η = y/s,  1/R = s′/s,  τ = ∫ dz′/s²
```

so the reduced field `U` obeys the ordinary paraxial equation in `(ξ, η, τ)`
and is propagated by the *same* angular-spectrum kernel over `Δτ`
(carrier-free). What this buys:

- **Lens phases never touch the grid.** A round lens updates only the
  curvature state, `1/R⁺ = 1/R⁻ − 1/f` (`U⁺ = U⁻`), so the lens-phase
  sampling criterion above disappears entirely — cm-focal-length electron
  lenses are exact.
- **The grid zooms with the beam.** Through a free segment `s` evolves
  linearly, `s(z) = s₀[1 + Δz/R₀]`, and the physical pixel is always
  `Δx = |s|·Δξ`, so a converging beam is followed at constant relative
  resolution. `Δτ = Δz / (s₀²[1 + Δz/R₀])` in closed form (verified against
  the numerical integral in the test suite).
- **Thick elements are exact too, and cost U nothing.** An element with a body
  and a finite strength is a *medium*, not a screen: in the scaled frame it is
  one **segment** whose scale law the frame follows exactly, taking no phase
  screen and no curvature kick. Thin elements (`length == 0`) keep the
  curvature-kick route. This matters: treating a thick lens as *drift L/2 →
  kick → drift L/2* misplaced every crossover on `basic_column` by 422–4808 µm,
  and a thick quadrupole's by 72–2315 µm; the exact segment puts both on the
  ray-traced diffraction planes to **0.0 µm**. A crossover landing *inside* a
  body makes this frame singular; the body switches frames there rather than
  refusing (see **Mid-element frame switching** below).

  ### One closed form for every segment: `Δτ = B / (s₀ · s_L)`

  Each segment obeys `u″ + κu = 0` for a signed curvature `κ` (1/m²), so the
  regime depends on its sign — and a **quadrupole is both at once**, focusing
  one transverse axis and defocusing the other:

  | `κ` | regime | `(A, B)` |
  |---|---|---|
  | `> 0` | focusing (harmonic) | `(cos kL, sin(kL)/k)` |
  | `= 0` | free space | `(1, L)` |
  | `< 0` | defocusing (hyperbolic) | `(cosh kL, sinh(kL)/k)` |

  The obvious implementation is three closed forms for `τ = ∫dz/s²`, one per
  regime, plus their degenerate cases — and that is what the code originally
  had for the focusing case alone, carrying a phase angle `φ` and a
  `Δτ = [tan(kΔz − φ) + tan φ]/(k·C²)` with `C² = s₀² + (u₀/k)²`,
  `tan φ = u₀/(k s₀)`.

  None of that is necessary. For **any** segment whose transfer block has unit
  determinant,

  ```
  Δτ = B / (s₀ · s_L),     s_L = A·s₀ + B·u₀,     u₀ = s₀/R₀
  ```

  where `(A, B)` is the segment's own transfer row. The reason is the
  Wronskian: if `s₁` solves the equation, the second independent solution is
  `s₂ = s₁∫dz/s₁²`, and `det M = 1` fixes the constant, so the integral *is*
  an entry of the transfer matrix. Symplecticity is not a side condition here —
  it is what makes the formula exist.

  Three consequences worth stating plainly:

  - **Free space, harmonic and hyperbolic are one formula, not three.** The
    free-space form `Δτ = Δz/(s₀²[1 + Δz/R₀])` is just `B = Δz`. Adding the
    hyperbolic axis for thick quadrupoles required no new derivation at all.
  - **No branch handling and no `tan` blowups.** The phase-angle form goes
    singular at `kΔz − φ = π/2` even when `s` never vanishes there; `B/(s₀s_L)`
    is finite wherever the physics is, and the only genuine singularity — `s`
    reaching zero — is a real beam crossover, detected separately and per-law
    by `waveoptics.segment_zero`.
  - **The wave path consumes the ray path's own declaration.** `(A, B)` is the
    first row of the block the element already publishes as `transfer_block`
    for ray tracing, which is legitimate precisely because *the frame is a
    reference ray*: `(s, s/R)` transforms exactly as `(h, u)` does. The two
    propagation modes cannot drift apart, because there is only one statement
    of the element's optics.

  Verified against numerical `∫dz/s²` to ~1e-16 in all three regimes
  (`test_segment_delta_tau_closed_form_all_regimes`).

  Because `κ` is declared **per axis**, one propagator
  (`waveoptics.propagate_quadratic_segment_scaled`) serves a thick round lens
  (equal positive curvature) and a thick quadrupole (`+κ`, `−κ`) alike: the two
  axes accumulate different `Δτ`, and the paraxial kernel is separable, so an
  anisotropic `(Δτ_x, Δτ_y)` still costs one transform pair. A defocusing axis
  has **no crossover to find** unless the beam enters converging hard enough to
  reach the axis before the defocusing takes over — `segment_zero` encodes
  exactly that condition (`|u₀/k| > |s₀|`) rather than scanning for it.

- **Larmor rotation is available** (`propagate_wave(..., rotate=True)`): each
  thick lens rotates the field by `−K·L`, the same angle the ray path applies,
  via an exact unitary three-shear Fourier rotation. Off by default because it
  is analytically a no-op for rotationally symmetric fields, where it would
  only add resampling noise. The **element declares the angle** (part of its
  `_scaled_segment()` payload) rather than the propagator deriving it from the
  strength — a quadrupole has no axial field and so declares zero, and a
  rotation on an anisotropic segment is refused outright, since Larmor rotation
  mixes the transverse axes.
- **Non-quadratic phases still apply to U** (dipole tilt, future aberrations —
  *not* the quadrupole saddle, which is purely quadratic per axis and is
  absorbed into `(R_x, R_y)` when thin or carried as a segment when thick),
  evaluated at physical coordinates `x = s·ξ` and
  protected by a per-pixel `|Δχ| < π` sampling guard — stigmator-scale
  strengths pass; over-strong settings fail loudly instead of aliasing.
- **Plotting through the standard `show`.**
  `scope.show(kind='wave-hybrid')` draws the |ψ(x, y=0, z)| cross-section —
  the wave analog of the ray diagram, with element and crossover overlays —
  and `show(kind='wave-hybrid', plane=...)` images one plane (a logged-plane
  index, a z in metres, a named position, or a `scope.crossovers[i]` focal
  plane) by delegating to the reconstructed wavefield Signal's own `.show()`.
  A result's z sampling is one plane per element exit plus the hybrid run's
  frame events, so `show(..., zpts=5e-3)` (or `scope.subdivided(5e-3)`)
  propagates a temporary copy with finer drift steps when a smooth
  cross-section is wanted. Crossovers need no subdivision — see below.
- **Both families of conjugate planes.** A column has two independent
  conjugate families: **diffraction** (back-focal) planes, where rays that
  entered parallel converge, and **image** planes, where rays from one on-axis
  point re-converge. The scaled frame follows exactly one — whichever its seed
  belongs to, which for the usual flat-wavefront seed (`s=1, R=∞`) is the
  diffraction family, so that is what `scope.crossovers` holds.
  `scope.conjugate_planes(axis)` returns **both** in metres (reusing the ray
  side's `findPlanes` convention on a throwaway copy), the cross-section
  annotates the image planes alongside the crossovers, and
  `zpts=scope.conjugate_planes()['image']` logs the image planes exactly for
  reconstruction. Neither family follows from one lens's `f` — the frame's
  accumulated curvature carries the whole upstream system (verified: a
  collimated beam through f=45 mm then f=30 mm at 100 mm spacing puts the
  second diffraction plane at 176 mm, the image of the first crossover, not at
  `z_L2 + f2` = 140 mm).
- **Reconstruction back to physical x, y** at any logged plane:
  `Microscope.wavefield_at(z_or_name, target_dx=..., target_shape=...)`
  (crossover planes included — the back-focal wavefield of each lens)
  returns a standard calibrated wavefield Signal — on the native `|s|·Δξ`
  grid, or band-limited-resampled onto a prescribed grid for an external
  package (e.g. multislice) to consume.

State lives in the sea_eco architecture: `Δξ/Δη` on the ξ/η `Dimension`
calibration, the frame scalars `(s, R, τ)` in metadata (single plane) and as
companion Signals in the `.wave_scaled` `SignalSet` (stacked result, sharing
the plane-z axis with the U stack).

**Crossovers — solved by frame switching (`mode='hybrid'`).** A *frame* is a
factorization choice (s, R, τ); a converging frame is singular where `s → 0`
(the beam crossover) — the reference wavefront collapses to a point while the
diffracted wave stays finite. `propagate_wave(mode='hybrid')` switches frames
automatically (`waveoptics.change_scaled_frame`, the general re-expression of
the same physical wave in another frame): the converging frame **flattens**
where its reference curvature first becomes representable on the shrinking
grid (`|R_flat| = R²/(A·s²)`, a frame invariant with a closed-form split
point), the wave crosses the real focus by ordinary carrier-free Fresnel
propagation — the crossover (back-focal / diffraction) plane is logged and
listed on `Microscope.crossovers` (the focus position is the closed-form
`z_cross = z + |R|`, not a numerical search, so the engine splits its
propagation exactly there and the focal plane is always logged exactly) — and
re-factors onto a diverging frame at
the mirror-image distance past it. One ξ/η calibration serves the entire
column while `s(z)` dips and recovers at each focus; the `basic_column`
template runs source → detector (five crossovers) with energy conserved at
every plane and the physical pixel spanning sub-nm (foci) to µm (detector).
`mode='scaled'` keeps the single-frame behavior (an actionable error before
the crossover); `s_min` remains as a backstop guard. Switch planes and the
frame-change sampling guard are measured at the **beam's support** (the
bounding half-width where |U| > 10⁻⁶·max), not the grid edge — phase applied
where the field is essentially zero is harmless, so a beam smaller than its
grid flattens earlier (larger s, larger pixels) and padded grids cannot trip
the backstop. A `crossover='jump'` policy is also available (direct
converging → diverging mirror frame change, no flat window); measured on the
electron-scale column it rides the converging frame twice as deep and loses
the beam when the focal structure (Airy/s in ξ) outruns the field of view, so
`'flat'` stays the default — use `'jump'` only for mild crossovers.

**Apertures are sampled alias-free.** The physical model stays the sharp disk
Θ(a−r) (Fresnel edge diffraction is real and kept); the grid holds its
**band-limited projection**, synthesized from the analytic J₁ spectrum
(`waveoptics.bandlimited_disk`), so the edge's above-Nyquist content no longer
folds back and propagates as a spurious axis-aligned "gridding" texture.
Mid-column `Aperture` masks use the 1-pixel area-coverage edge for the same
reason (`antialias=False` restores binary masks). The second half of that
texture was periodic-FFT wraparound of the edge halo: free segments now carry
an **absorbing boundary** (`absorb=0.1` margin, raised-cosine window applied
between τ sub-steps) — electrons that diffract out of the modeled field of
view are removed, as they are physically lost from the beam, so total |U|²
honestly decreases by what leaves. The window is **radially symmetric** (it
ends at the inscribed circle): a square window clips the halo anisotropically
— corners √2 farther out than edges — and the fourfold-modulated surviving
halo interferes back into the beam as a pixel-axis-aligned fringe pattern at
every downstream plane (fourfold harmonic c4 ≈ 1e-3 square vs ≈ 0 radial at
the basic_column sample and detector; only the isotropic concentric Fresnel
rings remain).

**Anisotropic frames (s_x ≠ s_y).** The frame generalizes per axis,
`ψ = (s_x s_y)^{-1/2}·U(x/s_x, y/s_y)·exp[ik(x²/2R_x + y²/2R_y)]`, so a
**quadrupole absorbs its (P, −P) powers into (R_x, R_y)** exactly like a
round lens absorbs one power into R — no saddle phase screen, no sampling
limit, arbitrarily strong stigmators run. Each axis flattens, crosses, and
re-diverges at its own **line focus** (hybrid tags `flatten-x`,
`crossover-y`, …; both listed on `Microscope.crossovers`), the seam stores
per-axis metadata (`s_x`/`s_y`, `R_x_m`/`R_y_m`, `tau_x`/`tau_y`) and
per-axis SignalSet companions only when the axes differ, and reconstruction
uses rectangular native pixels (dx = |s_x|Δξ, dy = |s_y|Δη). Frame
quantities travel as scalars wherever the axes agree, so round-lens columns
keep their scalar state and outputs bit-for-bit.

### Both conjugate families, from one wave run

A scaled frame **is** a reference ray, `(h, u) = (s, s/R)`. That is what makes
the frame's `s → 0` a physically meaningful plane — but it also means a run
finds only the conjugate family its **seed** belongs to:

| seed | `s(z) ∝` | `s = 0` is |
|---|---|---|
| flat (parallel illumination) | `A(z)` | a **diffraction** / back-focal plane |
| point (divergent from a point) | `B(z)` | an **image** plane |

The usual source is flat, so a hybrid run logs back-focal planes and never
crosses the image planes at all. The tempting fix is a second "shadow" frame
tracked alongside the real one — but the missing family is just the other
column of the same transfer matrix, which `_accumulate_blocks` already
accumulates for `conjugate_planes`. Adding a shadow frame would be a second
implementation of that walk, free to drift from the first. So instead the run
asks `conjugate_planes` for both families and logs a wavefield at each plane it
did not already produce, tagged `image-x` / `image-y`; `Microscope.image_planes`
and `.diffraction_planes` carry both, per axis.

Reaching a plane the run did not log is exact, not approximate.
`Microscope._scaled_plane_at(z)` returns the logged plane when one is there and
otherwise advances the nearest upstream plane through the intervening free
space — closed form for a scaled free segment. It **refuses** when an element
lies in between, naming it and pointing at `subdivided()`: carrying a field
through an element means running that element's optics, which is the engine's
job, not a query's. Whether a stretch is free is asked of the optics rather
than the type — an element is transparent exactly when its own transfer block
equals `[[1, L], [0, 1]]` on both axes, so drifts, fiducials and zero-strength
lenses are all free without this layer knowing any element class.

This also closed a silent trap: `wavefield_at(z)` previously snapped to the
nearest logged plane, so asking for the field at an image plane returned a
*different* plane with no warning.

**Plane positions are analytical.** They come from accumulating transfer
blocks and solving `A = 0` / `B = 0` — no grid, no propagation, no sampling
parameters. Nothing in this section can move a plane; propagation only supplies
the *field* at one.

Verified: the diffraction family matches the frame's own crossovers exactly;
`B = -2.1e-17` at the logged image plane (`B = 0` is the definition of one);
and the advance reproduces an independent engine path — the same column cut at
that z — to 8.7e-16.

One caveat, about the reconstructed **field** and not about plane locations:
with `absorb > 0` those two routes differ by ~2.8e-3, because the absorber is
inherently path dependent — one long sub-stepped segment windows the escaping
halo differently than two short ones. That is the absorber modelling real loss,
not an error in the advance, but it does mean *field* comparisons between
differently-cut columns should run at `absorb = 0`. Plane positions are
unaffected either way.

### Mid-element frame switching

A crossover can fall **inside** an element body. The scaled frame is singular
there, and for a long time the engine only switched frames in free segments, so
the exact traversal simply refused. What the free engine did instead was worse
than refusing: it flattened *around* the body and recorded the crossover as
`z + |R|`, which extrapolates straight through the element as though it were
empty — reporting the plane in the wrong place, silently.

A body now runs the same flatten → cross → rediverge policy using **its own
law** (`propagate_quadratic_segment_hybrid`). Three things differ from free
space, all because a focusing medium keeps bending the frame:

- **A flat frame does not stay flat.** The medium re-converges it immediately,
  so the flatten criterion would re-fire every step and the axis would never
  cross. It is suppressed while that axis has a crossover pending.
- **The crossing is not at `z + |R|`.** It is found with the body's law while
  inside it and straight-line past it (`_crossing_from`).
- **The rediverge cannot require a flat frame, and cannot use `R = d`.** By the
  time the frame reaches the crossing the medium has already re-curved it, and
  a ray that crossed at `z_c` has curvature `B(d)/D(d)` of the *medium* at
  distance `d` past it — which reduces to the familiar `d` only when `κ = 0`.

Restoring the ray matters as much as logging the plane: without the rediverge,
every plane *downstream* of the in-body crossing is wrong too. On `basic_column`
with a point object at −500 mm, whose second image plane (320.474 mm) sits
inside C3's body (0.320–0.340):

| image plane | before | after |
|---|---|---|
| 1 | 0.000 nm | 0.000 nm |
| 2 (inside C3) | **99 mm** | 20 nm |
| 3 | 594 µm | 0.058 nm |
| 4 | 99 µm | 0.011 nm |
| 5 | 234 µm | 0.026 nm |

The common case is untouched by construction: with no interior zero and no
pending marker the traversal is a single exact call, bit-identical to before, so
ordinary thick lenses and quadrupoles are unaffected — flat-seeded runs still
put all five diffraction planes at 0.000 µm.

**Remaining, and different in kind:** the 20 nm on plane 2 is the *free* engine
flattening at 0.314916, just before C3, and recording `z + |R|` — the same
straight-through extrapolation, now on the other side of the boundary. Closing
it needs the engine to know what optics lie downstream of the flatten, which it
cannot see from inside a free segment. 20 nm in 320 mm is 6 parts in 10⁸, so it
is documented rather than chased.

(wave-exit-face-focus)=
### A focus on a body's exit face (immersion objectives)

The hardest case for frame switching is not a crossing in the middle of a body
but one **on its exit face**. It is also the physically normal case for a
probe-forming objective: the specimen sits inside the lens field, and when the
pre-field is modelled as a half lens (a uniform body with `KL = π/2`, block
`[[0, f], [−1/f, 0]]`, `f = 2L/π`) a parallel beam at its entrance focuses
exactly on its exit face. The sea-pearl emulator column is built this way: the
angle crossover sits on OL1's entrance, the sample on its exit, and OL2 is the
mirrored half lens behind the sample.

The engine handles it with the same policy as an interior crossing. While
looking for a zero, the hybrid asks `segment_zero` about `dz·(1 + 10⁻⁶)` rather
than `dz`, so a zero exactly on the face counts as interior. The body is then
approached by halving steps, and flattened once the frame's curvature can be
sampled. How close to the face that happens depends on the field's extent: on
the test's bare 2 mm half lens (38 µm pupil, a 4.87 pm wavelength) it is 30 nm
before the face, with `s` at 2×10⁻⁵ of its entrance value. On the emulator column
(200 kV, 30 mrad) it is 2 nm, at 1.5×10⁻⁶. The crossover is
logged on the face and the frame rediverges past it. `wavefield_at('sample')`
returns the probe; a plane strictly inside the body is refused, as everywhere
else.

**Tolerances are relative, never floored.** This case broke once, on a
1 pm *absolute* floor in `segment_zero` (`1e-12 · max(dz, 1)`). Halving towards
the face shrinks the remaining length geometrically. Once less than 1 µm
remained, the relative look-ahead margin (`10⁻⁶ · dz`) fell inside the floor,
the face zero stopped being "seen", and the next step took the whole remainder
onto the singularity. There τ = ∫dz/s² is unbounded, so the result was
`Δτ ≈ 10¹³`. With `absorb > 0` that meant about 10¹² absorber sub-steps, which
looked like a hang. With `absorb = 0` it finished, with a degenerate frame
(`s` ≈ 10⁻¹⁸) and energy piled at the grid edge.

`propagate_quadratic_segment_hybrid`'s own `tol` had already lost an absolute
`+ 1.0` term for the same reason. Any new comparison in the stepping loops
must scale with the lengths it compares. A fixed floor works until the
step it guards becomes the step that resolves a focus.

Symptoms worth recognising as this class of bug rather than as a sampling
problem:
- a single logged step with `Δτ` many orders larger than its neighbours;
- `|s|` near machine epsilon on the plane after a crossover;
- a run that stalls only when the absorber is on.

Pinned by `test_half_lens_focuses_onto_its_exit_face`: it checks the Airy
first zero `0.61 λ/α` with the absorber off and on, energy conservation, and
that no step is singular.

(wave-thick-lens-decision)=
### Design decision: thick lenses stay segments, not one-step integrals

When a crossing inside a body misbehaves, it is tempting to replace the body
with a closed-form one-step transform. The Collins diffraction integral is
`chirp · scaled FFT · chirp`, built from the body's ABCD block; for a
quarter-period lens it is a plain Fourier transform. **Inside the scaled
wave this has been decided against and should not be reintroduced.** The
scaled-Fresnel plan
(`notes/eric/PLAN_2026-08-19_scaled-fresnel-wave.md`) rejected an earlier
pilot-Gaussian/ABCD design in favour of the pure phase factorization, for
these reasons:

- The thick lens is already exact in this method: a quadratic-index segment
  whose frame advances by the body's own `cos`/`sin` law while `U` propagates
  over the segment's `Δτ`. A Collins step adds no physics. It replaces the
  engine's bookkeeping with a second, parallel one.
- A one-step transform has no interior. It logs no flatten, crossover or
  rediverge planes, carries no absorber, and gives the per-element
  `phase_shift` and Larmor-rotation contracts no place to act inside the body.
  It also fixes the output pixel at `λB/extent` instead of letting the frame
  choose it.
- The failures it would "fix" have been bugs in the frame switch (stale
  crossover markers, the exit-face floor above), and each was cheaper to fix
  there, with a test, than to route around.

**Collins as its own mode (Eric, 2026-11-06).** The emulator needs the exit
wave at its camera, through every post-specimen lens, on each frame. In the
scaled frame a run contracts only between crossovers, and nearly every lens
makes one, so contraction there would barely shorten the walk. Collins steps
compose across crossovers, so Collins became a separate, fifth propagation
mode, `propagate_wave_collins` (`collins.py`), with contracted
`CollinsTransfer`s. It does not enter the scaled wave: the walker above, its
segments and its frame switches are unchanged, and a failure there is still
fixed there. Collins answers a different question, the wave at a chosen plane
with no interior. It handles what the scaled frame cannot carry: a rotated
quadrupole, Larmor rotation of an astigmatic beam. It chooses its output
pixel by sampling (a near form keeps `L → A·L`, a far form gives
`λB/extent`, a mixed form decides per axis), so `B = 0` (an image plane) is
the easy case, not a degenerate one.

**Aberrations in Collins: walked, not folded (Eric, 2026-11-09, decision D2).**
An aberration is a non-quadratic phase, so a Collins step cannot hold it, and
moving it to a run's end (folding it to an equivalent screen elsewhere) would
lose where along the column it originates. An aberrated element ends the run
and is walked: its screen at a thin element's plane, or `MEDIUM_SLICES`
distributed shares between half-slab Collins steps in a thick body, each at
the local ray height (`CollinsTransfer._walk`). Checked against the fixed path
(thin lens, 0.3 % of the peak) and the hybrid walker (thick lens at its focus,
4-8 % L1, the walker's resampling, while C30 changes the image by 33-110 %).

## Other remedies (roadmap)

1. **Collins / ABCD Gaussian-mode transport (grid-free, exact).** Propagate the
   complex beam parameter `1/q = 1/R − i λ/(π w²)` through the *same* transfer
   matrices via `q' = (A q + B)/(C q + D)`. No grid → no sampling limit; yields
   `w(z)`, wavefront curvature `R(z)`, Gouy phase, and the full complex Gaussian
   field analytically at any plane. Note what it adds over the existing modes:
   rays and covariance are λ-free (a covariance beam seeded at the diffraction
   limit `σₓσθ = λ/4π` reproduces the Gaussian **widths** exactly, but carries no
   phase); the q-parameter adds the wave content — curvature, Gouy phase,
   complex field — while remaining exact in any linear paraxial system.
   (Tracked as GitHub issue #1.)
2. **Hybrid transport (the field-standard pattern).** Use matrices for the
   column, and attach sampled-wave patches only at planes of interest — e.g.
   apply the aberration phase in the diffraction plane and a wave calculation
   across the specimen window.

## References

- Collins, S. A., "Lens-System Diffraction Integral Written in Terms of Matrix
  Optics," *J. Opt. Soc. Am.* **60**, 1168 (1970).
- Siegman, A. E., *Lasers*, ch. 20 (ABCD law for Gaussian beams).
- Goodman, J. W., *Introduction to Fourier Optics*, ch. 5 (sampling of
  quadratic phases and the space–bandwidth product).
- Matsushima, K. & Shimobaba, T., "Band-limited angular spectrum method,"
  *Opt. Express* **17**, 19662 (2009) (the drift criterion).
- Sziklas, E. A. & Siegman, A. E., "Mode calculations in unstable resonators
  with flowing saturable gain. 2: Fast Fourier transform method,"
  *Appl. Opt.* **14**, 1874 (1975) (the coordinate-scaling transform behind
  `propagate_wave(mode='scaled'|'hybrid')`).

## SEA Bloch exit waves and array backends

sea-scatter supplies complex SEA wave channels on a physical lattice. Use the
column's `collins_transfer("sample", "CCD").apply(wave)` for every channel and
sum **intensities** after the optical transform. Each wave carries its outgoing
wavelength, including energy gain/loss; the supplied ray maps stay the user's
maps and do not acquire inferred magnetic chromatic corrections.

Supported Collins FFT transforms, apertures and detector sampling preserve
Torch complex fields through sea-eco's backend. Small geometry arrays remain
CPU metadata. A mixed rotated transform requiring cubic resampling raises an
explicit capability error on Torch. NumPy retains the established SciPy path.

Column JSON saving accepts current flat sea-eco provenance and legacy
payload-wrapped provenance. `.sea` remains the full scientific interchange.
