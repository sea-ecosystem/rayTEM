# Plan: 6-, 8- and 12-pole multipoles, and compound windings on one body

**Date:** 2026-12-17 · **TODO:** [TODO_ACTIVE_2026-12-17_multipoles-and-compound-windings.md](TODO_ACTIVE_2026-12-17_multipoles-and-compound-windings.md)
**Asked by:** Eric (2026-12-17): spectrometer lenses (sea-prism's E section) need their controls
and elements in sea-pearl and rayTEM, built like our other multipoles with every propagation
method; 6-, 8- and 12-pole multipoles; and "compound multipoles", where several windings share one
physical body, so their transfer matrices combine.
**Status:** decided (section 0); rayTEM part built (section 0, "As built"). Sections 1 to 6 are the
proposal as first written; where they differ from section 0, section 0 wins.

## 0. Decisions (Eric, 2026-12-17) and what was built

**Decided.**
- One rayTEM `Multipole` element per physical body. Every winding adds into one field; the body
  transports that field once.
- A body is written as a list of winding pole counts with their **physical angles in degrees**, no
  phases: `[4, 4, 2, 2]` at `[0, 45, 0, 90]`. The existing dipole/quad `.ax`/`.ay` pairs are `[n, n]`
  bodies.
- The windings are grouped into **named parts**, each still set on its own (EQ4 to stigmate, ED4 to
  deflect), but never propagated on its own: `E4`'s parts ED4, EQ4, ES4 ... are one body.
- Controls are `focus.ax`/`.ay` and `deflect.ax`/`.ay`, one winding per axis with its own
  calibration (no `focus_2`, which section 4 proposed by mistake).
- Names as sea-prism's README has them: D dipole, Q quadrupole, S sextupole, O octupole,
  DC decapole, DO dodecapole (normal only). L1 to L7 are each one body.
- Built in rayTEM, not imported from sea-prism, with nothing missing against sea-prism's
  `physics.elements.Multipole`: orders 1 to 6 normal and skew, displacement off axis, hard edge and
  soft ends (with their 3D fringe fields, the longitudinal one included), energy dependence.

**As built (rayTEM, branch `claude/project-thread-jn3bkg`).**
- `elements.Multipole(name, position, length, poles, parts, fringe)`; `parts` is
  `{name: {windings, angles, strength, calibration}}`; `set_part(name, strengths)`;
  `coefficients()` gives the summed C_n = K_n + iJ_n. A winding of order n = poles/2, strength s and
  angle theta adds s e^{-in theta} (a dipole -s e^{-i theta}, so it deflects toward its angle as
  `Dipole` does). Field: sea-prism's (`elements.multipole_field`, its own code).
- Linear part (`transfer_matrix`): the summed quad as a rotated `Quadrapole` body (hard edge) or the
  linear field tracked by RK4 (soft ends); the summed dipole as shift/tilt, integrated through the
  quad body. Rays: exact linear map plus (full field tracked with each ray's rigidity minus the linear
  field on the same slices), so integration error in the linear part cancels. Orders 3 to 6 are also
  `aberrations` (C23 to C56 against a unit pupil power) for the moments closure and Collins; waves
  take the summed phase at the body's middle.
- Displacement off axis is rayTEM's existing `alignment`, which every element has.
- Checked (`tests/test_multipole.py`, 33 tests): one winding equals `Quadrapole`/`Dipole` (thin,
  thick, rolled); two quad windings equal one rolled quad; the n >= 3 ray kick is the gradient of the
  wave phase; thick tends to thin; all propagation kinds run; rays agree with sea-prism's Multipole to
  4e-6 to 1.2e-5 of the change (paraxial against direction-cosine kinematics), hard and soft ends,
  energy spread, all six orders; a body survives a `.sea` round trip.
- Schema: a body of one kind keeps its own letter (Eric, 2026-12-17: "keep its own letter"): `CD1` for a
  [2, 2] pair, `EQ4`, `S`; a mixed body, or octupole and up, is `M` (`EM4`). The body says which through
  `Multipole.schema_type_codes`, so `ELEMENT_TYPE_CLASSES` (and its test) are unchanged.
- Not done: a rolled quad still has no per-axis `transfer_block` and no scaled-frame curvature
  (`Multipole` refuses them exactly as `Quadrapole` does); the fixed wave, hybrid ray and Collins
  paths carry it.

## 1. What exists today (checked on `dev`, 2026-12-17)

| Where | What it does |
| --- | --- |
| rayTEM `Dipole` | Identity matrix plus an additive kick (`effective_tilts`); direction from `axis`. |
| rayTEM `Quadrapole` | Thick or thin quad, `K>0` focuses x; `rotation` rolls it (pi/4 = skew). The ray path takes any roll; `transfer_block` (per-axis) and the scaled-wave curvature **raise** for a rolled quad. |
| rayTEM `Element.aberrations` | Krivanek C_{n,m} on any element, applied at every order on the ray, fixed/scaled/hybrid wave and Collins paths (aberrated elements are walked, not contracted). The kick is `deflection_at(x, y, P)`: it needs a **focal power P** to turn height into pupil angle, and returns nothing when P = 0. Thick bodies integrate the kick over 64 Simpson slices through `transfer_block`. |
| rayTEM `schema.py` | `S` = sextupole is reserved; no `Sextupole` class. No letter for octupole or a general multipole. |
| sea-pearl builder | Part kinds: lens, dipole, quadrupole, aperture, detector. A dipole/quad part makes two **windings** (`CD1a`, `CD1b`), each a separate model element linking half of the two-axis control (`CD1.deflect.ax`/`.ay`). |
| sea-pearl notes | `TODO_ACTIVE_2026-12-04_flatten-dipole-quad-groups.md` (open: one two-axis element instead of a/b), Eric 2026-12-10: a/b windings are one physical element, open how to address windings and combine phases and matrices. Board 2026-12-09 (Thomas): `primary_control="deflect"` and abstract names (`CD4`) as scope keys. |
| sea-prism | Registers `E.E<k>` with `ED<k>` (deflect) and `EQ<k>` (focus); its client also knows `S`, `O`, `DC`, `DO` orders that have no element to land on yet. |

Nothing in either repo models a body with several winding orders. The 2026-10 "compound controls"
work is a lens's shift/tilt mapped onto its dipoles, a different thing.

## 2. The physics that decides the design

**Fields add; matrices do not.** Windings on one body share its length and bore, so the body has
one field: the sum of the windings' fields. Writing a winding as order n (n = 1 dipole, 2 quad,
3 hexapole, 4 octupole, 6 dodecapole) with a normal and a skew strength,

    psi(r, phi) = sum_n  r^n * ( a_n cos(n phi) + b_n sin(n phi) ) / n

the ray kick is -grad psi and the wave phase is k * psi (thin), integrated along the body (thick).

What follows from that:

1. **Same order, any number of windings: exact and simple.** The normal and skew windings of one
   order are one multipole of strength sqrt(a_n^2 + b_n^2) rolled by atan2(b_n, a_n)/n. Two quad
   windings on a 12-pole *are* one rotated quad, thick or thin. Two dipole windings are one
   dipole pointing somewhere. No matrix arithmetic is needed, only the vector sum of the
   (calibrated) winding strengths.
2. **Different orders on one body: not a sum of matrices.** A quad's focusing changes the ray height
   inside the body, which changes what the hexapole does there. "Add the transfer matrices" is
   exact only in the thin limit (M_total = I + sum (M_i - I)). For a thick body the linear part
   (dipole + quad, i.e. a combined-function element) is one matrix built from the **summed
   gradient**, and every n >= 3 term rides on it as a distributed kick, which is exactly what
   `Element` already does for thick aberrated lenses (64 Simpson slices through `transfer_block`).
3. **A pole count limits the orders.** A p-pole body can drive orders n <= p/2 cleanly (6-pole:
   1-3; 8-pole: 1-4; 12-pole: 1-3 and 6). Its first parasitic harmonic is p - n; we declare it as
   a known limitation now and model it later, if wanted.
4. **Winding phase convention (to confirm with Eric).** A winding whose current goes as
   cos(n phi - delta) makes the normal multipole at delta = 0 and the skew one at delta = pi/2,
   for every order. Physically that is 45 deg for quads, 90 deg for dipoles, 30 deg for hexapoles.
   Eric's message describes the skew quad as "pi offset" and the dipole pair as "2pi and pi
   offset"; if those phases are measured differently (e.g. over the winding's full 2n pi), the
   element still stores the same thing, but the calibration import must use one convention.

## 3. Proposed rayTEM element: `Multipole` (one physical body)

    Multipole(name, position, length, poles=12, windings=[...], bore=None, aberrations=None)

- `windings`: a list of winding sets, each `{order n, strength (complex a + ib), calibration}`.
  Several sets may share an order (e.g. the two quad sets on a 12-pole); they are summed.
- **Linear part** (`transfer_matrix`, `transfer_block`): from the summed n = 1 kick and the summed
  n = 2 gradient. A pure quad body reproduces `Quadrapole` exactly; a pure dipole body reproduces
  `Dipole`. Thick dipole + quad is a combined-function body, first order.
- **Non-linear part** (n >= 3): a position-space kick and phase. This reuses `Aberrations`' phase
  and gradient (a thin order-n multipole has the C_{n-1,n} form in r instead of theta), not a new
  formula, but it must not depend on focal power: a sextupole has none. So `Multipole` overrides
  the one method that decides *where* the kick acts and supplies r directly. Thick bodies reuse
  the existing 64-slice integration.
- **Every propagation mode** comes from those two declarations, as for every other element:
  `propagate_ray`, `propagate_moments` (linear part; higher orders are not linear, same as an
  aberrated lens today), fixed/scaled/hybrid wave (`phase_shift` = k * psi, plus the quad
  curvature on the scaled path), Collins (linear part contracted, n >= 3 bodies walked, decision
  D2 of 2026-11-09).
- `Dipole` and `Quadrapole` stay, unchanged, so no existing test or scope moves. Multipole is new.
- Gaps found on the way that this needs filled: a **rolled quad** in `transfer_block` and in the
  scaled-wave curvature (both raise today). A compound quad is generally rolled, so this is in
  scope, with a test against the 4x4 ray path.
- Naming (`schema.py`): `S` hexapole/sextupole (already reserved), `O` octupole, `M` a general
  multipole body (`EM1`). A body is named once; its windings are addressed as controls, not as
  elements (section 4).

## 4. sea-pearl: controls and parts

- **One element per body, one two-axis control per winding order**, which is Eric's 2026-12-10
  decision carried to every order: `E.E4.EM4.focus` (n = 2, normal/skew as `.ax`/`.ay`),
  `E.E4.EM4.deflect` (n = 1), `.hexapole` (n = 3), `.octupole` (n = 4). Each control carries its own
  two-axis calibration; the model element reads the calibrated pair as the complex a_n + i b_n.
- A **separately driven winding set** of the same order (Eric's two 45 deg quad windings) is a
  second control of the same order (`.focus` and `.focus_2`, names to settle), each with its own
  calibration, summed by the element.
- New builder part kind `multipole` with `poles` and a winding list; templates in
  `scope_templates`; scope-map and scope-builder **schema intents and fixtures first**.
- This resolves `TODO_ACTIVE_2026-12-04_flatten-dipole-quad-groups.md` for new parts; existing
  a/b dipoles and quads move only by scope upgrade (`U200.sea`, `Krios.sea`, `emulator.sea`), later,
  and only if Eric wants them moved. Primary controls follow the 2026-12-09 board post
  (`deflect` on a dipole body, `focus` on a quad body), and keys stay abstract names (Thomas).
- sea-prism then registers L1-L7 as `EM<k>` bodies with the orders its GIB channels carry
  (D, Q, S, O, DC/DO as further winding sets), replacing the ED/EQ pairs.

## 5. Steps (each with its check)

1. rayTEM: rolled quad in `transfer_block` and scaled curvature. Check: matches the 4x4 ray path
   at several rolls; existing quad tests unchanged.
2. rayTEM: `Multipole` linear part. Check: a quad-only and a dipole-only body equal `Quadrapole`
   and `Dipole` on every propagation mode; two quad windings at 0 and pi/2 equal one rolled quad.
3. rayTEM: n >= 3 kick and phase, thin and thick. Check: thin hexapole kick equals -grad psi; the
   ray kick and the wave phase agree (eikonal check already used for aberrations); thick body
   converges to thin as L -> 0; a body with zero focal power still acts.
4. rayTEM: schema letters, serialization round trip, wiki.
5. sea-pearl: schema intents and fixtures, then the `multipole` part kind, templates, model link,
   emulator route. Check: builder fixture; `test_backend_vendor_neutrality.py`.
6. sea-prism: move E1-E7 to multipole bodies. Check: U200 emulator test, and a screenshot.

## 6. Decision for Eric

How to model windings that share one body:
- **(recommended)** one `Multipole` element per body holding its winding sets; strengths summed per
  order, the body's linear matrix from the summed field, higher orders as distributed kicks.
- keep one element per winding (as `CD1a`/`CD1b` today) and combine matrices: simpler to start,
  but exact only for thin elements and it splits one body's length and field across elements.
