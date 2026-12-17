"""``Multipole``: one physical body, several named windings, transported as one element.

What these check, in the order the plan lists them
(``notes/eric/PLAN_2026-12-17_multipoles-and-compound-windings.md``):

- a body of one winding is exactly the single-winding element it replaces
  (:class:`Quadrapole`, rolled or not; :class:`Dipole`);
- two windings of one order make one rolled multipole of that order;
- the higher orders carry the same sign on the ray and wave paths
  (the ray kick is :math:`k^{-1}\\nabla\\chi` of the wave screen);
- every propagation mode runs a body through a section;
- the rays agree with sea-prism's ``Multipole``, hard-edged and soft-ended,
  with energy spread (skipped when sea-prism is not installed);
- a body survives a ``.sea`` round trip with its parts.
"""

import numpy as np
import pytest

from pySEA.rayTEM import Dipole, Drift, MicroscopeSection, Quadrapole, Source
from pySEA.rayTEM.elements import Multipole, columnByName, multipole_field

E0 = 200e3


def _rays(n=25, scale=1e-4, E=None, seed=3):
	"""Return a random ray table of ``n`` small rays (metres, radians), all at ``E0`` unless given."""
	rng = np.random.default_rng(seed)
	r = np.zeros((n, 6))
	r[:, [0, 1, 2, 3]] = rng.normal(scale=scale, size=(n, 4))
	r[:, columnByName("E")] = E0 if E is None else E
	return r


def _body(length=0.03, fringe=0.0, poles=12, **parts):
	"""Return a Multipole of the given parts, each ``(windings, angles, strengths)``."""
	spec = {k: {"windings": w, "angles": a, "strength": s} for k, (w, a, s) in parts.items()}
	return Multipole("EM1", length=length, poles=poles, parts=spec, fringe=fringe)


# --- one winding is the element it replaces -----------------------------------------------

@pytest.mark.parametrize("length", [0.0, 0.03])
@pytest.mark.parametrize("angle", [0.0, 45.0, 30.0])
def test_one_quadrupole_winding_is_a_quadrapole(length, angle):
	K2 = 400.0 if length else 12.0		# 1/m^2 (thick) or 1/m (thin, integrated)
	body = _body(length=length, Q=([4], [angle], [K2]))
	quad = Quadrapole(length=length, strength=np.sqrt(K2), rotation=np.radians(angle))
	assert np.allclose(body.transfer_matrix(), quad.transfer_matrix(), atol=1e-12)
	r = _rays()
	assert np.allclose(body.propagate_ray(r), quad.propagate_ray(r), rtol=0, atol=1e-11)


def test_a_negative_quadrupole_winding_focuses_y():
	body = _body(Q=([4], [0.0], [-400.0]))
	quad = Quadrapole(length=0.03, strength=-20.0)
	assert np.allclose(body.transfer_matrix(), quad.transfer_matrix(), atol=1e-12)


@pytest.mark.parametrize("length", [0.0, 0.03])
@pytest.mark.parametrize("angle", [0.0, 90.0, 30.0])
def test_one_dipole_winding_is_a_dipole(length, angle):
	K = 2e-3
	body = _body(length=length, D=([2], [angle], [K]))
	dip = Dipole(length=length, strength=K, axis=np.radians(angle))
	r = _rays()
	assert np.allclose(body.propagate_ray(r), dip.propagate_ray(r), rtol=0, atol=1e-12)


# --- windings sum into one field --------------------------------------------------------

def test_two_quadrupole_windings_are_one_rolled_quadrupole():
	body = _body(Q=([4, 4], [0.0, 45.0], [300.0, 100.0]))
	C2 = 300.0 + 100.0 * np.exp(-2j * np.radians(45.0))
	quad = Quadrapole(length=0.03, strength=np.sqrt(abs(C2)), rotation=-np.angle(C2) / 2)
	assert np.allclose(body.transfer_matrix(), quad.transfer_matrix(), atol=1e-12)
	r = _rays()
	assert np.allclose(body.propagate_ray(r), quad.propagate_ray(r), atol=1e-11)


def test_parts_are_set_by_name_and_transport_as_one():
	body = _body(EQ=([4, 4], [0.0, 45.0], [0.0, 0.0]), ED=([2, 2], [0.0, 90.0], [0.0, 0.0]))
	body.set_part("EQ", [300.0, 100.0])
	body.set_part("ED", [1e-3, -2e-3])
	assert set(body.coefficients()) == {1, 2}
	merged = _body(ALL=([4, 4, 2, 2], [0.0, 45.0, 0.0, 90.0], [300.0, 100.0, 1e-3, -2e-3]))
	r = _rays()
	assert np.allclose(body.propagate_ray(r), merged.propagate_ray(r), atol=1e-14)
	with pytest.raises(ValueError):
		body.set_part("EQ", [1.0])


def test_a_dipole_through_a_quadrupole_is_steered_inside_the_body():
	# the summed dipole acts all along the body, so a quad changes where it sends the axis
	body = _body(Q=([4], [0.0], [400.0]), D=([2], [0.0], [2e-3]))
	axial = np.zeros((1, 6)) ; axial[0, columnByName("E")] = E0
	out = body.propagate_ray(axial)[0]
	alone = _body(D=([2], [0.0], [2e-3])).propagate_ray(axial)[0]
	assert out[columnByName("x")] != pytest.approx(alone[columnByName("x")], rel=1e-3)
	assert body.aberration_kick(axial) is None		# the matrix and its offsets carry it all


def test_a_winding_the_body_cannot_carry_is_refused():
	with pytest.raises(ValueError, match="does not fit"):
		_body(poles=8, S=([12], [0.0], [1.0]))
	with pytest.raises(ValueError, match="even"):
		_body(S=([5], [0.0], [1.0]))


# --- higher orders: same sign on the ray and wave paths -----------------------------------

@pytest.mark.parametrize("poles,angle", [(6, 0.0), (6, 10.0), (8, 0.0), (10, 7.0), (12, 0.0)])
def test_thin_higher_order_kick_is_the_gradient_of_the_wave_phase(poles, angle):
	n = poles // 2
	body = _body(length=0.0, H=([poles], [angle], [3.0 * 10 ** (2 * n)]))
	ab = body.aberrations
	assert ab
	X = np.array([3e-4, -1e-4, 2e-4]) ; Y = np.array([1e-4, 2.5e-4, -3e-4])
	dthx, dthy = ab.deflection_at(X, Y, body.pupil_power)
	bx, by, _ = multipole_field(X, Y, body.coefficients())
	assert np.allclose(dthx, -by, rtol=1e-9)
	assert np.allclose(dthy, bx, rtol=1e-9)


def test_suspended_aberrations_drop_the_higher_orders_from_the_rays():
	from pySEA.rayTEM.elements import suspended_aberrations
	body = _body(Q=([4], [0.0], [400.0]), S=([6], [0.0], [5e4]))
	r = _rays(scale=3e-4)
	with suspended_aberrations([body]):
		lin = body.propagate_ray(r)
	quad = Quadrapole(length=0.03, strength=20.0)
	assert np.allclose(lin, quad.propagate_ray(r), atol=1e-11)
	assert not np.allclose(body.propagate_ray(r), lin, atol=1e-11)


def test_a_thick_body_tends_to_the_thin_one():
	r = _rays(scale=3e-4)
	K3 = 2e5
	thin = _body(length=0.0, S=([6], [0.0], [K3 * 1e-4]), Q=([4], [0.0], [50.0 * 1e-4]))
	thick = _body(length=1e-4, S=([6], [0.0], [K3]), Q=([4], [0.0], [50.0]))
	d = thick.propagate_ray(r) - thin.propagate_ray(r)
	for c in ("xt", "yt"):
		kick = np.abs(thin.propagate_ray(r)[:, columnByName(c)] - r[:, columnByName(c)]).max()
		assert np.abs(d[:, columnByName(c)]).max() < 1e-3 * kick


# --- every propagation mode carries a body --------------------------------------------------

def _section(body):
	"""Return a small section around ``body`` with a 200 kV source."""
	return MicroscopeSection(elements=[
		Source(voltage=200, size=(1e-6, 1e-6), np_xy=(3, 3), angle=(1e-3, 1e-3), na_xy=(3, 3),
			   wave_shape=(64, 64), wave_extent=64 * 0.5e-6, wave_kind="gaussian"),
		Drift(length=1e-3), body, Drift(length=2e-3)])


@pytest.mark.parametrize("kind", ["ray", "moments", "wave"])
def test_every_propagation_kind_runs(kind):
	body = _body(Q=([4, 4], [0.0, 45.0], [300.0, 50.0]), D=([2], [0.0], [1e-4]), O=([8], [0.0], [1e9]))
	out = _section(body).propagate(kind=kind)
	assert out is not None


def test_the_collins_wave_carries_a_body():
	from pySEA.rayTEM import Microscope
	from pySEA.rayTEM.seashells import read_collins_wavefield
	body = _body(Q=([4, 4], [0.0, 45.0], [300.0, 50.0]), S=([6], [0.0], [1e5]))
	mic = Microscope(sections=[_section(body)])
	out = read_collins_wavefield(mic.propagate_wave_collins())
	assert np.isfinite(out[0]).all()


def test_the_scaled_wave_carries_an_unrolled_body_and_refuses_a_rolled_one():
	unrolled = _body(length=0.0, Q=([4], [0.0], [2.0]), S=([6], [0.0], [1e3]))
	_section(unrolled).propagate_wave(mode="scaled")
	rolled = _body(length=0.0, Q=([4, 4], [0.0, 45.0], [2.0, 1.0]))
	with pytest.raises(NotImplementedError, match="rolled"):
		_section(rolled).propagate_wave(mode="scaled")


def test_fixed_wave_quadrupole_body_matches_a_quadrapole():
	from pySEA.rayTEM.seashells import read_wavefield
	a = read_wavefield(_section(_body(length=0.0, Q=([4], [30.0], [4.0]))).propagate_wave())[0]
	b = read_wavefield(_section(Quadrapole(length=0.0, strength=2.0, rotation=np.radians(30.0))).propagate_wave())[0]
	assert np.allclose(a[-1], b[-1], atol=1e-10)


# --- against sea-prism's Multipole ----------------------------------------------------------

def _prism_track(element, rays, delta):
	"""Track each ray through a sea-prism element; returns (n, 4) exit (x, xt, y, yt)."""
	out = []
	for r, d in zip(rays, delta):
		s = element.track([r[0], r[1], r[2], r[3], 0.0, d])
		out.append([s[0], s[1], s[2], s[3]])
	return np.array(out)


def _prism_coefficients(body):
	"""The sea-prism (normal, skew) lists of a rayTEM body's integrated-free strengths."""
	normal, skew = [0.0] * 6, [0.0] * 6
	for n, c in body.coefficients().items():
		normal[n - 1], skew[n - 1] = float(c.real), float(c.imag)
	return normal, skew


@pytest.mark.parametrize("fringe", [0.0, 4e-3])
def test_rays_agree_with_sea_prism(fringe):
	physics = pytest.importorskip("pySEA.sea_prism.physics.elements")
	body = _body(fringe=fringe, Q=([4, 4], [0.0, 45.0], [300.0, 80.0]), D=([2, 2], [0.0, 90.0], [1e-3, 5e-4]),
				 S=([6], [10.0], [2e5]), O=([8], [0.0], [3e8]), DC=([10], [0.0], [1e12]), DO=([12], [0.0], [1e15]))
	normal, skew = _prism_coefficients(body)
	prism = physics.Multipole("EM1", 0.03, normal=normal, skew=skew, fringe=fringe, slices=400)
	E = E0 * (1 + np.linspace(-1e-4, 1e-4, 25))
	r = _rays(scale=2e-4, E=E)
	Em = E.mean()
	m = 510998.95
	delta = (E - Em) / Em * (Em + m) / (Em + 2 * m)
	ours = body.propagate_ray(r)[:, [0, 1, 2, 3]]
	theirs = _prism_track(prism, r, delta)
	scale = np.abs(theirs - r[:, [0, 1, 2, 3]]).max(axis=0)
	# measured 2026-12-17: 4e-6 to 1.2e-5 of the change, the paraxial-slope
	# (rayTEM) against direction-cosine (sea-prism) kinematics at 2.5 mrad
	error = np.abs(ours - theirs).max(axis=0)
	assert np.all(error < 1e-4 * scale)
	# and the higher orders and energy spread are well above that, so they are what agrees
	from pySEA.rayTEM.elements import suspended_aberrations
	mono = r.copy() ; mono[:, columnByName("E")] = E0
	with suspended_aberrations([body]):
		linear = body.propagate_ray(mono)[:, [0, 1, 2, 3]]
	assert np.all(np.abs(linear - theirs).max(axis=0) > 20 * error)


# --- persistence ----------------------------------------------------------------------------

def test_a_body_survives_a_sea_round_trip(tmp_path):
	from pySEA.rayTEM import Microscope
	from pySEA.rayTEM.seashells import sea_available
	if not sea_available:
		pytest.skip("sea_eco is not installed, so there is nothing to round trip")
	body = _body(fringe=2e-3, EQ=([4, 4], [0.0, 45.0], [300.0, 80.0]), ES=([6], [0.0], [2e5]))
	column = Microscope(name="c", sections=[MicroscopeSection(name="E", elements=[Drift(length=1e-3), body])])
	target = str(tmp_path / "column.sea")
	column.to_sea(target)
	back = Microscope()
	back.from_sea(target)
	again = [e for e in back.sections[0].elements if type(e).__name__ == "Multipole"][0]
	assert sorted(again.parts.keys()) == sorted(body.parts.keys())
	assert again.fringe == body.fringe and again.poles == body.poles
	r = _rays()
	assert np.allclose(again.propagate_ray(r), body.propagate_ray(r), atol=1e-15)
	again.set_part("EQ", [10.0, 0.0])
	assert again.coefficients()[2] == pytest.approx(10.0)


# --- schema letter ----------------------------------------------------------------------------

@pytest.mark.parametrize("windings,letter", [([2, 2], "D"), ([4, 4], "Q"), ([6], "S"), ([8], "M"),
											 ([4, 4, 2, 2], "M")])
def test_a_body_of_one_kind_keeps_its_own_letter(windings, letter):
	from pySEA.rayTEM.schema import element_type_codes_for
	body = Multipole(parts={"p": {"windings": windings, "angles": [0.0] * len(windings)}})
	assert element_type_codes_for(body) == (letter,)
	assert element_type_codes_for(Multipole) == ("M",)


@pytest.mark.parametrize("name,windings,ok", [("CD1", [2, 2], True), ("CQ1", [2, 2], False),
											  ("EM4", [4, 4, 2, 2], True), ("EQ4", [4, 4, 2, 2], False)])
def test_a_body_name_is_checked_against_its_windings(name, windings, ok):
	from pySEA.rayTEM.schema import validate_element_name
	body = Multipole(name=name, parts={"p": {"windings": windings, "angles": [0.0] * len(windings)}})
	assert (validate_element_name(name, element=body) == []) is ok
