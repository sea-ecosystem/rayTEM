"""Paraxial scalar wave-optics primitives for rayTEM.

This module holds the backend-neutral numerical core of the wave-optics
propagation mode: initial-field builders, free-space (angular-spectrum)
propagation, and the pointwise phase/mask operators for lenses, quadrupoles,
dipoles, and apertures. All functions operate on plain complex ``numpy`` arrays
and metre-based sampling; the sea_eco ``Signal`` wrapping (calibration +
serialization) lives in :mod:`seashells`, and the orchestration (reading a
wavefield, applying an element, re-wrapping) lives in :mod:`elements`.

Related
-------
seashells.make_wavefield_signal : Wrap an array as a calibrated wavefield Signal.
elements.Element.propagate_wave : Applies these operators per element.

Notes
-----
Everything here is paraxial (small-angle). Free-space propagation uses the
Fresnel (paraxial) form of the angular-spectrum transfer function, which
preserves the transverse sampling grid across propagation — this is what lets a
whole z-stack of wavefields share one calibrated ``(x, y)`` grid.
"""

from __future__ import annotations

import numpy as np
from collections.abc import Sequence

from .seashells import array_backend, as_ndarray


def transverse_coordinates(shape: tuple, dx: float, dy: float) -> tuple:
	"""Centered real-space coordinate grids for a wavefield.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx : float
		Sample spacing along x (metres).
	dy : float
		Sample spacing along y (metres).

	Returns
	-------
	tuple of np.ndarray
		``(X, Y)`` coordinate arrays, each of shape ``(ny, nx)``, with the
		origin at index ``(ny//2, nx//2)``.
	"""
	ny, nx = shape
	x = (np.arange(nx) - nx // 2) * dx
	y = (np.arange(ny) - ny // 2) * dy
	return np.meshgrid(x, y)


def plane_wave(shape: tuple) -> np.ndarray:
	"""Build a unit-amplitude plane wave (uniform field).

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.

	Returns
	-------
	np.ndarray
		Complex field of ones, shape ``(ny, nx)``.
	"""
	return np.ones(shape, dtype=complex)


def gaussian_field(shape: tuple, dx: float, dy: float,
				   sigma_x: float, sigma_y: float) -> np.ndarray:
	"""Build a Gaussian amplitude field centered on the grid.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	sigma_x, sigma_y : float
		Gaussian amplitude 1/e widths (metres) along x and y.

	Returns
	-------
	np.ndarray
		Complex Gaussian field, shape ``(ny, nx)``.
	"""
	X, Y = transverse_coordinates(shape, dx, dy)
	return np.exp(-(X**2 / (2 * sigma_x**2) + Y**2 / (2 * sigma_y**2))).astype(complex)


def point_source(shape: tuple) -> np.ndarray:
	"""Build a discrete point source (single lit pixel at the grid center).

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.

	Returns
	-------
	np.ndarray
		Complex field, zero everywhere except unit amplitude at
		``(ny//2, nx//2)``.
	"""
	ny, nx = shape
	field = np.zeros(shape, dtype=complex)
	field[ny // 2, nx // 2] = 1.0
	return field


def kernel_phase(shape: tuple, dx: float, dy: float, wavelength: float,
				 dz: float, include_carrier: bool = True) -> np.ndarray:
	r"""Reciprocal-space phase of the paraxial free-space transfer function.

	Returns the real phase :math:`\chi(k_x, k_y)` such that the angular-spectrum
	transfer function is :math:`H = e^{i\chi}`:

	.. math::

		\chi = k\,dz - (k_x^2 + k_y^2)\, dz / (2k), \qquad k = 2\pi/\lambda

	on the unshifted ``numpy.fft.fftfreq`` frequency grid. The leading carrier
	term ``k·dz`` is included only when ``include_carrier`` is True; the scaled
	representation propagates the carrier-free paraxial wave (handoff Eq 32),
	so the scaled path passes ``include_carrier=False``.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres, or scaled-coordinate units for the scaled path).
	wavelength : float
		Wavelength (metres).
	dz : float or Sequence[float]
		Propagation distance (metres; the scaled path passes Δτ, per-axis
		``(Δτ_x, Δτ_y)`` on anisotropic frames).
	include_carrier : bool, optional
		Include the on-axis carrier term ``k·dz``, by default True (meaningful
		for isotropic/physical distances only).

	Returns
	-------
	np.ndarray
		Real phase array, shape ``(ny, nx)``, in fftfreq (unshifted) order.

	Related
	-------
	angular_spectrum_propagate : Applies ``exp(i·kernel_phase)`` in the FFT domain.
	"""
	ny, nx = shape
	k = 2 * np.pi / wavelength
	kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
	ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
	KX, KY = np.meshgrid(kx, ky)
	dzx, dzy = axis_components(dz)
	chi = -(KX**2 * dzx + KY**2 * dzy) / (2 * k)
	if include_carrier:
		chi = chi + k * dzx
	return chi


def apply_phase(field: np.ndarray, screen: np.ndarray,
				space: str = "position") -> np.ndarray:
	r"""Multiply a field by a screen, in the screen's own domain.

	A **screen** is a transmission function: what the field is multiplied by at
	one plane. Two forms are accepted, distinguished by dtype, because a real
	array can only mean a phase and a complex one can only mean a full
	transmission:

	=========  ==================  =========================================
	dtype      meaning             applied as
	=========  ==================  =========================================
	real       phase χ (radians)   :math:`e^{i\chi}` — unit modulus
	complex    transmission T      ``T`` directly — modulus *and* phase
	=========  ==================  =========================================

	The complex form is what lets one object carry amplitude and phase
	together, which a physical plate has: a binary aperture cutting the beam
	*and* the phase its medium imparts are one screen, not two elements that
	happen to sit at the same z.

	``space`` is independent of that and says **where the multiply is diagonal**,
	not where in the column the element sits. ``'position'`` multiplies the
	field; ``'scattering'`` multiplies its spectrum (the free-space kernel, and
	anything else naturally written in q). A phase plate in a back focal plane
	is a ``'position'`` screen — the plane is reciprocal, the operation is
	local.

	This is the single application primitive used by both the fixed-grid and
	scaled wave propagators.

	Parameters
	----------
	field : np.ndarray
		Complex field ``(ny, nx)``.
	screen : np.ndarray
		Real phase χ (radians) or complex transmission ``T``, same shape as
		``field`` (reciprocal-domain screens in unshifted fftfreq order).
	space : {'position', 'scattering'}, optional
		Domain the screen is diagonal in, by default ``'position'``.

	Returns
	-------
	np.ndarray
		The multiplied field, shape ``(ny, nx)``.

	Raises
	------
	ValueError
		If ``space`` is not ``'position'`` or ``'scattering'``.

	Related
	-------
	seashells.make_screen_phase_signal : Builds a tagged position-domain screen.
	seashells.make_kernel_phase_signal : Builds a tagged reciprocal-domain screen.
	elements.Element.phase_shift : Declares the screens an element applies.

	Notes
	-----
	A complex screen is **not** renormalized: it may absorb (``|T| < 1``, an
	aperture or a lossy plate) or, if a caller supplies one, amplify. Nothing
	here enforces ``|T| <= 1``, because a supplied screen is a statement about
	the physics being modelled, not something this primitive can second-guess.

	Examples
	--------
	>>> apply_phase(field, chi)                      # doctest: +SKIP
	>>> apply_phase(field, mask * np.exp(1j * chi))  # doctest: +SKIP
	"""
	T = screen if np.iscomplexobj(screen) else np.exp(1j * screen)
	if space == "position":
		return field * T
	if space == "scattering":
		return np.fft.ifft2(np.fft.fft2(field) * T)
	raise ValueError(f"Unknown phase space {space!r}; expected 'position' or 'scattering'.")


def angular_spectrum_propagate(field: np.ndarray, dx: float, dy: float,
							   wavelength: float, dz: float,
							   include_carrier: bool = True) -> np.ndarray:
	r"""Propagate a scalar field a distance ``dz`` in free space (paraxial).

	Uses the Fresnel (paraxial) angular-spectrum transfer function

	.. math::

		H(k_x, k_y) = e^{i k\, dz}\, e^{-i (k_x^2 + k_y^2)\, dz / (2k)}, \quad k = 2\pi/\lambda

	applied in the spatial-frequency domain. The transverse sampling grid is
	preserved (``dx``/``dy`` unchanged), so successive planes share one grid.

	Parameters
	----------
	field : np.ndarray
		Complex field ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	wavelength : float
		Wavelength (metres).
	dz : float
		Propagation distance (metres). ``dz == 0`` returns the field unchanged.
	include_carrier : bool, optional
		Include the on-axis carrier ``e^{ik·dz}``, by default True. The scaled
		representation (handoff Eq 32) propagates the carrier-free paraxial wave
		and passes False.

	Returns
	-------
	np.ndarray
		Propagated complex field, shape ``(ny, nx)``.

	Related
	-------
	kernel_phase : The real phase this function exponentiates.
	"""
	if np.all(np.asarray(dz) == 0):
		return field.astype(complex, copy=True)
	chi = kernel_phase(field.shape, dx, dy, wavelength, dz, include_carrier=include_carrier)
	return apply_phase(field, chi, space="scattering")


def quadratic_phase(shape: tuple, dx: float, dy: float, wavelength: float,
					power_x: float, power_y: float) -> np.ndarray:
	r"""Real-space quadratic (focusing) phase screen.

	Returns the real phase :math:`\chi = -k (P_x x^2 + P_y y^2)/2` (handoff
	Eq 12), where the focal powers ``power_x``/``power_y`` are inverse focal
	lengths ``1/f``. Equal powers describe a round lens; opposite powers the
	quadrupole saddle (one axis focusing, the other diverging).

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres, or physical spacings ``s·Δξ`` on a scaled grid).
	wavelength : float
		Wavelength (metres).
	power_x, power_y : float
		Focal powers ``1/f`` along x and y (1/metres).

	Returns
	-------
	np.ndarray
		Real phase array χ (radians), shape ``(ny, nx)``.

	Related
	-------
	focal_phase : Applies ``exp(i·quadratic_phase)`` to a field.
	"""
	X, Y = transverse_coordinates(shape, dx, dy)
	k = 2 * np.pi / wavelength
	return -k * (power_x * X**2 + power_y * Y**2) / 2


def linear_phase(shape: tuple, dx: float, dy: float, wavelength: float,
				 tilt_x: float, tilt_y: float) -> np.ndarray:
	r"""Real-space linear phase ramp (wavefront tilt / dipole steering).

	Returns the real phase :math:`\chi = k (\theta_x x + \theta_y y)`.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres, or physical spacings ``s·Δξ`` on a scaled grid).
	wavelength : float
		Wavelength (metres).
	tilt_x, tilt_y : float
		Deflection angles (radians) along x and y.

	Returns
	-------
	np.ndarray
		Real phase array χ (radians), shape ``(ny, nx)``.

	Related
	-------
	tilt_phase : Applies ``exp(i·linear_phase)`` to a field.
	"""
	X, Y = transverse_coordinates(shape, dx, dy)
	k = 2 * np.pi / wavelength
	return k * (tilt_x * X + tilt_y * Y)


def shift_phase(shape: tuple, dx: float, dy: float, shift_x: float, shift_y: float) -> np.ndarray:
	r"""Reciprocal-space phase that translates a field by ``(shift_x, shift_y)``.

	The Fourier shift theorem: :math:`\psi(x - s) \leftrightarrow
	\tilde\psi(k)\,e^{-i k\cdot s}`, so this returns
	:math:`\chi = -(k_x s_x + k_y s_y)` on the unshifted ``fftfreq`` grid, for
	:func:`apply_phase` with ``space='scattering'``. Sub-pixel shifts are exact
	for a band-limited field; the grid is periodic, so what leaves one edge
	enters the other.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	shift_x, shift_y : float
		The translation (metres).

	Returns
	-------
	np.ndarray
		Real phase array, shape ``(ny, nx)``, in fftfreq (unshifted) order.

	Related
	-------
	linear_phase : The position-space ramp that tilts a field.
	apply_phase : Applies it.

	Examples
	--------
	>>> field = np.zeros((8, 8), complex); field[4, 4] = 1
	>>> moved = apply_phase(field, shift_phase((8, 8), 1.0, 1.0, 2.0, 0.0), "scattering")
	>>> np.unravel_index(int(np.argmax(np.abs(moved))), (8, 8))
	(np.int64(4), np.int64(6))
	"""
	ny, nx = shape
	kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
	ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
	KX, KY = np.meshgrid(kx, ky)
	return -(KX * shift_x + KY * shift_y)

def focal_phase(field: np.ndarray, dx: float, dy: float, wavelength: float,
				power_x: float, power_y: float) -> np.ndarray:
	r"""Apply a (possibly astigmatic) thin focusing phase.

	Multiplies by :math:`\exp[-i k (P_x x^2 + P_y y^2)/2]`, where the focal powers
	``power_x``/``power_y`` are inverse focal lengths (``1/f``). Equal powers give a
	round lens; opposite powers give a quadrupole. Thin wrapper around
	:func:`quadratic_phase`.

	Parameters
	----------
	field : np.ndarray
		Complex field ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	wavelength : float
		Wavelength (metres).
	power_x, power_y : float
		Focal powers ``1/f`` along x and y (1/metres).

	Returns
	-------
	np.ndarray
		Field with the focusing phase applied.
	"""
	return apply_phase(field, quadratic_phase(field.shape, dx, dy, wavelength, power_x, power_y))


def tilt_phase(field: np.ndarray, dx: float, dy: float, wavelength: float,
			   tilt_x: float, tilt_y: float) -> np.ndarray:
	r"""Apply a linear phase ramp that tilts the wavefront (dipole steering).

	Multiplies by :math:`\exp[i k (\theta_x x + \theta_y y)]`.

	Parameters
	----------
	field : np.ndarray
		Complex field ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	wavelength : float
		Wavelength (metres).
	tilt_x, tilt_y : float
		Deflection angles (radians) along x and y.

	Returns
	-------
	np.ndarray
		Field with the tilt phase applied.
	"""
	if tilt_x == 0 and tilt_y == 0:
		return field
	return apply_phase(field, linear_phase(field.shape, dx, dy, wavelength, tilt_x, tilt_y))


def axis_components(value) -> tuple:
	r"""Split a scalar-or-pair frame quantity into its (x, y) components.

	The scaled frame is isotropic in the common case — one ``s``, ``R``, ``τ``
	for both axes — but quadrupoles make it **anisotropic**:
	:math:`\psi = (s_x s_y)^{-1/2} U(x/s_x, y/s_y)\,
	e^{ik(x^2/2R_x + y^2/2R_y)}`. Frame quantities therefore travel as scalars
	(isotropic) or 2-sequences ``(x, y)``; this helper normalizes either form.

	Parameters
	----------
	value : float or Sequence[float]
		Scalar (applied to both axes) or ``(x, y)`` pair.

	Returns
	-------
	tuple
		``(vx, vy)`` floats.

	Related
	-------
	join_axes : The inverse (collapses equal components to a scalar).
	"""
	if np.ndim(value) == 0:
		return float(value), float(value)
	return float(value[0]), float(value[1])


def join_axes(vx: float, vy: float):
	r"""Join per-axis frame components, collapsing to a scalar when equal.

	Keeps the isotropic case exactly as before — scalar in, scalar out — so
	round-lens columns carry scalar ``s``/``R``/``τ`` bit-for-bit, while
	astigmatic states travel as ``(x, y)`` tuples.

	Parameters
	----------
	vx, vy : float
		Per-axis components.

	Returns
	-------
	float or tuple
		``vx`` when the components are equal (including both infinite),
		else ``(vx, vy)``.

	Related
	-------
	axis_components : The inverse.
	"""
	return vx if vx == vy else (vx, vy)


def scaled_delta_tau(dz: float, s0: float, R0: float) -> float:
	r"""Scaled propagation increment Δτ for a linear-s free segment.

	Implements handoff Eq 29 (and its ``R₀ = ∞`` special case, Eq 31):

	.. math::

		\Delta\tau = \frac{\Delta z}{s_0^2\left[1 + \Delta z / R_0\right]}
		\qquad\left(\Delta\tau = \Delta z / s_0^2 \text{ for } R_0 = \infty\right)

	which is the closed form of :math:`\int dz/s^2(z)` for
	:math:`s(z) = s_0[1 + (z - z_0)/R_0]` — verified against the numerical
	integral in the test suite before production use (handoff requirement).

	Parameters
	----------
	dz : float
		Physical segment length (metres).
	s0 : float
		Transverse scale at the segment start (dimensionless).
	R0 : float
		Reference radius of curvature at the segment start (metres);
		``numpy.inf`` for a flat reference wavefront.

	Returns
	-------
	float
		The scaled increment Δτ (metres).

	Raises
	------
	ValueError
		If the linear scaling crosses zero inside the segment
		(``1 + dz/R0 <= 0``) — the scaled frame is singular there
		(handoff Eq 52); stop before the crossover or switch frames.
	"""
	if np.isinf(R0):
		return dz / s0**2
	growth = 1.0 + dz / R0
	if growth <= 0:
		raise ValueError(f"Scaled frame crosses s=0 inside this segment (crossover at dz = {-R0} m "
						 f"of {dz} m); stop before the crossover or switch to a new frame.")
	return dz / (s0**2 * growth)


def rotate_field(U: np.ndarray, angle: float) -> np.ndarray:
	r"""Rotate a sampled complex field about the optical axis, band-limited-exactly.

	Magnetic round lenses rotate the beam (Larmor rotation): the ray path
	accumulates it on ``MicroscopeSection.R`` and a thick lens reports it as
	``Lens.larmor_rotation = -K L``. A scalar wave rotates the same way — the rotation
	is a coordinate rotation of the transverse plane, ``psi_out(r) =
	psi_in(R^-1 r)`` — so it can be applied to the sampled field directly.

	The rotation is realized as the exact three-shear decomposition

	.. math::

		R(\theta) = S_x(-\tan\tfrac{\theta}{2})\; S_y(\sin\theta)\;
					S_x(-\tan\tfrac{\theta}{2})

	with each shear a per-row (or per-column) subpixel **shift**, applied as a
	linear phase ramp in the conjugate direction. Every step is therefore
	unitary and interpolation-free for band-limited content: no spline blur, and
	the total intensity is preserved to round-off.

	Parameters
	----------
	U : np.ndarray
		Complex field ``(n, n)`` on a square grid with equal pitches.
	angle : float
		Rotation angle (radians), counter-clockwise in the array's ``(x, y)``
		convention. ``0`` returns a copy.

	Returns
	-------
	np.ndarray
		The rotated field, same shape.

	Raises
	------
	ValueError
		If ``U`` is not square (shears assume one common pitch on both axes).

	Related
	-------
	propagate_quadratic_segment_scaled : Applies this over a quadratic body's Larmor angle.

	Notes
	-----
	Rotation commutes exactly with both the free-space kernel (which depends
	only on ``|k|``) and the isotropic reference phase, so applying the whole
	angle once at a lens exit is equivalent to rotating continuously through the
	body — verified in the test suite. For a rotationally symmetric field it is
	analytically a no-op, so applying it there only adds resampling noise; that
	is why the wave paths leave it off by default.

	References
	----------
	Larkin, K. G. et al., "Fast Fourier method for the accurate rotation of
	sampled images," *Opt. Commun.* **139**, 99 (1997).
	"""
	if angle == 0:
		return U.astype(complex, copy=True)
	ny, nx = U.shape
	if ny != nx:
		raise ValueError(f"rotate_field needs a square grid; got {U.shape}. The shear "
						 "decomposition assumes one common pitch on both axes.")
	n = nx
	coords = np.arange(n) - n // 2					# centred pixel coordinates
	fx = np.fft.fftfreq(n)							# cycles per pixel
	t = np.tan(angle / 2.0)
	sn = -np.sin(angle)

	def shear_x(field, amount):
		"""Shift every row in x by ``amount * y`` pixels (phase ramp along x)."""
		ramp = np.exp(2j * np.pi * np.outer(coords * amount, fx))
		return np.fft.ifft(np.fft.fft(field, axis=1) * ramp, axis=1)

	def shear_y(field, amount):
		"""Shift every column in y by ``amount * x`` pixels (phase ramp along y)."""
		ramp = np.exp(2j * np.pi * np.outer(fx, coords * amount))
		return np.fft.ifft(np.fft.fft(field, axis=0) * ramp, axis=0)

	out = shear_x(U.astype(complex), t)
	out = shear_y(out, sn)
	return shear_x(out, t)


def segment_block(dz: float, kappa: float) -> tuple:
	r"""The ``(A, B)`` row of a constant-curvature segment's transfer block.

	A segment of signed curvature :math:`\kappa` obeys :math:`u'' + \kappa u = 0`,
	whose solution over ``dz`` is harmonic, linear or hyperbolic according to the
	sign of :math:`\kappa`. Only the first row is returned, because that is all
	the scaled frame needs: :math:`s(dz) = A s_0 + B u_0`.

	==============  =========================  =========================================
	:math:`\kappa`  regime                     :math:`(A, B)`
	==============  =========================  =========================================
	``> 0``         focusing (harmonic)        :math:`(\cos k\,dz,\ \sin(k\,dz)/k)`
	``= 0``         free space                 :math:`(1,\ dz)`
	``< 0``         defocusing (hyperbolic)    :math:`(\cosh k\,dz,\ \sinh(k\,dz)/k)`
	==============  =========================  =========================================

	with :math:`k = \sqrt{|\kappa|}` in both non-trivial rows. Every case has
	unit determinant, so :func:`scaled_delta_tau_quadratic`'s closed form applies
	uniformly.

	Parameters
	----------
	dz : float
		Distance through the segment (metres).
	kappa : float
		Signed curvature (1/metres²). Positive focuses, negative defocuses.

	Returns
	-------
	tuple of float
		``(A, B)``.

	Related
	-------
	scaled_delta_tau_quadratic : Uses ``B`` for the closed-form Δτ.
	segment_zero : Finds where ``s`` vanishes under the same law.

	Examples
	--------
	>>> A, B = segment_block(0.0, 900.0)
	>>> (round(A, 12), round(B, 12))
	(1.0, 0.0)
	"""
	if kappa == 0:
		return 1.0, float(dz)
	k = np.sqrt(abs(kappa))
	if kappa > 0:
		return float(np.cos(k * dz)), float(np.sin(k * dz) / k)
	return float(np.cosh(k * dz)), float(np.sinh(k * dz) / k)


def segment_zero(dz: float, s0: float, u0: float, kappa: float):
	r"""First zero of the reference scale strictly inside a segment, if any.

	The scaled frame is singular where :math:`s(z) = 0` — that is a beam
	crossover, and :math:`\tau = \int dz/s^2` diverges there. The closed-form Δτ
	cannot see an interior zero (it reads only the endpoints), so it is detected
	here from the law.

	A **focusing** segment oscillates and can cross zero repeatedly; a
	**defocusing** one, :math:`s = a\cosh kz + b\sinh kz`, crosses at most once
	and only when :math:`|b| > |a|` (an entering beam converging hard enough to
	reach the axis before the defocusing takes over); free space crosses at most
	once.

	Parameters
	----------
	dz : float
		Segment length (metres).
	s0 : float
		Reference scale at entry.
	u0 : float
		Reference slope at entry (``s0/R0``, or 0 on a flat frame).
	kappa : float
		Signed curvature (1/metres²).

	Returns
	-------
	float or None
		Position of the first interior zero (metres from entry), or ``None``.

	Related
	-------
	segment_block : The same law, as a transfer block.
	scaled_delta_tau_quadratic : Raises on what this finds.
	"""
	# relative, not floored at 1 pm: the hybrid looks for a zero ON the exit
	# face by asking about dz*(1 + 1e-6), and a floor would hide it once less
	# than a micron of body remains -- the last step then lands on the
	# singularity (a half lens focusing onto its own exit face did exactly that)
	tol = 1e-12 * abs(dz)
	inside = lambda z: (z is not None) and (tol < z < dz - tol)
	if kappa == 0:
		z = None if u0 == 0 else -s0 / u0
		return z if inside(z) else None
	k = np.sqrt(abs(kappa))
	if kappa > 0:
		# s = C cos(k z - phi) vanishes at z = (phi + pi/2 + n pi)/k
		phi = np.arctan2(u0 / k, s0)
		hits = sorted(z for n in range(-(int(k * abs(dz) / np.pi) + 2),
									   int(k * abs(dz) / np.pi) + 3)
					  if inside(z := (phi + np.pi / 2 + n * np.pi) / k))
		return hits[0] if hits else None
	# s = a cosh(kz) + b sinh(kz) vanishes iff |b| > |a|, at atanh(-a/b)/k
	a, b = s0, u0 / k
	if b == 0 or abs(a) >= abs(b):
		return None
	z = np.arctanh(-a / b) / k
	return float(z) if inside(z) else None


def scaled_delta_tau_quadratic(dz: float, s0: float, R0: float, kappa: float) -> float:
	r"""Scaled increment Δτ across a constant-curvature segment.

	An element with a finite body and finite strength is not a phase screen but
	a **medium**: a thick round lens (focusing on both axes) or a thick
	quadrupole (focusing on one, defocusing on the other). Inside it the
	reference scale obeys the same equation as a ray in that medium,
	:math:`s'' + \kappa s = 0`, so :math:`\tau = \int dz/s^2` is closed form —
	and, remarkably, in a form that does not depend on which regime the segment
	is in:

	.. math::

		\Delta\tau = \frac{B}{s_0\, s(\Delta z)}, \qquad s(\Delta z) = A s_0 + B u_0

	with :math:`(A, B)` the segment's own transfer row (:func:`segment_block`)
	and :math:`u_0 = s_0/R_0`. This is a consequence of :math:`\det M = 1`: for
	any solution :math:`s_1`, the second independent solution is
	:math:`s_1\int dz/s_1^2`, and unit Wronskian fixes the constant. Free space
	(:math:`B = \Delta z`) reproduces :func:`scaled_delta_tau` exactly, so the
	harmonic, hyperbolic and linear cases are one formula rather than three.

	Parameters
	----------
	dz : float
		Distance travelled inside the medium (metres).
	s0 : float
		Transverse scale at the segment start.
	R0 : float
		Reference radius of curvature at the segment start (metres);
		``numpy.inf`` for a flat reference wavefront.
	kappa : float
		Signed curvature of the medium (1/metres²): positive focuses (harmonic),
		negative defocuses (hyperbolic), zero is free space.

	Returns
	-------
	float
		The scaled increment Δτ (metres).

	Raises
	------
	ValueError
		If the reference scale passes through zero inside the segment — the
		crossover lies *within the element body*, where this frame is singular
		(the integral diverges). Switch frames before entering, or shorten the
		step. :func:`propagate_quadratic_segment_hybrid` does exactly that and is
		what the hybrid driver calls; this exact form deliberately has no
		switching policy of its own.

	Related
	-------
	scaled_delta_tau : The free-space form, which this generalizes.
	segment_block, segment_zero : The law, and its singularity.
	propagate_quadratic_segment_scaled : Consumes this, per axis.

	Notes
	-----
	The divergence is the ordinary crossover singularity of a converging frame,
	not a new pathology: it is the same ``s → 0`` the hybrid policy flattens
	through in free space. A purely defocusing segment entered flat or diverging
	can never reach it.

	Examples
	--------
	>>> round(scaled_delta_tau_quadratic(0.05, 1.0, np.inf, 0.0), 12)   # free
	0.05
	"""
	u0 = 0.0 if np.isinf(R0) else s0 / R0
	z_zero = segment_zero(dz, s0, u0, kappa)
	if z_zero is not None:
		raise ValueError(f"Scaled frame reaches s = 0 inside the segment body (at "
						 f"{z_zero:.6g} m of {dz:.6g} m): the crossover lies within "
						 "the element, where this frame is singular. Use "
						 "propagate_quadratic_segment_hybrid, which switches frames "
						 "inside the body, or stop the step before the crossing.")
	A, B = segment_block(dz, kappa)
	s_end = A * s0 + B * u0
	if s_end == 0:
		raise ValueError("Scaled frame reaches s = 0 exactly at the segment exit; "
						 "stop the step short of the crossover.")
	return float(B / (s0 * s_end))


def propagate_quadratic_segment_scaled(U: np.ndarray, dxi: float, deta: float,
									   wavelength: float, dz: float, s, R, kappa,
									   s_min: float = 1e-3, absorb: float = 0.0,
									   rotate: float = 0.0) -> tuple:
	r"""Propagate the scaled field through a constant-curvature segment.

	The honest treatment of any element that declares itself a segment
	(:meth:`elements.Element._scaled_segment`): rather than a thin kick placed
	between two half-length drifts, the element is one **medium**, and the frame
	follows its scale law exactly. The frame advances by the element's own
	transfer row (:func:`segment_block`) applied to :math:`(s, s/R)` —
	legitimate because the frame *is* a reference ray — and the reduced field
	``U`` propagates over the segment's own Δτ
	(:func:`scaled_delta_tau_quadratic`) with the same carrier-free kernel used
	for free space. **No phase screen and no curvature kick are applied**: the
	scaled factorization solves the paraxial equation in a constant-curvature
	medium exactly, so a thick body costs ``U`` nothing in sampling, exactly
	like a drift.

	``kappa`` is **per-axis**, so this covers a thick round lens (equal positive
	curvature on both axes) and a thick **quadrupole** (:math:`+\kappa` on one
	axis, :math:`-\kappa` on the other) with the same code: the two axes simply
	accumulate different Δτ, and the paraxial kernel is separable, so an
	anisotropic :math:`(\Delta\tau_x, \Delta\tau_y)` is applied in one transform
	pair at no extra cost.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(ny, nx)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	wavelength : float
		Wavelength (metres).
	dz : float
		Length of body traversed (metres). ``0`` returns the state unchanged.
	s, R : float or Sequence[float]
		Frame state at the entrance (``R = numpy.inf`` = flat), scalar or an
		``(x, y)`` pair.
	kappa : float or Sequence[float]
		Signed curvature of the medium (1/metres²), scalar or per-axis: positive
		focuses (harmonic), negative defocuses (hyperbolic), zero degenerates to
		a drift.
	s_min : float, optional
		Crossover backstop on the exit scale, by default ``1e-3``.
	absorb : float, optional
		Absorbing-boundary margin forwarded to the sub-stepped propagation (see
		:func:`propagate_free_scaled`), by default 0.
	rotate : float, optional
		**Larmor rotation angle** of the body in radians, applied to the field
		with :func:`rotate_field`; 0 (default) applies none. The element declares
		this — a round lens rotates by ``−K·L``, a quadrupole not at all — so
		this function never derives it from the strength. It is analytically a
		no-op for a rotationally symmetric field, where it would only add
		resampling noise.

	Returns
	-------
	tuple
		``(U_out, s_out, R_out, dtau)``; the last three are scalars when the
		frame and curvature are isotropic and ``(x, y)`` pairs otherwise.

	Raises
	------
	ValueError
		If the frame reaches ``s = 0`` inside the body on either axis (the
		message names which), or an exit scale violates ``|s_out| > s_min``.
	NotImplementedError
		If a rotation is requested on an anisotropic segment or frame.

	Related
	-------
	propagate_free_scaled : The ``kappa = 0`` counterpart.
	scaled_delta_tau_quadratic, segment_block : The per-axis law.
	apply_thin_lens_scaled : What a *thin* (``length == 0``) element does instead.

	Notes
	-----
	Anisotropic rotation is refused: a Larmor rotation mixes the transverse
	axes, so it is only meaningful where those axes are equivalent. No element
	declares both at once today — a quadrupole has no axial field, hence no
	Larmor rotation.

	Examples
	--------
	>>> U, s, R, dtau = propagate_quadratic_segment_scaled(
	...     U0, 1e-7, 1e-7, 2.5e-12, 0.02, 1.0, np.inf, 34.7**2)   # doctest: +SKIP
	"""
	if dz == 0:
		return U.astype(complex, copy=True), s, R, 0.0
	s_x, s_y = axis_components(s)
	R_x, R_y = axis_components(R)
	k_x, k_y = axis_components(kappa)
	if k_x == 0 and k_y == 0:
		return propagate_free_scaled(U, dxi, deta, wavelength, dz, s, R,
									 s_min=s_min, absorb=absorb)
	if rotate and (k_x != k_y or s_x != s_y or R_x != R_y):
		raise NotImplementedError(
			"Larmor rotation mixes the transverse axes, so it is only defined on "
			f"an isotropic segment and frame (got kappa = {kappa}, s = {s}, "
			f"R = {R}). Drop the rotation, or reconcile the axes first.")

	out = []
	for axis, s_a, R_a, k_a in (('x', s_x, R_x, k_x), ('y', s_y, R_y, k_y)):
		try:
			dtau_a = scaled_delta_tau_quadratic(dz, s_a, R_a, k_a)
		except ValueError as exc:				# name the axis: a quadrupole can
			raise ValueError(f"[{axis} axis] {exc}") from exc	# fail on one only
		A, B = segment_block(dz, k_a)
		u_a = 0.0 if np.isinf(R_a) else s_a / R_a
		# the frame IS a reference ray, so it advances by the segment's own block
		s_out = A * s_a + B * u_a
		u_out = _segment_slope(dz, s_a, u_a, k_a)
		if abs(s_out) <= s_min:
			raise ValueError(f"Scaled frame reaches |s| = {abs(s_out):.3e} <= s_min = "
							 f"{s_min} at the {axis}-axis segment exit; switch frames "
							 "before the element, or lower s_min knowingly.")
		out.append((s_out, np.inf if u_out == 0 else s_out / u_out, dtau_a))
	(sx_out, Rx_out, dtau_x), (sy_out, Ry_out, dtau_y) = out

	# U evolves purely by the segment's own dtau, per axis (no screen, no kick)
	dtau = join_axes(dtau_x, dtau_y)
	if absorb and absorb > 0:
		n = U.shape[0]
		band = absorb * n * abs(dxi)
		dtau_step = 2 * band * abs(dxi) / wavelength
		n_steps = max(1, int(np.ceil(max(abs(dtau_x), abs(dtau_y)) / dtau_step)))
		W = boundary_window(U.shape, margin=absorb)
		U_out = U.astype(complex, copy=True) * W
		sub = join_axes(dtau_x / n_steps, dtau_y / n_steps)
		for _ in range(n_steps):
			U_out = angular_spectrum_propagate(U_out, dxi, deta, wavelength, sub,
											   include_carrier=False)
			U_out = U_out * W
	else:
		U_out = angular_spectrum_propagate(U, dxi, deta, wavelength, dtau,
										   include_carrier=False)
	if rotate:
		# commutes with the isotropic propagation above, so applying the whole
		# angle once here is exact
		U_out = rotate_field(U_out, rotate)
	return U_out, join_axes(sx_out, sy_out), join_axes(Rx_out, Ry_out), dtau


def _segment_slope(dz: float, s0: float, u0: float, kappa: float) -> float:
	r"""Reference slope at the exit of a constant-curvature segment.

	The second row of the segment's transfer block applied to
	:math:`(s_0, u_0)` — the companion of :func:`segment_block`, split out
	because only the frame advance needs it.

	Parameters
	----------
	dz : float
		Distance through the segment (metres).
	s0 : float
		Reference scale at entry.
	u0 : float
		Reference slope at entry.
	kappa : float
		Signed curvature (1/metres²).

	Returns
	-------
	float
		Reference slope at ``dz``.

	Related
	-------
	segment_block : The first row, and the regime table.
	"""
	if kappa == 0:
		return float(u0)
	k = np.sqrt(abs(kappa))
	if kappa > 0:
		return float(-k * np.sin(k * dz) * s0 + np.cos(k * dz) * u0)
	return float(k * np.sinh(k * dz) * s0 + np.cosh(k * dz) * u0)


def _crossing_from(s0: float, u0: float, kappa: float, body_left: float):
	r"""Where the reference ray next reaches zero, measured from here.

	Inside the body the ray follows the medium's law; past the body it travels
	straight. Both are needed, because a frame flattened *inside* an element
	often crosses *outside* it, and the crossover plane must be recorded in
	absolute terms at the moment of the switch.

	Parameters
	----------
	s0 : float
		Reference scale here.
	u0 : float
		Reference slope here.
	kappa : float
		Signed curvature of the body (1/metres²).
	body_left : float
		Distance still inside the body (metres).

	Returns
	-------
	float or None
		Distance from here to the crossing (metres), or ``None`` if the ray
		never reaches zero (a diverging ray in a non-focusing medium).

	Related
	-------
	segment_zero : The in-body part of the answer.
	propagate_quadratic_segment_hybrid : Records the crossover from this.
	"""
	inside = segment_zero(body_left, s0, u0, kappa)
	if inside is not None:
		return inside
	A, B = segment_block(body_left, kappa)
	s_exit = A * s0 + B * u0
	u_exit = _segment_slope(body_left, s0, u0, kappa)
	if u_exit == 0 or s_exit / u_exit > 0:		# parallel, or diverging onward
		return None
	return body_left - s_exit / u_exit


def propagate_quadratic_segment_hybrid(U: np.ndarray, dxi: float, deta: float,
									   wavelength: float, dz: float, s, R, kappa,
									   z: float, z_cross=None, safety: float = 0.5,
									   s_min: float = 1e-3, absorb: float = 0.0,
									   crossover: str = 'flat',
									   rotate: float = 0.0) -> tuple:
	r"""A segment traversal that can switch frames **inside** the body.

	:func:`propagate_quadratic_segment_scaled` carries a body exactly, but
	refuses when the reference scale reaches zero part-way through: the frame is
	singular there. The free-space engine
	(:func:`propagate_free_scaled_hybrid`) already knows how to get through a
	crossover — flatten the frame before it, cross on a flat frame, re-diverge
	after — and this applies the same policy using the **segment's own law**
	instead of straight-line drift.

	Without it, a crossover landing inside an element is not merely refused: the
	free engine flattens *around* the body instead, and the crossover plane it
	then records, ``z + |R|``, extrapolates through the element as though it
	were empty. The plane is reported in the wrong place, silently.

	The common case is untouched. When no axis reaches zero inside the body and
	no crossover is pending, this is a single exact call to
	:func:`propagate_quadratic_segment_scaled` — identical output, no marching.
	The stepped path runs only when a body actually contains a crossing.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(ny, nx)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	wavelength : float
		Wavelength (metres).
	dz : float
		Body length (metres).
	s, R : float or Sequence[float]
		Frame state at the entrance, scalar or ``(x, y)``.
	kappa : float or Sequence[float]
		Signed curvature of the body (1/metres²), scalar or per-axis.
	z : float
		Absolute z at the body entrance (metres), so logged planes carry
		absolute positions.
	z_cross : float, Sequence, or None, optional
		Pending crossover marker(s) carried in from upstream, by default None.
	safety : float, optional
		Sampling-guard fraction for frame changes, by default 0.5.
	s_min : float, optional
		Crossover backstop on the exit scale, by default ``1e-3``.
	absorb : float, optional
		Absorbing-boundary margin, by default 0.
	crossover : {'flat', 'jump'}, optional
		Traversal policy, by default ``'flat'``.
	rotate : float, optional
		Larmor angle of the body in radians, by default 0. Applied once at the
		exit, which is exact because it commutes with the isotropic kernel.

	Returns
	-------
	tuple
		``(U, s, R, dtau, z, z_cross, logged)`` — the same shape the free-space
		hybrid engine returns, so the driver treats bodies and drifts alike.

	Raises
	------
	NotImplementedError
		If a rotation is requested on an anisotropic segment or frame.

	Related
	-------
	propagate_quadratic_segment_scaled : The exact single-call traversal.
	propagate_free_scaled_hybrid : The same policy in free space.
	_crossing_from : Where the reference ray crosses, in or past the body.
	"""
	ss = list(axis_components(s))
	RR = list(axis_components(R))
	kk = list(axis_components(kappa))
	us = [0.0 if np.isinf(RR[a]) else ss[a] / RR[a] for a in range(2)]
	pending = z_cross is not None
	# a zero on the exit face counts (see the stepping below)
	interior = any(segment_zero(dz * (1 + 1e-6), ss[a], us[a], kk[a]) is not None for a in range(2))
	if not interior and not pending:
		# nothing to switch through: the exact single call, unchanged
		U, s_o, R_o, dt = propagate_quadratic_segment_scaled(
			U, dxi, deta, wavelength, dz, s, R, kappa, s_min=s_min,
			absorb=absorb, rotate=rotate)
		return U, s_o, R_o, dt, z + dz, z_cross, []

	if rotate and (kk[0] != kk[1] or ss[0] != ss[1] or RR[0] != RR[1]):
		raise NotImplementedError(
			"Larmor rotation mixes the transverse axes, so it is only defined on "
			f"an isotropic segment and frame (got kappa = {kappa}, s = {s}, R = {R}).")

	k = 2 * np.pi / wavelength
	# Relative to the magnitudes actually being compared. The old form carried
	# a `+ 1.0` term, which made this an ABSOLUTE ~1 nm floor however short the
	# segment was -- so any drift under a nanometre fell below it and was
	# skipped in silence, leaving z unadvanced. That is precisely the step size
	# wanted when resolving a focus. float64 carries ~1e-16 relative, so 1e-12
	# is still orders of margin for a float comparison on split positions.
	tol = 1e-12 * (abs(dz) + abs(z) + abs(dxi) + abs(deta))
	names, pitches = ("x", "y"), (abs(dxi), abs(deta))
	if z_cross is None:
		zc = [None, None]
	elif np.ndim(z_cross) == 0:
		zc = [float(z_cross), float(z_cross)]
	else:
		zc = [None if z_cross[0] is None else float(z_cross[0]),
			  None if z_cross[1] is None else float(z_cross[1])]
	tau = [0.0, 0.0]
	logged = []
	U = U.astype(complex, copy=True)
	z_end = z + dz

	def snapshot():
		zj = None if (zc[0] is None and zc[1] is None) else \
			(zc[0] if zc[0] == zc[1] else (zc[0], zc[1]))
		return (join_axes(ss[0], ss[1]), join_axes(RR[0], RR[1]),
				join_axes(tau[0], tau[1]), zj)

	while z_end - z > tol:
		exts = beam_support_extents(U, dxi, deta)
		fired = False
		for a in range(2):
			A_a = k * 1.2 * exts[a] * pitches[a] / (safety * np.pi)
			R_a, s_a = RR[a], ss[a]
			if not np.isinf(R_a) and R_a < 0 and zc[a] is not None and zc[a] > z + abs(R_a) + tol:
				# As in the free engine: a marker beyond this converging axis's
				# own crossover was recorded before a lens re-converged the beam
				# (a nearly flat frame records one far downstream). Kept, it
				# blocks the flatten below and the body runs into the frame's
				# singularity; drop it.
				zc[a] = None
			if not np.isinf(R_a) and R_a < 0 and zc[a] is None:
				# `zc[a] is None`: while a crossing is pending or awaiting its
				# rediverge, this axis is mid-way through restoring one ray. A
				# flat frame inside a FOCUSING medium is re-converged by the
				# medium at once, so without this the criterion re-fires every
				# step and the axis never crosses.
				R_switch = R_a**2 / (A_a * s_a**2)
				if crossover != 'flat':
					R_switch /= 2
				if abs(R_a) <= R_switch + tol:
					R_new = list(RR)
					R_new[a] = np.inf if crossover == 'flat' else abs(R_a)
					U, dxi, deta = change_scaled_frame(
						U, dxi, deta, wavelength, (ss[0], ss[1]), (RR[0], RR[1]),
						(R_new[0], R_new[1]), safety=safety)
					# the crossing follows the body's law while inside it, then
					# straight -- NOT z + |R|, which would treat the body as empty
					d = _crossing_from(s_a, us[a], kk[a], z_end - z)
					zc[a] = z + d if d is not None else None
					RR[a] = R_new[a]
					us[a] = 0.0 if np.isinf(RR[a]) else ss[a] / RR[a]
					tag = ("flatten-" if crossover == 'flat' else "jump-") + names[a]
					s_j, R_j, t_j, z_j = snapshot()
					logged.append((tag, U, s_j, R_j, t_j, z, z_j))
					fired = True
					break
			elif zc[a] is not None and z >= zc[a] - tol:
				d = z - zc[a]
				if d >= A_a * s_a**2 - tol:
					# a ray that crossed at zc has (s, u) = block(d)(0, u_c), so
					# its curvature here is B(d)/D(d) -- which is d in free space
					# (B = d, D = 1) but NOT inside a medium
					_A, _B = segment_block(d, kk[a])
					_D = _segment_slope(d, 0.0, 1.0, kk[a])
					R_new = list(RR)
					R_new[a] = (_B / _D) if _D != 0 else np.inf
					if R_new[a] == 0:
						R_new[a] = A_a * s_a**2
					U, dxi, deta = change_scaled_frame(
						U, dxi, deta, wavelength, (ss[0], ss[1]), (RR[0], RR[1]),
						(R_new[0], R_new[1]), safety=safety)
					RR[a] = R_new[a]
					us[a] = ss[a] / RR[a]
					zc[a] = None
					s_j, R_j, t_j, z_j = snapshot()
					logged.append(("rediverge-" + names[a], U, s_j, R_j, t_j, z, z_j))
					fired = True
					break
		if fired:
			continue

		# step to the next event, always stopping short of any interior zero
		step = z_end - z
		for a in range(2):
			# look a hair past the exit: a zero landing ON the exit face (a
			# body that focuses onto its own end, such as a half lens onto
			# the sample) is approached and flattened like an interior one
			zero = segment_zero((z_end - z) * (1 + 1e-6), ss[a], us[a], kk[a])
			if zero is not None:
				step = min(step, zero * 0.5)			# halve in on the singularity
			if zc[a] is not None and z < zc[a] - tol:
				step = min(step, zc[a] - z)				# split at the crossover
			elif zc[a] is not None:
				# past the crossing and awaiting the rediverge: stop where it
				# first becomes representable, or the loop would run to the body
				# exit in one step and abandon the ray it is restoring
				A_a = k * 1.2 * exts[a] * pitches[a] / (safety * np.pi)
				need = A_a * ss[a]**2 - (z - zc[a])
				if need > tol:
					step = min(step, need)
		step = max(step, tol)
		heading = [zc[a] is not None and z < zc[a] - tol for a in range(2)]
		U, s_j, R_j, dt = propagate_quadratic_segment_scaled(
			U, dxi, deta, wavelength, step, (ss[0], ss[1]), (RR[0], RR[1]),
			(kk[0], kk[1]), s_min=0.0, absorb=absorb)
		ss = list(axis_components(s_j))
		RR = list(axis_components(R_j))
		us = [0.0 if np.isinf(RR[a]) else ss[a] / RR[a] for a in range(2)]
		dt_x, dt_y = axis_components(dt)
		tau[0] += dt_x ; tau[1] += dt_y
		z += step
		for a in range(2):
			if heading[a] and z >= zc[a] - tol:
				s_j, R_j, t_j, z_j = snapshot()
				logged.append(("crossover-" + names[a], U, s_j, R_j, t_j, z, z_j))
				# the marker is NOT consumed here: the rediverge needs it to
				# rebuild the original ray's curvature, B(d)/D(d) with
				# d = z - z_cross. It is cleared there.
	if rotate:
		U = rotate_field(U, rotate)
	# handing off MID-RESTORATION (the body ended between a crossing and its
	# rediverge): downstream engines restore against the marker assuming the
	# original ray flew STRAIGHT from it, but this ray crossed inside a body
	# and was bent by its remainder. Project the exit ray back to its
	# straight-line zero -- z_end - B(d)/D(d), independent of the (unknown)
	# crossing slope -- so a free-space rediverge lands on exactly the right
	# curvature. The crossover was already logged at the TRUE plane above;
	# the marker's only remaining job is the restoration.
	for a in range(2):
		if zc[a] is not None and z >= zc[a] - tol:
			d = z - zc[a]
			_B, = (segment_block(d, kk[a])[1],)
			_D = _segment_slope(d, 0.0, 1.0, kk[a])
			if _D != 0:
				zc[a] = z - _B / _D
	s_j, R_j, t_j, z_j = snapshot()
	return U, s_j, R_j, t_j, z, z_j, logged


def beam_support_radius(U: np.ndarray, dxi: float, deta: float,
						threshold: float = 1e-6) -> float:
	r"""Per-axis half-width of the beam's support on the ξ grid.

	The largest per-axis scaled coordinate (``max(|ξ|, |η|)``) at which ``|U|``
	still exceeds ``threshold`` times its maximum. The per-pixel step of a
	quadratic reference phase along an axis is set by that axis's coordinate,
	so this half-width — not the corner radius — is what the sampling criteria
	need. Frame-change phases applied where the field is essentially zero are
	harmless, so measuring at the support instead of the (possibly much larger,
	empty) grid lets frames switch at the earliest plane representable for the
	*actual beam*; a beam filling the grid reproduces the grid-edge criterion
	exactly.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(ny, nx)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	threshold : float, optional
		Amplitude fraction defining the support, by default ``1e-6``.

	Returns
	-------
	float
		Support half-width in ξ units (at least one pixel).

	Related
	-------
	min_representable_curvature : Consumes this as its ``x_max``.
	"""
	ext_x, ext_y = beam_support_extents(U, dxi, deta, threshold=threshold)
	return max(ext_x, ext_y)


def beam_support_extents(U: np.ndarray, dxi: float, deta: float,
						 threshold: float = 1e-6) -> tuple:
	r"""Per-axis half-widths of the beam's support on the ξ/η grid.

	The largest ``|ξ|`` and largest ``|η|`` at which ``|U|`` still exceeds
	``threshold`` times its maximum, returned separately per axis. Anisotropic
	frames need the axes individually — each axis's reference phase is sampled
	against that axis's own support — while :func:`beam_support_radius` keeps
	the combined (max) form for isotropic criteria.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(ny, nx)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	threshold : float, optional
		Amplitude fraction defining the support, by default ``1e-6``.

	Returns
	-------
	tuple
		``(ext_x, ext_y)`` support half-widths in ξ/η units (each at least one
		pixel of its own axis).

	Related
	-------
	beam_support_radius : The combined (max over axes) form.
	"""
	amp = np.abs(U)
	mask = amp > threshold * amp.max()
	X, Y = transverse_coordinates(U.shape, abs(dxi), abs(deta))
	ext_x = max(float(np.abs(X[mask]).max()), abs(dxi))
	ext_y = max(float(np.abs(Y[mask]).max()), abs(deta))
	return ext_x, ext_y


def min_representable_curvature(n: int, dxi: float, wavelength: float, s: float,
								safety: float = 0.5, x_max: float = None) -> float:
	r"""Smallest reference-curvature radius a scaled frame can absorb or release.

	A frame change moves the quadratic reference phase
	:math:`k\,x^2/2 \cdot (1/R_o - 1/R_n)` into or out of the sampled field U.
	That phase is representable only while its per-pixel step stays below
	``safety * pi`` at the outermost point that matters, which bounds the
	curvature radius:

	.. math::

		|R|_{\min} = \frac{k\, x_{\max}\, \Delta x}{\text{safety}\,\pi}
		= \frac{k\, s^2\, \xi_{\max}\, \Delta\xi}{\text{safety}\,\pi}

	with physical pixel :math:`\Delta x = |s|\Delta\xi` and
	:math:`x_{\max} = |s|\,\xi_{\max}`. By default :math:`\xi_{\max}` is the
	grid half-width ``(n/2)·Δξ``; pass the beam-support radius
	(:func:`beam_support_radius`) to measure at the beam instead — phase
	applied to empty grid is harmless, and the beam-based bound lets frames
	switch earlier (larger s, larger pixels). Used by
	:func:`change_scaled_frame` as its sampling guard and by the hybrid
	crossover policy to place the flatten/re-diverge planes.

	Parameters
	----------
	n : int
		Samples per side of the (square) grid.
	dxi : float
		Scaled-coordinate sample spacing Δξ (metres).
	wavelength : float
		Wavelength (metres).
	s : float
		Transverse scale of the frame at the plane in question.
	safety : float, optional
		Fraction of the π-per-pixel Nyquist step reserved for the reference
		phase (the rest is headroom for U's own spectrum), by default 0.5.
	x_max : float, optional
		ξ radius at which to evaluate the criterion (e.g. the beam-support
		radius); ``None`` (default) uses the grid half-width ``(n//2)·Δξ``.

	Returns
	-------
	float
		The minimum representable curvature radius ``|R|_min`` (metres).

	Related
	-------
	beam_support_radius : The beam-based ``x_max``.
	change_scaled_frame : Enforces this bound.
	propagate_free_scaled_hybrid : Uses it to place frame switches.
	"""
	k = 2 * np.pi / wavelength
	xi_max = (n // 2) * abs(dxi) if x_max is None else abs(x_max)
	return k * s**2 * xi_max * abs(dxi) / (safety * np.pi)


def change_scaled_frame(U: np.ndarray, dxi: float, deta: float, wavelength: float,
						s_old, R_old, R_new,
						s_new=None, safety: float = 0.5) -> tuple:
	r"""Re-express the same physical wave in a different scaled frame (Eq 5).

	A *frame* is a choice of factorization
	:math:`\psi = (s_x s_y)^{-1/2}\,U(x/s_x, y/s_y)\,
	e^{ik(x^2/2R_x + y^2/2R_y)}` (isotropic: one ``s``, one ``R``); this
	primitive transforms :math:`(s_o, R_o, U_o) \to (s_n, R_n, U_n)` while
	keeping ψ identical:

	.. math::

		U_n = \sqrt{\frac{s_{nx} s_{ny}}{s_{ox} s_{oy}}}\, U_o \,
		\exp\!\left[\frac{ik}{2}\left(
		x^2\!\left(\frac{1}{R_{ox}} - \frac{1}{R_{nx}}\right) +
		y^2\!\left(\frac{1}{R_{oy}} - \frac{1}{R_{ny}}\right)\right)\right]

	using the **physical-grid-continuous convention**: the new pitches are
	:math:`\Delta\xi_n = \Delta\xi_o\, s_{ox}/s_{nx}` (and likewise per axis),
	so the samples sit at the same physical points and the operation is
	pointwise — no interpolation. The physical representation is the special
	frame ``(s=1, R=inf)``, making :func:`factor_wave` and
	:func:`reconstruct_physical_wave` special cases.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(n, n)`` in the old frame.
	dxi, deta : float
		Old-frame sample spacings Δξ/Δη.
	wavelength : float
		Wavelength (metres).
	s_old : float or Sequence[float]
		Old-frame transverse scale (nonzero); ``(s_x, s_y)`` pair when
		anisotropic.
	R_old : float or Sequence[float]
		Old-frame reference curvature radius (metres); ``numpy.inf`` = flat.
	R_new : float or Sequence[float]
		New-frame reference curvature radius (metres); ``numpy.inf`` = flat.
	s_new : float or Sequence[float], optional
		New-frame scale (nonzero); ``None`` (default) keeps ``s_old`` (pitch
		unchanged — the flatten/re-diverge cases).
	safety : float, optional
		Sampling-guard fraction passed to the per-pixel phase-step check, by
		default 0.5. ``None`` disables the guard (pure-converter use).

	Returns
	-------
	tuple
		``(U_new, dxi_new, deta_new)``.

	Raises
	------
	ValueError
		If the reference-phase difference is not representable on this grid —
		the error names the minimum representable ``|R|`` — or if ``s_new``
		is zero on either axis.

	Related
	-------
	min_representable_curvature : The guard's threshold.
	factor_wave, reconstruct_physical_wave : The (1, inf) special cases.
	axis_components, join_axes : The scalar-or-pair convention.

	Notes
	-----
	The singularity of a converging frame at its crossover (``s -> 0``)
	belongs to the frame, not to the wave; this operation is how propagation
	steps onto a better frame before that happens (the hybrid policy in
	:func:`propagate_free_scaled_hybrid`). On an isotropic change the
	amplitude ratio is the signed ``s_n/s_o`` of Eq 5 (a sign flip's implied
	ξ-grid inversion is exact for the even quadratic phase and is the caller's
	relabeling to track); anisotropic changes use the principal square root of
	the scale-product ratio.
	"""
	s_ox, s_oy = axis_components(s_old)
	if s_new is None:
		s_nx, s_ny = s_ox, s_oy
	else:
		s_nx, s_ny = axis_components(s_new)
	if s_nx == 0 or s_ny == 0:
		raise ValueError("change_scaled_frame requires a nonzero s_new on both axes; the "
						 "frame is singular at s = 0 (switch frames before the crossover).")
	R_ox, R_oy = axis_components(R_old)
	R_nx, R_ny = axis_components(R_new)
	c_ox = 0.0 if np.isinf(R_ox) else 1.0 / R_ox
	c_oy = 0.0 if np.isinf(R_oy) else 1.0 / R_oy
	c_nx = 0.0 if np.isinf(R_nx) else 1.0 / R_nx
	c_ny = 0.0 if np.isinf(R_ny) else 1.0 / R_ny
	if s_ox == s_oy and s_nx == s_ny:
		amp = s_nx / s_ox			# signed Eq 5 ratio (isotropic, bit-for-bit)
	else:
		amp = np.sqrt(complex((s_nx * s_ny) / (s_ox * s_oy)))
		amp = amp.real if amp.imag == 0 else amp
	U_out = amp * U.astype(complex)
	if c_ox != c_nx or c_oy != c_ny:
		# physical coordinates of the (shared) sample points, per-axis pitch
		X, Y = transverse_coordinates(U.shape, abs(s_ox) * dxi, abs(s_oy) * deta)
		k = 2 * np.pi / wavelength
		chi = k / 2 * (X**2 * (c_ox - c_nx) + Y**2 * (c_oy - c_ny))
		if safety is not None:
			# measure the per-pixel step over the beam's support only — phase
			# applied where the field is essentially zero is harmless
			ext_x, ext_y = beam_support_extents(U, dxi, deta)
			step_x = k * abs(s_ox)**2 * abs(dxi) * ext_x * abs(c_ox - c_nx)
			step_y = k * abs(s_oy)**2 * abs(deta) * ext_y * abs(c_oy - c_ny)
			step = max(step_x, step_y)
			if step > safety * np.pi:
				axis, s_g, d_g, e_g = (("x", s_ox, dxi, ext_x) if step_x >= step_y
									   else ("y", s_oy, deta, ext_y))
				R_min = min_representable_curvature(U.shape[0], d_g, wavelength, s_g,
													safety, x_max=e_g)
				raise ValueError(f"Frame change from R={R_old} m to R={R_new} m is not representable "
								 f"on this grid (per-pixel phase step {step:.2f} rad at the beam "
								 f"support > {safety:.2g}*pi on the {axis} axis): the curvature "
								 f"moved into U must satisfy |R| >= {R_min:.3e} m. Switch frames "
								 "closer to the plane where the reference curvature is weaker, or "
								 "refine the grid.")
		U_out = U_out * np.exp(1j * chi)
	return U_out, dxi * s_ox / s_nx, deta * s_oy / s_ny


def factor_wave(psi: np.ndarray, dx: float, dy: float, wavelength: float,
				s, R) -> tuple:
	r"""Factor an ordinary paraxial wave into the scaled representation (handoff Eq 55).

	Removes the reference quadratic phase and the coordinate scaling:

	.. math::

		U(\xi,\eta) = s\,\psi(s\xi, s\eta)\,
		\exp\!\left[-\frac{ik\,(x^2+y^2)}{2R}\right],\qquad x = s\xi

	evaluated on matching grids (the returned ξ grid holds the same samples with
	pitch ``Δξ = dx/s``). The factorization is exact and discards no information.

	Parameters
	----------
	psi : np.ndarray
		Ordinary paraxial wave ``(ny, nx)`` on a grid of pitch ``dx``/``dy``.
	dx, dy : float
		Physical sample spacings (metres).
	wavelength : float
		Wavelength (metres).
	s : float or Sequence[float]
		Chosen transverse scale (nonzero); ``(s_x, s_y)`` pair for an
		anisotropic frame.
	R : float or Sequence[float]
		Chosen reference radius of curvature (metres); ``numpy.inf`` for none;
		per-axis pair for an anisotropic frame.

	Returns
	-------
	tuple
		``(U, dxi, deta)`` — the scaled field and its ξ/η sample spacings.

	Related
	-------
	reconstruct_physical_wave : Exact inverse (handoff Eq 37).
	change_scaled_frame : The general frame change this is a special case of.

	Notes
	-----
	Delegates to :func:`change_scaled_frame` as the transform from the
	physical frame ``(1, inf)`` to ``(s, R)``, guard-free (a pure converter).
	"""
	s_x, s_y = axis_components(s)
	U, _, _ = change_scaled_frame(psi, dx, dy, wavelength, s_old=1.0, R_old=np.inf,
								  R_new=R, s_new=s, safety=None)
	return U, dx / s_x, dy / s_y


def fourier_resample(field: np.ndarray, d_in, n_out, d_out) -> np.ndarray:
	r"""Band-limited (Fourier-domain) resampling of a 2D field.

	Exact evaluation of the field's trigonometric (sinc) interpolant on the
	requested output grid, preferred by the handoff over low-order real-space
	interpolation. The interpolant is separable, so the evaluation is two small
	matrix products (a nonuniform inverse DFT per axis) — exact at *any* pitch
	ratio, not just commensurate grids. Values (not sums) are preserved; grids
	are centred per :func:`transverse_coordinates` (sample ``n//2`` at 0).

	Each of ``d_in``, ``n_out`` and ``d_out`` is one value for both axes or a
	``(y, x)`` pair, so a rectangular field, or one resampled to a different
	pitch per axis (an anisotropic scaled frame), takes the same path.

	Parameters
	----------
	field : np.ndarray
		Complex field ``(ny, nx)``, pitch ``d_in``.
	d_in : float or Sequence[float]
		Input sample spacing, or ``(d_y, d_x)``.
	n_out : int or Sequence[int]
		Output samples per side, or ``(ny_out, nx_out)``.
	d_out : float or Sequence[float]
		Output sample spacing (delivered exactly), or ``(d_y, d_x)``.

	Returns
	-------
	np.ndarray
		Resampled complex field ``(ny_out, nx_out)``.

	Raises
	------
	None

	Examples
	--------
	>>> import numpy as np
	>>> fourier_resample(np.ones((4, 4)), 1.0, 2, 0.5).shape
	(2, 2)
	>>> fourier_resample(np.ones((4, 6)), (1.0, 1.0), (3, 5), (0.5, 2.0)).shape
	(3, 5)
	"""
	def pair(value):
		return (value, value) if np.ndim(value) == 0 else (value[0], value[1])

	(d_in_y, d_in_x), (n_out_y, n_out_x), (d_out_y, d_out_x) = pair(d_in), pair(n_out), pair(d_out)
	n_y, n_x = field.shape[0], field.shape[1]
	# spectrum referenced to the centre sample (index n//2 -> 0)
	F = np.fft.fft2(np.fft.ifftshift(field))
	# nonuniform inverse-DFT matrix per axis: field(x) = (1/(ny nx)) sum F e^{2*pi*i f x}
	A_y = np.exp(2j * np.pi * np.outer((np.arange(int(n_out_y)) - int(n_out_y) // 2) * d_out_y,
									   np.fft.fftfreq(n_y, d_in_y)))
	A_x = np.exp(2j * np.pi * np.outer((np.arange(int(n_out_x)) - int(n_out_x) // 2) * d_out_x,
									   np.fft.fftfreq(n_x, d_in_x)))
	return (A_y @ F @ A_x.T) / (n_y * n_x)


def reconstruct_physical_wave(U: np.ndarray, dxi: float, deta: float,
							  wavelength: float, s, R,
							  target_dx: float | None = None,
							  target_shape: tuple | None = None) -> tuple:
	r"""Reconstruct the ordinary paraxial wave from the scaled representation.

	Handoff Eq 37 (boxed):

	.. math::

		\psi(x,y) = \frac{1}{s}\,U\!\left(\frac{x}{s}, \frac{y}{s}\right)
		\exp\!\left[\frac{ik\,(x^2+y^2)}{2R}\right]

	With no target grid (Eq 41) the scaled samples are reinterpreted in place:
	the physical pitch is ``Δx = |s|·Δξ`` and no interpolation occurs. With a
	prescribed grid (Eq 44) U is band-limited-resampled in ξ to evaluate at
	``ξ_p = x_p/s`` before the amplitude and quadratic phase are restored. The
	longitudinal carrier ``e^{ikz}`` is NOT applied (handoff Eq 37 note).

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(ny, nx)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	wavelength : float
		Wavelength (metres).
	s : float or Sequence[float]
		Transverse scale at this plane (nonzero); ``(s_x, s_y)`` pair when
		anisotropic (native pixels ``dx = |s_x|·Δξ``, ``dy = |s_y|·Δη``).
	R : float or Sequence[float]
		Reference radius of curvature (metres); ``numpy.inf`` for none;
		per-axis pair when anisotropic.
	target_dx : float, optional
		Prescribed physical pixel size; ``None`` (default) reconstructs on the
		native grid ``Δx = |s|·Δξ``.
	target_shape : tuple, optional
		Prescribed output shape ``(ny, nx)``; required with ``target_dx``.

	Returns
	-------
	tuple
		``(psi, dx, dy)`` — the physical wave and its pixel sizes.

	Raises
	------
	None
		A ``target_dx`` grid on an anisotropic frame resamples each axis at
		its own scaled pitch (``target_dx/|s_x|``, ``target_dx/|s_y|``), so
		the output pixels are square either way.

	Related
	-------
	factor_wave : Exact inverse (handoff Eq 55).
	fourier_resample : The band-limited resampler used for target grids.

	Notes
	-----
	A ``target_shape``/``target_dx`` pair spanning **more** than the modelled
	field of view is zero-filled beyond it. Band-limited resampling is periodic,
	so without that it would return replicas of the beam — a bright peak in a
	region where nothing was ever propagated. Ask for a larger
	``target_shape`` (rather than a coarser pixel) to cover more area with real
	field.
	"""
	s_x, s_y = axis_components(s)
	R_x, R_y = axis_components(R)
	if target_dx is not None:
		# Each axis is resampled at its own scaled pitch, so an anisotropic
		# frame (s_x != s_y) lands on the same square physical pixels.
		n_out_y, n_out_x = int(target_shape[0]), int(target_shape[1])
		n_in_y, n_in_x = U.shape[0], U.shape[1]
		dxi_out = target_dx / abs(s_x)
		deta_out = target_dx / abs(s_y)
		U = fourier_resample(U, (deta, dxi), (n_out_y, n_out_x), (deta_out, dxi_out))
		# Band-limited resampling is PERIODIC, so a requested grid wider than the
		# modelled one is filled with replicas of the beam -- a bright false peak
		# where there is in fact no field. Outside the modelled field of view
		# nothing was propagated, so zero it and say so.
		half_xi = 0.5 * n_in_x * abs(dxi)
		half_eta = 0.5 * n_in_y * abs(deta)
		wider_x = 0.5 * n_out_x * abs(dxi_out) > half_xi + 1e-12 * half_xi
		wider_y = 0.5 * n_out_y * abs(deta_out) > half_eta + 1e-12 * half_eta
		if wider_x or wider_y:
			xi_out, eta_out = transverse_coordinates((n_out_y, n_out_x), dxi_out, deta_out)
			U = np.where((np.abs(xi_out) <= half_xi) & (np.abs(eta_out) <= half_eta), U, 0.0)
		dxi, deta = dxi_out, deta_out
	dx = abs(s_x) * dxi
	dy = abs(s_y) * deta
	if s_x == s_y:
		psi = U.astype(complex) / s_x		# signed Eq 37 amplitude (isotropic)
	else:
		amp = np.sqrt(complex(s_x * s_y))
		psi = U.astype(complex) / (amp.real if amp.imag == 0 else amp)
	if not (np.isinf(R_x) and np.isinf(R_y)):
		X, Y = transverse_coordinates(psi.shape, dx, dy)
		k = 2 * np.pi / wavelength
		c_x = 0.0 if np.isinf(R_x) else 1.0 / R_x
		c_y = 0.0 if np.isinf(R_y) else 1.0 / R_y
		psi = psi * np.exp(1j * k * (X**2 * c_x + Y**2 * c_y) / 2)
	return psi, dx, dy


def apply_thin_lens_scaled(s, R, power) -> tuple:
	r"""Absorb a thin-lens focusing power into the scaled curvature state.

	Handoff Eqs 45–46: :math:`1/R^+ = 1/R^- - 1/f` with ``s`` continuous
	through the lens and ``s' = s/R`` re-derived from the new curvature. The
	scaled field U is untouched (Eq 15) — only the reference state changes.
	All arguments accept per-axis ``(x, y)`` pairs: a quadrupole absorbs its
	``(P, -P)`` powers into ``(R_x, R_y)`` exactly like a round lens absorbs
	one power into one curvature, making the frame anisotropic.

	Parameters
	----------
	s : float or Sequence[float]
		Transverse scale at the lens plane (unchanged, returned for symmetry).
	R : float or Sequence[float]
		Incoming reference radius of curvature (metres); ``numpy.inf`` for flat.
	power : float or Sequence[float]
		Focusing power ``1/f`` to absorb (1/metres); per-axis pair for
		astigmatic elements.

	Returns
	-------
	tuple
		``(s, R_out)`` — the (unchanged) scale and the updated curvature
		(``numpy.inf`` when the outgoing wavefront is flat). Scalars when the
		axes agree, ``(x, y)`` pairs otherwise.

	Related
	-------
	axis_components, join_axes : The scalar-or-pair convention.
	"""
	def one_axis(R_a, P_a):
		curvature = (0.0 if np.isinf(R_a) else 1.0 / R_a) - P_a
		return np.inf if curvature == 0 else 1.0 / curvature
	R_x, R_y = axis_components(R)
	P_x, P_y = axis_components(power)
	return s, join_axes(one_axis(R_x, P_x), one_axis(R_y, P_y))


def boundary_window(shape: tuple, margin: float = 0.1) -> np.ndarray:
	r"""Absorbing-boundary window: 1 in the interior, radial cosine → 0 at the edge.

	The FFT propagator is periodic: field that diffracts out of the modeled
	field of view re-enters coherently from the opposite side and interferes
	with the beam. Physically those electrons leave the beam and never
	return, so the boundary should absorb them — and it must do so
	**azimuthally isotropically**: a separable (square) window puts its
	corners :math:`\sqrt{2}` farther out than its edges, so it clips the
	beam's diffraction halo anisotropically at every step and the surviving
	halo interferes back into the beam as a fourfold, pixel-axis-aligned
	fringe pattern. This window is therefore radially symmetric: 1 inside
	the inscribed circle minus the band, raised-cosine to 0 at the
	inscribed-circle edge (corners beyond it are fully absorbed).

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	margin : float, optional
		Fraction of the shorter axis occupied by the absorbing band,
		by default 0.1.

	Returns
	-------
	np.ndarray
		Real window, shape ``(ny, nx)``, values in [0, 1]; a function of
		radius only.

	Related
	-------
	propagate_free_scaled : Applies it between τ sub-steps when ``absorb > 0``.
	"""
	ny, nx = shape
	x = np.arange(nx) - nx // 2
	y = np.arange(ny) - ny // 2
	X, Y = np.meshgrid(x, y)
	r = np.sqrt(X**2 + Y**2)
	edge = min(nx, ny) // 2						# inscribed-circle radius
	m = max(1, int(round(margin * min(nx, ny))))
	t = np.clip((r - (edge - m)) / m, 0.0, 1.0)	# 0 interior -> 1 at the edge
	return 0.5 * (1 + np.cos(np.pi * t))


def propagate_free_scaled(U: np.ndarray, dxi: float, deta: float, wavelength: float,
						  dz: float, s, R, s_min: float = 1e-3,
						  absorb: float = 0.0) -> tuple:
	r"""Propagate the scaled field U through one free segment of length ``dz``.

	Handoff Eqs 23–33: the scale evolves linearly, ``s(z) = s₀[1 + Δz/R₀]``
	(constant for ``R₀ = ∞``), the curvature as ``R(z) = R₀ + Δz``, and U
	Fresnel-propagates over the scaled increment Δτ (:func:`scaled_delta_tau`)
	with the carrier-free angular-spectrum kernel (Eq 32).

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(ny, nx)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	wavelength : float
		Wavelength (metres).
	dz : float
		Physical segment length (metres). ``dz == 0`` returns the state unchanged.
	s : float or Sequence[float]
		Transverse scale at the segment start; ``(s_x, s_y)`` pair when
		anisotropic.
	R : float or Sequence[float]
		Reference radius of curvature at the segment start (``numpy.inf`` =
		flat); per-axis pair when anisotropic.
	s_min : float, optional
		Crossover guard: the segment must keep ``|s| > s_min`` on both axes
		(handoff Eq 52), by default ``1e-3``.
	absorb : float, optional
		Absorbing-boundary margin fraction (:func:`boundary_window`), by
		default 0 (pure periodic propagation). When > 0 the segment is
		sub-stepped in τ so that no spectral component can traverse the
		absorbing band within one FFT step, and the window is applied between
		steps — field diffracting out of the modeled field of view is removed
		(physically: those electrons leave the beam) instead of wrapping
		around and interfering.

	Returns
	-------
	tuple
		``(U_out, s_out, R_out, dtau)``. Frame outputs (and ``dtau``) are
		scalars when the axes agree, ``(x, y)`` pairs otherwise. With
		``absorb > 0`` the total ``|U|²`` decreases by the power lost through
		the boundary.

	Raises
	------
	ValueError
		If the frame crosses ``s = 0`` inside the segment, or the exit scale
		violates ``|s_out| > s_min`` on either axis — with the crossover
		position named, since the singularity belongs to the frame, not the
		physical wave.
	"""
	if dz == 0:
		return U.astype(complex, copy=True), s, R, 0.0
	s_x, s_y = axis_components(s)
	R_x, R_y = axis_components(R)
	# also guards the in-segment zero crossing (per axis)
	dtau_x = scaled_delta_tau(dz, s_x, R_x)
	dtau_y = scaled_delta_tau(dz, s_y, R_y)
	s_out_x = s_x if np.isinf(R_x) else s_x * (1.0 + dz / R_x)
	s_out_y = s_y if np.isinf(R_y) else s_y * (1.0 + dz / R_y)
	if abs(s_out_x) <= s_min or abs(s_out_y) <= s_min:
		axis, s_bad, R_bad = (("x", s_out_x, R_x) if abs(s_out_x) <= abs(s_out_y)
							  else ("y", s_out_y, R_y))
		z_cross = -R_bad if not np.isinf(R_bad) else np.inf
		raise ValueError(f"Scaled frame reaches |s| = {abs(s_bad):.3e} <= s_min = {s_min} on the "
						 f"{axis} axis at the segment end (frame crossover at dz = {z_cross} m); "
						 "stop before the crossover, switch frames (hybrid mode), or lower "
						 "s_min knowingly.")
	R_out_x = R_x + dz if not np.isinf(R_x) else np.inf
	R_out_y = R_y + dz if not np.isinf(R_y) else np.inf
	s_out = join_axes(s_out_x, s_out_y)
	R_out = join_axes(R_out_x, R_out_y)
	dtau = join_axes(dtau_x, dtau_y)
	if absorb and absorb > 0:
		# absorbing boundary: sub-step in tau so no spectral component can
		# traverse the absorbing band unattenuated within one FFT step
		# (max transverse travel per step = lambda * f_Nyquist * dtau_step)
		n = U.shape[0]
		band = absorb * n * abs(dxi)					# absorber width in xi
		dtau_step = 2 * band * abs(dxi) / wavelength	# travel at Nyquist = band
		n_steps = max(1, int(np.ceil(max(abs(dtau_x), abs(dtau_y)) / dtau_step)))
		W = boundary_window(U.shape, margin=absorb)
		U_out = U.astype(complex, copy=True) * W
		sub = join_axes(dtau_x / n_steps, dtau_y / n_steps)
		for _ in range(n_steps):
			U_out = angular_spectrum_propagate(U_out, dxi, deta, wavelength,
											   sub, include_carrier=False)
			U_out = U_out * W
		return U_out, s_out, R_out, dtau
	U_out = angular_spectrum_propagate(U, dxi, deta, wavelength, dtau, include_carrier=False)
	return U_out, s_out, R_out, dtau


def propagate_free_scaled_hybrid(U: np.ndarray, dxi: float, deta: float,
								 wavelength: float, dz: float, s, R,
								 z: float, z_cross=None,
								 safety: float = 0.5, s_min: float = 1e-3,
								 absorb: float = 0.0,
								 crossover: str = 'flat') -> tuple:
	r"""Propagate one free segment with automatic frame switching at crossovers.

	The hybrid crossover policy: far from a focus the wave rides its scaled
	frame; when a converging frame's reference curvature becomes representable
	on the (shrinking) grid, the frame is **flattened**
	(:func:`change_scaled_frame` to ``R = inf`` with s kept — a pointwise
	operation) and the wave crosses the real focus by ordinary carrier-free
	Fresnel propagation, which has no difficulty there; once safely past, the
	wave is re-factored onto a fresh **diverging** frame. All split points have
	closed forms because s and R are linear in z within a frame:

	- flatten where :math:`|R| = R^2/(A s^2)` (an invariant of the frame),
	  with :math:`A = k\,\xi_{supp}\,\Delta\xi/(\text{safety}\,\pi)`
	  evaluated at the **beam-support radius**
	  (:func:`beam_support_radius`, with a 1.2× spreading margin) — i.e. where
	  :func:`min_representable_curvature` is first satisfied for the actual
	  beam, not the (possibly much larger, empty) grid;
	- the **crossover plane** ``z_cross = z + |R|`` (recorded at the flatten)
	  is split out and logged — it is the focal / back-focal plane;
	- re-diverge at :math:`d = z - z_{cross} \ge A s^2` with ``R_new = +d``.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(n, n)``.
	dxi, deta : float
		Scaled-coordinate sample spacings (constant across all switches — the
		physical pixel is always ``|s|·Δξ``).
	wavelength : float
		Wavelength (metres).
	dz : float
		Physical segment length (metres).
	s, R : float or Sequence[float]
		Frame state at the segment start (``R = numpy.inf`` = flat); per-axis
		``(x, y)`` pairs on an anisotropic frame, whose axes then flatten and
		re-diverge independently at their own **line foci**.
	z : float
		Physical position at the segment start (metres).
	z_cross : float or Sequence, optional
		Position of the crossover a flat frame is currently traversing
		(recorded by an earlier flatten; carried in the scaled Signal's
		metadata between elements). ``None`` when not in a flat window;
		per-axis ``(x, y)`` pair (entries ``None`` where inactive) on an
		anisotropic frame.
	safety : float, optional
		Sampling-guard fraction for the frame changes, by default 0.5.
	s_min : float, optional
		Retained for signature compatibility with the single-frame path; the
		engine's closed-form splits are its own guard (a converging frame
		always flattens strictly before its crossover), so internal legs run
		unguarded and a legitimately deep flatten cannot trip the backstop,
		by default ``1e-3``.
	absorb : float, optional
		Absorbing-boundary margin fraction forwarded to
		:func:`propagate_free_scaled` (see there), by default 0.
	crossover : {'flat', 'jump'}, optional
		Crossover-traversal policy, by default ``'flat'`` (flatten → ordinary
		Fresnel through the focus → re-diverge). ``'jump'`` switches the
		converging frame **directly** onto its mirror-image diverging frame
		(``R_o = -d → R_n = +d``): the moved reference phase is twice the
		flatten phase, so the jump plane sits at half the flatten threshold
		(``|R_jump| = R²/(2 A s²)``, still closed-form); U then diffracts
		through its own focus inside the expanding frame, the crossover plane
		is still split out and logged, and there is no flat window at all
		(one switch instead of two). **Measured guidance**: the double phase
		budget makes the jump ride the converging frame twice as deep, and at
		tight crossovers the diffraction-limited focal structure in ξ (which
		grows as Airy/s) can outrun the field of view before the jump plane is
		reached — the electron-scale ``basic_column`` loses most of its beam
		this way, while the optical-regime through-focus test matches the flat
		policy (1.3e-2 vs 1.0e-2). ``'flat'`` is therefore the robust default;
		use ``'jump'`` only for mild crossovers (focal spot ≪ field of view at
		the jump depth).

	Returns
	-------
	tuple
		``(U, s, R, dtau, z, z_cross, logged)`` — the exit state, the total
		scaled increment Δτ over the segment, the exit position, the updated
		crossover marker (``None`` once re-diverged), and ``logged``: an
		ordered list of interior states ``(tag, U, s, R, dtau_cum, z, z_cross)``
		with ``tag`` in ``{'flatten', 'crossover', 'rediverge', 'jump'}`` and
		``dtau_cum`` the Δτ accumulated since the segment entry. On an
		anisotropic frame the per-axis events carry axis-suffixed tags
		(``'flatten-x'``, ``'crossover-y'``, ...) and the frame outputs are
		``(x, y)`` pairs; isotropic frames keep scalar outputs and unsuffixed
		tags bit-for-bit.

	Raises
	------
	ValueError
		Only from the backstop guards; the policy switches frames before the
		singularity is approached.

	Related
	-------
	change_scaled_frame : The frame-change primitive applied at each switch.
	min_representable_curvature : Places the flatten/re-diverge planes.

	Notes
	-----
	The frame — not the physical wave — is singular at a crossover: the linear
	scaling follows a geometric reference wavefront that collapses to a point,
	while the diffracted wave stays finite. Flattening simply steps onto a
	coordinate basis that remains useful through the focus.
	"""
	k = 2 * np.pi / wavelength
	remaining = float(dz)
	logged = []
	U = U.astype(complex, copy=True)
	# relative, not absolute: a `+ 1.0` term here silently skipped any segment
	# shorter than ~1 nm, leaving z unadvanced (see propagate_quadratic_segment_scaled)
	tol = 1e-12 * (abs(dz) + abs(z) + abs(dxi) + abs(deta))
	isotropic = (np.ndim(s) == 0 and np.ndim(R) == 0
				 and (z_cross is None or np.ndim(z_cross) == 0))
	if not isotropic:
		return _hybrid_anisotropic(U, dxi, deta, wavelength, remaining, s, R, z,
								   z_cross, safety, absorb, crossover, k, tol, logged)
	dtau_total = 0.0
	while remaining > tol:
		# switch criterion at the beam's support (1.2x margin for spreading
		# within the leg; the frame-change guard re-checks the exact support)
		A = k * 1.2 * beam_support_radius(U, dxi, deta) * abs(dxi) / (safety * np.pi)
		if z_cross is not None and z >= z_cross - tol and \
				(np.isinf(R) or R < 0):
			# MID-RESTORATION HANDOFF: the family ray already crossed at
			# z_cross (typically inside an upstream body that ended before the
			# rediverge became representable), and the frame arrived here flat
			# or even re-converged by that body. The one thing that must NOT
			# happen is the converging-flatten below firing and overwriting
			# the pending marker with the FRAME's own crossing (z + |R|) --
			# that is a different ray family, and every crossover logged after
			# it would be mislabeled. Rediverge onto the original ray as soon
			# as it is representable; until then, step carefully (short of the
			# frame's own singularity when it is converging).
			d = z - z_cross
			d_min = A * s**2
			if d >= d_min - tol:
				U, dxi, deta = change_scaled_frame(U, dxi, deta, wavelength, s, R, d,
												   safety=safety)
				R = d
				z_cross = None
				logged.append(("rediverge", U, s, R, dtau_total, z, z_cross))
				continue
			step = min(remaining, d_min - d)
			if not np.isinf(R) and R < 0:
				step = min(step, abs(R) * 0.5)
			step = max(step, tol)
			U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, step, s, R, s_min=0.0, absorb=absorb)
			dtau_total += dt ; z += step ; remaining -= step
			continue
		if not np.isinf(R) and R < 0 and z_cross is not None and z_cross > z + abs(R) + tol:
			# A marker beyond the converging frame's own crossover cannot be
			# this family's crossing: a lens re-converged the beam after the
			# marker was recorded (a nearly flat frame records one far
			# downstream). Left pending, the branch below would halve its
			# step towards the frame's singularity forever; drop it, and the
			# ordinary flatten/jump below takes over.
			z_cross = None
		if not np.isinf(R) and R < 0 and z_cross is not None and z < z_cross - tol:
			# converging frame with the family crossing still AHEAD (a body
			# handoff): split at the crossover so it is logged on the marker's
			# plane, staying short of the frame's own singularity; the
			# rediverge branch above takes over past it
			step = min(remaining, z_cross - z, abs(R) * 0.5)
			step = max(step, tol)
			U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, step, s, R, s_min=0.0, absorb=absorb)
			dtau_total += dt ; z += step ; remaining -= step
			if z >= z_cross - tol:
				logged.append(("crossover", U, s, R, dtau_total, z, z_cross))
			continue
		if not np.isinf(R) and R < 0:
			# converging frame: switch where the moved reference phase first
			# becomes representable (frame-invariant thresholds). Reached only
			# with no crossing pending, so setting z_cross below cannot
			# clobber a mid-restoration marker (the branches above own those).
			R_flat = R**2 / (A * s**2)
			R_switch = R_flat if crossover == 'flat' else R_flat / 2
			if abs(R) <= R_switch + tol:
				if crossover == 'flat':
					U, dxi, deta = change_scaled_frame(U, dxi, deta, wavelength, s, R, np.inf,
													   safety=safety)
					z_cross = z + abs(R)
					R = np.inf
					logged.append(("flatten", U, s, R, dtau_total, z, z_cross))
				else:
					# direct jump onto the mirror-image diverging frame
					d = abs(R)
					U, dxi, deta = change_scaled_frame(U, dxi, deta, wavelength, s, R, d,
													   safety=safety)
					z_cross = z + d
					R = d
					logged.append(("jump", U, s, R, dtau_total, z, z_cross))
				continue
			step = min(remaining, abs(R) - R_switch)
			U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, step, s, R, s_min=0.0, absorb=absorb)
			dtau_total += dt ; z += step ; remaining -= step
			continue
		if np.isinf(R) and z_cross is not None:
			if z < z_cross - tol:
				# flat frame heading into the focus: split at the crossover
				step = min(remaining, z_cross - z)
				U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, step, s, R, s_min=0.0, absorb=absorb)
				dtau_total += dt ; z += step ; remaining -= step
				if z >= z_cross - tol:
					logged.append(("crossover", U, s, R, dtau_total, z, z_cross))
				continue
			d = z - z_cross
			d_min = A * s**2
			if d >= d_min - tol:
				# safely past the focus: re-factor onto a diverging frame
				U, dxi, deta = change_scaled_frame(U, dxi, deta, wavelength, s, np.inf, d,
												   safety=safety)
				R = d
				z_cross = None
				logged.append(("rediverge", U, s, R, dtau_total, z, z_cross))
				continue
			step = min(remaining, d_min - d)
			U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, step, s, R, s_min=0.0, absorb=absorb)
			dtau_total += dt ; z += step ; remaining -= step
			continue
		if z_cross is not None and not np.isinf(R) and R > 0 and z < z_cross - tol:
			# jump policy: diverging frame carrying the beam through its focus —
			# split at the crossover so the focal plane is logged
			step = min(remaining, z_cross - z)
			U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, step, s, R, s_min=0.0, absorb=absorb)
			dtau_total += dt ; z += step ; remaining -= step
			if z >= z_cross - tol:
				logged.append(("crossover", U, s, R, dtau_total, z, z_cross))
				z_cross = None
			continue
		# flat with no crossover ahead, or diverging: plain scaled propagation
		U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, remaining, s, R, s_min=0.0, absorb=absorb)
		dtau_total += dt ; z += remaining ; remaining = 0.0
	return U, s, R, dtau_total, z, z_cross, logged


def _hybrid_anisotropic(U: np.ndarray, dxi: float, deta: float, wavelength: float,
						remaining: float, s, R, z: float, z_cross,
						safety: float, absorb: float, crossover: str,
						k: float, tol: float, logged: list) -> tuple:
	r"""Anisotropic (per-axis) branch of :func:`propagate_free_scaled_hybrid`.

	Runs the hybrid crossover policy with the two frame axes handled
	independently: each axis carries its own ``(s, R, τ, z_cross)`` and
	flattens / crosses / re-diverges at its own **line focus**, at planes set
	by that axis's own beam-support extent and pitch. Events carry
	axis-suffixed tags (``'flatten-x'``, ``'crossover-y'``, ...). The
	isotropic fast path in the public function never enters here, so
	round-lens columns are untouched.

	Parameters
	----------
	U : np.ndarray
		Scaled field ``(n, n)``.
	dxi, deta : float
		Scaled-coordinate sample spacings.
	wavelength : float
		Wavelength (metres).
	remaining : float
		Segment length still to propagate (metres).
	s, R : float or Sequence[float]
		Frame state at entry (scalar-or-pair).
	z : float
		Physical position at entry (metres).
	z_cross : float or Sequence or None
		Crossover marker(s) at entry; per-axis entries may be ``None``.
	safety : float
		Sampling-guard fraction for the frame changes.
	absorb : float
		Absorbing-boundary margin forwarded to :func:`propagate_free_scaled`.
	crossover : {'flat', 'jump'}
		Crossover-traversal policy (see the public function).
	k : float
		Wavenumber ``2π/λ``.
	tol : float
		Float tolerance on split positions.
	logged : list
		List to append interior states to (owned by the caller).

	Returns
	-------
	tuple
		``(U, s, R, dtau, z, z_cross, logged)`` with per-axis quantities
		joined by :func:`join_axes` (``z_cross`` collapses to ``None`` when
		both axes are clear, a scalar when equal, else an ``(x, y)`` pair).

	Raises
	------
	ValueError
		Only from the frame-change sampling guard; the policy switches frames
		before either axis's singularity is approached.

	Related
	-------
	propagate_free_scaled_hybrid : The public entry point and policy spec.
	"""
	ss = list(axis_components(s))
	RR = list(axis_components(R))
	if z_cross is None:
		zc = [None, None]
	elif np.ndim(z_cross) == 0:
		zc = [float(z_cross), float(z_cross)]
	else:
		zc = [None if z_cross[0] is None else float(z_cross[0]),
			  None if z_cross[1] is None else float(z_cross[1])]
	tau = [0.0, 0.0]
	names = ("x", "y")
	pitches = (abs(dxi), abs(deta))

	def snapshot():
		zj = None if (zc[0] is None and zc[1] is None) else \
			(zc[0] if zc[0] == zc[1] else (zc[0], zc[1]))
		return (join_axes(ss[0], ss[1]), join_axes(RR[0], RR[1]),
				join_axes(tau[0], tau[1]), zj)

	while remaining > tol:
		exts = beam_support_extents(U, dxi, deta)
		fired = False
		dists = [np.inf, np.inf]
		for a in range(2):
			A = k * 1.2 * exts[a] * pitches[a] / (safety * np.pi)
			R_a, s_a = RR[a], ss[a]
			if not np.isinf(R_a) and R_a < 0:
				R_flat = R_a**2 / (A * s_a**2)
				R_switch = R_flat if crossover == 'flat' else R_flat / 2
				if abs(R_a) <= R_switch + tol:
					R_new = list(RR)
					R_new[a] = np.inf if crossover == 'flat' else abs(R_a)
					tag = ("flatten-" if crossover == 'flat' else "jump-") + names[a]
					U, dxi, deta = change_scaled_frame(U, dxi, deta, wavelength,
													   (ss[0], ss[1]), (RR[0], RR[1]),
													   (R_new[0], R_new[1]), safety=safety)
					zc[a] = z + abs(R_a)
					RR[a] = R_new[a]
					s_j, R_j, t_j, z_j = snapshot()
					logged.append((tag, U, s_j, R_j, t_j, z, z_j))
					fired = True
					break
				dists[a] = abs(R_a) - R_switch
			elif np.isinf(R_a) and zc[a] is not None:
				if z < zc[a] - tol:
					dists[a] = zc[a] - z
				else:
					d = z - zc[a]
					d_min = A * s_a**2
					if d >= d_min - tol:
						R_new = list(RR)
						R_new[a] = d
						U, dxi, deta = change_scaled_frame(U, dxi, deta, wavelength,
														   (ss[0], ss[1]), (RR[0], RR[1]),
														   (R_new[0], R_new[1]), safety=safety)
						RR[a] = d
						zc[a] = None
						s_j, R_j, t_j, z_j = snapshot()
						logged.append(("rediverge-" + names[a], U, s_j, R_j, t_j, z, z_j))
						fired = True
						break
					dists[a] = d_min - d
			elif zc[a] is not None and not np.isinf(R_a) and R_a > 0 and z < zc[a] - tol:
				dists[a] = zc[a] - z	# jump policy: split to log the line focus
		if fired:
			continue
		step = min(remaining, dists[0], dists[1])
		heading = [zc[a] is not None and z < zc[a] - tol for a in range(2)]
		U, s_j, R_j, dt = propagate_free_scaled(U, dxi, deta, wavelength, step,
												(ss[0], ss[1]), (RR[0], RR[1]),
												s_min=0.0, absorb=absorb)
		ss = list(axis_components(s_j))
		RR = list(axis_components(R_j))
		dt_x, dt_y = axis_components(dt)
		tau[0] += dt_x
		tau[1] += dt_y
		z += step
		remaining -= step
		for a in range(2):
			if heading[a] and z >= zc[a] - tol:
				s_j, R_j, t_j, z_j = snapshot()
				logged.append(("crossover-" + names[a], U, s_j, R_j, t_j, z, z_j))
				if not np.isinf(RR[a]) and RR[a] > 0:
					zc[a] = None		# jump path: marker consumed at the focus
	s_j, R_j, t_j, z_j = snapshot()
	return U, s_j, R_j, t_j, z, z_j, logged


def aperture_mask(field: np.ndarray, dx: float, dy: float, radius: float,
				  antialias: bool = True) -> np.ndarray:
	r"""Apply a hard circular aperture to a field.

	The physical model is the sharp mask :math:`\Theta(a - r)`; by default it
	is applied **anti-aliased**: edge pixels carry their area-coverage fraction
	(a linear ramp over one pixel — the projection of the sharp mask onto the
	grid), so the mask's above-Nyquist edge content does not fold back and
	propagate as a spurious axis-aligned interference pattern. Every
	representable Fresnel fringe of the sharp edge is unaffected.

	Parameters
	----------
	field : np.ndarray
		Complex field ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	radius : float
		Aperture radius (metres).
	antialias : bool, optional
		Apply the edge-coverage (alias-suppressed) mask, by default True.
		``False`` restores the point-sampled binary mask.

	Returns
	-------
	np.ndarray
		Masked complex field, shape ``(ny, nx)``.

	Related
	-------
	bandlimited_disk : The exactly alias-free initial disk (Source path).
	"""
	return field * aperture_transmission(field.shape, dx, dy, radius, antialias=antialias)


def aperture_transmission(shape: tuple, dx: float, dy: float, radius: float,
						  antialias: bool = True) -> np.ndarray:
	r"""The aperture's transmission :math:`|T| \in [0, 1]`, without applying it.

	Split out from :func:`aperture_mask` so an aperture can be declared as a
	**screen** — the thing the field is multiplied by — rather than applied by
	its own propagation override. That makes an aperture and a phase plate the
	same kind of object: one is a real transmission, the other a complex one,
	and both go through :func:`apply_phase`.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres). On the scaled path these are the *physical*
		spacings ``s·Δξ``, which is what makes a circular aperture correctly an
		ellipse in scaled coordinates on an anisotropic frame.
	radius : float
		Aperture radius (metres).
	antialias : bool, optional
		Return the edge-coverage (alias-suppressed) transmission, by default
		True. ``False`` gives the point-sampled binary disc.

	Returns
	-------
	np.ndarray
		Real transmission in ``[0, 1]``, shape ``shape``.

	Raises
	------
	None

	Related
	-------
	aperture_mask : Applies this to a field.
	bandlimited_disk : The exactly alias-free initial disc (Source path).
	apply_phase : Consumes it once wrapped as a complex screen.

	Notes
	-----
	The antialiased edge is a linear ramp one pixel wide, which is why the
	result is real-valued but not binary. A point-sampled binary disc carries
	the edge's above-Nyquist content folded onto wrong low frequencies.

	Examples
	--------
	>>> aperture_transmission((64, 64), 1e-6, 1e-6, 2e-5)  # doctest: +SKIP
	"""
	X, Y = transverse_coordinates(shape, dx, dy)
	r = np.sqrt(X**2 + Y**2)
	if not antialias:
		return (r <= radius).astype(float)
	px = max(abs(dx), abs(dy))
	return np.clip(0.5 + (radius - r) / px, 0.0, 1.0)


def slit_transmission(shape: tuple, dx: float, dy: float, half_widths: Sequence,
					  antialias: bool = True) -> np.ndarray:
	r"""A rectangular aperture's transmission :math:`|T| \in [0, 1]`: two blade pairs, either open.

	The rectangular counterpart of :func:`aperture_transmission`, for a beam trap
	or energy slit. Each axis gets the same one-pixel linear edge ramp, and the
	two multiply; an axis whose half width is ``None`` is open (``T = 1``).

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres); physical spacings on the scaled path.
	half_widths : Sequence[float or None]
		``(half_width_x, half_width_y)`` in metres; ``None`` leaves an axis open.
	antialias : bool, optional
		Edge-coverage transmission, by default True; ``False`` is binary.

	Returns
	-------
	np.ndarray
		Real transmission in ``[0, 1]``, shape ``shape``.

	Raises
	------
	None

	See Also
	--------
	aperture_transmission : The round aperture.

	Examples
	--------
	>>> slit_transmission((8, 8), 1e-6, 1e-6, (2e-6, None)).shape
	(8, 8)
	"""
	X, Y = transverse_coordinates(shape, dx, dy)
	T = np.ones(shape)
	for coordinate, pitch, width in ((X, dx, half_widths[0]), (Y, dy, half_widths[1])):
		if width is None or np.isinf(width):
			continue
		if antialias:
			T = T * np.clip(0.5 + (float(width) - np.abs(coordinate)) / abs(pitch), 0.0, 1.0)
		else:
			T = T * (np.abs(coordinate) <= width)
	return T


def resample_screen(data: np.ndarray, dx_src: float, dy_src: float,
					shape: tuple, dx: float, dy: float) -> np.ndarray:
	r"""Resample a supplied screen onto the grid actually being propagated.

	A supplied screen — a measured wavefront, a fabricated plate, a Zernike fit
	— comes on whatever grid it was made on, which is rarely the wave grid. It
	is resampled **bilinearly**, deliberately: a hard-edged plate is the
	commonest supplied screen, and band-limited resampling would ring across
	its edge, putting oscillation into a field where the physics has none.
	Bilinear blurs the edge over one pixel instead, which is the same thing
	:func:`aperture_transmission` already does to suppress aliasing.

	Both grids use the :func:`transverse_coordinates` centring, so this is a
	pure change of sampling, not of position.

	Where the target grid extends **beyond** the supplied screen, the screen is
	filled with its **identity**: 0 for a real phase, 1 for a complex
	transmission. That is the same convention as an absent screen — the element
	does nothing where it is not defined. A screen meant to block outside its
	extent must say so by covering the field, because nothing here can tell a
	plate that ends from a plate in a holder.

	Parameters
	----------
	data : np.ndarray
		Screen on its own grid: real phase χ (radians) or complex transmission.
	dx_src, dy_src : float
		Sample spacings of ``data`` (metres).
	shape : tuple of int
		Target field shape ``(ny, nx)``.
	dx, dy : float
		Target sample spacings (metres).

	Returns
	-------
	np.ndarray
		The screen on the target grid, same dtype kind as ``data``.

	Raises
	------
	ValueError
		If a source spacing is zero, which leaves the source grid undefined.

	Related
	-------
	elements.Element._combine_screen : The caller.
	apply_phase : Applies the result.
	aperture_transmission : The same one-pixel edge treatment, for the same reason.

	Notes
	-----
	Complex screens are resampled component-wise, since the interpolator is
	real-valued. Interpolating a transmission's real and imaginary parts is
	correct where the phase varies slowly between samples, which is the same
	condition every other screen operation already assumes.

	Examples
	--------
	>>> resample_screen(plate, 1e-6, 1e-6, (256, 256), 5e-7, 5e-7)  # doctest: +SKIP
	"""
	from scipy.ndimage import map_coordinates
	if dx_src == 0 or dy_src == 0:
		raise ValueError("a supplied screen needs nonzero sample spacings to be resampled; "
						 f"got dx={dx_src}, dy={dy_src}.")
	data = np.asarray(data)
	ny_s, nx_s = data.shape
	X, Y = transverse_coordinates(shape, dx, dy)
	# same centring on both grids, so this is purely a change of sampling
	cols = X / dx_src + nx_s // 2
	rows = Y / dy_src + ny_s // 2
	coords = np.asarray([rows, cols])
	identity = 1.0 if np.iscomplexobj(data) else 0.0
	def _one(a, fill):
		return map_coordinates(a, coords, order=1, mode="constant", cval=fill)
	if np.iscomplexobj(data):
		return _one(data.real, identity) + 1j * _one(data.imag, 0.0)
	return _one(data, identity)


def bandlimited_disk(shape: tuple, dx: float, dy: float, radius: float) -> np.ndarray:
	r"""Exactly alias-free sampling of the sharp disk :math:`\Theta(a - r)`.

	A point-sampled binary disk carries the edge's above-Nyquist frequencies
	folded onto wrong low frequencies; propagated coherently they interfere as
	an axis-aligned grid texture inside the beam. This builder instead
	synthesizes the **band-limited projection** of the same sharp disk from its
	analytic spectrum,

	.. math::

		\tilde\Theta(k_r) = 2\pi a^2 \, \frac{J_1(a k_r)}{a k_r}
		\qquad (\pi a^2 \text{ at } k_r = 0),

	sampled on the discrete frequency grid up to Nyquist and inverse-FFT'd:
	every representable frequency is exact and nothing folds. The physical
	Fresnel edge diffraction is fully preserved; only the numerical aliasing
	is removed. The band limit itself shows as Gibbs ripple at the edge — the
	honest sampled representation of a discontinuity.

	Parameters
	----------
	shape : tuple of int
		Field shape ``(ny, nx)``.
	dx, dy : float
		Sample spacings (metres).
	radius : float
		Disk radius ``a`` (metres).

	Returns
	-------
	np.ndarray
		Complex disk field, shape ``(ny, nx)``, centred per
		:func:`transverse_coordinates` (unit interior, zero exterior, Gibbs
		ripple at the edge).

	Related
	-------
	aperture_mask : The anti-aliased *mask* form for fields mid-column.

	Notes
	-----
	Uses ``scipy.special.j1`` when available; otherwise falls back to an
	8×-supersampled area-coverage mask (aliasing attenuated rather than
	exactly zero).
	"""
	ny, nx = shape
	try:
		from scipy.special import j1
	except ImportError:
		# fallback: 8x-supersampled coverage, block-averaged (sinc^2-attenuated folding)
		ss = 8
		Xf, Yf = transverse_coordinates((ny * ss, nx * ss), dx / ss, dy / ss)
		fine = (np.sqrt(Xf**2 + Yf**2) <= radius).astype(float)
		return fine.reshape(ny, ss, nx, ss).mean(axis=(1, 3)).astype(complex)
	kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
	ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
	KX, KY = np.meshgrid(kx, ky)
	KR = np.sqrt(KX**2 + KY**2)
	with np.errstate(invalid="ignore", divide="ignore"):
		F = np.where(KR == 0, np.pi * radius**2,
					 2 * np.pi * radius**2 * j1(radius * KR) / (radius * KR))
	# continuous inverse FT -> DFT samples on the centred grid
	disk = np.fft.fftshift(np.fft.ifft2(F)) / (abs(dx) * abs(dy))
	return disk.real.astype(complex)


# ---------------------------------------------------------------------------
# Collins (linear canonical) propagation: one step through any linear map
# ---------------------------------------------------------------------------
#
# The field is carried on a *lattice*: sample (ix, iy) sits at
# ``xi = L @ (ix - nx//2, iy - ny//2)`` relative to the beam's central ray,
# so a magnification, a Larmor rotation or a shear is a change of ``L`` and
# never a resampling. A quadratic phase ``exp(i pi/lambda xi^T Q xi)`` is
# carried analytically as the 2 x 2 curvature ``Q`` (a full matrix, so a
# general astigmatic beam needs nothing special), and the central ray's
# position and angle travel with the rays, outside the array.

def collins_blocks(matrix) -> tuple:
	r"""Split a 4 × 4 paraxial ray map into its 2 × 2 Collins blocks.

	The ray vector is ordered ``(x, xt, y, yt)`` as rayTEM's ``convention``;
	Collins' form groups positions and angles:
	:math:`(\mathbf x', \boldsymbol\theta') = (A\mathbf x + B\boldsymbol\theta,
	C\mathbf x + D\boldsymbol\theta)`.

	Parameters
	----------
	matrix : array_like
		The 4 × 4 map, rows and columns ``(x, xt, y, yt)``.

	Returns
	-------
	tuple of numpy.ndarray
		``(A, B, C, D)``, each 2 × 2 (rows and columns ``x, y``).

	Raises
	------
	ValueError
		If ``matrix`` is not 4 × 4.

	Examples
	--------
	>>> A, B, C, D = collins_blocks(np.eye(4))
	>>> A.tolist(), B.tolist()
	([[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]])
	"""
	M = np.asarray(matrix, dtype=float)
	if M.shape != (4, 4):
		raise ValueError(f"collins_blocks needs a 4 x 4 (x, xt, y, yt) map; got shape {M.shape}.")
	pos, ang = [0, 2], [1, 3]
	return (M[np.ix_(pos, pos)], M[np.ix_(pos, ang)],
			M[np.ix_(ang, pos)], M[np.ix_(ang, ang)])


def _symmetric(m: np.ndarray) -> np.ndarray:
	"""Return the symmetric part of a 2 × 2 matrix.

	Parameters
	----------
	m : numpy.ndarray
		A 2 × 2 matrix that is symmetric up to rounding.

	Returns
	-------
	numpy.ndarray
		``(m + m.T) / 2``.
	"""
	return 0.5 * (m + m.T)


def _index_grid(shape: tuple) -> tuple:
	"""Return the centred index coordinates ``(ux, uy)`` of a ``(ny, nx)`` grid.

	Parameters
	----------
	shape : tuple of int
		``(ny, nx)``.

	Returns
	-------
	tuple of numpy.ndarray
		``(UX, UY)``, each ``(ny, nx)``, zero at index ``(ny//2, nx//2)`` as
		:func:`transverse_coordinates` places its origin.
	"""
	ny, nx = shape
	return np.meshgrid(np.arange(nx) - nx // 2, np.arange(ny) - ny // 2)


def _quadratic_form(Q: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
	"""Evaluate ``[X, Y] Q [X, Y]^T`` pointwise for a symmetric 2 × 2 ``Q``.

	Parameters
	----------
	Q : numpy.ndarray
		Symmetric 2 × 2 matrix.
	X, Y : numpy.ndarray
		Coordinates, broadcastable.

	Returns
	-------
	numpy.ndarray
		``Q00 X² + 2 Q01 X Y + Q11 Y²``.
	"""
	return Q[0, 0] * X**2 + 2.0 * Q[0, 1] * X * Y + Q[1, 1] * Y**2


class CollinsPlan:
	r"""One Collins step, planned for a given input grid: kernels precomputed, applied in O(N log N).

	A linear paraxial system with ray map :math:`M = \begin{pmatrix}A&B\\C&D\end{pmatrix}`
	carries a scalar wave by the Collins integral (the linear canonical
	transform of :math:`M`). The field arrives as samples ``f`` on a lattice
	``L`` with a carried curvature ``Q``; the curvature is folded into the map
	as a thin lens, :math:`M_{\rm eff} = M\begin{pmatrix}I&0\\Q&I\end{pmatrix}`,
	and the step is then evaluated in whichever form the grid samples:

	- **near** — :math:`M_{\rm eff} = \begin{pmatrix}A&0\\C&A^{-T}\end{pmatrix}
	  \begin{pmatrix}I&Z\\0&I\end{pmatrix}`, :math:`Z = A^{-1}B`: a Fresnel
	  step with the matrix "distance" ``Z`` (one k-space multiplication on
	  the input grid), then an imaging map: lattice ``A L``, curvature
	  :math:`CA^{-1}`, amplitude :math:`|\det A|^{-1/2}`. Used where the
	  Fresnel transfer function is sampled (near an image plane).
	- **far** — chirp · FFT · chirp: :math:`P = B^{-1}A` multiplies the input,
	  one FFT, output lattice :math:`\lambda B L^{-T}N^{-1}`, curvature
	  :math:`DB^{-1}`. Used where the input chirp is sampled (near a
	  diffraction plane, including :math:`A = 0`).
	- **mixed** — neither holds for both axes (a line focus, a strong
	  stigmator): the Fresnel step is diagonalised in index coordinates (the
	  field is resampled once onto that eigen-lattice if it is not already
	  diagonal) and each axis takes the near or far 1-D form it samples,
	  before the imaging map.

	The two sampling conditions are exact complements per axis, so one of
	the 1-D forms always holds; nothing in the step depends on crossovers.

	Parameters
	----------
	shape : tuple of int
		Input field shape ``(ny, nx)``.
	lattice : array_like
		2 × 2 input lattice ``L`` (metres per index step; column 0 for x
		indices, column 1 for y).
	curvature : array_like
		2 × 2 symmetric input curvature ``Q`` (1/m): the field carries
		:math:`e^{i\pi\xi^TQ\xi/\lambda}`.
	wavelength : float
		Wavelength (metres).
	matrix : array_like
		The 4 × 4 ray map ``(x, xt, y, yt)`` of the step.

	Attributes
	----------
	form : str
		``"near"``, ``"far"`` or ``"mixed"``.
	lattice_out : numpy.ndarray
		The output lattice.
	curvature_out : numpy.ndarray
		The output curvature.
	shape : tuple of int
		The input (and output) field shape.

	Methods
	-------
	apply(field)
		Carry one input field through the step.

	Raises
	------
	ValueError
		If the map is singular for this sampling: neither ``A`` nor ``B``
		invertible, or ``A`` singular and the far form's input chirp
		undersampled.

	See Also
	--------
	collins_propagate : Plan and apply in one call.
	collins_intensity_on_grid : Sample the result on a detector.

	Notes
	-----
	Global phases (the carrier and the Gouy phase) are dropped: they change
	no intensity downstream. The step is unitary: ``sum(|f|²)·|det L|`` is
	conserved by every form (Parseval for the FFTs, the Jacobian for the
	lattice maps); the periodic FFT wraps a beam that outgrows its grid, as
	the fixed-grid path does without an absorber.

	References
	----------
	S. A. Collins, "Lens-system diffraction integral written in terms of
	matrix optics", J. Opt. Soc. Am. 60, 1168 (1970).

	Examples
	--------
	A 2f system (lens of focal length f between two drifts f) is a Fourier
	transform, planned in the far form:

	>>> f = 0.01; lam = 2.5e-12
	>>> M = np.array([[0, f, 0, 0], [-1/f, 0, 0, 0], [0, 0, 0, f], [0, 0, -1/f, 0]])
	>>> CollinsPlan((64, 64), np.eye(2) * 1e-10, np.zeros((2, 2)), lam, M).form
	'far'
	"""

	def __init__(self, shape: tuple, lattice, curvature, wavelength: float, matrix) -> None:
		"""Plan the step: choose its form and precompute its kernels.

		Parameters
		----------
		shape, lattice, curvature, wavelength, matrix
			As the class.

		Raises
		------
		ValueError
			As the class.
		"""
		self.shape = (int(shape[0]), int(shape[1]))
		ny, nx = self.shape
		L = np.asarray(lattice, dtype=float).reshape(2, 2)
		Q = _symmetric(np.asarray(curvature, dtype=float).reshape(2, 2))
		lam = float(wavelength)
		A, B, C, D = collins_blocks(matrix)
		# fold the carried curvature in as a thin lens
		A, C = A + B @ Q, C + D @ Q
		N = np.array([nx, ny], dtype=float)
		self._lattice_in = L
		self._steps: list = []
		self._scale = 1.0
		a_ok = np.linalg.cond(A) < 1e12
		b_ok = np.linalg.cond(B) < 1e12
		if a_ok:
			Ainv = np.linalg.inv(A)
			Linv = np.linalg.inv(L)
			S = _symmetric(lam * Linv @ (Ainv @ B) @ Linv.T)	# Fresnel matrix in index units
			near_ok = bool(np.all(np.abs(S).sum(axis=1) <= N))
			far_ok = False
			if not near_ok and b_ok:
				T = _symmetric(L.T @ np.linalg.inv(B) @ A @ L / lam)
				far_ok = bool(np.all(np.abs(T) @ N <= 1.0))
			if near_ok:
				self.form = "near"
				self._plan_near(S, N)
				self._plan_imaging(A, C, L, np.zeros((2, 2)))
			elif far_ok:
				self.form = "far"
				self._plan_far(A, B, D, L, lam, N)
			else:
				self.form = "mixed"
				L_cur, Qf = self._plan_mixed(S, L, lam, N)
				self._plan_imaging(A, C, L_cur, Qf)
		elif b_ok:
			T = _symmetric(L.T @ np.linalg.inv(B) @ A @ L / lam)
			if not np.all(np.abs(T) @ N <= 1.0):
				raise ValueError("Collins step: A is singular and the far form's input chirp is undersampled "
								 f"on this {ny} x {nx} grid; use a finer pixel or split the run before this plane.")
			self.form = "far"
			self._plan_far(A, B, D, L, lam, N)
		else:
			raise ValueError("Collins step: neither A nor B of the ray map is invertible; the map is degenerate.")

	def _plan_near(self, S: np.ndarray, N: np.ndarray) -> None:
		"""Precompute the near form's Fresnel transfer function on the FFT grid.

		Parameters
		----------
		S : numpy.ndarray
			Symmetric 2 × 2 Fresnel matrix in index units (index²).
		N : numpy.ndarray
			``(nx, ny)``.
		"""
		if np.abs(S).max() < 1e-9:
			return		# a pure imaging map: nothing to propagate
		ny, nx = self.shape
		NX, NY = np.meshgrid(np.fft.fftfreq(nx), np.fft.fftfreq(ny))	# cycles per index
		H = np.exp(-1j * np.pi * _quadratic_form(S, NX, NY))
		self._steps.append(("kspace", H, (0, 1)))

	def _plan_far(self, A, B, D, L, lam: float, N: np.ndarray) -> None:
		"""Precompute the far form: input chirp, FFT, output lattice and curvature.

		Parameters
		----------
		A, B, D : numpy.ndarray
			Blocks of the effective map.
		L : numpy.ndarray
			Input lattice.
		lam : float
			Wavelength (metres).
		N : numpy.ndarray
			``(nx, ny)``.
		"""
		Binv = np.linalg.inv(B)
		UX, UY = _index_grid(self.shape)
		X = L[0, 0] * UX + L[0, 1] * UY
		Y = L[1, 0] * UX + L[1, 1] * UY
		chirp = np.exp(1j * np.pi / lam * _quadratic_form(_symmetric(Binv @ A), X, Y))
		scale = abs(np.linalg.det(L)) / (lam * np.sqrt(abs(np.linalg.det(B))))
		ny, nx = self.shape
		if nx % 2 == 0 and ny % 2 == 0:
			# the centred DFT, fftshift(fft2(ifftshift(.))), is a plain FFT between
			# two checkerboards on an even grid: fold them (and the scale) into
			# the precomputed arrays, so a frame is one multiply, one FFT, one multiply
			board = np.outer((-1.0) ** np.arange(ny), (-1.0) ** np.arange(nx))
			self._steps.append(("multiply", chirp * board * scale))
			self._steps.append(("fft2_raw", None))
			self._steps.append(("multiply", board * (-1.0) ** (nx // 2 + ny // 2)))
		else:
			self._steps.append(("multiply", chirp))
			self._steps.append(("fft2", None))
			self._scale = scale
		self.lattice_out = lam * B @ np.linalg.inv(L).T @ np.diag(1.0 / N)
		self.curvature_out = _symmetric(D @ Binv)

	def _plan_mixed(self, S: np.ndarray, L: np.ndarray, lam: float, N: np.ndarray) -> tuple:
		"""Precompute the mixed form's per-axis Fresnel steps, on the eigen-lattice of ``S``.

		Parameters
		----------
		S : numpy.ndarray
			Symmetric 2 × 2 Fresnel matrix in index units.
		L : numpy.ndarray
			Input lattice.
		lam : float
			Wavelength (metres).
		N : numpy.ndarray
			``(nx, ny)``.

		Returns
		-------
		tuple
			``(L_cur, Qf)``: the lattice and the curvature after the Fresnel
			steps, before the imaging map.
		"""
		ny, nx = self.shape
		scale = max(abs(S[0, 0]), abs(S[1, 1]), 1e-300)
		if abs(S[0, 1]) > 1e-9 * scale:
			# rotate the index axes onto S's eigenvectors: u = V u'
			w, V = np.linalg.eigh(S)
			UX, UY = _index_grid(self.shape)
			src_x = V[0, 0] * UX + V[0, 1] * UY + nx // 2
			src_y = V[1, 0] * UX + V[1, 1] * UY + ny // 2
			self._steps.append(("resample", np.array([src_y, src_x])))
			L = L @ V
			S = np.diag(w)
		Qf = np.zeros((2, 2))
		L_cur = L.copy()
		for j, axis in ((0, 1), (1, 0)):			# x indices run along array axis 1
			a, n = float(S[j, j]), int(N[j])
			if abs(a) < 1e-9:
				continue
			if abs(a) <= n:
				nu = np.fft.fftfreq(n)
				H = np.exp(-1j * np.pi * a * nu**2)
				self._steps.append(("kspace", H[:, None] if axis == 0 else H[None, :], (axis,)))
			else:
				u = np.arange(n) - n // 2
				chirp = np.exp(1j * np.pi * u**2 / a)
				self._steps.append(("multiply_axis", chirp, axis))
				self._steps.append(("fft1", axis))
				self._scale /= np.sqrt(abs(a))
				Linv = np.linalg.inv(L_cur)
				Qf = Qf + (lam / a) * np.outer(Linv[j], Linv[j])
				L_cur = L_cur.copy()
				L_cur[:, j] *= a / n
		return L_cur, Qf

	def _plan_imaging(self, A: np.ndarray, C: np.ndarray, L: np.ndarray, Qf: np.ndarray) -> None:
		"""Close a near or mixed step with the imaging map ``x = A xi``.

		Parameters
		----------
		A, C : numpy.ndarray
			Blocks of the effective map.
		L : numpy.ndarray
			Lattice after the Fresnel step.
		Qf : numpy.ndarray
			Curvature after the Fresnel step.
		"""
		Ainv = np.linalg.inv(A)
		self._scale /= np.sqrt(abs(np.linalg.det(A)))
		self.lattice_out = A @ L
		self.curvature_out = _symmetric(C @ Ainv + Ainv.T @ Qf @ Ainv)

	def apply(self, field: np.ndarray) -> np.ndarray:
		"""Carry one input field through the planned step.

		Parameters
		----------
		field : numpy.ndarray
			Complex samples ``(ny, nx)`` on the planned input lattice.

		Returns
		-------
		numpy.ndarray
			The output samples on :attr:`lattice_out`, carrying
			:attr:`curvature_out`.

		Raises
		------
		ValueError
			If ``field`` does not have the planned shape.
		"""
		field = as_ndarray(field)[...]
		if array_backend is not None and array_backend._is_tensor(field):
			return self._apply_backend(field)
		f = np.asarray(field)
		if f.shape != self.shape:
			raise ValueError(f"CollinsPlan was planned for shape {self.shape}; got {f.shape}.")
		from scipy import fft as sfft
		f = f.astype(complex, copy=True)
		for step in self._steps:
			kind = step[0]
			if kind == "kspace":
				_, H, axes = step
				f = sfft.ifftn(sfft.fftn(f, axes=axes, workers=-1) * H, axes=axes, workers=-1)
			elif kind == "multiply":
				f *= step[1]
			elif kind == "fft2_raw":
				f = sfft.fft2(f, workers=-1, overwrite_x=True)
			elif kind == "multiply_axis":
				_, chirp, axis = step
				f *= chirp[:, None] if axis == 0 else chirp[None, :]
			elif kind == "fft2":
				f = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(f)))
			elif kind == "fft1":
				axis = step[1]
				f = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(f, axes=axis), axis=axis), axes=axis)
			elif kind == "resample":
				from scipy.ndimage import map_coordinates
				coords = step[1]
				f = (map_coordinates(f.real, coords, order=3, mode="constant", cval=0.0)
					 + 1j * map_coordinates(f.imag, coords, order=3, mode="constant", cval=0.0))
		return f * self._scale if self._scale != 1.0 else f


	def _apply_backend(self, field):
		"""Apply the same planned optical steps using SEA's numerical adapters.

		Parameters
		----------
		field : array-like
			Complex field on the requested device.

		Returns
		-------
		array-like
			Propagated field, preserving backend and device.

		Raises
		------
		NotImplementedError
			If a planned rotated mixed step needs unsupported cubic interpolation.
		"""
		b = array_backend
		if field.shape != self.shape:
			raise ValueError(f'CollinsPlan expected {self.shape}; got {field.shape}.')
		if any(step[0] == 'resample' for step in self._steps):
			raise NotImplementedError('Torch rotated mixed Collins resampling needs cubic B-spline support.')
		f = b.copy(field)
		for step in self._steps:
			kind = step[0]
			if kind == 'kspace':
				_, kernel, axes = step
				f = b.fftn(b.fftn(f, axes=axes) * b.asarray_like(kernel, f), axes=axes, inverse=True)
			elif kind == 'multiply':
				f = f * b.asarray_like(step[1], f)
			elif kind == 'fft2_raw':
				f = b.fftn(f, axes=(0, 1))
			elif kind == 'multiply_axis':
				_, chirp, axis = step
				kernel = chirp[:, None] if axis == 0 else chirp[None, :]
				f = f * b.asarray_like(kernel, f)
			elif kind in ('fft2', 'fft1'):
				axes = (0, 1) if kind == 'fft2' else (step[1],)
				f = b.fftshift(b.fftn(b.ifftshift(f, axes=axes), axes=axes), axes=axes)
		return f * self._scale


def collins_propagate(field: np.ndarray, lattice, curvature, wavelength: float, matrix) -> tuple:
	r"""Carry a field through a linear paraxial map in one Collins step.

	Plans the step (:class:`CollinsPlan`) and applies it. The field is
	relative to the beam's central ray; the caller moves the central ray
	itself with the affine ray map.

	Parameters
	----------
	field : numpy.ndarray
		Complex samples ``(ny, nx)``.
	lattice : array_like
		2 × 2 lattice ``L`` of the samples (metres per index step).
	curvature : array_like
		2 × 2 symmetric curvature ``Q`` the field carries (1/m).
	wavelength : float
		Wavelength (metres).
	matrix : array_like
		4 × 4 ray map ``(x, xt, y, yt)``.

	Returns
	-------
	tuple
		``(field_out, lattice_out, curvature_out, form)``.

	Raises
	------
	ValueError
		From :class:`CollinsPlan`.

	See Also
	--------
	CollinsPlan : The step, reusable for many fields on one grid.

	Examples
	--------
	A drift keeps the lattice and propagates in the near form:

	>>> f = gaussian_field((64, 64), 1e-9, 1e-9, 5e-9)  # doctest: +SKIP
	>>> M = np.eye(4); M[0, 1] = M[2, 3] = 1e-6
	>>> out, L, Q, form = collins_propagate(f, np.eye(2) * 1e-9, np.zeros((2, 2)), 2.5e-12, M)  # doctest: +SKIP
	"""
	plan = CollinsPlan(np.shape(field), lattice, curvature, wavelength, matrix)
	return plan.apply(field), plan.lattice_out, plan.curvature_out, plan.form


def collins_field_at(field: np.ndarray, lattice, center, tilt, curvature, wavelength: float,
					 x, y) -> np.ndarray:
	r"""Evaluate a Collins-carried wave at physical points.

	:math:`\psi(\mathbf x) = f(L^{-1}\boldsymbol\xi)\,
	e^{i\pi\boldsymbol\xi^TQ\boldsymbol\xi/\lambda + 2\pi i\,\mathbf t\cdot\boldsymbol\xi/\lambda}`,
	:math:`\boldsymbol\xi = \mathbf x - \mathbf x_0`, with ``f`` interpolated
	(cubic) between its samples and the phases exact.

	Parameters
	----------
	field : numpy.ndarray
		Complex samples ``(ny, nx)``.
	lattice : array_like
		2 × 2 lattice.
	center : array_like
		Central ray position ``(x0, y0)`` (metres).
	tilt : array_like
		Central ray angle ``(xt0, yt0)`` (radians).
	curvature : array_like
		2 × 2 curvature (1/m).
	wavelength : float
		Wavelength (metres).
	x, y : array_like
		Physical coordinates (metres), broadcastable.

	Returns
	-------
	numpy.ndarray
		Complex ψ at the points (zero outside the sampled lattice).

	Raises
	------
	None

	See Also
	--------
	collins_intensity_on_grid : Intensity integrated over detector pixels.
	"""
	from scipy.ndimage import map_coordinates
	f = np.asarray(field)
	ny, nx = f.shape
	L = np.asarray(lattice, dtype=float).reshape(2, 2)
	Q = _symmetric(np.asarray(curvature, dtype=float).reshape(2, 2))
	X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
	xi_x, xi_y = X - float(center[0]), Y - float(center[1])
	Linv = np.linalg.inv(L)
	ux = Linv[0, 0] * xi_x + Linv[0, 1] * xi_y
	uy = Linv[1, 0] * xi_x + Linv[1, 1] * xi_y
	coords = np.array([uy.ravel() + ny // 2, ux.ravel() + nx // 2])
	samples = (map_coordinates(f.real, coords, order=3, mode="constant", cval=0.0)
			   + 1j * map_coordinates(f.imag, coords, order=3, mode="constant", cval=0.0)).reshape(X.shape)
	phase = np.pi / wavelength * (_quadratic_form(Q, xi_x, xi_y)
								  + 2.0 * (float(tilt[0]) * xi_x + float(tilt[1]) * xi_y))
	return samples * np.exp(1j * phase)


def collins_intensity_on_grid(field: np.ndarray, lattice, center, shape: tuple, dx: float, dy: float,
							  grid_center=(0.0, 0.0)) -> np.ndarray:
	r"""Integrate a Collins-carried wave's intensity over the pixels of a detector grid.

	Each sample carries power :math:`|f|^2|\det L|`. When the samples are
	finer than the pixels each sample's power is shared bilinearly between
	the four pixels around it (cloud-in-cell: the power is conserved
	exactly, and the result is continuous in the sample positions); when
	they are coarser, :math:`|f|^2` is
	interpolated (linear) at the pixel centres and multiplied by the pixel
	area. The curvature and tilt are phases and do not enter.

	Parameters
	----------
	field : numpy.ndarray
		Complex samples ``(ny, nx)``.
	lattice : array_like
		2 × 2 lattice.
	center : array_like
		Central ray position ``(x0, y0)`` on the detector plane (metres).
	shape : tuple of int
		Detector shape ``(rows, cols)``.
	dx, dy : float
		Pixel pitch along x (columns) and y (rows), metres.
	grid_center : array_like, optional
		Physical position of the detector's centre pixel ``(rows//2,
		cols//2)``, by default the axis.

	Returns
	-------
	numpy.ndarray
		Power per pixel, ``shape``; it sums to the power that lands on the
		detector.

	Raises
	------
	None

	See Also
	--------
	collins_field_at : The complex field at points.
	"""
	field = as_ndarray(field)[...]
	if array_backend is not None and array_backend._is_tensor(field):
		return _collins_backend_intensity(field, lattice, center, shape, dx, dy, grid_center)
	f = np.asarray(field)
	ny, nx = f.shape
	rows, cols = int(shape[0]), int(shape[1])
	L = np.asarray(lattice, dtype=float).reshape(2, 2)
	cell = abs(np.linalg.det(L))
	power = np.abs(f) ** 2
	if cell <= abs(dx * dy):
		# cloud-in-cell: each sample's power is shared bilinearly between the four
		# pixels around it, so the result is continuous in the sample positions
		# (nearest-pixel binning flips samples that sit on a pixel edge)
		UX, UY = _index_grid((ny, nx))
		X = L[0, 0] * UX + L[0, 1] * UY + float(center[0]) - float(grid_center[0])
		Y = L[1, 0] * UX + L[1, 1] * UY + float(center[1]) - float(grid_center[1])
		cx = (X / dx + cols // 2).ravel()
		cy = (Y / dy + rows // 2).ravel()
		c0, r0 = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
		fx, fy = cx - c0, cy - r0
		weight = (power * cell).ravel()
		flat = np.zeros(rows * cols)
		for dc, dr, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
						  (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
			c, r = c0 + dc, r0 + dr
			inside = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
			flat += np.bincount(r[inside] * cols + c[inside], weights=(weight * w)[inside],
								minlength=rows * cols)
		return flat.reshape(rows, cols)
	from scipy.ndimage import map_coordinates
	PX, PY = np.meshgrid((np.arange(cols) - cols // 2) * dx + float(grid_center[0]) - float(center[0]),
						 (np.arange(rows) - rows // 2) * dy + float(grid_center[1]) - float(center[1]))
	Linv = np.linalg.inv(L)
	ux = Linv[0, 0] * PX + Linv[0, 1] * PY
	uy = Linv[1, 0] * PX + Linv[1, 1] * PY
	density = map_coordinates(power, np.array([uy + ny // 2, ux + nx // 2]), order=1,
							  mode="constant", cval=0.0)
	return density * abs(dx * dy)


def _collins_backend_intensity(field, lattice, center, shape, dx, dy, grid_center):
    """Integrate detector pixels on a tensor's device using SEA adapters.

    Parameters
    ----------
    field : array-like
        Backend-native complex wave.
    lattice, center, shape, dx, dy, grid_center : object
        Calibrated optical frame and detector geometry, as in collins_intensity_on_grid.

    Returns
    -------
    array-like
        Integrated pixel powers on the input backend.
    """
    b = array_backend
    ny, nx = field.shape
    rows, cols = map(int, shape)
    L = np.asarray(lattice, dtype=float).reshape(2, 2)
    cell = abs(np.linalg.det(L))
    power = b.absolute(field)**2
    if cell <= abs(dx*dy):
        UX, UY = _index_grid((ny,nx))
        X = L[0,0]*UX+L[0,1]*UY+float(center[0])-float(grid_center[0])
        Y = L[1,0]*UX+L[1,1]*UY+float(center[1])-float(grid_center[1])
        cx, cy = (X/dx+cols//2).ravel(), (Y/dy+rows//2).ravel()
        c0, r0 = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
        fx, fy = cx-c0, cy-r0
        weights = (power*cell).reshape(-1)
        out = b.zeros_like_shape((rows*cols,), weights)
        for dc,dr,w in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
            c,r = c0+dc,r0+dr
            inside = (c>=0)&(c<cols)&(r>=0)&(r<rows)
            mask = b.asarray_like(inside, weights, bool)
            out = out+b.scatter_sum(r[inside]*cols+c[inside], weights[mask]*b.asarray_like(w[inside],weights),rows*cols)
        return out.reshape(rows,cols)
    PX,PY = np.meshgrid((np.arange(cols)-cols//2)*dx+float(grid_center[0])-float(center[0]),
                       (np.arange(rows)-rows//2)*dy+float(grid_center[1])-float(center[1]))
    inverse = np.linalg.inv(L)
    ux,uy = inverse[0,0]*PX+inverse[0,1]*PY,inverse[1,0]*PX+inverse[1,1]*PY
    density = b.sample_coordinates2d(power, np.array([uy+ny//2,ux+nx//2]), order=1)
    return density*abs(dx*dy)
