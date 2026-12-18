from __future__ import annotations

from typing import Sequence, Literal
from numpy.typing import ArrayLike

import numpy as xp
flag_gpu = False
import traceback,inspect
from warnings import warn

from .seashells import SEASerializable
from .aberrations import Aberrations, KRIVANEK_TERMS
from .moments import GaussianMomentClosure, center_monomials, kick_moments

from copy import deepcopy
from functools import wraps
from difflib import get_close_matches
from weakref import WeakSet

# CONVENTION: a ray is a purely *geometric* state vector: lateral positions (x,y),
# angles (xt,yt, "t" for theta θ or tilt), position down the column (z), and energy (E).
# rays at a given position are 2D: a list of these sextuplets (grab the 'x' column to grab
# each ray's x position, for example). rays throughout the microscope are 3D: a list of the above.
# Intensity (I) and cumulative Larmor rotation (R) are NOT ray coordinates - they are tracked
# as separate parallel arrays alongside the rays (see MicroscopeSection/Microscope .I and .R)
# because they do not participate in the ray-transfer matrix and would otherwise masquerade as
# geometric coordinates. This keeps transfer matrices purely geometric.
# The columnByName function is used universally, so additional geometric columns can be added
# (or reordered) without every Element needing to be updated.

convention = ["x","xt","y","yt","z","E"] # TODO: should z be in the rays matrix? i *think* we want path_length in the rays matrix (since this is the phase of an electron), but right now we use z to denote the plane position. if we switch to path_length, we MUST ALSO implement z as a Rays object attribute (like R or I) which denotes the z position of the planes in the rays matrix. I have already started implementing this (propagate_rays needs to track a list of z values), but left it commented out
# given a keyword, return the column associated. r0[:,columnByName('x')] should return every ray's x position
def columnByName(name):
	return convention.index(name)
# given a transfer_matrix defined by a subset of columns (e.g. a 2x2 lens for focusing in x only) "inflate" out to 7x7 based on convention set by columnByName. [ x₂ θ₂ ] = [2x2] @ [ x₁ θ₁ ] (https://en.wikipedia.org/wiki/Ray_transfer_matrix_analysis) would become [ x₂ xθ₂ y₂ yθ₂ ....] = [7x7] @ [ x₁ xθ₁ y₁ yθ₁....]
def fix_mat_dims(m,columnNames):
	new=xp.eye(len(convention))
	for i,n1 in enumerate(columnNames):
		for j,n2 in enumerate(columnNames):
			new[columnByName(n1),columnByName(n2)]=m[i,j]
	return new
# similar to fix_mat_dims, but for rays
def fix_ray_dims(rays,columnNames):
	new=xp.zeros((len(rays),len(convention)))
	for i,name in enumerate(columnNames):
		new[:,columnByName(name)]=rays[:,i]
	return new

# Rays object contains an array with n_planes,n_rays,xyxtytetc indices (all rays at all points in the column) or n_rays,xyxtytetc indices (a set of rays at a given point in the column), and tracks current and rotation parameters. if we did matrix operations on rays (as arrays) previously, we should still be able to do that
# Intensity is tracked per-ray (masked rays are zeroed), and per-plane (tracking the total beam intensity as apertures reduce the total intensity). mean(I_per_ray) for a given plane should yield similar result (but not exactly) to I_per_plane, since I_per_plane will use the smooth Aperture.transmitted_fraction() (non-stepped function for intensity, as rays cross the aperture edge).
class Rays():
	def __init__(self, rays:xp.ndarray, R:float=0, I_per_ray:float=1,reference_frame:str="stationary",I_per_plane:float=None):
		self.rays = xp.asarray(rays)
		shape = self.rays.shape[:-1]							# indices: n_planes,n_rays,xyxtyt or n_rays,xyxtyt or just xyxtyt
		self.R = xp.broadcast_to(xp.asarray(R),shape).copy()	# indices: n_planes,n_rays or just n_rays
		self.I_per_ray = xp.broadcast_to(xp.asarray(I_per_ray),shape).copy()
		self.reference_frame = reference_frame
		self.I_per_plane = (xp.sum(self.I_per_ray,axis=-1 if self.I_per_ray.ndim else None)
								if I_per_plane is None else xp.asarray(I_per_plane).copy())
		if I_per_plane is not None and self.rays.ndim == 3:
			self.I_per_plane = xp.broadcast_to(self.I_per_plane,len(self.rays)).copy()
		self.boundary_ray = self._default_boundary_ray(self.rays)

		#self.z = z												# indices: n_planes, or just a float
	@staticmethod
	def _default_boundary_ray(rays):
		if rays.ndim == 1:
			return xp.stack((rays,rays)).copy()
		def edge(plane,pos,angle):
			vals = xp.abs(plane[:,columnByName(pos)])
			inds = xp.flatnonzero(vals == xp.amax(vals))
			return plane[inds[xp.argmax(xp.abs(plane[inds,columnByName(angle)]))]]
		planes = rays[None,:] if rays.ndim == 2 else rays
		boundary = xp.stack([xp.stack((edge(plane,"x","xt"),edge(plane,"y","yt"))) for plane in planes])
		return boundary[0].copy() if rays.ndim == 2 else boundary.copy()
	def __array__(self, dtype=None):
		return xp.asarray(self.rays, dtype=dtype)
	def __getattr__(self, key):
		return getattr(self.rays, key)
	def __str__(self):
		return "\n".join([ k+": "+str(getattr(self,k)) for k in ["rays","R","I_per_ray","I_per_plane"] ])
	def copy(self):
		result = object.__new__(type(self))
		result.__dict__ = deepcopy(self.__dict__)
		return result
	@staticmethod
	def _same(a,b):
		if type(a) is not type(b):
			return False
		if isinstance(a,dict):
			return a.keys() == b.keys() and all(Rays._same(a[k],b[k]) for k in a)
		if isinstance(a,(list,tuple)):
			return len(a) == len(b) and all(Rays._same(x,y) for x,y in zip(a,b))
		if hasattr(a,"__dict__"):
			return Rays._same(vars(a),vars(b))
		try:
			return bool(xp.all(a == b))
		except Exception:
			return False
	@classmethod
	def _combine(cls, items, ndim):
		items = list(items)
		if not items or any(not isinstance(r,Rays) or r.rays.ndim != ndim for r in items):
			raise ValueError(f"expected one or more {ndim}-D Rays objects")
		shape = items[0].rays.shape[1:] if ndim == 3 else items[0].rays.shape
		if any((r.rays.shape[1:] if ndim == 3 else r.rays.shape) != shape for r in items):
			raise ValueError("all Rays objects must have matching ray shapes")
		if any(r.reference_frame != items[0].reference_frame for r in items[1:]):
			raise ValueError("all Rays objects must use the same reference frame")
		core = {"rays","R","I_per_ray","I_per_plane","reference_frame","boundary_ray"}
		extra = set(vars(items[0])) - core
		if any(set(vars(r))-core != extra or any(not cls._same(getattr(items[0],k),getattr(r,k)) for k in extra) for r in items[1:]):
			raise ValueError("extra Rays attributes must match")
		return items,items[0].copy()
	@classmethod
	def stack(cls, planes):
		"""Stack single-plane ray states into one propagation history."""
		planes,result = cls._combine(planes,2)
		result.rays = xp.stack([r.rays for r in planes])
		result.R = xp.stack([r.R for r in planes])
		result.I_per_ray = xp.stack([r.I_per_ray for r in planes])
		result.I_per_plane = xp.stack([xp.asarray(r.I_per_plane) for r in planes])
		result.boundary_ray = xp.stack([r.boundary_ray for r in planes])
		return result
	@classmethod
	def concatenate(cls, stacks,drop_shared=False):
		"""Join propagation histories, optionally omitting repeated boundary planes."""
		stacks,result = cls._combine(stacks,3)
		parts = [slice(None)] + [slice(1,None) if drop_shared else slice(None)] * (len(stacks)-1)
		result.rays = xp.concatenate([r.rays[k] for r,k in zip(stacks,parts)])
		result.R = xp.concatenate([r.R[k] for r,k in zip(stacks,parts)])
		result.I_per_ray = xp.concatenate([r.I_per_ray[k] for r,k in zip(stacks,parts)])
		result.I_per_plane = xp.concatenate([r.I_per_plane[k] for r,k in zip(stacks,parts)])
		result.boundary_ray = xp.concatenate([r.boundary_ray[k] for r,k in zip(stacks,parts)])
		return result
	def __len__(self):
		return len(self.rays)
	def __getitem__(self, key):
		out = self.rays[key]
		if not isinstance(out,xp.ndarray) or self.rays.ndim < 2:
			return out
		keys = list(key) if isinstance(key,tuple) else [key]
		if Ellipsis in keys:
			i = keys.index(Ellipsis)
			keys[i:i+1] = [slice(None)] * (self.rays.ndim-len(keys)+1)
		keys += [slice(None)] * (self.rays.ndim-len(keys))
		coord = keys[-1]
		if not isinstance(coord,slice) or any(v is not None for v in (coord.start,coord.stop,coord.step)):
			return out
		meta = tuple(keys[:-1])
		result = self.copy()
		result.rays = result.rays[key]
		result.R = result.R[meta]
		result.I_per_ray = result.I_per_ray[meta]
		result.I_per_plane = result.I_per_plane[keys[0]] if self.rays.ndim==3 else result.I_per_plane
		result.boundary_ray = result.boundary_ray[keys[0]] if self.rays.ndim==3 else result.boundary_ray
		return result
	def __setitem__(self, key, value):
		self.rays[key]=value

	# TODO is there a way to programmatically generate these?
	@property
	def x(self):
		return self.rays[...,columnByName('x')]
	@property
	def xt(self):
		return self.rays[...,columnByName('xt')]
	@property
	def y(self):
		return self.rays[...,columnByName('y')]
	@property
	def yt(self):
		return self.rays[...,columnByName('yt')]
	@property
	def E(self):
		return self.rays[...,columnByName('E')]
	@property
	def z(self):
		return self.rays[...,columnByName('z')]

	# returns an interpolated slice of the rays (n_rays,xyxtytetc) at arbitrary z
	def at_z(self,z):
		zs = self.z									# n_plane
		i = xp.where(zs < z)[0][-1]
		xi,yi = self.x[i],self.y[i]					# n_plane,n_ray,xyxtyt --> n_ray
		xf,yf = self.x[i+1],self.y[i+1]
		def interp(z,z1,z2,y1,y2):
			return y1+(z-z1)/(z2-z1)*(y2-y1)
		xs = interp(z,zs[i],zs[i+1],xi,xf)			# lateral position of all rays between elements i and i+1
		ys = interp(z,zs[i],zs[i+1],yi,yf)
		result = self[i].copy()
		result.rays[...,columnByName('x')]=xs ; result.rays[...,columnByName('y')]=ys ; result.rays[...,columnByName('z')]=z
		return result

	def convert_to_rotating_reference_frame(self): # TODO NEEDS A WARNING IF YOU TRY TO PASS IT AN ALREADY-ROTATED REFERENCE FRAME
		"""Ray propagation follows a fixed reference plane (solenoids rotate the beam). This function returns a new Rays object with the rays in a rotating (Larmor) reference frame.

		Cumulative rotation ``R`` is read from the supplied :class:`Rays` object.
		Each ray at each plane is
		rotated by its accumulated angle so that image/diffraction-plane detection can
		operate in the unrotated frame.

		Parameters
		----------
		rays : Rays
			Geometric rays, shape ``(n_planes, n_rays, len(convention))``.

		Returns
		-------
		np.ndarray
			Rays rotated into the rotating reference frame, same shape as ``rays``.

		Related
		-------
		findPlanes : Calls this before detecting planes.
		Lens.transfer_matrix : Source of the accumulated rotation.
		"""
		if self.reference_frame=="rotating":
			return self
		# Vectorized form of the per-ray rotation M(R) = [[C,S],[-S,C]] applied to
		# (x,y) and to (xt,yt), every other column untouched. It replaced a loop
		# over planes and rays that indexed through Rays.__getitem__ -- a deep
		# copy of this object's metadata per ray -- and rebuilt M with
		# fix_mat_dims each time: ~1.5 s for a 57-plane, 225-ray trace, paid by
		# plot2D and by every live ray diagram. The numbers are the same.
		R = xp.asarray(self.R)
		C = xp.cos(R)[...,None]
		S = xp.sin(R)[...,None]
		ix,iy,ixt,iyt = (columnByName(name) for name in ("x","y","xt","yt"))
		rays = xp.asarray(self.rays, dtype=float)
		converted = rays.copy()
		converted[...,[ix,ixt]] = C*rays[...,[ix,ixt]] + S*rays[...,[iy,iyt]]
		converted[...,[iy,iyt]] = -S*rays[...,[ix,ixt]] + C*rays[...,[iy,iyt]]
		# Each plane's boundary rays are turned by the angle of that plane's last
		# ray -- what the loop left in M when it reached them -- and that is kept.
		boundary_ray = xp.asarray(self.boundary_ray, dtype=float).copy()
		Cb = xp.cos(R[:,-1])[:,None]
		Sb = xp.sin(R[:,-1])[:,None]
		original = boundary_ray.copy()
		boundary_ray[...,[ix,ixt]] = Cb[...,None]*original[...,[ix,ixt]] + Sb[...,None]*original[...,[iy,iyt]]
		boundary_ray[...,[iy,iyt]] = -Sb[...,None]*original[...,[ix,ixt]] + Cb[...,None]*original[...,[iy,iyt]]
		result = self.copy()
		result.rays = converted
		result.boundary_ray = boundary_ray
		result.reference_frame = "rotating"
		return result


"""General microscope element class. Only the basic/required attributes (name and kind) are populated, as additional"""

# Canonical mapping from a propagation-mode keyword to (method name, forced kwargs).
# Used by the unified propagate(kind=...) dispatcher on Element/MicroscopeSection/Microscope;
# the wave kinds all route to the one propagate_wave method with its mode selector.
_PROPAGATE_KINDS = {
	"ray":         ("propagate_ray", {}),
	"rays":        ("propagate_ray", {}),
	"moments":     ("propagate_moments", {}),
	"envelope":    ("propagate_moments", {}),
	"covariance":  ("propagate_moments", {}),
	"wave":        ("propagate_wave", {"mode": "fixed"}),
	"wave-scaled": ("propagate_wave", {"mode": "scaled"}),
	"wave_scaled": ("propagate_wave", {"mode": "scaled"}),
	"wave-hybrid": ("propagate_wave", {"mode": "hybrid"}),
	"wave_hybrid": ("propagate_wave", {"mode": "hybrid"}),
	"wave-collins": ("propagate_wave_collins", {}),
	"wave_collins": ("propagate_wave_collins", {}),
}
def _propagate_method_name(kind:str) -> tuple:
	"""Resolve a propagation-mode keyword to its method name and forced kwargs.

	Parameters
	----------
	kind : str
		Mode keyword: 'ray'/'rays', 'moments'/'envelope'/
		'covariance', 'wave', 'wave-scaled'/'wave_scaled', or
		'wave-hybrid'/'wave_hybrid'.

	Returns
	-------
	tuple
		(method_name, forced_kwargs) - the concrete method plus the
		keyword overrides the kind implies (the wave kinds force the mode
		selector on propagate_wave).

	Raises
	------
	ValueError
		If ''kind'' is not a recognized propagation mode.
	"""
	try:
		return _PROPAGATE_KINDS[kind]
	except KeyError:
		raise ValueError(f"Unknown propagation kind {kind!r}; expected one of {sorted(set(_PROPAGATE_KINDS))}.")

def _kernel_item(ny:int, nx:int, dy:float, dx:float, wavelength:float, dz:float,
				 name:str="free segment"):
	"""Build a reciprocal-space free-segment phase item for a phase program.

	Wraps :func:waveoptics.kernel_phase (carrier included - the fixed-grid
	path propagates the full wave) as a space-tagged phase Signal.

	Parameters
	----------
	ny, nx : int
		Grid shape.
	dy, dx : float
		Sample spacings (metres).
	wavelength : float
		Wavelength (metres).
	dz : float
		Segment length (metres).
	name : str, optional
		Item name, by default "free segment".

	Returns
	-------
	Signal or seashells._Phase
		Scattering-space phase item.
	"""
	from .waveoptics import kernel_phase
	from .seashells import make_kernel_phase_signal
	chi = kernel_phase((ny, nx), dx, dy, wavelength, dz, include_carrier=True)
	fx = xp.fft.fftfreq(nx, d=dx)
	fy = xp.fft.fftfreq(ny, d=dy)
	return make_kernel_phase_signal(chi, fx, fy, name=name)


def _screen_item(chi, dx:float, dy:float, name:str):
	"""Build a real-space phase-screen item for a phase program.

	Parameters
	----------
	chi : xp.ndarray
		Real phase χ (radians), shape (ny, nx).
	dx, dy : float
		Sample spacings of the grid χ was built on.
	name : str
		Item name.

	Returns
	-------
	Signal or seashells._Phase
		Position-space phase item.
	"""
	from .seashells import make_screen_phase_signal
	return make_screen_phase_signal(chi, dx, dy, name=name)


#: Where the guard looks: samples whose field modulus is at least this fraction
#: of the peak. Below it a mis-sampled phase moves under 1e-6 of the power.
SCREEN_SAMPLING_FLOOR = 1e-3


def _check_screen_sampling(chi, name:str, field=None):
	"""Guard against an aliased phase screen applied to the scaled field U.

	The scaled path applies non-absorbable element phases (quadrupole saddle,
	dipole tilt, aberrations) explicitly to U; a screen whose phase steps more
	than π between neighbouring samples aliases silently. This check fails
	loudly instead (handoff Eqs 47-48 sampling requirement |dχ/dξ| < π/Δξ).

	**Complex screens are skipped, because this check cannot see them.** What
	it measures is |diff(data)| against π, which is a phase step only when
	the data *is* a phase. On a complex transmission the same quantity mixes
	modulus and phase and is bounded by 2|T|, so it sits below π even when
	the phase underneath winds far faster than the grid can carry: a unit-
	modulus screen stepping 3.78 rad per pixel - aliased - reports 1.90 and
	passes. Running it on complex data would give false assurance, not
	protection.

	Checking arg(T) instead is not a fix either: it is undefined wherever
	T = 0, and genuinely discontinuous at a plate's edge. Telling that edge
	apart from aliasing needs to know how the screen was built, which a
	supplied array does not record. So a supplied complex screen is the
	caller's responsibility, and this says so rather than pretending to cover
	it.

	**Only where the wave is.** Given the field the screen acts on, a step
	counts only between two samples that both carry at least
	:data:`SCREEN_SAMPLING_FLOOR` of its peak modulus. A coefficient folded
	onto a lens is evaluated out to the grid corner, far past the beam, where
	a fifth-order term or a few µm of C30 winds hundreds of radians per pixel
	over a field that is zero; judging the whole grid refused propagations
	whose wave was well sampled. Inside the beam the guard is unchanged.

	Parameters
	----------
	chi : xp.ndarray
		Screen data: real phase χ (radians), or a complex transmission (which
		is passed through unchecked), shape (ny, nx).
	name : str
		Element/screen name for the error message.
	field : xp.ndarray or None, optional
		The field the screen is applied to, shape (ny, nx). ``None`` judges
		every sample, as before.
	Returns
	-------
	None
		Passes silently when adequately sampled, or when the screen is complex.

	Raises
	------
	ValueError
		If the per-pixel phase step of a *real* screen reaches π anywhere.

	Related
	-------
	waveoptics.apply_phase : The consumer, and the real/complex convention.
	"""
	if xp.iscomplexobj(chi):
		return
	live = None
	if field is not None and xp.shape(field) == xp.shape(chi):
		modulus = xp.abs(field)
		live = modulus >= SCREEN_SAMPLING_FLOOR * float(modulus.max())
	step = 0.0
	for axis in (1, 0):
		if chi.shape[axis] < 2:
			continue
		steps = xp.abs(xp.diff(chi, axis=axis))
		if live is not None:
			both = (live[:, 1:] & live[:, :-1]) if axis == 1 else (live[1:, :] & live[:-1, :])
			steps = xp.where(both, steps, 0.0)
		if steps.size:
			step = max(step, float(steps.max()))
	if step >= xp.pi:
		raise ValueError(f"Phase screen {name!r} is under-sampled on the scaled grid "
						 f"(max per-pixel phase step {step:.2f} rad >= pi): reduce the element "
						 "strength, refine the wave grid, or enlarge the field of view.")



class suspended_aberrations:
	"""Context manager that temporarily detaches elements' aberrations.

	This is how apply_aberrations=False is implemented on every propagation
	method. Detaching is preferable to a flag threaded down through three levels
	of driver and four propagation kinds: an element already answers "am I
	aberrated?" by looking at :attr:Element.aberrations, so removing them for
	the duration of a run makes *every* path ideal at once, including any path
	added later. Nothing in the propagation code has to know the flag exists.

	Doing nothing (suspend=False, or no aberrated element) costs one
	attribute read per element.

	Parameters
	----------
	elements : Sequence[Element]
		Elements to suspend. Safe to include elements with no aberrations.
	suspend : bool, optional
		Whether to actually detach, by default True. False makes the
		context a no-op, so a caller can write
		with suspended_aberrations(elems, not apply_aberrations):
		unconditionally.

	Attributes
	----------
	elements : list of Element
		The elements being managed.
	suspend : bool
		Whether this context detaches anything.
	_saved : list of tuple
		``(element, aberrations, chromatic_aberration)`` per managed element
		while the context is open, the last being ``None`` for anything that
		has no chromatic coefficient (a section); empty otherwise.

	Methods
	-------
	__enter__()
		Detach and remember.
	__exit__(*exc)
		Restore, including when the body raised.

	Raises
	------
	None

	Related
	-------
	assemblies.Microscope.propagate_ray : One of the callers.
	Element.aberration_kick : What goes quiet while suspended.
	Element.chromatic_kick : Silenced with it, since an "ideal" column has to
		mean an achromatic one as well.

	Notes
	-----
	Restoration happens in __exit__, so an exception mid-propagation cannot
	leave a microscope silently de-aberrated.

	Examples
	--------
	>>> with suspended_aberrations(section.elements):  # doctest: +SKIP
	...     ideal = section.propagate_ray(r0)
	"""

	def __init__(self, elements:Sequence["Element"], suspend:bool=True):
		"""Remember what to suspend.

		Parameters
		----------
		elements : Sequence[Element]
			Elements to suspend.
		suspend : bool, optional
			Whether to actually detach, by default True.

		Raises
		------
		None
		"""
		self.elements = list(elements or ())
		self.suspend = bool(suspend)
		self._saved = []

	def __enter__(self) -> "suspended_aberrations":
		"""Detach each element's aberrations, remembering them.

		Returns
		-------
		suspended_aberrations
			Self, so the context can be named if a caller wants it.

		Raises
		------
		None
		"""
		self._saved = []
		if not self.suspend:
			return self
		for e in self.elements:
			# a section carries aberrations but no chromatic coefficient, so the
			# chromatic half is recorded as None and skipped for those
			chromatic = getattr(e, "chromatic_aberration", None)
			self._saved.append((e, getattr(e, "aberrations", None), chromatic))
			e.aberrations = None
			if chromatic is not None:
				e.chromatic_aberration = 0.0	# "ideal" has to mean achromatic too
		return self

	def __exit__(self, *exc) -> bool:
		"""Restore every detached set.

		Parameters
		----------
		*exc : tuple
			Exception triple, unused - this never suppresses.

		Returns
		-------
		bool
			False, so any exception from the body propagates.

		Raises
		------
		None
		"""
		for e, ab, cc in self._saved:
			e.aberrations = ab
			if cc is not None:
				e.chromatic_aberration = cc
		self._saved = []
		return False



class SealedAttributes:
	"""Refuses attribute names the class does not have, once built.

	Mixed into :class:Element and into the assemblies, because the silent
	failure it catches happened on both: an element (lens.Cs = 1e-3 after
	Cs stopped existing) and a section (section.np_xy = ..., which a
	section never had). In each case the assignment succeeded, nothing read
	the value, and the code looked like it worked.

	Attributes
	----------
	None

	Methods
	-------
	__setattr__(name, value)
		The check itself.
	__init_subclass__()
		Installs the seal on each concrete subclass.
	from_hdf5_group(group)
		Lifts the seal while a stored file is read back.

	Raises
	------
	AttributeError
		From :meth:__setattr__, on an unknown name.

	Related
	-------
	_SEALED : Where the sealed state is kept, and why not on the instance.

	Notes
	-----
	Only *new* public names are refused; everything already present stays
	writable, so correct code is unaffected.

	Examples
	--------
	>>> Lens(strength=1.0).strenght = 2      # doctest: +SKIP
	AttributeError: ... Did you mean 'strength'?
	"""

	def __init_subclass__(cls, **kwargs):
		"""Seal each concrete subclass once its own __init__ has finished.

		Wrapping here rather than asking every subclass to call a _seal()
		of its own means a new element type is protected the day it is written,
		with nothing to remember. The wrapper fires only when type(self) is
		the class being defined, so a subclass that calls super().__init__()
		is still free to set its own attributes afterwards.

		Parameters
		----------
		**kwargs
			Passed through to :meth:object.__init_subclass__.

		Returns
		-------
		None

		Raises
		------
		None

		Related
		-------
		__setattr__ : What sealing enables.
		"""
		super().__init_subclass__(**kwargs)
		own_init = cls.__dict__.get("__init__")
		if own_init is None:
			return
		@wraps(own_init)
		def sealing_init(self, *args, **kw):
			own_init(self, *args, **kw)
			if type(self) is cls:
				_SEALED.add(self)
		cls.__init__ = sealing_init

	def from_hdf5_group(self, group):
		"""Read this element from an HDF5 group, with the attribute guard lifted.

		Extends :meth:seashells.SEASerializable.from_hdf5_group only to
		suspend :meth:__setattr__'s check while the loader writes. A stored
		file may carry names the class no longer declares - and the writer
		stores a private _x under the public key x, so even a private
		comes back public - and refusing those would make an older file
		unopenable. The guard exists to catch a person mistyping an attribute,
		not to validate a file.

		Parameters
		----------
		group : h5py.Group
			The group to read.

		Returns
		-------
		object
			Whatever the base implementation returns.

		Raises
		------
		None

		Related
		-------
		__setattr__ : The check suspended here.
		"""
		was_sealed = self in _SEALED
		_SEALED.discard(self)
		try:
			return super().from_hdf5_group(group)
		finally:
			if was_sealed:
				_SEALED.add(self)

	def __setattr__(self, name:str, value) -> None:
		"""Set an attribute, refusing names this element does not have.

		Assigning an unknown attribute used to succeed and do nothing useful -
		the value landed on the instance and nothing ever read it. That is a
		silent failure mode this package produced repeatedly: lens.Cs = 1e-3
		after Cs stopped being an attribute, section.np_xy = ... on a
		section that never had one. Each looked like it worked and changed
		nothing.

		Known names are those the element already has, anything the class
		defines (methods, properties), and any name starting with _, which
		is left open for serialization machinery to write through.

		Deserialization is exempt: :meth:from_hdf5_group lifts the seal for its
		own duration. A .sea file may legitimately carry names the class no
		longer declares - including public ones, since the writer stores a
		private _x under the key x - and refusing them would turn an old
		file into an unopenable one. The guard is there to catch a person
		mistyping an attribute, not to police what a file contains.

		A deep copy is **not** sealed - __init__ never runs for one - so
		:meth:copy re-seals explicitly. That is the only place it needs to.

		Parameters
		----------
		name : str
			Attribute name.
		value : object
			Value to set.

		Returns
		-------
		None

		Raises
		------
		AttributeError
			If the element is sealed and name is not a known attribute. The
			message names the closest known attribute when there is one, since
			the usual cause is a typo or a renamed parameter.

		Related
		-------
		__init_subclass__ : Installs the seal.

		Notes
		-----
		Only *new* names are refused. Every existing attribute stays writable,
		so this changes nothing for code that was already correct.

		Examples
		--------
		>>> Lens(strength=1.0).nonexistent = 3      # doctest: +SKIP
		AttributeError: 'Lens' has no attribute 'nonexistent' ...
		"""
		if (name.startswith("_") or name in self.__dict__
				or hasattr(type(self), name) or self not in _SEALED):
			object.__setattr__(self, name, value)
			return
		known = sorted(set(self.__dict__) | set(dir(type(self))))
		near = get_close_matches(name, [k for k in known if not k.startswith("_")], 1)
		hint = f" Did you mean {near[0]!r}?" if near else ""
		raise AttributeError(
			f"{type(self).__name__!r} has no attribute {name!r}, and setting one here "
			f"would do nothing: no propagation path reads it.{hint} Aberrations belong "
			"on .aberrations and a supplied phase or transmission on .screen; anything "
			"else needs a subclass that declares it.")


#: Elements whose __init__ has finished, and which therefore refuse unknown
#: attribute names (see :meth:Element.__setattr__). Held OFF the instance, in
#: a weak set, because anything in an element's __dict__ is serialized: a
#: flag stored there would be written into every .sea file and then handed
#: back to setattr on load, under a name the guard itself would refuse.
_SEALED = WeakSet()




#: Slices a thick medium is split into when it carries a screen. An aberration
#: acts along the body, not at one plane, so the wave path integrates it the way
#: :meth:Element.aberration_kick does on the ray side.
#:
#: Measured on basic_column's OL1 at 30 mrad, the wave's best-focus shift is
#: converged from 2-4 slices onward (1 slice differs by 0.23 nm, everything from
#: 2 up agrees to the 0.23 nm resolution of that measurement). 16 is comfortably
#: inside that, at the cost of 16 extra half-segments.
#:
#: It does NOT make the wave and ray numbers equal, and is not meant to: on that
#: lens the wave best focus lands at -2.1 nm and the ray c20 fit at -1.1 nm.
#: Those measure different things -- the brightest plane, near the disc of least
#: confusion, versus a paraxial fit coefficient -- so a factor of about two
#: between them is expected, not a residual to be tuned away.
MEDIUM_SLICES = 16


def _as_aberrations(value) -> Aberrations:
	"""Coerce a user-supplied aberration specification to an :class:Aberrations.

	Element constructors accept either the object or a bare {name: value}
	mapping, so a quick script does not have to import the class. None
	stays None, which is what "ideal, and cost nothing" looks like on the
	propagation paths.

	Parameters
	----------
	value : Aberrations, Mapping, or None
		The specification given to an element.

	Returns
	-------
	Aberrations or None
		The object to store. A supplied :class:Aberrations is returned
		unchanged (not copied), so a set shared between elements stays shared.

	Raises
	------
	TypeError
		If the value is neither a mapping, an :class:Aberrations, nor
		None.

	Related
	-------
	Element.aberration_kick : Consumes the result on the ray path.
	aberrations.Aberrations : The storage class.

	Examples
	--------
	>>> _as_aberrations({'C30': 1e-3})
	Aberrations(C30=0.001+0j, convention='krivanek')
	"""
	if value is None or isinstance(value, Aberrations):
		return value
	if hasattr(value, "items"):
		return Aberrations(dict(value.items()))
	raise TypeError("aberrations must be an Aberrations object, a {name: value} "
					f"mapping, or None; got {type(value).__name__}.")


def _split_quadratic_aberrations(aberrations, pupil_power:float,
								 base_x:float=0.0, base_y:float=0.0) -> tuple:
	r"""Split an aberration function into per-axis power changes and a residual.

	The first-order Krivanek terms are quadratic in the pupil coordinate, so
	they are not "extra phase" but changes of effective focal power:
	``C10`` (defocus) adds :math:`\Delta P = C_{10}P^2` isotropically, and an
	**aligned** ``C12`` (twofold astigmatism, zero imaginary part) adds
	:math:`\pm C_{12}P^2` per axis. Everything of second order and above, and
	any *rotated* ("skew") ``C12``, is genuinely non-quadratic per axis and stays in the
	residual. Shared by :meth:`Lens.aberration_powers` (base = the lens's own
	power) and :class:`AberrationScreen` (base = 0), so the split cannot
	drift between the two.

	Parameters
	----------
	aberrations : Aberrations or None
		The aberration function to split. ``None`` or empty splits to the
		bases and an empty residual.
	pupil_power : float
		The pupil scale ``P`` (1/metres) the ``C_{n,m}`` are defined against.
	base_x, base_y : float, optional
		Per-axis powers to add the quadratic terms onto, by default 0.

	Returns
	-------
	tuple
		``(power_x, power_y, residual)`` — the per-axis powers and an
		:class:`aberrations.Aberrations` of the terms left unsplit.

	Raises
	------
	None

	Related
	-------
	Lens.aberration_powers : The lens-side caller, with the rationale.
	AberrationScreen.phase_shift : The plate-side caller.
	"""
	P = float(pupil_power)
	residual = Aberrations()
	P_x, P_y = float(base_x), float(base_y)
	if not aberrations:
		return P_x, P_y, residual
	for name, c in aberrations.items():
		if name == 'C10':						# isotropic quadratic: pure power
			P_x += c.real * P**2
			P_y += c.real * P**2
			continue
		if name == 'C12' and c.imag == 0.0:		# aligned: +-a on the two axes
			P_x += c.real * P**2
			P_y -= c.real * P**2
			continue
		residual[name] = c
	return P_x, P_y, residual


class Element(SealedAttributes, SEASerializable):
	#: Optional affine offsets an element may carry, read by :meth:propagate_ray
	#: as getattr(self, ..., 0). Declared here rather than left implicit
	#: because they are part of the ray contract - every element may be shifted
	#: or tilted - and because a name no class declares is now refused by
	#: :meth:__setattr__.
	shift_x = 0.0
	shift_y = 0.0
	tilt_x = 0.0
	tilt_y = 0.0
	#: Where this element's own axis lies, relative to the column's optic axis.
	#: A SETTING, and not the same thing as shift_x/tilt_x above, which are
	#: what the element DOES to a ray (a dipole's kick): this is where the
	#: element IS. None (the default) is an element on the axis, and every
	#: propagation skips the step - an identity frame change costs nothing.
	#: Otherwise (x, xt, y, yt): the axis's offset (m) and tilt (rad) at the
	#: element's centre, in the convention's order. Rays enter the element's
	#: own frame, the element acts as it always has (its matrix, aberrations
	#: about its own axis, an aperture clipping about its own centre), and
	#: leave it again: see :meth:`alignment_offsets`, :meth:`affine_matrix`.
	#: Eric (2026-10-30): "That way we can begin to calibrate what the actual
	#: geometry is in the microscope."
	alignment = None
	#: Larmor rotation accumulated through this element (radians). Set by the
	#: elements that have an axial field (a side effect of transfer_matrix);
	#: 0 for everything else. A RESULT, not a setting.
	larmor_rotation = 0.0
	#: Roll of the element about the optical axis (radians, from lab +x
	#: toward +y). A SETTING: consumed by elements whose physics is not
	#: rotationally symmetric (currently Quadrapole); a round lens is
	#: invariant and ignores it. Distinct from larmor_rotation above.
	rotation = 0.0
	#: Chromatic aberration coefficient C_c (metres). A SETTING, and
	#: deliberately NOT one of :attr:`aberrations`: the Krivanek C_{n,m} are
	#: functions of pupil coordinate alone, whereas chromatic couples the
	#: pupil to the beam's *energy* column, which makes it a different kind
	#: of term (bilinear, so it cannot live in the transfer matrix). 0 means
	#: achromatic, which is every element until someone says otherwise.
	#: For a round magnetic lens C_c is of order f and always positive -
	#: there is no round-lens achromat. Two caveats on the *value*: it is
	#: referenced to the NON-relativistic fractional deviation (E - E0)/E0
	#: that the E column carries directly, and a coefficient quoted against
	#: the relativistically corrected potential is larger by about 10% at
	#: 200 kV; and only the beam's own energy spread reaches it, so lens-
	#: current ripple and high-tension instability - the other two terms of
	#: the usual chromatic budget - have to be folded into
	#: :attr:`Source.energy_spread` by hand if they are wanted.
	#: Read by elements resolving a scalar ``focal_power``; a Quadrapole
	#: states ``focal_powers`` per axis and is not chromatic yet.
	chromatic_aberration = 0.0
	#: How expert a view must be to show this element, 0 (the simplest) to 10
	#: (everything): a view shows what is at its level or lower (Eric,
	#: 2026-11-17). A DISPLAY setting -- nothing in propagation reads it. None
	#: (the default) takes the default of the element's type code, a round
	#: lens 3 and a dipole 7 (:func:`schema.view_level_of`), and is not stored,
	#: so files written before it existed read unchanged.
	view_level = None

	def __init__(self, name:str='', kind:str=None,
				 aberrations=None, screen=None ) -> SEASerializable:
		"""General microscope element class. Only the basic/required attributes (name and kind) are populated, as additional attributed can be defined at the inheriting class level. e.g. a Lens has a "strength", but a Drift section does not.
		The base class carries a working transparent default for every propagation kind (identity transfer_matrix, phase shift of nothing), so inheriting classes only override what their physics requires: transfer_matrix and/or phase_shift, and *may* define a custom propagate_ray function if the standard "[ x₂ xθ₂ y₂ yθ₂ ....] = [6x6] @ [ x₁ xθ₁ y₁ yθ₁....]" is not applicable

		Parameters
		----------
		name : str, optional
			Name given to the lens, by default ''
		kind : str, optional
			Type of element, by default None
		aberrations : Aberrations or dict, optional
			Axial wave aberrations in Krivanek C_{n,m} notation, by default
			None (ideal). Accepts an :class:aberrations.Aberrations or a
			bare {name: value} mapping. Applied generically by
			:meth:aberration_kick on the ray path and :meth:phase_shift on
			the wave path, so no element needs per-aberration code.
		screen : Signal or numpy.ndarray, optional
			A screen supplied by the caller rather than generated, by default
			None. Real means a phase χ in radians; complex means a
			transmission T carrying amplitude *and* phase, which is what a
			fabricated plate has. See :attr:screen.
		"""
		self.name = name
		self.kind = kind
		# Current arriving here in the last propagation, in amps. A result, not
		# a setting -- but a recorded one: .I and .rays are stored too, and a
		# current is the piece of a run someone reads a saved file for.
		self._arriving_current = None
		# Every element may carry aberrations; None means "I am exactly my
		# matrix", so ideal columns stay bit-for-bit unchanged.
		self.aberrations = _as_aberrations(aberrations)
		# A SUPPLIED screen is stored because nothing can recompute it. A screen
		# derivable from aberrations is not stored -- the coefficients are the
		# storage, and they are smaller than the grid they generate.
		self._screen = screen
		self.length = 0		# transparent default: zero physical extent (subclasses overwrite)

	#####################################
    # region: Dunders

	# print function: look for specific attributes on inheriting class object, and display as columns
	def __repr__(self,header=True) -> str:
		whitelist = [ "name", "kind", "position", "length", "strength", "calibration", "axis" ]
		rep = { k:getattr(self,k) for k in self.__dict__ if k in whitelist }
		#rep = {'name':self.name,
		#	   'kind':self.kind,
		#	   }
		h = [] ; s = []
		for k,v in rep.items():
			h.append(k+" "*(8-len(k)))
			if v is None:
				v="[None]"
			if isinstance(v,float):
				v = xp.round(v,7)
			v=str(v) ; v=v+" "*(8-len(v)) ; v=v[:8]
			s.append(v)
		if header:
			return " ".join(h)+"\n"+" ".join(s)
		return " ".join(s)
	
	def __str__(self):
		if self.name is None or self.name=='': name = 'Unnamed'
		else: name = self.name
		if self.kind is None: kind = 'Unkown'
		else: kind = self.kind
		return f'{name} ({kind} Element)'

	def copy(self):
		"""A deep copy of this element, sealed like the original.

		Returns
		-------
		Element
			An independent copy.

		Raises
		------
		None

		Related
		-------
		__setattr__ : Why the copy has to be re-sealed.

		Notes
		-----
		deepcopy restores __dict__ directly without running
		__init__, so a copy would otherwise accept unknown attribute names
		that the original refuses.
		"""
		clone = deepcopy(self)
		_SEALED.add(clone)
		return clone
		dic = self.__dict__
		allowed_kwargs = inspect.signature(type(self)).parameters.keys() # infer allowed kwargs from function itself, and filter down to only those.
		dic = { k:v for k,v in dic.items() if k in allowed_kwargs } # e.g., Source doesn't accept "length" even though it
		return type(self)(**dic)

	def kget(self, key:str):
		"""Get an element attribute by name.

		A small keyed accessor used by fitting helpers (e.g.
		:func:postprocessing.fitForCrossover) to read a parameter such as
		"strength" generically.

		Parameters
		----------
		key : str
			Attribute name to read.

		Returns
		-------
		object
			The value of self.<key>.

		Raises
		------
		AttributeError
			If the element has no attribute key.

		Related
		-------
		kset : Keyed setter counterpart.
		"""
		return getattr(self, key)

	def kset(self, key:str, value) -> None:
		"""Set an element attribute by name.

		Keyed setter counterpart to :meth:kget, used by fitting helpers to write
		a parameter such as "strength" generically.

		Parameters
		----------
		key : str
			Attribute name to set.
		value : object
			New value to assign to self.<key>.

		Returns
		-------
		None

		Related
		-------
		kget : Keyed getter counterpart.
		"""
		setattr(self, key, value)

	# e.position should be read-only! user should not set position of an element within a section, they should use s.move(...)
	@property
	def position(self):
		return self._position
	#@position.setter			# commented out: "position" attribute should be read-only! this setter only exists to ensure pytest tests as expected (i.e., failing a test when "position" is writeable)
	#def position(self,val):
	#	self._position = val

	# endregion
	#####################################

	def transfer_matrix(self) -> xp.ndarray:
		r"""Transfer matrix for ray propagation: https://en.wikipedia.org/wiki/Ray_transfer_matrix_analysis

		The ray-side element contract. The base Element returns the
		**identity** - a transparent element that transports rays (and moments)
		unchanged - so every propagation kind works on any element by default.
		Subclasses with ray physics override this, typically defining the
		relevant 2×2 block(s) and inflating with :func:fix_mat_dims.

		Returns
		-------
		xp.ndarray
			The len(convention) × len(convention) transfer matrix (identity
			on the base class).

		Related
		-------
		phase_shift : The wave-side counterpart (transparent on the base class).
		propagate_ray, propagate_moments : Consumers of this matrix.
		"""
		return xp.eye(len(convention))

	def alignment_offsets(self) -> tuple | None:
		r"""Return where this element's own axis is at its entrance and its exit.

		The two frame changes :attr:`alignment` stands for. A ray enters the
		element's frame by subtracting the entrance offset and leaves it by
		adding the exit offset; between them the element acts as it would on
		the axis. The axis is a straight line through the element's centre, so
		a tilt moves it by ``±tilt·length/2`` at the faces.

		Returns
		-------
		tuple of xp.ndarray or None
			``(entrance, exit)``, each shape ``(len(convention),)`` with the
			axis's x, xt, y, yt (``z`` and ``E`` zero), or None for an
			element on the axis (:attr:`alignment` None).

		Raises
		------
		ValueError
			If :attr:`alignment` is not four numbers.

		Related
		-------
		affine_matrix : The same frame changes as homogeneous matrices.
		propagate_ray : Applies them.

		Notes
		-----
		Paraxial: a tilt is an angle added to the ray's slope, the small-angle
		form of rotating the frame, and the element's length along its own axis
		is taken as its length along the column's.

		Examples
		--------
		>>> lens = Drift(length=0.01)
		>>> lens.alignment_offsets() is None
		True
		>>> lens.alignment = (1e-6, 0.0, 0.0, 2e-3)
		>>> [round(float(v), 9) for v in lens.alignment_offsets()[1][:4]]
		[1e-06, 0.0, 1e-05, 0.002]
		"""
		if self.alignment is None:
			return None
		values = [float(v) for v in xp.ravel(xp.asarray(self.alignment, dtype=float))]
		if len(values) != 4:
			raise ValueError(f"{self.name or type(self).__name__}.alignment is (x, xt, y, yt) or None; "
							 f"got {len(values)} numbers.")
		x, xt, y, yt = values
		half = 0.5 * float(self.length or 0.0)
		entrance = xp.zeros(len(convention))
		leaving = xp.zeros(len(convention))
		for column, angle, offset, slope in (("x", "xt", x, xt), ("y", "yt", y, yt)):
			entrance[columnByName(column)] = offset - slope * half
			leaving[columnByName(column)] = offset + slope * half
			entrance[columnByName(angle)] = leaving[columnByName(angle)] = slope
		return entrance, leaving

	def affine_matrix(self) -> xp.ndarray:
		r"""Return this element's paraxial map in the column's frame, as one homogeneous matrix.

		The transfer matrix with the element's additive terms (its length on
		``z``, a dipole's kick) in the last column, and, when the element is
		off the axis, its alignment around it:

		.. math::

			\tilde M = T_{\rm exit}\begin{pmatrix} M & a \\ 0 & 1 \end{pmatrix}T_{\rm entrance},
			\qquad T = \begin{pmatrix} I & \pm d \\ 0 & 1 \end{pmatrix}

		so a ray ``r`` leaves as ``(affine_matrix() @ [*r, 1])[:-1]``. It is
		:meth:`propagate_ray` without the aberrations, which are not linear.

		Returns
		-------
		xp.ndarray
			Shape ``(len(convention) + 1, len(convention) + 1)``.

		Raises
		------
		ValueError
			From :meth:`alignment_offsets`.

		Related
		-------
		transfer_matrix : The linear part, which the alignment leaves alone.
		alignment_offsets : The frame changes.

		Notes
		-----
		Paraxially the alignment only translates the frame, so the linear part
		of :math:`\tilde M` is :math:`M` itself and only the last column moves,
		to :math:`a + d_{\rm exit} - M d_{\rm entrance}`: a displaced lens is a
		lens plus a steering kick, which is why dipoles correct it.

		Examples
		--------
		>>> Drift(length=0.01).affine_matrix().shape
		(7, 7)
		"""
		n = len(convention)
		affine = xp.eye(n + 1)
		affine[:n, :n] = self.transfer_matrix()			# first: a dipole sets its kick here
		affine[columnByName("z"), n] += self.length
		affine[columnByName("x"), n] += getattr(self, "shift_x", 0)
		affine[columnByName("y"), n] += getattr(self, "shift_y", 0)
		affine[columnByName("xt"), n] += getattr(self, "tilt_x", 0)
		affine[columnByName("yt"), n] += getattr(self, "tilt_y", 0)
		offsets = self.alignment_offsets()
		if offsets is None:
			return affine
		entering, leaving = xp.eye(n + 1), xp.eye(n + 1)
		entering[:n, n] = -offsets[0]
		leaving[:n, n] = offsets[1]
		return leaving @ affine @ entering

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""Wave-side element contract: the phase this element imprints on a wave.

		The wave counterpart of :meth:transfer_matrix: each element class states
		its wave physics explicitly as a scalar, projected-potential-like phase
		χ (radians) that the propagators apply as exp(i·χ).

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid: a sea_eco Dimensions whose trailing axes are the
			calibrated y/x dimensions, or the fallback ((ny, nx), dx, dy).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			Select the representation, by default False.
			False → return the ordered **phase program** for the fixed-grid
			propagator: a list of space-tagged phase Signals (Dimension
			space='position' = real-space screen; 'scattering' =
			reciprocal-space free-segment kernel). A finite-length element yields
			[kernel(L/2), screen(χ), kernel(L/2)].
			True → return the scaled-representation split (power,
			screen): power is the focusing power absorbed into the
			curvature state (1/R⁺ = 1/R⁻ − power, handoff Eq 45) - a
			per-axis (P_x, P_y) pair for astigmatic elements, absorbed
			into the anisotropic curvature (R_x, R_y) - and screen is
			the phase applied explicitly to U (handoff Eqs 47-48; None
			when fully absorbed), evaluated at physical coordinates
			x = s·ξ.
		s : float or Sequence[float], optional
			Current transverse scale factor (used only when scaled=True);
			an (s_x, s_y) pair on an anisotropic frame, by default 1.

		Returns
		-------
		list or tuple
			scaled=False: list of phase Signals in application order.
			scaled=True: (power, screen_or_None).

		Related
		-------
		transfer_matrix : The ray-side counterpart (identity on the base class).
		propagate_wave : Consumer of this contract in every wave mode.

		Notes
		-----
		The base Element is **transparent** - the wave analog of the
		identity transfer matrix: a phase of nothing, plus free-space transport
		over the element's length (the fixed path returns a single
		full-length kernel, or an empty program for zero length; the scaled
		path returns (0.0, None) - its drivers already run the free
		segments). Element classes with wave physics (Lens, Quadrapole,
		Dipole, Drift) override this with their explicit phase;
		non-phase elements (Source, Aperture, Prism) override it to
		fail loudly because their wave action lives elsewhere.
		"""
		from .seashells import grid_of
		ny, nx, dy, dx = grid_of(dimensions)
		if scaled:
			return 0.0, self._scaled_screen(None, (ny, nx), dx, dy, s,
											self.name or type(self).__name__)
		return self._phase_program(dimensions, wavelength, None,
								   self.name or type(self).__name__)

	def transfer_block(self, dz:float=None, axis:Literal['x','y']='x') -> xp.ndarray:
		r"""Rotating-frame 2x2 transfer block for one transverse axis.

		(Renamed from transfer_xblock: the x meant *transverse*, not the
		x axis, which made transfer_xblock(axis='y') read as a
		contradiction.)

		The (position, angle) sub-block of :meth:transfer_matrix for a
		single axis, with the Larmor rotation left out - the frame
		:func:postprocessing.findPlanes works in, and the object that locates
		special planes: with M = [[A, B], [C, D]] accumulated from a
		reference plane, A = 0 marks a diffraction (back-focal) plane and
		B = 0 an image plane of that reference.

		Unlike :meth:transfer_matrix this accepts a **partial** length, so a
		plane falling *inside* an element body can be located exactly rather
		than interpolated between its faces. The base implementation is a thin
		kick followed by free space, which is right for every point-like
		element; :meth:Lens.transfer_block overrides it with the cos/sin
		law of a thick body.

		Parameters
		----------
		dz : float, optional
			Distance into the element (metres); None (default) uses the
			full length.
		axis : {'x', 'y'}, optional
			Transverse axis, by default 'x'. Only astigmatic elements
			(quadrupoles) differ between the two.

		Returns
		-------
		xp.ndarray
			The 2x2 block [[A, B], [C, D]] for this element alone.

		Related
		-------
		transfer_matrix : The full 6x6 ray matrix (rotation included).
		Lens.transfer_block : The thick-body override.
		Microscope.conjugate_planes : Accumulates these to locate planes.

		Notes
		-----
		At dz = length this reproduces the corresponding sub-block of
		:meth:transfer_matrix up to the cos(K L) factor the Larmor
		rotation applies to a thick lens's x-block - verified element by
		element in the test suite.
		"""
		L = getattr(self, "length", 0) or 0.0
		step = L if dz is None else float(dz)
		power = 0.0
		if isinstance(self, Quadrapole):
			if getattr(self, 'rotation', 0.0):
				raise NotImplementedError(
					f"Quadrapole {self.name or ''!r} has rotation={self.rotation}, which couples x and y: "
					"no independent per-axis 2x2 block exists. Locate planes with rotation "
					"temporarily set to 0, or work in the element's principal frame.")
			power = self.focal_powers[0 if axis == 'x' else 1]
		elif hasattr(self, "focal_power"):
			power = self.focal_power
		if power == 0:
			return xp.asarray([[1.0, step], [0.0, 1.0]])		# free space, exact
		if L == 0:
			return xp.asarray([[1.0, 0.0], [-power, 1.0]])		# a thin element IS a kick
		raise NotImplementedError(
			f"{type(self).__name__} {self.name or ''!r} has a finite length "
			f"({L} m) and focusing power, but no partial propagator. Splitting it "
			"into a kick between drifts is exactly the approximation the scaled "
			"path was corrected to avoid, so it is not done here: give this class "
			"a transfer_block override carrying its body's own law (see "
			"Lens.transfer_block / Quadrapole.transfer_block), or model the "
			"element as thin (length = 0).")

	@property
	def screen(self):
		"""The screen this element imprints, or 1 when it imprints none.

		A **screen** is what the field is multiplied by at this element's plane:
		real data means a phase χ in radians (applied as exp(iχ)), complex
		data means a transmission T applied directly, carrying amplitude and
		phase together the way a fabricated plate does.

		Only a **supplied** screen lives here. A screen derivable from
		:attr:aberrations is deliberately absent: the coefficients are its
		storage, and they are far smaller than the grid they generate, so
		:meth:phase_shift recomputes it on the grid actually in use rather
		than pinning an array to one sampling.

		When nothing is supplied this returns the scalar 1 - the identity
		for the operation a screen takes part in, so field * element.screen
		is a genuine no-op with nothing allocated.

		Returns
		-------
		Signal, numpy.ndarray, or int
			The supplied screen, or 1.

		Raises
		------
		None

		Related
		-------
		_has_screen : Ask whether one is present without type-testing this.
		phase_shift : Where a supplied screen is combined with a generated one.
		waveoptics.apply_phase : The real/complex convention.

		Notes
		-----
		The return type is deliberately polymorphic, so code that needs to
		*branch* rather than multiply should ask :meth:_has_screen instead of
		testing what came back.

		Examples
		--------
		>>> Element().screen
		1
		"""
		return 1 if self._screen is None else self._screen

	@screen.setter
	def screen(self, value) -> None:
		"""Supply, replace, or clear this element's screen.

		Parameters
		----------
		value : Signal, numpy.ndarray, or None
			The screen to store. None clears it, restoring the 1
			identity. 1 is accepted and treated as None, so a value
			round-tripped through the getter clears rather than storing a
			meaningless scalar.

		Returns
		-------
		None

		Raises
		------
		None
		"""
		self._screen = None if (value is None or (xp.ndim(value) == 0 and value == 1)) else value

	def _has_screen(self) -> bool:
		"""Whether a screen was supplied to this element.

		The predicate that lets callers branch without type-testing what
		:attr:screen returned - the getter is polymorphic by design, and
		isinstance checks scattered through the propagators would be the
		cost of that.

		Returns
		-------
		bool
			True when a screen is stored.

		Raises
		------
		None

		Related
		-------
		screen : The value this reports on.
		"""
		return self._screen is not None

	def _screen_data(self):
		"""The supplied screen's array and its own sample spacings.

		A screen supplied as a calibrated Signal knows the grid it was made on,
		which is what lets it be resampled onto the propagation grid. A bare
		array does not, so it reports None spacings and may only be used on
		a grid of its own shape.

		Parameters
		----------
		None

		Returns
		-------
		tuple
			(data, dx, dy) with data None when no screen is
			supplied, and dx/dy None for an uncalibrated array.

		Raises
		------
		None

		Related
		-------
		_combine_screen : The consumer.
		"""
		if self._screen is None:
			return None, None, None
		data = xp.asarray(getattr(self._screen, "data", self._screen))
		dims = getattr(self._screen, "dimensions", None)
		if dims is None:
			return data, None, None
		from .seashells import grid_of
		try:
			_ny, _nx, dy, dx = grid_of(dims)
		except Exception:					# an array-like without a usable calibration
			return data, None, None
		return data, float(dx), float(dy)

	def _combine_screen(self, chi, shape:tuple, dx:float=None, dy:float=None):
		r"""Merge a generated phase with this element's supplied screen.

		Both are screens, so they compose by multiplying transmissions. Two
		real phases are added instead, which is the same thing
		(:math:e^{i\chi_1}e^{i\chi_2} = e^{i(\chi_1+\chi_2)}) but keeps the
		result real - worth doing, because a real screen is half the memory and
		is the only form the sampling guard can check.

		A supplied screen on a different transverse grid is **resampled** when
		it carries its own calibration (i.e. it was supplied as a Signal), and
		refused when it does not, because there is then nothing to resample
		*from*.

		A supplied **volume** screen (n, ny, nx) keeps its slices, and the
		generated phase is folded into the slice nearest the element's centre -
		which is exactly where the thin approximation already puts it, so
		n = 1 reproduces the plane case term for term.

		Parameters
		----------
		chi : xp.ndarray or None
			Generated phase (radians), or None when the element generates
			none. Always transverse (2D).
		shape : tuple of int
			Transverse shape (ny, nx) of the grid being propagated on.
		dx, dy : float, optional
			Sample spacings of that grid (metres), by default None. Needed
			only to resample a supplied screen; without them a shape match is
			required.

		Returns
		-------
		xp.ndarray or None
			The combined screen - 2D for a plane, 3D for a volume - or None
			when there is nothing to apply.

		Raises
		------
		ValueError
			If a supplied screen's transverse shape differs from the
			propagation grid and it cannot be resampled - either it carries no
			calibration, or the propagation grid's spacings were not passed in.

		Related
		-------
		screen : Where the supplied half comes from.
		_phase_program : Turns a volume result into a multislice program.
		waveoptics.resample_screen : The bilinear resampling, and why bilinear.
		waveoptics.apply_phase : Applies the result.
		"""
		supplied, sdx, sdy = self._screen_data()
		if supplied is None:
			return chi
		volume = xp.ndim(supplied) == 3
		transverse = tuple(supplied.shape[-2:])
		regrid = tuple(shape) != transverse
		if not regrid and sdx is not None and dx is not None:
			regrid = not (xp.isclose(sdx, dx) and xp.isclose(sdy, dy))
		if regrid:
			if sdx is None or dx is None:
				raise ValueError(
					f"screen on {self.name or type(self).__name__!r} is {transverse} "
					f"but the wave grid is {tuple(shape)}, and it cannot be resampled: "
					+ ("it carries no sample calibration (supply it as a Signal, not a bare "
					   "array)." if sdx is None else
					   "the propagation grid's spacings were not supplied."))
			from .waveoptics import resample_screen
			if volume:
				supplied = xp.asarray([resample_screen(sl, sdx, sdy, tuple(shape), dx, dy)
									   for sl in supplied])
			else:
				supplied = resample_screen(supplied, sdx, sdy, tuple(shape), dx, dy)
		if chi is None:
			return supplied
		if volume:
			# the generated phase acts at one plane: the element's centre, which
			# is where the thin approximation already puts it
			mid = supplied.shape[0] // 2
			merged = self._merge_screens(supplied[mid], chi)
			if xp.iscomplexobj(merged) and not xp.iscomplexobj(supplied):
				# The whole volume has to change MEANING, not just dtype: as a
				# real array its slices are phases, where 0 is transparent; as a
				# complex one they are transmissions, where 0 is opaque. Casting
				# would black out every slice the merge did not touch.
				supplied = xp.exp(1j * supplied)
			else:
				supplied = supplied.copy()
			supplied[mid] = merged
			return supplied
		return self._merge_screens(supplied, chi)

	def _scaled_screen(self, chi, shape:tuple, dx:float, dy:float, s, name:str):
		"""Wrap a scaled-path screen, folding in any supplied one.

		The scaled counterpart of what :meth:_phase_program does for the
		fixed path, and it exists for the same reason: every element's
		scaled=True branch goes through here, so a supplied screen cannot
		be dropped by an override that forgot about it.

		Parameters
		----------
		chi : xp.ndarray or None
			Generated phase (radians) at physical coordinates, or None.
		shape : tuple of int
			Transverse shape (ny, nx).
		dx, dy : float
			Sample spacings of the *scaled* grid (metres); the supplied screen
			is matched against the physical spacings s·Δξ.
		s : float or Sequence[float]
			Current transverse scale factor, scalar or (s_x, s_y).
		name : str
			Screen item name.

		Returns
		-------
		Signal, seashells._Phase, or None
			The screen to apply to U, or None when there is none.

		Raises
		------
		ValueError
			If the combined screen is a volume, which a scaled frame cannot
			carry: (s, R) evolves through the body, so each slice would
			need its own frame state.

		Related
		-------
		_phase_program : The fixed-path counterpart.
		_combine_screen : Does the merging and any resampling.
		"""
		from .waveoptics import axis_components
		s_x, s_y = axis_components(s)
		chi = self._combine_screen(chi, tuple(shape), s_x * dx, s_y * dy)
		if chi is None:
			return None
		if xp.ndim(chi) == 3:
			raise ValueError(
				f"volume screen on {name!r} is not supported on the scaled path: the frame "
				"(s, R) evolves through the body, so the slices would each need their own "
				"frame state. Propagate with mode='fixed', or supply a single 2D screen.")
		return _screen_item(chi, dx, dy, name)

	def _medium_screen(self, shape:tuple, dxi:float, deta:float, wavelength:float,
					   s, name:str, fraction:float=1.0, supplied:bool=True):
		"""The screen a *medium* still has to apply, beyond its own curvature.

		A thick element that reports a :meth:_scaled_segment is carried on the
		scaled path as a quadratic-index medium, so :meth:phase_shift is never
		called for it. Anything the medium's curvature cannot represent would
		then be silently dropped - which is exactly what happened to a thick
		lens's aberrations and to any supplied screen. This is the medium's
		counterpart of phase_shift: it returns only what the curvature does
		*not* already carry.

		The base implementation returns the supplied screen, if any. A medium
		with its own non-quadratic physics (see :meth:Lens._medium_screen)
		adds it.

		Parameters
		----------
		shape : tuple of int
			Transverse shape (ny, nx) of the scaled field U.
		dxi, deta : float
			Scaled-grid sample spacings.
		wavelength : float
			Wavelength (metres).
		s : float or Sequence[float]
			Current transverse scale factor, scalar or (s_x, s_y).
		name : str
			Screen item name.
		fraction : float, optional
			Share of the *distributed* physics this slice carries, by default
			1.0 (the whole body). The driver passes 1/MEDIUM_SLICES.
		supplied : bool, optional
			Whether to include the element's supplied screen, by default True.
			A supplied screen is a **plate at a plane**, not a property of the
			medium, so the driver includes it in one slice only - dividing it
			between slices would be wrong for a transmission and meaningless for
			a hard edge.

		Returns
		-------
		Signal, seashells._Phase, or None
			The screen to apply at this slice, or None when there is
			nothing to apply.

		Raises
		------
		ValueError
			From :meth:_scaled_screen, if the screen is a volume.

		Related
		-------
		_scaled_segment : Declares the element a medium in the first place.
		_propagate_wave_scaled : Distributes the result along the body.
		"""
		if not supplied:
			return None
		return self._scaled_screen(None, shape, dxi, deta, s, name)

	@staticmethod
	def _merge_screens(a, b):
		r"""Combine two co-located screens into one.

		Real screens are phases and add; anything complex is a transmission and
		multiplies. Kept separate from :meth:_combine_screen so the plane and
		volume paths cannot drift apart in how they merge.

		Parameters
		----------
		a, b : xp.ndarray
			Screens on the same grid: real phase (radians) or complex
			transmission.

		Returns
		-------
		xp.ndarray
			The combined screen - real when both inputs are, else complex.

		Raises
		------
		None

		Related
		-------
		waveoptics.apply_phase : The real/complex convention this follows.
		"""
		if xp.iscomplexobj(a) or xp.iscomplexobj(b):
			T_a = a if xp.iscomplexobj(a) else xp.exp(1j * a)
			T_b = b if xp.iscomplexobj(b) else xp.exp(1j * b)
			return T_a * T_b
		return a + b						# both real: phases add, stays real

	@property
	def beam_current(self) -> float:
		"""Current reaching this element, in amps - derived, never stated.

		:attr:Source.beam_current is the one place a current is declared;
		everywhere else it is whatever survives to that point. This reads it
		off the last propagation: an element carries no current of its own,
		only a position in a column that has one.

		Returns
		-------
		float or None
			Current in amps arriving at this element's plane, or None if
			the column has not been propagated.

		Raises
		------
		None
			None before propagation rather than an error, matching the
			convention every other result on this package follows
			(section.rays and friends are None until traced). A
			property that raised would also break any machinery that
			enumerates attributes - the tree view and the serializers both do.

		Related
		-------
		Source.beam_current : Where a current is stated.
		assemblies.Microscope.current_at : The same values, indexed by plane.

		Notes
		-----
		The value **entering** the element, so an aperture reports what arrives
		rather than what it passes - its own attenuation shows up on the next
		element. That keeps "current at z" single-valued at a plane where the
		beam is being cut.

		It is **saved with the column**, alongside .I and .rays: a
		current is one of the things a person opens a stored .sea to read,
		so it has to survive the round trip rather than be recomputed. Like
		every other stored result it is the *last* propagation's - change the
		source and re-propagate before trusting it.

		Examples
		--------
		>>> scope["C1"].beam_current                    # doctest: +SKIP
		1e-09
		"""
		current = self._arriving_current
		return None if current is None else float(current)

	def aberration_kick(self, r0:xp.ndarray):
		r"""This element's **non-linear** angular kick, from its aberrations.

		:meth:transfer_matrix can only express optics that are linear in the
		ray vector, which is the paraxial approximation. Everything an
		aberration is lives outside it. This is the companion declaration: the
		element states the extra deflection, and the generic
		:meth:propagate_ray applies it - the same declare/consume split the
		matrix already uses, so no element needs its own propagation method.

		The kick is *not* written per aberration. It is the gradient of the
		element's wave aberration function,
		:math:\Delta\theta = k^{-1}\nabla\chi, which is exact in the eikonal
		limit at **every** order, so the same code carries C10 defocus,
		C30 spherical and C56 sixfold alike:
		:meth:aberrations.Aberrations.deflection_at supplies it and this
		method only decides *where along the element* it acts. An element with
		no :attr:aberrations returns None - "I am exactly my matrix" -
		which keeps aberration-free columns bit-for-bit unchanged.

		Parameters
		----------
		r0 : xp.ndarray
			Rays **entering** the element, shape (n_rays, len(convention)).

		Returns
		-------
		tuple of xp.ndarray or None
			(delta_x, delta_y, delta_xt, delta_yt) - offsets in metres and
			radians, each shape (n_rays,) - or None when the element is
			purely linear. A point-like element contributes angle only, but a
			**body** also displaces the ray: its aberration acts part-way
			through and the remaining length converts that kick into a position
			offset as well.

		Raises
		------
		None
			An element with no aberrations, or no focal power to define a pupil
			angle, returns None rather than raising.

		Related
		-------
		aberrations.Aberrations.deflection_at : The physics, for all orders.
		aberrations.Aberrations.phase_at : The same function on the wave path.
		transfer_matrix : The linear part, which this deliberately does not touch.
		propagate_ray : The generic consumer.

		Notes
		-----
		A **thin** element (length == 0) takes one impulsive kick at its
		plane, which is exact. A **thick** body distributes the perturbation
		along its length: a slice dz acts on the *local* ray height, and the
		remaining body then carries that kick to the exit, turning part of it
		into a position offset. To first order,

		.. math::

			\Delta x_{exit} = \frac{1}{L}\int_0^L\!\Delta\theta_x\big(r(z)\big)\,
			   B(L-z)\,dz, \quad
			\Delta\theta_{exit} = \frac{1}{L}\int_0^L\!
			   \Delta\theta_x\big(r(z)\big)\,D(L-z)\,dz

		with :math:B, D entries of the body's own :meth:transfer_block over
		the *remaining* length, and the :math:1/L chosen so the
		:math:L \to 0 limit is the thin kick. The integral is Simpson over 64
		intervals.

		This matters on a real objective. OL1 in basic_column is 10 mm thick
		with :math:KL = 1.30, and putting the whole aberration at its entrance
		face over-estimates the exit angle by **3.3x**: :math:r(z) falls as the
		body focuses, and the kick from each slice is then itself focused by the
		rest of the body. Both effects reduce it, and the weight
		:math:D(L-z) = \cos K(L-z) is what makes the factor 0.31 rather than
		the 0.51 that :math:\int\cos^3 alone would suggest.

		The paraxial planes from
		:meth:assemblies.Microscope.conjugate_planes are unaffected by this by
		construction: they are properties of the matrix, and aberration is
		defined as the *departure* from them. That is why the kick is kept out
		of the matrix rather than linearized into it.
		"""
		ab = getattr(self, "aberrations", None)
		P = getattr(self, "focal_power", 0.0) or 0.0
		if not ab or P == 0:
			return None
		x = r0[:, columnByName("x")]
		y = r0[:, columnByName("y")]
		L = self.length or 0.0
		if L <= 0:							# thin: one impulsive kick, exact
			dxt, dyt = ab.deflection_at(x, y, P)
			z = xp.zeros_like(x)
			return z, z.copy(), dxt, dyt
		# Thick: the perturbation is DISTRIBUTED along the body. A slice dz acts
		# on the LOCAL ray height, and the rest of the body then turns that kick
		# into a position offset too, so integrating is not the same as placing
		# the whole thing at one face.
		xt = r0[:, columnByName("xt")]
		yt = r0[:, columnByName("yt")]
		n = 64								# Simpson over the body
		zs = xp.linspace(0.0, L, n + 1)
		w = xp.ones(n + 1) ; w[1:-1:2] = 4.0 ; w[2:-1:2] = 2.0
		w = w * (1.0 / n) / 3.0				# note: no L, so L -> 0 gives the thin kick
		dx = xp.zeros_like(x) ; dy = xp.zeros_like(y)
		dxt = xp.zeros_like(x) ; dyt = xp.zeros_like(y)
		for zi, wi in zip(zs, w):
			A_i, B_i = self.transfer_block(dz=float(zi))[0]			# to the slice
			x_i = A_i * x + B_i * xt
			y_i = A_i * y + B_i * yt
			kx, ky = ab.deflection_at(x_i, y_i, P)
			rest = self.transfer_block(dz=float(L - zi))			# and onward
			B_u, D_u = float(rest[0, 1]), float(rest[1, 1])
			dx = dx + wi * kx * B_u
			dy = dy + wi * ky * B_u
			dxt = dxt + wi * kx * D_u
			dyt = dyt + wi * ky * D_u
		return dx, dy, dxt, dyt

	def _scaled_segment(self):
		r"""Report this element as a *segment* for the scaled wave path, if it is one.

		Most elements act on the scaled representation as a point event: a
		curvature kick and/or a phase screen (:meth:phase_shift with
		scaled=True), sandwiched between two half-length free segments. A
		**thick round lens** is different - it is a quadratic-index *medium*, so
		the scaled factorization can carry it exactly as one segment whose scale
		law is sinusoidal instead of linear, with no screen and no kick. This
		hook lets such an element say so - and a thick **quadrupole** likewise,
		with opposite curvature on the two axes.

		Driver-only, hence private: it is consumed by
		:meth:_propagate_wave_scaled and never called by user code. The
		boolean half of the question is derivable from length alone, but the
		*payload* is not - a drift is a medium too (K = 0, free space) and a
		dipole is a medium that is not quadratic-index, so the driver needs the
		law and the strength, not just "do I occupy space".

		Returns
		-------
		tuple or None
			('quadratic', kappa, larmor) for a constant-curvature medium, or
			None (the base class) meaning "treat me as a point event inside
			free space". kappa is the signed curvature in 1/metres² of
			u'' + kappa·u = 0 - positive focuses (harmonic), negative
			defocuses (hyperbolic) - scalar for an isotropic medium or an
			(x, y) pair for an astigmatic one. larmor is the body's
			rotation angle in radians, declared by the element because only it
			knows whether it has an axial field.

		Related
		-------
		phase_shift : The point-event contract used when this returns None.
		waveoptics.propagate_quadratic_segment_scaled : Consumes the 'quadratic' case.

		Notes
		-----
		Only the scaled/hybrid wave paths consult this; the fixed-grid path still
		slices a thick element into half-length kernels around a phase screen,
		because a fixed grid cannot follow the medium's scale law.
		"""
		return None

	def _phase_program(self, dimensions, wavelength:float, chi, name:str):
		r"""Assemble the fixed-grid phase program for this element.

		Shared by the concrete phase_shift implementations: wraps the
		element's real-space screen (if any) between free segments totalling
		the element's length. A screen-less element yields a single full-length
		segment.

		A **2D** screen is the thin approximation, [kernel(L/2), screen,
		kernel(L/2)]: the whole phase acts at the element's mid-plane.

		A **3D** screen (n, ny, nx) is a *volume* - a medium the caller has
		described slice by slice, such as the material inside a fabricated
		plate - and becomes a symmetric **multislice**:

		.. math::

			\big[\,k(\tfrac{L}{2n}),\ S_0,\ k(\tfrac{L}{n}),\ S_1,\ \dots,\
			S_{n-1},\ k(\tfrac{L}{2n})\,\big]

		with the slices evenly spaced through the body and free propagation
		between them. At n = 1 this *is* the thin program, term for term,
		which is why one rule covers both.

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:phase_shift).
		wavelength : float
			Wavelength (metres).
		chi : xp.ndarray or None
			Real-space screen - 2D for a plane, 3D for a volume - or None
			for a pure free segment.
		name : str
			Screen item name; volume slices are suffixed with their index.

		Returns
		-------
		list
			Phase Signals in application order (possibly empty for a
			zero-length, screen-less element).

		Raises
		------
		ValueError
			If a 3D screen is given for a zero-length element, which has no
			volume for the slices to occupy.

		Related
		-------
		phase_shift : The callers.
		waveoptics.apply_phase : Applies each item in turn.

		Notes
		-----
		Free propagation between slices is the standard multislice assumption:
		each slice is thin enough that the field does not diffract measurably
		while crossing it. Nothing here enforces that - the caller chose the
		slicing.
		"""
		from .seashells import grid_of
		ny, nx, dy, dx = grid_of(dimensions)
		# Combined HERE rather than in each phase_shift, so every element picks
		# up a supplied screen for free and no future override can forget to.
		chi = self._combine_screen(chi, (ny, nx), dx, dy)
		L = self.length
		items = []
		if chi is None:
			if L != 0:
				items.append(_kernel_item(ny, nx, dy, dx, wavelength, L))
			return items
		if xp.ndim(chi) == 3:
			n = chi.shape[0]
			if L == 0:
				raise ValueError(
					f"{name!r} has a volume screen of {n} slices but zero length; a volume "
					"needs somewhere to sit. Give the element a length, or supply a single "
					"2D screen for a plane.")
			items.append(_kernel_item(ny, nx, dy, dx, wavelength, L / (2 * n)))
			for i in range(n):
				items.append(_screen_item(chi[i], dx, dy, f"{name} slice {i}"))
				if i < n - 1:
					items.append(_kernel_item(ny, nx, dy, dx, wavelength, L / n))
			items.append(_kernel_item(ny, nx, dy, dx, wavelength, L / (2 * n)))
			return items
		if L != 0:
			items.append(_kernel_item(ny, nx, dy, dx, wavelength, L / 2))
		items.append(_screen_item(chi, dx, dy, name))
		if L != 0:
			items.append(_kernel_item(ny, nx, dy, dx, wavelength, L / 2))
		return items

	def propagate_ray(self, r0:xp.ndarray | Rays,
					  z:float=None, z0:float=0) -> xp.ndarray:
		"""propagate an array through an element.

		Parameters
		----------
		r0 : xp.ndarray
			List of rays with possible initial conditions (x, θx, y, θy, E).
		z : None | int | float | xp.ndarray, optional
			Positions in the element to propagate to by default None
		z0 : None | float, optional
			Initial position of the element, by default 0

		Returns
		-------
		xp.ndarray
			List of propagated rays with initial condition (x, θx, y, θy, z, E)

		Notes
		-----
		An element off the axis (:attr:`alignment`) acts in its own frame: the
		rays, and so what :meth:`aberration_kick` and :meth:`apply_intensity`
		see, are taken relative to its axis, and returned to the column's.
		"""
		paired = isinstance(r0,Rays)
		rays = xp.asarray(r0)
		offsets = self.alignment_offsets()
		if offsets is not None:					# into the element's own frame (None: skipped)
			rays = rays - offsets[0]
		m = self.transfer_matrix()
		rf = xp.einsum('mn,in->im', m, rays) # matrix multiplication for a "list of vectors"
		# additive terms: z_new = z_old+length (rotation is handled separately, see apply_rotation)
		rf[:,columnByName("z")] += self.length
		rf[:,columnByName("x")] += getattr(self,"shift_x",0)
		rf[:,columnByName("y")] += getattr(self,"shift_y",0)
		rf[:,columnByName("xt")] += getattr(self,"tilt_x",0)
		rf[:,columnByName("yt")] += getattr(self,"tilt_y",0)
		# aberration: the part of the element's optics that is NOT a matrix.
		# Declared by the element, applied here, exactly as transfer_matrix is.
		kick = self.aberration_kick(rays)
		if kick is not None:
			dx, dy, dxt, dyt = kick
			rf[:,columnByName("x")] += dx
			rf[:,columnByName("y")] += dy
			rf[:,columnByName("xt")] += dxt
			rf[:,columnByName("yt")] += dyt
		# chromatic: not a pupil aberration but an energy-dependent power, so
		# it is declared and applied separately (see chromatic_kick).
		chromatic = self.chromatic_kick(rays)
		if chromatic is not None:
			rf[:,columnByName("xt")] += chromatic[0]
			rf[:,columnByName("yt")] += chromatic[1]
		if offsets is not None:					# and back into the column's
			rf = rf + offsets[1]

		if paired:
			result = r0.copy()
			result.rays = rf
			result.R = self.apply_rotation(r0.R)
			result.I_per_ray = self.apply_intensity(r0.I_per_ray,rays)
			return result
		return rf

	def apply_intensity(self, I:xp.ndarray, r0:xp.ndarray) -> xp.ndarray:
		"""Return the beam intensity after passing through this element.

		Intensity is tracked as a parallel array rather than as a ray coordinate.
		Most elements leave it unchanged; overriding classes (e.g. Aperture)
		attenuate it. Called by the section/microscope drivers *before*
		propagate_ray transforms the rays, so r0 is the incoming ray table.

		Parameters
		----------
		I : xp.ndarray
			Per-ray intensity entering the element, shape (n_rays,).
		r0 : xp.ndarray
			Incoming ray table (geometric coordinates), used by elements whose
			attenuation depends on ray positions (e.g. an aperture).

		Returns
		-------
		xp.ndarray
			Per-ray intensity leaving the element, shape (n_rays,).

		Related
		-------
		Aperture.apply_intensity : Attenuates intensity by the cropped-area fraction.
		"""
		return I

	def apply_rotation(self, R:xp.ndarray) -> xp.ndarray:
		"""Return the cumulative Larmor rotation after this element.

		Rotation is tracked as a parallel array rather than as a ray coordinate.
		Thick lenses accumulate rotation via self.larmor_rotation (set as a side
		effect of :meth:transfer_matrix), so this must be called *after*
		propagate_ray. (Not to be confused with self.rotation, the user-set
		roll of an element about the optical axis.)

		Parameters
		----------
		R : xp.ndarray
			Per-ray cumulative rotation (radians) entering the element,
			shape (n_rays,).

		Returns
		-------
		xp.ndarray
			Per-ray cumulative rotation leaving the element, shape (n_rays,).

		Related
		-------
		Lens.transfer_matrix : Sets self.larmor_rotation for finite-thickness lenses.
		"""
		return R + getattr(self, "larmor_rotation", 0)

	def propagate_moments(self, mu:xp.ndarray, Sigma:xp.ndarray, closure=None) -> tuple:
		r"""Propagate the beam's first and second moments through this element.

		Describes the ensemble by a mean state mu and covariance Sigma over
		the geometric phase space and transports them analytically through the same
		ray-transfer matrix used by :meth:propagate_ray:

		.. math::

			\mu' = M \mu + a, \qquad \Sigma' = M \Sigma M^{\mathsf T}

		where M is :meth:transfer_matrix and a collects the affine terms
		(drift length, dipole tilt, ...). Covariance is invariant to the affine
		offset a, so the mean is obtained by reusing :meth:propagate_ray.

		An element carrying :attr:`aberrations` or a nonzero
		:attr:`chromatic_aberration` also updates the covariance
		**analytically**. Terms linear in the ray vector (``C10``, aligned
		``C12``) fold into the matrix exactly. What is left is a genuinely
		nonlinear kick, and its statistics come from the kick written as a
		polynomial (:meth:`aberration_monomials`,
		:meth:`chromatic_monomials`) evaluated through a **moment closure** —
		by default :class:`moments.GaussianMomentClosure`, which supplies the
		higher central moments by Isserlis' theorem. No sampling, no
		integrals, and no aberration-specific algebra.

		The closure is an explicit, replaceable argument rather than an
		assumption baked into this method. Using it does not make the beam
		Gaussian: it records what was assumed at one nonlinear step, which is
		exactly the distinction that matters when a *second* aberrated element
		acts on a distribution the first one already distorted.

		Parameters
		----------
		mu : xp.ndarray
			Mean state vector, shape (len(convention),).
		Sigma : xp.ndarray
			Covariance matrix, shape (len(convention), len(convention)).
		closure : moments.MomentClosure, optional
			How moments above second order are supplied to a nonlinear kick,
			by default :class:`moments.GaussianMomentClosure`. An ideal
			element ignores it, needing no moments it does not already carry.

		Returns
		-------
		tuple of xp.ndarray
			(mu_out, Sigma_out) after the element.

		Related
		-------
		propagate_ray : Ray transport sharing the same transfer matrix.
		Source.moments : Seeds the initial (mu, Sigma).
		_aberration_moment_pieces : The closure terms.

		Notes
		-----
		Valid in the paraxial/linear regime, where the transfer matrix acts as a
		linear map on phase space and a Gaussian ensemble stays Gaussian. The
		aberration closure is exact for a **centered** Gaussian with decoupled
		transverse planes passing one aberrated element; through several
		aberrated elements the beam re-Gaussianizes at each (the standard rms
		treatment of nonlinearities). A thick body applies its aberration as if
		thin at the element, the same first-order compromise the fixed wave
		path makes. Every Krivanek order the pupil carries is closed, not only
		the third: the kick is recovered as a polynomial and the closure
		answers at any degree. Chromatic is the exception to the closure
		caveat entirely — its covariance term needs only a fourth moment that
		factorizes when the energy spread is independent of the transverse
		coordinates, so it is exact rather than closed.
		"""
		M = self.transfer_matrix()
		ab = self.aberrations
		P = getattr(self, "pupil_power", None) or (getattr(self, "focal_power", 0.0) or 0.0)
		if not ((ab or self.chromatic_aberration) and P):
			Sigma_out = M @ Sigma @ M.T
			mu_out = self.propagate_ray(mu.reshape(1, -1))[0]
			return mu_out, Sigma_out
		# The aberrations act about the element's own axis (alignment), as on the ray path.
		offsets = self.alignment_offsets()
		mu_local = mu if offsets is None else mu - offsets[0]
		M_l, delta_mean, C, D = self._aberration_moment_pieces(M, Sigma, ab, float(P),
															   mu_local, closure)
		Sigma_out = M_l @ Sigma @ M_l.T + M_l @ C + C.T @ M_l.T + D
		# The mean moves by the ENSEMBLE-average kick, which is not what the
		# centroid ray feels: propagate_ray would apply delta(mu). Take the
		# ideal ray for the affine terms (z, shifts, tilts), then add the
		# aberration's linear and nonlinear contributions explicitly.
		with suspended_aberrations([self]):
			mu_out = self.propagate_ray(mu.reshape(1, -1))[0]
		mu_out = mu_out + (M_l - M) @ mu_local + delta_mean
		return mu_out, Sigma_out

	def aberration_monomials(self, P:float) -> dict:
		r"""This element's nonlinear angular kick, written as a polynomial.

		The ray path evaluates the kick numerically, one value per ray
		(:meth:`aberration_kick`). The covariance path cannot: it has no rays,
		only moments, so it needs the kick as an **algebraic** object whose
		moments can be taken. A Krivanek term of order ``n`` deflects by a
		polynomial that is homogeneous of degree ``n`` in ``(x, y)`` — the
		:math:`\theta^n` in :meth:`aberrations.Aberrations.deflection_at`
		times an azimuthal factor that always collapses to one — so the
		polynomial is fully determined by its values on the unit circle.

		This recovers it there: evaluate the existing deflection at ``n+1``
		directions and solve for the coefficients of
		:math:`x^{n-j}y^{j}`. That keeps the repository's "no per-aberration
		code" property intact on this path too — a term the covariance mode
		has never seen is handled the day it is added to
		:data:`aberrations.KRIVANEK_TERMS`, with no algebra written by hand.

		Only the **residual** terms appear. ``C10`` and an aligned ``C12`` are
		linear in the ray vector, so :func:`_split_quadratic_aberrations`
		folds them into the transfer matrix exactly and they are not kicks at
		all.

		Parameters
		----------
		P : float
			The pupil power (1/metres) the coefficients are defined against.

		Returns
		-------
		dict
			Maps the ``xt`` and ``yt`` column indices to lists of
			``(coefficient, indices)`` monomials in **absolute** coordinates,
			where ``indices`` is a tuple of ``x``/``y`` column indices with
			repetition. Empty when the element is ideal, has no pupil power,
			or carries only terms the matrix already absorbed.

		Raises
		------
		None

		Related
		-------
		aberration_kick : The same kick, evaluated per ray.
		moments.center_monomials : Converts the result to central coordinates.
		_aberration_moment_pieces : The consumer.

		Notes
		-----
		The recovery is exact up to floating point, and
		``test_aberration_monomials_reproduce_the_kick`` pins it against
		:meth:`aberrations.Aberrations.deflection_at` at random coordinates.
		Homogeneity is what makes sampling on the unit circle legitimate: the
		coefficients carry no length scale of their own.

		Examples
		--------
		>>> Lens(focal_length=0.01, aberrations={'C30': 1e-3}).aberration_monomials(100.0)  # doctest: +SKIP
		{1: [(-100000.0, (0, 0, 0)), (-100000.0, (0, 2, 2))], 3: [...]}
		"""
		ix, ixt = columnByName("x"), columnByName("xt")
		iy, iyt = columnByName("y"), columnByName("yt")
		ab = self.aberrations
		P = float(P)
		if not ab or P == 0:
			return {}
		_, _, residual = _split_quadratic_aberrations(ab, P, P, P)
		out = {ixt: [], iyt: []}
		for name, c in residual.items():
			n = KRIVANEK_TERMS[name][0]
			angles = xp.pi * xp.arange(n + 1) / (n + 1)		# spread over a half turn
			cs, sn = xp.cos(angles), xp.sin(angles)
			basis = xp.stack([cs**(n - j) * sn**j for j in range(n + 1)], axis=1)
			dxt, dyt = Aberrations({name: c}).deflection_at(cs, sn, P)
			for j, (ax, ay) in enumerate(zip(xp.linalg.solve(basis, dxt),
											 xp.linalg.solve(basis, dyt))):
				idx = (ix,) * (n - j) + (iy,) * j
				if ax:
					out[ixt].append((float(ax), idx))
				if ay:
					out[iyt].append((float(ay), idx))
		return {col: terms for col, terms in out.items() if terms}

	def chromatic_monomials(self, P:float, mu:xp.ndarray) -> dict:
		r"""This element's chromatic kick, as a polynomial in central coordinates.

		Chromatic aberration is the one term here that is not a function of
		the pupil coordinate alone: an off-energy electron is focused at a
		different power, so the deflection is proportional to the *product* of
		the ray height and its energy deviation. With
		:math:`\delta = (E - E_0)/E_0` the fractional deviation and
		:math:`C_c` the chromatic coefficient,

		.. math::

			\Delta f = C_c\,\delta \;\Longrightarrow\;
			\Delta P = -C_c P^2 \delta \;\Longrightarrow\;
			\delta\theta_x = -\Delta P\,x = C_c P^2 \delta\,x

		and likewise in y. Being **bilinear** — a product of two state
		components — this cannot be folded into the 6×6 transfer matrix the
		way ``C10`` defocus can, even though both are "just a power change":
		the power change is different for each member of the ensemble.

		The reference :math:`E_0` is the beam's own mean energy, so what this
		models is chromatic **blur** from the energy *spread*. A beam
		uniformly off its design energy is a defocus, not an aberration, and
		is deliberately not applied here.

		Parameters
		----------
		P : float
			The pupil power (1/metres).
		mu : xp.ndarray
			Mean state vector, shape ``(len(convention),)``. Supplies both the
			reference energy :math:`E_0 = \mu_E` and the beam offset, since a
			displaced beam turns part of the bilinear term into one linear in
			the energy deviation alone.

		Returns
		-------
		dict
			Maps the ``xt`` and ``yt`` column indices to lists of
			``(coefficient, indices)`` monomials in **central** coordinates
			(deviations from ``mu``), ready for
			:func:`moments.kick_moments`. Empty when the element is
			achromatic, has no pupil power, or the beam carries no energy.

		Raises
		------
		None

		Related
		-------
		chromatic_kick : The same kick, evaluated per ray.
		aberration_monomials : The geometric counterpart.

		Notes
		-----
		Unlike the geometric monomials these are emitted already centered:
		the energy factor is a deviation by definition, so passing them
		through :func:`moments.center_monomials` would wrongly re-expand it
		about :math:`\mu_E`.

		The resulting covariance contribution
		:math:`\Delta\Sigma_{\theta\theta} = \kappa^2\sigma_\delta^2\sigma_x^2`
		is **exact** rather than a closure approximation whenever the energy
		spread is independent of the transverse coordinates, because the only
		fourth moment it needs factorizes.
		"""
		ix, ixt = columnByName("x"), columnByName("xt")
		iy, iyt = columnByName("y"), columnByName("yt")
		iE = columnByName("E")
		Cc, P = float(self.chromatic_aberration or 0.0), float(P)
		E0 = float(mu[iE])
		if Cc == 0.0 or P == 0.0 or E0 == 0.0:
			return {}
		kappa = Cc * P**2 / E0
		out = {ixt: [(kappa * float(mu[ix]), (iE,)), (kappa, (iE, ix))],
			   iyt: [(kappa * float(mu[iy]), (iE,)), (kappa, (iE, iy))]}
		return {col: [(c, i) for c, i in terms if c] for col, terms in out.items()}

	def chromatic_kick(self, r0:xp.ndarray):
		r"""This element's chromatic angular kick, per ray.

		The ray-path companion to :meth:`chromatic_monomials`, and the
		reference the covariance closure is checked against. Each ray is
		deflected by :math:`C_c P^2 \delta\,x` with
		:math:`\delta = (E - E_0)/E_0` its own fractional energy deviation,
		measured against the **mean energy of the incoming rays** — so a
		monoenergetic bundle is unaffected, which is correct: chromatic
		aberration blurs because of spread, not because of an offset.

		Parameters
		----------
		r0 : xp.ndarray
			Rays entering the element, shape ``(n_rays, len(convention))``.

		Returns
		-------
		tuple of xp.ndarray or None
			``(delta_xt, delta_yt)`` in radians, or ``None`` when the element
			is achromatic, has no pupil power, or the rays carry no energy.

		Raises
		------
		None

		Related
		-------
		chromatic_monomials : The same kick, as an algebraic object.
		aberration_kick : The geometric counterpart.

		Notes
		-----
		Applied as one impulsive kick at the element, as the fixed wave path
		treats aberrations in a thick body — a first-order compromise for a
		body of finite length.
		"""
		Cc = float(self.chromatic_aberration or 0.0)
		if Cc == 0.0:
			return None
		P = getattr(self, "pupil_power", None) or (getattr(self, "focal_power", 0.0) or 0.0)
		if not P:
			return None
		rays = xp.asarray(r0)
		E = rays[:, columnByName("E")]
		E0 = float(xp.mean(E))
		if E0 == 0.0:
			return None
		kappa = Cc * float(P)**2 / E0
		delta = E - E0
		return kappa * delta * rays[:, columnByName("x")], kappa * delta * rays[:, columnByName("y")]

	def _aberration_moment_pieces(self, M:xp.ndarray, Sigma:xp.ndarray,
								  ab, P:float, mu:xp.ndarray=None,
								  closure=None) -> tuple:
		r"""The covariance pieces of an aberrated element, from its kick polynomial.

		The aberrated map is :math:`r' = M_l r + \delta(r)`. Terms that are
		*linear* in the ray vector are not kicks at all — ``C10`` and an
		aligned ``C12`` are power changes, so
		:func:`_split_quadratic_aberrations` folds them into :math:`M_l`
		exactly. What is left is genuinely nonlinear, and its statistics come
		from :meth:`aberration_monomials` and :meth:`chromatic_monomials`
		(the kick as a polynomial) evaluated through ``closure`` (the moments
		that polynomial needs but the beam state does not carry).

		Nothing here is aberration-specific. The closure is asked for central
		moments by column index and answers for any order, so a term added to
		:data:`aberrations.KRIVANEK_TERMS` reaches this path with no algebra
		written by hand — and swapping ``closure`` genuinely changes the
		physics rather than relabelling it.

		Parameters
		----------
		M : xp.ndarray
			The element's ideal transfer matrix.
		Sigma : xp.ndarray
			Entrance covariance, shape ``(len(convention),)*2``.
		ab : aberrations.Aberrations
			The element's aberration function.
		P : float
			The pupil power (EFL power, or an ``AberrationScreen``'s
			``pupil_power``).
		mu : xp.ndarray, optional
			Entrance mean state, shape ``(len(convention),)``. Defaults to a
			centered beam. Needed because a kick is written in absolute
			coordinates while moments are central, and because chromatic
			needs the reference energy.
		closure : moments.MomentClosure, optional
			Supplies the moments above second order, by default
			:class:`moments.GaussianMomentClosure`.

		Returns
		-------
		tuple of xp.ndarray
			``(M_l, delta_mean, C, D)`` — the matrix with the linear
			aberration kicks folded in, the ensemble-mean kick
			``<delta>``, the state-kick cross-covariance
			``C[a, c] = Cov(r_a, delta_c)``, and the kick self-covariance
			``D[c, d] = Cov(delta_c, delta_d)``.

		Raises
		------
		None

		Related
		-------
		propagate_moments : The consumer.
		aberration_monomials, chromatic_monomials : The kick, as a polynomial.
		moments.kick_moments : Where the closure is actually applied.
		_split_quadratic_aberrations : Supplies the linear (power-change) part.

		Notes
		-----
		``delta_mean`` is returned separately rather than absorbed, because an
		even-order aberration shifts the ensemble mean by an amount the
		*centroid ray* does not feel: the centroid picks up
		:math:`\delta(\mu)`, the ensemble picks up
		:math:`\langle\delta(r)\rangle`, and for a centered beam with a
		quadratic kick the first is zero while the second is not. Discarding
		the difference would silently move a real mean shift into the width.
		"""
		ix, ixt = columnByName("x"), columnByName("xt")
		iy, iyt = columnByName("y"), columnByName("yt")
		n = len(convention)
		if mu is None:
			mu = xp.zeros(n)
		# linear terms (C10, aligned C12) are power changes: exact in the matrix
		P_x, P_y, _ = _split_quadratic_aberrations(ab, P, P, P)
		M_l = xp.array(M, dtype=float)
		M_l[ixt, ix] -= (P_x - P)
		M_l[iyt, iy] -= (P_y - P)
		monomials = {}
		for col, terms in self.aberration_monomials(P).items():		# absolute -> central
			monomials.setdefault(col, []).extend(center_monomials(terms, mu))
		for col, terms in self.chromatic_monomials(P, mu).items():	# already central
			monomials.setdefault(col, []).extend(terms)
		if not monomials:
			return M_l, xp.zeros(n), xp.zeros((n, n)), xp.zeros((n, n))
		delta_mean, C, D = kick_moments(monomials, Sigma,
										closure if closure is not None else GaussianMomentClosure())
		return M_l, delta_mean, C, D

	def zone_power_shift(self, h:float) -> tuple:
		r"""Per-axis focal-power change this element applies to a pupil zone.

		The analytic bridge from aberrations to ABCD optics: a ray in the
		zone at height ``h`` picks up the extra deflection
		:math:`\Delta\theta = (1/k)\nabla\chi`, and dividing by ``h`` turns
		that into an equivalent **power change** for the zone,
		:math:`\Delta P(h) = -\Delta\theta(h)/h` (spherical:
		:math:`C_{30}P^4h^2`; defocus: :math:`C_{10}P^2`; and every other
		term through :meth:`aberrations.Aberrations.deflection_at`, with no
		per-term code). Zone-modified transfer blocks built from this are how
		:meth:`assemblies.Microscope.focal_surface` computes the aberrated
		focal surface in closed form.

		Parameters
		----------
		h : float
			Zone height at this element (metres); the x value is evaluated at
			``(h, 0)`` and the y value at ``(0, h)``.

		Returns
		-------
		tuple of float
			``(dP_x, dP_y)`` in 1/metres; ``(0, 0)`` for an ideal element,
			zero pupil power, or ``h = 0`` (the axis has no zone).

		Raises
		------
		None

		Related
		-------
		aberration_kick : The same deflection, applied per ray.
		assemblies.Microscope.focal_surface : The frame-method consumer.
		"""
		ab = self.aberrations
		P = getattr(self, "pupil_power", None) or (getattr(self, "focal_power", 0.0) or 0.0)
		if not ab or P == 0 or h == 0:
			return 0.0, 0.0
		dxt_x, _ = ab.deflection_at(xp.asarray([h]), xp.asarray([0.0]), float(P))
		_, dyt_y = ab.deflection_at(xp.asarray([0.0]), xp.asarray([h]), float(P))
		return float(-dxt_x[0] / h), float(-dyt_y[0] / h)

	def propagate_wave(self, signal, mode:Literal['fixed','scaled','hybrid']='fixed',
					   s_min:float=1e-3, log:list=None, absorb:float=0.1,
				   crossover:Literal['flat','jump']='flat', rotate:bool=False):
		r"""Propagate a wavefield through this element in the selected wave mode.

		The one wave-optics analog of :meth:propagate_ray, covering all three
		wave representations via mode:

		- 'fixed' - paraxial wave on a fixed physical grid. Consumes the
		  element's :meth:phase_shift program (space-tagged screens and
		  free-segment kernels).
		- 'scaled' - scaled-Fresnel wave (handoff Eqs 23-48): the state is
		  the reduced field U(ξ, η) of ψ = (1/s)·U·exp[ik(x²+y²)/2R]
		  plus the frame scalars (s, R, τ). A finite length is split as
		  free L/2 → element action → free L/2;
		  :meth:phase_shift(scaled=True) supplies the split into curvature
		  (1/R⁺ = 1/R⁻ − power, Eq 45) and a residual screen applied to U
		  under a sampling guard (Eqs 47-48). A single frame: propagation
		  raises before a beam crossover (the frame's s = 0 singularity).
		- 'hybrid' - the scaled representation with automatic frame
		  switching (:func:waveoptics.propagate_free_scaled_hybrid):
		  converging frames flatten before their crossover, the wave crosses
		  the real focus on a flat frame - the crossover (back-focal) plane is
		  logged - and re-factors onto a diverging frame past it.

		Parameters
		----------
		signal : Signal or seashells._Wavefield or seashells._ScaledWavefield
			Incoming wavefield: physical for 'fixed', scaled for
			'scaled'/'hybrid' (from :meth:Source.wave).
		mode : {'fixed', 'scaled', 'hybrid'}, optional
			Wave representation, by default 'fixed'.
		s_min : float, optional
			Backstop crossover guard for the scaled/hybrid paths (handoff
			Eq 52), by default 1e-3. Ignored for 'fixed'.
		log : list, optional
			Scaled/hybrid only: interior frame-switch and crossover planes are
			appended to this list as scaled Signals (tags flatten /
			crossover / rediverge in metadata). None (default)
			discards them.
		absorb : float, optional
			Scaled/hybrid only: absorbing-boundary margin fraction (default
			0.1). Field diffracting out of the modeled field of view is
			absorbed (physically: those electrons leave the beam) instead of
			wrapping around the periodic grid and interfering with the beam
			as an axis-aligned artifact. 0 restores pure periodic
			propagation (exact energy conservation).

		Returns
		-------
		Signal or seashells._Wavefield or seashells._ScaledWavefield
			Wavefield at the element exit in the same representation.

		Raises
		------
		ValueError
			Unknown mode; from the scaled path: the single frame reaching
			its crossover, or an under-sampled screen.
		NotImplementedError
			'scaled' or 'hybrid' on an element off the axis
			(:attr:`alignment`); the fixed path carries it.

		Related
		-------
		phase_shift : The per-element wave physics consumed by every mode.
		waveoptics.propagate_free_scaled_hybrid : The hybrid crossover engine.
		Source.wave : Seeds the matching initial state per mode.

		Notes
		-----
		Larmor rotation of thick lenses is not applied to the wavefield
		(documented approximation); on the scaled paths a thick element is
		treated as thin between two half-length free segments.
		"""
		if mode == 'fixed':
			return self._propagate_wave_fixed(signal)
		if mode in ('scaled', 'hybrid'):
			return self._propagate_wave_scaled(signal, hybrid=(mode == 'hybrid'), rotate=rotate,
											   s_min=s_min, log=log, absorb=absorb,
											   crossover=crossover)
		raise ValueError(f"Unknown wave mode {mode!r}; expected 'fixed', 'scaled', or 'hybrid'.")

	def _propagate_wave_fixed(self, signal):
		"""Fixed-grid wave step: apply the element's phase program.

		Parameters
		----------
		signal : Signal or seashells._Wavefield
			Incoming physical wavefield.

		Returns
		-------
		Signal or seashells._Wavefield
			Wavefield at the element exit, on the same transverse grid.

		Related
		-------
		propagate_wave : The mode-dispatching public method.
		"""
		from .waveoptics import apply_phase
		from .seashells import make_wavefield_signal, read_wavefield, phase_space_of
		data, dx, dy, wavelength, z = read_wavefield(signal)
		dimensions = getattr(signal, "dimensions", None)
		if dimensions is None:
			dimensions = (data.shape, dx, dy)
		data = self._wave_frame(data, dx, dy, wavelength, leaving=False)
		for phase in self.phase_shift(dimensions, wavelength):
			data = apply_phase(data, phase.data, phase_space_of(phase))
		data = self._wave_frame(data, dx, dy, wavelength, leaving=True)
		z_out = (z if z is not None else 0.0) + self.length
		return make_wavefield_signal(data, dx, dy, wavelength, z=z_out,
									 name=getattr(signal, "name", "wavefield"))

	def _wave_frame(self, data, dx:float, dy:float, wavelength:float, leaving:bool):
		r"""Move a physical wavefield into this element's own frame, or out of it.

		The wave form of :meth:`alignment_offsets`: entering, the field is
		translated by minus the axis's entrance offset and tilted by minus its
		angle; leaving, tilted back and translated by the exit offset. Between
		the two the element's :meth:`phase_shift` program acts about its own
		axis.

		Parameters
		----------
		data : np.ndarray
			Complex field ``(ny, nx)`` on the fixed grid.
		dx, dy : float
			Sample spacings (metres).
		wavelength : float
			Wavelength (metres).
		leaving : bool
			Out of the element's frame (True) or into it (False).

		Returns
		-------
		np.ndarray
			The field in the new frame; ``data`` itself when the element is on
			the axis.

		Raises
		------
		ValueError
			From :meth:`alignment_offsets`.

		Related
		-------
		_propagate_wave_fixed : The consumer.
		waveoptics.shift_phase, waveoptics.linear_phase : The two moves.

		Notes
		-----
		A global phase is dropped. The grid is periodic, so an offset beyond
		the field's empty margin wraps.
		"""
		offsets = self.alignment_offsets()
		if offsets is None:
			return data
		from .waveoptics import apply_phase, linear_phase, shift_phase
		axis = offsets[1] if leaving else offsets[0]
		sign = 1.0 if leaving else -1.0
		ix, ixt, iy, iyt = (columnByName(k) for k in ("x", "xt", "y", "yt"))
		ramp = linear_phase(data.shape, dx, dy, wavelength, sign * axis[ixt], sign * axis[iyt])
		move = shift_phase(data.shape, dx, dy, sign * axis[ix], sign * axis[iy])
		if leaving:
			return apply_phase(apply_phase(data, ramp), move, "scattering")
		return apply_phase(apply_phase(data, move, "scattering"), ramp)

	def _propagate_wave_scaled(self, signal, hybrid:bool=False, s_min:float=1e-3,
							   log:list=None, absorb:float=0.1,
							   crossover:Literal['flat','jump']='flat',
							   rotate:bool=False):
		"""Scaled-frame wave step: free L/2 → element action → free L/2.

		Parameters
		----------
		signal : Signal or seashells._ScaledWavefield
			Incoming scaled wavefield.
		hybrid : bool, optional
			Route the free segments through the frame-switching engine
			(:func:waveoptics.propagate_free_scaled_hybrid), by default False
			(single frame; raises before a crossover).
		s_min : float, optional
			Backstop crossover guard, by default 1e-3.
		log : list, optional
			Hybrid only: interior logged planes are appended here as scaled
			Signals.

		Returns
		-------
		Signal or seashells._ScaledWavefield
			Scaled wavefield at the element exit (same ξ/η grid; updated
			s/R/τ/z and crossover marker).

		Raises
		------
		NotImplementedError
			If the element is off the axis (:attr:`alignment`).

		Related
		-------
		propagate_wave : The mode-dispatching public method.
		"""
		from .waveoptics import (propagate_free_scaled, propagate_free_scaled_hybrid,
								 apply_thin_lens_scaled, apply_phase,
								 axis_components, join_axes)
		from .seashells import (make_scaled_wavefield_signal, read_scaled_wavefield,
								scaled_frame_crossover, phase_space_of)
		if self.alignment is not None:
			raise NotImplementedError(f"{self.name or type(self).__name__} is off the axis (alignment); the scaled "
									  "and hybrid wave paths do not carry an alignment yet - use mode='fixed'.")
		U, dxi, deta, wavelength, s, R, tau, z = read_scaled_wavefield(signal)
		z = z if z is not None else 0.0
		z_cross = scaled_frame_crossover(signal)
		name = getattr(signal, "name", "scaled wavefield")

		def tau_add(t, dt):
			# scalar-or-pair addition (anisotropic frames carry per-axis tau)
			tx, ty = axis_components(t)
			dtx, dty = axis_components(dt)
			return join_axes(tx + dtx, ty + dty)

		def free(U, s, R, tau, z, z_cross, dz):
			if dz == 0:
				return U, s, R, tau, z, z_cross
			if hybrid:
				U, s, R, dt, z, z_cross, logged = propagate_free_scaled_hybrid(
					U, dxi, deta, wavelength, dz, s, R, z, z_cross, s_min=s_min,
					absorb=absorb, crossover=crossover)
				if log is not None:
					for tag, U_l, s_l, R_l, dt_l, z_l, zc_l in logged:
						log.append(make_scaled_wavefield_signal(
							U_l, dxi, deta, wavelength, s_l, R_l, tau_add(tau, dt_l),
							z=z_l, z_cross=zc_l, tag=tag, name=name))
				tau = tau_add(tau, dt)
			else:
				U, s, R, dt = propagate_free_scaled(U, dxi, deta, wavelength, dz, s, R,
													s_min=s_min, absorb=absorb)
				tau = tau_add(tau, dt) ; z += dz
			return U, s, R, tau, z, z_cross

		L = getattr(self, "length", 0)
		segment = self._scaled_segment()
		if segment is not None and L != 0:
			# quadratic-index medium: one exact segment, no screen and no kick
			from .waveoptics import (propagate_quadratic_segment_scaled,
									 propagate_quadratic_segment_hybrid)
			_kind, kappa, larmor = segment
			spin = larmor if rotate else 0.0
			# A medium whose physics is NOT all in its curvature -- a thick lens
			# with aberrations, or any element carrying a supplied screen -- has
			# to apply the remainder somewhere, or it is silently dropped:
			# phase_shift is never reached on this path.
			#
			# It is DISTRIBUTED, not put at one plane. An aberration is a
			# property of the medium, so each slice acts on the local ray
			# height, and the rest of the body then focuses that kick -- which
			# is exactly what the ray side integrates in aberration_kick. Doing
			# it at the centre instead over-states the aberration badly: for
			# basic_column's 10 mm OL1 the ray integral comes out at 0.12x the
			# thin-lens value, so a single mid-body screen would have the wave
			# seeing ~8x more aberration than the rays.
			#
			# The local ray height comes for free: the screen is evaluated at
			# physical coordinates s*dxi, and s shrinks as the body focuses.
			if self._medium_screen(U.shape, dxi, deta, wavelength, s,
								   self.name or type(self).__name__) is not None:
				n_sl = MEDIUM_SLICES
				slab = type(self).__new__(type(self))
				slab.__dict__.update(self.__dict__)
				slab.length = L / (2 * n_sl)
				slab._screen = None					# applied here, not twice
				slab.aberrations = None
				def _step(U, dxi, deta, s, R, tau, z, z_cross):
					"""Advance half a slice through the bare medium."""
					out = slab._propagate_wave_scaled(
						make_scaled_wavefield_signal(U, dxi, deta, wavelength, s, R,
													 tau, z=z, z_cross=z_cross,
													 name=name),
						hybrid=hybrid, rotate=rotate, s_min=s_min, log=log,
						absorb=absorb, crossover=crossover)
					return read_scaled_wavefield(out) + (scaled_frame_crossover(out),)
				for i in range(n_sl):
					(U, dxi, deta, wavelength, s, R, tau, z, z_cross) = _step(
						U, dxi, deta, s, R, tau, z, z_cross)
					screen = self._medium_screen(U.shape, dxi, deta, wavelength, s,
												 self.name or type(self).__name__,
												 fraction=1.0 / n_sl,
												 supplied=(i == n_sl // 2))
					if screen is not None:
						_check_screen_sampling(screen.data,
											   self.name or type(self).__name__, field=U)
						U = apply_phase(U, screen.data, phase_space_of(screen))
					(U, dxi, deta, wavelength, s, R, tau, z, z_cross) = _step(
						U, dxi, deta, s, R, tau, z, z_cross)
				return make_scaled_wavefield_signal(U, dxi, deta, wavelength, s, R,
													tau, z=z, z_cross=z_cross,
													name=name)
			if hybrid:
				# a crossover can fall INSIDE the body; the hybrid traversal
				# switches frames there rather than leaving the free engine to
				# flatten around the element and misplace the plane
				U, s, R, dt, z, z_cross, logged = propagate_quadratic_segment_hybrid(
					U, dxi, deta, wavelength, L, s, R, kappa, z, z_cross,
					s_min=s_min, absorb=absorb, crossover=crossover, rotate=spin)
				if log is not None:
					for tag, U_l, s_l, R_l, dt_l, z_l, zc_l in logged:
						log.append(make_scaled_wavefield_signal(
							U_l, dxi, deta, wavelength, s_l, R_l, tau_add(tau, dt_l),
							z=z_l, z_cross=zc_l, tag=tag, name=name))
			else:
				U, s, R, dt = propagate_quadratic_segment_scaled(
					U, dxi, deta, wavelength, L, s, R, kappa, s_min=s_min,
					absorb=absorb, rotate=spin)
				z += L
			tau = tau_add(tau, dt)
			return make_scaled_wavefield_signal(U, dxi, deta, wavelength, s, R, tau,
												z=z, z_cross=z_cross, name=name)
		U, s, R, tau, z, z_cross = free(U, s, R, tau, z, z_cross, L / 2 if L != 0 else 0)
		power, screen = self.phase_shift((U.shape, dxi, deta), wavelength, scaled=True, s=s)
		if xp.ndim(power) > 0 or power != 0:		# scalar or per-axis (quadrupole) power
			s, R = apply_thin_lens_scaled(s, R, power)
		if screen is not None:
			_check_screen_sampling(screen.data, self.name or type(self).__name__, field=U)
			U = apply_phase(U, screen.data, phase_space_of(screen))
		U, s, R, tau, z, z_cross = free(U, s, R, tau, z, z_cross, L / 2 if L != 0 else 0)
		return make_scaled_wavefield_signal(U, dxi, deta, wavelength, s, R, tau, z=z,
											z_cross=z_cross, name=name)

	def propagate_wave_collins(self, signal):
		r"""Propagate a wavefield through this element in one Collins (linear canonical) step.

		The element's wave action is taken to be its ray map
		(:meth:`affine_matrix`: transfer matrix with Larmor rotation, a
		quadrupole's rotation, a dipole's kick and the alignment), carried by
		the Collins integral of that map in one step; an :class:`Aperture`
		masks instead. This is rayTEM's fifth propagation mode, separate from
		the scaled/hybrid walker; it pays off on runs of elements, where
		:meth:`MicroscopeSection.propagate_wave_collins` contracts them into
		one step each (:mod:`~pySEA.rayTEM.collins`).

		Parameters
		----------
		signal : Signal or seashells wavefield fallback
			Any rayTEM wavefield (fixed, scaled or Collins), converted without
			resampling (:func:`~pySEA.rayTEM.seashells.as_collins_wavefield`).

		Returns
		-------
		Signal or seashells._CollinsWavefield
			The wave after the element, as a Collins wavefield.

		Raises
		------
		NotImplementedError
			If the element carries a supplied phase screen, or is aberrated
			and off axis (use ``mode='hybrid'`` or ``'fixed'`` of
			:meth:`propagate_wave`). An aberrated element is walked: its
			aberration applied at its plane, or distributed through a thick
			body (:meth:`collins.CollinsTransfer._walk`).
		ValueError
			If the input grid cannot sample the step.

		Related
		-------
		collins.CollinsTransfer : The contraction this uses.
		propagate_wave : The fixed and scaled/hybrid wave modes.

		Examples
		--------
		>>> Lens(focal_length=0.01, length=0.0).propagate_wave_collins(wave)  # doctest: +SKIP
		"""
		from .collins import CollinsTransfer
		return CollinsTransfer([self]).apply(signal)

	def propagate(self, *args, kind:Literal["ray","rays","moments","envelope","covariance","wave","wave-scaled","wave_scaled","wave-hybrid","wave_hybrid","wave-collins","wave_collins"]="ray", **kwargs):
		"""Unified propagation dispatcher across the three modes.

		Routes to :meth:propagate_ray, :meth:propagate_moments, or
		:meth:propagate_wave according to kind; all positional and keyword
		arguments are forwarded unchanged to the selected method.

		Parameters
		----------
		*args
			Positional arguments forwarded to the selected propagate_* method.
		kind : {'ray','rays','moments','envelope','covariance','wave'}, optional
			Propagation mode, by default 'ray'. 'moments'/'envelope'/
			'covariance' select beam-envelope propagation.
		**kwargs
			Keyword arguments forwarded to the selected propagate_* method.

		Returns
		-------
		object
			Whatever the selected propagate_* method returns.

		Raises
		------
		ValueError
			If kind is not a recognized propagation mode.

		Examples
		--------
		>>> element.propagate(r0, kind="ray")            # doctest: +SKIP
		>>> element.propagate(mu, Sigma, kind="moments") # doctest: +SKIP
		>>> element.propagate(field, kind="wave")        # doctest: +SKIP
		"""
		method, forced = _propagate_method_name(kind)
		return getattr(self, method)(*args, **{**kwargs, **forced})

class Source(Element):
	"""Source element class. Source element can be put in a MicroscopeSection and then propagating "through" the section will mean the starting rays r0 are generated by the Source (instead of requiring the user pass in starting rays)

		Parameters
		----------
		name : str, optional
			Name of the Source, by default ''
		size : tuple, optional
			size in x and y: rays will be emitted from a square grid of points
		np_xy : tuple, optional
			number of grid points in x and y
		angle : tuple, optional
			maximum angle in x and y: rays will be emitted at multiple angles from each grid point
		na_xy : tuple, optional
			number of angles for emitted rays in x and y
		position : float, optional
			The position of the element along the z-axis, by default 0
		voltage : float, optional
			Accelerating voltage in kilovolts. When provided, it seeds the electron
			wavelength (used by wave-optics/envelope propagation) and populates the
			per-ray E (beam energy, keV) column. When None (default), E
			stays 0 and no wavelength is defined, preserving purely geometric behavior.
		energy_spread : float, optional
			RMS energy spread of the emitted beam in **kilovolts**, matching
			the units of voltage and of the E column, by default 0
			(monoenergetic). This is a primary source specification: it seeds
			the E variance for beam-envelope propagation, which is what
			gives an element with a nonzero
			:attr:`Element.chromatic_aberration` something to act on. A cold
			field emitter is around 3e-4 (0.3 eV); a thermionic source an
			order of magnitude more. It does not change the ray table, whose
			energies stay at voltage — the ray path is the reference
			calculation, and a caller wanting a Monte-Carlo chromatic check
			perturbs the E column itself.
		wave_shape : tuple, optional
			Wave-optics grid (ny, nx), by default (128, 128).
		wave_extent : float, optional
			Wave-optics grid physical size (metres); None (default) derives
			8 * max(size).
		wave_kind : {'plane', 'gaussian', 'point', 'aperture'}, optional
			Which initial wavefunction :meth:wave generates, by default
			'gaussian'. 'aperture' is the flat-intensity hard-aperture
			wave Θ(a−r) and requires aperture_radius.
		aperture_radius : float, optional
			Aperture radius a (metres) for wave_kind='aperture'; must
			fit inside the grid half-extent.
		wave_size : tuple, optional
			Amplitude sigma (x, y) of the coherent Gaussian seed (metres) for
			wave_kind='gaussian'; None (default) uses size. Separating the two
			lets size stand for the source's incoherent extent while the seed
			is the coherent patch whose cone fills the column's aperture.
		wave_frame_curvature : float, optional
			Initial frame curvature R (metres) of the scaled and hybrid seeds;
			None (default) keeps the flat frame (R = inf). A source whose far
			field starts within micrometres (a nanometre waist) needs the frame
			to expand with it from the start, R = its Rayleigh range; the
			frame is bookkeeping, so the physical field is unchanged.

		Attributes
		----------
		voltage : float or None
			Accelerating voltage in kilovolts, or None if unset.
		wavelength : float or None
			Relativistic electron wavelength in metres, or None if voltage is unset.
		"""

	def __init__(self, name:str=None,
			size:tuple=(2e-3,2e-3), # size in x and y (square grid)
			np_xy:tuple=(3,3),		# number of grid points in x and y. (0,0) --> point-source. (1,1) --> single ray at x,y=size
			angle:tuple=(1,1),		# angles in x,y (ranges of xt yt)
			na_xy:tuple=(3,3),		# number of angles. (0,0) --> parallel rays. (1,1) --> ray at xt,yt=angle only
			position:float=None,
			voltage:float=None,
			beam_current:float=1e-9,	# amps emitted into the traced rays
			energy_spread:float=0.0,	# rms energy spread (keV), matching the E column
			wave_shape:tuple=(128,128),	# wave-optics grid (ny, nx)
			wave_extent:float=None,		# wave-optics grid physical size (m); None -> derived from size
			wave_kind:Literal['plane','gaussian','point','aperture']='gaussian',
			aperture_radius:float=None,	# radius (m) for wave_kind='aperture'
			wave_size:tuple=None,		# coherent Gaussian seed sigma (m); None -> size
			wave_frame_curvature:float=None) -> SEASerializable:	# scaled/hybrid seed frame R (m); None -> inf
		super().__init__(name=name, kind='Source')
		self.beam_current = beam_current
		self.energy_spread = energy_spread

		self.size = size
		self.np_xy = np_xy
		self.angle = angle
		self.na_xy = na_xy
		self._position = position
		self.length = 0
		self.strength = 0
		self.calibration = None
		self.voltage = voltage
		# derived: relativistic wavelength (metres); None when voltage is unset
		from .utilities import relativistic_wavelength
		self.wavelength = relativistic_wavelength(voltage) if voltage is not None else None
		# wave-optics initial-wave parameters
		self.wave_shape = wave_shape
		self.wave_extent = wave_extent
		self.wave_kind = wave_kind
		self.aperture_radius = aperture_radius
		self.wave_size = wave_size
		self.wave_frame_curvature = wave_frame_curvature

	# Source term, initialize rays at sweep of angles and positions
	@property
	def beam_current(self) -> float:
		"""Current this source emits, in amps - **stated**, not derived.

		Overrides :attr:Element.beam_current, which is read-only and reports
		what *arrives*. A source is the one place in a column where a current
		originates, so here it is a settable value; everywhere else it is a
		consequence of this one and of whatever the beam has passed through.

		Returns
		-------
		float
			Emission current in amps.

		Raises
		------
		None

		Related
		-------
		Element.beam_current : The derived read on every other element.
		assemblies.Microscope.beam_current : What survives to the exit.

		Notes
		-----
		Stored in the same slot the derived property reads, which costs
		nothing and stays consistent: :meth:assemblies.Microscope.propagate_ray
		seeds the per-ray intensities from this, so the current "arriving" at
		the source is the current it emitted.

		Examples
		--------
		>>> Source(beam_current=2e-9).beam_current
		2e-09
		"""
		return float(self.__dict__["_beam_current"])

	@beam_current.setter
	def beam_current(self, value:float) -> None:
		"""Set the emission current.

		Parameters
		----------
		value : float
			Current in amps.

		Returns
		-------
		None

		Raises
		------
		ValueError
			If the current is negative, which no source emits.
		"""
		value = float(value)
		if value < 0:
			raise ValueError(f"beam_current must be non-negative, got {value} A.")
		self.__dict__["_beam_current"] = value

	def rays(self):
		#print("SOURCE GENERATING RAYS",self.np_xy,self.size,self.na_xy,self.angle)
		xs=xp.zeros(1) ; ys=xp.zeros(1) # central ray only by default if np_xy is zero
		if self.np_xy[0]:
			xs=xp.linspace(-self.size[0],self.size[0],self.np_xy[0])
		if self.np_xy[1]:
			ys=xp.linspace(-self.size[1],self.size[1],self.np_xy[1])
		xts=xp.zeros(1) ; yts=xp.zeros(1) # zero-angle ray only by default if na_xy is zero
		if abs(self.angle[0])>0 and self.na_xy[0]:
			xts=xp.linspace(-self.angle[0],self.angle[0],self.na_xy[0])
		if abs(self.angle[1])>0 and self.na_xy[1]:
			yts=xp.linspace(-self.angle[1],self.angle[1],self.na_xy[1])
		shape=(len(xs),len(ys),len(xts),len(yts))
		array=xp.zeros((len(xs)*len(ys)*len(xts)*len(yts),4))
		array[:,0]=(xs[:,None,None,None]*xp.ones(shape)).flat
		array[:,1]=(ys[None,:,None,None]*xp.ones(shape)).flat
		array[:,2]=(xts[None,None,:,None]*xp.ones(shape)).flat
		array[:,3]=(yts[None,None,None,:]*xp.ones(shape)).flat
		array=fix_ray_dims(array,["x","y","xt","yt"])
		if self.voltage is not None:					# beam energy (keV) rides in the E column when defined
			array[:,columnByName("E")] = self.voltage
		offsets = self.alignment_offsets()
		if offsets is not None:					# a gun off the axis: the beam leaves along the gun's
			array = array + offsets[1]
		return Rays(array,I_per_ray=xp.full(len(array),self.beam_current/len(array)),I_per_plane=self.beam_current)

	# dummy propagation in case someone tries to propagate through since this is technically an element
	def propagate_ray(self, r0:xp.ndarray | Rays, **kwargs) -> xp.ndarray:
		return r0

	def moments(self) -> tuple:
		r"""Seed the initial mean and covariance for beam-envelope propagation.

		The analog of :meth:rays for :meth:propagate_moments. Builds a centered
		mean (mu0 = 0, with the E component set to voltage when defined)
		and a diagonal covariance whose entries are the squared source size (real
		space), angle (angular spread) and energy_spread, i.e. these are
		treated as RMS values. The energy variance is what an element with a
		nonzero chromatic_aberration reads; it is zero for a
		monoenergetic source, which leaves the beam achromatic no matter what
		C_c the optics carry.

		Returns
		-------
		tuple of xp.ndarray
			(mu0, Sigma0) with shapes (len(convention),) and
			(len(convention), len(convention)).

		Related
		-------
		rays : Ray-mode analog that generates the initial ray bundle.
		Element.propagate_moments : Consumes the seeded moments.
		"""
		var = xp.zeros(len(convention))
		var[columnByName("x")]  = self.size[0]**2
		var[columnByName("y")]  = self.size[1]**2
		var[columnByName("xt")] = self.angle[0]**2
		var[columnByName("yt")] = self.angle[1]**2
		var[columnByName("E")]  = self.energy_spread**2
		Sigma0 = xp.diag(var)
		mu0 = xp.zeros(len(convention))
		if self.voltage is not None:
			mu0[columnByName("E")] = self.voltage
		offsets = self.alignment_offsets()
		if offsets is not None:					# the beam leaves along the gun's axis
			mu0 = mu0 + offsets[1]
		return mu0, Sigma0

	def propagate_moments(self, mu:xp.ndarray, Sigma:xp.ndarray, closure=None) -> tuple:
		"""Pass moments through unchanged (the source only originates the beam).

		Mirrors :meth:propagate_ray, which returns r0 untouched. The driver
		seeds (mu, Sigma) from :meth:moments, so the source's own step is a
		no-op.

		Parameters
		----------
		mu : xp.ndarray
			Mean state vector.
		Sigma : xp.ndarray
			Covariance matrix.
		closure : moments.MomentClosure, optional
			Accepted for signature compatibility and unused: this element
			applies no nonlinear map, so it needs no moments beyond the
			second.

		Returns
		-------
		tuple of xp.ndarray
			The inputs (mu, Sigma) unchanged.
		"""
		return mu, Sigma

	def wave(self, mode:Literal['fixed','scaled','hybrid']='fixed'):
		"""Build the initial wavefield for wave-optics propagation.

		The wave-mode analog of :meth:rays and :meth:moments - the source's
		one wavefunction generator. Constructs a 2D scalar field on a calibrated
		grid whose physical extent is wave_extent (or 8 * max(size)
		when unset) sampled at wave_shape points, of the kind given by
		wave_kind: 'plane', 'gaussian' sized by size,
		'point', or 'aperture' (a flat-intensity plane wave clipped at
		aperture_radius, via :meth:_aperture_wave). Requires a defined
		wavelength (set voltage).

		Parameters
		----------
		mode : {'fixed', 'scaled', 'hybrid'}, optional
			Which representation to seed (matching
			:meth:Element.propagate_wave), by default 'fixed' - the
			physical wavefield Signal. 'scaled'/'hybrid' seed the
			scaled state (handoff Eqs 10-11): the initial frame is s = 1,
			R = ∞ (or wave_frame_curvature), τ = 0, so the reduced field is
			the physical one, U₀ = ψ₀, with Δξ = Δx -- less the frame's
			quadratic phase when R is finite.

		Returns
		-------
		Signal or seashells._Wavefield or seashells._ScaledWavefield
			A calibrated wavefield at the source plane in the requested
			representation.

		Raises
		------
		ValueError
			If no wavelength is defined (voltage unset), if the grid extent
			cannot be derived (zero source size and no wave_extent), if
			wave_kind is not recognized, or if wave_kind='aperture'
			with no aperture_radius set (or one that does not fit the grid).
		NotImplementedError
			If the source is off the axis (:attr:`Element.alignment`).

		Related
		-------
		_aperture_wave : The Θ(a−r) builder behind wave_kind='aperture'.
		Element.propagate_wave : Transports this wave through an element.
		seashells.make_wavefield_signal : Wraps the array as a calibrated Signal.
		"""
		from .waveoptics import plane_wave, gaussian_field, point_source
		from .seashells import make_wavefield_signal
		if self.alignment is not None:
			raise NotImplementedError(f"{self.name or 'The source'} is off the axis (alignment); its wave does not "
									  "carry an alignment yet. Trace rays or moments, or put it on the axis.")
		if mode in ('scaled', 'hybrid'):
			from .seashells import make_scaled_wavefield_signal, read_wavefield
			data, dx, dy, wavelength, z = read_wavefield(self.wave(mode='fixed'))
			R0 = getattr(self, "wave_frame_curvature", None)
			R0 = xp.inf if R0 is None else float(R0)
			if not xp.isinf(R0):
				# U = s * psi * exp(-i k r^2 / 2R): the frame's quadratic phase
				# is divided out, so psi itself is unchanged.
				from .waveoptics import transverse_coordinates
				X, Y = transverse_coordinates(data.shape, dx, dy)
				data = data * xp.exp(-1j * (2 * xp.pi / wavelength) * (X**2 + Y**2) / (2 * R0))
			return make_scaled_wavefield_signal(data, dx, dy, wavelength, s=1.0,
												R=R0, tau=0.0, z=z,
												name=(self.name or 'source') + ' scaled wavefield')
		if self.wavelength is None:
			raise ValueError("Source.wave requires a wavelength; construct Source(voltage=<kV>).")
		if self.wave_kind == 'aperture':
			if self.aperture_radius is None:
				raise ValueError("wave_kind='aperture' requires aperture_radius (metres).")
			return self._aperture_wave(self.aperture_radius)
		ny, nx = self.wave_shape
		seed_size = getattr(self, "wave_size", None) or self.size
		extent = self.wave_extent if self.wave_extent is not None else 8 * max(seed_size)
		if extent <= 0:
			raise ValueError("Cannot derive a wavefield grid extent from a zero source size; pass wave_extent (metres).")
		dx = extent / nx ; dy = extent / ny
		if self.wave_kind == 'plane':
			data = plane_wave((ny, nx))
		elif self.wave_kind == 'gaussian':
			data = gaussian_field((ny, nx), dx, dy, seed_size[0], seed_size[1])
		elif self.wave_kind == 'point':
			data = point_source((ny, nx))
		else:
			raise ValueError(f"Unknown wave_kind {self.wave_kind!r}; expected 'plane', 'gaussian', 'point', or 'aperture'.")
		z0 = self._position if self._position is not None else 0.0
		return make_wavefield_signal(data, dx, dy, self.wavelength, z=z0,
									 name=(self.name or 'source') + ' wavefield')

	def _aperture_wave(self, radius:float, antialias:bool=True):
		r"""Build a hard-aperture initial wavefield :math:\psi_0 = \Theta(a - r).

		The handoff's reference initial wave (Eq 9): a unit-amplitude sharp
		disk of radius radius on the source's wave grid
		(wave_shape/wave_extent). By default the grid holds the
		**band-limited projection** of the sharp disk
		(:func:waveoptics.bandlimited_disk): every representable Fresnel
		fringe of the hard edge is preserved exactly, while the above-Nyquist
		edge content - which a point-sampled binary mask folds back and
		propagates as a spurious grid texture - is removed. Requires a defined
		wavelength (set voltage).

		Parameters
		----------
		radius : float
			Aperture radius (metres); must fit inside the grid half-extent.
		antialias : bool, optional
			Use the alias-free band-limited disk, by default True. False
			restores the point-sampled binary mask (comparison/regression use).

		Returns
		-------
		Signal or seashells._Wavefield
			The calibrated hard-aperture wavefield at the source plane.

		Raises
		------
		ValueError
			If no wavelength is defined, or radius does not fit on the grid.

		Related
		-------
		wave : The wave generator that dispatches here for wave_kind='aperture'.
		waveoptics.bandlimited_disk : The alias-free sharp-disk builder.
		"""
		from .waveoptics import plane_wave, aperture_mask, bandlimited_disk
		from .seashells import make_wavefield_signal
		if self.wavelength is None:
			raise ValueError("Source._aperture_wave requires a wavelength; construct Source(voltage=<kV>).")
		ny, nx = self.wave_shape
		extent = self.wave_extent if self.wave_extent is not None else 8 * max(self.size)
		if extent <= 0 or radius >= extent / 2:
			raise ValueError(f"Aperture radius {radius} m does not fit on the grid half-extent {extent/2} m; "
							 "increase wave_extent.")
		dx = extent / nx ; dy = extent / ny
		if antialias:
			data = bandlimited_disk((ny, nx), dx, dy, radius)
		else:
			data = aperture_mask(plane_wave((ny, nx)), dx, dy, radius, antialias=False)
		z0 = self._position if self._position is not None else 0.0
		return make_wavefield_signal(data, dx, dy, self.wavelength, z=z0,
									 name=(self.name or 'source') + ' aperture wavefield')

	def propagate_wave(self, signal, mode:Literal['fixed','scaled','hybrid']='fixed',
					   s_min:float=1e-3, log:list=None, absorb:float=0.1,
				   crossover:Literal['flat','jump']='flat', rotate:bool=False):
		"""Pass the wavefield through unchanged (the source only originates the beam).

		Mirrors :meth:propagate_ray/:meth:propagate_moments: the driver
		seeds the wave from :meth:wave (in the matching representation), so
		the source's own step is a no-op in every mode.

		Parameters
		----------
		signal : Signal or seashells._Wavefield or seashells._ScaledWavefield
			Incoming wavefield.
		mode : {'fixed', 'scaled', 'hybrid'}, optional
			Unused (accepted for driver-signature uniformity).
		s_min : float, optional
			Unused.
		log : list, optional
			Unused.

		Returns
		-------
		Signal or seashells._Wavefield or seashells._ScaledWavefield
			The input signal unchanged.
		"""
		return signal

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		"""A source originates waves; it imprints no phase (not part of this contract).

		Overrides :meth:Element.phase_shift to fail loudly: the source's wave
		role is generating the initial wave (:meth:wave), and its propagation
		step is a passthrough.

		Parameters
		----------
		dimensions : Dimensions or tuple
			Unused.
		wavelength : float
			Unused.
		scaled : bool, optional
			Unused.
		s : float, optional
			Unused.

		Returns
		-------
		None
			Never returns.

		Raises
		------
		NotImplementedError
			Always.
		"""
		raise NotImplementedError("Source originates waves (wave/wave_scaled); "
								  "it has no phase_shift.")


class Gun(Source):
	"""A Source by its microscope name.

	The emitter at the top of a real column is called the gun, and columns are
	described that way ("the gun's crossover", "gun current"), so the class
	exists under that name too. It IS a :class:`Source` — same construction,
	same stated beam_current, same ray/moments/wave seeding — and reports
	kind='Gun' so a reloaded column gets a Gun back.

	Parameters
	----------
	*args, **kwargs
		Exactly :class:`Source`'s.

	Attributes
	----------
	kind : str
		'Gun'.

	Methods
	-------
	All inherited from :class:`Source` unchanged.

	Related
	-------
	Source : The implementation; this class only renames it.

	Examples
	--------
	>>> Gun(voltage=200, beam_current=1e-9).beam_current
	1e-09
	"""

	def __init__(self, *args, **kwargs):
		"""Build a Source and relabel its kind.

		Parameters
		----------
		*args, **kwargs
			Forwarded to :meth:`Source.__init__` unchanged.

		Returns
		-------
		None

		Raises
		------
		None
		"""
		super().__init__(*args, **kwargs)
		self.kind = 'Gun'

class Aperture(Element):
	"""Aperture element class. An aperture MASKS the beam: rays outside the
		radius keep propagating geometrically but carry zero intensity from
		this plane on, so ``sum(I)`` at any downstream plane is the beam
		current that survived. This matches the wave path, which masks the
		field with the same transmission.

		Parameters
		----------
		name : str, optional
			Name of the Aperture, by default ''
		radius : float, optional
			radius of the round aperture
		half_widths : Sequence[float or None], optional
			``(half_width_x, half_width_y)`` in metres: a **rectangular** aperture,
			such as a spectrometer's beam trap (two-sided slit). ``None`` for an
			axis leaves that axis open, so ``(5e-6, None)`` is two blades closing
			in x only; an open axis is kept as ``inf``. Given, it replaces ``radius``; by default None (round).
		calibration : float, optional
			linear scaling factor applied to the radius. e.g. nominally 2mm aperture but fitting tells us it is actually 1.95
		position : float, optional
			The position of the element along the z-axis, by default 0
		transmission : float, optional
			Fraction of the current inside the radius that the aperture passes,
			in ``(0, 1]``, by default 1 (a plain diaphragm). Below 1 it stands
			for current the traced rays do not sample: a gun's anode aperture
			accepts a tiny solid angle of what the tip emits, a share no
			affordable ray fan can resolve by clipping. It scales the ray
			intensity, the wave's transmitted flux, and the current every
			later aperture's smooth per-plane estimate applies to
			(:meth:`transmitted_fraction` itself stays geometric).

		Raises
		------
		ValueError
			If ``transmission`` is not in ``(0, 1]``.

		Examples
		--------
		>>> Aperture(name="GA1", radius=1e-4, transmission=1/3000).transmission  # doctest: +ELLIPSIS
		0.000333...
		>>> Aperture(name="EA2", half_widths=(5e-6, None)).is_rectangular
		True
		"""

	def __init__(self, name:str='', radius:float=0., calibration:float=None, position:float=None,
				 transmission:float=1.0, half_widths=None) -> SEASerializable:
		super().__init__(name=name, kind='Aperture')
		self._position = position
		self.radius = radius
		if half_widths is not None:
			# An open axis is stored as inf, so the widths save as plain floats.
			half_widths = [float("inf") if w is None else float(w) for w in half_widths]
			if len(half_widths) != 2 or all(xp.isinf(w) for w in half_widths) or any(w <= 0 for w in half_widths):
				raise ValueError(f"Aperture {name!r}: half_widths is (x, y), each positive or None, not both None; got {half_widths}.")
		self.half_widths = half_widths
		self.calibration = calibration
		transmission = float(transmission)
		if not 0.0 < transmission <= 1.0:
			raise ValueError(f"Aperture {name!r}: transmission must be in (0, 1], got {transmission}.")
		self.transmission = transmission
		self.shape_factor = xp.pi/4 # pi/4 is a shape factor: square grid of rays to round

	#def transfer_matrix(self) -> xp.ndarray:
	#	r"""Transfer matrix for ray propogation.
	#	"""
	#	#print("WARNING: APERTURE",self.name,"TRANSFER MATRIX CALLED")
	#	#m = xp.eye(6)#[...,None]*xp.ones_like(s)
	#	m = xp.eye(4) # drift tube updates x from xθ and y from yθ
	#	return fix_mat_dims(m,["x","xt","y","yt"])

	# TWP: TWO WAYS TO IMPLEMENT AN APERTURE:
	# 1) set the intensity of any rays "outside" the aperture to zero. this is fine for plotting and we can capture beam current by looking at how many rays are zeroed out. *BUT*, this will be problematic during fitting, as rays which "pop" into and out of view will yield an intensity vs [whatever] function with step edges.
	# def propagate_ray(self, r0:xp.ndarray,
	#				  z:float=None, z0:float=0) -> xp.ndarray:
	#	rf=xp.zeros(r0.shape)+r0
	#	radii=xp.sqrt( r0[:,columnByName("x")]**2 + r0[:,columnByName("y")]**2 )
	#	rf[radii>self.radius,columnByName("I")]=0
	#	return rf
	# 2) aperture can rescale all rays based on the outer ray's position, or the area covered by the rays. we can thus calculate reductions in beam current based on the aperture's reduction in intensity (area cropped out). we're effectively pretending the originating rays were less divergent or something, which is actually sort of what we see IRL; you can't tell the divergence of the beam from the gun because the VOA masks out a bunch of it. This will only work for one aperture in the system though (otherwise second aperture undoes the scaling of the first one? or should we only allow the aperture to scale-down, so if the first aperture scales down, second scales down further (second is smaller), or first scale down, second leaves it alone (second is larger, we'd be able to see our first aperture in the CCD for example). and how do we handle apertures of different shapes??
	# 2026-08-30 ERH: option 1 (masking) is now the implementation. The rescale
	# (option 2) had the one-aperture limitation described above, compressed
	# the survivors' emittance instead of truncating the distribution (finite
	# sources), and relabeled outer rays inward so downstream aberrations
	# acted on coordinates the rays never had. The two coincide only for a
	# laminar (point-source) fan. Masking composes correctly across any
	# number of apertures; the cost is that the transmitted current becomes a
	# SAMPLED estimate, quantized in units of I_total/n_rays.
	# 2026-09-01: *must* have a smooth total-beam-intensity function though. i see transmitted_fraction, but it requires passing rays at the aperture plane, and the aperture element doesn't know its rays. adding a "total intensity"
	# 2026-09-01: while trying to implement ^^^, it became apparent that if MicroscopeSection is handling intensity, then we don't even need to do anything here! editing intensity here was overwritten by MicroscopeSection's intensity code!
	#def propagate_ray(self, r0:xp.ndarray | Rays,
	#				  z:float=None, z0:float=0) -> xp.ndarray:
	#	"""Pass rays through geometrically unchanged; the mask acts on I.

	#	Overrides :meth:`Element.propagate_ray` (the aperture has no ray
	#	matrix). Coordinates are untouched — blocked rays become *ghosts*
	#	that keep propagating with zero intensity (see
	#	:meth:`apply_intensity`), which keeps array shapes stable, keeps the
	#	plotted trajectories honest up to the aperture plane, and lets every
	#	current read stay ``sum(I)``.

	#	Parameters
	#	----------
	#	r0 : xp.ndarray or Rays
	#		Rays arriving at the aperture plane, shape
	#		``(n_rays, len(convention))``.
	#	z : float, optional
	#		Unused (zero-length element), by default ``None``.
	#	z0 : float, optional
	#		Unused, by default 0.

	#	Returns
	#	-------
	#	xp.ndarray or Rays
	#		The rays, geometrically unchanged; a ``Rays`` input comes back
	#		paired with its masked intensity.

	#	Raises
	#	------
	#	None

	#	Related
	#	-------
	#	apply_intensity : Where the mask actually acts.
	#	phase_shift : The wave path's identical transmission mask.
	#	"""
	#	#paired = isinstance(r0,Rays)
	#	return r0.copy()
	#	rays = xp.asarray(r0)
	#	rf = xp.zeros(rays.shape)+rays
	#	return Rays(rays=rf)
	#	#if not paired: # matrix-only
	#	#	return rf
	#	print(r0,r0.shape)
	#	# Rays object
	#	I_pr  = self.apply_intensity(r0.I_per_ray,rays)
	#	I_pp = xp.concatenate((r0.I_per_plane,[self.transmitted_fraction(r0[-1])]))
	#	print("NEW I_pp",I_pp)
	#	return Rays(rays=rf,R=r0.R, I_per_ray=I_pr, I_per_plane = I_pp )
	#		# 	def __init__(self, rays:xp.ndarray, R:float, I_per_ray:float,reference_frame:str="stationary",I_at_planes:float=1):
	#	return rf

	@property
	def is_rectangular(self) -> bool:
		"""Whether this aperture is rectangular (:attr:`half_widths` given) rather than round.

		Returns
		-------
		bool
		"""
		return getattr(self, "half_widths", None) is not None

	def open_extent(self, axis:int) -> float:
		"""How far from the axis a ray may be along ``axis`` (0 x, 1 y) and pass.

		A round aperture's is its radius on both axes; a rectangular one's is
		that axis's half width, infinite for an open axis.

		Parameters
		----------
		axis : int
			0 for x, 1 for y.

		Returns
		-------
		float
			Metres; ``inf`` for an open axis.

		Raises
		------
		None
		"""
		if not self.is_rectangular:
			return float(self.radius)
		return float(self.half_widths[axis])

	def passes(self, x:xp.ndarray, y:xp.ndarray) -> xp.ndarray:
		"""Which points ``(x, y)`` at the aperture plane are inside the opening.

		Parameters
		----------
		x, y : xp.ndarray
			Lab-frame positions (metres).

		Returns
		-------
		xp.ndarray
			Boolean, broadcast of ``x`` and ``y``.

		Raises
		------
		None
		"""
		if not self.is_rectangular:
			return x**2 + y**2 <= self.radius**2
		return (xp.abs(x) <= self.open_extent(0)) & (xp.abs(y) <= self.open_extent(1))

	def apply_intensity(self, I:xp.ndarray, r0:xp.ndarray) -> xp.ndarray:
		"""Zero the intensity of rays outside the aperture radius (the MASK).

		Extends :meth:`Element.apply_intensity`. A ray at lab-frame radius
		``sqrt(x² + y²) > radius`` at the aperture plane is blocked: its
		intensity becomes exactly 0 and stays 0 downstream (nothing ever
		re-raises a dead ray). Rays inside pass **unattenuated** — a real
		diaphragm does not dim the survivors. The transmitted current is
		therefore the sampled sum over surviving rays, quantized in units of
		``I_total/n_rays``; refine the source's ``np_xy``/``na_xy`` when the
		quantization matters. A :attr:`transmission` below 1 then scales
		every survivor by the same factor: the share of the current the
		traced rays do not sample.

		Parameters
		----------
		I : xp.ndarray
			Per-ray intensity entering the aperture, shape ``(n_rays,)``.
		r0 : xp.ndarray
			Rays at the aperture plane (geometric coordinates), used for the
			in/out test.

		Returns
		-------
		xp.ndarray
			Masked per-ray intensity, shape ``(n_rays,)``.

		Raises
		------
		None

		Related
		-------
		propagate_ray : Leaves the geometry untouched.
		assemblies.MicroscopeSection.propagate_ray : Calls this with the
			rays *arriving* at the element, i.e. at the aperture plane.
		"""
		x = r0[:,columnByName("x")]
		y = r0[:,columnByName("y")]
		return I * self.passes(x, y) * getattr(self, "transmission", 1.0)

	def transmitted_fraction(self, r0:xp.ndarray) -> float:
		"""Smooth continuum estimate of the fraction of current this passes.

		The per-axis area-ratio model the ray path itself used before it
		became a mask: ``scale_x * scale_y`` with
		``scale = min(1, radius/max)`` per axis. It exists for **fitting**:
		the masked current (``sum(I)`` after :meth:`apply_intensity`) is a
		staircase in any upstream parameter — quantized by the ray count —
		which starves gradient-based fits; this estimate is smooth in lens
		strengths and aperture radius, which is what a fit needs. It is an
		estimate, exact only for a beam filling its bounding box; the mask
		remains the propagation truth.

		Parameters
		----------
		r0 : xp.ndarray
			Rays at the aperture plane (geometric coordinates), shape
			``(n_rays, len(convention))``.

		Returns
		-------
		float
			Estimated transmitted fraction, in ``(0, 1]``.

		Raises
		------
		None

		Related
		-------
		apply_intensity : The mask actually applied during propagation.
		generalized_CL_PL_fitting.fit_VOA : The fitting consumer.
		"""
		offsets = self.alignment_offsets()
		if offsets is not None:					# about the aperture's own centre
			r0 = xp.asarray(r0) - offsets[0]
		xmax = xp.amax(xp.abs(r0[:,columnByName("x")]))
		ymax = xp.amax(xp.abs(r0[:,columnByName("y")]))
		hx, hy = self.open_extent(0), self.open_extent(1)
		scale_x = 1.0 if xmax < hx else hx / xmax
		scale_y = 1.0 if ymax < hy else hy / ymax
		# pi/4 turns a square grid of rays round; a rectangle needs no such factor.
		return float(scale_x * scale_y) * (1.0 if self.is_rectangular else self.shape_factor)

	def propagate_moments(self, mu:xp.ndarray, Sigma:xp.ndarray, closure=None) -> tuple:
		"""Pass moments through unchanged (aperture is treated as non-truncating here).

		Overrides :meth:Element.propagate_moments. An aperture has no ray-transfer
		matrix, and a hard circular truncation is non-linear - it would break the
		Gaussian-moment propagation and cannot be expressed as M Sigma Mᵀ. In
		envelope mode the aperture therefore leaves the mean and covariance untouched
		(intensity attenuation is captured only in ray mode, via
		:meth:apply_intensity). This is a documented approximation.

		Parameters
		----------
		mu : xp.ndarray
			Mean state vector.
		Sigma : xp.ndarray
			Covariance matrix.
		closure : moments.MomentClosure, optional
			Accepted for signature compatibility and unused: this element
			applies no nonlinear map, so it needs no moments beyond the
			second.

		Returns
		-------
		tuple of xp.ndarray
			The inputs (mu, Sigma) unchanged.
		"""
		return mu, Sigma

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""The aperture's screen: a real transmission carried as a complex one.

		Overrides :meth:Element.phase_shift. An aperture used to apply itself
		through its own :meth:propagate_wave override, because a screen was
		unit-modulus by construction and no real χ makes ``|exp(iχ)|``
		anything but 1. A screen may now be **complex**, so an aperture is
		simply a screen whose modulus is its transmission and whose phase is
		zero - the same mechanism a phase plate uses, differing only in whether
		arg(T) is nonzero.

		On the scaled path the transmission is built at **physical**
		coordinates (s_x·ξ, s_y·η), so a circular aperture is correctly an
		**ellipse** in scaled coordinates whenever the frame is anisotropic
		(s_x ≠ s_y, i.e. any quadrupole upstream), and identical to masking
		at ``radius/|s|`` when the axes agree. Sign-safe past a crossover, since
		the pitches are squared.

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:Element.phase_shift).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			Select the representation, by default False.
		s : float or Sequence[float], optional
			Current transverse scale factor, used only when scaled=True,
			by default 1.

		Returns
		-------
		list or tuple
			scaled=False: the phase program, a single complex screen (an
			aperture has zero length, so there are no free segments).
			scaled=True: (0.0, screen) - an aperture absorbs no
			curvature.

		Raises
		------
		ValueError
			If a screen supplied via :attr:screen does not match the grid.

		Related
		-------
		waveoptics.aperture_transmission : Builds the transmission.
		waveoptics.apply_phase : The real/complex screen convention.
		apply_intensity : The **ray**-path counterpart, deliberately separate.

		Notes
		-----
		The ray path is untouched by this: per-ray attenuation stays in
		:meth:apply_intensity, which is a different quantity computed from
		demagnification factors rather than from a grid. Only the wave
		behaviour moved.

		Examples
		--------
		>>> Aperture(radius=2e-5).phase_shift(((64, 64), 1e-6, 1e-6), 2.5e-12)  # doctest: +SKIP
		"""
		from .waveoptics import aperture_transmission, axis_components
		from .seashells import grid_of
		ny, nx, dy, dx = grid_of(dimensions)
		px, py = (dx, dy)
		if scaled:
			s_x, s_y = axis_components(s)
			px, py = s_x * dx, s_y * dy
		if self.is_rectangular:
			from .waveoptics import slit_transmission
			T = slit_transmission((ny, nx), px, py, self.half_widths).astype(complex)
		else:
			T = aperture_transmission((ny, nx), px, py, self.radius).astype(complex)
		# A transmission below 1 scales the passed flux, so the amplitude by its root.
		T = T * float(getattr(self, "transmission", 1.0)) ** 0.5
		if scaled:
			return 0.0, self._scaled_screen(T, (ny, nx), dx, dy, s,
											self.name or "aperture")
		return self._phase_program(dimensions, wavelength, T,
								   self.name or "aperture")

class Drift(Element):
	"""Drift element class for free-space propagation.

		Parameters
		----------
		name : str, optional
			Name of Drift segment, useful for creating named planes which do not affect beam propagation (e.g., a "sample plane")
		length : float, optional
			length for free-space propagation
		calibration : float, optional
			linear scaling applied to length. e.g. nominally we believe the next lens is at 10 mm, but maybe fitting says 9.9
		position : float, optional
			The position of the element along the z-axis, by default None

		References
		----------
		https://en.wikipedia.org/wiki/Ray_transfer_matrix_analysis#Free_space_example
		"""

	def __init__(self, name:str='', length:float=0., calibration:float=None, position:float=None) -> SEASerializable:

		super().__init__(name=name,kind='Drift')
		self._position = position
		self.length = length
		self.calibration = calibration

	def transfer_matrix(self) -> xp.ndarray:

		m = xp.eye(4) # drift tube updates x from xθ and y from yθ

		s = self.length

		if self.calibration is not None:
			s *= self.calibration

		if s != 0:
			m[0,1] = s
			m[2,3] = s
		elif self.length == 0:
			pass

		return fix_mat_dims(m,["x","xt","y","yt"])

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""Free-space phase: the reciprocal-space Fresnel kernel over length.

		Extends :meth:Element.phase_shift. A drift imprints no real-space
		screen - its entire action is the paraxial propagator phase
		:math:`-\pi\lambda\,\Delta z\,(f_\xi^2 + f_\eta^2)` applied in the FFT
		domain (handoff Eq 33).

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:Element.phase_shift).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			See :meth:Element.phase_shift, by default False.
		s : float, optional
			Unused for a drift, by default 1.

		Returns
		-------
		list or tuple
			scaled=False: [kernel(length)] (empty for zero length).
			scaled=True: (0.0, None) - a drift absorbs nothing into R and
			applies nothing to U; its free-segment updates (Δτ, s, R) are handled
			by the scaled driver from self.length.
		"""
		if scaled:
			from .seashells import grid_of
			ny, nx, dy, dx = grid_of(dimensions)
			return 0.0, self._scaled_screen(None, (ny, nx), dx, dy, s, self.name or "drift")
		return self._phase_program(dimensions, wavelength, None, "drift")

class AberrationScreen(Element):
	r"""A zero-thickness pure aberration plate.

	Carries an aberration function and *nothing else*: identity transfer
	matrix, no focusing power of its own, zero length. It exists for
	aberrations that belong to no single lens — a whole section's measured
	aberrations (see :attr:`assemblies.MicroscopeSection.aberrations`, which
	synthesizes one of these at its exit), or a stand-alone corrector /
	phase-plate model.

	Because the plate has no focal power, the Krivanek coefficients need an
	externally supplied ``pupil_power`` to convert positions at the plate
	into the pupil angles the :math:`C_{n,m}` are defined against
	(:math:`\alpha = P\,r`). With ``pupil_power = 0`` the plate is
	transparent.

	Parameters
	----------
	name : str, optional
		Element name, by default ``''``.
	position : float, optional
		Position along z within the section, by default ``None`` (stacked).
	aberrations : Aberrations or dict, optional
		The aberration function, Krivanek ``C_{n,m}`` notation, by default
		``None`` (transparent).
	pupil_power : float, optional
		Focal power ``1/f`` (1/metres) of the optic this plate's pupil
		belongs to, by default 0. Sets the position-to-angle scale only —
		it adds **no** focusing.

	Attributes
	----------
	aberrations : Aberrations or None
		The stored aberration function.
	pupil_power : float
		The pupil scale (see above).

	Methods
	-------
	aberration_kick(r0)
		The ray path's kick, thin and impulsive (exact).
	phase_shift(dimensions, wavelength, scaled, s)
		The wave path's screen; quadratic terms become frame powers on the
		scaled path.

	Raises
	------
	None

	Related
	-------
	Element.aberration_kick : The generic thick/thin machinery this bypasses.
	Lens.aberration_powers : The same quadratic/residual split, on a lens.
	assemblies.MicroscopeSection.aberrations : The section-level consumer.

	Notes
	-----
	Deliberately **not** implemented by giving the plate a fake
	``focal_power``: everything that reads ``focal_power`` treats it as real
	focusing (transfer blocks, conjugate planes), and a plate must never
	focus.
	"""

	def __init__(self, name:str='', position:float=None,
				 aberrations=None, pupil_power:float=0.0) -> SEASerializable:
		"""Build the plate.

		Parameters
		----------
		name : str, optional
			Element name, by default ``''``.
		position : float, optional
			Position along z, by default ``None``.
		aberrations : Aberrations or dict, optional
			Aberration function, by default ``None``.
		pupil_power : float, optional
			Pupil scale ``1/f`` (1/metres), by default 0.

		Raises
		------
		TypeError
			If ``aberrations`` is neither an ``Aberrations``, a mapping, nor
			``None`` (from :func:`_as_aberrations`).
		"""
		super().__init__(name=name, kind='AberrationScreen', aberrations=aberrations)
		self._position = position
		self.pupil_power = float(pupil_power)

	def aberration_kick(self, r0:xp.ndarray):
		r"""The plate's ray kick: one impulsive thin kick, exact.

		Overrides :meth:`Element.aberration_kick`, which keys the pupil scale
		off ``focal_power`` — a plate has none, so the scale comes from
		:attr:`pupil_power` instead. Zero length means no thick-body
		integral: the eikonal kick :math:`\Delta\theta = k^{-1}\nabla\chi`
		acts at the plane, position offsets are zero.

		Parameters
		----------
		r0 : xp.ndarray
			Rays entering the plate, shape ``(n_rays, len(convention))``.

		Returns
		-------
		tuple of xp.ndarray or None
			``(dx, dy, dxt, dyt)`` with zero position offsets, or ``None``
			when transparent (no aberrations or zero pupil power).

		Raises
		------
		None

		Related
		-------
		aberrations.Aberrations.deflection_at : The physics.
		"""
		ab = self.aberrations
		P = self.pupil_power
		if not ab or P == 0:
			return None
		x = r0[:, columnByName("x")]
		y = r0[:, columnByName("y")]
		dxt, dyt = ab.deflection_at(x, y, P)
		z = xp.zeros_like(x)
		return z, z.copy(), dxt, dyt

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""The plate's wave screen: :math:`\exp(i\chi)` and nothing else.

		Extends :meth:`Element.phase_shift`. On the fixed path the whole
		aberration function is one real screen. On the scaled path the
		quadratic terms (``C10``, aligned ``C12``) are absorbed into the
		frame's curvature as per-axis powers — exactly as
		:meth:`Lens.aberration_powers` does, but around a base power of
		zero — and only the genuinely non-quadratic residual is sampled.

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:`Element.phase_shift`).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			See :meth:`Element.phase_shift`, by default False.
		s : float, optional
			Frame scale for ``scaled=True``: the screen is evaluated at
			physical coordinates ``x = s·ξ``, by default 1.

		Returns
		-------
		list or tuple
			``scaled=False``: ``[screen(χ)]`` (empty when transparent).
			``scaled=True``: ``(powers, screen)`` with ``powers`` the
			absorbed quadratic terms (scalar, or an ``(x, y)`` pair when an
			aligned ``C12`` splits the axes) and ``screen`` the residual.

		Raises
		------
		None

		Related
		-------
		aberrations.Aberrations.phase : Builds χ.
		aberration_kick : The ray-side gradient of the same χ.
		"""
		from .waveoptics import axis_components
		from .seashells import grid_of
		ab = self.aberrations
		P = self.pupil_power
		ny, nx, dy, dx = grid_of(dimensions)
		if scaled:
			if not ab or P == 0:
				return 0.0, self._scaled_screen(None, (ny, nx), dx, dy, s,
												self.name or "aberration screen")
			P_x, P_y, residual = _split_quadratic_aberrations(ab, P)
			powers = float(P_x) if P_x == P_y else (float(P_x), float(P_y))
			chi = None
			if residual:
				s_x, s_y = axis_components(s)
				chi = residual.phase((ny, nx), s_x * dx, s_y * dy, wavelength, P)
			return powers, self._scaled_screen(chi, (ny, nx), dx, dy, s,
											   self.name or "aberration screen")
		chi = ab.phase((ny, nx), dx, dy, wavelength, P) if (ab and P != 0) else None
		return self._phase_program(dimensions, wavelength, chi,
								   self.name or "aberration screen")


class Quadrapole(Element):
	def __init__(self, name:str='',
				 position:float=None, length:float=0.,
				 strength:float=0, calibration:float=None,
				 rotation:float=0.0) -> SEASerializable:

		"""Quadripole.

		Parameters
		----------
		name : str, optional
			Name given to the lens, by default ''
		position : float, optional
			The position of the element along the z-axis, by default 0
		length : int, optional
			Length of the element, by default 0
		strength : float, optional
			Defined as the field strength (related to inverse focal length,
			see equations in brown1983), by default 0
		calibration : float, optional
			Currnet calibration of the lens in units of ???/A, by default None
		rotation : float, optional
			Roll of the focusing axis about z, in **radians** from lab +x
			toward +y, by default 0. A rotated quadrupole couples the
			transverse planes: ``rotation=pi/4`` is the classic 45°
			stigmator (the literature's "skew quadrupole"), whose thin kick
			is ``Δθ_x = -P·y``, ``Δθ_y = -P·x``. The ray path supports any
			rotation (the 4×4 matrix is conjugated by the roll);
			per-lab-axis machinery (``transfer_block``, the scaled-wave
			curvature) raises for a rotated quadrupole, because a coupled
			plane has no independent per-axis description.
		label : bool, optional
			If the element should be labeled when plotted, by default False
		print_fancy : bool, optional
			If a fancy table should be used when printed, by default True
		"""

		if length == 0: kind = 'Thin quad'
		else:		   kind = 'Quad'

		super().__init__(name=name,kind=kind)
		self._position = position
		self.length = length
		self.strength = strength
		self.calibration = calibration
		self.rotation = rotation

	@property
	def calibrated_strength(self) -> float:
		"""Return the calibration-scaled quadrupole strength K.

		Applies the same calibration mapping used by :meth:transfer_matrix
		(linear scale for numeric calibration; K**p · c for a (c, p)
		tuple), so the ray and wave representations always see the same
		effective strength.

		Returns
		-------
		float
			Effective strength K after calibration.

		Related
		-------
		transfer_matrix, phase_shift
		"""
		K=self.strength
		if self.calibration is not None:
			if isinstance(self.calibration,(int,float)):
				c = self.calibration
				K *= c
			else:
				c,p = self.calibration
				K = K**p * c
		return K

	def _axis_focuses(self, axis:Literal['x','y']='x') -> bool:
		r"""Whether this quadrupole focuses the given transverse axis.

		The single place the sign convention lives: **K > 0 focuses x and
		defocuses y**, and reversing the sign of K swaps them. Every other
		quadrupole method asks this rather than re-deriving it, so the thin and
		thick branches cannot disagree about which axis converges - they did
		before, because the thin branch swapped its blocks for K > 0 and the
		thick branch never did.

		Parameters
		----------
		axis : {'x', 'y'}, optional
			Transverse axis, by default 'x'.

		Returns
		-------
		bool
			True if the axis converges, False if it diverges. Meaningless at
			zero strength (returns True; callers short-circuit on K == 0).

		Raises
		------
		ValueError
			If axis is not 'x' or 'y'.

		Related
		-------
		_body_block : Chooses the trig or hyperbolic law from this.
		focal_powers : Signs its powers from this.
		"""
		if axis not in ('x', 'y'):
			raise ValueError(f"axis must be 'x' or 'y', got {axis!r}.")
		return (self.calibrated_strength > 0) == (axis == 'x')

	def _body_block(self, dz:float, axis:Literal['x','y']='x') -> xp.ndarray:
		r"""The exact 2x2 body block over dz, for one transverse axis.

		The single source of truth for thick-quadrupole ray optics:
		:meth:transfer_matrix, :meth:transfer_block and
		:meth:focal_powers all read it, so they cannot drift apart. A
		quadrupole body is a medium of constant strength, so with
		:math:k = |K| the motion is harmonic on the focusing axis and
		**hyperbolic** on the defocusing one (:math:u'' \mp k^2 u = 0):

		.. math::

			\mathrm{focusing:}\quad
			\begin{pmatrix} \cos k\,dz & \sin(k\,dz)/k \\
			-k\sin k\,dz & \cos k\,dz \end{pmatrix}
			\qquad
			\mathrm{defocusing:}\quad
			\begin{pmatrix} \cosh k\,dz & \sinh(k\,dz)/k \\
			+k\sinh k\,dz & \cosh k\,dz \end{pmatrix}

		Both have **unit determinant** (:math:\cos^2+\sin^2 and
		:math:\cosh^2-\sinh^2), so phase-space area is conserved as Liouville
		requires, and both compose (M(dz/2)² = M(dz)) as a homogeneous
		medium must.

		Parameters
		----------
		dz : float
			Distance into the body (metres). May be partial, so a plane inside
			the body is found exactly rather than interpolated across it.
		axis : {'x', 'y'}, optional
			Transverse axis, by default 'x'.

		Returns
		-------
		xp.ndarray
			The 2x2 block.

		Raises
		------
		ValueError
			If axis is not 'x' or 'y'.

		Related
		-------
		_axis_focuses : Picks the trig or hyperbolic law.
		transfer_matrix, transfer_block, focal_powers : The three consumers.

		Notes
		-----
		k = |K| deliberately: the off-diagonal B term is drift-like and
		must stay positive for a forward step. The previous code wrote S/K
		with a *signed* K, which inverted it for K < 0.
		"""
		k = abs(self.calibrated_strength)
		if k == 0 or dz == 0:
			return xp.asarray([[1.0, float(dz)], [0.0, 1.0]])
		kz = k * abs(float(dz))
		if self._axis_focuses(axis):
			c, sn = xp.cos(kz), xp.sin(kz)
			return xp.asarray([[c, sn / k], [-k * sn, c]])
		c, sn = xp.cosh(kz), xp.sinh(kz)
		return xp.asarray([[c, sn / k], [k * sn, c]])

	def transfer_block(self, dz:float=None, axis:Literal['x','y']='x') -> xp.ndarray:
		r"""Rotating-frame 2x2 block of a quadrupole, exact at any partial length.

		Overrides :meth:Element.transfer_block. A thick quadrupole body is a
		medium of constant strength, so its block is exact at any depth: harmonic
		on the focusing axis, hyperbolic on the defocusing one (see
		:meth:_body_block, which this and :meth:transfer_matrix share).
		A thin quadrupole (length == 0) defers to the base class, where the
		impulsive kick :meth:focal_powers is exact.

		Parameters
		----------
		dz : float, optional
			Distance into the quadrupole (metres); None uses length.
		axis : {'x', 'y'}, optional
			Transverse axis, by default 'x'. The two axes differ in the sign
			of the focusing term - that is what makes it a quadrupole.

		Returns
		-------
		xp.ndarray
			The 2x2 block.

		Related
		-------
		transfer_matrix : The full 6x6 matrix this mirrors.
		focal_powers : The thin-element powers.

		Raises
		------
		NotImplementedError
			If ``rotation != 0``: a rotated quadrupole couples x and y, so no
			independent per-axis block exists.

		Notes
		-----
		Delegates to :meth:_body_block, the same helper :meth:transfer_matrix
		uses, so plane finding and ray tracing cannot disagree.
		"""
		if getattr(self, 'rotation', 0.0):
			raise NotImplementedError(
				f"Quadrapole {self.name or ''!r} has rotation={self.rotation}, which couples x and y: "
				"no independent per-axis 2x2 block exists. Locate planes with rotation "
				"temporarily set to 0, or work in the element's principal frame.")
		L = self.length or 0.0
		step = L if dz is None else float(dz)
		if L <= 0 or self.calibrated_strength == 0:
			return super().transfer_block(dz=step, axis=axis)
		return self._body_block(step, axis)

	def _scaled_segment(self):
		r"""A thick quadrupole is a segment too - with opposite curvature per axis.

		Overrides :meth:Element._scaled_segment. The quadrupole body is a
		medium of constant strength that **focuses one transverse axis and
		defocuses the other**, so its signed curvature is (+K², −K²) in the
		order set by :meth:_axis_focuses (K > 0 focuses x). The scaled
		frame follows each axis exactly - harmonic on one, hyperbolic on the
		other - so a thick quadrupole costs the sampled field nothing, exactly
		as a thick round lens does.

		With length == 0 there is no body to traverse and the thin route is
		used instead: :meth:phase_shift absorbs the per-axis powers into
		(R_x, R_y).

		Returns
		-------
		tuple or None
			('quadratic', (kappa_x, kappa_y), 0.0) when this quadrupole has
			a finite length and nonzero strength, else None. The Larmor
			angle is **zero**: a quadrupole has no axial field, so unlike a round
			lens it does not rotate the beam.

		Related
		-------
		Lens._scaled_segment : The isotropic case.
		_axis_focuses : Sets which axis gets the positive curvature.
		phase_shift : Supplies the thin-quadrupole curvature kick.
		"""
		K = self.calibrated_strength
		if self.length > 0 and K != 0:
			if self.rotation:
				raise NotImplementedError(
					f"Quadrapole {self.name or ''!r} has rotation={self.rotation}: the scaled frame's "
					"per-axis curvature (R_x, R_y) cannot represent a coupled saddle. "
					"Use mode='fixed' near this element, or rotation=0.")
			kappa = float(K**2)
			pair = (kappa, -kappa) if self._axis_focuses('x') else (-kappa, kappa)
			return ('quadratic', pair, 0.0)
		return None

	@property
	def focal_powers(self) -> tuple:
		r"""Return the astigmatic focusing powers (1/f_x, 1/f_y).

		The quadrupole is the spatially asymmetric round lens: one transverse
		axis focuses while the other diverges, so the two powers have opposite
		sign. Signs come from :meth:_axis_focuses (K > 0 focuses x), and
		the magnitudes from the -1/f = C' entry of :meth:_body_block, so
		these powers always agree with the ray matrix.

		Thin (length == 0): the impulsive kick ±K². Thick: +k·sin(kL)
		on the focusing axis and −k·sinh(kL) on the defocusing one, with
		``k = |K|``. The hyperbolic magnitude grows without bound in kL,
		which is correct - a long defocusing quadrupole throws rays out
		exponentially, and the old sin on both axes hid that.

		Returns
		-------
		tuple of float
			(power_x, power_y) in 1/metres; (0, 0) at zero strength.
			These are powers along the quadrupole's **principal axes** — for a
			rotated quadrupole (rotation != 0) they are the element-frame
			values, not lab-frame ones (no independent lab-frame pair exists
			once the planes couple).

		Related
		-------
		_body_block : The matrix these mirror.
		phase_shift : Uses these powers for the saddle phase screen.
		"""
		k = abs(self.calibrated_strength)
		if k == 0:
			return 0.0, 0.0
		if self.length == 0:
			powers = (k**2, -(k**2))
		else:
			kL = k * abs(self.length)
			powers = (float(k * xp.sin(kL)), float(-k * xp.sinh(kL)))
		focus, defocus = powers
		return (focus, defocus) if self._axis_focuses('x') else (defocus, focus)

	def transfer_matrix(self) -> xp.ndarray:
		r"""Transfer matrix for ray propagation through the quadrupole.

		A quadrupole focuses one transverse axis and defocuses the other. The
		homogeneous equation of motion :math:`u'' \pm k^2 u = 0` (``k = |K|``)
		is therefore **harmonic** on the focusing axis and **hyperbolic** on the
		defocusing one, and both solutions have unit determinant, as Liouville
		requires. The per-axis blocks come from :meth:_body_block; a thin
		quadrupole (length == 0) is the impulsive limit, a pure kick of
		∓K² from :meth:focal_powers.

		**Convention: K > 0 focuses x and defocuses y**, and reversing the
		sign of K swaps the two axes. This holds identically in the thin and
		thick branches - it did not before, because the thin branch swapped its
		blocks for K > 0 while the thick branch never did, so giving a
		quadrupole a length changed which axis converged.

		Returns
		-------
		xp.ndarray
			The len(convention) × len(convention) transfer matrix.

		Related
		-------
		_body_block : The per-axis body law, shared with :meth:transfer_block.
		_axis_focuses : The sign convention.
		focal_powers : The thin-equivalent powers, signed the same way.

		Notes
		-----
		Brown 1983 [1]_, p. 46. The defocusing axis previously reused cos/sin,
		giving det = cos(2|KL|) - 0.75 over a 30 mm body, so a quarter of
		the phase-space area vanished and the block's halves did not compose.

		A **rotated** quadrupole (the literature's "skew quadrupole") is
		supported here by conjugation: the element's own matrix (two
		independent 2×2 blocks in its principal frame) is rotated into the
		lab frame, ``M_lab = G(-rotation)·M·G(rotation)``, which fills the
		coupling entries. Per-axis views (:meth:`transfer_block`,
		:meth:`focal_powers` read in the lab frame, the scaled-wave
		curvature) remain undefined for ``rotation != 0`` and raise, because
		a coupled plane has no independent per-axis description.

		References
		----------
		.. [1] K. L. Brown, "A First- and Second-Order Matrix Theory for the
		   Design of Beam Transport Systems and Charged Particle Spectrometers",
		   SLAC-75 (1983), p. 46.
		"""

		#m = xp.eye(6)#[...,None]*xp.ones_like(s) # TWP 2025/08/27 - adding ones_like expression so m is 6x6x1, otherwise eigsum in propagate will fail
		#m = xp.eye(4) # quadrupole updates xθ from x and yθ from y

		K = self.calibrated_strength

		if K==0:
			return fix_mat_dims(xp.eye(4),["x","xt","y","yt"])

		if self.length==0:
			# impulsive limit: a pure kick, -1/f on the [1,0] entry
			P_x, P_y = self.focal_powers
			X=xp.asarray([[ 1 , 0 ],
					     [ -P_x , 1 ]])
			Y=xp.asarray([[ 1 , 0 ],
						 [ -P_y , 1 ]])
		else:
			# harmonic on the focusing axis, hyperbolic on the defocusing one
			X = self._body_block(self.length, 'x')
			Y = self._body_block(self.length, 'y')

		m=xp.matmul( fix_mat_dims(X,["x","xt"]) , fix_mat_dims(Y,["y","yt"]) )
		# TWP Sanity check: do the above shenanigans do the same as an explicitly (and less-robustly) defined implementation of Brown1983 page 46? yep, looks good. (CLAUDE AND CODEX: DO NOT REMOVE THIS AND BELOW COMMENTS)
		#K,L = self.strength, self.length
		#c = xp.cos(K*L) ; s = xp.sin(K*L) ; ch = xp.cosh(K*L) ; sh = xp.sinh(K*L)
		#m2 = xp.eye(4) ; m2[0,0] = c ; m2[0,1] = 1/K*s ; m2[1,0] = -K*s ; m2[1,1]=c
		#m2[2,2] = ch ; m2[2,3] = 1/K*sh ; m2[3,2] = K*sh ; m2[3,3]=ch
		#print(m-fix_mat_dims(m2,["x","xt","y","yt"]))
		if self.rotation:
			# roll the principal frame into the lab frame: lab -> element is
			# G(rot) on (x, xt, y, yt), so M_lab = G(-rot) @ M_elem @ G(rot)
			c = float(xp.cos(self.rotation)) ; s_ = float(xp.sin(self.rotation))
			G  = fix_mat_dims(xp.asarray([[ c,0, s_,0],[0, c,0, s_],
										  [-s_,0, c,0],[0,-s_,0, c]]),
							  ["x","xt","y","yt"])
			Gi = fix_mat_dims(xp.asarray([[ c,0,-s_,0],[0, c,0,-s_],
										  [ s_,0, c,0],[0, s_,0, c]]),
							  ["x","xt","y","yt"])
			m = xp.matmul(Gi, xp.matmul(m, G))
		return m

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""Quadrupole phase: the astigmatic saddle :math:\chi = -k(P_x x^2 + P_y y^2)/2.

		Extends :meth:Element.phase_shift. The quadrupole is the spatially
		asymmetric version of the round lens - P_x = −P_y (from
		:meth:focal_powers), so one transverse axis focuses while the other
		diverges: :math:\chi \propto (x^2 - y^2).

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:Element.phase_shift).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			See :meth:Element.phase_shift, by default False.
		s : float, optional
			Transverse scale for scaled=True: the screen is evaluated at
			physical coordinates x = s·ξ, by default 1.

		Returns
		-------
		list or tuple
			scaled=False: [kernel(L/2), screen(χ), kernel(L/2)].
			scaled=True: ((P_x, P_y), None) - the per-axis powers are
			absorbed into the anisotropic curvature state (R_x, R_y)
			exactly like a round lens absorbs one power into one curvature
			(1/R_a⁺ = 1/R_a⁻ − P_a per axis), so the saddle never touches
			the sampled field U and arbitrarily strong quadrupoles carry no
			sampling limit. (0.0, None) at zero strength.

		Raises
		------
		NotImplementedError
			scaled=True with rotation != 0: the per-axis curvature state
			cannot represent a coupled saddle. The fixed path instead
			evaluates χ on the rotated coordinates, so a rotated quadrupole
			is usable there.
		"""
		from .waveoptics import quadratic_phase, transverse_coordinates
		from .seashells import grid_of
		P_x, P_y = self.focal_powers
		ny, nx, dy, dx = grid_of(dimensions)
		if scaled:
			if self.rotation and (P_x or P_y):
				raise NotImplementedError(
					f"Quadrapole {self.name or ''!r} has rotation={self.rotation}: the scaled frame's "
					"per-axis curvature (R_x, R_y) cannot represent a coupled saddle. "
					"Use mode='fixed' near this element, or rotation=0.")
			screen = self._scaled_screen(None, (ny, nx), dx, dy, s,
										 self.name or "quadrupole")
			if P_x == 0 and P_y == 0:
				return 0.0, screen
			return (float(P_x), float(P_y)), screen
		if self.rotation and (P_x or P_y):
			# the saddle is separable only in the element's principal frame:
			# evaluate chi on the rolled coordinates instead of raising, since a
			# fixed-grid screen has no per-axis constraint
			X, Y = transverse_coordinates((ny, nx), dx, dy)
			c = float(xp.cos(self.rotation)) ; s_ = float(xp.sin(self.rotation))
			Xe = c * X + s_ * Y ; Ye = -s_ * X + c * Y
			k = 2 * xp.pi / wavelength
			chi = -k * (P_x * Xe**2 + P_y * Ye**2) / 2
		else:
			chi = quadratic_phase((ny, nx), dx, dy, wavelength, P_x, P_y) if (P_x or P_y) else None
		return self._phase_program(dimensions, wavelength, chi, self.name or "quadrupole")


class Dipole(Element):
	def __init__(self, name:str='',
				 position:float=None, length:float=0.,
				 strength:float=0, calibration:float=None,
				 axis: Literal['x','y'] | float | Sequence='x'
				 ) -> SEASerializable:
		"""Dipole.

		Parameters
		----------
		name : str, optional
			Name given to the dipole, by default ''.
		position : float, optional
			The position of the element along the z-axis, by default None.
		length : float, optional
			Length of the element, by default 0.
		strength : float, optional
			Angular kick applied by the dipole, by default 0.
		calibration : float or tuple, optional
			Calibration applied to strength. Numeric values apply a
			linear scale; tuple values are interpreted as (scale, power),
			matching Quadrapole behavior.
		axis : {'x', 'y', float, Sequence}, optional
			Transverse axis receiving the kick. Can be 'x', 'y', a float angle in radians, or a sequence [x, y], by default 'x'.

		Raises
		------
		UserWarning
			If axis is not 'x', 'y', a float, or a sequence.
		"""
		if length == 0: kind = 'Thin dipole'
		else:		   kind = 'Dipole'

		super().__init__(name=name,kind=kind)
		self._position = position
		self.length = length
		self.strength = strength
		self.calibration = calibration
		self.axis = axis	# keep the user's axis spec so .sea round-trips preserve the rotation

		# strings must be tested before calling .lower() (floats have no .lower())
		if isinstance(axis, str) and axis.lower() == 'x':
			self.phi = 0
		elif isinstance(axis, str) and axis.lower() == 'y':
			self.phi = xp.pi/2
		elif isinstance(axis, (int, float)):
			if axis > 0 and axis <= 2*xp.pi:
				self.phi = axis
			else:
				self.phi = xp.remainder(axis + xp.pi, 2 * xp.pi) - xp.pi
		elif isinstance(axis, Sequence):
			self.phi = xp.arctan2(axis[1],axis[0])
		else:
			raise UserWarning(f'A float. sequence, "x", or "y" are valid axis values but a value of {axis} was provided which is a {type(axis)}.')

	def effective_tilts(self) -> tuple:
		"""Return the calibration-scaled deflection angles (tilt_x, tilt_y).

		Computes the same angular kick that :meth:transfer_matrix stores on
		self.tilt_x/self.tilt_y (calibration mapping, axis projection
		via phi, and the length scaling for finite-length dipoles) without
		mutating the element, so the wave path can read it side-effect-free.

		Returns
		-------
		tuple of float
			(tilt_x, tilt_y) in radians.

		Related
		-------
		transfer_matrix, phase_shift
		"""
		K = self.strength
		if self.calibration is not None:
			if isinstance(self.calibration,(int,float)):
				c = self.calibration
				K *= c
			else:
				c,p = self.calibration
				K = K**p * c
		Kx = K * xp.cos(self.phi)
		Ky = K * xp.sin(self.phi)
		if self.length == 0:
			return float(Kx), float(Ky)
		return float(Kx * self.length), float(Ky * self.length)

	def transfer_matrix(self) -> ArrayLike:
		r"""Transfer matrix for ray propogation.

		Notes
		-----
		The ray vector is purely geometric and has no homogeneous coordinate, so
		the dipole's constant steering term cannot ride inside the transfer matrix.
		Instead this method stores the kick on self.tilt_x/self.tilt_y, which
		:meth:Element.propagate_ray adds to the ray angles as an affine term.

		Returns
		-------
		xp.ndarray
			Identity transfer matrix; the steering kick is applied additively via
			self.tilt_x/self.tilt_y in :meth:Element.propagate_ray.
		"""
		K = self.strength

		# Apply a calibration
		if self.calibration is not None:
			if isinstance(self.calibration,(int,float)):
				c = self.calibration
				K *= c
			else:
				c,p = self.calibration
				K = K**p * c
		
		# Project the strength
		Kx = K * xp.cos(self.phi)
		Ky = K * xp.sin(self.phi)

		if self.length == 0:
			self.tilt_x = Kx
			self.tilt_y = Ky
		else:
			self.tilt_x = Kx * self.length
			self.tilt_y = Ky * self.length

		return fix_mat_dims(xp.eye(4),["x","xt","y","yt"])

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""Dipole phase: the linear tilt :math:\chi = k(\theta_x x + \theta_y y).

		Extends :meth:Element.phase_shift. The deflection angles come from
		:meth:effective_tilts (calibration + the phi axis projection, so
		both orientations of a 45° dipole pair are covered).

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:Element.phase_shift).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			See :meth:Element.phase_shift, by default False.
		s : float, optional
			Transverse scale for scaled=True: the screen is evaluated at
			physical coordinates x = s·ξ, by default 1.

		Returns
		-------
		list or tuple
			scaled=False: [kernel(L/2), screen(χ), kernel(L/2)].
			scaled=True: (0.0, screen) - a linear phase is not quadratic,
			so nothing is absorbed into R and the full tilt is applied to U
			(handoff Eqs 47-48). (0.0, None) at zero strength.
		"""
		from .waveoptics import linear_phase, axis_components
		from .seashells import grid_of
		tilt_x, tilt_y = self.effective_tilts()
		ny, nx, dy, dx = grid_of(dimensions)
		if scaled:
			chi = None
			if tilt_x or tilt_y:
				s_x, s_y = axis_components(s)	# per-axis physical pitch on anisotropic frames
				chi = linear_phase((ny, nx), s_x * dx, s_y * dy, wavelength, tilt_x, tilt_y)
			return 0.0, self._scaled_screen(chi, (ny, nx), dx, dy, s, self.name or "dipole")
		chi = linear_phase((ny, nx), dx, dy, wavelength, tilt_x, tilt_y) if (tilt_x or tilt_y) else None
		return self._phase_program(dimensions, wavelength, chi, self.name or "dipole")

		#m = xp.zeros((7,8))
		#xp.fill_diagonal(m, 1, wrap=False)
		#
		#if self.length == 0:
		#	m[2, 7] = Kx
		#	m[3, 7] = Ky
		#else:
		#	L = self.length
		#
		#	# Drift terms
		#	m[0, 2] = L   # x <- ux
		#	m[1, 3] = L   # y <- uy
		#	m[4, 4] = 1.0 # z stays identity (already set)
		#
		#	# z advance
		#	m[4, 7] = L
		#
		#	# Angular kicks
		#	m[2, 7] = Kx * L
		#	m[3, 7] = Ky * L
		#
		#	# Position offsets (affine)
		#	m[0, 7] = 0.5 * Kx * L**2
		#	m[1, 7] = 0.5 * Ky * L**2
		#
		#return m
	
	#def propagate_ray(self, r0:xp.ndarray,
	#				  z:float=None, z0:float=0) -> xp.ndarray:
	#	"""propagate an array through an element.
	#
	#	Parameters
	#	----------
	#	r0 : xp.ndarray
	#		List of rays with possible initial conditions (x, θx, y, θy, E).
	#	z : None | int | float | xp.ndarray, optional
	#		Positions in the element to propagate to by default None
	#	z0 : None | float, optional
	#		Initial position of the element, by default 0
	#
	#	Returns
	#	-------
	#	xp.ndarray
	#		List of propagated rays with initial condition (x, θx, y, θy, z, E)
	#	"""
	#	m = self.transfer_matrix()
	#	#print(f'm: {m.shape}')#FLAG
	#	ones = xp.ones((r0.shape[0], 1), dtype=r0.dtype)
	#	r0_aug = xp.concatenate([r0, ones], axis=1)
	#	#print(f'r0: { r0.shape} to {r0_aug.shape}')#FLAG
	#
	#	rf = xp.einsum('mn,in->im', m, r0_aug)
	#	return rf


class Lens(Element):
	"""Lens element class for round lenses / symmetric focusing. https://en.wikipedia.org/wiki/Ray_transfer_matrix_analysis#Thin_lens_example or Brown1983 page 105

		Parameters
		----------
		name : str, optional
			Name of the lens, by default ''
		length : float, optional
			thickness of the lens, which affects the rotation of the beam
		strength : float, optional
			lens strength, proportional to lens current I, or magnetic field strength B. strength^2 is propogational to 1/f
		calibration : list or float, optional
			if a float is provided, a linear scaling will be applied to strength
			if a list is provided, terms are used in a series: strength =A+B*nominal+C*nominal^(1/2)+D*nominal^(1/3)+...
		aberrations : Aberrations or dict, optional
			Axial wave aberrations in Krivanek C_{n,m} notation through
			fifth order, by default None (an ideal lens). A dict is
			converted; an :class:aberrations.Aberrations is attached as-is,
			so one measured from an instrument's metadata can be moved onto a
			simulated lens unchanged. Whatever is here acts on **both** the ray
			and the wave path, at every order - see
			:meth:aberration_kick and :meth:phase_shift.
		position : float, optional
			The position of the element along the z-axis, by default None
		rotation : bool, optional
			if set to False, lens rotation for finite-thickness lenses is overridden and turned off.
		chromatic_aberration : float, optional
			Chromatic aberration coefficient C_c in metres, by default 0
			(achromatic). Stated as a constructor argument rather than left to
			:attr:Element.chromatic_aberration alone so a chromatic lens
			survives a ``.json`` reload, which rebuilds elements from their
			constructor arguments only. See that attribute for what the
			coefficient must be referenced against, and
			:meth:Element.chromatic_monomials for what it does.
		"""
	def __init__(self, name:str='', length:float=0.,
				 strength:float=0, calibration:float=None, focal_length:float=None,
				 aberrations:dict=None,
				 position:float=None,
				 allow_diverging:bool=False,
				 chromatic_aberration:float=0.0) -> SEASerializable:
		
		if length == 0: kind = 'Thin lens'
		else:		   kind = 'QLens'

		super().__init__(name=name,kind=kind)
		self.chromatic_aberration = chromatic_aberration	# stated here so it survives a JSON reload
		self._position = position
		self.length = length
		self.strength = strength
		if length == 0 and focal_length is None:
			focal_length = xp.inf if strength == 0 else 1 / (xp.sign(strength) * strength**2)
		self._focal_length = focal_length if length == 0 else None
		self.calibration = calibration
		self.larmor_rotation = 0
		# One nested Aberrations object, not a scatter of flat scalars: it is a
		# SEASerializable itself, so .sea and JSON carry it as a child node, and
		# every order is applied by one generic expression rather than per term.
		self.aberrations = _as_aberrations(aberrations)
		self.allow_diverging = allow_diverging

	@property
	def calibrated_strength(self) -> float:
		return self.calibrated(self.strength)
	@property
	def calibrated_f(self):
		K = xp.sqrt(1/self._focal_length) # 1/f = K^2
		K = self.calibrated(K)
		return 1/(K**2)
	def calibrated(self,val):
		if self.calibration is not None:
			if isinstance(self.calibration, (int, float)):
				val *= self.calibration
			else:
				val = sum([self.calibration[0]] + [v * val**(1 / (i + 1)) for i, v in enumerate(self.calibration[1:])])
		return val

	def transfer_matrix(self,rotation=True) -> xp.ndarray:
		r"""Transfer matrix for ray propogation.
		"""

		K = self.calibrated_strength

		# FINITE LENGTH LENS, ZERO STRENGTH = DRIFT (try inserting a zero-strength lens and seeing if the result changes)
		if (self.length == 0 and xp.isinf(self._focal_length)) or (self.length > 0 and K == 0):
			m = xp.eye(4) # IDENTITY MATRIX, OR DRIFT-EQUIVALENT
			m[0,1]=self.length
			m[2,3]=self.length
			self.larmor_rotation = 0
			return fix_mat_dims(m,["x","xt","y","yt"])

		# THIN LENS, NO ROTATION (thick lens math will have sine term going to zero)
		if self.length==0:
			X=xp.asarray([[    1   , 0 ],
					     [ -1/self.calibrated_f , 1 ]])
			Y=xp.asarray([[    1   , 0 ],
						 [ -1/self.calibrated_f , 1 ]])
			self.larmor_rotation = 0
			return xp.matmul( fix_mat_dims(X,["x","xt"]) , fix_mat_dims(Y,["y","yt"]) )

		# THICK LENS, FINITE K (zero K will have iK going to infinite)
		kL=K*self.length ; iK=1/K
		C=xp.cos(kL) ; S=xp.sin(kL)
		#XY=xp.asarray([	[ C**2  , iK*S*C  ,   S*C  , iK*S**2 ],	# Brown1983 page 105
		#				[-K*S*C ,  C**2   ,-K*S**2 ,   S*C   ],	# similar to standard
		#				[ -S*C  ,-iK*S**2 ,   C**2 , iK*S*C  ],	# [  1   0 ] but with
		#				[ K*S**2,  -S*C   , -K*S*C ,  C**2   ]] )# [ -1/f 1 ] rotation
		XY= xp.asarray([[  C , iK*S ,  0  ,  0   ],				# Brown1983 page 106
						[-K*S,  C   ,  0  ,  0   ],				# alternate definition
						[  0 ,  0   ,  C  , iK*S ],				# M = R(-KL) @ M_alt
						[  0 ,  0   ,-K*S ,  C   ]])
		R = xp.asarray([[  C ,  0 ,  S ,  0 ],					# | c -s | is normal,
						[  0 ,  C ,  0 ,  S ],					# | s  c | applied to x,y
						[ -S ,  0 ,  C ,  0 ],					# and xt,yt independently
						[  0 , -S ,  0 ,  C ]])					# here, flip signs to -KL
		#print(xp.matmul(R,XY2)-XY)
		#XY = xp.matmul(R,XY) # *xp.asarray([[1,1,0,0],[1,1,0,0],[0,0,1,1],[0,0,1,1]])

		# TWP 2026-05-12: new procedure: never rotate, but Element.propagate_ray will track rotation angle JK SEE BELOW
		#if not self.rotation:
		#	XY = XY2
		#else:
		#XY = xp.matmul(R,XY2)
		#	zeroer=xp.asarray([[1,1,0,0],[1,1,0,0],[0,0,1,1],[0,0,1,1]])
		#	XY*=zeroer
		#print("lens",self.name,"adds rotation",kL)
		# TWP 2026-07-23: upon discussion with Eric, we decided to always rotate. R is still tracked to allow you to return to the rotating reference frame for the purposes of quick-and-easy plane detection etc, although that stuff should be improved too (e.g., once we add aberrations, we will need to look for a beam waist. interpolate between drift endpoints, calculate Diameter(z) from all rays, d^2 diameter / dz^2 tells you where the beam is at a minimum diameter. check bundles of rays for diffraction planes?)
		self.larmor_rotation = -kL
		M = fix_mat_dims(xp.matmul(R,XY),["x","xt","y","yt"])
		if rotation:
			return M
		return XY

	# 1-axis transfer matrix, used for calculating various named lens properties
	def ABCD(self):
		columns = [columnByName(k) for k in ["x", "xt"]]
		return self.transfer_matrix(rotation=False)[columns, :][:, columns]

	# Terminology
	#  zL      zP   zE    zF		self.position: zL, position of the lens entrance plane
	# __|______|     |     |		self.length: lens length, exit plane is zL, zL = self.position+self.length
	#   |'-.    '.   |     |		"back focal distance": distance from lens exit (zE) to focal point (zF): zF-zE
	#   |    '-.  '. |     |		"principal_distance": position of principal plane (zP) relative to entrance (zL): zP-zL
	#   |      | '-.'.     |		"focal length": distance from principal plane (zP) to focal point (zF): zF-zP
	#   |      |     |'.   |
	#   |      |     |  '. |
	# __|______|_____|____'.
	#
	@property
	def principal_distance(self):
		A,B,C,D = self.ABCD().flat
		return self.length-(D-1)/C

	@property
	def focal_length(self):
		r"""The effective focal length (EFL), ``f = -1/C`` (metres).

		The conventional focal length of the equivalent paraxial system,
		referenced to the **rear principal plane** (which sits inside a
		thick body). It satisfies ``focal_length == 1/focal_power`` for
		nonzero power: thin lens, the stored definition ``_focal_length``;
		thick lens, ``1/(K*sin(K*L))``.

		It is **not** generally the distance from the exit face to the back
		focal plane — for a thick lens that geometry number is smaller by
		``cos(K*L)``. Use :attr:`back_focal_distance` for placing a sample
		or detector.

		Returns
		-------
		float
			EFL in metres; ``inf`` at zero strength. Thin lenses return the
			signed stored value when ``allow_diverging``, else its
			magnitude.

		Raises
		------
		None

		Related
		-------
		focal_power : Its reciprocal, ``P = -C``.
		back_focal_distance : The exit-face-to-BFP geometry number.
		"""

		A,B,C,D = self.ABCD().flat
		return -1/C

		# TWP CODE: DO NOT DELETE: this is referenced to the entrance plane
		#columns = [columnByName(k) for k in ["x", "xt", "y", "yt"]]
		#M = self.transfer_matrix()[columns, :][:, columns]
		#r1 = xp.matmul(M, [1, 0, 1, 0])		# parallel entering rays, finite x_1,y_1, zero xt_1,yt_1
		#x = xp.sqrt(r1[0]**2 + r1[2]**2)
		#xt = xp.sqrt(r1[1]**2 + r1[3]**2)
		#return self.length + x / xt						# focuses to: ratio of x_2/xt_2

		# OLD ERIC CLODE: DO NOT DELETE: should match -C, this is referenced to self.principal_plane
		#if self.length == 0:
		#	return self._focal_length if self.allow_diverging else abs(self._focal_length)
		#K = self.calibrated_strength
		#if K == 0:
		#	return xp.inf
		#return float(1.0 / (K * xp.sin(K * self.length)))

	@property
	def back_focal_distance(self):
		r"""The signed back focal distance, ``BFD = -A/C`` (metres).

		Referenced to the lens **exit face**: it is the output drift ``b``
		for which the accumulated ``A + b*C = 0``, so rays sharing one
		incident angle meet at one position in the back focal plane. For a
		parallel input at height ``h`` the exit state is
		``(A*h, C*h) = (cos(KL)*h, -K*sin(KL)*h)``, giving
		``BFD = cos(K*L)/(K*sin(K*L)) = 1/(K*tan(K*L))`` for a thick body
		and ``BFD == focal_length`` for a thin lens. This is the geometry
		number: use it to place a sample or detector after the lens.

		**Positive** BFD is a real downstream BFP. **Negative** BFD
		(``pi/2 < K*L < pi``) is a *virtual* output-space BFP obtained by
		backward drift extrapolation of the exit rays — the physical
		parallel bundle has already crossed *inside* the body, at
		``dz = pi/(2K)``. A negative BFD is not an in-body crossover
		locator; physical interior planes come from :meth:`transfer_block`
		at partial length or the plane-finding machinery.

		Generally **not** reciprocal to :attr:`focal_power` for a thick
		lens (the two products give ``cos(K*L)``, the ``A`` entry).

		Returns
		-------
		float
			Signed exit-face-to-BFP distance in metres; ``inf`` at zero
			strength.

		Raises
		------
		None

		Related
		-------
		focal_length : The EFL (principal-plane referenced).
		focal_power : The equivalent power ``-C`` (the aberration scale).
		transfer_block : Locates physical planes inside the body.
		"""

		A,B,C,D = self.ABCD().flat
		return -A/C

		# TWP CODE: DO NOT DELETE: use this to prove to yourself you get the same result.
		#columns = [columnByName(k) for k in ["x", "xt", "y", "yt"]]
		#M = self.transfer_matrix()[columns, :][:, columns]
		#r1 = xp.matmul(M, [1, 0, 1, 0])		# parallel entering rays, finite x_1,y_1, zero xt_1,yt_1
		#x = xp.sqrt(r1[0]**2 + r1[2]**2)
		#xt = xp.sqrt(r1[1]**2 + r1[3]**2)
		#return x / xt						# focuses to: ratio of x_2/xt_2

		# OLD ERIC CLODE: DO NOT DELETE: should match -A/C
		#if self.length == 0:
		#	return self.focal_length
		#K = self.calibrated_strength
		#if K == 0:
		#	return xp.inf
		#return float(xp.cos(K * self.length) / (K * xp.sin(K * self.length)))

	@property
	def focal_power(self) -> float:
		r"""The equivalent paraxial focal power ``P = -C`` (1/metres).

		The lens's matrix maps the entrance face to the exit face; for an
		on-axis parallel ray at height ``h``, the exit angle is
		``x' = C*h = -P*h``. So ``P`` converts entrance pupil height into
		the converging exit angle — the angle the ray actually crosses the
		focus at — which is why it is the scale used by the ray- and
		wave-path aberration expressions, and the quantity that composes
		additively when lenses stack. Thin lens: ``1/focal_length``. Thick
		lens: Brown's focusing relation ``K*sin(K*L)``.

		This is reciprocal to :attr:`focal_length` (the EFL), but generally
		**not** reciprocal to :attr:`back_focal_distance` for a thick lens
		(the two differ by ``cos(K*L)``). See the Terminology page of the
		docs for the full derivation.

		Returns
		-------
		float
			Equivalent power ``P = -C`` (1/metres); 0 for a zero-strength
			lens.

		Raises
		------
		None

		Related
		-------
		focal_length : The EFL, ``1/focal_power``.
		back_focal_distance : The exit-face-to-BFP geometry number.
		aberration_kick : Consumes this as the pupil scale on the ray path.
		phase_shift : Consumes this on the wave path.
		"""
		A,B,C,D = self.ABCD().flat
		return -C

		#if self.length == 0:
		#	f = self._focal_length
		#	return 0.0 if xp.isinf(f) else float(1 / f)
		#K = self.calibrated_strength
		#return 0.0 if K == 0 else float(K * xp.sin(K * self.length))

	# unlike below(?), here we'll *measure* focal length at the current K=I*C and L, then adjust C and L to preserve focal length and set beam rotation (K*L) to match R in radians at this current I.
	def get_C_L_from_rotation_at_I(self,I,R):
		from scipy.optimize import minimize
		print(self.name,I,R)
		def FR(C,L):
			new = Lens(strength = I, calibration = C, length = L)
			return new.focal_length, new.larmor_rotation
			#columns = [ columnByName(k) for k in ["x","xt","y","yt"] ]
			#M = new.transfer_matrix()[columns,:][:,columns]
			#r0 = [1,0,1,0] # parallel starting ray
			#r1 = xp.matmul(M,r0)
			#x = xp.sqrt(r1[0]**2+r1[2]**2) ; xt = xp.sqrt(r1[1]**2+r1[3]**2)
			#f = x/xt # f = x/theta
			#rot = new.larmor_rotation
			#return f,rot
		f0,_ = FR(self.calibration,self.length)	# initial focal length
		print("currently focuses to",f0)

		def dz(vals):
			f,rot = FR(*vals)
			return ((f-f0)/f0)**2 + ((R-rot)/R)**2
		res = minimize(dz,x0=(self.calibration,self.length))
		print(res)
		f,rot = FR(*res['x'])
		print( "fitted focuses to",f,"and with rotation of",rot )
		return res['x']
	def transfer_block(self, dz:float=None, axis:Literal['x','y']='x') -> xp.ndarray:
		r"""Rotating-frame 2x2 block of a round lens, exact at any partial length.

		Overrides :meth:Element.transfer_block. A thick lens body is a medium
		of constant strength K, so its block is sinusoidal and exact for any
		distance into it:

		.. math::

			\begin{pmatrix} \cos K\,dz & \sin(K\,dz)/K \\
			-K\sin K\,dz & \cos K\,dz \end{pmatrix}

		(Brown 1983; the same block :meth:transfer_matrix builds before
		applying the Larmor rotation). A thin lens (length == 0) falls back
		to the base thin-kick form.

		Parameters
		----------
		dz : float, optional
			Distance into the lens (metres); None uses the full length.
		axis : {'x', 'y'}, optional
			Transverse axis, by default 'x'; a round lens is identical on
			both.

		Returns
		-------
		xp.ndarray
			The 2x2 block.

		Related
		-------
		_scaled_segment : Reports the same body to the scaled wave path.
		waveoptics.propagate_quadratic_segment_scaled : Advances the wave frame by it.
		"""
		L = self.length or 0.0
		step = L if dz is None else float(dz)
		K = self.calibrated_strength
		if L <= 0 or K == 0:
			return super().transfer_block(dz=step, axis=axis)
		c, s = xp.cos(K * step), xp.sin(K * step)
		return xp.asarray([[c, s / K], [-K * s, c]])

	def _scaled_segment(self):
		r"""A thick round lens is a quadratic-index segment; a thin one is not.

		Overrides :meth:Element._scaled_segment. With length > 0 the lens
		body is a medium of constant strength K, which the scaled frame
		follows exactly (sinusoidal s(z), closed-form Δτ, no phase screen).
		With length == 0 there is no body to traverse, so the thin-lens
		route is used instead: the full power sign(K)·K² is absorbed into the
		curvature by :meth:phase_shift (scaled=True).

		Returns
		-------
		tuple or None
			('quadratic', kappa, larmor) when this lens has a finite length
			and nonzero strength, else None. A round lens is isotropic and
			focusing, so kappa = K**2 on both axes; larmor = -K*L is the
			body's rotation angle, declared here rather than re-derived by the
			propagator (a quadrupole has none).

		Related
		-------
		Quadrapole._scaled_segment : The astigmatic case, (+kappa, -kappa).
		phase_shift : Supplies the thin-lens curvature kick.
		waveoptics.propagate_quadratic_segment_scaled : Propagates the segment.
		"""
		K = self.calibrated_strength
		if self.length > 0 and K != 0:
			return ('quadratic', float(K**2), float(-K * self.length))
		return None

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""Round-lens phase: :math:\chi = -k(x^2+y^2)/(2f) (handoff Eq 12).

		Extends :meth:Element.phase_shift. The focal power comes from
		:meth:focal_power — the EFL power (thin: 1/focal_length; thick:
		K*sin(K*L), Brown 1983) — so the ray and wave paths scale their
		aberrations against the same physical pupil angle. Note this is NOT
		1/:attr:focal_length for a thick lens (that is the measured
		back-focal distance); see the Terminology docs page.

		Any :attr:aberrations are added as the wave aberration function
		:math:\chi, whatever terms they happen to contain - the same
		:math:\chi the ray path differentiates, so the two representations
		cannot drift apart.

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid (see :meth:Element.phase_shift).
		wavelength : float
			Wavelength (metres).
		scaled : bool, optional
			See :meth:Element.phase_shift, by default False.
		s : float, optional
			Frame scale, used on the scaled path to place the screen at
			physical coordinates x = s·xi, by default 1.

		Returns
		-------
		list or tuple
			scaled=False: [kernel(L/2), screen(χ), kernel(L/2)].
			scaled=True: (power, screen) - the parabola is absorbed into
			the curvature state (Eq 45), together with the quadratic part of the
			aberrations (:meth:aberration_powers), and the rest stays as a
			residual screen on U (None for an ideal lens, giving
			U⁺ = U⁻, Eq 15). power is a scalar, or an (x, y) pair
			when an aligned C12 makes the two axes differ.

		Raises
		------
		None

		Related
		-------
		aberrations.Aberrations.phase_at : Builds the aberration function.
		aberration_kick : The ray-side gradient of the same function.
		"""
		from .waveoptics import quadratic_phase, axis_components
		from .seashells import grid_of
		P = self.focal_power
		ab = self.aberrations
		ny, nx, dy, dx = grid_of(dimensions)
		if scaled:
			if not ab or P == 0:
				return float(P), self._scaled_screen(None, (ny, nx), dx, dy, s,
													 self.name or "lens")
			# first-order terms are QUADRATIC, so they belong in the frame's
			# curvature, not in a screen the frame exists to avoid
			P_x, P_y, residual = self.aberration_powers()
			powers = float(P_x) if P_x == P_y else (float(P_x), float(P_y))
			if not residual:
				return powers, self._scaled_screen(None, (ny, nx), dx, dy, s,
												   self.name or "lens")
			# the parabola is absorbed into the curvature exactly as before; the
			# rest of the aberration function CANNOT be -- the frame is
			# quadratic by construction, and every remaining term is of higher
			# order or lower symmetry -- so it stays as a residual screen on U
			# at physical coords x = s*xi. That is the aberration function, in
			# the place it belongs.
			s_x, s_y = axis_components(s)
			chi = residual.phase((ny, nx), s_x * dx, s_y * dy, wavelength, P)
			return powers, self._scaled_screen(chi, (ny, nx), dx, dy, s,
											   self.name or "lens")
		chi = quadratic_phase((ny, nx), dx, dy, wavelength, P, P) if P != 0 else None
		if ab and P != 0:
			extra = ab.phase((ny, nx), dx, dy, wavelength, P)
			chi = extra if chi is None else chi + extra
		return self._phase_program(dimensions, wavelength, chi, self.name or "lens")

	def _medium_screen(self, shape:tuple, dxi:float, deta:float, wavelength:float,
					   s, name:str, fraction:float=1.0, supplied:bool=True):
		r"""The aberration a thick lens applies in one slice, plus any supplied screen.

		Overrides :meth:Element._medium_screen. A thick round lens is carried
		on the scaled path as a quadratic-index medium, whose curvature comes
		from strength alone - an *ideal* lens. Every aberration is by
		definition the departure from that, so the whole aberration function is
		still to be applied, and this is what supplies it.

		Note this uses the **full** set, including the quadratic C10/C12
		terms that :meth:aberration_powers would otherwise absorb into the
		frame. That is deliberate and matches the ray path: the medium's
		curvature is built from strength, which knows nothing about
		aberrations, so absorbing them into the frame here would apply them
		twice at the thin-lens sites and not at all here.

		Parameters
		----------
		shape : tuple of int
			Transverse shape (ny, nx) of the scaled field U.
		dxi, deta : float
			Scaled-grid sample spacings.
		wavelength : float
			Wavelength (metres).
		s : float or Sequence[float]
			Current transverse scale factor, scalar or (s_x, s_y).
		name : str
			Screen item name.

		Returns
		-------
		Signal, seashells._Phase, or None
			The screen, or None for an ideal lens with nothing supplied.

		Raises
		------
		None

		Related
		-------
		aberration_kick : The ray path's distributed counterpart.
		phase_shift : The thin-element route, which this replaces for a medium.

		Notes
		-----
		The screen acts at the body's **centre**, where
		:meth:_propagate_wave_scaled splits the medium. The ray path instead
		integrates the perturbation along the body, so the two agree only to
		the extent that a mid-body kick approximates that integral - the same
		compromise the fixed path already makes.
		"""
		from .waveoptics import axis_components
		P = self.focal_power
		chi = None
		if self.aberrations and P != 0:
			s_x, s_y = axis_components(s)
			chi = fraction * self.aberrations.phase(tuple(shape), s_x * dxi,
													s_y * deta, wavelength, P)
		if not supplied:
			return None if chi is None else _screen_item(chi, dxi, deta, name)
		return self._scaled_screen(chi, tuple(shape), dxi, deta, s, name)

	def aberration_powers(self) -> tuple:
		r"""Split the aberration function into frame powers and a residual.

		The scaled frame *is* a quadratic: :math:(s, R) can represent any
		phase of the form :math:x^2/2R. So the **first-order** Krivanek terms,
		which are quadratic in the pupil angle, do not belong in the residual
		screen at all - they belong in the curvature, exactly as the lens's own
		parabola does:

		- C10 (defocus, :math:m = 0) is isotropic and quadratic, so it is
		  a pure change of focal power, :math:\Delta P = C_{10} P^2.
		- C12 (twofold astigmatism, :math:m = 2) is quadratic but
		  astigmatic, giving :math:\pm C_{12} P^2 on the two axes - the same
		  (P, -P) shape a quadrupole absorbs into :math:(R_x, R_y).

		Everything of second order and above is genuinely non-quadratic and
		stays as a screen on U. Absorbing the low-order terms is not merely
		tidy: a quadratic screen is precisely what the scaled frame exists to
		avoid, and leaving C10 in the screen would both waste sampling and
		put the logged crossover in the wrong place.

		Returns
		-------
		tuple
			(power_x, power_y, residual): the per-axis focal powers
			including the lens's own, and an :class:aberrations.Aberrations
			holding the terms that must still be applied to U.
			power_x == power_y for a round lens with no C12.

		Raises
		------
		None

		Related
		-------
		aberrations.Aberrations : The storage this splits.
		phase_shift : The consumer.

		Notes
		-----
		C12 is absorbed only when it is **aligned** with the grid axes,
		which for a complex coefficient means a zero imaginary part. A rotated
		quadratic is a *rotated* ("skew") astigmatism, which a per-axis :math:(R_x, R_y)
		frame cannot represent - the frame would need off-diagonal terms - so a
		rotated C12 is left in the residual screen instead. Same limitation
		as a rotated quadrupole.
		"""
		P = float(self.focal_power)
		return _split_quadratic_aberrations(self.aberrations, P, P, P)

	def calibration_from_f_and_I(self,f,I,rotationPerAmp=None):
		print("for lens",self.name,"seeking a calibration factor C, which focuses strength",I,"to focal length",f,"and rotationPerAmp",rotationPerAmp)
		# noting xt=f(x) cell from matrix is -1/f or -K*sin(K*L)*cos(K*L):
		# APPROXIMATION: noting that at small angle, sin(K*L) ≈ K*L and cos(K*L) ≈ 1.
		# if K=C*I (strength = linear scaling * electrical current)
		# 1/f ≈ K²L = (C*I)² L  --> C = √(1/f/L)/I
		# and if length L is not fixed, but rotationPerAmp is given:
		# R = K*L = C*I*L --> R/I = C*L
		# BEWARE: inaccurate for large L. we really need to "solve for" C
		if self.length == 0:
			self.calibration = xp.sign(f)*xp.sqrt(1/abs(f))/I # 1/f = K² = (I*C)²,
			return
		self.calibration = xp.sqrt(1/f/self.length)/I
		# NOT AN approximation: 1/f = K*S*C = (C*I)*sin(C*I*L)*cos(C*I*L)
		# is there an analytical solution?
		# trig identity: sin(x)*cos(y) = 1/2*(sin(x+y)+sin(x-y)) so if x=y, sin(x)*cos(x) = 1/2*sin(2*x)
		#1/f = (C*I)*½*sin(2*C*I*L) idk how to solve this lol. if all you have is a hammer (scipy minimize) everything looks like a nail (a minimization problem)
		# OPE: 1/f = K*sin, not 1/f = K*sin*cos. (note how the alternate form of M from Brown1983 eliminated the cos. the cos is there for rotation)
		from scipy.optimize import minimize
		if rotationPerAmp is None:
			def dz(C):
				#return ( C*I*xp.sin(C*I*self.length)*xp.cos(C*I*self.length)-1/f )**2 # 1/f = K*S*C = (C*I)*sin(C*I*L)*cos(C*I*L)
				return (C*I*xp.sin(C*I*self.length)-1/f)**2	# 1/f = K*S = (C*I)*sin(C*I*L)
			x0 = self.calibration
			self.calibration = minimize(dz,x0=x0)['x'][0]
		else:
			def dz(CL):
				#print(CL)
				C,L=CL
				#return ( C*I*xp.sin(C*I*L)*xp.cos(C*I*L)-1/f )**2 + ( rotationPerAmp-C*L )**2
				return ( C*I*xp.sin(C*I*L)-1/f )**2 + ( rotationPerAmp+C*L )**2 # rad/A so don't multiply by I
			x0 = ( self.calibration, self.length )
			self.calibration,self.length = minimize(dz,x0=x0)['x']
			#import matplotlib.pyplot as plt
			#Cs = xp.linspace(0,4*x0,100) ; Ys=Cs*I*xp.sin(Cs*I*self.length)#*xp.cos(Cs*I*self.length)
			#plt.plot(Cs,Ys) ; plt.plot(Cs,[1/f]*100) ; plt.show()
		print("for lens",self.name,"found calibration factor",self.calibration,"and len",self.length)

		#print("calibration_from_f_and_I found",self.calibration,"from starting guess",x0,dz(self.calibration))

class Prism(Element):
	def __init__(self, name:str='', 
				 position:float=None, length:float=0.,
				 radius:float=None, angle:float=45., w:float=1., g:float=1., k1:float=0.,
				strength:float=0, calibration:float=None) -> SEASerializable:
		"""Prism.

		Parameters
		----------
		name : str, optional
			Name given to the lens, by default ''
		position : float, optional
			The position of the element along the z-axis, by default 0
		length : int, optional
			Length of the element, by default 0
		strength : float, optional
			Defined as the field strength (related to inverse focal length,
			see equations in brown1983), by default 0
			Note this in not the focusing strength (K) and is simply f.
			A thin lens is defind as KL=-1/fas L goes to zero.
		calibration : float, optional
			Currnet calibration of the lens in units of ???/A, by default None
		label : bool, optional
			If the element should be labeled when plotted, by default False
		print_fancy : bool, optional
			If a fancy table should be used when printed, by default True

		To do
		-----
		#TODO: Include dispersion (R16). See Egerton eq 2.14
		#TODO: Include other spectrometer aberrations. See Egerton eq 2.13
		"""

		self.angle = angle
		self.angle_rad = xp.deg2rad(angle)
		if radius is not None and length is not None:
			raise ValueError('Only specify the length or radius as providing both with radius is not unique.')
		elif radius is not None:
			length = self.angle_rad * radius
		elif length is not None:
			radius = length/self.angle_rad
		else:
			raise ValueError('Either radius or length need to be specified.')

		super().__init__(name=name,kind='Prism')
		self._position = position
		self.length = length
		self.strength = strength
		self.calibration = calibration
		self.radius = radius
		self.w = w
		self.g = g
		self.K1 = k1

	def focus_matrix(self,
					 #type='Hills' TODO: Add type in paramaters to describe the type of transfer matrix. Hill's, Twiss, etc.
					 ) -> xp.ndarray:
		r"""Transfer matrix for the entrance/exit surfaces of the spectrometer used for ray propogation.
		"""
		m = xp.eye(6)

		if self.strength!=0:
			m[1,0] = xp.tan(self.strength) / self.radius
			if self.K1 == 0:
				m[1,0] = - xp.tan(self.strength) / self.radius
			else: #include fringe fields
				psi = (self.g/self.radius) * self.K1 * (1+xp.sin(self.strength)**2)/xp.cos(self.strength)
				m[2:4,2:4] = - xp.tan(self.strength - psi) / self.radius
		else: #drif
			pass

		return fix_mat_dims(m,["x","xt","y","yt","z","E"])
	
	def bending_matrix(self,
					   s:float,
					   #type='Hills' TODO: Add type in paramaters to describe the type of transfer matrix. Hill's, Twiss, etc.
					   ) -> xp.ndarray:
		r"""Transfer matrix for the bending of the spectrometer used for ray propogation.
		"""
		m = xp.eye(6)
		u = s/self.radius

		if self.strength!=0:
			m[0,0] = xp.cos(u)
			m[1,1] = xp.cos(u)
			m[0,1] = self.radius * xp.sin(u)
			m[1,0] = - xp.sin(u)/self.radius
		else:
			m = Drift(length=s).transfer_matrix()

		return fix_mat_dims(m,["x","xt","y","yt","z","E"])
		
	def transfer_matrix(self) -> xp.ndarray:
		r"""Transfer matrix for ray propogation.
		"""
		
		m_focus1 = self.focus_matrix()
		m_bend   = self.bending_matrix(self.strength)
		m_focus2 = self.focus_matrix()

		m = m_focus2 @ m_bend @ m_focus1

		return fix_mat_dims(m,["x","xt","y","yt","z","E"])

	def propagate_wave(self, signal, mode:Literal['fixed','scaled','hybrid']='fixed',
					   s_min:float=1e-3, log:list=None, absorb:float=0.1,
				   crossover:Literal['flat','jump']='flat', rotate:bool=False):
		"""Wave-optics propagation through a prism/spectrometer (not implemented).

		Overrides :meth:Element.propagate_wave for every mode. A dispersive
		bending prism is not a simple thin phase screen plus drift, so
		wave-optics support is deferred.

		Parameters
		----------
		signal : Signal or seashells._Wavefield or seashells._ScaledWavefield
			Incoming wavefield.
		mode : {'fixed', 'scaled', 'hybrid'}, optional
			Unused.
		s_min : float, optional
			Unused.
		log : list, optional
			Unused.

		Returns
		-------
		Signal
			Never returns.

		Raises
		------
		NotImplementedError
			Always; wave-optics propagation is not implemented for Prism.
		"""
		raise NotImplementedError("Wave-optics propagation is not implemented for Prism (spectrometer).")



#: Electron rest energy (eV), for the momentum deviation of a ray of another energy.
_ELECTRON_REST_ENERGY_EV = 510998.95

#: Highest multipole order a :class:`Multipole` carries: the dodecapole, the
#: highest order the Krivanek terms (:data:`aberrations.KRIVANEK_TERMS`, to
#: ``C56``) can express on the wave paths.
MULTIPOLE_MAX_ORDER = 6

#: The position-to-angle scale a :class:`Multipole` writes its higher orders
#: against (1/metres). It has no meaning beyond that scale, adds no focusing,
#: and cancels: the coefficients are divided by its power (see
#: :meth:`Multipole.coefficients`).
MULTIPOLE_PUPIL_POWER = 1.0


def _calibrated(value: float, calibration) -> float:
	"""Apply a winding calibration to its strength, as Dipole and Quadrapole do.

	Parameters
	----------
	value : float
		Uncalibrated strength.
	calibration : float or tuple or None
		None leaves the value; a number scales it; ``(c, p)`` gives
		``value**p * c``.

	Returns
	-------
	float
		The calibrated strength.

	Raises
	------
	TypeError
		If ``calibration`` is none of the above.
	"""
	if calibration is None:
		return float(value)
	if isinstance(calibration, (int, float)):
		return float(value) * float(calibration)
	c, p = calibration
	return float(value) ** float(p) * float(c)


def _calibration_pair(calibration) -> list:
	"""A winding calibration as the stored pair ``[c, p]`` (``value**p * c``).

	Stored as numbers, never None, so a body's parts write to a ``.sea`` file
	as plain numeric arrays.

	Parameters
	----------
	calibration : float or tuple or None
		None is ``[1, 1]``; a number ``c`` is ``[c, 1]``; ``(c, p)`` as given.

	Returns
	-------
	list of float
		``[c, p]``.

	Raises
	------
	ValueError
		If a sequence is not a pair.
	"""
	if calibration is None:
		return [1.0, 1.0]
	if isinstance(calibration, (int, float)):
		return [float(calibration), 1.0]
	c, p = calibration
	return [float(c), float(p)]


def _smoothstep_profile(t: xp.ndarray) -> tuple:
	r"""sea-prism's C3 edge step and its first three t-derivatives.

	:math:`S(t) = t^4 (35 - 84 t + 70 t^2 - 20 t^3)`, exactly 0 for t <= 0
	and 1 for t >= 1, so the fringe profile has compact support (a cut-off
	logistic leaves the f'' fringe kick unbalanced).

	Parameters
	----------
	t : xp.ndarray
		Position across the edge zone, already clipped to [0, 1].

	Returns
	-------
	tuple of xp.ndarray
		(S, dS/dt, d2S/dt2, d3S/dt3).
	"""
	u = t * (1.0 - t)
	return (t**4 * (35.0 - 84.0 * t + 70.0 * t**2 - 20.0 * t**3),
			140.0 * u**3,
			420.0 * u**2 * (1.0 - 2.0 * t),
			840.0 * u * (1.0 - 5.0 * t + 5.0 * t**2))


def multipole_field(x, y, coefficients: dict, profile: Sequence = (1.0, 0.0, 0.0, 0.0)) -> tuple:
	r"""Normalized field (b_x, b_y, b_s) of a straight multipole, with soft-end fringe fields.

	The same field as sea-prism's ``physics.fields.multipole_fringe`` (its
	own derivation; rayTEM may not import sea-prism): with :math:`w = x+iy`
	and strengths :math:`C_n(s) = C_n f(s)`,

	.. math::

		b_y + i b_x = \sum_n \frac{C_n w^{n-1}}{(n-1)!}
		  + A_n\big((n+1)|w|^2 w^{n-1} \mp w^{n+1}\big),\qquad
		A_n = -\frac{C_n f''}{4(n+1)\,n!}

		b_s = \operatorname{Im}\sum_n \frac{C_n f' w^n}{n!} + A_n'|w|^2 w^n

	(``-`` for :math:`b_y`, ``+`` for :math:`b_x`). With f = 1 and its
	derivatives 0 this is the hard-edge multipole. The terms in f'' and f'''
	are the Lee-Whiting/Forest fringe fields that Maxwell's equations require of a
	field that varies along z; they are exact to the order sea-prism keeps.

	Parameters
	----------
	x, y : xp.ndarray
		Transverse positions (metres), any matching shape.
	coefficients : dict
		``{n: C_n}`` complex normalized strengths ``K_n + i J_n`` (1/m^n).
	profile : Sequence of float
		(f, f', f'', f''') at this z, by default the hard-edge body.

	Returns
	-------
	tuple of xp.ndarray
		(b_x, b_y, b_s) in 1/m.

	Raises
	------
	None

	Examples
	--------
	>>> bx, by, bs = multipole_field(1e-3, 0.0, {2: 2.0})
	>>> round(float(by), 6), round(float(bx), 6)
	(0.002, 0.0)
	"""
	from math import factorial
	w = xp.asarray(x, dtype=float) + 1j * xp.asarray(y, dtype=float)
	f0, f1, f2, f3 = (float(v) for v in profile)
	r2 = xp.abs(w) ** 2
	field = xp.zeros_like(w)			# b_y + i b_x
	bs = xp.zeros(xp.shape(w), dtype=float)
	for n, C in coefficients.items():
		if C == 0:
			continue
		a = -C * f2 / (4.0 * (n + 1) * factorial(n))
		da = -C * f3 / (4.0 * (n + 1) * factorial(n))
		wn1 = w ** (n - 1)
		field = field + C * f0 * wn1 / factorial(n - 1) + (n + 1) * a * r2 * wn1
		# the w^(n+1) term enters b_y with - and b_x with +, i.e. -conj on the pair
		extra = a * w ** (n + 1)
		field = field - extra.real + 1j * extra.imag
		bs = bs + xp.imag(C * f1 * w ** n / factorial(n) + da * r2 * w ** n)
	return field.imag, field.real, bs


class Multipole(Element):
	r"""One physical multipole body carrying several windings, transported as one element.

	Windings that share a body share its field, so they are not separate
	elements: every winding adds into one field and the body transports
	that field once (Eric, 2026-12-17). A body is a set of named **parts**,
	each a list of windings by pole count with their physical angles: a
	stigmator ``'EQ4': {'windings': [4, 4], 'angles': [0, 45]}`` and a
	deflector ``'ED4': {'windings': [2, 2], 'angles': [0, 90]}`` on one
	12-pole make a ``[4, 4, 2, 2]`` body. A part is set by its name
	(:meth:`set_part`), so EQ4 still stigmates on its own, but it never
	propagates on its own.

	Inside, a winding of order ``n`` (pole count / 2), calibrated strength
	``s`` and angle ``theta`` adds :math:`s\,e^{-in\theta}` to the body's
	normalized strength :math:`C_n = K_n + iJ_n` (``-s e^{-i\theta}`` for a
	dipole, so a dipole deflects toward its angle as :class:`Dipole` does).
	Two windings of one order therefore make one multipole of that order,
	rolled: a quad pair is one rotated quadrupole, exactly, at any length.

	The field is sea-prism's (:func:`multipole_field`):
	:math:`b_y + i b_x = \sum_n C_n w^{n-1}/(n-1)!`, ``n`` from 1 (dipole) to
	6 (dodecapole), with soft ends if ``fringe > 0``. How each propagation
	mode carries it:

	- **linear part** (:meth:`transfer_matrix`): the summed quadrupole
	  strength, a rotated quadrupole (hard edge: :class:`Quadrapole`'s own
	  body law; soft ends: slices along the profile). The summed dipole is an
	  affine term (``shift_*``/``tilt_*``), exact through the quad body.
	- **rays** (:meth:`aberration_kick`): the full field is tracked through
	  the body (Yoshida-4 drift-kick slices, or RK4 through soft ends, as
	  sea-prism does), with each ray's own rigidity from its energy; the kick
	  is the difference from the linear part, so the ray result is the
	  tracked one.
	- **sextupole to dodecapole** are also kept as :attr:`aberrations`
	  (``C23`` to ``C56`` against :data:`MULTIPOLE_PUPIL_POWER`), which is how
	  the moments closure and the Collins walker carry them, unchanged.
	- **waves** (:meth:`phase_shift`): the thin phase
	  :math:`\chi = -k\,\mathrm{Re}\sum_n C_n w^n/n!` at the body's middle,
	  with the quadrupole as the same saddle (or scaled-frame curvature) a
	  :class:`Quadrapole` of that roll gives.

	Parameters
	----------
	name : str, optional
		Element name (rayTEM schema: ``D``/``Q``/``S`` when the body is one
		kind, ``CD1``; ``M`` otherwise, ``EM4``; see
		:meth:`schema_type_codes`), by default ''.
	position : float, optional
		Position along z, by default None (stacked).
	length : float, optional
		Effective (hard-edge equivalent) length in metres, by default 0 (thin;
		strengths are then integrated, ``K_n L``).
	poles : int, optional
		Pole count of the body (6, 8, 12, ...), by default 12. No winding may
		have more poles than the body.
	parts : dict, optional
		``{part name: {'windings': [pole counts], 'angles': [degrees],
		'strength': [values], 'calibration': [None, c or (c, p)]}}``; a calibration is stored as the pair [c, p].
		``strength`` defaults to zeros and ``calibration`` to None. Strength
		units: rad/m for a dipole winding (rad if thin), 1/m^n for order n
		(``K_n``; ``K_2 > 0`` focuses x at angle 0, as a :class:`Quadrapole`
		of strength :math:`\sqrt{K_2}`).
	fringe : float, optional
		Soft-end half-width ``w`` in metres, by default 0 (hard edge). The
		body then spans ``length + 2 w`` and every strength follows
		sea-prism's compact profile with the hard edge's integral.

	Attributes
	----------
	poles : int
		Body pole count.
	parts : dict
		The parts, as given (see :meth:`set_part`).
	fringe : float
		Soft-end half-width.
	pupil_power : float
		:data:`MULTIPOLE_PUPIL_POWER`; the scale :attr:`aberrations` are
		written against, never a focusing power.
	aberrations : Aberrations or None
		This body's sextupole to dodecapole as Krivanek terms, derived from
		its windings (:meth:`set_part` refreshes them).

	Methods
	-------
	set_part(name, strength)
		Set one part's winding strengths.
	coefficients(integrated)
		The summed C_n.
	transfer_matrix()
		The linear part.
	aberration_kick(r0)
		The tracked remainder, per ray.
	phase_shift(dimensions, wavelength, scaled, s)
		The wave screen.

	Raises
	------
	ValueError
		From :meth:`set_part` and the constructor, for a winding the body
		cannot carry.

	See Also
	--------
	Dipole, Quadrapole : The single-winding elements this reduces to.

	Notes
	-----
	The ray kinematics are paraxial (slopes), as everywhere in rayTEM;
	sea-prism tracks direction cosines. The two agree to that order. Energy
	enters only through each ray's rigidity, against the mean energy of the
	rays entering, as :meth:`Element.chromatic_kick` measures it.

	Examples
	--------
	>>> body = Multipole('EM4', length=0.03, poles=12, parts={
	...     'EQ4': {'windings': [4, 4], 'angles': [0, 45]},
	...     'ED4': {'windings': [2, 2], 'angles': [0, 90]}})
	>>> body.set_part('EQ4', [20.0, 5.0])
	>>> sorted(body.coefficients())
	[1, 2]
	"""

	def __init__(self, name:str='', position:float=None, length:float=0.,
				 poles:int=12, parts:dict=None, fringe:float=0.0,
				 effective_length:float=None) -> SEASerializable:
		"""Build the body and derive its higher orders from its windings.

		Parameters
		----------
		name, position, length, poles, parts, fringe
			See the class docstring.
		effective_length : float, optional
			The same as ``length``, and wins over it when given. It is the
			name a stored body keeps it under, so a ``.sea`` file reloads
			(:attr:`length` is the full extent, ends included).

		Returns
		-------
		SEASerializable
			The element.

		Raises
		------
		ValueError
			If a winding has an odd pole count, more poles than the body, an
			order above :data:`MULTIPOLE_MAX_ORDER`, or lists that disagree in
			length.
		"""
		super().__init__(name=name, kind='Thin multipole' if length == 0 else 'Multipole')
		self._position = position
		self.fringe = float(fringe)
		self._effective_length = float(length if effective_length is None else effective_length)
		self.length = self._effective_length + 2.0 * self.fringe
		self.poles = int(poles)
		self.pupil_power = MULTIPOLE_PUPIL_POWER
		self.parts = parts or {}

	def _checked_part(self, part:str, spec:dict) -> dict:
		"""Validate one part and fill its defaults.

		Parameters
		----------
		part : str
			Part name, for messages.
		spec : dict
			``windings``, ``angles`` and optionally ``strength`` and
			``calibration``.

		Returns
		-------
		dict
			A new dict with all four keys as lists.

		Raises
		------
		ValueError
			See :meth:`__init__`.
		"""
		windings = [int(p) for p in spec['windings']]
		angles = [float(a) for a in spec.get('angles', [0.0] * len(windings))]
		strength = [float(v) for v in spec.get('strength', [0.0] * len(windings))]
		calibration = [_calibration_pair(c) for c in spec.get('calibration', [None] * len(windings))]
		if not (len(windings) == len(angles) == len(strength) == len(calibration)):
			raise ValueError(f"Multipole {self.name!r} part {part!r}: windings, angles, strength and "
							 "calibration must have one entry per winding.")
		for p in windings:
			if p < 2 or p % 2:
				raise ValueError(f"Multipole {self.name!r} part {part!r}: a winding has {p} poles; "
								 "pole counts are even (2 dipole, 4 quad, 6 sextupole, ... 12 dodecapole).")
			if p > self.poles:
				raise ValueError(f"Multipole {self.name!r} part {part!r}: a {p}-pole winding does not fit "
								 f"a {self.poles}-pole body.")
			if p // 2 > MULTIPOLE_MAX_ORDER:
				raise ValueError(f"Multipole {self.name!r} part {part!r}: order {p // 2} is above the "
								 f"dodecapole ({MULTIPOLE_MAX_ORDER}).")
		return {'windings': windings, 'angles': angles, 'strength': strength, 'calibration': calibration}

	@property
	def parts(self) -> dict:
		"""The body's named parts: ``{name: {'windings', 'angles', 'strength', 'calibration'}}``.

		A ``.sea`` file writes the stored parts straight back as ``Metadata``;
		they are checked into plain dicts the first time they are read.

		Returns
		-------
		dict
			Plain dicts of lists, checked (see :meth:`_checked_part`).

		Raises
		------
		None
		"""
		parts = self.__dict__.get('_parts', {})
		if type(parts) is not dict or any(type(spec) is not dict for spec in parts.values()):
			self.parts = parts
		return self._parts

	@parts.setter
	def parts(self, value) -> None:
		"""Check and store the parts, then refresh the derived :attr:`aberrations`.

		Accepts any mapping, including the ``Metadata`` a ``.sea`` file reads
		a stored dict back as.

		Parameters
		----------
		value : Mapping
			Part name to part spec.

		Returns
		-------
		None

		Raises
		------
		ValueError
			From :meth:`_checked_part`.
		"""
		checked = {}
		for part in list(value.keys()):
			spec = value[part]
			checked[str(part)] = self._checked_part(str(part), {k: spec[k] for k in spec.keys()})
		object.__setattr__(self, '_parts', checked)
		self._refresh_aberrations()

	@property
	def effective_length(self) -> float:
		"""The hard-edge equivalent length: :attr:`length` less the two soft ends.

		A Collins slab of the body (a copy with a shorter :attr:`length`) has
		its effective length cut in proportion.

		Returns
		-------
		float
			Metres.

		Raises
		------
		None
		"""
		return float(self.length) - 2.0 * float(self.fringe)

	def schema_type_codes(self) -> tuple:
		"""The schema type letter this body's name may carry (rayTEM ``schema``).

		A body of one kind keeps that kind's letter (Eric, 2026-12-17: "keep
		its own letter"): dipole windings only ``D``, quadrupole only ``Q``,
		sextupole only ``S``. A body of several kinds, of octupole windings or
		higher, or of none yet, is ``M``.

		Returns
		-------
		tuple of str
			One code.

		Raises
		------
		None

		Examples
		--------
		>>> Multipole(parts={'a': {'windings': [2, 2], 'angles': [0, 90]}}).schema_type_codes()
		('D',)
		"""
		orders = {p // 2 for spec in self.parts.values() for p in spec['windings']}
		letter = {frozenset({1}): 'D', frozenset({2}): 'Q', frozenset({3}): 'S'}.get(frozenset(orders), 'M')
		return (letter,)

	def set_part(self, name:str, strength:Sequence[float]) -> None:
		"""Set one part's winding strengths, by the part's name.

		This is how a part is driven on its own (EQ4 to stigmate) while the
		body still propagates as one: the strengths go into the shared field
		and the derived :attr:`aberrations` are refreshed.

		Parameters
		----------
		name : str
			A key of :attr:`parts`.
		strength : Sequence of float
			One value per winding of that part, uncalibrated.

		Returns
		-------
		None

		Raises
		------
		KeyError
			If the part does not exist.
		ValueError
			If the count does not match the part's windings.
		"""
		spec = self.parts[name]
		values = [float(v) for v in strength]
		if len(values) != len(spec['windings']):
			raise ValueError(f"Multipole {self.name!r} part {name!r} has {len(spec['windings'])} windings, "
							 f"got {len(values)} strengths.")
		spec['strength'] = values
		self._refresh_aberrations()

	def coefficients(self, integrated:bool=False) -> dict:
		r"""The body's summed normalized strengths :math:`C_n = K_n + iJ_n`.

		Parameters
		----------
		integrated : bool, optional
			Multiply by the effective length (a thin body's strengths are
			already integrated), by default False.

		Returns
		-------
		dict
			``{n: complex}`` for every order any winding drives.

		Raises
		------
		None
		"""
		out: dict = {}
		for spec in self.parts.values():
			for p, angle, value, cal in zip(spec['windings'], spec['angles'], spec['strength'], spec['calibration']):
				n = p // 2
				s = _calibrated(value, cal)
				c = s * xp.exp(-1j * n * xp.radians(angle))
				out[n] = out.get(n, 0j) + (-c if n == 1 else c)
		if integrated and self.effective_length > 0:
			out = {n: c * self.effective_length for n, c in out.items()}
		return out

	def _refresh_aberrations(self) -> None:
		r"""Write the sextupole to dodecapole as Krivanek terms on :attr:`aberrations`.

		A thin order-N multipole has the phase
		:math:`\chi = -k\,\mathrm{Re}(C_N w^N)/N!`, the form of
		:math:`C_{N-1,N}` written in position instead of pupil angle. Against
		:data:`MULTIPOLE_PUPIL_POWER` P that is
		:math:`C_{N-1,N} = (K_N - iJ_N)/((N-1)!\,P^N)`, from the integrated
		strengths. Lower orders are linear and live in the matrix.

		Returns
		-------
		None

		Raises
		------
		None
		"""
		from math import factorial
		terms = {}
		for n, c in self.coefficients(integrated=True).items():
			if n >= 3 and c != 0:
				terms[f'C{n - 1}{n}'] = complex(c.real, -c.imag) / (factorial(n - 1) * self.pupil_power**n)
		self.aberrations = _as_aberrations(terms or None)

	def _profile(self, s:xp.ndarray) -> xp.ndarray:
		"""The strength profile (f, f', f'', f''') at body depths ``s``.

		Parameters
		----------
		s : xp.ndarray
			Depths from the body's entrance (metres).

		Returns
		-------
		xp.ndarray
			Shape (4, len(s)); f = 1 and derivatives 0 for a hard edge.

		Raises
		------
		None
		"""
		s = xp.atleast_1d(xp.asarray(s, dtype=float))
		w = float(self.fringe)
		if w <= 0:
			return xp.vstack([xp.ones_like(s), xp.zeros_like(s), xp.zeros_like(s), xp.zeros_like(s)])
		total = float(self.length)
		ta = xp.clip(s / (2.0 * w), 0.0, 1.0)
		tb = xp.clip((total - s) / (2.0 * w), 0.0, 1.0)
		fa, a1, a2, a3 = _smoothstep_profile(ta)
		fb, b1, b2, b3 = _smoothstep_profile(tb)
		h = 2.0 * w
		a1, a2, a3 = a1 / h, a2 / h**2, a3 / h**3
		b1, b2, b3 = b1 / h, b2 / h**2, b3 / h**3
		return xp.vstack([fa * fb, a1 * fb - fa * b1, a2 * fb - 2.0 * a1 * b1 + fa * b2,
						  a3 * fb - 3.0 * a2 * b1 + 3.0 * a1 * b2 - fa * b3])

	def _equivalent_quadrapole(self, length:float, scale:float=1.0) -> 'Quadrapole':
		"""The single rotated quadrupole the summed quad windings make.

		Parameters
		----------
		length : float
			Its length (metres); 0 for the thin kick.
		scale : float, optional
			Profile factor on the strength, by default 1.

		Returns
		-------
		Quadrapole
			Strength :math:`\\sqrt{|C_2|}` (focusing x in its own frame),
			rotation :math:`-\\arg(C_2)/2`.

		Raises
		------
		None
		"""
		c2 = self.coefficients(integrated=self.effective_length <= 0).get(2, 0j) * scale
		return Quadrapole(length=length, strength=float(xp.sqrt(abs(c2))),
						  rotation=float(-xp.angle(c2) / 2.0) if c2 != 0 else 0.0)

	def _slices(self, depth:float) -> list:
		"""Slices (length, mid-depth) that cover the body to ``depth``.

		Parameters
		----------
		depth : float
			Metres into the body.

		Returns
		-------
		list of tuple
			Fine steps (w/16) through the soft-end zones, coarser in the
			body; one slice for a hard edge.

		Raises
		------
		None
		"""
		if depth <= 0:
			return []
		w = float(self.fringe)
		if w <= 0:
			return [(depth, depth / 2.0)]
		total = float(self.length)
		zone = min(2.0 * w, total / 2.0)
		nodes = xp.unique(xp.concatenate([xp.linspace(0.0, zone, 33), xp.linspace(zone, total - zone, 65),
										  xp.linspace(total - zone, total, 33)]))
		nodes = xp.concatenate([nodes[nodes < depth], [depth]])
		return [(float(b - a), float((a + b) / 2.0)) for a, b in zip(nodes[:-1], nodes[1:])]

	def _linear_coefficients(self, integrated:bool=False) -> dict:
		"""The body's dipole and quadrupole strengths alone: what its linear map is made of.

		Parameters
		----------
		integrated : bool, optional
			As :meth:`coefficients`, by default False.

		Returns
		-------
		dict
			``{n: complex}`` for n = 1, 2.

		Raises
		------
		None
		"""
		return {n: c for n, c in self.coefficients(integrated=integrated).items() if n <= 2}

	def _linear_matrix(self, depth:float=None) -> xp.ndarray:
		"""The 4x4 lab-frame linear matrix on (x, xt, y, yt) to ``depth``.

		Hard edge: the summed quadrupole is a rotated :class:`Quadrapole`, so
		its own exact body law. Soft ends: the linear field (strength profile,
		no fringe terms) tracked by RK4 on four unit rays; RK4 on a linear
		equation is itself a linear map, so this is exactly the map the
		tracked rays see.

		Parameters
		----------
		depth : float, optional
			Metres into the body, by default the whole body.

		Returns
		-------
		xp.ndarray
			Shape (4, 4).

		Raises
		------
		NotImplementedError
			For a soft-ended body shorter than its two edge zones (a Collins
			slab of it), which is not a uniform medium.
		"""
		depth = float(self.length) if depth is None else float(depth)
		idx = [columnByName(c) for c in ("x", "xt", "y", "yt")]
		if self.effective_length < 0:
			raise NotImplementedError(
				f"Multipole {self.name!r}: a soft-ended body is not a uniform medium and cannot be "
				"sliced. Propagate it with mode='hybrid' or 'fixed'.")
		if float(self.length) <= 0:
			return xp.asarray(self._equivalent_quadrapole(0.0).transfer_matrix())[xp.ix_(idx, idx)]
		if self.fringe <= 0:
			if depth <= 0:
				return xp.eye(4)
			return xp.asarray(self._equivalent_quadrapole(depth).transfer_matrix())[xp.ix_(idx, idx)]
		C = {n: c for n, c in self._linear_coefficients().items() if n == 2}
		unit = xp.eye(4)
		return self._track(unit, C, xp.ones(4), depth=depth, linear=True).T

	def _dipole_offsets(self) -> xp.ndarray:
		"""Exit offsets (x, xt, y, yt) of the axial ray from the summed dipole, through the quad body.

		Returns
		-------
		xp.ndarray
			Shape (4,). Hard edge: the integral of the remaining linear map
			applied to the dipole's kick per length (Simpson, 64 intervals);
			soft ends: the axial ray tracked through the linear field.

		Raises
		------
		None
		"""
		C = self._linear_coefficients(integrated=float(self.length) <= 0)
		c1 = C.get(1, 0j)
		if c1 == 0:
			return xp.zeros(4)
		kick = xp.asarray([0.0, -c1.real, 0.0, c1.imag])
		L = float(self.length)
		if L <= 0:
			return kick
		if self.fringe > 0:
			return self._track(xp.zeros((1, 4)), C, xp.ones(1), linear=True)[0]
		n = 64
		zs = xp.linspace(0.0, L, n + 1)
		wts = xp.ones(n + 1)
		wts[1:-1:2], wts[2:-1:2] = 4.0, 2.0
		wts = wts * (L / n) / 3.0
		M_L = self._linear_matrix(L)
		out = xp.zeros(4)
		for z, wt in zip(zs, wts):
			rest = M_L @ xp.linalg.inv(self._linear_matrix(z))		# from z to the exit
			out = out + wt * (rest @ kick)
		return out

	def transfer_matrix(self) -> xp.ndarray:
		"""The body's linear part: the summed quadrupole, and the summed dipole as an affine term.

		Like :class:`Dipole`, the constant steering cannot ride in the matrix,
		so it is stored on ``shift_*``/``tilt_*`` for
		:meth:`Element.propagate_ray` and :meth:`Element.affine_matrix`.

		Returns
		-------
		xp.ndarray
			The len(convention) x len(convention) matrix.

		Raises
		------
		NotImplementedError
			From :meth:`_linear_matrix`, for a sliced soft-ended body.
		"""
		M = fix_mat_dims(self._linear_matrix(), ["x", "xt", "y", "yt"])
		dx, dxt, dy, dyt = (float(v) for v in self._dipole_offsets())
		self.shift_x, self.tilt_x, self.shift_y, self.tilt_y = dx, dxt, dy, dyt
		return M

	def transfer_block(self, dz:float=None, axis:Literal['x','y']='x') -> xp.ndarray:
		"""Per-axis 2x2 block to depth ``dz``, for a body whose quad is not rolled.

		Parameters
		----------
		dz : float, optional
			Metres into the body; None is the whole body.
		axis : {'x', 'y'}, optional
			Transverse axis, by default 'x'.

		Returns
		-------
		xp.ndarray
			The 2x2 block.

		Raises
		------
		NotImplementedError
			If the summed quadrupole is rolled (it couples x and y), as for a
			rotated :class:`Quadrapole`.
		"""
		q = self._equivalent_quadrapole(0.0)
		if q.rotation and q.strength:
			raise NotImplementedError(
				f"Multipole {self.name or ''!r}: its quadrupole windings sum to a rolled quadrupole "
				f"(rotation={q.rotation:.4g} rad), which couples x and y: no per-axis block exists.")
		M = self._linear_matrix(dz)
		i = 0 if axis == 'x' else 2
		return M[i:i + 2, i:i + 2]

	def _rigidity_factor(self, rays:xp.ndarray) -> xp.ndarray:
		"""Each ray's 1/(1 + dp/p) against the mean energy of the rays entering.

		Parameters
		----------
		rays : xp.ndarray
			Rays, shape (n_rays, len(convention)).

		Returns
		-------
		xp.ndarray
			Shape (n_rays,); ones when the rays carry no energy.

		Raises
		------
		None
		"""
		E = rays[:, columnByName("E")]
		E0 = float(xp.mean(E))
		if E0 <= 0:
			return xp.ones(len(rays))
		dE = E - E0
		dp = dE / E0 * (E0 + _ELECTRON_REST_ENERGY_EV) / (E0 + 2.0 * _ELECTRON_REST_ENERGY_EV)
		return 1.0 / (1.0 + dp)

	def _track(self, state:xp.ndarray, C:dict, inv_p:xp.ndarray, depth:float=None,
			   linear:bool=False) -> xp.ndarray:
		"""Track (x, xt, y, yt) states through the field of strengths ``C``.

		Thin: one kick. Hard edge: Yoshida-4 drift-kick slices, as many as
		sea-prism takes (:math:`\\sqrt{|K_2|}h \\le 0.05`, at least 8). Soft
		ends: RK4 on the nodes of :meth:`_slices`, with the fringe fields
		unless ``linear``.

		Parameters
		----------
		state : xp.ndarray
			Shape (n, 4): x, xt, y, yt in the element's frame.
		C : dict
			``{n: complex}`` strengths (integrated if the body is thin).
		inv_p : xp.ndarray
			Shape (n,): each ray's 1/(1 + dp/p).
		depth : float, optional
			Metres into the body, by default all of it.
		linear : bool, optional
			Use the strength profile alone, no fringe terms, by default False.

		Returns
		-------
		xp.ndarray
			Shape (n, 4).

		Raises
		------
		None
		"""
		depth = float(self.length) if depth is None else float(depth)
		x, xt, y, yt = (xp.asarray(state[:, i], dtype=float) for i in range(4))
		if float(self.length) <= 0:
			bx, by, _ = multipole_field(x, y, C)
			return xp.stack([x, xt - by * inv_p, y, yt + bx * inv_p], axis=1)
		if self.fringe <= 0:
			w1 = -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0))
			w0 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
			drifts = (w0 / 2.0, (w0 + w1) / 2.0, (w0 + w1) / 2.0, w0 / 2.0)
			kicks = (w0, w1, w0)
			k2 = abs(self.coefficients().get(2, 0j))
			n = max(8, int(xp.ceil(depth * xp.sqrt(k2) / 0.05)) if k2 else 8)
			h = depth / n
			for _ in range(n):
				for i in range(4):
					x, y = x + drifts[i] * h * xt, y + drifts[i] * h * yt
					if i < 3:
						bx, by, _ = multipole_field(x, y, C)
						xt, yt = xt - kicks[i] * h * by * inv_p, yt + kicks[i] * h * bx * inv_p
			return xp.stack([x, xt, y, yt], axis=1)

		def rates(s, prof):
			"""d/ds of (x, xt, y, yt), paraxial, in the soft-ended field."""
			sx, sxt, sy, syt = s
			bx, by, bs = multipole_field(sx, sy, C, prof)
			return (sxt, (syt * bs - by) * inv_p, syt, (bx - sxt * bs) * inv_p)

		def profile(z):
			"""The profile at z, or f alone when linear."""
			p = self._profile(z)[:, 0]
			return (p[0], 0.0, 0.0, 0.0) if linear else p

		s = (x, xt, y, yt)
		for h, mid in self._slices(depth):
			a = mid - h / 2.0
			p0, pm, p1 = profile(a), profile(mid), profile(a + h)
			k1 = rates(s, p0)
			k2_ = rates([u + 0.5 * h * v for u, v in zip(s, k1)], pm)
			k3 = rates([u + 0.5 * h * v for u, v in zip(s, k2_)], pm)
			k4 = rates([u + h * v for u, v in zip(s, k3)], p1)
			s = tuple(u + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
					  for u, b1, b2, b3, b4 in zip(s, k1, k2_, k3, k4))
		return xp.stack(s, axis=1)

	def aberration_kick(self, r0:xp.ndarray):
		"""The part of the body's action that is not its linear map: tracked minus linear.

		Overrides :meth:`Element.aberration_kick`. Both terms are tracked on
		the same slices: the full field with each ray's own rigidity, less the
		linear field at the reference rigidity. Integration error in the linear
		part therefore cancels, and :meth:`Element.propagate_ray` adds the
		exact linear map (:meth:`transfer_matrix`) back, so a ray's result is
		the exact linear map plus the tracked remainder: orders 3 to 6, the
		soft-end fringe fields, and the energy dependence of every order.
		While :attr:`aberrations` is suspended, orders 3 and up are left out.

		Parameters
		----------
		r0 : xp.ndarray
			Rays entering, in the element's frame.

		Returns
		-------
		tuple of xp.ndarray or None
			(dx, dy, dxt, dyt), or None when the body adds nothing beyond its
			linear map (no order above 2, a hard edge, one energy).

		Raises
		------
		None
		"""
		rays = xp.asarray(r0, dtype=float)
		thin = float(self.length) <= 0
		C = self.coefficients(integrated=thin)
		if self.aberrations is None:
			C = {n: c for n, c in C.items() if n <= 2}
		C = {n: c for n, c in C.items() if c != 0}
		if not C:
			return None
		inv_p = self._rigidity_factor(rays)
		if self.fringe <= 0 and max(C) <= 2 and xp.all(inv_p == 1.0):
			return None
		state = rays[:, [columnByName(c) for c in ("x", "xt", "y", "yt")]]
		lin = {n: c for n, c in C.items() if n <= 2}
		diff = self._track(state, C, inv_p) - self._track(state, lin, xp.ones(len(rays)), linear=True)
		return diff[:, 0], diff[:, 2], diff[:, 1], diff[:, 3]

	def _scaled_segment(self):
		"""A body of quadrupole windings alone is a quadratic segment, as a thick quadrupole is.

		Returns
		-------
		tuple or None
			The equivalent :class:`Quadrapole`'s segment for a hard-edged,
			thick body whose only order is 2; None otherwise, so the body acts
			at its middle through :meth:`phase_shift`.

		Raises
		------
		NotImplementedError
			From :class:`Quadrapole` for a rolled quadrupole.
		"""
		C = self.coefficients()
		if self.effective_length > 0 and self.fringe <= 0 and set(n for n, c in C.items() if c) == {2}:
			return self._equivalent_quadrapole(self.length)._scaled_segment()
		return None

	def phase_shift(self, dimensions, wavelength:float, scaled:bool=False, s:float=1.0):
		r"""The body's wave screen: :math:`\chi = -k\,\mathrm{Re}\sum_n C_n w^n/n!`, at its middle.

		The dipole is the linear tilt, the quadrupole the saddle of the
		equivalent rotated :class:`Quadrapole` (its thick focal powers), and
		the sextupole and up are :attr:`aberrations`, through
		:meth:`aberrations.Aberrations.phase_at`, the function the ray kick is
		the gradient of.

		Parameters
		----------
		dimensions : Dimensions or tuple
			Transverse grid.
		wavelength : float
			Metres.
		scaled : bool, optional
			The scaled-frame contract, by default False.
		s : float, optional
			Scaled-frame scale, by default 1.

		Returns
		-------
		list or tuple
			As :meth:`Quadrapole.phase_shift`: the fixed program, or the
			scaled ``(powers, screen)``.

		Raises
		------
		NotImplementedError
			On the scaled path for a rolled quadrupole, as for
			:class:`Quadrapole`.
		"""
		from .waveoptics import transverse_coordinates, axis_components, linear_phase
		from .seashells import grid_of
		ny, nx, dy, dx = grid_of(dimensions)
		q = self._equivalent_quadrapole(float(self.effective_length) if self.effective_length > 0 else 0.0)
		P_x, P_y = q.focal_powers if q.strength else (0.0, 0.0)
		ox, oxt, oy, oyt = (float(v) for v in self._dipole_offsets())
		k = 2 * xp.pi / wavelength
		name = self.name or "multipole"
		if scaled:
			if q.rotation and (P_x or P_y):
				raise NotImplementedError(
					f"Multipole {self.name or ''!r}: its quadrupole windings sum to a rolled quadrupole; "
					"the scaled frame's per-axis curvature cannot represent it. Use mode='fixed'.")
			s_x, s_y = axis_components(s)
			chi = None
			if oxt or oyt:
				chi = linear_phase((ny, nx), s_x * dx, s_y * dy, wavelength, oxt, oyt)
			if self.aberrations:
				X, Y = transverse_coordinates((ny, nx), s_x * dx, s_y * dy)
				ab = self.aberrations.phase_at(X, Y, wavelength, self.pupil_power)
				chi = ab if chi is None else chi + ab
			screen = self._scaled_screen(chi, (ny, nx), dx, dy, s, name)
			return ((float(P_x), float(P_y)) if (P_x or P_y) else 0.0), screen
		X, Y = transverse_coordinates((ny, nx), dx, dy)
		chi = xp.zeros((ny, nx))
		if P_x or P_y:
			c, sn = float(xp.cos(q.rotation)), float(xp.sin(q.rotation))
			Xe, Ye = c * X + sn * Y, -sn * X + c * Y
			chi = chi - k * (P_x * Xe**2 + P_y * Ye**2) / 2
		if oxt or oyt:
			chi = chi + linear_phase((ny, nx), dx, dy, wavelength, oxt, oyt)
		if self.aberrations:
			chi = chi + self.aberrations.phase_at(X, Y, wavelength, self.pupil_power)
		return self._phase_program(dimensions, wavelength, chi if xp.any(chi) else None, name)


element_list = ["Element"] + [subclass.__name__ for subclass in Element.__subclasses__()]
