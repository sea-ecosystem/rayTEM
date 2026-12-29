import numpy as xp
from numpy.typing import ArrayLike
from typing import List

flag_gpu = False
import pickle
import sys,inspect,os,datetime,shutil

from .postprocessing import plot2D,findPlanes,zFromFractional,measureAtZ
from .elements import Element,Source,Drift,Lens,Dipole,Quadrapole,Rays,columnByName,Aperture,convention,_propagate_method_name,suspended_aberrations,SealedAttributes,AberrationScreen,_as_aberrations
from typing import Literal, Sequence
from .seashells import SEASerializable, new_provenance
from .axes import Axes

#: CLSID class prefix + serial stamped on every :class:`Microscope` (sea-sand
#: ``registries.db``: ``TWN`` = digital twin). A rayTEM column is a simulated
#: instrument, not an instrument, so it is a twin rather than a ``TEM`` -- the
#: distinction is what tells a reader which of the ecosystem's two
#: ``Microscope`` classes wrote a file, since the ``sea_type`` attribute alone
#: cannot. The serial is ``01`` rather than ``00``, which is reserved for the
#: class base; instance identity lives in the ID's date/time/random fields.
MICROSCOPE_CLSID = "TWN01"

from copy import deepcopy


def _stack_wavefields(planes, name="wavefield", markers=None):
	"""Stack a list of 2D wavefield Signals into one calibrated 3D wavefield Signal.

	Reads each per-plane wavefield and assembles a single ``(n_planes, ny, nx)``
	complex Signal whose z axis is unstructured (explicit per-plane positions) and
	whose transverse ``(x, y)`` calibration and wavelength are shared.

	Parameters
	----------
	planes : Sequence
		Per-plane wavefields (Signals or ``seashells._Wavefield`` fallbacks), all on
		the same transverse grid.
	name : str, optional
		Name for the stacked Signal, by default ``"wavefield"``.
	markers : Sequence[Mapping] or None, optional
		The column's section spans and element lines, stored on the stack as
		overlays bound to ``z`` (see :func:`seashells.make_wavefield_signal`).

	Returns
	-------
	Signal or seashells._Wavefield
		The stacked wavefield.

	Related
	-------
	seashells.make_wavefield_signal, seashells.read_wavefield
	"""
	from .seashells import read_wavefield, make_wavefield_signal
	datas=[] ; zs=[] ; dx=dy=wavelength=None
	for p in planes:
		d, dx, dy, wavelength, z = read_wavefield(p)
		datas.append(d) ; zs.append(z if z is not None else 0.0)
	stacked = xp.asarray(datas)
	return make_wavefield_signal(stacked, dx, dy, wavelength, z=xp.asarray(zs), name=name,
								 markers=markers)


def _stack_scaled_wavefields(planes, name="scaled wave", markers=None, mode=None):
	"""Stack per-plane scaled wavefields into one ``SignalSet`` with frame companions.

	Reads each scaled plane (reduced field U plus its ``s``/``R``/``τ``/``z``
	frame state) and assembles the Signal-backed result of a scaled-Fresnel run:
	the ``(n_planes, nη, nξ)`` U stack as main Signal with companion 1-D Signals
	``s(z)``, ``R(z)``, ``tau(z)`` sharing the unstructured plane-z axis — the
	same pattern as :func:`seashells.make_rays_signalset`.

	Parameters
	----------
	planes : Sequence
		Per-plane scaled wavefields (Signals or ``seashells._ScaledWavefield``
		fallbacks), all on the same ξ/η grid.
	name : str, optional
		Name for the SignalSet, by default ``"scaled wave"``.
	markers : Sequence[Mapping] or None, optional
		The column's markers, stored on U as overlays bound to ``plane_z``.
	mode : {"scaled", "hybrid"} or None, optional
		The propagation that produced the planes, recorded on U as
		``propagation_mode``.

	Returns
	-------
	SignalSet or None
		The stacked scaled-wave SignalSet, or ``None`` when sea_eco is absent
		(the per-plane list on ``._wave_scaled_planes`` remains usable).

	Related
	-------
	seashells.make_scaled_wave_signalset, seashells.read_scaled_wavefield
	"""
	from .seashells import read_scaled_wavefield, make_scaled_wave_signalset, scaled_frame_tag
	datas=[] ; ss=[] ; Rs=[] ; taus=[] ; zs=[] ; tags=[] ; dxi=deta=wavelength=None
	for p in planes:
		U, dxi, deta, wavelength, s, R, tau, z = read_scaled_wavefield(p)
		datas.append(U) ; ss.append(s) ; Rs.append(R) ; taus.append(tau)
		zs.append(z if z is not None else 0.0)
		tags.append(scaled_frame_tag(p))
	return make_scaled_wave_signalset(xp.asarray(datas), dxi, deta, wavelength,
									  s=ss, R=Rs, tau=taus, z=zs, tags=tags, name=name,
									  markers=markers, mode=mode)


def _as_rays(rays:Rays|ArrayLike, I:ArrayLike|None, R:ArrayLike|None) -> Rays:
	"""The stored ray result as a :class:`elements.Rays`, whatever form it is stored in.

	A traced column holds a ``Rays``; one reloaded from ``.sea`` holds the
	plain ``(n_planes, n_rays, 6)`` array beside its ``I``/``R`` arrays.
	Either way the display path needs the ``Rays`` view, which carries the
	intensity and rotation the frame conversion and plane search read.

	Parameters
	----------
	rays : elements.Rays or numpy.ndarray
		Stored rays, shape ``(n_planes, n_rays, len(convention))``.
	I : numpy.ndarray or None
		Per-plane, per-ray intensity, used when ``rays`` is a plain array.
	R : numpy.ndarray or None
		Per-plane, per-ray cumulative rotation (radians), likewise.

	Returns
	-------
	elements.Rays
		``rays`` itself, or a new wrapper over the array (no copy of the
		column is made).

	Raises
	------
	None
	"""
	if isinstance(rays, Rays):
		return rays
	return Rays(rays, R=0 if R is None else R, I_per_ray=1 if I is None else I)


def _ray_diagram_arrays(rays:Rays, axis:Literal['x','y']='x',
						frame:Literal['rotating','lab']='rotating') -> tuple:
	"""Every ray's transverse position per logged plane, as a ray diagram draws it.

	The data behind the overlaid-rays figure, computed the way
	:func:`postprocessing.plot2D` computes it: ``frame='rotating'`` converts
	through :meth:`elements.Rays.convert_to_rotating_reference_frame` (the
	frame plot2D always draws in), ``frame='lab'`` keeps the stored columns;
	and a ray whose intensity is zero at a plane is NaN there -- plot2D's
	``aperture_handling='ghosting'`` -- which, since an aperture never gives
	intensity back, is every plane from the one that blocked it on.

	Parameters
	----------
	rays : elements.Rays
		Stored rays (see :func:`_as_rays`).
	axis : {'x', 'y'}, optional
		Transverse coordinate to return, by default ``'x'``.
	frame : {'rotating', 'lab'}, optional
		Reference frame, by default ``'rotating'``.

	Returns
	-------
	tuple
		``(positions, z)``: positions shape ``(n_rays, n_planes)`` in metres
		(NaN where ghosted), and the ``n_planes`` plane positions in metres.

	Raises
	------
	ValueError
		If ``axis`` or ``frame`` is not one of the documented values.

	Related
	-------
	postprocessing.plot2D : The matplotlib figure this matches.
	seashells.make_ray_diagram_signal : Wraps the result.
	"""
	if axis not in ('x', 'y'):
		raise ValueError(f"axis must be 'x' or 'y', not {axis!r}.")
	if frame not in ('rotating', 'lab'):
		raise ValueError(f"frame must be 'rotating' (Larmor frame, as plot2D draws) or "
						 f"'lab' (the stored columns), not {frame!r}.")
	live = xp.asarray(rays.I_per_ray)
	if frame == 'rotating':
		rays = rays.convert_to_rotating_reference_frame()
	table = xp.asarray(rays)
	positions = xp.array(table[:, :, columnByName(axis)], dtype=float)
	positions[live <= 0] = xp.nan
	z = xp.array(table[:, 0, columnByName('z')], dtype=float)
	return positions.T, z


def _stored_plane_markers(rays:Rays, axis:Literal['x','y']='x') -> list:
	"""Diffraction and image planes of a stored ray trace, as plot2D finds and labels them.

	Runs :func:`postprocessing.findPlanes` on the rays being plotted and
	converts its fractional plane indices to metres with
	:func:`postprocessing.zFromFractional` -- exactly the overlay plot2D
	draws. Nothing is propagated and nothing is copied: the planes come from
	the stored trace, so a column bound to live hardware (whose backend cannot
	be deep-copied) is never touched.

	Parameters
	----------
	rays : elements.Rays
		Stored rays of a whole column (see :func:`_as_rays`).
	axis : {'x', 'y'}, optional
		Axis to search, by default ``'x'``.

	Returns
	-------
	list of dict
		``{"kind": "diff"|"image", "label", "z"}``, diffraction planes first,
		each in the order found.

	Raises
	------
	None

	Related
	-------
	postprocessing.plot2D : The figure whose plane overlay this reproduces.
	Microscope.conjugate_planes : The same planes from dedicated reference
		rays -- which needs a deep copy, so the display path does not use it.

	Notes
	-----
	findPlanes picks its reference pairs at the trace's **first** plane (rays
	there parallel to the axis, and rays leaving the axis), so it finds the
	planes conjugate to the column entrance only when the source launches
	such rays -- a grid with on-axis and zero-angle members does. A source
	without them yields no plane markers (and findPlanes prints its usual
	note), just as plot2D then draws none. A plane found exactly at the last
	logged plane is clamped inside the trace, as ``conjugate_planes`` does,
	rather than indexing past it.
	"""
	from .postprocessing import findPlanes, zFromFractional
	zs = xp.asarray(rays)[:, 0, columnByName('z')]
	found = findPlanes(rays, axis=axis)[axis]
	markers = []
	for family in ('diff', 'image'):
		for f, M, R in zip(found[family]['z'], found[family]['M'], found[family]['R']):
			z = float(zFromFractional(zs, min(float(f), len(zs) - 1 - 1e-9)))
			markers.append({"kind": family, "z": z,
							"label": _conjugate_plane_label(family, z, M, R)})
	return markers


def _conjugate_plane_label(family:Literal['diff','image'], z:float, M:float, R:float) -> str:
	"""Label a conjugate plane the way :func:`postprocessing.plot2D` annotates it.

	Same fields and rounding as plot2D's figure text -- family, z (m, three
	decimals), magnification ``M`` (three decimals) and rotation ``R``
	(degrees, one decimal) -- on one line, since a marker label is drawn
	along a line rather than as a block of text.

	Parameters
	----------
	family : {'diff', 'image'}
		Which conjugate family the plane belongs to.
	z : float
		Plane position (metres).
	M : float
		Magnification at the plane (camera length, m/rad, for ``diff``);
		NaN when it could not be measured.
	R : float
		Cumulative Larmor rotation at the plane (radians).

	Returns
	-------
	str
		e.g. ``"image @ z=0.188, M=-0.73, R=-5.4"``.

	Raises
	------
	None

	Related
	-------
	_stored_plane_markers : The caller; ``M`` and ``R`` come from
		:func:`postprocessing.findPlanes`.
	"""
	return (f"{family} @ z={xp.round(z, 3)}, M={xp.round(M, 3)}, "
			f"R={xp.round(R * 180 / xp.pi, 1)}")


#: Columns whose RMS widths the beam-envelope view shows, and each one's unit.
_ENVELOPE_COLUMNS = ("x", "y", "xt", "yt")
_ENVELOPE_UNITS = ("m", "m", "rad", "rad")


def _envelope_signal(beam, markers:Sequence[dict], source:str):
	"""Build the beam-envelope display Signal from a covariance beam.

	Shared by :meth:`MicroscopeSection.envelope_signal` and
	:meth:`Microscope.envelope_signal`, which differ only in the markers.

	Parameters
	----------
	beam : moments.CovarianceBeam
		The stored moments, viewed through ``covariance_beam``.
	markers : list of dict
		Marker requests from the caller's ``_display_markers``.
	source : str
		Name of the section or column.

	Returns
	-------
	Signal or seashells._DisplaySignal
		``[quantity, z]``: RMS ``sigma_x``, ``sigma_y`` (m) and ``sigma_xt``,
		``sigma_yt`` (rad) per plane.

	Raises
	------
	None

	Related
	-------
	moments.CovarianceBeam.sigma : Every row, clipped at zero before the root.
	postprocessing.beam_widths : The x/y rows, unclipped (they agree).
	seashells.make_envelope_signal : Wraps the rows.
	"""
	from .seashells import make_envelope_signal
	widths = xp.stack([beam.sigma(name) for name in _ENVELOPE_COLUMNS])
	return make_envelope_signal(widths, beam.z(), [f"sigma_{n}" for n in _ENVELOPE_COLUMNS],
								_ENVELOPE_UNITS, markers, source=source)


def _wave_cross_section_arrays(planes:Sequence) -> tuple:
	"""Compute the ``|ψ(x, y=0, z)|`` cross-section of a scaled-wave run.

	The wave analog of the geometric ray diagram: each logged plane is
	reconstructed to physical coordinates on its native grid (``Δx = |s|·Δξ``,
	so the pixel spans nm at the foci to µm at the detector), its centre row
	``|ψ(x, 0)|`` is normalized to its peak and resampled onto one common x
	axis -- 600 samples spanning the widest plane's grid.

	Parameters
	----------
	planes : Sequence
		Per-plane scaled wavefields (Signals or ``_ScaledWavefield`` fallbacks)
		from a scaled/hybrid run, in any z order.

	Returns
	-------
	tuple
		``(profile, z, x)``: ``profile`` shape ``(600, n_planes)`` -- x down
		the rows, z across, the orientation the figure is drawn in -- the
		plane positions ``z`` ascending (metres), and the common axis ``x``
		(metres, ``linspace(-half, half, 600)``).

	Raises
	------
	IndexError
		If ``planes`` is empty.

	Related
	-------
	Microscope.wave_cross_section_signal : Wraps this as a Signal.
	_scaled_wave_cross_section : Draws it.
	waveoptics.reconstruct_physical_wave : The per-plane reconstruction.

	Notes
	-----
	Planes are individually peak-normalized -- the result shows the beam's
	shape and envelope, not absolute intensity (which spans many orders of
	magnitude between a focus and the detector). A column built with finely
	subdivided drifts yields a smoother section (see
	``examples/04_scaledWave_basic_column.py``).
	"""
	from .seashells import read_scaled_wavefield
	from .waveoptics import reconstruct_physical_wave
	recon = []
	for p in planes:
		U, dxi, deta, lam, s, R, tau, z = read_scaled_wavefield(p)
		psi, dx, dy = reconstruct_physical_wave(U, dxi, deta, lam, s, R)
		recon.append((z if z is not None else 0.0, psi, dx))
	recon.sort(key=lambda r: r[0])
	zs = xp.array([r[0] for r in recon])
	n = recon[0][1].shape[1]
	half = max(abs(r[2]) * n / 2 for r in recon)
	x_common = xp.linspace(-half, half, 600)
	prof = xp.zeros((len(recon), x_common.size))
	for i, (z, psi, dx) in enumerate(recon):
		x = (xp.arange(n) - n // 2) * dx
		row = xp.abs(psi[psi.shape[0] // 2, :])
		prof[i] = xp.interp(x_common, x, row / row.max(), left=0, right=0)
	return prof.T, zs, x_common


def _scaled_wave_cross_section(signal, ax, title:str|None=None) -> None:
	"""Draw a wave cross-section display Signal into an axis.

	Renders :meth:`Microscope.wave_cross_section_signal` as a z–x
	pcolormesh, then its markers: element positions as white dashed lines
	with labels, crossover (focal) planes as cyan dotted lines and image
	planes as magenta dash-dot lines -- the same overlays the ray diagram
	carries. Everything drawn is read from the Signal (or its sea_eco-free
	fallback), so the figure and the data a renderer receives cannot drift.

	Parameters
	----------
	signal : Signal or seashells._DisplaySignal
		A cross-section from :meth:`Microscope.wave_cross_section_signal`:
		data ``[x, z]``, ``x`` uniform and symmetric about 0.
	ax : matplotlib axis
		Axis to draw into.
	title : str, optional
		Axis title, by default none.

	Returns
	-------
	None
		Draws into ``ax``.

	Raises
	------
	None

	Related
	-------
	Microscope.show : Calls this for ``kind='wave-scaled'/'wave-hybrid'``
		when no ``plane`` is selected.
	_wave_cross_section_arrays : Computes the data.
	seashells.read_display_signal : Reads the data and markers back.

	Notes
	-----
	The cell edges are rebuilt from the axes: z midpoints padded by 0.1 mm
	at each end, and ``x[0] = -half`` (stored exactly as the dimension
	offset) for the 601 x edges.
	"""
	from .seashells import read_display_signal
	data, axes, markers, _ = read_display_signal(signal)
	x, zs = xp.asarray(axes[0][1], dtype=float), xp.asarray(axes[1][1], dtype=float)
	half = -float(x[0])
	z_edges = xp.concatenate([[zs[0] - 1e-4], (zs[:-1] + zs[1:]) / 2, [zs[-1] + 1e-4]]) * 1e3
	x_edges = xp.linspace(-half, half, x.size + 1) * 1e6
	ax.pcolormesh(z_edges, x_edges, data, cmap="magma", shading="flat")
	ax.set_xlabel("z (mm)")
	ax.set_ylabel("x (µm)")
	for m in markers:
		if m["kind"] == "element":
			ax.axvline(m["z"] * 1e3, color="w", lw=0.6, ls="--", alpha=0.6)
			ax.text(m["z"] * 1e3, half * 1e6 * 0.95, m["label"], color="w", rotation=90,
					ha="right", va="top", fontsize=7)
	for m in markers:
		if m["kind"] == "crossover":
			ax.axvline(m["z"] * 1e3, color="cyan", lw=0.8, ls=":", alpha=0.9)
			ax.text(m["z"] * 1e3, -half * 1e6 * 0.95, "crossover", color="cyan",
					rotation=90, ha="right", va="bottom", fontsize=7)
	for m in markers:
		if m["kind"] == "image":
			ax.axvline(m["z"] * 1e3, color="magenta", lw=0.8, ls="-.", alpha=0.9)
			ax.text(m["z"] * 1e3, -half * 1e6 * 0.95, "image", color="magenta",
					rotation=90, ha="left", va="bottom", fontsize=7)
	if title:
		ax.set_title(title)


class MicroscopeSection(SealedAttributes, SEASerializable):
	"""MicroscopeSection class represents a portion of a microscope, and contains multiple Elements. propagation through a Section results in propagation through individual Elements.

		Parameters
		----------
		name : str, optional
			Name of the Section, by default ''
		elements : list
			ordered list of Element objects (or inheriting classes: Source, Drift, Lens, etc). each Element's "position" attribute is used to determine the position of the Element within the Section *OR* Drift Elements can be inserted to define the spacing. elements=[Source,Lens,Lens] (with each lens position defined) will insert Drifts as appropriate. elements=[Source,Drift,Lens,Drift,Lens] (without lens positions defined) will simply stack elements in order, with positions determined by all previous elements' thicknesses.
		position : float, optional
			The position of the Section along the z-axis, by default None
		ignoreLensThickness : bool, optional
			if set to True, all lenses are set to zero thickness??
		combine_drifts : bool, optional
			Whether :func:`repair` may merge adjacent unnamed Drifts into one,
			by default False: the element list is kept exactly as written.
			Propagation logs one plane per element, so a run of short drifts
			is how a caller asks for dense z sampling, and merging silently
			threw that away — it also let zero-length named markers absorb
			their neighboring gaps. Pass True for the old tidying behavior.
		"""

	#: How expert a view must be to show this section, 0 (the simplest) to 10
	#: (everything): a view shows what is at its level or lower. A DISPLAY
	#: setting -- nothing in propagation reads it. None (the default) is the
	#: schema's default, 1 for a section (:func:`schema.view_level_of`), and
	#: is not stored, so files written before it existed read unchanged.
	view_level = None

	def __init__(self, name:str='',
				 elements:ArrayLike=None, # list of Elements, or list of dicts
				 position:float=0., ignoreLensThickness=False,
				 combine_drifts:bool=False,
				 aberrations=None ) -> SEASerializable:
		self.name = name
		# Aberrations belonging to the SECTION as a whole (e.g. a measured
		# objective-doublet aberration no single lens owns). Applied as a thin
		# AberrationScreen at the section's exit, with the section's composite
		# focal power as the pupil scale. None means ideal, and costs nothing.
		self.aberrations = _as_aberrations(aberrations)
		#if isinstance(elements[0],dict):
		#	self.elements = []
		#else:
		self.elements = elements
		self.position = position
		self.ignoreLensThickness = ignoreLensThickness
		self.length = 0 #= self.position #xp.sum([e.length for e in self.elements])
		self.rays = None
		self.I = None		# per-plane, per-ray intensity (parallel to self.rays, not a ray coordinate)
		self.R = None		# per-plane, per-ray cumulative Larmor rotation (radians)
		self.mu = None					# per-plane mean state vector (beam-envelope mode)
		self.covariance_matrix = None	# per-plane covariance matrix (beam-envelope mode)
		self.wave = None				# per-plane complex wavefield Signal (wave-optics mode)
		self.wave_scaled = None			# per-plane scaled-Fresnel SignalSet (U + s/R/tau companions)
		self.wave_collins = None		# Collins-mode result: the wavefield at the run's end

		
		if self.elements is None or (self.elements)==0:
			return

		new = []
		for n,ele in enumerate(elements):
			#print("process element",n,"=",repr(ele))
			#print("self.length",self.length,"adding ele",ele.kind,ele.name,ele.position,ele.length)
			if ele.position is None:						# e.g. pass Lens(l1),Drift(l2),Lens(l3) --> Drift.position=l1, Drift.position=l1+l2
				#print("(no position, add to end)")
				ele._position = self.length
			# COMMENTING OUT GAP/OVERLAP HANDLING HERE, AND SWITCHING TO USING "repair" FUNCTION AT THE END
			# SANITY CHECK: gaps or overlaps: between this element's position and end of previous
			#dz = ele.position - self.length
			#tol = 1e-7 # Why a relatively loose 1e-7? float imprecision isn't this bad, but json reload is rounded
			# GAP, WITHIN TOLERANCE, LENGTHEN PREVIOUS ELEMENT
			#if 0 < dz < tol:
			#	new[-1].length += dz
			# GAP, OUT OF TOLERANCE, ADD DRIFT
			#if dz > tol:
			#	new.append( Drift(length=dz,position=ele.position-dz) )
			#	self.length += dz
			# OVERLAP, WITHIN TOLERANCE, SHORTEN PREVIOUS ELEMENT
			#if 0 > dz > -tol:
			#	new[-1].length += dz
			# OVERLAP, OUT OF TOLERANCE, RAISE A WARNING
			#if dz < -tol:
			#	print('WARNING: previous Element ('+str(elements[n-1])+') overlaps with specified Element position '+str(ele))
			new.append(ele)
			# SANITY CHECK: if there is an "overlap" between end of previous element and this element
			#if self.length > ele.position:
			#	dz = ele.position - self.length
			#if self.length-ele.position > 1e-7: # if length > position, but allows for float imprecision.
			#	print('WARNING: previous Element ('+str(elements[n-1])+') overlaps with specified Element position '+str(ele))
			if ignoreLensThickness and ele.kind in ['Thin lens','QLens','Thin quad','Quad']:
				continue
			#print("increment length by",getattr(ele,"length",0))
			self.length += getattr(ele,"length",0)
			#print("new length = ",self.length)
		self.elements = new

		repair(self, combine_drifts=combine_drifts)

	#####################################
    # region: Dunders
	
	def __delitem__(self,item):
		if isinstance(item,str):
			item = self.index(item)
		if self.elements[item-1].kind != "Drift":
			print("WARNING: unable to delete "+str(element)+" at "+str(index)+" (preceeding element must be a Drift???)")
		self.elements[item-1].length += getattr(self.elements[item],"length",0)
		del self.elements[item]

	# TWP 2025-11-05: allow indexing of the assembly by name: section["PL1"] should return the section by that name! see removed_private_instrument_tree/PRIVATE_INSTRUMENT/fine_PLs.py.
	# 2026-02-05: also allow slicing by name: section["sample":] should return a new section with all elements including and after "sample"
	# 2026-06-18: and slicing by z position: section[2.5:] should return a new section trimmed to z>=2.5?
	def __getitemOLD__(self, item):
		#print("section __getitem__",item)
		# REFERENCE TO SINGLE ITEMS
		if isinstance(item,str):	# convert "PL1" into an integer index
			#print("index lookup, single item")
			item = self.index(item)
		if isinstance(item,int):
			#print("simple index lookup, returning reference to element")
			return self.elements[item]
		# SLICES, POTENTIALLY MULTIPLE ITEMS, ALWAYS RETURN A COPY
		if isinstance(item,slice):	# convert "sample:" (which results in "item" being a slice) to an integer-indexed slice, e.g. slice(3,None,None)
			a,b,n=item.start,item.stop,item.step
			trim_first = 0 ; trim_last = 0
			a,b,n = [self.index(v) if isinstance(v,str) else v
					 for v in [a,b,n]] # convert "PL1:" to whatever the index is for PL1
			if isinstance(a,float):
				trim_first = a
				positions = xp.asarray([ e.position for e in self.elements ])
				a = xp.where(positions<a)[0][-1]
			#if isinstance(b,float): # TODO finish implementing
			#	trim_last = self.elements[b].length-
			#	b=int(np.ceil(b))
			item = slice(a,b,n)
		#print("returning copied slice")
		ret = self.copy().elements[item]
		if trim_first > 0:
			ret[0].length-=trim_first ; ret[0]._position+=trim_first
		#if trim_last > 0:	# TODO finish implementing
		p0 = ret[0].position
		for i,e in enumerate(ret):
			ret[i]._position -= p0		# shift all element positions so first is at zero

		if isinstance(ret,list):
			#print("CONSTRUCT NEW SECTION WITH\n",ret)
			return MicroscopeSection(name=self.name,elements=ret,position=self.position)
		return ret

	def __getitem__(self, item):
		# RETURN A REFERENCE TO A SINGLE ITEM, BY NAME OR INDEX
		if isinstance(item,str):	# convert "PL1" into an integer index
			#print("index lookup, single item")
			item = self.index(item)
		if isinstance(item,int):
			#print("simple index lookup, returning reference to element")
			return self.elements[item]
		# RETURN A COPY OF A SLICE (SUBSET OF ITEMS), BY NAME, INDEX, OR Z-LOCATION
		if isinstance(item,slice):
			# "sample:" --> a="sample",b=None,c=None. or "2.5:11.0" --> a=2.5,b=11.5,c=None.
			a,b,n=item.start,item.stop,item.step
			trim_first = 0 ; trim_last = 0
			positions = xp.asarray([ e.position for e in self.elements ])
			if isinstance(a,float):
				i = xp.where(positions<a)[0][-1] 	# index of last element which starts prior to z=a, i.e., spans across z=a
				trim_first = a-positions[i]			# we'll need to cut off dz from that element (e.pos=4.5, a=5, trim 0.5)
				a = i								# index slicing of self.elements will begin with the element spanning z=a
			if isinstance(b,float):
				i = xp.where(positions<b)[0][-1]
				trim_last = b-positions[i]
				b=i+1								# we want to include the element spanning z=b, hence +1
			if isinstance(a,str):
				a = self.index(a)
			if isinstance(b,str):
				b = self.index(b)
			item = slice(a,b,n)
		#print("returning copied slice")
		# DEEP COPY MYSELF, SLICE ELEMENTS, MAKE ADJUSTMENTS TO POSITIONS AND LENGTHS
		new = self.copy()
		new.elements = new.elements[item]		# list of elements, deeeeeep-copied (including copies of all elements)
		# front-side trimming: first element's length (if it was chopped midway), and positions of all elements (if a!=0)
		if trim_first > 0:
			new.elements[0].length-=trim_first			# trim first element
			new.elements[0]._position+=trim_first		# then "scoot it back" so it ends where it ended previously
		p0 = new.elements[0]._position
		for i,e in enumerate(new.elements):
			new.elements[i]._position -= p0		# shift all element positions so first is at zero
		if trim_last > 0:
			new.elements[-1].length-=trim_last
		# scoot ALL elements forwards so element 0 starts at 0
		p0 = new.elements[0].position
		for i,e in enumerate(new.elements):
			new.elements[i]._position -= p0		# shift all element positions so first is at zero
		# and finally, update new's length
		new.length = new.elements[-1].position+new.elements[-1].length
		return new

	def __setitem__(self, item, value): # TWP 2026-02-04: allow setting by assembly name or index. sec1[0]=sec2[0] should work
		if isinstance(item,str):
			names = [ e.name for e in self.elements ]
			item = names.index(item)
		self.elements[item] = value

	def __repr__(self):
		return self.tabulate()

	def tabulate(self,columns=None) -> str:
		if columns is None:
			columns = ['name', 'kind', 'position', 'length', 'strength', 'calibration']
		if self.elements is None:
			return ''
		else:
			reps = []
			for e in self.elements:
				reps.append([])
				values = [ getattr(e,c,"") for c in columns]
				for v in values:
					if isinstance(v,float):
						v=xp.round(v,7)
					v=str(v) ; v=v+" "*(8-len(v)) ; v=v[:8]
					reps[-1].append(v)
			columns = [c+" "*(8-len(c)) for c in columns ]
			columns = [ c[:8] for c in columns ]
			rows = [ " ".join(columns) ] + [ " ".join([str(v) for v in rep ]) for rep in reps ]
			return "\n".join(rows)
		
	def __str__(self):
		if self.name is None or self.name=='': name = 'Unamed'
		else: name = self.name
		return f'{name} (Section)'

	def __len__(self):
		return len(self.elements)


	# endregion
    #####################################

	#####################################
    # region: SEASerializable integration

	def _get_tree_html(self, recursive_level: List[str] = 0,
					   exclude_keys: List[str] = ['rays', 'I', 'R', 'mu', 'covariance_matrix', 'wave', 'wave_scaled'],
                       exclude_hidden: bool = True,
                       exclude_properties:bool = False,
                       promote_itterable_keys: List[str] = ['elements']
                       ) -> str:
		return super()._get_tree_html(recursive_level, 
                                     exclude_keys=exclude_keys, 
                                     exclude_hidden=exclude_hidden,
                                     exclude_properties=exclude_properties,
                                     promote_itterable_keys=promote_itterable_keys
                                     )

    # endregion
    #####################################

	# given a string for an element name, return the index of that element
	def index(self,item):
		names = [ e.name for e in self.elements ]
		return names.index(item)

	# TWP 2026-02-05 allow element insertion by index OR coordinate ("add a lens midway through this drift section at z=etc")
	def insert(self,index,element): # TODO bug: if we insert a huge drift ("big enough to fill the space") it's just a huge drift. we should update the length based on the space it'll fit. either here, or in Section.insert.
		if isinstance(index,int):				# basic list insertion: section.insert(0,newsurce) places newsource at the beginning
			if index == len(self.elements):
				self.length+=element.length
			self.elements.insert(index,element)
		else:									# coordinate-based insertion: section.insert(25.0,newlens) places newlens in drift that spans 25.0
			for i,ele in enumerate(self.elements): # "looking for element spanning 25.0: 5th element is a Drift which goes from 21.0 to 30.0"
				# inserted Source is ALWAYS first (idk where else you'd put one).
				# other inserted elements may only go inside a Drift (e.pos < z & e.pos+D.len > z & e.kind==Drift),
				if element.kind=="Source" or (ele.position<=index and ele.position+getattr(ele,"length",0)>index and ele.kind=="Drift"):
					#print("INSERTING ELEMENT",element.name,"AT",index,"(",ele,ele.position,ele.length,")","AT POSITION",i)
					elementlength=0 if self.ignoreLensThickness else getattr(element,"length",0)
					l1=index-ele.position ; l2=getattr(ele,"length",0)-elementlength-l1 # "this drift needs to be length 4.0, and we'll need another drift after the insertion"
					#print("PRE DRIFT",l1,"+ ELEMENT",element.length,"+ POST DRIFT",l2,"=",ele.length)
					self.elements[i].length=l1			# "shorten" initial drift
					element._position = index			# update new element's position
					self.elements.insert(i+1,element)	# add new element
					if l2>0:							# add following drift
						self.elements.insert(i+2,Drift(length=l2,position=index+elementlength))
					if l1==0:							# possible drift1 is length zero, so delete it
						del self.elements[i]
					break
			else:
				print("WARNING: unable to insert "+str(element)+" at "+str(index)+" (coordinate may be out of bounds, or non-drift element)")

	def append(self,element):
		self.insert(len(self.elements),element)

	def move_element(self,elementName,z=None,dz=None,allow_unsafe=False): # TODO are we still making the massive assumption that we're adjusting non-first non-last element positions?? are all edge cases handled?
		i=self.index(elementName)
		# always move by "dz". for a MicroscopeSection object, assume z is relative to beginning of the sectio
		if z is not None:
			dz = z-self.elements[i].position
		if i==0 and dz>0:	# 0th element, add preceeding drift, increment i to keep track. subsequent code will inflate Drift by dz
			self.elements.insert(0,Drift(position=0,length=0))
			i+=1
		elif i==0:
			raise NotImplementedError("MicroscopeSection.move_element does not yet support backwards movement of the 0th element")
		self.elements[i]._position+=dz			# element position is updated
		self.elements[i-1].length+=dz			# previous element is lengthened
		if self.elements[i-1].length < 0 and i>2 and self.elements[i-2].kind == "Drift": # edge case: if two drifts in a row, and one is shortened to below zero length, simply combine them
			self.elements[i-2].length += self.elements[i-1].length
			del self.elements[i-1] ; i-=1
		if i+1<len(self.elements):
			self.elements[i+1]._position+=dz	# subsequent element is also moved
			self.elements[i+1].length-=dz		# subsequent element is shortened
			if self.elements[i+1].length<0:		# another edge case: what if we push L1 past L2? intermediate drift is now negative
				if allow_unsafe:				# for now (TODO) simply scoot all subsequent elements out, and lengthen the section
					self.elements[i+1].length+=dz
					for ii,e in enumerate(self.elements):
						if ii<=i+1:
							continue
						e._position += dz
					self.length += dz
				else:
					print("ATTEMPTING TO MOVE",elementName,"by",dz)
					print(repr(self))
					raise NotImplementedError("MicroscopeSection.move_element far enough to create negative length Drift is currently poorly handled. try allow_unsafe=True to bypass this error IFOF you know what you're doing (this will scoot all elements out)")
		else: # IF THIS IS THE LAST ELEMENT:
			if dz<0: # append Drift element if elementName is moved forwards...
				self.elements.append(Drift(length=-dz,position=self.elements[i]._position+self.elements[i].length))
			else:	# or lengthen section (dangerous!) if elementName is moved backwards...
				if not allow_unsafe:
					raise NotImplementedError("MicroscopeSection.move_element in +z is unsafe for last element, as it lengthens the MicroscopeSection. No good solution to this is implemented. try allow_unsafe=True to bypass this error IFOF you know what you're doing (this will lengthen the section)")
				self.length += dz
		#print(repr(self))

	def wobble(self,r0,elementIndex,func,kwargName,valRange,numSteps):
		vals=xp.linspace(valRange[0],valRange[1],numSteps)
		results=[]
		for v in vals:
			self.elements[elementIndex]=func(**{kwargName:v})
			rf=self.propagate_ray(r0)
			results.append(rf[-1,:,:]) # indices are: point in scope, which ray, which value (x,xt,y,yt...)
		return results

	@property
	def named_positions(self):
		positions = {}
		for e in self.elements:
			if e.name is None:
				continue
			p = e.position
			l = 0 if e.kind=="Drift" else getattr(e,"length",0)
			positions[e.name] = p+l/2 # mark the *center* of each element, since that's the optical center of a lens?
		return positions

	# returns nthElement,nthRay,xythetaetc
	@property
	def focal_power(self) -> float:
		"""The section's composite focusing power ``1/f`` (1/metres).

		The ``-C`` entry of the section's accumulated rotating-frame transfer
		block: the power of the single thin lens that would produce the same
		angular response at the exit. It is the pupil scale the section-level
		:attr:`aberrations` are defined against.

		Returns
		-------
		float
			Composite power; 0 for a section of pure drifts.

		Raises
		------
		NotImplementedError
			If an element cannot provide a per-axis block (e.g. a rotated
			quadrupole).

		Related
		-------
		elements.Lens.focal_power : The single-element equivalent.
		aberrations : The consumer of this pupil scale.
		"""
		M = xp.eye(2)
		for ele in (self.elements or ()):
			M = xp.matmul(ele.transfer_block(), M)
		return float(-M[1, 0])

	def _propagation_elements(self) -> list:
		"""The element list every propagation loop walks, screens included.

		The stored :attr:`elements` plus, when the section carries
		:attr:`aberrations`, a transient zero-length
		:class:`elements.AberrationScreen` at the exit whose pupil scale is
		the section's composite :attr:`focal_power`. The screen is
		synthesized per call and never stored, so serialization sees only
		the declared geometry plus the section's own ``aberrations``.

		Returns
		-------
		list of Element
			The propagation order.

		Raises
		------
		None

		Related
		-------
		elements.AberrationScreen : The synthesized carrier.
		elements.suspended_aberrations : Detaching ``self.aberrations``
			makes this return the bare list, so ``apply_aberrations=False``
			reaches the section level too.
		"""
		els = list(self.elements or ())
		if self.aberrations:
			els.append(AberrationScreen(name=(self.name or 'section') + ' aberrations',
										aberrations=self.aberrations,
										pupil_power=self.focal_power))
		return els

	def propagate_ray(self, r0:xp.ndarray=None,
					   I0_per_ray:xp.ndarray=None, I0_per_plane:xp.ndarray=None,
					   I_initial:float=None, R0:xp.ndarray=None, z: float = None,
					   verbose=False, apply_aberrations:bool=True):
		"""Propagate rays through every element in the section, bottom-up.

		Intensity (``I``) and cumulative Larmor rotation (``R``) travel as separate
		parallel arrays rather than as ray coordinates; they are stored on
		``self.I`` / ``self.R`` alongside ``self.rays``. When chaining sections
		(see :meth:`Microscope.propagate_ray`) the exit ``I``/``R`` of one section
		seed ``I0``/``R0`` of the next so rotation and attenuation accumulate.

		Parameters
		----------
		r0 : xp.ndarray, optional
			Initial geometric ray table. If ``None`` and the first element is a
			``Source``, rays are generated from it; otherwise a ``UserWarning`` is raised.
		I0 : xp.ndarray, optional
			Per-ray intensity entering the section, shape ``(n_rays,)``. Defaults to ones.
		R0 : xp.ndarray, optional
			Per-ray cumulative rotation (radians) entering the section. Defaults to zeros.
		z : float, optional
			Position within an element to propagate to, by default ``None``.
		verbose : bool, optional
			Print per-element progress, by default ``False``.

		apply_aberrations : bool, optional
			Whether elements' :attr:`elements.Element.aberrations` act, by
			default True. ``False`` runs the same propagation with every
			element ideal, which is how an aberrated result is compared
			against its own unaberrated reference. Costs nothing when
			nothing is aberrated.
		Returns
		-------
		xp.ndarray
			Geometric rays, shape ``(n_planes, n_rays, len(convention))``. The
			matching intensity and rotation are on ``self.I`` / ``self.R``.

		Raises
		------
		UserWarning
			If ``r0`` is ``None`` and the first element is not a ``Source``.
		"""
		if not apply_aberrations:
			with suspended_aberrations(list(self.elements or ()) + [self]):
				return self.propagate_ray(r0=r0, I0_per_ray=I0_per_ray, I0_per_plane=I0_per_plane, I_initial=I_initial, R0=R0, z=z, verbose=verbose)
		#print("Section r0",r0)
		if r0 is None:
			if isinstance(self.elements[0], Source):
				r0 = self.elements[0].rays()
			else:
				raise UserWarning("First element is not a Source, and no r0 provided to propagate_ray. Please provide initial rays or ensure first element is a Source.")
		boundary_ray = None
		if isinstance(r0,Rays):
			if r0.boundary_ray.ndim == 3:
				boundary_ray = r0.boundary_ray[-1].copy()
			else:
				boundary_ray = r0.boundary_ray.copy()
			I0_per_ray = r0.I_per_ray if I0_per_ray is None else I0_per_ray
			I0_per_plane = r0.I_per_plane if I0_per_plane is None else I0_per_plane
			R0 = r0.R if R0 is None else R0
			r0 = xp.asarray(r0)
		n_rays = len(r0)
		if I0_per_ray is None:
			# Seed in AMPS, shared over the rays, so I.sum() is the current at
			# every plane and an aperture reduces it just by scaling. Sections
			# with no Source of their own inherit I0 from the previous section.
			current = getattr(self.elements[0], "beam_current", None)
			I0_per_ray = (xp.full(n_rays, float(current) / n_rays) if current is not None
				  else xp.ones(n_rays))
		if I0_per_plane is None:
			I0_per_plane = float(xp.sum(I0_per_ray))
		if I_initial is None:
			I_initial = I0_per_plane
		if R0 is None:
			R0 = xp.zeros(n_rays)
		planes = [Rays(r0,R=R0,I_per_ray=I0_per_ray,I_per_plane=I0_per_plane)]
		if boundary_ray is not None:
			planes[0].boundary_ray = boundary_ray
		for i,ele in enumerate(self._propagation_elements()):
			if verbose:
				print("propate:",ele.name,"@",ele.position,"x,y",xp.amax(planes[-1].x),xp.amax(planes[-1].y))
			# intensity/rotation are evaluated relative to the incoming rays; rotation
			# must follow propagate_ray so thick-lens self.larmor_rotation is already set.
			# The element is told the current ARRIVING at it, so Element.beam_current
			# can be a derived read rather than a second place a current is stated.
			# Recorded on the element, so it is saved with .I and .rays.
			ele._arriving_current = float(xp.sum(planes[-1].I_per_ray))
			result = ele.propagate_ray(planes[-1],z=z)
			result.boundary_ray = ele.propagate_ray(planes[-1].boundary_ray,z=z)
			if ele.kind == "Aperture":
				ix,ixt,iy,iyt = (columnByName(k) for k in ("x","xt","y","yt"))
				for r,k in enumerate((ix,iy)):
					extent = xp.abs(result.boundary_ray[r,k])
					limit = ele.open_extent(r) if hasattr(ele, "open_extent") else ele.radius
					if extent > limit:
						result.boundary_ray[r,[ix,ixt,iy,iyt]] *= limit/extent
				# An aperture's transmission is current the rays do not sample; it
				# scales what every later aperture's smooth fraction applies to.
				I_initial = I_initial * float(getattr(ele, "transmission", 1.0))
				result.I_per_plane = xp.minimum(planes[-1].I_per_plane,I_initial * ele.transmitted_fraction(planes[-1].rays))

			else:
				result.I_per_plane = planes[-1].I_per_plane
			#ele_ri[...,-2] += ele.position # TWP 2025/08/27 - do not add distance. drift already should update z
			#print(ele_ri.shape,r0.shape)
			if getattr(ele,"length",0) != 0 or ele.kind == "Aperture":
				planes.append(result)
				#zi.append( self.position+ele.position+getattr(ele,"length",0) )
			else:
				planes[-1] = result
		self.rays = Rays.stack(planes)
		self.I = self.rays.I_per_ray
		self.R = self.rays.R
		return self.rays

	def propagate_moments(self, mu0:xp.ndarray=None, Sigma0:xp.ndarray=None,
						   z: float = None, apply_aberrations:bool=True,
						   closure=None):
		"""Propagate beam moments (mean + covariance) through every element.

		The envelope-mode analog of :meth:`propagate_ray`: transports a mean state
		``mu`` and covariance ``Sigma`` element-by-element via
		:meth:`Element.propagate_moments`. Per-plane results are stored on
		``self.mu`` and ``self.covariance_matrix`` using the same append/replace
		logic as :meth:`propagate_ray` (a plane is logged after each finite-length
		element or aperture).

		Parameters
		----------
		mu0 : xp.ndarray, optional
			Initial mean state. If ``None`` and the first element is a ``Source``,
			it is seeded from :meth:`Source.moments`.
		Sigma0 : xp.ndarray, optional
			Initial covariance. Seeded from the ``Source`` when ``None``.
		z : float, optional
			Unused placeholder mirroring :meth:`propagate_ray`, by default ``None``.

		apply_aberrations : bool, optional
			Whether elements' :attr:`elements.Element.aberrations` act, by
			default True. ``False`` runs the same propagation with every
			element ideal, which is how an aberrated result is compared
			against its own unaberrated reference. Costs nothing when
			nothing is aberrated.
		closure : moments.MomentClosure, optional
			How moments above second order are supplied where a nonlinear
			element needs them, by default
			:class:`moments.GaussianMomentClosure`. Passed to every element,
			so the assumption in force is chosen once, at the call, rather
			than buried in the elements.
		Returns
		-------
		xp.ndarray
			Per-plane covariance matrices, shape
			``(n_planes, len(convention), len(convention))``. Means are on ``self.mu``.

		Raises
		------
		UserWarning
			If moments are not provided and the first element is not a ``Source``.
		"""
		if not apply_aberrations:
			with suspended_aberrations(list(self.elements or ()) + [self]):
				return self.propagate_moments(mu0, Sigma0, z=z, closure=closure)
		if mu0 is None or Sigma0 is None:
			if isinstance(self.elements[0], Source):
				mu0, Sigma0 = self.elements[0].moments()
			else:
				raise UserWarning("First element is not a Source, and no (mu0, Sigma0) provided to propagate_moments. Please provide initial moments or ensure first element is a Source.")
		mui=[mu0] ; Si=[Sigma0]
		for ele in self._propagation_elements():
			mu, S = ele.propagate_moments(mui[-1], Si[-1], closure=closure)
			if getattr(ele,"length",0) != 0 or ele.kind == "Aperture":
				mui.append(mu) ; Si.append(S)
			else:
				mui[-1]=mu ; Si[-1]=S
		from .seashells import make_covariance_signal
		self.mu = xp.asarray(mui)
		self.covariance_matrix = make_covariance_signal(xp.asarray(Si), self.mu[:, columnByName('z')],
														convention, name=(self.name or 'section') + ' covariance')
		return self.covariance_matrix

	@property
	def covariance_beam(self):
		"""The propagated moments as a :class:`moments.CovarianceBeam`.

		A **view** over ``self.mu`` and ``self.covariance_matrix``, not a
		second copy: the driver keeps storing exactly what it always stored,
		and this wraps it so the resolution quantities — rms widths,
		position-angle correlations, emittance, and the principal axes of the
		real-space and angular blocks — are available without every caller
		re-deriving them from raw matrix entries.

		Returns
		-------
		moments.CovarianceBeam or None
			The beam, or ``None`` when nothing has been propagated yet.

		Raises
		------
		None

		Related
		-------
		propagate_moments : Produces the state this wraps.
		moments.CovarianceBeam : What the quantities mean.

		Examples
		--------
		>>> section.propagate_moments()                    # doctest: +SKIP
		>>> section.covariance_beam.emittance('x')[-1]     # doctest: +SKIP
		"""
		from .seashells import as_ndarray
		from .moments import CovarianceBeam
		if self.mu is None or self.covariance_matrix is None:
			return None
		source = next((e for e in (self.elements or ()) if isinstance(e, Source)), None)
		return CovarianceBeam(self.mu, as_ndarray(self.covariance_matrix),
							  wavelength=getattr(source, "wavelength", None))

	def propagate_wave(self, wave0=None, mode:Literal['fixed','scaled','hybrid']='fixed',
					   s_min:float=1e-3, absorb:float=0.1,
				   crossover:Literal['flat','jump']='flat', rotate:bool=False,
					   apply_aberrations:bool=True):
		r"""Propagate a wavefield through every element in the section.

		The one wave-optics analog of :meth:`propagate_ray`, covering all three
		wave representations via ``mode`` (see :meth:`Element.propagate_wave`).
		Threads the wave element-by-element, logging a plane after each
		finite-length element or aperture (same append/replace logic as
		ray/moment propagation); on ``mode='hybrid'`` the interior frame-switch
		and crossover (focal) planes logged by the engine are inserted in z
		order as well.

		Results are stored by representation: ``mode='fixed'`` stacks the
		per-plane fields into a calibrated ``(n_planes, ny, nx)`` ``Signal`` on
		``self.wave``; ``'scaled'``/``'hybrid'`` stack the per-plane states
		into a ``SignalSet`` — U ``(n_planes, nη, nξ)`` plus companion
		``s(z)``/``R(z)``/``tau(z)`` (and ``frame``) Signals on the shared
		plane-z axis — on ``self.wave_scaled``.

		Parameters
		----------
		wave0 : Signal or seashells._Wavefield or seashells._ScaledWavefield, optional
			Initial wavefield in the representation matching ``mode``. If
			``None`` and the first element is a ``Source``, it is generated
			from :meth:`Source.wave` with the same ``mode``.
		mode : {'fixed', 'scaled', 'hybrid'}, optional
			Wave representation, by default ``'fixed'``.
		s_min : float, optional
			Backstop crossover guard for the scaled/hybrid paths, by default
			``1e-3``.

		apply_aberrations : bool, optional
			Whether elements' :attr:`elements.Element.aberrations` act, by
			default True. ``False`` runs the same propagation with every
			element ideal, which is how an aberrated result is compared
			against its own unaberrated reference. Costs nothing when
			nothing is aberrated.
		Returns
		-------
		Signal or SignalSet or None
			The stacked result (also stored on ``self.wave`` /
			``self.wave_scaled``). Per-plane states are kept on
			``self._wave_planes`` / ``self._wave_scaled_planes`` for chaining
			by :class:`Microscope` (and usable even when sea_eco is absent and
			the SignalSet is ``None``).

		Raises
		------
		UserWarning
			If ``wave0`` is ``None`` and the first element is not a ``Source``.
		ValueError
			``mode='scaled'`` only: a single frame reaching its ``s = 0``
			crossover (use ``mode='hybrid'`` to switch frames through it).
		"""
		if not apply_aberrations:
			with suspended_aberrations(list(self.elements or ()) + [self]):
				return self.propagate_wave(wave0, mode=mode, s_min=s_min, absorb=absorb,
										   crossover=crossover, rotate=rotate)
		if wave0 is None:
			if isinstance(self.elements[0], Source):
				wave0 = self.elements[0].wave(mode=mode)
			else:
				raise UserWarning("First element is not a Source, and no wave0 provided to propagate_wave. Please provide an initial wavefield or ensure first element is a Source.")
		fi=[wave0]
		for ele in self._propagation_elements():
			interior = [] if mode == 'hybrid' else None
			f = ele.propagate_wave(fi[-1], mode=mode, s_min=s_min, log=interior, absorb=absorb, crossover=crossover, rotate=rotate)
			if interior:
				fi.extend(interior)		# frame switches / crossover planes, in z order
			if getattr(ele,"length",0) != 0 or ele.kind == "Aperture":
				fi.append(f)
			else:
				fi[-1]=f
		# The stacks carry this section's span and elements as overlays bound
		# to their plane axis, placed in the result's z frame (its first plane).
		from .seashells import read_scaled_wavefield, read_wavefield
		if mode == 'fixed':
			self._wave_planes = fi
			self.wave = _stack_wavefields(fi, name=(self.name or 'section') + ' wave',
										  markers=self._display_markers(read_wavefield(fi[0])[4] or 0.0))
			return self.wave
		self._wave_scaled_planes = fi
		self.wave_scaled = _stack_scaled_wavefields(
			fi, name=(self.name or 'section') + ' scaled wave',
			markers=self._display_markers(read_scaled_wavefield(fi[0])[7] or 0.0))
		return self.wave_scaled

	@property
	def rays_signalset(self):
		"""A sea_eco ``SignalSet`` view of the traced rays (rays + I + R).

		A **property**, and deliberately not stored: it is a view built from
		``rays``/``I``/``R``, which are the storage. Rebuilding it costs a
		wrap; keeping a second copy in step with them costs correctness.

		Wraps the most recent ray-mode result (``self.rays``/``self.I``/``self.R``)
		as a calibrated ``SignalSet`` via the seashells seam, propagating first if
		needed. This is the Signal-backed container form of the ray result; the raw
		arrays remain the primary working representation.

		Returns
		-------
		SignalSet or None
			SignalSet of ``[rays, I, R]``; ``None`` if sea_eco is unavailable.

		Related
		-------
		seashells.make_rays_signalset : Builds the SignalSet.
		"""
		from .seashells import make_rays_signalset
		if self.rays is None:
			self.propagate_ray()
		return make_rays_signalset(self.rays, self.I, self.R, convention,
								   name=(self.name or 'section') + ' rays')

	def _display_markers(self, z0:float) -> list:
		"""The markers a display Signal of this section carries.

		A section knows its own extent and its own elements, so that is what
		it marks: one span for its z-range and one line per named element.
		Positions are placed in the **result's** z frame -- the section's
		element positions are relative to its start, and the stored result's
		first plane is that start, whether the section was propagated alone
		(z from 0) or inside a :class:`Microscope` (absolute z).

		Parameters
		----------
		z0 : float
			z of the stored result's first plane (metres).

		Returns
		-------
		list of dict
			``{"kind": "section", "label", "z0", "z1"}`` (omitted for a
			zero-length section) followed by ``{"kind": "element", "label",
			"z"}`` per entry of :attr:`named_positions` with a non-empty name.

		Raises
		------
		None

		Related
		-------
		Microscope._display_markers : The column-level counterpart, which
			adds conjugate planes.

		Notes
		-----
		No conjugate planes: a section does not know the optics upstream of
		it, so it cannot say where the column entrance's image and
		diffraction planes fall -- and running ``findPlanes`` on its own
		stored rays would pick reference pairs at the section's entrance,
		reporting planes of a different object (on the basic column it finds
		two "diffraction planes" in C and none in O). Use the
		:class:`Microscope` view and its markers for those.
		"""
		markers = []
		if self.length > 0:
			markers.append({"kind": "section", "label": self.name or "section",
							"z0": z0, "z1": z0 + self.length})
		markers += [{"kind": "element", "label": k, "z": z0 + z}
					for k, z in self.named_positions.items() if k]
		return markers

	def ray_diagram_signal(self, axis:Literal["x","y"]="x",
						   frame:Literal["rotating","lab"]="rotating"):
		"""This section's stored rays as a ray-diagram Signal, with markers.

		A **derived** view, built on every call and never stored: the stored
		``rays``/``I``/``R`` are the storage. Shape ``[ray, plane_z]``, values
		the transverse position (metres) of every ray at every plane the
		section logged, in the chosen frame; a ray an aperture blocked is NaN
		from that plane on. The section's span and its named elements travel
		as PLOT-8 annotations.

		Parameters
		----------
		axis : {'x', 'y'}, optional
			Transverse coordinate to show, by default ``'x'``.
		frame : {'rotating', 'lab'}, optional
			``'rotating'`` (default) converts to the Larmor frame exactly as
			:func:`postprocessing.plot2D` does; ``'lab'`` uses the stored
			columns.

		Returns
		-------
		Signal or seashells._DisplaySignal
			See :func:`seashells.make_ray_diagram_signal` for dimensions,
			units and metadata. The fallback is returned when sea_eco is
			absent.

		Raises
		------
		RuntimeError
			If no rays are stored -- this never propagates.
		ValueError
			If ``axis`` or ``frame`` is not one of the documented values.

		Related
		-------
		Microscope.ray_diagram_signal : The whole column, plus conjugate planes.
		_display_markers : What is marked, and why there are no conjugate planes.
		rays_signalset : The raw ray result as a SignalSet.

		Examples
		--------
		>>> scope.propagate_ray()                                # doctest: +SKIP
		>>> scope["O"].ray_diagram_signal().dimensions.get_names()  # doctest: +SKIP
		['ray', 'plane_z']
		"""
		from .seashells import make_ray_diagram_signal
		if self.rays is None:
			raise RuntimeError(f"section {self.name or '(unnamed)'!r} has no stored rays; call "
							   "propagate_ray() (on it or on its Microscope) first -- "
							   "ray_diagram_signal derives from the stored result and never "
							   "propagates.")
		positions, z = _ray_diagram_arrays(_as_rays(self.rays, self.I, self.R), axis, frame)
		return make_ray_diagram_signal(positions, z, self._display_markers(float(z[0])),
									   axis=axis, frame=frame, source=self.name or "section")

	def envelope_signal(self):
		"""This section's stored beam moments as an RMS-envelope Signal, with markers.

		A **derived** view of :attr:`covariance_matrix` (via
		:attr:`covariance_beam`), built on every call and never stored. Shape
		``[quantity, z]``: the RMS widths ``sigma_x``, ``sigma_y`` (m) and
		``sigma_xt``, ``sigma_yt`` (rad) at every plane the section logged.
		The section's span and its named elements travel as PLOT-8
		annotations.

		Returns
		-------
		Signal or seashells._DisplaySignal
			See :func:`seashells.make_envelope_signal`: the rows do not share
			a unit, so each row's unit is in metadata ``quantity_units``.

		Raises
		------
		RuntimeError
			If no moments are stored -- this never propagates.

		Related
		-------
		Microscope.envelope_signal : The whole column, plus conjugate planes.
		ray_diagram_signal : The ray-mode view with the same markers.

		Examples
		--------
		>>> scope.propagate_moments()                            # doctest: +SKIP
		>>> scope["O"].envelope_signal().data.shape[0]           # doctest: +SKIP
		4
		"""
		beam = self.covariance_beam
		if beam is None:
			raise RuntimeError(f"section {self.name or '(unnamed)'!r} has no stored moments; call "
							   "propagate_moments() (on it or on its Microscope) first -- "
							   "envelope_signal derives from the stored result and never "
							   "propagates.")
		return _envelope_signal(beam, self._display_markers(float(beam.z()[0])),
								self.name or "section")

	def propagate_wave_collins(self, wave0=None, apply_aberrations:bool=True):
		r"""Propagate a wavefield through the section in contracted Collins steps.

		Every run of linear elements between apertures is one Collins step
		(:class:`~pySEA.rayTEM.collins.CollinsTransfer`): the product of the
		elements' ray maps carries the wave across its lenses, drifts and
		crossovers at once; each aperture masks between runs.

		Parameters
		----------
		wave0 : Signal or seashells wavefield fallback, optional
			Initial wavefield in any representation. If ``None`` and the
			first element is a ``Source``, its fixed-grid wave is used.
		apply_aberrations : bool, optional
			``False`` suspends every element's aberrations for the run, so an
			aberrated section propagates as its ideal counterpart. By default
			True: each aberrated element ends a contracted run and is walked
			(its aberration where it acts, distributed through a thick body).

		Returns
		-------
		Signal or seashells._CollinsWavefield
			The wave at the section's exit, also stored on ``self.wave_collins``.

		Raises
		------
		UserWarning
			If ``wave0`` is ``None`` and the first element is not a ``Source``.
		NotImplementedError
			For an element with a supplied screen, or aberrated and off axis.

		Related
		-------
		Microscope.propagate_wave_collins : Across sections, between named elements.
		"""
		from .collins import CollinsTransfer
		elements = list(self._propagation_elements())
		if wave0 is None:
			if isinstance(self.elements[0], Source):
				wave0 = self.elements[0].wave(mode='fixed')
			else:
				raise UserWarning("First element is not a Source, and no wave0 provided to propagate_wave_collins.")
		with suspended_aberrations(elements + [self], not apply_aberrations):
			self.wave_collins = CollinsTransfer(elements).apply(wave0)
		return self.wave_collins

	def propagate(self, *args, kind:Literal["ray","rays","moments","envelope","covariance","wave","wave-scaled","wave_scaled","wave-hybrid","wave_hybrid","wave-collins","wave_collins"]="ray", **kwargs):
		"""Unified propagation dispatcher across the three modes.

		Routes to :meth:`propagate_ray`, :meth:`propagate_moments`, or
		:meth:`propagate_wave` according to ``kind``; all arguments are forwarded
		unchanged to the selected method.

		Parameters
		----------
		*args
			Positional arguments forwarded to the selected ``propagate_*`` method.
		kind : {'ray','rays','moments','envelope','covariance','wave'}, optional
			Propagation mode, by default ``'ray'``.
		**kwargs
			Keyword arguments forwarded to the selected ``propagate_*`` method.

		Returns
		-------
		object
			Whatever the selected ``propagate_*`` method returns.

		Raises
		------
		ValueError
			If ``kind`` is not a recognized propagation mode.
		"""
		method, forced = _propagate_method_name(kind)
		return getattr(self, method)(*args, **{**kwargs, **forced})

		#Include the initial ray. #TODO: Add conditional if source is included
		#ri = xp.append(r0[:,None,:], ri, axis=1)
		#return ri

	#@property
	#def rays(self):
	#	if self._rays is None:
	#		self.propagate_ray()
	#	return self._rays

	#@property
	#def planes(self):
	#	if self._planes is None:
	#

	def show(self,filename=None,title=None,ylims=None,zlims=None,regenerate=True,plt_ax=None):
		if self.rays is None or regenerate:
			r1 = self.propagate_ray()
		plot2D(self.rays,zpts = self.named_positions, filename=filename ,title=title, ylims=ylims,xlims=zlims,plt_ax=plt_ax)

	def validate_schema(self,strict=True):
		"""Validate this section's element names against the column naming schema.

		Parameters
		----------
		strict : bool or str, optional
			``True`` raises :class:`~pySEA.rayTEM.schema.SchemaError` on any
			violation, ``"warn"`` emits a :class:`UserWarning`, ``False``
			reports silently, by default True.

		Returns
		-------
		pySEA.rayTEM.schema.SchemaReport
			Findings for this section.

		See Also
		--------
		pySEA.rayTEM.schema.validate_section : The underlying check.
		pySEA.rayTEM.schema.describe_schema : The vocabulary to name against.
		"""
		from .schema import validate_section
		return validate_section(self,strict=strict)

	#def save(self,filename):
	#	with open(filename+".pkl",'wb') as f:
	#		pickle.dump(self,f)

	def copy(self):
		return deepcopy(self)
		#print(self,self.elements)
		elements = [ e.copy() for e in self.elements ]
		dic = self.__dict__ ; dic["elements"]=elements
		allowed_kwargs = inspect.signature(MicroscopeSection).parameters.keys() # infer allowed kwargs from function itself, and filter down to only those.
		dic = { k:v for k,v in dic.items() if k in allowed_kwargs } # e.g., Source doesn't accept "length" even though it technically has one
		#print("creating copy with dic",dic)
		#print("elem0 ids",id(elements[0]),id(self.elements[0]))
		return MicroscopeSection(**dic)


class Microscope(SealedAttributes, SEASerializable):
	"""Microscope class represents a whole microscope, and is comprised of multiple MicroscopeSections. propagation through a Microscope results in propagation through individual MicroscopeSections

		Parameters
		----------
		name : str, optional
			Name of the Section, by default ''
		sections : list
			ordered list of MicroscopeSection objects. each Sections "position" attribute is used to determine the position of the Section within the Microscope. sections=[Section1,Section2] will append Drifts to Sections appropriate to ensure spacing is correct.
		axes : Axes, optional
			The column's stated axes (:class:`pySEA.rayTEM.axes.Axes`): named 2x2 frames relative to the primary axis, by default the corrector alone. The rays are traced in the primary axis. See sea-pearl's scope-map schema, SM-7.

		Attributes
		----------
		axes : Axes
			As given. The operational microscope (sea-pearl) carries its own; the two should agree where both state an axis.
		"""

	def __init__(self, name:str='',
				 sections:ArrayLike=None,
				 axes:Axes|None=None ) -> SEASerializable:
		self.name = name
		self.sections = sections
		self.axes = axes if axes is not None else Axes()	# the column's stated frames; the rays are traced in the primary one
		self.Provenance = new_provenance(MICROSCOPE_CLSID)	# what this column IS, in sea-sand's vocabulary: a digital twin (Provenance.Self). None when sea_eco is absent.
		self.rays = None ; self._planes = None
		self.I = None ; self.R = None		# per-plane, per-ray intensity and cumulative rotation (parallel to self.rays)
		self.mu = None ; self.covariance_matrix = None	# beam-envelope mode results
		self.wave = None								# wave-optics mode result (complex wavefield Signal)
		self.wave_scaled = None							# scaled-Fresnel mode result (SignalSet: U + s/R/tau)
		self.wave_physical = None						# the scaled result on the physical detector grid (Signal z, y, x in metres; an analysis of wave_scaled)
		self.wave_collins = None		# Collins-mode result: the wavefield at the run's end
		self.crossovers = None							# focal planes the hybrid wave run's own frame crossed: the conjugate family its seed belongs to (diffraction/back-focal for the usual flat seed)
		self.image_planes = None						# {'x': ndarray, 'y': ndarray} -- the image family, logged by the hybrid run even though the frame never crosses it
		self.diffraction_planes = None					# {'x': ndarray, 'y': ndarray} -- the diffraction family, per axis (astigmatic optics differ between axes)
		if self.sections is not None and len(self.sections)>1: # check if consecutive sections are correct length. if not, insert drift at tail of first one
			for s,s2 in zip(self.sections[:-1],self.sections[1:]):
				dz = s2.position-(s.position+s.length)
				#if 0 < dz < 1e-7:
				#	print("FLOAT INTOLERANT GAP IGNORED")
				if dz > 1e-7: # Why a relatively loose 1e-7? float imprecision isn't this bad, but json reload is rounded
					#print("ADDING DRIFT OF LENGTH",dz,"BETWEEN",s,"AND",s2)
					dz = s2.position-(s.position+s.length)
					s.insert( len(s.elements) , Drift(position = s.length, length = dz ) )
				if s2.position==0:
					s2.position = s.position+s.length

	################
    # region: Dunder
	
	# DISCUSSION: when do we return a reference to the section or element, and when do we return a copy?
	# I think for singular elements/sections, we should return a reference:
	# 'Microscope["PL1"].strength = newval' should update
	# and we for sub-chunks of the microscope, we should return a copy:
	# 'Microscope[:"PL1"]' is required to edit the 3rd section of CLs/OLs/PLs, so the "edited" version should be a full copy
	def __getitemOLD__(self, item):
		#print("microscope __getitem__",item)
		# SINGLE ELEMENT OR SECTION
		# string passed (e.g., name of section or element), "PL1" or "PLs", convert to indices
		if isinstance(item,str):
			#print("index lookup from stringf")
			item = self.index(item)
		# single item specified: "PL1" or "PLs"
		if isinstance(item,int): # microscope["PLs"] will find index of section, and return that section
			#print("simple index, return reference to section")
			return self.sections[item]
		if isinstance(item,tuple): # microscope["PL1"] finds the element inside a section (indexOfPLss,indexOfPL1WithinPLs)
			#print("tuple, return single element")
			return self.sections[item[0]].elements[item[1]]
		# POTENTIALLY MULTIPLE ITEMS: '"OLs":', or '"sample":' or '3:'
		if isinstance(item,slice):	# convert "sample:" (which results in "item" being a slice) to an integer-indexed slice, e.g. slice(3,None,None)
			a,b,n=item.start,item.stop,item.step
			a,b,n=[ self.index(v) if isinstance(v,str) else v for v in [a,b,n] ]
			if False not in [ v is None or isinstance(v,int) for v in [a,b,n] ]: #False if tuple, i.e., these are just ints
				item = slice(a,b,n)
				ret = self.copy().sections[item] # ALWAYS MAKE A COPY
				# SINGLE SECTION, RETURN REFERENCE
				#if isinstance(ret,int):			# microscope["PLs"] will find index of section, and return that section
				#	return ret
				# GROUP OF SECTIONS, RETURN COPY
				#if isinstance(ret,list):		# microscope["OLs":] will return list of sections OLs,DQCM,PLs, etc, so form into a new Microscope
				#print("all int or none, simple slice, return new microscope with copied sections")
				return Microscope(name=self.name,sections=ret)

			if isinstance(a,float):
				positions = xp.asarray([ s.position for s in self.sections ])
				j = xp.where(positions<a)[0][-1]
				a = (j,a-positions[j]) # "slice the nth section to coordinated x.yz, relative to the beginning of that section
			#if isinstance(b,float): # TODO finish implementing
			#	trim_last = self.elements[b].length-
			#	b=int(np.ceil(b))

			# ONE OR MORE SECTIONS IS SLICED: ':"PL1"' includes preceeding sections AND a portion of the PLs section
			# microscope["sample":] should return a Microscope containing the sections/elements starting at "sample". if section "OLs" contains "sample", the returned Microscope should contain OLs, plus subsequent sections (e.g. DQCM and PLs), and the OLs section should only contain elements from "sample" and beyond
			a1,b1,n1 = [ v[0] if isinstance(v,tuple) else v for v in [a,b,n] ]
			if isinstance(b,(tuple,list)) and b[1]>0:
				b1+=1

			# TRIM LIST OF SECTIONS
			#print("needs trimmed copy")
			ret = self.copy().sections[slice(a1,b1,n1)]
			#print(ret,self.copy())
			# TODO what if we do: "PL1:PL3", these are inside the same section, we ought to check if a1==b1
			# TRIM FIRST SECTION'S ELEMENTS
			if isinstance(a,tuple) and a[1]>0:
				ret[0].elements = ret[0].elements[a[1]:]
				p0 = ret[0].elements[0].position			# now-first element's position
				for i,e in enumerate(ret[0].elements):
					ret[0].elements[i]._position -= p0		# shift all element positions so first is at zero
				ret[0].length -= p0							# update section length
				p1 = ret[0].position						# now-first section's position
				for i,s in enumerate(ret):					# shift so first section starts at 0
					ret[i].position -= p1					# shift all sections so first is at zero
					if i>0:									# subsequent sections ALSO need to be brought forwards by the the shortening of
						ret[i].position -= p0
			# TRIM LAST SECTION'S ELEMENTS
			if isinstance(b,tuple) and b[1]<len(ret[-1].elements):
				ret[-1]=ret[-1][:b[1]]						# trim last section's elements
				ret[-1].length = ret[-1][-1].position + ret[-1][-1].length # update last section's length

			return Microscope(name=self.name,sections=ret)

	# indexable names (via getitem below) consists of: section names, or element names within any section
	def keys(self):
		kys = [ s.name for s in self.sections ] +\
			sum([ [ e.name for e in s.elements ] for s in self.sections ] , [] )
		kys = [ k for k in kys if k is not None and len(k)>0 ]
		return kys

	def __getitem__(self, item):
		# RETURN A REFERENCE TO A SINGLE ITEM (SECTION OR ELEMENT), BY NAME OR INDEX
		if isinstance(item,str):	# convert "PL1" into an integer index
			item = self.index(item)							# tuple (indexOfSection,indexOfElementInThatSection)
		if isinstance(item,tuple):
			return self.sections[item[0]].elements[item[1]]
		if isinstance(item,int):
			return self.sections[item]
		# RETURN A COPY OF A SLICE (SUBSET OF ITEMS), BY NAME, INDEX, OR Z-LOCATION
		if isinstance(item,slice):
			# "sample:" --> a="sample",b=None,c=None. or "2.5:11.0" --> a=2.5,b=11.5,c=None.
			a,b,n=item.start,item.stop,item.step
			trim_first = 0 ; trim_last = 0
			positions = xp.asarray([ s.position for s in self.sections ])
			if isinstance(a,float):
				i = xp.where(positions<a)[0][-1] 	# index of last section which starts prior to z=a, i.e., spans across z=a
				trim_first = a-positions[i]			# we'll need to cut off dz from that section (s.pos=4.5, a=5, trim 0.5)
				a = i								# index slicing of self.sections will begin with the section spanning z=a
			if isinstance(b,float):
				i = xp.where(positions<b)[0][-1]
				trim_last = b-positions[i]
				b=i+1								# we want to include the section spanning z=b, hence +1
			if isinstance(a,str):
				a = self.index(a)					# may be a tuple! be careful
			if isinstance(b,str):
				b = self.index(b)
			# since self.index(namedElement) might be a tuple (sectionIndex,elementIndex), we need to filter to section indices
			a1,b1,n1 = [ v[0] if isinstance(v,tuple) else v for v in [a,b,n] ]
			if isinstance(b,tuple) and b[1]>0: # retain the named stop's section so its preceding elements can be included
				b1 += 1
			item = slice(a1,b1,n1)
		# DEEP COPY MYSELF, SLICE SECTIONS, MAKE ADJUSTMENTS TO POSITIONS AND LENGTHS
		new = self.copy()
		new.sections = new.sections[item]		# list of sections, deeeeeep-copied (including copies of all sections/elements)
		# front side trimming by index: hand off to section trimming
		if isinstance(a,tuple):
			l1 = new.sections[0].length
			new.sections[0] = new.sections[0][a[1]:]
			new.sections[0].position += l1-new.sections[0].length # then "scoot it back" so it ends where it ended previously
		# front-side trimming by z_position: hand off to section trimming
		if trim_first > 0:
			new.sections[0] = new.sections[0][trim_first:]	# let MicroscopeSection.__getattr__ handle section trimming
			new.sections[0].position+=trim_first		# then "scoot it back" so it ends where it ended previously
		if isinstance(b,tuple) and b[1]<len(new.sections[-1].elements): # trim the retained section at the named stop
			new.sections[-1] = new.sections[-1][:b[1]]
		p0 = new.sections[0].position
		for i,s in enumerate(new.sections):
			new.sections[i].position -= p0		# shift all sections positions so first is at zero
		if trim_last > 0:
			new.sections[-1] = new.sections[-1][:trim_last]	# let MicroscopeSection.__getattr__ handle section trimming
		# scoot ALL sections forwards so section 0 starts at 0
		p0 = new.sections[0].position
		for i,s in enumerate(new.sections):
			new.sections[i].position -= p0		# shift all section positions so first is at zero
		# and finally, update new's length
		new.length = new.sections[-1].position+new.sections[-1].length
		return new

	def __repr__(self):
		return self.tabulate()

	def tabulate(self,columns=None) -> str:
		strings = []
		for s in self.sections:
			header = "Section: "+s.name+" @ "+str(s.position)+" , length="+str(s.length)
			#if self.print_fancy:
			#	print(header)
			strings.append( header )
			strings.append( s.tabulate(columns=columns) )
		#if self.print_fancy:
		#	return ''
		return "\n".join(strings)
		
	def __str__(self):
		if self.name is None or self.name=='': name = 'Unamed'
		else: name = self.name
		return f'{name} (Section)'

	# endregion
    ################

	@property
	def beam_current(self) -> float:
		"""Current leaving the column, in **amps**.

		Derived, not stated: :attr:`elements.Source.beam_current` is the only
		place a current is declared, and :meth:`propagate_ray` shares it over
		the rays so that ``I`` carries amps per ray. Every element that
		attenuates — an :class:`elements.Aperture` cropping the beam — scales
		those values through
		:meth:`elements.Element.apply_intensity`, so this is what survives to
		the exit.

		Returns
		-------
		float
			Current in amps. Propagates first if the rays have not been traced.

		Raises
		------
		None

		Related
		-------
		elements.Source.beam_current : Where the amps come from.
		elements.Aperture.apply_intensity : What takes them away.
		current_at : The same quantity part-way down the column.

		Notes
		-----
		The wave path does not carry this yet. A mask that changes ``|psi|``
		changes the current in exactly the same way, and the natural definition
		there is the integral of ``|psi|^2`` over the plane, scaled to the
		source's current — but nothing computes it today.

		Examples
		--------
		>>> scope.beam_current                          # doctest: +SKIP
		2.25e-11
		"""
		if self.rays is None:
			self.propagate_ray()
		return float(xp.sum(self.I[-1]))

	def current_at(self, plane:int=-1) -> float:
		"""Current at one logged plane, in amps.

		Parameters
		----------
		plane : int, optional
			Index into the logged planes, by default -1 (the exit).

		Returns
		-------
		float
			Current in amps.

		Raises
		------
		IndexError
			If ``plane`` is out of range.

		Related
		-------
		beam_current : The exit value.

		Notes
		-----
		Planes are logged per element, so this indexes the column's elements
		rather than an arbitrary z. Use it to see *where* an aperture took the
		current away.

		Examples
		--------
		>>> [scope.current_at(i) for i in range(4)]     # doctest: +SKIP
		"""
		if self.rays is None:
			self.propagate_ray()
		return float(xp.sum(self.I[plane]))

	def _wave_flux(self, plane:int) -> float:
		r"""Integrated :math:`|\psi|^2` at one logged wave plane.

		The quantity a current is proportional to. On the scaled path the
		factorization :math:`\psi = s^{-1}U(x/s)` makes
		:math:`\int|\psi|^2\,dA = \int|U|^2\,d\xi\,d\eta`, so summing over the
		scaled grid is already the physical flux — no reconstruction needed,
		and it is conserved by free propagation whatever the frame does.

		Parameters
		----------
		plane : int
			Index into the logged wave planes.

		Returns
		-------
		float
			The integral, in arbitrary units — only ratios of it are used.

		Raises
		------
		IndexError
			If ``plane`` is out of range.

		Related
		-------
		wave_current_at : Turns a ratio of these into amps.
		"""
		from .seashells import read_scaled_wavefield, read_wavefield
		if getattr(self, "_wave_scaled_planes", None):
			U, dxi, deta, lam, s, R, tau, z = read_scaled_wavefield(
				self._wave_scaled_planes[plane])
			return float(xp.sum(xp.abs(xp.asarray(U))**2) * abs(dxi) * abs(deta))
		data, dx, dy, wavelength, z = read_wavefield(self.wave[plane])
		return float(xp.sum(xp.abs(xp.asarray(data))**2) * abs(dx) * abs(dy))

	def wave_current_at(self, plane:int=-1) -> float:
		"""Current carried by the propagated **wave** at one plane, in amps.

		The wave counterpart of :meth:`current_at`. Where the ray path tracks
		amps in ``I`` and lets apertures scale them, the wave already carries
		the information in its own amplitude: anything that multiplies
		:math:`\\psi` by a modulus below 1 — an aperture, or a supplied
		absorbing screen — reduces :math:`\\int|\\psi|^2` by exactly that much.
		So this is a ratio against the source plane, scaled by the one place a
		current is stated.

		Parameters
		----------
		plane : int, optional
			Index into the logged wave planes, by default -1 (the exit).

		Returns
		-------
		float
			Current in amps.

		Raises
		------
		RuntimeError
			If no wave has been propagated, or the column has no ``Source`` to
			take a current from.
		IndexError
			If ``plane`` is out of range.

		Related
		-------
		current_at : The ray-path counterpart.
		elements.Source.beam_current : The only place a current is stated.

		Notes
		-----
		A **ratio**, deliberately: the source's wavefunction is not normalized
		to carry amps, and renormalizing it would change every amplitude the
		wave tests compare. Taking the ratio leaves the wave untouched and is
		exact, because free propagation conserves the integral — verified to
		1.0000 through a two-drift column.

		Examples
		--------
		>>> scope.wave_current_at()                     # doctest: +SKIP
		2.45e-10
		"""
		if not getattr(self, "_wave_scaled_planes", None) and self.wave is None:
			raise RuntimeError("no wave has been propagated; call propagate_wave() first.")
		source = next((e for sec in (self.sections or ())
					   for e in (sec.elements or ()) if isinstance(e, Source)), None)
		if source is None:
			raise RuntimeError("this column has no Source, so no current is stated; "
							   "wave_current_at has nothing to scale by.")
		start = self._wave_flux(0)
		if start == 0:
			raise RuntimeError("the source plane carries no intensity, so the wave "
							   "current is undefined.")
		return float(source.beam_current * self._wave_flux(plane) / start)

	@property
	def wave_current(self) -> float:
		"""Current the **wave** carries out of the column, in amps.

		Returns
		-------
		float
			Current in amps at the last logged wave plane.

		Raises
		------
		RuntimeError
			If no wave has been propagated, or there is no ``Source``.

		Related
		-------
		beam_current : The ray-path answer, which should agree.
		wave_current_at : At any logged plane.

		Notes
		-----
		The two paths attenuate by different models and need not agree exactly:
		an :class:`elements.Aperture` scales the rays by a ratio of extents,
		while the wave is genuinely masked and diffracts at the edge.

		Examples
		--------
		>>> scope.wave_current                          # doctest: +SKIP
		"""
		return self.wave_current_at(-1)

	def convergence_angle_at(self, z:float) -> float:
		"""Convergence **semi**-angle of the outermost non-blocked ray at a plane.

		Semi-angle: the half-angle of the cone, measured from the optic axis —
		not the full opening angle. This is the alpha every axial aberration is
		measured against, so a factor of two here propagates as
		:math:`2^4 = 16` in a ``C30`` phase.

		Parameters
		----------
		z : float
			Plane to measure at (metres, absolute).

		Returns
		-------
		float
			Semi-angle in radians, always positive.

		Raises
		------
		None

		Related
		-------
		convergence_angle : The same thing at the specimen.
		postprocessing.measureAtZ : Does the interpolation.

		Notes
		-----
		The ray's **total** deflection, ``hypot(xt, yt)``, not its x component.
		A thick lens rotates the ray by its Larmor angle as it focuses it, so
		reading ``xt`` alone under-reports the convergence by ``cos(KL)`` — for
		basic_column's OL1 that is a factor of 3.7.

		Examples
		--------
		>>> scope.convergence_angle_at(0.0622)          # doctest: +SKIP
		0.03
		"""
		if self.rays is None:
			self.propagate_ray()
		# the MAX total angle among rays still carrying intensity -- not the
		# angle of the outermost-by-position ray, which at a crossover is
		# picked by residuals and under-reads the cone. A masked ray keeps
		# flying geometrically with I = 0, and an aperture is precisely the
		# thing that DEFINES this angle, so dead rays do not count.
		rays = xp.asarray(self.rays.boundary_ray)
		zs = rays[:, 0, columnByName('z')]
		i = int(xp.where(zs <= float(z))[0][-1])		# plane entering z
		#live = xp.asarray(self.I)[i] > 0
		#if not live.any():
		#	raise ValueError(f"no ray carries intensity at z={z}: an upstream "
		#					 "aperture blocked the whole fan, so there is no "
		#					 "live beam whose convergence could be measured.")
		#xt = rays[i, live, columnByName('xt')]
		#yt = rays[i, live, columnByName('yt')]
		#return float(xp.hypot(xt, yt).max())
		return xp.sqrt( rays[i,0,columnByName('xt')]**2 + rays[i,1,columnByName('yt')]**2 )

	@property
	def convergence_angle(self) -> float:
		"""Convergence **semi**-angle at the specimen, in radians.

		Measured at the **middle** of the element named ``sample``, because that
		is where the quantity means something: it changes down the column as
		apertures cut the beam and lenses change its trajectory, so "the"
		convergence angle is only defined once a plane is named.

		The midpoint rather than the face: :func:`postprocessing.measureAtZ`
		reports the state *entering* a plane, so asking at an element's exit
		face returns the state before that element acted. Measuring at
		``position`` alone worked here only because ``0.05 + 0.01`` lands a
		floating-point epsilon past ``0.06``; on a column where it landed short
		it would have silently returned the unconverged beam.

		Returns
		-------
		float
			Semi-angle in radians — the half-angle of the cone, not the full
			opening angle.

		Raises
		------
		KeyError
			If the column has no element named ``sample``. Use
			:meth:`convergence_angle_at` with an explicit plane instead, rather
			than this guessing one.

		Notes
		-----
		A zero-length ``sample`` marker sits exactly on a plane boundary, where
		the value is the state *entering* it — the beam as it arrives, which is
		what is wanted at a specimen.

		Related
		-------
		convergence_angle_at : At any plane.
		beam_current : The other thing apertures change.

		Notes
		-----
		Reports the ray's total deflection, so a thick objective's Larmor
		rotation does not hide part of it — see
		:meth:`convergence_angle_at`.

		Examples
		--------
		>>> scope.convergence_angle                     # doctest: +SKIP
		0.03
		"""
		z0 = self.get_element_position("sample")
		length = getattr(self["sample"], "length", 0.0) or 0.0
		return self.convergence_angle_at(z0 + length / 2)
	def focus_error(self, expected_crossover:float=0.0, after:str="C3",
					regenerate:bool=False) -> float:
		r"""How far the first crossover after a lens sits from where it should.

		The condenser's job is to put a crossover at a known plane; this
		measures the miss. It finds the first **diffraction** plane downstream
		of ``after`` and subtracts the expected position, so zero means the
		condenser is focused where it was meant to be.

		Parameters
		----------
		expected_crossover : float, optional
			Where the crossover is supposed to be (metres, absolute z), by
			default 0.0 — which makes the return value simply the crossover's
			position.
		after : str, optional
			Name of the element to look downstream of, by default ``"C3"`` (the
			last condenser lens in :mod:`microscopes.basic_column`). Named
			rather than hard-coded because the element that defines "after the
			condenser" is instrument-specific.
		regenerate : bool, optional
			Re-run :meth:`propagate_ray` first, by default False.

		Returns
		-------
		float
			``z_crossover - expected_crossover`` (metres).

		Raises
		------
		KeyError
			If ``after`` names no element in this microscope.
		ValueError
			If no crossover is found downstream of it — a column with no
			condenser crossover has no focus error to report, and returning a
			number anyway would invent one.

		Related
		-------
		conjugate_planes : All the conjugate planes, not just this one.
		postprocessing.findPlanes : Locates them.

		Notes
		-----
		The **first** plane past ``after`` is taken, not the nearest: nearest
		would happily pick one *upstream* when the condenser is badly off, which
		is exactly when this measurement matters.

		**Which aberrations move this.** It is a traced measurement, so every
		aberration the ray path applies is in it — but it reports where a
		crossover *sits*, and at a condenser's pupil angle only the quadratic
		terms shift one measurably. On ``basic_column`` the rays reach ~9.6 µm
		at C3, which at ``f = 90 mm`` is a pupil angle of 0.1 mrad, so the terms
		scale as:

		=====  =================  =======================================
		term   goes as            kick at that height (coefficient 1 mm)
		=====  =================  =======================================
		C10    :math:`\theta`     1.2e-6 rad
		C21    :math:`\theta^2`   1.3e-10 rad
		C30    :math:`\theta^3`   1.3e-14 rad
		=====  =================  =======================================

		Measured: ``C10 = 1 mm`` moves it 0.22 µm and an aligned ``C12`` moves
		it the other way by the same amount, while ``C30`` does not move it at
		all — not even at an absurd 0.1 m. So in practice this is a defocus
		measurement, with astigmatism entering on the measured axis.

		It is **not** ``C10``, though. ``C10`` is a property of one lens; this
		is where the column actually puts a crossover, which is what a
		condenser is aligned against. And with spherical aberration present
		there is no single crossover at all — the plane becomes a caustic, and
		:func:`postprocessing.findPlanes` reports where its chosen ray pair
		crosses, which depends on their height.

		Examples
		--------
		>>> scope.focus_error(expected_crossover=0.44)      # doctest: +SKIP
		"""
		if regenerate or self.rays is None:
			self.propagate_ray()
		z_after = self.get_element_position(after)
		planes = findPlanes(self.rays,"x")	# [axis]['diff'|'image']['z'|'M'|'R'|'p']
		zp = planes['x']['diff']['z']	# fractional coordinates: 1.4 is 40% through element 1
		zp = xp.asarray([zFromFractional(self.rays[:, 0, columnByName('z')], z)
						 for z in zp])
		downstream = xp.where(zp > z_after)[0]
		if len(downstream) == 0:
			raise ValueError(
				f"no crossover found downstream of {after!r} (at z = {z_after} m); "
				f"the diffraction planes are at {list(zp)} m. Check the illumination "
				"reaches a focus, or name a different element with `after=`.")
		return float(zp[downstream[0]] - expected_crossover)

	#####################################
    # region: SEASerializable integration

	def _get_tree_html(self, recursive_level: List[str] = 0,
					   exclude_keys: List[str] = ['rays', 'labels', 'I', 'R', 'mu', 'covariance_matrix', 'wave', 'wave_scaled', 'wave_physical'],
                       exclude_hidden: bool = True,
                       exclude_properties:bool = False,
                       promote_itterable_keys: List[str] = ['sections']
                       ) -> str:
		return super()._get_tree_html(recursive_level, 
                                     exclude_keys=exclude_keys, 
                                     exclude_hidden=exclude_hidden,
                                     exclude_properties=exclude_properties,
                                     promote_itterable_keys=promote_itterable_keys
                                     )

    # endregion
    #####################################

	def index(self,item):
		"""Locate a section or element by name.

		Sections are searched first; if ``item`` names a section, its integer
		index in ``self.sections`` is returned. Otherwise every section's
		elements are searched and a ``(section_index, element_index)`` tuple is
		returned for the first match.

		Parameters
		----------
		item : str
			Name of a section or of an element inside any section.

		Returns
		-------
		int or tuple of int
			The section index, or ``(section_index, element_index)`` for an
			element.

		Raises
		------
		KeyError
			If no section or element carries the name. (Previously this
			printed ``ERROR:`` and returned ``None``, which made callers such
			as ``adjust_element_length`` fail later with an opaque unpacking
			error.)

		Related
		-------
		MicroscopeSection.index : The per-section equivalent.
		get_element_position : Position lookup built on the same names.
		"""
		names = [ s.name for s in self.sections ]
		if item in names:
			return names.index(item)
		subnames = [ [ getattr(e,"name","") for e in s.elements ] for s in self.sections ]
		for i,names in enumerate(subnames):
			if item in names:
				return (i,names.index(item))
		available = sorted({n for n in sum(subnames,[]) if n} | {s.name for s in self.sections if s.name})
		raise KeyError(f"name {item!r} not found among this Microscope's sections or their elements; available names: {available}")

	# TWP 2026-03-05 allow element insertion by coordinate ("add a lens midway through this drift section at z=etc"
	def insert(self,index,elementOrSection):
		#print("microscope insertion",index,element)
		for i,s in enumerate(self.sections):
			if s.position <= index < s.position+s.length:
				#print("INSERT ELEMENT",elementOrSection.name,"AT",index-s.position,"IN SECTION",s.name)
				if isinstance(elementOrSection,MicroscopeSection):
					elements = s.elements
					l = s.length ; l1 = index-s.position				# | lens1 driiiiiift1 lens2 driiiiiift2 lens3 |
					l2 = elementOrSection.length ; l3 = l-l1-l2			# | lens1 dr|l2l3|ft1 lens2 driiiiiift2 lens3 |
					ele1 = [ e for e in elements if e.position < l1 ]	# s1 needs elements trimmed, new total len / last drift len
					sec1 = s ; sec1.elements=ele1 ; sec1.length = l1 ; sec1[-1].length = l1-sec1[-1].position
					sec2 = elementOrSection ; sec2.position = sec1.position+l1 # s2 needs position set
					ele3 = [ e for e in elements if e.position > l1 ]	# s3 needs
					for e in ele3:
						e._position -= (l1+l2)
					#print(ele3)
					sec3 = MicroscopeSection(name="added",position=sec1.position+l1+l2,elements=ele3)
					#sec3.insert(0,Drift(length=l3-sec3.length)) ; print(ele3,sec3.length)
					self.sections[i]=sec1 ; self.sections.insert(i+1,sec2) ; self.sections.insert(i+2,sec3)
					#print("original length",l,"split into",l1,l2,l3)
					#print("new section lengths:",[ s.length for s in self.sections ])
					break
				s.insert(index-s.position,elementOrSection)
				break
		else: # TODO bug: if we insert a huge drift ("big enough to fill the space") it's just a huge drift. we should update the length based on the space it'll fit. either here, or in Section.insert.
			s = self.sections[-1]
			dz = index-(s.position+s.length)
			s.insert( len(s.elements), Drift(length=dz,position=s.length) )
			#print("APPENDING ELEMENT",element.name,"AT END OF",index-s.position,"IN SECTION",s.name)
			elementOrSection.position = index-s.position
			s.insert( len(s.elements), elementOrSection )

	def adjust_element_length(self,element,newlength): #,centering=True):
		i,j = self.index(element)							# whichSection,whichElementInSection
		L1 = self.sections[i].elements[j].length			# current length
		dL = newlength-L1									# change in length
		#if centering:
		#	self.move_element(element,dz=-dL/2)
		self.sections[i].elements[j].length = newlength		# update the element
		if len(self.sections[i])>j+1:						# if this element isn't the last in its section
			self.sections[i].elements[j+1]._position+=dL	# update subsequent element position...
			self.sections[i].elements[j+1].length-=dL		# ...and length
		else:
			print("ADJUST ELEMENT LENGTH NOT YET IMPLEMENTED FOR LAST ELEMENT IN SECTION")

	def get_element_position(self, e:str) -> float:
		"""Absolute z of a named element.

		Parameters
		----------
		e : str
			Element name.

		Returns
		-------
		float
			Position along the column (metres).

		Raises
		------
		KeyError
			If no element of that name exists. :meth:`index` reports a miss by
			printing and returning ``None``, which used to surface here as
			``TypeError: cannot unpack non-iterable NoneType`` — true, but no
			help in finding the wrong name.

		Related
		-------
		named_positions : Every named element and where it sits.
		"""
		found = self.index(e)
		if found is None or not isinstance(found, tuple):
			raise KeyError(f"no element named {e!r} in this microscope; "
						   f"known names are {sorted(self.named_positions)}.")
		i, j = found
		return self.sections[i].position+self.sections[i][j].position

	def move_element(self,element,z=None,dz=None,allow_unsafe=False):
		# always move by "dz". for a Microscope object, assume z is relative to the Microscope, not the Section.
		if z is not None:
			dz = z-self.get_element_position(element)
		# find what MicroscopeSection contains the element
		i,j = self.index(element)
		L0 = self.sections[i].length
		# simply call into section's move_element code
		self.sections[i].move_element(element,dz=dz,allow_unsafe=allow_unsafe)
		# look out! MicroscopeSection.move_element with allow_unsafe=True allows for lengthening! scoot all subsequent sections out
		if self.sections[i].length > L0:
			dL = self.sections[i].length-L0
			for ii,s in enumerate(self.sections[i:]):
				if ii==0:
					continue
				s.position+=dL

	# generalized "setter" function: pass a dict of any {element:{attribute:value}} and we'll set them all. useful for the various fitting and error functions: a minimizer can supply "P1":{"calibration":trialvalue} and so on to fit for calibrations, or "P1":{"strength":trialvalue} to find the strength which yields a crossover at a given point, etc
	def update_with_settings(self,settings):
		for element in settings.keys():
			for attribute,value in settings[element].items():
				if not hasattr(self[element],attribute):
					raise AttributeError("Attribute \""+attribute+"\" not found on "+str(type(self[element]))+" Element")
				if attribute == "length":
					L = self[element].length
					self.adjust_element_length(element,value)
					self.move_element(element,dz=-value/2+L/2)
				elif attribute == "position":
					z = self[element].position
					self.move_element(element,dz=value-z)
				else:
					setattr(self[element],attribute,value)

	# commenting out. too many edge cases
	#def move_element(self,element,newposition,preserve_others=True):
	#	current = self.get_element_position(element)
	#	i,j = self.index(element)
	#	dz = newposition - current
	#	if dz>0: # increase z position: adjust subsequent drift, OR, increase length of section
	#		if len(self.sections[i].elements) == j+1: # LAST ELEMENT IN ITS SECTION
	#			self.sections[i][j].kind == "Drift":
	#				if dz > self.sections[i][j].length:
	#
	#			if preserve_others:
	#				raise NotImplementedError("Microscope.move_element does not support pushing elements into subsequent sections with preserve_others = True")
	#			self.sections[i].length+=dz
	#			for ii,s in enumerate(self.sections[i]):
	#				if ii==0:
	#					continue
	#				s.position+=dz
	#		else:									# NON-LAST
	#			if self.sections[i][j+1].kind != "Drift" and self.sections[i][j].kind == "Drift":

	#				if preserve_others:
	#					raise NotImplementedError("Microscope.move_element does not support pushing elements into subsequent sections with preserve_others = True")

	# nuclear option. destructive raw position setting, then cleanup (delete all unnamed drifts, then fill in the gaps)
	#def set_positions(self,element_position_pairs):
	#def move_element(self,element,z=None,dz=None,fail_hard_or_warn="fail"):


	@property
	def named_positions(self):
		l = {}
		for s in self.sections:
			ls = s.named_positions
			ls = { k:v+s.position for k,v in ls.items() }
			l = l | ls
		return l

	def subdivided(self, zpts):
		"""Return a copy of this column with its plain drifts split for dense sampling.

		Propagation logs one plane per element exit (plus the frame events of a
		hybrid wave run), so the z sampling of any result — and of the
		cross-section drawn by :meth:`show` — is whatever the column's element
		list defines. This helper builds a **new** ``Microscope`` whose unnamed
		drifts are cut into shorter drifts, giving finer z resolution without
		changing the optics: element order, lengths, section positions and
		therefore every entry of :attr:`named_positions` are preserved exactly
		(the cut drifts sum to the original length, and the copy's elements are
		restacked sequentially by ``MicroscopeSection``). This object is left
		untouched, including any propagation result already stored on it.

		Parameters
		----------
		zpts : float or Sequence[float]
			``float`` — maximum drift length (metres); every unnamed drift
			longer than this is split into equal chunks. ``Sequence`` —
			absolute z positions (metres) at which to cut; each unnamed drift
			is split at the positions falling strictly inside it, so those z
			values become logged planes.

		Returns
		-------
		Microscope
			The subdivided copy (no propagation results).

		Raises
		------
		ValueError
			If ``zpts`` is a non-positive spacing.

		Related
		-------
		show : Accepts ``zpts`` and plots from a temporary subdivided copy.
		crossovers : Focal planes, always logged exactly by the hybrid engine
			regardless of drift subdivision.

		Notes
		-----
		Only **unnamed** drifts are split — a named drift marks a plane a user
		asked for, so its identity (and its entry in ``named_positions``) is
		kept intact. Crossover planes never need subdivision: the hybrid
		engine splits its own propagation at the analytic focus
		``z_cross = z + |R|`` and logs that plane exactly.

		Examples
		--------
		>>> dense = scope.subdivided(5e-3)          # a plane every <= 5 mm
		>>> dense.propagate_wave(mode='hybrid')     # doctest: +SKIP
		>>> scope.subdivided([0.3, 0.45]).propagate_wave(mode='hybrid')  # doctest: +SKIP
		"""
		scope = deepcopy(self)
		if xp.ndim(zpts) == 0:
			dz = float(zpts)
			if dz <= 0:
				raise ValueError(f"subdivided(zpts={zpts}) needs a positive drift spacing in metres, "
								 "or a sequence of absolute z positions to cut at.")
			cuts = None
		else:
			dz = None
			cuts = sorted(float(z) for z in zpts)
		sections = []
		for sec in scope.sections:
			z = sec.position
			elements = []
			for ele in sec.elements:
				L = getattr(ele, "length", 0) or 0
				if isinstance(ele, Drift) and L > 0 and not ele.name:
					if dz is not None:
						n = max(1, int(xp.ceil(L / dz - 1e-9)))
						lengths = [L / n] * n
					else:
						tol = 1e-12 + 1e-9 * L
						edges = [z] + [c for c in cuts if z + tol < c < z + L - tol] + [z + L]
						lengths = [b - a for a, b in zip(edges[:-1], edges[1:])]
					elements += [Drift(length=l) for l in lengths]
				else:
					ele._position = None		# restack sequentially in the new section
					elements.append(ele)
				z += L
			# combine_drifts=False, or repair() merges the cuts straight back
			# together and this returns the column unchanged
			sections.append(MicroscopeSection(name=sec.name, elements=elements,
											  position=sec.position,
											  combine_drifts=False))
		return Microscope(name=scope.name, sections=sections)

	def _accumulate_blocks(self, axis:Literal['x','y']='x', reference=None):
		"""Walk the column accumulating the 2x2 block, yielding per-element state.

		The single mechanism behind :meth:`conjugate_planes` and
		:meth:`beam_waists`: it visits every element in z order and reports the
		accumulated rotating-frame block **at that element's entrance**, plus a
		callable giving the element's own block at any partial depth. Because
		the accumulated block is what the scaled wave frame advances by (the
		frame *is* a reference ray, ``(h, u) = (s, s/R)``), the ray, matrix and
		wave descriptions all read the same numbers off this walk.

		Parameters
		----------
		axis : {'x', 'y'}, optional
			Transverse axis, by default ``'x'``.
		reference : str, float, or None, optional
			Where to start accumulating — the *object* plane whose conjugates
			are being sought. A name from :attr:`named_positions`, a z in
			metres, or ``None`` (default) for the column entrance. Elements
			upstream of it are skipped.

		Yields
		------
		tuple
			``(z0, ele, L, M, block)`` — the element's entrance z (metres), the
			element, its length, the accumulated ``2x2`` block at that entrance,
			and ``block(dz)`` returning the element's own block at depth ``dz``.

		Raises
		------
		KeyError
			If ``reference`` names a position this column does not have.
		ValueError
			If an element with a finite body has a non-symplectic block
			(``det != 1``) — its matrix is unphysical, so no plane downstream of
			it can be trusted.

		Related
		-------
		Element.transfer_block : Supplies each element's block.
		conjugate_planes, beam_waists : Consumers.
		"""
		z_ref = 0.0
		if reference is not None:
			z_ref = (self.named_positions[reference] if isinstance(reference, str)
					 else float(reference))
		flat = []
		for sec in self.sections:
			for ele in sec.elements:
				flat.append((sec.position + (ele.position or 0.0), ele,
							 getattr(ele, "length", 0) or 0.0))
		flat.sort(key=lambda e: e[0])
		M = xp.eye(2)
		z_prev = z_ref
		for z0, ele, L in flat:
			if z0 + L < z_ref - 1e-12:			# entirely upstream of the reference
				continue						# (zero-length elements AT z_ref count)
			start = max(z0, z_ref)
			if start - z_prev > 1e-12:			# free space since the last element
				M = xp.asarray([[1.0, start - z_prev], [0.0, 1.0]]) @ M
			z_prev = z0 + L
			if start > z0 + 1e-12:				# reference falls inside this element
				# homogeneous body: the block from depth (start-z0) to L is the
				# element's own block over the remaining length
				M = xp.asarray(ele.transfer_block(dz=z0 + L - start, axis=axis),
							   dtype=float) @ M
				continue
			blk = xp.asarray(ele.transfer_block(axis=axis), dtype=float)
			if L > 0:
				# a real element conserves phase-space area (Liouville), so its
				# block must be symplectic; without that, partial-length
				# composition inside the body is meaningless
				det = float(xp.linalg.det(blk))
				if abs(det - 1.0) > 1e-9:
					raise ValueError(
						f"{type(ele).__name__} {ele.name or ''!r} has a non-symplectic "
						f"{axis}-block over its {L} m body (det = {det:.6f}, must be 1), "
						"so planes inside or beyond it cannot be located. Its "
						"transfer_matrix needs fixing before this element can be walked "
						"(a defocusing body should be cosh/sinh, not cos/sin); until "
						"then, model it as thin (length = 0).")
			yield z0, ele, L, M, lambda dz, _e=ele: xp.asarray(
				_e.transfer_block(dz=dz, axis=axis), dtype=float)
			M = xp.asarray(ele.transfer_block(axis=axis), dtype=float) @ M

	def _element_roots(self, ele, L, block, P0, Q0):
		"""Solve ``m00(dz)*P0 + m01(dz)*Q0 = 0`` inside one element.

		The plane condition, evaluated with the element's own partial
		propagator so a plane inside a thick body is exact rather than
		interpolated between its faces.

		Parameters
		----------
		ele : Element
			The element being traversed.
		L : float
			Its length (metres).
		block : callable
			``block(dz)`` giving the element's ``2x2`` at depth ``dz``.
		P0, Q0 : float
			The accumulated pair — ``(A, C)`` for diffraction planes,
			``(B, D)`` for image planes.

		Returns
		-------
		list of float
			Roots inside the element, metres from its entrance.

		Related
		-------
		conjugate_planes : Collects these across the column.
		"""
		if L <= 0:
			return []
		K = ele.calibrated_strength if isinstance(ele, Lens) else 0
		if isinstance(ele, Lens) and (K or 0) != 0 and L > 0:
			if P0 == 0 and Q0 == 0:
				return []
			theta = xp.arctan2(-K * P0, Q0)		# cos*P0 + sin*Q0/K = 0
			roots = [(theta + n * xp.pi) / K for n in range(-2, 4)]
			return sorted(min(float(d), L) for d in roots if 1e-15 < d <= L + 1e-15)
		m00, m01 = block(L)[0]					# linear in dz for these elements
		slope = Q0 if m01 != 0 else 0.0
		if slope == 0:
			return []
		dz = -P0 / slope
		return [dz] if 1e-15 < dz <= L + 1e-15 else []

	def _waist_roots(self, ele, L, block, S):
		r"""Solve ``Sigma_12(dz) = 0`` inside one element (the waist condition).

		Distinct from :meth:`_element_roots`: the covariance transports as
		:math:`\Sigma' = M \Sigma M^T`, so inside an element ``Sigma_12`` is
		*quadratic* in the element's matrix entries, not linear like a plane
		condition. In free space that still reduces to
		``Sigma_12 + dz*Sigma_22``, but through a thick lens body of strength
		``K`` (with :math:`\theta = K\,dz`)

		.. math::

			\Sigma_{12}(dz) = \cos 2\theta\, \Sigma_{12}
			+ \sin 2\theta \left[\frac{\Sigma_{22}}{2K}
			- \frac{K \Sigma_{11}}{2}\right]

		giving the closed form
		:math:`\tan 2\theta = -2K\Sigma_{12}/(\Sigma_{22} - K^2\Sigma_{11})`.

		Parameters
		----------
		ele : Element
			The element being traversed.
		L : float
			Its length (metres).
		block : callable
			``block(dz)`` giving the element's ``2x2`` at depth ``dz``.
		S : xp.ndarray
			The ``2x2`` covariance at the element's entrance.

		Returns
		-------
		list of float
			Waist positions inside the element, metres from its entrance.
			Only **minima** of the beam size: a stationary point that is a
			local maximum is not a waist and is discarded.

		Related
		-------
		beam_waists : Collects these across the column.
		_element_roots : The (linear) plane condition.
		"""
		if L <= 0:
			return []
		K = ele.calibrated_strength if isinstance(ele, Lens) else 0
		if isinstance(ele, Lens) and (K or 0) != 0:
			denom = S[1, 1] - K**2 * S[0, 0]
			if denom == 0 and S[0, 1] == 0:
				return []
			two_theta = xp.arctan2(-2 * K * S[0, 1], denom)
			roots = sorted(min(float(d), L)
						   for d in ((two_theta + n * xp.pi) / (2 * K)
									 for n in range(-2, 4))
						   if 1e-15 < d <= L + 1e-15)
			# Sigma_12 = 0 is *stationary*, not minimal. Differentially
			# Sigma_11' = 2 Sigma_12 and Sigma_12' = Sigma_22 - kappa Sigma_11,
			# so Sigma_11'' = 2(Sigma_22 - kappa Sigma_11): a root is a waist
			# only where that is positive. Inside a focusing body it can be
			# negative -- the lens reverses the divergence, so the beam is at
			# its WIDEST there. Free space (kappa = 0) is always a minimum,
			# which is why this only bites inside bodies.
			kappa = K**2
			out = []
			for d in roots:
				M = xp.asarray(block(d), dtype=float)
				Sd = M @ S @ M.T
				if Sd[1, 1] - kappa * Sd[0, 0] > 0:
					out.append(d)
			return out
		if S[1, 1] == 0:
			return []
		dz = -S[0, 1] / S[1, 1]				# free space: Sigma_12 + dz*Sigma_22
		return [float(dz)] if 1e-15 < dz <= L + 1e-15 else []

	def conjugate_planes(self, axis:Literal['x','y']='x',
						 method:Literal['frame','ray']='ray',
						 reference=None, x0:float=1e-6, theta0:float=1e-6) -> dict:
		r"""Locate this column's image and diffraction (back-focal) planes, in metres.

		A column has **two** independent families of conjugate planes, set by
		the two independent reference rays of its transfer matrices:

		- **diffraction** (back-focal / reciprocal) planes — where rays that
		  left the reference plane *parallel to the axis* converge (``A = 0``);
		- **image** planes — where rays that left a single *on-axis point* of
		  the reference plane re-converge (``B = 0``).

		They interleave and neither is derivable from a single lens's focal
		length: each crossing reflects the whole system since the reference.
		This is the **same** calculation the scaled wave frame performs while
		propagating — the frame is a reference ray ``(h, u) = (s, s/R)``, so
		``s → 0`` on a flat seed is ``A = 0`` and on a point seed is ``B = 0``.
		Hence the wave's own crossovers (:attr:`crossovers`, the family its
		seed belongs to) appear here too, and the *other* family is available
		without a second wave run; :meth:`wavefield_at` reconstructs the field
		at any of them.

		Parameters
		----------
		axis : {'x', 'y'}, optional
			Transverse axis to analyze, by default ``'x'``. Round optics give
			the same answer on both; astigmatic optics do not.
		method : {'ray', 'frame'}, optional
			``'ray'`` (default) traces four reference rays through
			:func:`postprocessing.findPlanes` — the repo's established
			convention, interpolating between logged planes. ``'frame'``
			accumulates the transfer blocks and solves ``A = 0`` / ``B = 0`` in
			closed form, which is exact and additionally resolves planes
			*inside* a body; it is required for ``reference``. The two agree to
			~1e-12 wherever the planes fall in free space.
		reference : str, float, or None, optional
			The **object** plane whose conjugates are wanted: a name from
			:attr:`named_positions` (e.g. ``'sample'`` or a condenser
			aperture), a z in metres, or ``None`` (default) for the column
			entrance. Planes conjugate to different references are genuinely
			different sets. ``'ray'`` supports only the entrance.
		x0 : float, optional
			Height of the parallel reference ray pair for ``method='ray'``
			(metres), by default 1e-6. Paraxial, so it only sets scale.
		theta0 : float, optional
			Angle of the on-axis reference ray pair for ``method='ray'``
			(radians), by default 1e-6.

		Returns
		-------
		dict
			``{'diff': ndarray, 'image': ndarray, 'z_reference': float,
			'diff_offset': ndarray, 'image_offset': ndarray}`` — absolute plane
			positions (metres) in column order, the reference position, and the
			same planes as offsets from it (signed, downstream positive).

		Raises
		------
		ValueError
			If ``method`` is unknown, or ``reference`` is given with
			``method='ray'``.
		KeyError
			If ``reference`` names a position this column does not have.

		Related
		-------
		crossovers : The family the hybrid wave run logs while propagating.
		beam_waists : The covariance mode's minimum-width planes.
		wavefield_at : Reconstructs the wave at any of these planes.
		postprocessing.findPlanes : The ray-side cross-check.

		Examples
		--------
		>>> p = scope.conjugate_planes()                      # doctest: +SKIP
		>>> p['image'], p['diff']                             # doctest: +SKIP
		>>> scope.conjugate_planes(reference='sample')['image_offset']  # doctest: +SKIP
		"""
		if method not in ('frame', 'ray'):
			raise ValueError(f"Unknown method {method!r}; expected 'frame' (accumulated "
							 "transfer blocks, exact) or 'ray' (findPlanes cross-check).")
		z_ref = 0.0
		if reference is not None:
			if method == 'ray':
				raise ValueError("method='ray' measures conjugates of the column entrance "
								 "only; use method='frame' for a reference plane.")
			z_ref = (self.named_positions[reference] if isinstance(reference, str)
					 else float(reference))
		if method == 'ray':
			scope = deepcopy(self)		# a reference trace must not clobber self.rays
			xi = columnByName('x' if axis == 'x' else 'y')
			ti = columnByName('xt' if axis == 'x' else 'yt')
			r0 = xp.zeros((4, len(convention)))
			r0[0, xi] = x0 ; r0[1, xi] = -x0			# diffraction pair: parallel in
			r0[2, ti] = theta0 ; r0[3, ti] = -theta0	# image pair: on-axis point
			scope.propagate_ray(r0=r0)
			zs = scope.rays[:, 0, columnByName('z')]
			found = findPlanes(scope.rays,axis=axis)[axis]
			out = {}
			for family in ('diff', 'image'):
				idx = [min(float(f), len(zs) - 1 - 1e-9) for f in found[family]['z']]
				out[family] = xp.asarray([zFromFractional(zs, f) for f in idx])
		else:
			out = {'diff': [], 'image': []}
			for z0, ele, L, M, block in self._accumulate_blocks(axis=axis,
																 reference=reference):
				A, B, C, D = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
				for family, (P0, Q0) in (('diff', (A, C)), ('image', (B, D))):
					out[family] += [z0 + dz for dz
									in self._element_roots(ele, L, block, P0, Q0)]
			out = {k: xp.asarray(sorted(v)) for k, v in out.items()}
		out['z_reference'] = z_ref
		out['diff_offset'] = out['diff'] - z_ref
		out['image_offset'] = out['image'] - z_ref
		return out

	def focal_surface(self, family:Literal['diff','image']='diff',
					  aperture:float=1e-4, radii:int=6, azimuths:int=8,
					  reference=None, near=None, window:float=None,
					  method:Literal['ray','frame']='ray') -> dict:
		r"""Where the beam actually focuses, as a function of aperture position.

		:meth:`conjugate_planes` answers the paraxial question, and its answer is
		a **plane** because the transfer matrix is linear: `A = 0` and `B = 0`
		know nothing about where in the beam you look. Aberrations break that.
		The focus acquires a dependence on aperture radius and azimuth, and the
		plane becomes a **surface** — spherical aberration bends it into a
		paraboloid of revolution, astigmatism splits it in two, an N-fold
		multipole gives it N lobes.

		This traces real rays, so it sees whatever
		:meth:`elements.Element.aberration_kick` declares. Each sampled ray is
		followed to its closest approach to the axis, which is exact rather than
		searched: between elements a ray is straight, so ``r²(z)`` is a quadratic
		with a closed-form vertex.

		With no aberration anywhere the surface is **flat and equal to the
		paraxial plane**, which is the acceptance test rather than a
		coincidence — it is what makes the criterion trustworthy once
		aberrations are switched on.

		Parameters
		----------
		family : {'diff', 'image'}, optional
			Which conjugate family to map, by default ``'diff'``. ``'diff'``
			launches rays parallel to the axis (their focus is the back-focal
			surface); ``'image'`` launches them from an on-axis object point.
		aperture : float, optional
			Extent of the sampled bundle, by default 1e-4. A **height** in
			metres for ``'diff'``, an **angle** in radians for ``'image'``.
		radii : int, optional
			Number of radial samples across the aperture, by default 6.
			The on-axis sample is excluded (it has no focus of its own).
		azimuths : int, optional
			Number of azimuthal samples, by default 8. One is enough for
			rotationally symmetric optics; more resolves astigmatism and
			N-fold terms.
		reference : str, float, or None, optional
			Forwarded to :meth:`conjugate_planes` for the paraxial reference
			plane, by default None (the column entrance).
		method : {'ray', 'frame'}, optional
			``'ray'`` (default) traces a sampled bundle and measures each
			ray's closest approach — sees everything the ray path applies,
			including in-body foci. ``'frame'`` computes the surface in
			**closed form** by zone-modified ABCD: each aberrated element's
			block is rebuilt with the zone's own power
			(:meth:`elements.Element.zone_power_shift`), and the zone ray's
			axis crossing is solved analytically. No rays, no sampling; the
			azimuths are fixed to the two lab axes, and crossings inside
			powered bodies are not searched.
		near : int, float, str, or None, optional
			**Which** focus to describe. A real column has several planes of a
			given family, and a ray bundle crosses the axis at every one of
			them, so the surface has to be told which. An ``int`` indexes the
			paraxial planes in column order, a ``float`` is a z in metres, a
			``str`` is a name from :attr:`named_positions`; ``None`` (default)
			takes the first. Getting this wrong is not subtle — on
			``basic_column`` an objective-aperture bundle crosses at the
			condenser foci long before the objective, and the unrestricted
			answer is a 130 mm "sag" that belongs to a different lens.
		window : float, optional
			Half-width of the z range searched around the selected plane
			(metres). By default half the distance to the nearest neighbouring
			plane of the same family, which keeps each surface inside its own
			focus.

		Returns
		-------
		dict
			``{'radius', 'azimuth', 'z', 'z_paraxial', 'sag', 'fit'}``.
			``radius``/``azimuth``/``z`` are flat arrays, one entry per sampled
			ray. ``sag`` is the peak-to-valley of ``z`` — read it first: while it
			is ~0 the plane is still an adequate description. ``fit`` holds the
			least-squares coefficients (see :meth:`_fit_surface`): ``astig`` is
			the aperture-**independent** two-fold splitting a quadrupole makes,
			``c20`` the rotationally symmetric aperture term (``-Cs alpha²`` for
			a single lens), and ``c22`` an aperture-dependent two-fold term.
			Separating the first two matters: a quadrupole splits the focus by
			azimuth but not by aperture radius, so fitting it to an ``r²`` term
			would report an aperture aberration that is not there.

		Raises
		------
		ValueError
			If ``family`` is unknown, or the column has no paraxial plane of
			that family to reference.

		Related
		-------
		conjugate_planes : The paraxial answer this degenerates to.
		elements.Element.aberration_kick : What makes the surface non-flat.
		beam_waists : The same least-confusion idea, for a whole bundle.

		Examples
		--------
		>>> surf = scope.focal_surface(family='diff', aperture=3e-4)  # doctest: +SKIP
		>>> surf['sag']                                               # doctest: +SKIP
		"""
		if family not in ('diff', 'image'):
			raise ValueError(f"family must be 'diff' or 'image', got {family!r}.")
		planes = self.conjugate_planes(axis='x', method='frame', reference=reference)
		fam = xp.asarray(planes[family], dtype=float)
		if not fam.size:
			raise ValueError(f"this column has no paraxial {family!r} plane to "
							 "reference; focal_surface describes the departure "
							 "from one.")
		if near is None:
			idx = 0
		elif isinstance(near, str):
			idx = int(xp.argmin(xp.abs(fam - self.named_positions[near])))
		elif isinstance(near, (int, xp.integer)) and not isinstance(near, bool):
			idx = int(near)
		else:
			idx = int(xp.argmin(xp.abs(fam - float(near))))
		if not -fam.size <= idx < fam.size:
			raise ValueError(f"near={near!r} selects plane {idx} of "
							 f"{fam.size} {family!r} planes.")
		z_paraxial = float(fam[idx])
		if window is None:
			others = xp.abs(fam - z_paraxial)
			others = others[others > 1e-12]
			window = float(others.min()) / 2 if others.size else xp.inf

		rho = xp.linspace(0.0, 1.0, int(radii) + 1)[1:]		# skip the axis
		if method == 'frame':
			# closed form, no rays: each zone height gets its own ABCD walk
			# with the aberrated elements' powers shifted by zone_power_shift.
			# The walk is per-axis, so the azimuths are the two lab axes.
			RRf = xp.concatenate([rho, rho])
			PPf = xp.concatenate([xp.zeros_like(rho), xp.full_like(rho, xp.pi / 2)])
			z_focus = xp.asarray([
				self._zone_focus(family, float(r) * aperture,
								 'x' if p == 0 else 'y',
								 reference, z_paraxial, window)
				for r, p in zip(RRf, PPf)], dtype=float)
			finite = xp.isfinite(z_focus)
			sag = float(z_focus[finite].max() - z_focus[finite].min()) if finite.any() else 0.0
			return {'radius': RRf * aperture, 'azimuth': PPf, 'z': z_focus,
					'z_paraxial': z_paraxial, 'sag': sag,
					'fit': self._fit_surface(RRf, PPf, z_focus)}
		phi = xp.linspace(0.0, 2 * xp.pi, int(azimuths), endpoint=False)
		RR, PP = xp.meshgrid(rho, phi, indexing='ij')
		RR, PP = RR.ravel(), PP.ravel()
		r0 = xp.zeros((RR.size, len(convention)))
		if family == 'diff':								# parallel bundle
			r0[:, columnByName('x')] = aperture * RR * xp.cos(PP)
			r0[:, columnByName('y')] = aperture * RR * xp.sin(PP)
		else:												# from an axial point
			r0[:, columnByName('xt')] = aperture * RR * xp.cos(PP)
			r0[:, columnByName('yt')] = aperture * RR * xp.sin(PP)

		rays = xp.asarray(self.propagate_ray(r0.copy()))
		# look for the focus downstream of the optics: an 'image' bundle leaves
		# an on-axis point, so every one of its rays is exactly on the axis at
		# launch, and that is not a focus
		acting = [ez for ez, eL, ele in self._element_spans()
				  if self._acts_on_rays(ele, eL)]
		z_min = min(acting) if acting else None
		if xp.isfinite(window):
			# search only this focus: a bundle crosses the axis at every plane
			# of the family, so an unrestricted minimum can report a different
			# lens's focus entirely
			z_min = max(z_min, z_paraxial - window) if z_min is not None \
				else z_paraxial - window
		z_max = z_paraxial + window if xp.isfinite(window) else None
		z_focus = xp.asarray([self._axis_approach(rays[:, i, :], z_min=z_min,
												  z_max=z_max)
							  for i in range(RR.size)], dtype=float)
		finite = xp.isfinite(z_focus)
		sag = float(z_focus[finite].max() - z_focus[finite].min()) if finite.any() else 0.0
		return {'radius': RR * aperture, 'azimuth': PP, 'z': z_focus,
				'z_paraxial': z_paraxial, 'sag': sag,
				'fit': self._fit_surface(RR, PP, z_focus)}

	def _zone_focus(self, family:Literal['diff','image'], launch:float,
					axis:Literal['x','y'], reference, z_paraxial:float,
					window:float) -> float:
		r"""Closed-form focus of one pupil zone, by zone-modified ABCD.

		The analytic aberrated ray: a single reference ray for the zone is
		transported through the column's blocks, except that every aberrated
		element's block is rebuilt about its principal planes with the zone's
		own power, ``P + zone_power_shift(h_local)`` — the drift·kick·drift
		factorization of the ideal block with the kick strengthened by the
		zone's aberration. The focus is where the zone ray crosses the axis,
		solved linearly inside each free span. Everything stays closed form.

		Parameters
		----------
		family : {'diff', 'image'}
			``'diff'`` launches the zone ray parallel at height ``launch``;
			``'image'`` launches it from the axis at angle ``launch``.
		launch : float
			Zone coordinate at the reference plane — metres for ``'diff'``,
			radians for ``'image'``.
		axis : {'x', 'y'}
			Which transverse axis's blocks (and zone power shift) to use.
		reference : str, float, or None
			The object plane, as in :meth:`conjugate_planes`.
		z_paraxial : float
			The paraxial plane this surface describes; the crossing nearest
			it is returned.
		window : float
			Half-width around ``z_paraxial`` outside which crossings belong
			to a different focus; ``inf`` disables the filter.

		Returns
		-------
		float
			Absolute z of the zone's focus (metres), or ``nan`` when the zone
			ray never crosses in range.

		Raises
		------
		None

		Related
		-------
		elements.Element.zone_power_shift : The per-element power change.
		focal_surface : The consumer (``method='frame'``).

		Notes
		-----
		Crossings **inside powered bodies** are not searched — the frame
		surface reports free-space foci (the traced ``method='ray'`` covers
		in-body cases). Zero-power (drift-like) element interiors are linear
		and are searched.
		"""
		iaxis = 0 if axis == 'x' else 1
		z_ref = 0.0
		if reference is not None:
			z_ref = (self.named_positions[reference] if isinstance(reference, str)
					 else float(reference))
		v = xp.asarray([launch, 0.0] if family == 'diff' else [0.0, launch],
					   dtype=float)
		roots = []
		z_prev = z_ref
		for z0, ele, L, M, block in self._accumulate_blocks(axis=axis,
															 reference=reference):
			start = max(z0, z_ref)
			gap = start - z_prev
			if gap > 1e-12:						# free space between elements
				if v[1] != 0:
					dz = -v[0] / v[1]
					if 0 < dz <= gap + 1e-15:
						roots.append(z_prev + dz)
				v = xp.asarray([[1.0, gap], [0.0, 1.0]]) @ v
			E = xp.asarray(block(z0 + L - start), dtype=float)
			dP = ele.zone_power_shift(float(v[0]))[iaxis]
			P_id = -float(E[1, 0])
			if dP:
				if abs(P_id) > 1e-15:
					# rebuild about the principal planes with the zone power
					d = (1.0 - float(E[0, 0])) / P_id
					Dd = xp.asarray([[1.0, d], [0.0, 1.0]])
					E = Dd @ xp.asarray([[1.0, 0.0], [-(P_id + dP), 1.0]]) @ Dd
				else:							# a pure plate: just the kick
					E = xp.asarray([[1.0, 0.0], [-dP, 1.0]]) @ E
			elif P_id == 0 and v[1] != 0 and L > 0:
				dz = -v[0] / v[1]				# drift-like interior is linear
				if 0 < dz <= (z0 + L - start) + 1e-15:
					roots.append(start + dz)
			v = E @ v
			z_prev = z0 + L
		if v[1] != 0:							# open segment past the column
			dz = -v[0] / v[1]
			if dz > 0:
				roots.append(z_prev + dz)
		if xp.isfinite(window):
			roots = [z for z in roots if abs(z - z_paraxial) <= window]
		if not roots:
			return float('nan')
		return float(min(roots, key=lambda z: abs(z - z_paraxial)))

	@staticmethod
	def _axis_approach(ray_track:xp.ndarray, z_min:float=None,
					   z_max:float=None) -> float:
		r"""The z at which one traced ray comes closest to the optical axis.

		Between elements a ray is straight, so
		``r²(z) = (x + z x')² + (y + z y')²`` is a quadratic in ``z`` with the
		closed-form vertex ``z = -(x x' + y y')/(x'² + y'²)``. Each free segment
		is tested for a vertex lying inside it; the last segment is left open,
		so a focus past the final element is still found.

		Parameters
		----------
		ray_track : xp.ndarray
			One ray's state at every logged plane, shape
			``(n_planes, len(convention))``.
		z_min : float, optional
			Ignore approaches at or before this z, by default None. Needed for a
			bundle launched from an on-axis point: every such ray is *on* the
			axis where it starts, which is not a focus.
		z_max : float, optional
			Ignore approaches beyond this z, by default None. With ``z_min`` it
			confines the answer to one focus of a multi-crossover column.

		Returns
		-------
		float
			Position of closest approach (metres), or ``nan`` for a ray that
			never converges (a perfectly parallel or diverging ray).

		Related
		-------
		focal_surface : Collects this over a sampled bundle.
		"""
		ix, ixt = columnByName('x'), columnByName('xt')
		iy, iyt, iz = columnByName('y'), columnByName('yt'), columnByName('z')
		best, best_r2 = float('nan'), float('inf')
		n = ray_track.shape[0]
		for p in range(n):
			x, xt = float(ray_track[p, ix]), float(ray_track[p, ixt])
			y, yt = float(ray_track[p, iy]), float(ray_track[p, iyt])
			z_p = float(ray_track[p, iz])
			denom = xt * xt + yt * yt
			if denom == 0:
				continue
			dz = -(x * xt + y * yt) / denom
			span = (float(ray_track[p + 1, iz]) - z_p) if p + 1 < n else float('inf')
			if dz < -1e-12 or dz > span + 1e-12:
				continue								# vertex is not in this segment
			if z_min is not None and z_p + dz <= z_min + 1e-12:
				continue								# upstream of all the optics
			if z_max is not None and z_p + dz >= z_max - 1e-12:
				continue								# a different focus
			r2 = (x + dz * xt)**2 + (y + dz * yt)**2
			if r2 < best_r2:
				best_r2, best = r2, z_p + dz
		return best

	@staticmethod
	def _fit_surface(rho:xp.ndarray, phi:xp.ndarray, z:xp.ndarray) -> dict:
		r"""Least-squares fit of a sampled focal surface to a small basis.

		Two effects have to be told apart, and they scale differently with
		aperture radius:

		- **paraxial astigmatism** (a quadrupole, a stigmator) splits the focus
		  by azimuth but **not** by aperture radius — a ray at azimuth 0 meets
		  the axis at the x focus whatever its height, because both transverse
		  components scale together. It is an ``r``-independent
		  :math:`\cos 2\phi`.
		- **aperture aberrations** (spherical, and an aperture-dependent
		  two-fold term) grow as :math:`r^2`.

		So the basis is

		.. math::

			z = z_0 + a_2\cos 2(\phi - \phi_{a})
			      + c_{20} r^2 + c_{22} r^2 \cos 2(\phi - \phi_{22})

		on the normalised aperture radius. Fitting only the :math:`r^2` terms
		would push a quadrupole's splitting into ``c22`` and report an aperture
		aberration that is not there.

		Parameters
		----------
		rho : xp.ndarray
			Normalised aperture radius of each sample, in ``(0, 1]``.
		phi : xp.ndarray
			Azimuth of each sample (radians).
		z : xp.ndarray
			Focus position of each sample (metres).

		Returns
		-------
		dict
			``{'z0', 'astig', 'phi_astig', 'c20', 'c22', 'phi22'}`` — metres,
			angles in radians. ``astig`` is the aperture-independent
			half-splitting (a quadrupole's), ``c20`` the rotationally symmetric
			aperture term (``-Cs alpha²`` for one lens), ``c22`` the
			aperture-dependent two-fold term. All ``nan`` when there are too few
			finite samples, and the ``r``-dependent pair is reported as ``nan``
			when only one radius was sampled, which cannot separate them.

		Related
		-------
		focal_surface : Supplies the samples.
		"""
		keys = ('z0', 'astig', 'phi_astig', 'c20', 'c22', 'phi22')
		good = xp.isfinite(z)
		r, p, zz = rho[good], phi[good], z[good]
		if r.size < 6:
			return {k: float('nan') for k in keys}
		one_radius = bool(xp.allclose(r, r[0]))
		cols = [xp.ones_like(r), xp.cos(2 * p), xp.sin(2 * p)]
		if not one_radius:					# r^2 terms are only separable with >1 radius
			cols += [r**2, r**2 * xp.cos(2 * p), r**2 * xp.sin(2 * p)]
		coef, *_ = xp.linalg.lstsq(xp.stack(cols, axis=1), zz, rcond=None)
		z0, a2c, a2s = (float(v) for v in coef[:3])
		out = {'z0': z0, 'astig': float(xp.hypot(a2c, a2s)),
			   'phi_astig': float(xp.arctan2(a2s, a2c) / 2)}
		if one_radius:
			out.update({'c20': float('nan'), 'c22': float('nan'),
						'phi22': float('nan')})
		else:
			c20, c2c, c2s = (float(v) for v in coef[3:])
			out.update({'c20': c20, 'c22': float(xp.hypot(c2c, c2s)),
						'phi22': float(xp.arctan2(c2s, c2c) / 2)})
		return out

	def beam_waists(self, axis:Literal['x','y']='x', sigma0:xp.ndarray=None) -> dict:
		r"""Locate the beam-envelope waists (minimum-width planes), in metres.

		The covariance mode's counterpart of a crossover. Transporting
		:math:`\Sigma' = M\Sigma M^T`, the RMS width :math:`\sqrt{\Sigma_{11}}`
		is stationary where the position-angle correlation vanishes:

		.. math::

			\frac{d\Sigma_{11}}{dz} = 2\Sigma_{12} \;\Rightarrow\;
			\text{waist at } \Sigma_{12} = 0

		which in free space is the closed form ``dz = -Σ₁₂/Σ₂₂`` and inside a
		thick lens body follows the same ``cos/sin`` law as the plane
		conditions. Unlike a geometric crossover a waist has **finite width**,
		and it sits slightly off the geometric focus — that displacement is the
		emittance-driven focal shift, which this reports directly.

		Parameters
		----------
		axis : {'x', 'y'}, optional
			Transverse axis, by default ``'x'``.
		sigma0 : xp.ndarray, optional
			Entrance covariance for this axis, ``[[<xx>, <xx'>], [<xx'>,
			<x'x'>]]`` (m², m·rad, rad²). ``None`` (default) takes it from the
			column's ``Source`` via :meth:`propagate_moments` on a copy.

		Returns
		-------
		dict
			``{'z': ndarray, 'width': ndarray, 'emittance': float}`` — waist
			positions (metres), the RMS width ``sqrt(Σ₁₁)`` at each (metres),
			and the invariant emittance ``sqrt(det Σ)`` (m·rad).

		Raises
		------
		ValueError
			If no entrance covariance is available and the column has no
			``Source`` to derive one from.

		Related
		-------
		conjugate_planes : The system's (emittance-free) geometric planes.
		propagate_moments : The covariance transport this mirrors.

		Notes
		-----
		The emittance is a transport invariant, so it is reported once rather
		than per plane; a waist's width is then ``emittance/sqrt(Σ₂₂)`` there.

		Examples
		--------
		>>> w = scope.beam_waists()                            # doctest: +SKIP
		>>> w['z'], w['width'], w['emittance']                 # doctest: +SKIP
		"""
		from .seashells import as_ndarray
		if sigma0 is None:
			scope = deepcopy(self)			# do not clobber this object's results
			scope.propagate_moments()
			cov = as_ndarray(scope.covariance_matrix)
			i = columnByName('x' if axis == 'x' else 'y')
			j = columnByName('xt' if axis == 'x' else 'yt')
			sigma0 = xp.asarray([[cov[0][i, i], cov[0][i, j]],
								 [cov[0][j, i], cov[0][j, j]]], dtype=float)
		S0 = xp.asarray(sigma0, dtype=float)
		# A perfectly PARALLEL seed has zero angular variance. That is a
		# legitimate beam -- it simply never focuses in free space, which the
		# per-segment solve already reports by finding no root there, and it
		# acquires angular spread at the first lens. Rejecting it would have
		# made this method able to express a point source but not a collimated
		# beam, i.e. the image family but not the diffraction family.
		if (not xp.all(xp.isfinite(S0)) or S0[0, 0] < 0 or S0[1, 1] < 0
				or S0[0, 0] + S0[1, 1] <= 0):
			raise ValueError("beam_waists needs a finite entrance covariance with "
							 "non-negative variances, at least one of them positive "
							 "(a beam with neither size nor divergence is not a "
							 "beam); pass sigma0=[[<xx>, <xx'>], "
							 "[<xx'>, <x'x'>]] explicitly.")
		emittance = float(xp.sqrt(max(xp.linalg.det(S0), 0.0)))
		zs, widths = [], []
		for z0, ele, L, M, block in self._accumulate_blocks(axis=axis):
			S = M @ S0 @ M.T				# covariance at this element's entrance
			# waist where Sigma_12 = 0; the same root condition as a plane, with
			# (P0, Q0) = (Sigma_12, Sigma_22) since d(Sigma_12)/ddz = Sigma_22
			for dz in self._waist_roots(ele, L, block, S):
				Md = block(dz) @ M
				Sd = Md @ S0 @ Md.T
				zs.append(z0 + dz)
				widths.append(float(xp.sqrt(max(Sd[0, 0], 0.0))))
		order = xp.argsort(xp.asarray(zs)) if zs else xp.asarray([], dtype=int)
		return {'z': xp.asarray(zs)[order] if zs else xp.asarray([]),
				'width': xp.asarray(widths)[order] if zs else xp.asarray([]),
				'emittance': emittance}

	def _all_elements(self) -> list:
		"""Every element in the column, flattened across sections.

		Used where an operation applies to the whole column rather than to one
		section — currently only suspending aberrations, which must reach every
		element the propagation will touch. Sections are included too, since a
		section may carry :attr:`MicroscopeSection.aberrations` of its own.

		Returns
		-------
		list
			The elements in column order, followed by the sections. Empty
			when the microscope has no sections yet.

		Raises
		------
		None

		Related
		-------
		elements.suspended_aberrations : The consumer.
		"""
		return ([e for sec in (self.sections or ()) for e in (sec.elements or ())]
				+ list(self.sections or ()))

	def propagate_ray(self, r0:xp.ndarray=None, z: float = None, verbose=False,
					   apply_aberrations:bool=True):
		"""Propagate rays through every section, carrying intensity/rotation across boundaries.

		Each section's exit intensity (``I``) and rotation (``R``) seed the next
		section, so both accumulate across the whole instrument. The flattened
		per-plane intensity and rotation are stored on ``self.I`` / ``self.R``,
		parallel to ``self.rays``.

		Parameters
		----------
		r0 : xp.ndarray, optional
			Initial geometric ray table fed to the first section. If ``None`` the
			first section generates rays from its ``Source``.
		z : float, optional
			Position within an element to propagate to, by default ``None``.
		verbose : bool, optional
			Print per-element progress, by default ``False``.

		apply_aberrations : bool, optional
			Whether elements' :attr:`elements.Element.aberrations` act, by
			default True. ``False`` runs the same propagation with every
			element ideal, which is how an aberrated result is compared
			against its own unaberrated reference. Costs nothing when
			nothing is aberrated.
		Returns
		-------
		xp.ndarray
			Flattened geometric rays, shape ``(n_planes, n_rays, len(convention))``.
		"""
		if not apply_aberrations:
			with suspended_aberrations(self._all_elements()):
				return self.propagate_ray(r0, z=z, verbose=verbose)
		r=r0 ; I_initial=None ; stacks=[]
		for n,s in enumerate(self.sections):
			#print("section",s)
			r1 = s.propagate_ray(z=z,r0=r,I_initial=I_initial,verbose=verbose)
			if I_initial is None:
				I_initial = r1.I_per_plane[0]
			# Carry the section's aperture transmissions to the next section's
			# apertures, as the section does between its own.
			for ele in s._propagation_elements():
				if ele.kind == "Aperture":
					I_initial = I_initial * float(getattr(ele, "transmission", 1.0))
			stacks.append(r1)
			r = r1[-1]
		self.rays = Rays.concatenate(stacks)
		self.I = self.rays.I_per_ray
		self.R = self.rays.R
		#print(self.rays.shape)
		self._planes = None
		return self.rays

	def propagate_moments(self, mu0:xp.ndarray=None, Sigma0:xp.ndarray=None, z: float = None,
						   apply_aberrations:bool=True, closure=None):
		"""Propagate beam moments through every section, chaining across boundaries.

		Envelope-mode analog of :meth:`propagate_ray`. Each section's exit moments
		seed the next section (eager re-chain), so the assembled instrument is always
		consistent. Flattened per-plane means and covariances are stored on
		``self.mu`` and ``self.covariance_matrix``.

		Parameters
		----------
		mu0 : xp.ndarray, optional
			Initial mean fed to the first section; seeded from its ``Source`` when ``None``.
		Sigma0 : xp.ndarray, optional
			Initial covariance fed to the first section; seeded from its ``Source`` when ``None``.
		z : float, optional
			Unused placeholder mirroring :meth:`propagate_ray`, by default ``None``.

		apply_aberrations : bool, optional
			Whether elements' :attr:`elements.Element.aberrations` act, by
			default True. ``False`` runs the same propagation with every
			element ideal, which is how an aberrated result is compared
			against its own unaberrated reference. Costs nothing when
			nothing is aberrated.
		closure : moments.MomentClosure, optional
			How moments above second order are supplied where a nonlinear
			element needs them, by default
			:class:`moments.GaussianMomentClosure`. Passed to every element,
			so the assumption in force is chosen once, at the call, rather
			than buried in the elements.
		Returns
		-------
		xp.ndarray
			Flattened per-plane covariance matrices, shape
			``(n_planes, len(convention), len(convention))``. Means are on ``self.mu``.
		"""
		if not apply_aberrations:
			with suspended_aberrations(self._all_elements()):
				return self.propagate_moments(mu0, Sigma0, z=z, closure=closure)
		from .seashells import make_covariance_signal, as_ndarray
		mu=mu0 ; S=Sigma0
		mus=[] ; Ss=[]
		for s in self.sections:
			s.propagate_moments(mu0=mu, Sigma0=S, z=z, closure=closure)
			cov = as_ndarray(s.covariance_matrix)		# raw (n_planes, 6, 6) for chaining
			for k in range(len(cov)):
				mus.append(s.mu[k]) ; Ss.append(cov[k])
			mu = s.mu[-1] ; S = cov[-1]
		self.mu = xp.asarray(mus)
		self.covariance_matrix = make_covariance_signal(xp.asarray(Ss), self.mu[:, columnByName('z')],
														convention, name=(self.name or 'microscope') + ' covariance')
		return self.covariance_matrix

	@property
	def covariance_beam(self):
		"""The propagated moments as a :class:`moments.CovarianceBeam`.

		A **view** over ``self.mu`` and ``self.covariance_matrix``, not a
		second copy: the driver keeps storing exactly what it always stored,
		and this wraps it so the resolution quantities — rms widths,
		position-angle correlations, emittance, and the principal axes of the
		real-space and angular blocks — are available without every caller
		re-deriving them from raw matrix entries.

		Returns
		-------
		moments.CovarianceBeam or None
			The beam, or ``None`` when nothing has been propagated yet.

		Raises
		------
		None

		Related
		-------
		propagate_moments : Produces the state this wraps.
		moments.CovarianceBeam : What the quantities mean.

		Examples
		--------
		>>> scope.propagate_moments()                      # doctest: +SKIP
		>>> scope.covariance_beam.emittance('x')[-1]       # doctest: +SKIP
		"""
		from .seashells import as_ndarray
		from .moments import CovarianceBeam
		if self.mu is None or self.covariance_matrix is None:
			return None
		source = next((e for sec in (self.sections or ())
					   for e in (sec.elements or ()) if isinstance(e, Source)), None)
		return CovarianceBeam(self.mu, as_ndarray(self.covariance_matrix),
							  wavelength=getattr(source, "wavelength", None))

	def propagate_wave(self, wave0=None, mode:Literal['fixed','scaled','hybrid']='fixed',
					   s_min:float=1e-3, absorb:float=0.1,
				   crossover:Literal['flat','jump']='flat', rotate:bool=False,
					   apply_aberrations:bool=True):
		r"""Propagate a wavefield through every section, chaining boundaries.

		The one wave-optics analog of :meth:`propagate_ray`, covering all three
		wave representations via ``mode`` (see :meth:`Element.propagate_wave`).
		Each section's exit state seeds the next (eager re-chain), and all
		per-plane states are flattened by representation: ``mode='fixed'`` into
		a single calibrated ``(n_planes, ny, nx)`` ``Signal`` on ``self.wave``;
		``'scaled'``/``'hybrid'`` into the ``SignalSet`` (U stack + companion
		``s``/``R``/``tau``/``frame`` Signals on the shared plane-z axis) on
		``self.wave_scaled``. On ``mode='hybrid'`` the crossover (focal /
		back-focal) planes logged by the frame-switching engine are included,
		and their z positions are collected on ``self.crossovers``.

		Parameters
		----------
		wave0 : Signal or seashells._Wavefield or seashells._ScaledWavefield, optional
			Initial wavefield fed to the first section (representation matching
			``mode``); generated from its ``Source`` when ``None``.
		mode : {'fixed', 'scaled', 'hybrid'}, optional
			Wave representation, by default ``'fixed'``.
		s_min : float, optional
			Backstop crossover guard for the scaled/hybrid paths, by default
			``1e-3``.

		apply_aberrations : bool, optional
			Whether elements' :attr:`elements.Element.aberrations` act, by
			default True. ``False`` runs the same propagation with every
			element ideal, which is how an aberrated result is compared
			against its own unaberrated reference. Costs nothing when
			nothing is aberrated.
		Returns
		-------
		Signal or SignalSet or None
			The stacked result for the whole instrument (also on ``self.wave``
			/ ``self.wave_scaled``).

		Raises
		------
		ValueError
			``mode='scaled'`` only: a single frame reaching its ``s = 0``
			crossover (use ``mode='hybrid'``).

		Related
		-------
		wavefield_at : Reconstruct the physical wave at a requested plane.
		crossovers : Focal-plane positions found by the hybrid run.
		"""
		if not apply_aberrations:
			with suspended_aberrations(self._all_elements()):
				return self.propagate_wave(wave0, mode=mode, s_min=s_min, absorb=absorb,
										   crossover=crossover, rotate=rotate)
		f = wave0
		planes=[]
		for s in self.sections:
			s.propagate_wave(wave0=f, mode=mode, s_min=s_min, absorb=absorb, crossover=crossover, rotate=rotate)
			sec_planes = s._wave_planes if mode == 'fixed' else s._wave_scaled_planes
			planes.extend(sec_planes)
			f = sec_planes[-1]
		if mode == 'fixed':
			self.wave = _stack_wavefields(planes, name=(self.name or 'microscope') + ' wave',
										  markers=self._display_markers())
			return self.wave
		self._wave_scaled_planes = planes
		if mode == 'hybrid':
			from .seashells import read_scaled_wavefield, scaled_frame_tag as _scaled_plane_tag
			self.crossovers = [read_scaled_wavefield(p)[7] for p in planes
							   if (_scaled_plane_tag(p) or "").startswith("crossover")]
			self._log_conjugate_planes()
		self.wave_scaled = _stack_scaled_wavefields(planes, name=(self.name or 'microscope') + ' scaled wave',
													markers=self._scaled_wave_markers(mode), mode=mode)
		# The physical wave is an analysis of the scaled result, applied by
		# default so it sits in the result's Analysis (Eric, 2026-12-17).
		self.wave_physical = None
		if self.wave_scaled is not None and self.physical_detector is not None:
			self.wave_physical = self.physical_wave()
		return self.wave_scaled

	def _scaled_wave_markers(self, mode:Literal['scaled','hybrid']) -> list:
		"""The marks a scaled run's result carries: the column's, and what the run found.

		Parameters
		----------
		mode : {'scaled', 'hybrid'}
			The run. A hybrid run adds its crossovers and the image planes it
			logged.

		Returns
		-------
		list of dict
			Marker requests as :func:`seashells.make_wavefield_signal` takes them.

		Raises
		------
		None
		"""
		markers = self._display_markers()
		if mode == 'hybrid':
			markers += [{"kind": "crossover", "label": "crossover", "z": float(zc)}
						for zc in (self.crossovers or ())]
			if self.image_planes:
				markers += [{"kind": "image", "label": "image", "z": float(zi)}
							for zi in self.image_planes.get('x', ())]
		return markers

	#: The virtual detector :meth:`propagate_wave` puts a scaled or hybrid
	#: result on by default (``{"pixels": ..., "pixel_size": ...}``, metres);
	#: ``None`` skips that analysis. A class attribute, so it is configuration
	#: and never part of a saved column; set it on an instance to change it.
	physical_detector = {"pixels": 256, "pixel_size": 2e-6}

	def physical_wave(self, pixels:int|Sequence[int]|None=None, pixel_size:float|None=None,
					  record:bool=True):
		r"""The stored scaled wave on a fixed physical detector grid, as a recorded analysis.

		Runs :data:`seashells.physical_wave_node` on :attr:`wave_scaled`: every
		logged plane reconstructed in metres and resampled onto one virtual
		detector of ``pixels`` pixels of ``pixel_size`` (see
		:func:`seashells.scaled_wave_physical`). The call is recorded in the
		scaled result's Analysis like any node call, so the physical wave
		travels with the scaled one. :meth:`propagate_wave` calls this once
		with :attr:`physical_detector` and stores the result on
		:attr:`wave_physical`; call it again for another grid.

		Parameters
		----------
		pixels : int or Sequence[int] or None, optional
			Detector pixels per side, or ``(ny, nx)``; by default
			:attr:`physical_detector`'s.
		pixel_size : float or None, optional
			Detector pixel size (metres); by default :attr:`physical_detector`'s.
		record : bool, optional
			``True`` (default) runs the node, so the call is recorded in the
			scaled result's Analysis. ``False`` returns the same Signal
			without recording it: it then has its own, empty Analysis, and
			saving it does not carry the scaled wave (nor saving the scaled
			wave it). A live viewer that ships each result on its own uses
			this.

		Returns
		-------
		Signal or None
			The complex physical wavefield ``(z, y, x)`` in metres; ``None``
			when sea_eco is absent.

		Raises
		------
		RuntimeError
			If no scaled or hybrid result is stored (run
			``propagate_wave(mode='hybrid')`` first).
		ValueError
			If the grid is not a positive pixel count and pixel size.

		Related
		-------
		wavefield_at : One plane, on its native grid or a prescribed one.
		seashells.scaled_wave_physical : The reconstruction itself.

		Examples
		--------
		>>> mic.propagate_wave(mode='hybrid')        # doctest: +SKIP
		>>> mic.physical_wave(pixels=512, pixel_size=1e-6)  # doctest: +SKIP
		"""
		from .seashells import physical_wave_node, scaled_wave_physical, DEFAULT_PHYSICAL_DETECTOR
		if self.wave_scaled is None:
			raise RuntimeError("No scaled wave is stored: run propagate_wave(mode='hybrid') "
							   "or mode='scaled' first.")
		if physical_wave_node is None:
			return None
		detector = self.physical_detector or DEFAULT_PHYSICAL_DETECTOR
		mode = self.wave_scaled["U"].metadata.get("propagation_mode", None)
		keywords = dict(pixels=detector["pixels"] if pixels is None else pixels,
						pixel_size=detector["pixel_size"] if pixel_size is None else pixel_size,
						markers=self._scaled_wave_markers(mode or 'scaled'))
		if not record:
			return scaled_wave_physical(self.wave_scaled, **keywords)
		return physical_wave_node.execute(self.wave_scaled, **keywords)

	def _log_conjugate_planes(self):
		r"""Log the conjugate family the wave's own frame does **not** cross.

		A scaled frame is a reference ray, so a hybrid run finds only the family
		its seed belongs to: a flat (parallel) seed makes ``s ∝ A``, so ``s = 0``
		is a **diffraction** plane, while a point seed makes ``s ∝ B`` and finds
		**image** planes. The usual source is flat, so a run logs back-focal
		planes and never sees the image planes at all.

		The missing family is the *other* column of the same transfer matrix, so
		rather than tracking a second "shadow" frame through the engine — a
		second implementation of a walk that already exists, free to drift from
		the first — this asks :meth:`conjugate_planes` for both families and
		logs an actual wavefield at each plane the run did not already produce.
		Planes reachable only through an element body are skipped rather than
		approximated; :meth:`subdivided` cuts the column for those.

		Appends to ``_wave_scaled_planes`` (kept sorted by z) and sets
		:attr:`image_planes` and :attr:`diffraction_planes` to
		``{'x': ndarray, 'y': ndarray}``.

		Returns
		-------
		None

		Related
		-------
		conjugate_planes : Supplies both families, exactly.
		_scaled_plane_at : Produces the field at a plane the run did not log.
		crossovers : The family the frame itself crossed.
		"""
		from .seashells import read_scaled_wavefield, scaled_frame_tag
		self.image_planes, self.diffraction_planes = {}, {}
		extra = []
		for axis in ('x', 'y'):
			try:
				fam = self.conjugate_planes(axis=axis, method='frame')
			except (ValueError, NotImplementedError):
				# a non-symplectic body, or optics the walk cannot express:
				# the wave run itself is still valid, so degrade rather than fail
				self.image_planes[axis] = xp.asarray([])
				self.diffraction_planes[axis] = xp.asarray([])
				continue
			self.image_planes[axis] = fam['image']
			self.diffraction_planes[axis] = fam['diff']
			for z in fam['image']:
				try:
					pl = self._scaled_plane_at(float(z))
				except (ValueError, RuntimeError):
					continue					# inside a body, or off the logged span
				if scaled_frame_tag(pl) is None:
					from .seashells import make_scaled_wavefield_signal, scaled_frame_crossover
					U, dxi, deta, lam, sc, R, tau, zp = read_scaled_wavefield(pl)
					pl = make_scaled_wavefield_signal(
						U, dxi, deta, lam, sc, R, tau, z=zp,
						z_cross=scaled_frame_crossover(pl), tag=f"image-{axis}",
						name=getattr(pl, "name", "scaled wavefield"))
					extra.append(pl)
		if extra:
			planes = list(self._wave_scaled_planes) + extra
			planes.sort(key=lambda pl: read_scaled_wavefield(pl)[7] or 0.0)
			self._wave_scaled_planes = planes

	def _element_spans(self):
		r"""Every element's ``(entrance z, length, element)`` in column order.

		A flat view across sections, used wherever a query needs to know what
		occupies a stretch of the column.

		Returns
		-------
		list of tuple
			``(z0, length, element)`` sorted by ``z0`` (metres).

		Related
		-------
		_acts_on_rays : Whether one of these is more than free space.
		_accumulate_blocks : Walks the same flattened list.
		"""
		spans = [(sec.position + (ele.position or 0.0),
				  getattr(ele, "length", 0) or 0.0, ele)
				 for sec in self.sections for ele in sec.elements]
		return sorted(spans, key=lambda e: e[0])

	@staticmethod
	def _acts_on_rays(ele, length:float, tol:float=1e-12) -> bool:
		r"""Whether an element does anything a free drift would not.

		Asked of the element's own optics rather than its type: an element is
		transparent exactly when its transfer block over its own length is the
		free-space block ``[[1, L], [0, 1]]`` on **both** axes. That covers a
		named drift, a zero-strength lens and a fiducial marker alike, without
		this module knowing any element class — and it correctly treats an
		astigmatic element as acting even if one axis happens to be free.

		Parameters
		----------
		ele : Element
			The element to test.
		length : float
			Its length (metres).
		tol : float, optional
			Absolute tolerance on the block comparison, by default 1e-12.

		Returns
		-------
		bool
			True if the element acts; False if it is equivalent to free space.
			An element whose block cannot be built is reported as **acting**,
			since an unknown optic must not be assumed transparent.

		Related
		-------
		_scaled_plane_at : Refuses to advance a field through an acting element.
		"""
		free = xp.asarray([[1.0, float(length)], [0.0, 1.0]])
		for axis in ('x', 'y'):
			try:
				blk = xp.asarray(ele.transfer_block(axis=axis), dtype=float)
			except (NotImplementedError, ValueError, TypeError):
				return True						# unknown optic: never assume free
			if not xp.allclose(blk, free, atol=tol):
				return True
		return False

	def _scaled_plane_at(self, z:float, tol:float=1e-12):
		r"""The scaled wavefield **exactly** at ``z``, not merely near it.

		Returns the logged plane when one sits at ``z``; otherwise advances the
		nearest logged plane *upstream* of ``z`` through the intervening free
		space, which is exact — a scaled free segment has a closed-form
		``(s, R, Δτ)`` update. It deliberately **refuses** rather than
		approximating when an element lies in between, because carrying the
		field through an element means running that element's optics, which is
		the propagation engine's job, not a query's.

		Parameters
		----------
		z : float
			Requested plane position (metres).
		tol : float, optional
			Distance within which a logged plane counts as *at* ``z``
			(metres), by default 1e-12.

		Returns
		-------
		Signal or seashells._ScaledWavefield
			Scaled wavefield at exactly ``z``.

		Raises
		------
		RuntimeError
			If no hybrid/scaled run has been made.
		ValueError
			If ``z`` is upstream of every logged plane, or an element lies
			between the nearest upstream plane and ``z``.

		Related
		-------
		wavefield_at : Reconstructs the physical field from this.
		subdivided : Cuts the column so a plane is logged inside a body.
		"""
		from .seashells import (read_scaled_wavefield, make_scaled_wavefield_signal,
								scaled_frame_crossover)
		from .waveoptics import propagate_free_scaled, axis_components, join_axes
		planes = getattr(self, "_wave_scaled_planes", None)
		if not planes:
			raise RuntimeError("No scaled wave planes: run propagate_wave(mode='hybrid') "
							   "before querying a plane.")
		zs = [read_scaled_wavefield(pl)[7] or 0.0 for pl in planes]
		near = int(xp.argmin(xp.abs(xp.asarray(zs) - z)))
		if abs(zs[near] - z) <= tol:
			return planes[near]
		upstream = [i for i, zi in enumerate(zs) if zi <= z + tol]
		if not upstream:
			raise ValueError(f"z = {z:g} m is upstream of every logged plane "
							 f"(first is {min(zs):g} m).")
		i = max(upstream, key=lambda j: zs[j])
		z0, dz = zs[i], z - zs[i]
		# a drift is free space, so only elements that *act* block the advance
		blocking = [(ez, eL, ele) for ez, eL, ele in self._element_spans()
					if ez + eL > z0 + tol and ez < z - tol
					and self._acts_on_rays(ele, eL)]
		if blocking:
			ez, eL, ele = blocking[0]
			where = f"at {ez:g} m" if eL == 0 else f"spanning {ez:g}-{ez + eL:g} m"
			raise ValueError(
				f"Cannot reach z = {z:g} m exactly: {type(ele).__name__} "
				f"{ele.name or ''!r} {where} lies between it and the nearest logged "
				f"plane at {z0:g} m. Re-run on self.subdivided([{z:g}]) so the "
				"propagation logs a plane there.")
		U, dxi, deta, wavelength, s, R, tau, _ = read_scaled_wavefield(planes[i])
		U, s, R, dtau = propagate_free_scaled(U, dxi, deta, wavelength, dz, s, R)
		tx, ty = axis_components(tau) ; dx_, dy_ = axis_components(dtau)
		return make_scaled_wavefield_signal(
			U, dxi, deta, wavelength, s, R, join_axes(tx + dx_, ty + dy_), z=z,
			z_cross=scaled_frame_crossover(planes[i]),
			name=getattr(planes[i], "name", "scaled wavefield"))

	def wavefield_at(self, z, target_dx:float=None, target_shape:tuple=None):
		r"""Reconstruct the physical wavefield ψ(x, y) at a logged plane.

		The scaled-run boundary the plan mandates: coordinate-transform the
		propagated reduced field back to physical x, y (handoff Eq 37) at the
		logged plane nearest ``z``, returning a standard calibrated wavefield
		``Signal`` that an external package (e.g. multislice) can consume.
		With a prescribed ``target_dx``/``target_shape``, U is band-limited
		resampled so the output lands exactly on the requested grid (Eq 44);
		otherwise the native grid ``Δx = |s|·Δξ`` is used (Eq 41). Runs
		:meth:`propagate_wave_scaled` first if no scaled result is stored.

		Parameters
		----------
		z : float or str
			Physical plane position (metres), or a named position (an element
			name from :attr:`named_positions`). The nearest *logged* plane is
			used — planes are logged after every finite-length element or
			aperture.
		target_dx : float, optional
			Prescribed physical pixel size (metres); ``None`` (default) keeps
			the plane's native pixel ``|s|·Δξ``.
		target_shape : tuple, optional
			Prescribed output shape ``(ny, nx)``; required with ``target_dx``.

		Returns
		-------
		Signal or seashells._Wavefield
			The reconstructed physical wavefield at the selected plane (the
			longitudinal carrier ``e^{ikz}`` is not applied).

		Raises
		------
		KeyError
			If ``z`` is a name not present in :attr:`named_positions`.

		Related
		-------
		propagate_wave : ``mode='scaled'/'hybrid'`` produces the states read here.
		waveoptics.reconstruct_physical_wave : The Eq 37/41/44 core.
		"""
		from .seashells import read_scaled_wavefield, make_wavefield_signal
		from .waveoptics import reconstruct_physical_wave
		if getattr(self, "_wave_scaled_planes", None) is None:
			self.propagate_wave(mode='hybrid')
		if isinstance(z, str):
			z = self.named_positions[z]
		zs = []
		for p in self._wave_scaled_planes:
			zi = read_scaled_wavefield(p)[7]
			zs.append(zi if zi is not None else 0.0)
		plane = self._scaled_plane_at(float(z))
		U, dxi, deta, wavelength, s, R, tau, z_plane = read_scaled_wavefield(plane)
		psi, dx, dy = reconstruct_physical_wave(U, dxi, deta, wavelength, s, R,
												target_dx=target_dx, target_shape=target_shape)
		return make_wavefield_signal(psi, dx, dy, wavelength, z=z_plane,
									 name=(self.name or 'microscope') + f' wavefield at z={z_plane:g}')

	@property
	def rays_signalset(self):
		"""A sea_eco ``SignalSet`` view of the traced rays (rays + I + R).

		A **property**, and deliberately not stored: it is a view built from
		``rays``/``I``/``R``, which are the storage. Rebuilding it costs a
		wrap; keeping a second copy in step with them costs correctness.

		Wraps the most recent ray-mode result (``self.rays``/``self.I``/``self.R``)
		as a calibrated ``SignalSet`` via the seashells seam, propagating first if
		needed. This is the Signal-backed container form of the ray result; the raw
		arrays remain the primary working representation.

		Returns
		-------
		SignalSet or None
			SignalSet of ``[rays, I, R]``; ``None`` if sea_eco is unavailable.

		Related
		-------
		seashells.make_rays_signalset : Builds the SignalSet.
		"""
		from .seashells import make_rays_signalset
		if self.rays is None:
			self.propagate_ray()
		return make_rays_signalset(self.rays, self.I, self.R, convention,
								   name=(self.name or 'microscope') + ' rays')

	def _display_markers(self) -> list:
		"""The section and element markers a display Signal of this column carries.

		The overlays :meth:`show` draws on the ray diagram that come from the
		column's own description: a span per section (:attr:`named_sections`)
		and a line per named element (:attr:`named_positions`). Plane markers
		depend on a stored result, so each view adds its own.

		Returns
		-------
		list of dict
			Sections first (``{"kind": "section", "label", "z0", "z1"}``,
			zero-length ones omitted), then elements (``{"kind": "element",
			"label", "z"}``, unnamed ones omitted), in metres.

		Raises
		------
		None

		Related
		-------
		MicroscopeSection._display_markers : The section-level counterpart.
		_stored_plane_markers : The ray diagram's plane markers.

		Notes
		-----
		Reads the description only: nothing is propagated and the column is
		never copied, so a model bound to a live backend is safe.
		"""
		markers = [{"kind": "section", "label": k, "z0": a, "z1": b}
				   for k, (a, b) in self.named_sections.items() if b > a]
		markers += [{"kind": "element", "label": k, "z": z}
					for k, z in self.named_positions.items() if k]
		return markers

	def ray_diagram_signal(self, axis:Literal["x","y"]="x",
						   frame:Literal["rotating","lab"]="rotating"):
		"""The stored rays as a ray-diagram Signal, with column markers.

		The data behind :meth:`show`'s ray diagram, for a renderer that is
		not matplotlib. A **derived** view, built on every call and never
		stored -- the stored ``rays``/``I``/``R`` are the storage (see
		``notes/eric/PLAN_2026-08-25_derived-signal-properties.md``).

		Shape ``[ray, plane_z]``: the transverse position (metres) of every
		ray at every logged plane, in the chosen frame, NaN once an aperture
		has blocked the ray (plot2D's ``'ghosting'``). ``plane_z`` carries the
		logged plane positions as they are, repeats at section boundaries and
		zero-length apertures included. Section spans, named elements and the
		diffraction/image planes travel as PLOT-8 ``Span``/``Line``
		annotations along ``plane_z``. The planes are the ones plot2D overlays
		-- ``findPlanes`` on these stored rays -- so nothing is re-traced and
		the column is never copied (a model bound to a live backend cannot
		be).

		Parameters
		----------
		axis : {'x', 'y'}, optional
			Transverse coordinate to show, by default ``'x'``. The conjugate
			planes marked are this axis's.
		frame : {'rotating', 'lab'}, optional
			``'rotating'`` (default) converts to the Larmor frame exactly as
			:func:`postprocessing.plot2D` does; ``'lab'`` uses the stored
			columns.

		Returns
		-------
		Signal or seashells._DisplaySignal
			See :func:`seashells.make_ray_diagram_signal` for dimensions,
			units and metadata. The fallback is returned when sea_eco is
			absent.

		Raises
		------
		RuntimeError
			If no rays are stored -- this never propagates.
		ValueError
			If ``axis`` or ``frame`` is not one of the documented values.

		Related
		-------
		MicroscopeSection.ray_diagram_signal : One section's share.
		show : The matplotlib figure of the same data.
		seashells.read_display_signal : Reads the data and markers back.

		Examples
		--------
		>>> scope.propagate_ray()                                # doctest: +SKIP
		>>> sig = scope.ray_diagram_signal(axis='y', frame='lab')   # doctest: +SKIP
		>>> sig.data.shape == (len(scope.rays[0]), len(scope.rays))  # doctest: +SKIP
		True
		"""
		from .seashells import make_ray_diagram_signal
		if self.rays is None:
			raise RuntimeError("this Microscope has no stored rays; call propagate_ray() first -- "
							   "ray_diagram_signal derives from the stored result and never "
							   "propagates.")
		rays = _as_rays(self.rays, self.I, self.R)
		positions, z = _ray_diagram_arrays(rays, axis, frame)
		markers = self._display_markers() + _stored_plane_markers(rays, axis)
		return make_ray_diagram_signal(positions, z, markers, axis=axis, frame=frame,
									   source=self.name or "microscope")

	def envelope_signal(self):
		"""The stored beam moments as an RMS-envelope Signal, with column markers.

		A **derived** view of :attr:`covariance_matrix` (via
		:attr:`covariance_beam`), built on every call and never stored. Shape
		``[quantity, z]``: the RMS widths ``sigma_x``, ``sigma_y`` (m) and
		``sigma_xt``, ``sigma_yt`` (rad) at every logged plane, with the same
		section and element markers as :meth:`ray_diagram_signal`.

		No diffraction/image-plane markers: the ray diagram takes those from
		its own stored trace, and the moments carry no trace to search.
		Borrowing whatever rays happen to be stored could mark planes of an
		older optics state, and computing fresh ones would mean a reference
		trace on a copy of the column -- which a model bound to a live backend
		cannot make.

		Returns
		-------
		Signal or seashells._DisplaySignal
			See :func:`seashells.make_envelope_signal`: the rows do not share
			a unit, so each row's unit is in metadata ``quantity_units``.

		Raises
		------
		RuntimeError
			If no moments are stored -- this never propagates.

		Related
		-------
		MicroscopeSection.envelope_signal : One section's share.
		beam_waists : Where these widths are stationary.
		postprocessing.beam_widths : The ``sigma_x``/``sigma_y`` rows as an array.

		Examples
		--------
		>>> scope.propagate_moments()                            # doctest: +SKIP
		>>> scope.envelope_signal().dimensions.get_names()       # doctest: +SKIP
		['quantity', 'z']
		"""
		beam = self.covariance_beam
		if beam is None:
			raise RuntimeError("this Microscope has no stored moments; call propagate_moments() "
							   "first -- envelope_signal derives from the stored result and never "
							   "propagates.")
		return _envelope_signal(beam, self._display_markers(), self.name or "microscope")

	def wave_cross_section_signal(self, conjugates:bool=True):
		"""The stored scaled-wave run as a ``|ψ(x, y=0, z)|`` cross-section Signal.

		The data :meth:`show` draws for ``kind='wave-scaled'``/``'wave-hybrid'``
		with no ``plane`` -- it draws from this Signal -- so a renderer that is
		not matplotlib receives exactly the figure's array. A **derived** view
		of the stored scaled planes, built on every call and never stored.

		Shape ``[x, z]``: each logged plane's centre row ``|ψ(x, 0)|``,
		reconstructed on its native grid, normalized to its own peak and
		resampled onto one 600-sample x axis (metres) spanning the widest
		plane. z is the **last** axis, the horizontal one, because that is how
		the figure is oriented and the axis its markers are authored for. Named
		elements, the hybrid run's crossovers and (with ``conjugates``) its
		logged image planes travel as PLOT-8 ``Line`` annotations along
		``z``. Every marker comes from the stored run: nothing is propagated
		and the column is never copied.

		Parameters
		----------
		conjugates : bool, optional
			Also mark the **image** planes the hybrid run logged
			(:attr:`image_planes` ``['x']``), by default True; a plain
			``'scaled'`` run logs none. :meth:`show` passes its own
			``conjugates`` through.

		Returns
		-------
		Signal or seashells._DisplaySignal
			See :func:`seashells.make_wave_cross_section_signal` for
			dimensions, units and metadata. The fallback is returned when
			sea_eco is absent.

		Raises
		------
		RuntimeError
			If no scaled or hybrid wave planes are stored -- this never
			propagates.

		Related
		-------
		show : Draws this Signal.
		crossovers : The focal planes the hybrid frame crossed.
		wavefield_at : The full transverse field at one plane.

		Notes
		-----
		Planes are individually peak-normalized: the view shows the beam's
		shape, not its absolute intensity. The z sampling is the run's own --
		one plane per element exit plus the hybrid frame events -- so a
		smoother section comes from propagating a :meth:`subdivided` copy.

		Examples
		--------
		>>> scope.propagate_wave(mode='hybrid')                  # doctest: +SKIP
		>>> scope.wave_cross_section_signal().dimensions.get_names()  # doctest: +SKIP
		['x', 'z']
		"""
		from .seashells import make_wave_cross_section_signal
		planes = getattr(self, "_wave_scaled_planes", None)
		if not planes:
			raise RuntimeError("No scaled wave planes: run propagate_wave(mode='hybrid') (or "
							   "mode='scaled') first -- wave_cross_section_signal derives from the "
							   "stored planes and never propagates.")
		profile, z, x = _wave_cross_section_arrays(planes)
		markers = [{"kind": "element", "label": k, "z": v}
				   for k, v in self.named_positions.items() if k]
		markers += [{"kind": "crossover", "label": "crossover", "z": float(zc)}
					for zc in (self.crossovers or ())]
		if conjugates and self.image_planes:
			markers += [{"kind": "image", "label": "image", "z": float(zi)}
						for zi in self.image_planes.get('x', ())]
		return make_wave_cross_section_signal(profile, z, x, markers,
											  source=self.name or "microscope")

	def collins_transfer(self, start:str|None=None, stop:str|None=None):
		r"""Contract the elements between two named elements into a Collins transfer.

		Parameters
		----------
		start : str, optional
			The transfer begins just after the element of this name; by
			default at the first element.
		stop : str, optional
			The transfer ends with the element of this name (included); by
			default at the last element.

		Returns
		-------
		collins.CollinsTransfer
			The contracted transfer; keep it and rebuild it when
			:meth:`~pySEA.rayTEM.collins.CollinsTransfer.is_current` is False.

		Raises
		------
		ValueError
			If a named element is not in the column, or ``stop`` comes before
			``start``.
		NotImplementedError
			For an element in the run with a supplied screen, or aberrated and off axis.

		Examples
		--------
		>>> transfer = scope.collins_transfer("sample", "CCD")  # doctest: +SKIP
		>>> ccd_wave = transfer.apply(exit_wave)                 # doctest: +SKIP
		"""
		from .collins import CollinsTransfer
		elements = [e for section in self.sections for e in section._propagation_elements()]
		names = [getattr(e, "name", None) for e in elements]
		first, last = 0, len(elements)
		if start is not None:
			if start not in names:
				raise ValueError(f"no element named {start!r} in the column.")
			first = names.index(start) + 1
		if stop is not None:
			if stop not in names:
				raise ValueError(f"no element named {stop!r} in the column.")
			last = names.index(stop) + 1
		if last < first:
			raise ValueError(f"{stop!r} comes before {start!r} in the column.")
		return CollinsTransfer(elements[first:last])

	def propagate_wave_collins(self, wave0=None, start:str|None=None, stop:str|None=None,
							   apply_aberrations:bool=True):
		r"""Propagate a wavefield through the column in contracted Collins steps.

		rayTEM's fifth propagation mode: each run of linear elements between
		apertures is carried in one Collins (linear canonical) step of its ray
		map, across lenses, drifts, crossovers, Larmor rotation and rotated
		quadrupoles alike (:mod:`~pySEA.rayTEM.collins`). Separate from the
		scaled/hybrid walker of :meth:`propagate_wave`, which it does not
		replace.

		Parameters
		----------
		wave0 : Signal or seashells wavefield fallback, optional
			Initial wavefield in any representation. If ``None`` and the column
			starts with a ``Source``, its fixed-grid wave is used.
		start, stop : str, optional
			Element names bounding the run, as :meth:`collins_transfer`.
		apply_aberrations : bool, optional
			``False`` suspends every element's aberrations for the run. By
			default True: each aberrated element ends a contracted run and is
			walked (:meth:`~pySEA.rayTEM.collins.CollinsTransfer._walk`).

		Returns
		-------
		Signal or seashells._CollinsWavefield
			The wave at the run's end, also stored on ``self.wave_collins``.

		Raises
		------
		UserWarning
			If ``wave0`` is ``None`` and the column does not start with a ``Source``.
		ValueError
			From :meth:`collins_transfer`.
		NotImplementedError
			For an element in the run with a supplied screen, or aberrated and off axis.

		Related
		-------
		collins_transfer : Keep the contracted transfer and reuse it.
		"""
		if wave0 is None:
			first = self.sections[0].elements[0] if self.sections and self.sections[0].elements else None
			if not isinstance(first, Source):
				raise UserWarning("The column does not start with a Source, and no wave0 provided to propagate_wave_collins.")
			wave0 = first.wave(mode='fixed')
		elements = [e for section in self.sections for e in section._propagation_elements()]
		with suspended_aberrations(elements + list(self.sections), not apply_aberrations):
			self.wave_collins = self.collins_transfer(start, stop).apply(wave0)
		return self.wave_collins

	def propagate(self, *args, kind:Literal["ray","rays","moments","envelope","covariance","wave","wave-scaled","wave_scaled","wave-hybrid","wave_hybrid","wave-collins","wave_collins"]="ray", **kwargs):
		"""Unified propagation dispatcher across the three modes.

		Routes to :meth:`propagate_ray`, :meth:`propagate_moments`, or
		:meth:`propagate_wave` according to ``kind``; all arguments are forwarded
		unchanged to the selected method.

		Parameters
		----------
		*args
			Positional arguments forwarded to the selected ``propagate_*`` method.
		kind : {'ray','rays','moments','envelope','covariance','wave'}, optional
			Propagation mode, by default ``'ray'``.
		**kwargs
			Keyword arguments forwarded to the selected ``propagate_*`` method.

		Returns
		-------
		object
			Whatever the selected ``propagate_*`` method returns.

		Raises
		------
		ValueError
			If ``kind`` is not a recognized propagation mode.
		"""
		method, forced = _propagate_method_name(kind)
		return getattr(self, method)(*args, **{**kwargs, **forced})

	# property for planes ("microscope.planes" instead of "postprocessing.findPlanes(microscope)"), which avoids the need to recalculate planes a bunch of times.
	@property
	def planes(self):
		if self._planes is None:
			if self.rays is None:
				self.propagate_ray()
			self._planes = findPlanes(self.rays,"x")
		return self._planes

	# TODO self.rays should be a property, self._rays should hold the previously-calculated rays. self.rays should do a hash on the microscope (use repr?) to check if the microscope has changed. if so, re-call propagate_ray, else, return self._rays.
	#@property
	#def rays():

	@property
	def named_sections(self):
		return { s.name+" ("+str(i)+")":[s.position,s.position+s.length] for i,s in enumerate(self.sections) }

	def show(self, kind:Literal["ray","rays","moments","envelope","covariance","wave","wave-scaled","wave_scaled","wave-hybrid","wave_hybrid"]="ray",
			 filename=None, title=None, ylims=None, zlims=None, regenerate=True, plt_ax=None,
			 plane:int|float|str=None, zpts=None, conjugates:bool=True):
		"""Visualize a propagation result.

		``kind="ray"`` draws the usual ray diagram (with element/plane overlays).
		``kind="moments"`` and ``kind="wave"`` delegate to the result **Signal's own**
		``.show()``: the covariance matrix at one plane, and the wavefield intensity
		``|E|²`` at one plane, respectively (sea_eco's ``Signal.show`` renders ≤2D, so a
		single z-plane is selected via ``plane``). ``kind="wave-scaled"`` /
		``"wave-hybrid"`` show the scaled-Fresnel result: with no ``plane``, the
		``|ψ(x, y=0, z)|`` **cross-section** — the wave analog of the ray diagram,
		with element and crossover annotations; with a ``plane`` (index into the
		logged planes, a z in metres, or a named position like ``"sample"``),
		the reconstructed physical ``|ψ|²`` at that plane via the wavefield
		Signal's own ``.show()``.

		Parameters
		----------
		kind : {'ray','rays','moments','envelope','covariance','wave','wave-scaled','wave-hybrid'}, optional
			Which propagation result to show, by default ``'ray'``
			(underscore aliases accepted).
		filename : str, optional
			If given, save the figure here instead of showing it.
		title : str, optional
			Plot title.
		ylims, zlims : sequence, optional
			Axis limits for the ray diagram (``kind='ray'`` only).
		regenerate : bool, optional
			Re-propagate before plotting, by default ``True``.
		plt_ax : matplotlib axis, optional
			Draw into an existing axis instead of creating one.
		plane : int, float, or str, optional
			Which plane to image. ``kind='wave'``/``'moments'``: an integer
			z-plane index, ``None`` (default) meaning the last plane. The
			scaled kinds: ``None`` draws the cross-section; an integer indexes
			the logged planes, a float selects the nearest plane to that z
			(metres), and a string a named position (e.g. ``"sample"``) or a
			crossover z from :attr:`crossovers`.
		zpts : float or Sequence[float], optional
			Scaled kinds only: plot from a temporary :meth:`subdivided` copy of
			this column, for denser z sampling than the stored element list
			gives (a max drift spacing in metres, or explicit absolute z
			positions to cut at). A float ``plane`` is added to the cut set so
			that plane is logged exactly instead of snapping to the nearest
			existing one. The copy is propagated on the spot and discarded —
			this object's own stored result is never touched (so ``regenerate``
			does not apply to it).
		conjugates : bool, optional
			Scaled cross-section only: also annotate the **image** planes the
			hybrid run logged (:attr:`image_planes`, magenta dash-dot)
			alongside its own crossovers (cyan dotted), by default True.

		Returns
		-------
		None

		Raises
		------
		ValueError
			If ``kind`` is not one of the documented values, or ``zpts`` is
			given for a kind that does not support it.

		Related
		-------
		propagate_ray, propagate_moments, propagate_wave, wavefield_at
		subdivided : Builds the denser column ``zpts`` propagates.
		wave_cross_section_signal : The cross-section data, drawn by
			``_scaled_wave_cross_section``.

		Examples
		--------
		>>> scope.show(kind='wave-hybrid')                       # doctest: +SKIP
		>>> scope.show(kind='wave-hybrid', zpts=5e-3)            # doctest: +SKIP
		>>> scope.show(kind='wave-hybrid', plane='sample')       # doctest: +SKIP
		>>> scope.show(kind='wave-hybrid', plane=scope.crossovers[0])  # doctest: +SKIP
		"""
		if zpts is not None and kind not in ("wave-scaled","wave_scaled","wave-hybrid","wave_hybrid"):
			raise ValueError(f"zpts is only supported for the scaled wave kinds, not {kind!r}; "
							 "call subdivided(zpts) and propagate that copy for other kinds.")
		# --- ray diagram (unchanged behavior) ---
		if kind in ("ray","rays"):
			if self.rays is None or regenerate:
				self.propagate_ray()
			sections = self.named_sections
			if zlims is None:
				zs = self.rays[:,0,columnByName("z")]
				zlims = [ xp.amin(zs),xp.amax(zs) ]
			plot2D(self.rays, zpts=self.named_positions, sections=sections, filename=filename, title=title, ylims=ylims, xlims=zlims,plt_ax=plt_ax)
			return
		# --- delegate to the result Signal's own .show() (sea_eco renders <=2D) ---
		import matplotlib.pyplot as plt
		from .seashells import read_wavefield, make_wavefield_signal
		ax = plt_ax if plt_ax is not None else plt.subplots()[1]
		if kind in ("moments","envelope","covariance"):
			idx = -1 if plane is None else plane
			if self.covariance_matrix is None or regenerate:
				self.propagate_moments()
			self.covariance_matrix[idx].show(ax=ax)			# 6x6 covariance at one plane
			if title:
				ax.set_title(title)
		elif kind == "wave":
			idx = -1 if plane is None else plane
			if self.wave is None or regenerate:
				self.propagate_wave()
			data, dx, dy, wavelength, zvals = read_wavefield(self.wave)
			zval = float(zvals[idx]) if hasattr(zvals, "__len__") else 0.0
			# wavefield is complex; show |E|^2 as a calibrated 2D wavefield Signal
			make_wavefield_signal(xp.abs(data[idx])**2, dx, dy, wavelength, z=zval,
								  name="wavefield |E|^2").show(ax=ax)
			if title:
				ax.set_title(title)
		elif kind in ("wave-scaled","wave_scaled","wave-hybrid","wave_hybrid"):
			mode = 'hybrid' if 'hybrid' in kind else 'scaled'
			scope = self
			if zpts is not None:
				# denser sampling: propagate a temporary copy, leave self alone
				cuts = zpts
				if xp.ndim(zpts) > 0 and isinstance(plane, float):
					cuts = list(zpts) + [plane]			# log the requested plane exactly
				scope = self.subdivided(cuts)
				scope.propagate_wave(mode=mode)
			elif getattr(self, "_wave_scaled_planes", None) is None or regenerate:
				self.propagate_wave(mode=mode)
			if plane is None:
				# the wave analog of the ray diagram, drawn from the same
				# display Signal a renderer receives
				_scaled_wave_cross_section(
					scope.wave_cross_section_signal(conjugates=conjugates), ax,
					title=title or (self.name or 'microscope') + f" {mode} wave |ψ(x, 0, z)|")
			else:
				if isinstance(plane, (int, xp.integer)) and not isinstance(plane, bool):
					from .seashells import read_scaled_wavefield
					from .waveoptics import reconstruct_physical_wave
					U, dxi, deta, wavelength, s, R, tau, zval = \
						read_scaled_wavefield(scope._wave_scaled_planes[plane])
					psi, dx, dy = reconstruct_physical_wave(U, dxi, deta, wavelength, s, R)
				else:
					# named position or z in metres -> nearest logged plane
					psi, dx, dy, wavelength, zval = read_wavefield(scope.wavefield_at(plane))
				make_wavefield_signal(xp.abs(psi)**2, dx, dy, wavelength, z=zval,
									  name="wavefield |ψ|^2").show(ax=ax)
				if title:
					ax.set_title(title)
		else:
			raise ValueError(f"Unknown show kind {kind!r}; expected 'ray', 'moments', 'wave', "
							 "'wave-scaled', or 'wave-hybrid'.")
		if filename is not None:
			plt.gcf().savefig(filename)
		elif plt_ax is None:
			plt.show()

	def validate_schema(self,strict=True):
		"""Validate this microscope against the column naming schema.

		Checks every section name against the section vocabulary, then the
		element names inside each section that carries a recognised name.
		Sections named outside the vocabulary are left unmanaged.

		Parameters
		----------
		strict : bool or str, optional
			``True`` raises :class:`~pySEA.rayTEM.schema.SchemaError` on any
			violation, ``"warn"`` emits a :class:`UserWarning`, ``False``
			reports silently, by default True.

		Returns
		-------
		pySEA.rayTEM.schema.SchemaReport
			Findings for the whole column, in order.

		See Also
		--------
		pySEA.rayTEM.schema.validate_microscope : The underlying check.
		pySEA.rayTEM.schema.describe_schema : The vocabulary to name against.
		"""
		from .schema import validate_microscope
		return validate_microscope(self,strict=strict)

	# Basically just json dumps all attributes, with some special considerations to make the json more human-readable: "Microscope name","Section name","Element name" instead of just "name" for each, specified ordering of attributes (name always first), and nesting lists to go down from Microscope -> Section -> Element
	#: Attributes never written to JSON: propagation RESULTS, not the instrument.
	#: They are large arrays or Signals, they are regenerated by re-propagating,
	#: and several cannot be expressed in JSON at all.
	#: NOT named ``_JSON_EXCLUDE``: that is SEASerializable's own class-level
	#: policy (``data``, ``_values``, ``_parent``, ...), and shadowing it would
	#: REPLACE those rather than add to them -- breaking nested Signals and
	#: risking recursion through ``_parent``.
	_JSON_EXCLUDE_RESULTS = ("rays", "I", "R", "mu", "covariance_matrix", "wave",
					 "wave_scaled", "wave_physical", "_planes", "_wave_planes",
					 "_wave_scaled_planes", "crossovers", "image_planes",
					 "diffraction_planes")

	def save(self, filename:str,versioned=False) -> None:
		"""Write this microscope to ``<filename>.json``.

		Uses the flat rayTEM microscope layout shared with TWP20260820:
		``Microscope -> Sections -> Elements``. Runtime results and null values
		are omitted.

		Propagation **results** are excluded (:attr:`_JSON_EXCLUDE_RESULTS`): they are
		large arrays regenerated by re-propagating, and the file describes an
		instrument, not a run.

		Parameters
		----------
		filename : str
			Path **without** the ``.json`` suffix, which is appended.

		Returns
		-------
		None

		Raises
		------
		OSError
			If the file cannot be written.

		Related
		-------
		load_microscope : Reads this back, old layouts included.
		to_sea : The HDF5 form, which keeps the propagation results too.

		Notes
		-----
		SEA-envelope JSON written by earlier versions of this branch remains
		readable by :func:`load_microscope`.

		The column's ``Provenance`` is written in sea_eco's JSON form for that
		object (``Self`` and ``Relations``). :func:`load_microscope` builds a
		fresh column from the flat layout, which mints its own.
		"""

		# Versioning: if "microscope.json" exists, along with "microscope-v0.001.json" and "microscope-v0.002.json", then we'll rename existing file as "microscope-v0.003.json" before saving. so "microscope.json" is always the latest
		if versioned:
			if os.path.exists(filename+".json"):
				v=.0001
				while True:
					candidate = filename+"-v"+str(xp.round(v,4))+".json"
					if not os.path.exists(candidate):
						shutil.copy(filename+".json",candidate)
						break
					v+=.0001

		import json
		skip = set(self._JSON_EXCLUDE_RESULTS) | {"_arriving_current","format","sea_type","payload"}
		def clean(v):
			if isinstance(v,dict):
				return {k:clean(x) for k,x in v.items() if k not in skip and x is not None}
			if isinstance(v,(list,tuple)):
				return [clean(x) for x in v if x is not None]
			if isinstance(v,xp.ndarray):
				return clean(v.tolist())
			return v.item() if isinstance(v,xp.generic) else v
		jdict = {"Microscope name":self.name,"Sections":[]} | self.__dict__
		for k in ("sections",):
			jdict.pop(k,None)
		identity = jdict.pop("Provenance",None)		# a sea_eco Provenance: written in sea_eco's own JSON form below, not through clean()
		axes = jdict.pop("axes",None)
		if axes is not None:
			jdict["axes"] = axes.to_mapping()		# plain data; _load_legacy_microscope_json reads it back
		for section in self.sections:
			sdict = {"Section name":section.name,"position":section.position,
					 "length":section.length,"Elements":[]} | section.__dict__
			for k in ("elements","name"):
				sdict.pop(k,None)
			for element in section.elements:
				edict = {"Element name":element.name,"kind":element.kind,
						 "position":element.position} | element.__dict__
				if "_beam_current" in edict:
					edict["beam_current"] = edict.pop("_beam_current")
				for k in ("name","_position","rotation"):
					edict.pop(k,None)
				sdict["Elements"].append(edict)
			jdict["Sections"].append(sdict)
		jdict = clean(jdict)
		if identity is not None:
			identity_json = json.loads(identity.to_json())
			jdict["Provenance"] = identity_json.get("payload", identity_json)
		with open(filename + '.json', 'w') as f:
			json.dump(jdict,f,indent=4)

	def copy(self):
		return deepcopy(self)
		sections = [ s.copy() for s in self.sections ]
		dic = self.__dict__ ; dic["sections"]=sections
		allowed_kwargs = inspect.signature(Microscope).parameters.keys() # infer allowed kwargs from function itself, and filter down to only those.
		dic = { k:v for k,v in dic.items() if k in allowed_kwargs } # e.g., Source doesn't accept "length" even though it technically has one
		#print("creating new Microscope with dic",dic)
		print("section0 ids",id(sections[0]),id(self.sections[0]))
		return Microscope(**dic)

	# json file containing selected lens strengths. currently not limited to where they are in the column, so be careful of mixed condenser/projector settings
	# setting: optionally also write it as a Setting .sea (sea-pearl's settings): the file itself when it is this
	# setting (or new), else a setting held by it (a master). The JSON is written as before.
	def save_as_setting(self,setting_name,keys,setting=None):
		self.save_subset(setting_name,keys,kind="setting",setting=setting)

	# json file containing selected lens calibrations, but also conceivably things like element positions and lengths.
	def save_as_calibration(self,calibration_name,keys,setting=None):
		self.save_subset(calibration_name,keys,kind="calibration",setting=setting)

	# save a subset of element attributes, pass a dicts of: { elementName:[attribute1,attribute2] or elementName:attribute }
	def save_subset(self,name,keys,kind,setting=None):
		import json
		# always record kind ("setting" or "calibration"), name, version, timestamp
		jdict = {"kind":kind, "name":name, "version":0.001,
					"timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") }
		# loop through elements, save off each attribute
		for lens,k in keys.items():
			jdict[lens]={}
			if isinstance(k,str):
				k=[k]
			for kk in k:
				jdict[lens][kk] = getattr(self[lens],kk,None)
		# get ready to save off. if the file already exists, copy off old file and increment version number
		fout = kind+"s/"+name+'.json'
		if os.path.exists(fout):
			j_previous = json.loads("".join(open(fout).readlines()))
			move_to = fout.replace(".json","-v"+str(j_previous["version"]))+".json" # versioned filename
			move_to = move_to.replace(kind+"s/",kind+"s/old/")		# version-named files go "old" subfolder
			os.makedirs(kind+"s/old",exist_ok=True)
			shutil.move(fout,move_to)
			jdict["version"] = j_previous["version"]+0.001
		# save it off
		jdict = roundjson(jdict)
		os.makedirs(kind+"s",exist_ok=True)
		with open(fout, 'w') as f:
			json.dump(jdict, f,indent=4)
		# and as a Setting .sea, whose replaced versions go to archive/<SEA ID>.sea beside it
		if setting is not None:
			from pySEA.sea_pearl.settings import Setting
			target = Setting.open(setting,name=name)
			new = Setting.from_raytem_json(jdict,kv=target.kv)
			if target.name == name and not target.settings:
				new.Provenance = target.Provenance
				new.save(setting)
			else:
				target.put(new)
				target.save(setting)

	# setting: read it from a Setting .sea (the setting named setting_name, or one it holds) instead of settings/<name>.json
	def load_setting(self,setting_name,setting=None):
		self.load_subset(setting_name,kind="setting",setting=setting)

	def load_calibration(self,calibration_name,setting=None):
		self.load_subset(calibration_name,kind="calibration",setting=setting)

	def load_subset(self,name,kind,setting=None):
		import json
		if setting is not None:
			from pySEA.sea_pearl.settings import Setting
			found = Setting.load(setting).find(name)
			if found is None:
				raise KeyError("No setting "+repr(name)+" in "+str(setting))
			self.update_with_settings(found.raytem_settings("values" if kind=="setting" else "calibrations"))
			return
		jdict = json.loads("".join(open(kind+"s/"+name+".json").readlines()))
		settings = { k:d for k,d in jdict.items() if k not in ["name","kind","version","timestamp"] }
		self.update_with_settings(settings)

def roundjson(jdict): # given a nested series of dicts/lists containing strings/floats/ints, iterate through all iterables, find floats, and round them
	if isinstance(jdict,dict):
		for k,v in jdict.items(): # kinda dumb for a position of 0.1 to be floated to 0.09999999999999964
			#print("checking",k,v)
			if isinstance(v,float):
				#print("rounding")
				jdict[k] = xp.round(v,8)
			elif isinstance(v,(dict,list)):
				#print("recursing")
				jdict[k] = roundjson(v)
		#else:
		#	#print("ignore")
	elif isinstance(jdict,list):
		jdict = [ roundjson(v) for v in jdict ]
	else:
		return jdict
	return jdict

def load_section(filename):
	if ".sea" in filename:
		loaded = MicroscopeSection()
		loaded.from_sea(filename)
		return loaded

	with open(filename+".pkl",'rb') as f:
		obj = pickle.load(f)
	return obj 

def _load_legacy_microscope_json(jdict:dict) -> "Microscope":
	"""Rebuild a Microscope from the shared flat rayTEM JSON layout.

	That layout nested ``"Microscope name"`` / ``"Sections"`` / ``"Elements"``
	and maps each element by a ``kind`` string. Both current rayTEM and
	TWP20260820 write this interoperable representation.

	Parameters
	----------
	jdict : dict
		Parsed JSON in the legacy layout.

	Returns
	-------
	Microscope
		The reconstructed instrument.

	Raises
	------
	KeyError
		If an element's ``kind`` is not one this reader knows.

	Related
	-------
	load_microscope : Detects the layout and calls this.
	Microscope.save : Writes the current layout instead.
	"""
	import inspect
	# Older microscope JSON may contain null attributes; recursively remove them here if loader normalization is desired in the future.
	mapping = { "Drift":Drift, "QLens":Lens, "Thin lens":Lens, "Source":Source, "Dipole":Dipole, "Thin dipole":Dipole, "Quad":Quadrapole, "Thin quad":Quadrapole, "Aperture":Aperture } # TODO Eventually need to support all Element types from elements.py. and is there a way to map these automatically instead of explicitly?

	sections = []
	for section in jdict["Sections"]: # list of dicts, "section" is a dict
		elements = []
		for element in section["Elements"]: # list of dicts, "element" is a dict
			kind = element["kind"]
			func = mapping[kind]
			element["name"] = element.get("Element name",element.get("name")) # undo the custom mapping we did inside MicroscopeSection.save
			if isinstance(element["name"],str) and "None" in element["name"]: element["name"]=''
			element.pop("Element name",None) # delete "Element name" entry, if it exists (pop avoids KeyError with del)
			allowed_kwargs = inspect.signature(func).parameters.keys() # infer allowed kwargs from function itself, and filter down to only those.
			element = { k:v for k,v in element.items() if k in allowed_kwargs } # e.g., Source doesn't accept "length" even though it technically has one
			element = func(**element) # convert dict to Element object of correct type (see elements.py)
			elements.append(element)
		section["name"] = section.get("Section name",section.get("name")) # custom mappings at section level too
		if isinstance(section["name"],str) and "None" in section["name"]: section["name"]=''
		section.pop("Section name",None) ; section.pop("Elements",None) ; section.pop("elements",None)
		allowed_kwargs = inspect.signature(MicroscopeSection).parameters.keys()
		section = { k:v for k,v in section.items() if k in allowed_kwargs } # e.g., MicroscopeSection doesn't accept "length", it builds it itself
		section = MicroscopeSection(elements = elements, **section)
		sections.append(section)
	jdict["name"] = jdict.get("Microscope name", jdict.get("name", ""))	# tolerate a partial legacy file
	if isinstance(jdict["name"],str) and "None" in jdict["name"]: jdict["name"]=''
	jdict.pop("Microscope name",None) ; jdict.pop("Sections",None) ; jdict.pop("sections",None)
	allowed_kwargs = inspect.signature(Microscope).parameters.keys()
	jdict = { k:v for k,v in jdict.items() if k in allowed_kwargs }
	if isinstance(jdict.get("axes"),dict):
		jdict["axes"] = Axes.from_mapping(jdict["axes"])	# written by Microscope.save; older files have none
	return Microscope(sections = sections, **jdict)

# sanity check: nextposition-thisposition should equal thislength. this function is used by tests and full builder to verify successful moves
def check_lengths(section):
	if isinstance(section,MicroscopeSection):
		zs = xp.asarray( [ e.position for e in section.elements ] )
		ls = xp.asarray( [ getattr(e,"length",0) for e in section.elements ] )
	else:
		for s in section.sections:
			check_lengths(s)
		zs = xp.asarray( [ e.position for e in section.sections ] )
		ls = xp.asarray( [ e.length for e in section.sections ] )
	#print("check_lengths",section)
	dz = zs[1:]-zs[:-1] ; print(zs,ls)
	assert xp.sum( xp.absolute( dz-ls[:-1] ) ) < .00001

# look for gaps and overlaps, adjust positions and lengths of Drifts only, and combine unnamed Drifts. (we're using this instead of fixing gaps/overlaps while building inside of MicroscopeSection > __init__)
def repair(section, combine_drifts:bool=False):
	"""Close gaps and overlaps in a section's element list, in place.

	Walks the elements, adjusts the position and length of Drifts only so that
	each element starts where the previous one ended, grows or shrinks the
	section to match, and -- optionally -- merges neighbouring unnamed Drifts.
	Used instead of fixing the spacing while the section is being built.

	Parameters
	----------
	section : MicroscopeSection
		The section to repair. Modified in place.
	combine_drifts : bool, optional
		Whether adjacent unnamed Drifts may be merged into one, by default
		False (the element list is left exactly as written) -- see
		:class:`MicroscopeSection` for why that matters.

	Returns
	-------
	None
		``section`` is modified in place.

	Raises
	------
	None

	Related
	-------
	check_lengths : Assert that a repaired section is self-consistent.
	MicroscopeSection.__init__ : Calls this once the elements are stacked.

	Examples
	--------
	>>> repair(section, combine_drifts=False)               # doctest: +SKIP
	"""
	# FIRST ELEMENT CHECK: a first element placed past the section start needs
	# a leading drift (the i == 0 skip below covers nothing else); without it
	# the offset was silently dropped and everything downstream compressed by
	# exactly the missing distance (the long-standing section-insertion failure).
	e0 = section.elements[0]
	if (e0.position or 0) > 1e-7:
		section.elements.insert(0, Drift(length=e0.position, position=0))
	# check all elements and their preceeding neighbor
	for i,e in enumerate(section.elements):
		if i==0:
			continue
		em = section.elements[i-1] # element_minus. previous element
		dz = e.position - ( em.position + getattr(em,"length",0) )
		# GAPS, positive dz
		if 0 < dz and e.kind == "Drift" and e.name == "": # SLIDE AND LENGTHEN THIS UNNAMED DRIFT
			e._position -= dz ; e.length += dz
		elif 0 < dz and em.kind == "Drift": # NAMED DRIFT, OR OTHER ELEMENT TYPE. EXPAND PRECEEDING DRIFT
			em.length += dz
		elif 1e-7 < dz: # THIS AND PREVIOUS ARE BOTH IMMOVABLE/UNLENGTHENABLE, AND OUT OF TOLERANCE.
			section.elements.insert(i, Drift(length=dz,position=em.position+getattr(em,"length",0)) )
		# OVERLAPS, negative dz
		if dz < 0 and e.kind == "Drift" and e.name == "": # SLIDE AND SHORTEN THIS UNNAMED DRIFT
			e._position -= dz ; e.length += dz
		elif dz < 0 and em.kind == "Drift": # NAMED DRIFT, OR OTHER ELEMENT TYPE. SHORTEN PRECEEDING DRIFT
			em.length += dz
		elif dz < -1e-7: # THIS AND PREVIOUS ARE BOTH IMMOVABLE/UNLENGTHENABLE, AND OUT OF TOLERANCE. NO SOLUTION, RAISE ERROR
			print("WARNING",section,"HAS ELEMENTS",em,"AND",e,"WHICH OVERLAP AT INDEX",i)
		#: # GAP, BUT NAMED DRIFT OR OTHER ELEMENT TYPE. INSERT DRIFT

	# SPECIAL CASE: LAST ELEMENT VS SECTION.LENGTH:
	el = section.elements[-1]
	dz = section.length - ( el.position + getattr(el,"length",0) )
	# GAP, last section is drift, lengthen
	if 0 < dz and el.kind == "Drift":
		el.length += dz
	# OVERLAP: lengthen section
	if dz < 0:
		section.length -= dz
	# crawl the list backwards, look for pairs of Drifts (second one must be unnamed).
	# Skipped when the caller wants the element list exactly as written: adjacent
	# drifts are how a column asks for dense z sampling, since propagation logs a
	# plane per element. Merging them is tidy but silently removes the sampling --
	# it made Microscope.subdivided a no-op and cost two tests.
	for i in (range(len(section.elements)-1,0,-1) if combine_drifts else ()):
		e = section.elements[i]
		em = section.elements[i-1] # element_minus. previous element
		if em.kind == "Drift" and e.kind == "Drift" and e.name == "":
			em.length = getattr(em,"length",0) + getattr(e,"length",0)		# combine lengths into first Drift
			del section.elements[i]											# and delete the second

def load_microscope(filename:str) -> "Microscope":
	"""Load a microscope from ``.sea`` or ``.json``.

	Parameters
	----------
	filename : str
		Path. A ``.sea`` name is read as HDF5; anything else is treated as a
		JSON basename and ``.json`` is appended.

	Returns
	-------
	Microscope
		The reconstructed instrument.

	Raises
	------
	OSError
		If the file cannot be read.

	Related
	-------
	Microscope.save : Writes the JSON form.
	_load_legacy_microscope_json : Reads the superseded layout.

	Notes
	-----
	Two JSON layouts are accepted. The interoperable rayTEM layout is recognised
	by its ``"Sections"`` key. SEA-envelope files previously written by this
	branch remain readable through :meth:`SEASerializable.from_json`.
	"""
	if ".sea" in filename:
		loaded = Microscope()				# dummy of the right type for from_sea
		loaded.from_sea(filename)
		return loaded

	import json
	with open(filename + ".json") as f:
		jdict = json.load(f)

	if "Sections" in jdict or "Microscope name" in jdict:
		return _load_legacy_microscope_json(jdict)
	return Microscope.from_json(jdict)


#: What this class is in sea-sand's registered vocabulary; see
#: :attr:`~pySEA.sea_eco.architecture.base_structure.SEASerializable.seaid_clsid_prefixes`.
#: Assigned after the class body because the attribute is defined by sea_eco's
#: base, which :mod:`seashells` stubs out when sea_eco is absent -- the stub has
#: no such attribute, and rayTEM must still import without the ecosystem.
if getattr(Microscope, "seaid_clsid_prefixes", None) is not None:
	Microscope.seaid_clsid_prefixes = (MICROSCOPE_CLSID[:3],)
