"""The physical wave: a scaled or hybrid result on one fixed virtual detector grid."""

import numpy as np
import pytest

from pySEA.rayTEM import Drift, Lens, Microscope, MicroscopeSection, Source
from pySEA.rayTEM.seashells import (make_scaled_wave_signalset, read_wavefield, sea_available,
									scaled_wave_physical, scaled_wave_physical_plane)
from pySEA.rayTEM.waveoptics import fourier_resample, reconstruct_physical_wave

pytestmark = pytest.mark.skipif(not sea_available, reason="needs sea_eco for SignalSets")


def _column(detector="default"):
	"""A source, drift, f = 45 mm lens and drift.

	Parameters
	----------
	detector : dict or None or str, optional
		Set as the instance's ``physical_detector`` unless ``"default"``.

	Returns
	-------
	Microscope
		The column, not yet propagated.
	"""
	K = np.sqrt(1 / 45e-3)
	mic = Microscope(sections=[MicroscopeSection(elements=[
		Source(voltage=200, wave_shape=(64, 64), wave_extent=64 * 2.5e-7,
			   wave_kind="aperture", aperture_radius=5e-6),
		Drift(length=1e-3), Lens(strength=K, length=0.0, name="OL"), Drift(length=20e-3)])])
	if detector != "default":
		mic.physical_detector = detector
	return mic


def test_fourier_resample_keeps_a_band_limited_field_per_axis():
	"""A rectangular field resampled per axis keeps its band-limited content."""
	y, x = np.arange(16)[:, None], np.arange(24)[None, :]
	field = np.exp(2j * np.pi * (x / 24.0 + 2 * y / 16.0))
	out = fourier_resample(field, (1.0, 1.0), (32, 48), (0.5, 0.5))
	yo, xo = np.arange(32)[:, None] * 0.5, np.arange(48)[None, :] * 0.5
	assert out.shape == (32, 48)
	# Both grids are centred, so compare away from the periodic seam.
	ref = np.exp(2j * np.pi * ((xo - 12 + 12) / 24.0 + 2 * (yo - 8 + 8) / 16.0))
	ratio = out[8:24, 12:36] / ref[8:24, 12:36]
	assert np.allclose(np.abs(ratio), 1, atol=1e-6)
	assert np.allclose(ratio, ratio.flat[0], atol=1e-6)


def test_an_anisotropic_frame_resamples_to_square_pixels():
	"""s_x != s_y on a prescribed grid gives square output pixels and amplitude 1/sqrt(s_x s_y)."""
	U = np.ones((8, 8), complex)
	psi, dx, dy = reconstruct_physical_wave(U, 1e-9, 1e-9, 2.5e-12, (1.0, 2.0), (np.inf, np.inf),
											target_dx=0.5e-9, target_shape=(6, 6))
	assert psi.shape == (6, 6) and np.isclose(dx, dy) and np.isclose(dx, 0.5e-9)
	assert np.allclose(np.abs(psi[2:4, 2:4]), 1 / np.sqrt(2.0))


def test_scaled_wave_physical_puts_every_plane_on_one_grid():
	"""Every plane comes out on the same detector grid, in metres, with z kept."""
	stack = make_scaled_wave_signalset(np.ones((2, 4, 4), complex), 1e-9, 1e-9, 2.5e-12,
									   [1e-9, 2e-9], [np.inf] * 2, [0.0, 0.0], [0.0, 1e-3])
	physical = scaled_wave_physical(stack, pixels=(4, 6), pixel_size=1e-9)
	assert physical.shape == (2, 4, 6)
	assert [d.name for d in physical.dimensions] == ["z", "y", "x"]
	assert physical.dimensions[2].units == "m" and np.isclose(physical.dimensions[2].scale, 1e-9)
	assert np.allclose(np.asarray(physical.dimensions[0].values, float), [0.0, 1e-3])
	with pytest.raises(ValueError):
		scaled_wave_physical(stack, pixels=0, pixel_size=1e-9)
	with pytest.raises(ValueError):
		scaled_wave_physical(stack, pixels=4, pixel_size=0.0)


def test_a_physical_plane_matches_the_native_reconstruction():
	"""Where the detector grid equals a plane's native grid, the two agree."""
	mic = _column(detector=None)
	mic.propagate_wave(mode="scaled")
	assert mic.wave_physical is None
	native, dx, *_ = read_wavefield(scaled_wave_physical_plane(mic.wave_scaled, 0))
	physical = mic.physical_wave(pixels=native.shape, pixel_size=dx, record=False)
	assert np.allclose(np.asarray(physical.data[0]), native, atol=1e-9 * np.abs(native).max())


@pytest.mark.parametrize("mode", ["scaled", "hybrid"])
def test_propagate_wave_applies_the_default_detector(mode):
	"""A scaled or hybrid run stores the physical wave, recorded in the result's Analysis."""
	mic = _column(detector={"pixels": 32, "pixel_size": 1e-6})
	mic.propagate_wave(mode=mode)
	physical = mic.wave_physical
	assert physical is not None and physical.shape[1:] == (32, 32)
	assert physical.shape[0] == mic.wave_scaled["U"].shape[0]
	assert physical.metadata["propagation_mode"] == mode
	assert mic.wave_scaled["U"].metadata["propagation_mode"] == mode
	assert physical.Analysis is mic.wave_scaled.Analysis
	assert np.all(np.abs(np.asarray(physical.data)).reshape(physical.shape[0], -1).max(axis=1) > 0)


def test_an_unrecorded_physical_wave_leaves_the_scaled_result_alone():
	"""record=False gives the same data without touching the scaled result's Analysis."""
	mic = _column(detector=None)
	mic.propagate_wave(mode="hybrid")
	before = len(mic.wave_scaled.Analysis._datasets)
	loose = mic.physical_wave(pixels=16, pixel_size=1e-6, record=False)
	assert len(mic.wave_scaled.Analysis._datasets) == before
	recorded = mic.physical_wave(pixels=16, pixel_size=1e-6)
	assert np.allclose(np.asarray(loose.data), np.asarray(recorded.data))


def test_a_fixed_run_has_no_physical_wave():
	"""Only scaled and hybrid runs have a physical analysis."""
	mic = _column(detector={"pixels": 16, "pixel_size": 1e-6})
	with pytest.raises(RuntimeError):
		mic.physical_wave()
