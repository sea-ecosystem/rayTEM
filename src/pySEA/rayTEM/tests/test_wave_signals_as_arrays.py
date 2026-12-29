"""A wave Signal, its ``.data`` and its bare samples are interchangeable, with NumPy or Torch samples."""
import numpy as np
import pytest

from pySEA.rayTEM.seashells import (as_collins_wavefield, make_scaled_wavefield_signal,
									make_wavefield_signal, read_collins_wavefield)
from pySEA.rayTEM.waveoptics import CollinsPlan, collins_intensity_on_grid


def _samples(library: str):
	"""Return a Gaussian wave of 16 x 16 samples in one array library.

	Parameters
	----------
	library : str
		``"numpy"`` or ``"torch"``; Torch is skipped when absent.

	Returns
	-------
	numpy.ndarray or torch.Tensor
		Complex samples.
	"""
	x = (np.arange(16) - 8) / 4.0
	field = np.exp(-x[:, None] ** 2 - x[None, :] ** 2).astype(complex)
	return field if library == "numpy" else pytest.importorskip("torch").tensor(field)


@pytest.mark.parametrize("library", ["numpy", "torch"])
def test_a_plan_and_a_detector_take_a_signal_its_data_or_its_samples(library: str) -> None:
	"""All three forms give the same samples, in the library they came in."""
	field, d, wavelength = _samples(library), 2e-10, 2.5e-12
	wave = make_wavefield_signal(field, d, d, wavelength)
	matrix = np.eye(4)
	matrix[0, 1] = matrix[2, 3] = 1e-7
	plan = CollinsPlan(tuple(field.shape), np.eye(2) * d, np.zeros((2, 2)), wavelength, matrix)
	expected = plan.apply(field)
	power = collins_intensity_on_grid(field, np.eye(2) * d, (0.0, 0.0), (8, 8), 2 * d, 2 * d)
	for form in (wave, wave.data):
		out = plan.apply(form)
		seen = collins_intensity_on_grid(form, np.eye(2) * d, (0.0, 0.0), (8, 8), 2 * d, 2 * d)
		assert type(out) is type(seen) is type(field)
		assert np.array_equal(np.asarray(out), np.asarray(expected))
		assert np.array_equal(np.asarray(seen), np.asarray(power))


@pytest.mark.parametrize("library", ["numpy", "torch"])
def test_a_scaled_wave_becomes_a_collins_wave_in_its_own_library(library: str) -> None:
	"""The conversion divides by the scale and never moves the samples to another library."""
	field, d = _samples(library), 2e-10
	wave = make_scaled_wavefield_signal(field, d, d, 2.5e-12, 2.0, np.inf, 0.0)
	data = read_collins_wavefield(as_collins_wavefield(wave))[0]
	assert type(data[...]) is type(field)
	assert np.allclose(np.asarray(data), np.asarray(field) / 2.0)
	assert np.array_equal(np.asarray(wave.data), np.asarray(field))
