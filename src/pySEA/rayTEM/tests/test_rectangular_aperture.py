"""A rectangular ``Aperture`` (``half_widths``): a beam trap or slit, two blade pairs, either open."""

from __future__ import annotations

import numpy as np
import pytest

from pySEA.rayTEM.elements import Aperture
from pySEA.rayTEM.waveoptics import slit_transmission


def test_rays_pass_inside_the_rectangle_only() -> None:
    """A ray outside a closed half width is stopped; along an open axis nothing is."""
    trap = Aperture(name='EA2', half_widths=(1e-6, None))
    x = np.array([0.0, 0.9e-6, 1.1e-6, -2e-6, 0.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    rays = np.zeros((5, 6))
    rays[:, 0], rays[:, 2] = x, y
    assert list(trap.apply_intensity(np.ones(5), rays)) == [1.0, 1.0, 0.0, 0.0, 1.0]


def test_a_round_aperture_is_unchanged() -> None:
    """Without ``half_widths`` the aperture stays round."""
    disc = Aperture(name='CA1', radius=1e-6)
    assert not disc.is_rectangular and disc.open_extent(0) == disc.open_extent(1) == 1e-6
    rays = np.zeros((2, 6))
    rays[1, 0] = rays[1, 2] = 0.8e-6
    assert list(disc.apply_intensity(np.ones(2), rays)) == [1.0, 0.0]


def test_the_wave_screen_clips_the_closed_axis_only() -> None:
    """The slit's transmission is 1 on axis, 0 past the blades in x, and 1 all along y."""
    T = slit_transmission((64, 64), 1e-7, 1e-7, (1e-6, None))
    assert T[32, 32] == 1.0
    assert T[32, 0] == 0.0
    assert np.all(T[:, 32] == 1.0)


def test_half_widths_are_checked() -> None:
    """Both axes open, or a width that is not positive, is refused."""
    with pytest.raises(ValueError):
        Aperture(half_widths=(None, None))
    with pytest.raises(ValueError):
        Aperture(half_widths=(0.0, 1e-6))


def test_a_rectangular_aperture_survives_a_sea_round_trip(tmp_path) -> None:
    """Saved and loaded, the trap keeps its half widths, the open axis included."""
    from pySEA.rayTEM import Microscope
    from pySEA.rayTEM.assemblies import MicroscopeSection
    from pySEA.rayTEM.elements import Drift
    from pySEA.rayTEM.seashells import sea_available
    if not sea_available:
    	pytest.skip("sea_eco is not installed, so there is nothing to round trip")
    column = Microscope(name="c", sections=[MicroscopeSection(name="E", elements=[
    	Drift(length=1e-3), Aperture(name="EA2", half_widths=(5e-6, None))])])
    target = str(tmp_path / "column.sea")
    column.to_sea(target)
    back = Microscope()
    back.from_sea(target)
    trap = [e for e in back.sections[0].elements if type(e).__name__ == "Aperture"][0]
    assert trap.is_rectangular and list(trap.half_widths) == [5e-6, float("inf")]
