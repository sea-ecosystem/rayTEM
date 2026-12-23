"""An unpowered ``Prism`` (``strength=0``, its default) bends nothing: it transfers as a drift."""

from __future__ import annotations

import numpy as np

from pySEA.rayTEM.elements import Prism


def test_an_unpowered_prism_has_a_transfer_matrix() -> None:
    """``strength=0`` gives a 6x6 matrix instead of failing, so a column holding the prism traces."""
    m = np.asarray(Prism(name='EP1', length=0.1).transfer_matrix())
    assert m.shape == (6, 6)
    assert np.all(np.isfinite(m))
