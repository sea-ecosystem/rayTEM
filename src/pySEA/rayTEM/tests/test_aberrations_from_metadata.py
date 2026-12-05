"""``Aberrations.from_metadata`` reads our component names, ``C<nm>.ax``/``.ay``, and no other."""

import pytest

from pySEA.rayTEM.aberrations import Aberrations


def test_ax_ay_combine_into_one_complex_coefficient() -> None:
    """The cosine and sine parts make ``a + ib``; a round term is one value; anything else is ignored."""
    tree = {"Instrument": {"Condensers": {"Aberrations": {"C10": 1e-9, "C12.ax": 2e-9, "C12.ay": -3e-9}}},
            "Stage": {"x": 1e-6}}
    read = Aberrations.from_metadata(tree)
    assert read["C12"] == pytest.approx(2e-9 - 3e-9j)
    assert read["C10"] == pytest.approx(1e-9)


@pytest.mark.parametrize("key", ["C12.a", "C12.b", "C12.x", "C12.y"])
def test_another_suffix_is_refused(key: str) -> None:
    """A vendor's or camera's suffix cannot say which component it is, so it raises."""
    with pytest.raises(ValueError, match=r"C12\.ax, C12\.ay"):
        Aberrations.from_metadata({"C12.ax": 1e-9, key: 2e-9})
