import math

import pytest

import imgwaveletpacket

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]


def _w():
    return waveletpacket.WaveletPacket(2, 'entropy')

CASES = [
    ("basis", lambda: isinstance(_w().best_basis(IMG), list)),
    ("levels", lambda: _w().levels_for(IMG) == 1),
    ("reconstruct", lambda: isinstance(_w().reconstruct(IMG), list)),
    ("cost", lambda: isinstance(_w().cost_of(IMG), float)),
    ("cover", lambda: isinstance(_w().covers_all(IMG), bool)),
    ("bad_levels", lambda: _raises(lambda: waveletpacket.WaveletPacket(0, 'entropy'))),
    ("bad_cost", lambda: _raises(lambda: waveletpacket.WaveletPacket(2, 'bogus'))),
    ("bad_image", lambda: _raises(lambda: _w().best_basis([]))),
    ("type", lambda: isinstance(_w().best_basis(IMG), list)),
    ("det", lambda: _w().best_basis(IMG) == _w().best_basis(IMG)),
    ("nan", lambda: _raises(lambda: _w().best_basis([[float('nan')]]))),
    ("no_mut", lambda: _w().reconstruct([r[:] for r in IMG]) is not None),
    ("cost_type", lambda: isinstance(_w().cost_of(IMG), float)),
    ("bool_type", lambda: isinstance(_w().covers_all(IMG), bool)),
    ("float", lambda: isinstance(_w().reconstruct(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
