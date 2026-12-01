import math

import pytest

import imgmipchain

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _m():
    return mipchain.MipChain(16.0, 0.0)

CASES = [
    ("axes", lambda: len(_m().axes((1.0, 0.0), (0.0, 1.0))) == 2),
    ("ratio", lambda: abs(_m().ratio((1.0, 0.0), (0.0, 4.0)) - 4.0) < 1e-9),
    ("weights", lambda: abs(sum(_m().weights(1.5)) - 1.0) < 1e-12),
    ("samples", lambda: isinstance(_m().samples((1.0, 0.0), (0.0, 8.0)), int)),
    ("clamp", lambda: _m().samples((1.0, 0.0), (0.0, 100.0)) <= 16),
    ("bad_aniso", lambda: _raises(lambda: mipchain.MipChain(0.0, 0.0))),
    ("bad_bias", lambda: _raises(lambda: mipchain.MipChain(16.0, float('nan')))),
    ("bad_du", lambda: _raises(lambda: _m().axes((0.0, 0.0), (0.0, 1.0)))),
    ("type", lambda: isinstance(_m().axes((1.0, 0.0), (0.0, 1.0)), tuple)),
    ("det", lambda: _m().ratio((1.0, 0.0), (0.0, 4.0)) == _m().ratio((1.0, 0.0), (0.0, 4.0))),
    ("nan", lambda: _raises(lambda: _m().ratio((float('nan'), 0.0), (0.0, 1.0)))),
    ("no_mut", lambda: _m().weights(0.5) is not None),
    ("w_type", lambda: isinstance(_m().weights(0.5), list)),
    ("s_type", lambda: isinstance(_m().samples((1.0, 0.0), (0.0, 1.0)), int)),
    ("float", lambda: isinstance(_m().weights(0.2)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
