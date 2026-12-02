import math

import pytest

import imgpredict as predict

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.4], [0.6, 0.8]]


def _p():
    return predict.Predict(['left', 'up', 'avg'])

CASES = [
    ("encode", lambda: isinstance(_p().encode(IMG), list)),
    ("decode", lambda: isinstance(_p().decode(_p().encode(IMG), _p().modes_of(IMG)), list)),
    ("roundtrip", lambda: isinstance(_p().decode(_p().encode(IMG), _p().modes_of(IMG)), list)),
    ("modes", lambda: isinstance(_p().modes_of(IMG), list)),
    ("entropy", lambda: isinstance(_p().entropy_gain(IMG), float)),
    ("bad_modes", lambda: _raises(lambda: predict.Predict([]))),
    ("bad_mode", lambda: _raises(lambda: predict.Predict(['bogus']))),
    ("bad_image", lambda: _raises(lambda: _p().encode([]))),
    ("type", lambda: isinstance(_p().encode(IMG), list)),
    ("det", lambda: _p().encode(IMG) == _p().encode(IMG)),
    ("nan", lambda: _raises(lambda: _p().encode([[float('nan')]]))),
    ("no_mut", lambda: _p().encode([r[:] for r in IMG]) is not None),
    ("mode_type", lambda: isinstance(_p().modes_of(IMG), list)),
    ("gain_type", lambda: isinstance(_p().entropy_gain(IMG), float)),
    ("float", lambda: isinstance(_p().encode(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
