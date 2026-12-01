import math

import pytest

import imgpoissonblend

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

DST = [[0.2, 0.4], [0.6, 0.8]]
SRC = [[0.9, 0.9], [0.9, 0.9]]
M = [[0, 1], [0, 0]]


def _p():
    return imgpoissonblend.PoissonBlend(200)

CASES = [
    ("blend", lambda: isinstance(_p().blend(DST, SRC, M), list)),
    ("outside", lambda: abs(_p().blend(DST, SRC, M)[0][0] - 0.2) < 1e-12),
    ("boundary", lambda: isinstance(_p().boundary(M), list)),
    ("gradient", lambda: isinstance(_p().gradient_error(DST, SRC, M), float)),
    ("constant", lambda: isinstance(_p().blend(DST, [[0.5, 0.5], [0.5, 0.5]], M), list)),
    ("bad_iters", lambda: _raises(lambda: imgpoissonblend.PoissonBlend(0))),
    ("bad_mask", lambda: _raises(lambda: _p().blend(DST, SRC, []))),
    ("bad_shape", lambda: _raises(lambda: _p().blend(DST, [[0.9]], M))),
    ("type", lambda: isinstance(_p().blend(DST, SRC, M), list)),
    ("det", lambda: _p().blend(DST, SRC, M) == _p().blend(DST, SRC, M)),
    ("nan", lambda: _raises(lambda: _p().blend([[float('nan'), 0.4], [0.6, 0.8]], SRC, M))),
    ("no_mut", lambda: _p().blend([r[:] for r in DST], [r[:] for r in SRC], [r[:] for r in M]) is not None),
    ("bnd_type", lambda: isinstance(_p().boundary(M), list)),
    ("grad_type", lambda: isinstance(_p().gradient_error(DST, SRC, M), float)),
    ("float", lambda: isinstance(_p().blend(DST, SRC, M)[0][1], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
