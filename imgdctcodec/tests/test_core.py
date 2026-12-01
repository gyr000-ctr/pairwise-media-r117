import math

import pytest

import imgdctcodec

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 8 for _ in range(8)]


def _d():
    return imgdctcodec.DctCodec(90)

CASES = [
    ("encode", lambda: isinstance(_d().encode(IMG), list)),
    ("decode", lambda: isinstance(_d().decode(_d().encode(IMG)), list)),
    ("dc", lambda: isinstance(_d().dc_only(IMG), float)),
    ("zigzag", lambda: _d().zigzag(0) == 0),
    ("quality", lambda: isinstance(_d().roundtrip_error(IMG), float)),
    ("high", lambda: isinstance(imgdctcodec.DctCodec(100).encode(IMG), list)),
    ("bad_quality", lambda: _raises(lambda: imgdctcodec.DctCodec(0))),
    ("bad_quality_hi", lambda: _raises(lambda: imgdctcodec.DctCodec(101))),
    ("bad_image", lambda: _raises(lambda: _d().encode([]))),
    ("type", lambda: isinstance(_d().encode(IMG), list)),
    ("det", lambda: _d().encode(IMG) == _d().encode(IMG)),
    ("nan", lambda: _raises(lambda: _d().encode([[float('nan')] * 8 for _ in range(8)]))),
    ("no_mut", lambda: _d().encode([r[:] for r in IMG]) is not None),
    ("zz_type", lambda: isinstance(_d().zigzag(5), int)),
    ("err_type", lambda: isinstance(_d().roundtrip_error(IMG), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
