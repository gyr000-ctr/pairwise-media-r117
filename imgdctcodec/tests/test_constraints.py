"""题面硬约束的规范测试（与 tests/test_core.py 的冒烟用例互补）。

覆盖：
* 二维 8x8 DCT 与直接定义式一致（<=1e-9）；
* 之字形扫描与解析式/标准序列一致（<=1e-12）；
* 反量化反变换往返误差随质量因子单调不增，Q=100 时 <=1e-6；
* DC 系数单独处理（DPCM）且差分序列去相关（可测、可逆）；
* 10 万像素编码 <= 900 ms；
* 非法质量因子与非法块尺寸抛出可区分的异常类型。

仅使用标准库 + pytest；被测包 imgdctcodec 本身也只使用标准库。
"""

import math
import random
import time

import pytest

import imgdctcodec as dc
from imgdctcodec import (
    DctCodec,
    ZIGZAG,
    QUANT_TABLE,
    InvalidQualityError,
    InvalidBlockSizeError,
    InvalidImageError,
    dct2,
    idct2,
    zigzag_scan_index,
)


# ---------------------------------------------------------------------------
# 独立 oracle：按题面“直接定义式”原样写的二维 DCT/IDCT
# ---------------------------------------------------------------------------
def _naive_dct2(block):
    out = [[0.0] * 8 for _ in range(8)]
    for u in range(8):
        cu = 1.0 / math.sqrt(2.0) if u == 0 else 1.0
        for v in range(8):
            cv = 1.0 / math.sqrt(2.0) if v == 0 else 1.0
            s = 0.0
            for x in range(8):
                cx = math.cos((2 * x + 1) * u * math.pi / 16.0)
                for y in range(8):
                    s += block[y][x] * cx * math.cos((2 * y + 1) * v * math.pi / 16.0)
            out[u][v] = 0.25 * cu * cv * s
    return out


def _rng_img(rows, cols, seed=1234, lo=0.0, hi=1.0):
    r = random.Random(seed)
    return [[r.uniform(lo, hi) for _ in range(cols)] for _ in range(rows)]


def _rmse(a, b):
    h, w = len(a), len(a[0])
    return math.sqrt(sum((a[r][c] - b[r][c]) ** 2
                         for r in range(h) for c in range(w)) / (h * w))


# ---------------------------------------------------------------------------
# DCT 精度
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dct2_matches_direct_definition(seed):
    img = _rng_img(8, 8, seed=seed)
    got = dct2(img)
    expected = _naive_dct2(img)
    diff = max(abs(got[u][v] - expected[u][v]) for u in range(8) for v in range(8))
    assert diff <= 1e-9, f"DCT max diff {diff!r} exceeds 1e-9"


def test_codec_dct2_matches_direct_definition():
    img = _rng_img(8, 8, seed=7)
    got = DctCodec(90).dct2(img)
    expected = _naive_dct2(img)
    diff = max(abs(got[u][v] - expected[u][v]) for u in range(8) for v in range(8))
    assert diff <= 1e-9


def test_idct_inverts_dct():
    img = _rng_img(8, 8, seed=9)
    rec = idct2(dct2(img))
    err = max(abs(rec[y][x] - img[y][x]) for y in range(8) for x in range(8))
    assert err <= 1e-10


def test_dct_constant_block_dc():
    # 常量 0.5 的正交归一 DCT：F(0,0) = (1/8) * 64 * 0.5 = 4.0，其余为 0。
    img = [[0.5] * 8 for _ in range(8)]
    f = dct2(img)
    assert abs(f[0][0] - 4.0) <= 1e-12
    ac = max(abs(f[u][v]) for u in range(8) for v in range(8) if (u, v) != (0, 0))
    assert ac <= 1e-12


# ---------------------------------------------------------------------------
# 之字形
# ---------------------------------------------------------------------------
CANON_PAIRS = [
    (0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2),
    (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (0, 5),
    (1, 4), (2, 3), (3, 2), (4, 1), (5, 0), (6, 0), (5, 1), (4, 2),
    (3, 3), (2, 4), (1, 5), (0, 6), (0, 7), (1, 6), (2, 5), (3, 4),
    (4, 3), (5, 2), (6, 1), (7, 0), (7, 1), (6, 2), (5, 3), (4, 4),
    (3, 5), (2, 6), (1, 7), (2, 7), (3, 6), (4, 5), (5, 4), (6, 3),
    (7, 2), (7, 3), (6, 4), (5, 5), (4, 6), (3, 7), (4, 7), (5, 6),
    (6, 5), (7, 4), (7, 5), (6, 6), (5, 7), (6, 7), (7, 6), (7, 7),
]
CANON_FLAT = tuple(r * 8 + c for (r, c) in CANON_PAIRS)


def _analytic_scan_index(r, c):
    s = r + c
    if s < 8:
        base = s * (s + 1) // 2
        return base + (r if s % 2 == 1 else c)
    rp, cp = 7 - r, 7 - c
    sp = rp + cp
    base = sp * (sp + 1) // 2
    kp = base + (rp if sp % 2 == 1 else cp)
    return 63 - kp


def test_zigzag_sequence_matches_canonical():
    assert tuple(ZIGZAG) == CANON_FLAT
    codec = DctCodec(90)
    for k in range(64):
        assert codec.zigzag(k) == CANON_FLAT[k]
        assert isinstance(codec.zigzag(k), int)


def test_zigzag_index_matches_analytic_formula():
    worst = 0.0
    for r in range(8):
        for c in range(8):
            k_formula = _analytic_scan_index(r, c)
            k_impl = zigzag_scan_index(r, c)
            worst = max(worst, abs(float(k_impl) - float(k_formula)))
            # 题面容差 1e-12
            assert abs(float(k_impl) - float(k_formula)) <= 1e-12
            assert k_impl == CANON_PAIRS.index((r, c))
    assert worst <= 1e-12


def test_zigzag_inverse_mapping():
    codec = DctCodec(90)
    for k, flat in enumerate(ZIGZAG):
        assert codec.zigzag_position(flat) == k
        assert codec.zigzag_index(flat) == k  # 单参数按扁平下标解析


# ---------------------------------------------------------------------------
# 量化表 + 往返误差 / 单调性 / Q100
# ---------------------------------------------------------------------------
def test_quant_table_is_standard_luminance():
    assert tuple(QUANT_TABLE) == (
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    )


@pytest.mark.parametrize("img", [
    [[0.5] * 8 for _ in range(8)],
    _rng_img(8, 8, seed=11),
    _rng_img(64, 64, seed=12),
    _rng_img(37, 53, seed=13),
    _rng_img(16, 16, seed=14, lo=0.0, hi=255.0),
])
def test_quality100_roundtrip_error_under_1e6(img):
    codec = DctCodec(100)
    err_method = codec.roundtrip_error(img)
    dec = codec.decode(codec.encode(img))
    err_rmse = _rmse(img, dec)
    assert err_method <= 1e-6
    assert err_rmse <= 1e-6
    worst = max(abs(img[r][c] - dec[r][c])
                for r in range(len(img)) for c in range(len(img[0])))
    assert worst <= 1e-6


def test_roundtrip_error_monotonic_all_qualities():
    img = _rng_img(8, 8, seed=21)
    errs = [DctCodec(q).roundtrip_error(img) for q in range(1, 101)]
    for q in range(1, 100):
        assert errs[q] <= errs[q - 1] + 1e-12, (q + 1, errs[q - 1], errs[q])
    assert errs[0] > errs[-1] * 100  # 低质量明显更差


def test_roundtrip_error_monotonic_grid_large_image():
    img = [[0.5 + 0.3 * math.sin(0.15 * r) * math.cos(0.12 * c)
            for c in range(64)] for r in range(64)]
    qs = [1, 5, 10, 20, 30, 50, 70, 85, 90, 95, 99, 100]
    errs = [DctCodec(q).roundtrip_error(img) for q in qs]
    for a, b in zip(errs, errs[1:]):
        assert b <= a + 1e-12
    assert errs[-1] <= 1e-6


# ---------------------------------------------------------------------------
# DC 单独处理 + 去相关
# ---------------------------------------------------------------------------
def test_dc_only_matches_direct_dc():
    img = _rng_img(8, 8, seed=31)
    assert abs(DctCodec(90).dc_only(img) - dct2(img)[0][0]) <= 1e-12
    const = [[0.5] * 8 for _ in range(8)]
    assert abs(DctCodec(90).dc_only(const) - 4.0) <= 1e-12


def test_dc_stream_separate_dpcm_decorrelates():
    # 块均值缓慢变化的 64x64 图像：相邻块 DC 强相关。
    img = [[0.2 + 0.6 * (r // 8) / 7.0 + 0.05 * math.sin(c / 3.0)
            for c in range(64)] for r in range(64)]
    codec = DctCodec(90)
    codes = codec.dc_codes(img)
    deltas = codec.dc_deltas(img)
    assert len(codes) == 64 and len(deltas) == 64
    # DPCM 可逆：差分累加 == 原始 DC 码
    acc = 0
    for d, code in zip(deltas, codes):
        acc += d
        assert acc == code
    # 码流第 0 个扫描位置承载 DC；首块差分 == 首块 DC 码（预测初值 0）
    enc = codec.encode(img)
    assert enc[0][0] == codes[0] == deltas[0]
    assert [b[0] for b in enc] == deltas

    report = codec.dc_decorrelation_report(img)
    assert abs(report["raw_lag1_autocorr"]) > 0.5
    assert abs(report["delta_lag1_autocorr"]) < abs(report["raw_lag1_autocorr"])


def test_dc_path_independent_of_ac_scan_positions():
    # 之字形位置 0 恒为光栅 (0,0) 即 DC；其余扫描位置不与 DC 混淆。
    codec = DctCodec(90)
    img = _rng_img(8, 8, seed=41)
    enc = codec.encode(img)
    assert ZIGZAG[0] == 0
    f = dct2(img)
    steps = codec.steps
    expected_dc_code = int(math.floor(f[0][0] / steps[0] + 0.5))
    assert enc[0][0] == expected_dc_code


# ---------------------------------------------------------------------------
# 性能：10 万像素 <= 900 ms
# ---------------------------------------------------------------------------
def test_perf_100k_pixels_under_900ms():
    r = random.Random(99)
    img = [[r.random() for _ in range(1000)] for _ in range(100)]
    assert len(img) * len(img[0]) == 100_000
    codec = DctCodec(90)
    codec.encode(img)  # 预热
    t0 = time.perf_counter()
    enc = codec.encode(img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 900.0, f"encode 100k pixels took {elapsed_ms:.1f} ms"
    # 码流可解码且形状正确
    dec = codec.decode(enc)
    assert len(dec) == 100 and all(len(row) == 1000 for row in dec)


# ---------------------------------------------------------------------------
# 错误可区分性
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_q", [0, -1, 101, 1000, float("nan"), float("inf"), "90", None])
def test_invalid_quality_raises_quality_error(bad_q):
    with pytest.raises(InvalidQualityError):
        DctCodec(bad_q)
    with pytest.raises(ValueError):
        DctCodec(bad_q)


@pytest.mark.parametrize("bad_bs", [0, 4, 7, 9, 16, 64, -8, "8"])
def test_invalid_block_size_raises_block_size_error(bad_bs):
    with pytest.raises(InvalidBlockSizeError):
        DctCodec(90, bad_bs)
    with pytest.raises(ValueError):
        DctCodec(90, bad_bs)


def test_quality_and_block_size_errors_distinguishable():
    q_err = None
    bs_err = None
    try:
        DctCodec(0)
    except InvalidQualityError as e:
        q_err = e
    try:
        DctCodec(90, 16)
    except InvalidBlockSizeError as e:
        bs_err = e
    assert q_err is not None and bs_err is not None
    assert type(q_err) is not type(bs_err)
    assert isinstance(q_err, ValueError) and isinstance(bs_err, ValueError)
    assert "quality" in str(q_err).lower()
    assert "block" in str(bs_err).lower()


@pytest.mark.parametrize("bad_image", [
    [],
    [[]],
    [[1.0, 2.0], [3.0]],            # 锯齿
    [[float("nan")] * 8 for _ in range(8)],
    [[float("inf")] * 8 for _ in range(8)],
    "not-an-image",
])
def test_invalid_image_raises(bad_image):
    with pytest.raises(ValueError):
        DctCodec(90).encode(bad_image)


# ---------------------------------------------------------------------------
# API 契约 / 鲁棒性
# ---------------------------------------------------------------------------
def test_encode_decode_contract_and_determinism():
    img = [[0.5] * 8 for _ in range(8)]
    codec = DctCodec(90)
    enc_a = codec.encode(img)
    enc_b = codec.encode([row[:] for row in img])
    assert isinstance(enc_a, list)
    assert enc_a == enc_b
    assert len(enc_a) == 1
    block = enc_a[0]
    assert isinstance(block, list) and len(block) == 64
    assert all(isinstance(v, int) for v in block)
    dec = codec.decode(enc_a)
    assert isinstance(dec, list) and len(dec) == 8
    assert all(isinstance(row, list) and len(row) == 8 for row in dec)
    assert isinstance(dec[0][0], float)


def test_encode_does_not_mutate_input():
    img = _rng_img(16, 16, seed=51)
    snapshot = [row[:] for row in img]
    DctCodec(90).encode(img)
    assert img == snapshot


def test_shape_preserved_for_non_multiple_of_8():
    codec = DctCodec(90)
    for h, w in [(1, 1), (3, 7), (9, 15), (37, 53), (100, 100)]:
        img = _rng_img(h, w, seed=h * 100 + w)
        dec = codec.decode(codec.encode(img))
        assert len(dec) == h
        assert all(len(row) == w for row in dec)


def test_flat_64_block_decode():
    codec = DctCodec(90)
    img = [[0.5] * 8 for _ in range(8)]
    zz = codec.encode(img)[0]
    dec = codec.decode(list(zz))  # 普通扁平 64 列表
    assert len(dec) == 8 and all(len(row) == 8 for row in dec)


def test_package_namespace_and_aliases():
    assert dc.DctCodec is DctCodec
    assert dc.dct2 is dct2
    assert callable(dc.zigzag)
    assert dc.QualityError is InvalidQualityError
    assert dc.BlockSizeError is InvalidBlockSizeError
    assert dc.ImageError is InvalidImageError
    assert DctCodec(90, blocksize=8).block_size == 8


# ---------------------------------------------------------------------------
# 第二轮加固：光栅 8x8 矩阵直解、DC 通道挂载与命名别名
# ---------------------------------------------------------------------------
def test_decode_accepts_raster_8x8_quantized_matrix():
    codec = DctCodec(100)
    img = _rng_img(8, 8, seed=71)
    qmat = codec.quantize(img)  # 8x8 光栅顺序量化码
    dec_via_decode = codec.decode(qmat)
    dec_via_pipeline = codec.idct2(codec.dequantize(qmat))
    # 两条路径应给出同一重建（decode 内部完成之字形重排 + 反量化 + IDCT）
    assert _rmse(dec_via_decode, dec_via_pipeline) <= 1e-12
    err = _rmse(img, dec_via_decode)
    assert err <= 1e-6


def test_encoded_blocks_carry_dc_channel():
    img = _rng_img(16, 16, seed=72)
    codec = DctCodec(90)
    enc = codec.encode(img)
    codes = codec.dc_codes(img)
    deltas = codec.dc_deltas(img)
    assert enc.dc_codes == codes
    assert enc.dc_deltas == deltas
    assert [b[0] for b in enc] == deltas
    assert enc.height == 16 and enc.width == 16
    # 别名入口一致
    assert codec.dc_coefficients(img) == codec.dc(img)
    assert codec.dc_deltas(img) == codec.dc_residuals(img)
    assert codec.extract_dc(img) == codec.dc_values(img)


def test_decode_rejects_malformed_coeffs():
    codec = DctCodec(90)
    with pytest.raises(InvalidImageError):
        codec.decode([])
    with pytest.raises(InvalidImageError):
        codec.decode([[1, 2], [3, 4]])  # 2x2 而非 8x8 / 64
    with pytest.raises(InvalidImageError):
        codec.decode([list(range(63))])  # 扁平但只有 63 个


def test_quality_monotonic_near_top_qualities():
    # 高端质量区间也必须非增（含 q=99/100 同网格平台）
    img = _rng_img(16, 16, seed=73)
    qs = [90, 91, 93, 95, 97, 98, 99, 100]
    errs = [DctCodec(q).roundtrip_error(img) for q in qs]
    for a, b in zip(errs, errs[1:]):
        assert b <= a + 1e-12
    assert errs[-1] <= 1e-6
