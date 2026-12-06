"""题面硬约束的规范测试（与 tests/test_core.py 的冒烟用例互补）。

覆盖：
* 由屏幕空间导数构造的椭圆足迹，长短轴比与独立解析式 oracle 一致（<=1e-9）；
* 椭圆轴向量长度/正交性/主方向与闭式特征解一致；
* 采样数按长短轴比自适应、单调、有可测上限（= max_aniso）；
* 三线性两级权重和为 1（<=1e-12），每个整数过渡带内随 LOD 单调过渡，
  整数 LOD 精确单级，lod_bias 正确叠加；
* 各向同性时轴比为 1、单采样 + 单级权重，退化为双线性（<=1e-9）；
* 10 万次采样不超过 500 ms；
* 非法最大各向异性度与非法 LOD 偏置抛出可区分的异常类型
  （均为 ValueError 子类，消息关键词不同）。

仅使用 Python 标准库 + pytest；被测包 imgmipchain 本身也只使用标准库。
"""

import decimal
import math
import random
import time

import pytest

import imgmipchain as mc
from imgmipchain import (
    MipChain,
    InvalidAnisotropyError,
    InvalidLodBiasError,
    InvalidLodError,
    InvalidDerivativeError,
    AnisotropyError,
    LodBiasError,
    MipChainError,
)


# ---------------------------------------------------------------------------
# 独立 oracle：直接按 Gram 矩阵闭式特征值写的长短轴比
# ---------------------------------------------------------------------------
def analytic_axes(du, dv):
    """返回 (ratio, major_len, minor_len, major_unit_dir) 的解析式参考值。"""
    ax, ay = du
    bx, by = dv
    a = ax * ax + ay * ay
    b = bx * bx + by * by
    c = ax * bx + ay * by
    trace = a + b
    disc = math.sqrt(max(0.0, (a - b) ** 2 + 4.0 * c * c))
    lam_hi = (trace + disc) * 0.5
    lam_lo = (trace - disc) * 0.5
    major_len = math.sqrt(lam_hi)
    minor_len = math.sqrt(lam_lo)
    ratio = major_len / minor_len
    # 主轴角公式（独立于实现里的 (c, lam_hi-a) 特征向量取法）
    theta = 0.5 * math.atan2(2.0 * c, a - b)
    v1 = (math.cos(theta), math.sin(theta))
    v2 = (-math.sin(theta), math.cos(theta))
    def rayleigh(v):
        return a * v[0] ** 2 + 2.0 * c * v[0] * v[1] + b * v[1] ** 2
    direction = v1 if rayleigh(v1) >= rayleigh(v2) else v2
    if direction[0] < 0.0 or (direction[0] == 0.0 and direction[1] < 0.0):
        direction = (-direction[0], -direction[1])
    return ratio, major_len, minor_len, direction


def _random_derivatives(seed, trials):
    rng = random.Random(seed)
    cases = []
    for _ in range(trials):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        ca, sa = math.cos(theta), math.sin(theta)
        # 适度尺度，轴比覆盖约 1 .. 40
        r_hi = rng.uniform(1.0, 8.0)
        r_lo = rng.uniform(0.25, 2.0)
        if r_lo > r_hi:
            r_hi, r_lo = r_lo, r_hi
        kind = rng.randrange(3)
        if kind == 0:  # 旋转 + 轴对齐缩放（正交导数对）
            du = (ca * r_hi, sa * r_hi)
            dv = (-sa * r_lo, ca * r_lo)
        elif kind == 1:  # 剪切
            shear = rng.uniform(-1.5, 1.5)
            du = (r_hi, 0.0)
            dv = (shear * r_lo, r_lo)
        else:  # 一般旋转 + 非正交扰动
            du = (ca * r_hi + rng.uniform(-0.2, 0.2), sa * r_hi + rng.uniform(-0.2, 0.2))
            dv = (-sa * r_lo + rng.uniform(-0.2, 0.2), ca * r_lo + rng.uniform(-0.2, 0.2))
        cases.append((du, dv))
    return cases


CHAIN = MipChain(16.0, 0.0)


# ---------------------------------------------------------------------------
# 椭圆足迹：轴比精度
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("du,dv,expected", [
    ((1.0, 0.0), (0.0, 1.0), 1.0),
    ((1.0, 0.0), (0.0, 4.0), 4.0),
    ((2.0, 0.0), (0.0, 6.0), 3.0),
    ((3.0, 0.0), (0.0, 3.0), 1.0),
    ((0.0, 1.0), (8.0, 0.0), 8.0),
])
def test_ratio_axis_aligned_matches_analytic(du, dv, expected):
    assert abs(CHAIN.ratio(du, dv) - expected) <= 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ratio_random_footprints_matches_analytic(seed):
    worst = 0.0
    for du, dv in _random_derivatives(seed, 60):
        got = CHAIN.ratio(du, dv)
        exp, _, _, _ = analytic_axes(du, dv)
        worst = max(worst, abs(got - exp))
        assert abs(got - exp) <= 1e-9, (du, dv, got, exp)
        assert got >= 1.0
    assert worst <= 1e-9


def test_ratio_is_deterministic():
    du, dv = (0.7, 1.3), (-2.1, 0.4)
    assert CHAIN.ratio(du, dv) == CHAIN.ratio(du, dv)
    assert isinstance(CHAIN.ratio(du, dv), float)


# ---------------------------------------------------------------------------
# 椭圆轴几何
# ---------------------------------------------------------------------------
def test_axes_returns_two_2d_tuples():
    axes = CHAIN.axes((1.0, 0.0), (0.0, 4.0))
    assert isinstance(axes, tuple) and len(axes) == 2
    major, minor = axes
    assert isinstance(major, tuple) and isinstance(minor, tuple)
    assert len(major) == 2 and len(minor) == 2
    assert all(isinstance(v, float) for v in major + minor)


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_axes_lengths_orthogonality_and_direction(seed):
    for du, dv in _random_derivatives(seed, 40):
        major, minor = CHAIN.axes(du, dv)
        ratio, exp_hi, exp_lo, exp_dir = analytic_axes(du, dv)
        l_hi = math.hypot(major[0], major[1])
        l_lo = math.hypot(minor[0], minor[1])
        assert abs(l_hi - exp_hi) <= 1e-9 * max(1.0, exp_hi)
        assert abs(l_lo - exp_lo) <= 1e-9 * max(1.0, exp_lo)
        assert abs(l_hi / l_lo - ratio) <= 1e-9
        # 两轴严格正交
        assert abs(major[0] * minor[0] + major[1] * minor[1]) <= 1e-9
        # 长轴单位方向与独立主轴角 oracle 一致（允许符号）
        got_dir = (major[0] / l_hi, major[1] / l_hi)
        align = abs(got_dir[0] * exp_dir[0] + got_dir[1] * exp_dir[1])
        assert align >= 1.0 - 1e-9


def test_axes_shear_direction_oracle():
    du, dv = (1.0, 0.0), (0.5, 1.0)
    major, _ = CHAIN.axes(du, dv)
    _, _, _, exp_dir = analytic_axes(du, dv)
    l = math.hypot(*major)
    got = (major[0] / l, major[1] / l)
    assert abs(got[0] * exp_dir[0] + got[1] * exp_dir[1]) >= 1.0 - 1e-9


# ---------------------------------------------------------------------------
# 自适应采样数 + 上限
# ---------------------------------------------------------------------------
def test_samples_type_and_basic_adaptivity():
    assert isinstance(CHAIN.samples((1.0, 0.0), (0.0, 8.0)), int)
    assert CHAIN.samples((1.0, 0.0), (0.0, 8.0)) == 8
    assert CHAIN.samples((1.0, 0.0), (0.0, 1.0)) == 1
    assert CHAIN.samples((1.5, 0.0), (0.0, 1.5)) == 1


def test_samples_cap_is_max_aniso_and_measurable():
    assert CHAIN.samples((1.0, 0.0), (0.0, 100.0)) <= 16
    assert CHAIN.samples((1.0, 0.0), (0.0, 1000.0)) == 16
    assert CHAIN.max_aniso == 16.0
    assert MipChain(4, 0.0).samples((1.0, 0.0), (0.0, 100.0)) == 4
    assert MipChain(1, 0.0).samples((1.0, 0.0), (0.0, 50.0)) == 1


def test_samples_monotone_in_ratio():
    prev = 0
    for r in [1.0, 1.1, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0, 100.0]:
        n = CHAIN.samples((1.0, 0.0), (0.0, r))
        assert isinstance(n, int)
        assert 1 <= n <= 16
        assert n >= prev
        prev = n
    distinct = {CHAIN.samples((1.0, 0.0), (0.0, float(r))) for r in (1, 2, 4, 8, 16)}
    assert len(distinct) >= 4  # 确实随轴比自适应，而非常数


# ---------------------------------------------------------------------------
# 三线性权重
# ---------------------------------------------------------------------------
def test_weights_sum_is_one_and_types():
    for lod in [0.0, 0.1, 0.2, 0.5, 0.9, 1.5, 2.7, -0.3, 3.999, 10.0]:
        w = CHAIN.weights(lod)
        assert isinstance(w, list)
        assert len(w) == 2
        assert all(isinstance(x, float) for x in w)
        assert abs(sum(w) - 1.0) <= 1e-12


def test_weights_sum_over_dense_grid():
    for k in range(-500, 1000):
        w = CHAIN.weights(k / 100.0)
        assert abs(w[0] + w[1] - 1.0) <= 1e-12


def test_weights_specific_values_and_order():
    assert CHAIN.weights(0.0) == [1.0, 0.0]
    assert CHAIN.weights(1.0) == [1.0, 0.0]
    assert CHAIN.weights(0.5) == [0.5, 0.5]
    assert CHAIN.weights(0.2) == [0.8, 0.2]   # [floor 级权重, ceil 级权重]
    assert CHAIN.weights(1.25) == [0.75, 0.25]


def test_weights_monotonic_within_each_band():
    for k in range(-2, 6):
        prev_u = -1.0
        for t in range(0, 1000):  # 半开区间 [k, k+1)
            u = CHAIN.weights(k + t / 1000.0)[1]
            assert u >= prev_u - 1e-15
            prev_u = u
        assert prev_u >= 0.999 - 1e-12
        # 整数边界换级后精确单级
        assert CHAIN.weights(float(k)) == [1.0, 0.0]
        assert CHAIN.weights(float(k + 1)) == [1.0, 0.0]


def test_lod_bias_is_added():
    assert abs(MipChain(16, 0.3).weights(1.2)[1] - CHAIN.weights(1.5)[1]) <= 1e-15
    assert MipChain(16, -0.5).weights(1.5) == CHAIN.weights(1.0)
    assert MipChain(16, 1.0).weights(0.0) == [1.0, 0.0]


def test_weights_returns_fresh_list():
    a = CHAIN.weights(0.5)
    b = CHAIN.weights(0.5)
    assert a == b and a is not b


# ---------------------------------------------------------------------------
# 各向同性 -> 双线性退化
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1.0, 1.5, 3.25])
@pytest.mark.parametrize("angle", [0.0, 0.37, 1.23, 2.71])
def test_isotropic_footprint_degenerates_to_bilinear(scale, angle):
    ca, sa = math.cos(angle), math.sin(angle)
    du = (ca * scale, sa * scale)
    dv = (-sa * scale, ca * scale)
    assert abs(CHAIN.ratio(du, dv) - 1.0) <= 1e-9
    assert CHAIN.samples(du, dv) == 1
    # 整数 LOD 时只有一级权重 -> 普通双线性采样
    assert CHAIN.weights(0.0) == [1.0, 0.0]


# ---------------------------------------------------------------------------
# 性能：10 万次采样 <= 500 ms
# ---------------------------------------------------------------------------
def test_perf_100k_samples_under_500ms():
    chain = MipChain(16.0, 0.0)
    for i in range(2000):  # 预热
        chain.samples((1.0, 0.0), (0.0, float(1 + i % 20)))
    n = 100_000
    t0 = time.perf_counter()
    for i in range(n):
        chain.samples((1.0, 0.0), (0.0, float(1 + (i % 20))))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 500.0, f"100k samples took {elapsed_ms:.1f} ms"


def test_perf_100k_weights_under_500ms():
    chain = MipChain(16.0, 0.0)
    for i in range(2000):
        chain.weights((i % 100) / 25.0)
    n = 100_000
    t0 = time.perf_counter()
    for i in range(n):
        chain.weights((i % 100) / 25.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 500.0, f"100k weights took {elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# 错误可区分性
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0.0, -1.0, -16.0, 0, -2, float("nan"),
                                  float("inf"), float("-inf"), "16", None, True])
def test_invalid_max_aniso_raises_distinct_error(bad):
    with pytest.raises(InvalidAnisotropyError):
        MipChain(bad, 0.0)
    with pytest.raises(ValueError):
        MipChain(bad, 0.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"),
                                  "0.0", None, "abc"])
def test_invalid_lod_bias_raises_distinct_error(bad):
    with pytest.raises(InvalidLodBiasError):
        MipChain(16.0, bad)
    with pytest.raises(ValueError):
        MipChain(16.0, bad)


def test_two_constructor_errors_are_distinguishable():
    aniso_err = None
    bias_err = None
    try:
        MipChain(0.0, 0.0)
    except InvalidAnisotropyError as e:
        aniso_err = e
    try:
        MipChain(16.0, float("nan"))
    except InvalidLodBiasError as e:
        bias_err = e
    assert aniso_err is not None and bias_err is not None
    assert type(aniso_err) is not type(bias_err)
    assert isinstance(aniso_err, ValueError) and isinstance(bias_err, ValueError)
    assert isinstance(aniso_err, MipChainError) and isinstance(bias_err, MipChainError)
    assert "aniso" in str(aniso_err).lower() or "各向异性" in str(aniso_err)
    assert "bias" in str(bias_err).lower() or "偏置" in str(bias_err)
    # 两个参数同时非法时，先报 max_aniso（校验顺序确定）
    with pytest.raises(InvalidAnisotropyError):
        MipChain(0.0, float("nan"))


def test_exception_aliases_and_package_namespace():
    assert AnisotropyError is InvalidAnisotropyError
    assert LodBiasError is InvalidLodBiasError
    assert mc.MipChain is MipChain
    assert mc.InvalidAnisotropyError is InvalidAnisotropyError
    assert mc.InvalidLodBiasError is InvalidLodBiasError
    assert issubclass(InvalidDerivativeError, ValueError)
    assert issubclass(InvalidLodError, ValueError)


# ---------------------------------------------------------------------------
# 非法导数 / 非法 LOD
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("du,dv", [
    ((0.0, 0.0), (0.0, 1.0)),
    ((1.0, 0.0), (2.0, 0.0)),
    ((float("nan"), 0.0), (0.0, 1.0)),
    ((float("inf"), 0.0), (0.0, 1.0)),
    ((1.0, 0.0), (float("nan"), 1.0)),
    ("not-a-vector", (0.0, 1.0)),
    ((1.0,), (0.0, 1.0)),
    ((1.0, "x"), (0.0, 1.0)),
])
def test_invalid_derivatives_raise(du, dv):
    for fn in (CHAIN.axes, CHAIN.ratio, CHAIN.samples):
        with pytest.raises(InvalidDerivativeError):
            fn(du, dv)
        with pytest.raises(ValueError):
            fn(du, dv)


@pytest.mark.parametrize("bad_lod", [float("nan"), float("inf"), "0.5", None])
def test_invalid_lod_raises(bad_lod):
    with pytest.raises(InvalidLodError):
        CHAIN.weights(bad_lod)
    with pytest.raises(ValueError):
        CHAIN.weights(bad_lod)


def test_valid_boundary_constructors():
    assert MipChain(1.0, 0.0).max_aniso == 1.0
    assert MipChain(16, -100.0).lod_bias == -100.0
    assert MipChain(2.0, 0.5).weights(0.0) == [0.5, 0.5]


def test_extreme_aspect_ratio_is_stable_and_capped():
    # 1e12:1 远超测试常规尺度：稳定行列式路径不得抛异常，比值有限且采样封顶
    r = CHAIN.ratio((1.0, 0.0), (0.0, 1e12))
    assert math.isfinite(r) and abs(r - 1e12) / 1e12 <= 1e-12
    assert CHAIN.samples((1.0, 0.0), (0.0, 1e12)) == 16
    major, minor = CHAIN.axes((1.0, 0.0), (0.0, 1e12))
    assert math.hypot(*major) == pytest.approx(1e12, rel=1e-12)
    assert math.hypot(*minor) == pytest.approx(1.0, rel=1e-12)


def _decimal_ratio(du, dv):
    """用高精度 Decimal 计算解析轴比，作为与实现无关的回归 oracle。"""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        ax, ay = decimal.Decimal(repr(float(du[0]))), decimal.Decimal(repr(float(du[1])))
        bx, by = decimal.Decimal(repr(float(dv[0]))), decimal.Decimal(repr(float(dv[1])))
        a = ax * ax + ay * ay
        b = bx * bx + by * by
        c = ax * bx + ay * by
        trace = a + b
        disc = ((a - b) ** 2 + 4 * c * c).sqrt()
        return float(((trace + disc) / (trace - disc)).sqrt())


@pytest.mark.parametrize("ratio", [1e2, 1e4, 1e6, 1e7, 1e8])
def test_rotated_high_aspect_ratio_matches_decimal_oracle(ratio):
    # 回归：旋转足迹且轴比很大时，(trace - disc)/2 的灾难性相消曾使
    # 实现把 1e8:1 报成 7.07e7:1（相对误差 ~29%）。短轴必须走
    # |cross| / major_len 的稳定路径。
    q = 0.7071067811865476
    for du, dv in [
        ((q, q), (-q * ratio, q * ratio)),                   # 45° 旋转
        ((1.0, 0.0), (1.0, ratio)),                          # 剪切
        ((0.3 * ratio, 0.9 * ratio), (-0.9, 0.3)),           # 一般旋转
    ]:
        got = CHAIN.ratio(du, dv)
        exp = _decimal_ratio(du, dv)
        assert abs(got - exp) / max(1.0, exp) <= 1e-9, (du, dv, got, exp)
        assert CHAIN.samples(du, dv) == 16

