"""题面硬约束的规范测试（与 tests/test_core.py 的冒烟用例互补）。

逐条验证 imgpoissonblend 题面：
* 解带 Dirichlet 边界的 Poisson 方程，融合结果与独立稠密直接求解逐像素
  差 <= 1e-6（本文件自带一份按教材式 V1 组装 + 高斯消元的独立 oracle）；
* 融合区域外像素逐像素不变（<= 1e-12，实际为逐值相等）；
* 边界条件与源图相容时，融合区梯度与源图梯度逐边一致（<= 1e-6）；
* 常量源图融合后是目标边界的离散调和延拓（五点残差 ~1e-15），平滑过渡
  可测；
* 1 万像素（100x100）融合 <= 900 ms；
* 全图掩码（FullMaskError）与空/非法区域（EmptyRegionError /
  MaskShapeError）抛出可区分的异常类型，且都兼容 ValueError；
* 确定性、不修改入参、形状/类型契约、boundary/gradient_error API。

仅使用 Python 标准库 + pytest；被测包 imgpoissonblend 本身也只使用标准库。
"""

import copy
import math
import random
import time

import pytest

import imgpoissonblend as ipb
from imgpoissonblend import (
    PoissonBlend,
    blend as functional_blend,
    poisson_blend,
    PoissonBlendError,
    InvalidIterationsError,
    GridShapeError,
    NaNInputError,
    InfiniteInputError,
    MaskShapeError,
    FullMaskError,
    EmptyRegionError,
)


# --------------------------------------------------------------------------- #
# 独立 oracle：按题面“带 Dirichlet 的 Poisson”教材式原样组装稠密系统并求解
# （与包内实现独立编写：这里用 Gauss-Jordan 消元）
# --------------------------------------------------------------------------- #
def dense_poisson_oracle(dst, src, mask):
    h = len(dst)
    w = len(dst[0])
    pts = [(r, c) for r in range(h) for c in range(w) if mask[r][c]]
    index = {p: k for k, p in enumerate(pts)}
    n = len(pts)

    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for k, (r, c) in enumerate(pts):
        a[k][k] = 4.0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            # 源梯度场在每条图像内边上的贡献
            b[k] += float(src[r][c]) - float(src[nr][nc])
            if mask[nr][nc]:
                a[k][index[(nr, nc)]] -= 1.0
            else:
                # 跨边界：目标值作为 Dirichlet 锚点
                b[k] += float(dst[nr][nc])

    mat = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        assert abs(mat[pivot][col]) > 1e-15
        mat[col], mat[pivot] = mat[pivot], mat[col]
        pv = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= pv
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor:
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    x = [mat[i][n] for i in range(n)]

    out = [[float(v) for v in row] for row in dst]
    for k, (r, c) in enumerate(pts):
        out[r][c] = x[k]
    return out


def rng_image(h, w, seed, lo=0.0, hi=1.0):
    r = random.Random(seed)
    return [[r.uniform(lo, hi) for _ in range(w)] for _ in range(h)]


def rect_mask(h, w, r0, r1, c0, c1):
    m = [[0] * w for _ in range(h)]
    for r in range(r0, r1):
        for c in range(c0, c1):
            m[r][c] = 1
    return m


def max_mask_diff(got, expected, mask):
    h, w = len(got), len(got[0])
    return max(
        abs(got[r][c] - expected[r][c])
        for r in range(h) for c in range(w) if mask[r][c]
    )


def max_outside_diff(out, dst, mask):
    h, w = len(out), len(out[0])
    return max(
        abs(out[r][c] - dst[r][c])
        for r in range(h) for c in range(w) if not mask[r][c]
    )


# 题面冒烟用例中的常量（test_core.py 同款）
DST_SMOKE = [[0.2, 0.4], [0.6, 0.8]]
SRC_CONST = [[0.9, 0.9], [0.9, 0.9]]
MASK_ONE = [[0, 1], [0, 0]]


# --------------------------------------------------------------------------- #
# 1. 与稠密直接求解一致（<=1e-6，实际 ~1e-12 以下）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_blend_matches_dense_oracle_rectangles(seed):
    h, w = 12, 14
    dst = rng_image(h, w, seed)
    src = rng_image(h, w, seed + 100, lo=-1.0, hi=1.0)
    mask = rect_mask(h, w, 2, h - 2, 3, w - 3)  # 实心矩形 -> DST 直接解
    got = PoissonBlend(200).blend(dst, src, mask)
    expected = dense_poisson_oracle(dst, src, mask)
    err = max_mask_diff(got, expected, mask)
    assert err <= 1e-6, f"rect blend vs dense max diff {err!r}"
    assert err < 1e-9, f"rect blend should be near machine precision, got {err!r}"


@pytest.mark.parametrize("seed", [11, 12])
def test_blend_matches_dense_oracle_irregular_small(seed):
    h = w = 10
    r = random.Random(seed)
    mask = [[1 if r.random() < 0.6 else 0 for _ in range(w)] for _ in range(h)]
    mask[0][0] = 0
    dst = rng_image(h, w, seed + 7)
    src = rng_image(h, w, seed + 17)
    got = PoissonBlend(200).blend(dst, src, mask)
    expected = dense_poisson_oracle(dst, src, mask)
    err = max_mask_diff(got, expected, mask)
    assert err <= 1e-6, f"irregular blend vs dense max diff {err!r}"
    assert err < 1e-9


def test_blend_matches_dense_oracle_cg_size_irregular():
    # 非矩形且未知量 > _DENSE_LIMIT(200)：走 CG 路径，oracle 仍是稠密直接解
    h = w = 20
    r = random.Random(2024)
    mask = [[1 if r.random() < 0.62 else 0 for _ in range(w)] for _ in range(h)]
    # 保证非实心矩形且未知量规模在 ~230-280
    assert not all(mask[r][c] for r in range(h) for c in range(w))
    dst = rng_image(h, w, 55)
    src = rng_image(h, w, 56, lo=-2.0, hi=2.0)
    got = PoissonBlend(200).blend(dst, src, mask)
    expected = dense_poisson_oracle(dst, src, mask)
    err = max_mask_diff(got, expected, mask)
    assert err <= 1e-6, f"CG blend vs dense max diff {err!r}"


def test_smoke_constants_canonical_value():
    # 单像素掩码位于 (0,1)：V1 系统 4*x = dst[0][0]+dst[1][1] = 1.0 -> 0.25
    out = PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, MASK_ONE)
    assert abs(out[0][1] - 0.25) <= 1e-12
    assert isinstance(out[0][1], float)


# --------------------------------------------------------------------------- #
# 2. 掩码外像素逐像素不变（<=1e-12，实际逐值相等）
# --------------------------------------------------------------------------- #
def test_outside_mask_pixels_unchanged_exact():
    h, w = 16, 16
    dst = rng_image(h, w, 77)
    src = rng_image(h, w, 78)
    mask = rect_mask(h, w, 3, 13, 4, 12)
    dst_snap = copy.deepcopy(dst)
    out = PoissonBlend(200).blend(dst, src, mask)
    assert max_outside_diff(out, dst, mask) == 0.0
    # 入参本身不被修改
    assert dst == dst_snap
    # 形状保持
    assert len(out) == h and all(len(row) == w for row in out)
    assert all(isinstance(v, float) for row in out for v in row)


def test_outside_unchanged_on_smoke_case():
    out = PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, MASK_ONE)
    assert abs(out[0][0] - 0.2) < 1e-12
    assert out[1][0] == DST_SMOKE[1][0]
    assert out[1][1] == DST_SMOKE[1][1]


# --------------------------------------------------------------------------- #
# 3. 融合区梯度与源图梯度逐像素一致（边界相容用例，<=1e-6）
# --------------------------------------------------------------------------- #
def test_gradient_matches_source_when_boundary_compatible():
    h = w = 14
    r = random.Random(31)
    src = [[r.uniform(-1.0, 1.0) for _ in range(w)] for _ in range(h)]
    # 目标在掩码外的所有锚点与源图相同（Dirichlet 边界与源梯度场相容）；
    # 掩码内部的 dst 值不进入边界条件，故意设成任意值。
    dst = [row[:] for row in src]
    mask = rect_mask(h, w, 3, 11, 3, 11)
    for rr in range(3, 11):
        for cc in range(3, 11):
            dst[rr][cc] = r.uniform(-5.0, 5.0)

    pb = PoissonBlend(200)
    out = pb.blend(dst, src, mask)

    # 独立计算：掩码像素出发的全部右/下前向梯度边（此处均在掩码内）
    worst_grad = 0.0
    for rr in range(3, 11):
        for cc in range(3, 11):
            if cc + 1 < w:
                worst_grad = max(
                    worst_grad,
                    abs((out[rr][cc + 1] - out[rr][cc])
                        - (src[rr][cc + 1] - src[rr][cc])),
                )
            if rr + 1 < h:
                worst_grad = max(
                    worst_grad,
                    abs((out[rr + 1][cc] - out[rr][cc])
                        - (src[rr + 1][cc] - src[rr][cc])),
                )
    assert worst_grad <= 1e-6, f"gradient mismatch {worst_grad!r}"
    assert pb.gradient_error(dst, src, mask) <= 1e-6
    # 相容边界下 Poisson 解就是源图本身
    assert max_mask_diff(out, src, mask) <= 1e-9


def test_gradient_error_returns_float_and_nonnegative():
    pb = PoissonBlend(200)
    err = pb.gradient_error(DST_SMOKE, SRC_CONST, MASK_ONE)
    assert isinstance(err, float) and err >= 0.0


# --------------------------------------------------------------------------- #
# 4. 常量源图 -> 与目标边界平滑过渡（离散调和，残差可测）
# --------------------------------------------------------------------------- #
def test_constant_source_gives_harmonic_smooth_transition():
    h = w = 24
    mask = rect_mask(h, w, 3, 21, 3, 21)
    # 光滑的目标边界（线性斜坡 + 轻微横向项）
    dst = [
        [0.1 + 0.8 * rr / (h - 1) + 0.08 * cc / (w - 1) for cc in range(w)]
        for rr in range(h)
    ]
    src = [[0.5] * w for _ in range(h)]
    out = PoissonBlend(200).blend(dst, src, mask)

    # 常量源 => 右端源梯度项为 0；解在 Ω 内满足 V1 五点齐次方程：
    # 4*out[p] - Σ_{掩码内邻居} out[q] - Σ_{跨边界邻居} dst[q] = 0
    residual = 0.0
    for rr in range(h):
        for cc in range(w):
            if not mask[rr][cc]:
                continue
            lap = 4.0 * out[rr][cc]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = rr + dr, cc + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                lap -= out[nr][nc] if mask[nr][nc] else dst[nr][nc]
            residual = max(residual, abs(lap))
    assert residual <= 1e-9, f"harmonic residual {residual!r}"

    # 可测的“平滑过渡”：结果随目标边界变化（不是把常量源生硬铺上去），
    # 且区域内最大值/最小值有明显跨度但二阶差分残差为机器精度。
    inside = [out[rr][cc] for rr in range(3, 21) for cc in range(3, 21)]
    assert max(inside) - min(inside) > 0.05
    # 掩码外仍逐值不变
    assert max_outside_diff(out, dst, mask) == 0.0


def test_constant_source_smoke_case_residual():
    out = PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, MASK_ONE)
    # 单掩码像素 (0,1)：4*out[0][1] - dst[0][0] - dst[1][1] = 0
    residual = abs(4.0 * out[0][1] - DST_SMOKE[0][0] - DST_SMOKE[1][1])
    assert residual <= 1e-12


# --------------------------------------------------------------------------- #
# 5. 性能：1 万像素 <= 900 ms（预热后取 3 次最优）
# --------------------------------------------------------------------------- #
def test_perf_10k_pixels_under_900ms():
    h = w = 100  # 10_000 像素
    r = random.Random(99)
    dst = [[r.random() for _ in range(w)] for _ in range(h)]
    src = [[r.random() for _ in range(w)] for _ in range(h)]
    # 实心矩形融合区（98x98=9604 未知量，外圈 1 像素为 Dirichlet 边界）
    mask = rect_mask(h, w, 1, h - 1, 1, w - 1)
    assert h * w == 10_000 and sum(map(sum, mask)) == 9604

    pb = PoissonBlend(200)
    pb.blend(dst, src, mask)  # 预热（含首次三角函数表等）

    timings_ms = []
    out = None
    for _ in range(3):
        t0 = time.perf_counter()
        out = pb.blend(dst, src, mask)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    best = min(timings_ms)
    assert best <= 900.0, f"10k blend best={best:.1f} ms, all={timings_ms}"
    assert len(out) == 100 and all(len(row) == 100 for row in out)
    assert max_outside_diff(out, dst, mask) == 0.0


# --------------------------------------------------------------------------- #
# 6. 非法掩码 / 非法区域：可区分报错，且都是 ValueError
# --------------------------------------------------------------------------- #
def test_invalid_iters_raises_distinct_error():
    for bad in (0, -1, -100):
        with pytest.raises(InvalidIterationsError):
            PoissonBlend(bad)
        with pytest.raises(ValueError):
            PoissonBlend(bad)
    with pytest.raises(InvalidIterationsError):
        PoissonBlend("200")


def test_full_image_mask_raises_full_mask_error():
    full = [[1, 1], [1, 1]]
    with pytest.raises(FullMaskError) as ei:
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, full)
    assert isinstance(ei.value, ValueError)
    assert "整" in str(ei.value) or "全图" in str(ei.value)


def test_empty_region_mask_raises_empty_region_error():
    empty = [[0, 0], [0, 0]]
    with pytest.raises(EmptyRegionError) as ei:
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, empty)
    assert isinstance(ei.value, ValueError)
    assert "空" in str(ei.value)


def test_full_mask_and_empty_region_errors_are_distinguishable():
    full_err = empty_err = None
    try:
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, [[1, 1], [1, 1]])
    except FullMaskError as e:
        full_err = e
    try:
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, [[0, 0], [0, 0]])
    except EmptyRegionError as e:
        empty_err = e
    assert full_err is not None and empty_err is not None
    assert type(full_err) is not type(empty_err)
    assert not isinstance(full_err, EmptyRegionError)
    assert not isinstance(empty_err, FullMaskError)
    assert isinstance(full_err, PoissonBlendError)
    assert isinstance(empty_err, PoissonBlendError)


@pytest.mark.parametrize("bad_mask", [
    [],
    [[]],
    [[0, 1], [0]],            # 行宽不齐
    [[0, 1, 0], [0, 0, 1]],   # 形状与 2x2 图像不一致
    [["x", 1], [0, 0]],       # 非法掩码元素
])
def test_malformed_mask_raises_mask_shape_error(bad_mask):
    with pytest.raises(ValueError):
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, bad_mask)
    with pytest.raises(MaskShapeError):
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, bad_mask)


def test_shape_mismatch_src_raises():
    with pytest.raises(ValueError):
        PoissonBlend(200).blend(DST_SMOKE, [[0.9]], MASK_ONE)
    with pytest.raises(GridShapeError):
        PoissonBlend(200).blend(DST_SMOKE, [[0.9]], MASK_ONE)


@pytest.mark.parametrize("bad_dst", [
    [[float("nan"), 0.4], [0.6, 0.8]],
    [[float("inf"), 0.4], [0.6, 0.8]],
    [[0.2, float("-inf")], [0.6, 0.8]],
    [],
    [[0.2, 0.4], [0.6]],      # 锯齿行
    "not-an-image",
])
def test_invalid_dst_raises(bad_dst):
    with pytest.raises(ValueError):
        PoissonBlend(200).blend(bad_dst, SRC_CONST, MASK_ONE)


def test_nan_in_src_and_mask_raises():
    bad_src = [[float("nan"), 0.9], [0.9, 0.9]]
    with pytest.raises(NaNInputError):
        PoissonBlend(200).blend(DST_SMOKE, bad_src, MASK_ONE)
    bad_mask = [[float("nan"), 1.0], [0, 0]]
    with pytest.raises(NaNInputError):
        PoissonBlend(200).blend(DST_SMOKE, SRC_CONST, bad_mask)


# --------------------------------------------------------------------------- #
# 7. API 契约 / 鲁棒性
# --------------------------------------------------------------------------- #
def test_determinism_across_instances_and_calls():
    pb1 = PoissonBlend(200)
    pb2 = PoissonBlend(200)
    a = pb1.blend([r[:] for r in DST_SMOKE], [r[:] for r in SRC_CONST],
                  [r[:] for r in MASK_ONE])
    b = pb2.blend([r[:] for r in DST_SMOKE], [r[:] for r in SRC_CONST],
                  [r[:] for r in MASK_ONE])
    assert a == b
    assert pb1.blend(DST_SMOKE, SRC_CONST, MASK_ONE) == a


def test_does_not_mutate_inputs():
    dst = [r[:] for r in DST_SMOKE]
    src = [r[:] for r in SRC_CONST]
    mask = [r[:] for r in MASK_ONE]
    snapshot = copy.deepcopy((dst, src, mask))
    PoissonBlend(200).blend(dst, src, mask)
    assert (dst, src, mask) == snapshot


@pytest.mark.parametrize("h,w", [(1, 1), (3, 7), (37, 53), (100, 100)])
def test_shape_preserved_for_various_sizes(h, w):
    dst = rng_image(h, w, h * 100 + w)
    src = rng_image(h, w, h * 100 + w + 1)
    mask = rect_mask(h, w, max(0, 1), h - max(0, 1), max(0, 1), w - max(0, 1))
    if sum(map(sum, mask)) == 0 or sum(map(sum, mask)) == h * w:
        pytest.skip("degenerate mask for this size")
    out = PoissonBlend(200).blend(dst, src, mask)
    assert len(out) == h and all(len(row) == w for row in out)
    assert all(isinstance(v, float) for row in out for v in row)


def test_boundary_coordinates():
    pb = PoissonBlend(200)
    assert pb.boundary(MASK_ONE) == [[0, 1]]
    m = [[0, 0, 0, 0],
         [0, 1, 1, 0],
         [0, 1, 1, 0],
         [0, 0, 0, 0]]
    assert pb.boundary(m) == [[1, 1], [1, 2], [2, 1], [2, 2]]
    # 整图掩码没有背景邻域 -> 空轮廓（但 blend 会抛 FullMaskError）
    assert pb.boundary([[1, 1], [1, 1]]) == []


def test_module_level_api_and_exports():
    assert ipb.PoissonBlend is PoissonBlend
    assert ipb.blend is functional_blend
    assert callable(poisson_blend)
    out1 = functional_blend(DST_SMOKE, SRC_CONST, MASK_ONE)
    out2 = poisson_blend(DST_SMOKE, SRC_CONST, MASK_ONE)
    assert out1 == out2
    assert issubclass(FullMaskError, PoissonBlendError)
    assert issubclass(EmptyRegionError, PoissonBlendError)
    assert issubclass(InvalidIterationsError, ValueError)
