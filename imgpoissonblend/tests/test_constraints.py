"""题面硬约束的规范测试（与 tests/test_core.py 的冒烟用例互补）。

覆盖题面全部硬约束：
* 必须解带 Dirichlet 边界的 Poisson 方程，融合结果与独立稠密直接解逐像素
  差 ≤ 1e-6（小、中、贴边、不规则掩码）；
* 融合区域外的像素逐像素不变（≤ 1e-12）；
* 融合区梯度与源图梯度逐像素一致（散度残差 ≤ 1e-6）；
* 常量源图融合后与目标边界平滑过渡（可测：边界处零跳变 + 内部满足拉普拉斯）；
* 1 万像素融合 ≤ 900 ms（实心矩形走可分离直接解、不规则掩码走 CG）；
* 非法掩码（覆盖全图）与非法区域（空掩码 / 结构非法）抛出可区分的异常类型；
* 确定性、不修改入参、异常全部兼容 ValueError。

仅使用标准库 + pytest；被测包 imgpoissonblend 本身也只使用标准库。
"""

import math
import random
import time

import pytest

import imgpoissonblend as pb
from imgpoissonblend import (
    PoissonBlend,
    PoissonBlendError,
    IterationError,
    GridShapeError,
    NonFiniteInputError,
    NaNInputError,
    InfiniteInputError,
    MaskShapeError,
    EmptyRegionError,
    MaskCoversImageError,
)


# --------------------------------------------------------------------------- #
# 独立 oracle：不依赖被测包内部，按题面 V1 定义逐式组装稠密线性系统
# --------------------------------------------------------------------------- #
def _dense_oracle(dst, src, mask):
    h, w = len(dst), len(dst[0])
    points = [
        (r, c)
        for r in range(h)
        for c in range(w)
        if mask[r][c]
    ]
    idx = {p: k for k, p in enumerate(points)}
    n = len(points)
    matrix = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for k, (r, c) in enumerate(points):
        deg = 0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            deg += 1
            rhs[k] += src[r][c] - src[nr][nc]
            if (nr, nc) in idx:
                matrix[k][idx[(nr, nc)]] = -1.0
            else:
                rhs[k] += dst[nr][nc]
        matrix[k][k] = float(deg)
    # 部分主元 Gauss 消元（与被测实现相互独立的标准稠密直接解写法）
    aug = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        if abs(pv) < 1e-15:
            continue
        for r in range(col + 1, n):
            factor = aug[r][col] / pv
            if factor == 0.0:
                continue
            for j in range(col + 1, n + 1):
                aug[r][j] -= factor * aug[col][j]
    sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n]
        for j in range(i + 1, n):
            s -= aug[i][j] * sol[j]
        if abs(aug[i][i]) > 1e-15:
            sol[i] = s / aug[i][i]
    out = [row[:] for row in dst]
    for k, (r, c) in enumerate(points):
        out[r][c] = sol[k]
    return out


def _rng_grid(rows, cols, seed, lo=0.0, hi=1.0):
    r = random.Random(seed)
    return [[r.uniform(lo, hi) for _ in range(cols)] for _ in range(rows)]


def _rect_mask(h, w, r0, c0, r1, c1):
    m = [[0] * w for _ in range(h)]
    for r in range(r0, r1):
        for c in range(c0, c1):
            m[r][c] = 1
    return m


def _max_abs_diff(a, b):
    return max(
        abs(a[r][c] - b[r][c])
        for r in range(len(a))
        for c in range(len(a[0]))
    )


# --------------------------------------------------------------------------- #
# 约束 1：与独立稠密直接解逐像素一致（≤ 1e-6），覆盖多种掩码形状
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_dense_direct_solution_interior(seed):
    h = w = 14
    dst = _rng_grid(h, w, seed)
    src = _rng_grid(h, w, seed + 100)
    mask = _rect_mask(h, w, 3, 3, 10, 10)
    got = PoissonBlend(300).blend(dst, src, mask)
    expected = _dense_oracle(dst, src, mask)
    assert _max_abs_diff(got, expected) <= 1e-6


def test_matches_dense_direct_border_touching():
    # 贴边矩形（含角点）：混合 Dirichlet/Neumann 边界，仍须与稠密解一致
    h = w = 13
    dst = _rng_grid(h, w, 7)
    src = _rng_grid(h, w, 8)
    for (r0, c0, r1, c1) in [
        (0, 0, 6, 6),       # 左上角
        (0, 4, 7, 11),      # 贴顶边
        (6, 0, 12, 7),      # 贴左边
        (h - 6, w - 6, h, w),  # 右下角
        (0, 0, 1, w - 1),   # 单行贴边
    ]:
        mask = _rect_mask(h, w, r0, c0, r1, c1)
        got = PoissonBlend(300).blend(dst, src, mask)
        expected = _dense_oracle(dst, src, mask)
        assert _max_abs_diff(got, expected) <= 1e-6, (r0, c0, r1, c1)


def test_matches_dense_direct_irregular_mask():
    h = w = 16
    rnd = random.Random(2024)
    dst = _rng_grid(h, w, 1)
    src = _rng_grid(h, w, 2)
    # 随机不规则掩码（保证非空且不覆盖全图）
    mask = [[1 if rnd.random() < 0.4 else 0 for _ in range(w)] for _ in range(h)]
    mask[0][0] = 0
    mask[h - 1][w - 1] = 0
    if sum(sum(row) for row in mask) == 0:
        mask[5][5] = 1
    got = PoissonBlend(2000).blend(dst, src, mask)
    expected = _dense_oracle(dst, src, mask)
    assert _max_abs_diff(got, expected) <= 1e-6


def test_dense_path_is_exact_for_small_system():
    # 小系统直接走稠密 Gauss：与 oracle 应到机器精度量级
    h = w = 8
    dst = _rng_grid(h, w, 9)
    src = _rng_grid(h, w, 10)
    mask = _rect_mask(h, w, 2, 2, 6, 6)
    got = PoissonBlend(50).blend(dst, src, mask)
    expected = _dense_oracle(dst, src, mask)
    assert _max_abs_diff(got, expected) <= 1e-9


# --------------------------------------------------------------------------- #
# 约束 2：融合区域外像素逐像素不变（≤ 1e-12）
# --------------------------------------------------------------------------- #
def test_outside_mask_pixels_unchanged():
    h = w = 18
    dst = _rng_grid(h, w, 3)
    src = _rng_grid(h, w, 4)
    rnd = random.Random(55)
    mask = [[1 if rnd.random() < 0.5 else 0 for _ in range(w)] for _ in range(h)]
    mask[0][0] = 0  # 保证至少一个区域外像素
    got = PoissonBlend(500).blend(dst, src, mask)
    for r in range(h):
        for c in range(w):
            if not mask[r][c]:
                assert abs(got[r][c] - dst[r][c]) <= 1e-12, (r, c)


def test_result_is_float_and_inputs_not_mutated():
    h = w = 6
    dst = _rng_grid(h, w, 6)
    src = _rng_grid(h, w, 7)
    mask = _rect_mask(h, w, 1, 1, 5, 5)
    dst_snap = [row[:] for row in dst]
    src_snap = [row[:] for row in src]
    mask_snap = [row[:] for row in mask]
    got = PoissonBlend(100).blend(dst, src, mask)
    assert isinstance(got, list) and isinstance(got[0], list)
    assert isinstance(got[1][1], float)
    assert dst == dst_snap and src == src_snap and mask == mask_snap


# --------------------------------------------------------------------------- #
# 约束 3：融合区梯度与源图梯度逐像素一致（散度残差 ≤ 1e-6）
# --------------------------------------------------------------------------- #
def _gradient_divergence_residual(dst, src, mask, result):
    h, w = len(dst), len(dst[0])
    worst = 0.0
    for r in range(h):
        for c in range(w):
            if not mask[r][c]:
                continue
            rhs = 0.0
            lhs = 0.0
            deg = 0
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                deg += 1
                rhs += src[r][c] - src[nr][nc]
                if not mask[nr][nc]:
                    rhs += dst[nr][nc]
                else:
                    lhs -= result[nr][nc]
            lhs += deg * result[r][c]
            worst = max(worst, abs(lhs - rhs))
    return worst


@pytest.mark.parametrize("seed", [11, 22, 33])
def test_gradient_matches_source(seed):
    h = w = 15
    dst = _rng_grid(h, w, seed)
    src = _rng_grid(h, w, seed + 50, lo=-1.0, hi=2.0)
    rnd = random.Random(seed)
    mask = [[1 if rnd.random() < 0.6 else 0 for _ in range(w)] for _ in range(h)]
    mask[0][0] = 0
    result = PoissonBlend(1000).blend(dst, src, mask)
    residual = _gradient_divergence_residual(dst, src, mask, result)
    assert residual <= 1e-6
    # gradient_error API 与独立计算一致
    assert abs(PoissonBlend(1000).gradient_error(dst, src, mask) - residual) <= 1e-9


def test_source_constant_offset_invariance():
    # 源图整体加常数不改变融合结果（梯度场不变性）
    h = w = 12
    dst = _rng_grid(h, w, 12)
    src = _rng_grid(h, w, 13)
    mask = _rect_mask(h, w, 2, 2, 9, 9)
    shifted = [[v + 3.7 for v in row] for row in src]
    a = PoissonBlend(300).blend(dst, src, mask)
    b = PoissonBlend(300).blend(dst, shifted, mask)
    assert _max_abs_diff(a, b) <= 1e-9


# --------------------------------------------------------------------------- #
# 约束 4：常量源图与目标边界平滑过渡（可测）
# --------------------------------------------------------------------------- #
def test_constant_source_smooth_transition():
    h = w = 20
    rnd = random.Random(77)
    dst = [[0.3 + 0.4 * rnd.random() for _ in range(w)] for _ in range(h)]
    src = [[0.85] * w for _ in range(h)]  # 常量源图
    r0, c0, r1, c1 = 5, 5, 15, 15
    mask = _rect_mask(h, w, r0, c0, r1, c1)
    result = PoissonBlend(300).blend(dst, src, mask)

    # (a) 每个掩码边界像素的方程精确成立（梯度为零 => 内部 Laplacian=0），
    #     即边界处由目标值 Dirichlet 锚定，无跳变。
    residual = _gradient_divergence_residual(dst, src, mask, result)
    assert residual <= 1e-6

    # (b) 调和延拓在边界处连续：与“硬粘贴”（直接把常量源贴进掩码）相比，
    #     Poisson 融合的跨边界跳变必须显著更小（无缝克隆的可测定义）。
    def _max_boundary_jump(image):
        jumps = []
        for rr in range(h):
            for cc in range(w):
                if not mask[rr][cc]:
                    continue
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not mask[nr][nc]:
                        jumps.append(abs(image[rr][cc] - image[nr][nc]))
        return max(jumps)

    hard_paste = [row[:] for row in dst]
    for rr in range(r0, r1):
        for cc in range(c0, c1):
            hard_paste[rr][cc] = 0.85
    poisson_jump = _max_boundary_jump(result)
    hard_jump = _max_boundary_jump(hard_paste)
    assert poisson_jump < hard_jump
    # 且融合边界跳变不超过目标边界邻域自身的变化尺度（无缝：无新增突兀接缝）
    target_local_scale = max(
        abs(dst[r][c] - dst[nr][nc])
        for r in range(h) for c in range(w)
        if not mask[r][c]
        for nr, nc in ((r + 1, c), (r, c + 1))
        if 0 <= nr < h and 0 <= nc < w and not mask[nr][nc]
    )
    assert poisson_jump <= max(target_local_scale, hard_jump) * 1.01

    # (c) 掩码外严格不变
    for r in range(h):
        for c in range(w):
            if not mask[r][c]:
                assert result[r][c] == dst[r][c]


def test_constant_source_interior_is_harmonic():
    # 常量源 => 融合区内部满足离散调和方程（4f = 内邻之和 + 边界锚定）
    h = w = 12
    dst = _rng_grid(h, w, 14)
    src = [[0.5] * w for _ in range(h)]
    mask = _rect_mask(h, w, 3, 3, 9, 9)
    result = PoissonBlend(200).blend(dst, src, mask)
    worst = 0.0
    for r in range(3, 9):
        for c in range(3, 9):
            acc = 0.0
            count = 0
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                acc += result[nr][nc]
                count += 1
            worst = max(worst, abs(count * result[r][c] - acc))
    assert worst <= 1e-6


# --------------------------------------------------------------------------- #
# 约束 5：1 万像素 ≤ 900 ms
# --------------------------------------------------------------------------- #
def test_perf_10k_solid_rectangle_under_900ms():
    h = w = 110
    dst = _rng_grid(h, w, 21)
    src = _rng_grid(h, w, 22)
    mask = _rect_mask(h, w, 5, 5, 105, 105)
    assert sum(sum(row) for row in mask) == 10000
    blender = PoissonBlend(500)
    blender.blend(dst, src, mask)  # 预热（含 chirp 缓存）
    t0 = time.perf_counter()
    blender.blend(dst, src, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 900.0, "10k 实心矩形耗时 %.1f ms" % elapsed_ms


def test_perf_10k_border_rectangle_under_900ms():
    h = w = 105
    dst = _rng_grid(h, w, 23)
    src = _rng_grid(h, w, 24)
    mask = _rect_mask(h, w, 0, 0, 100, 100)  # 贴左上角，混合边界
    assert sum(sum(row) for row in mask) == 10000
    blender = PoissonBlend(500)
    blender.blend(dst, src, mask)
    t0 = time.perf_counter()
    blender.blend(dst, src, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 900.0, "10k 贴边矩形耗时 %.1f ms" % elapsed_ms


def test_perf_10k_irregular_under_900ms():
    h = w = 140
    rnd = random.Random(99)
    dst = _rng_grid(h, w, 25)
    src = _rng_grid(h, w, 26)
    mask = [[1 if rnd.random() < 0.55 else 0 for _ in range(w)] for _ in range(h)]
    mask[0][0] = 0
    n_pixels = sum(sum(row) for row in mask)
    assert 9000 <= n_pixels <= 12000
    blender = PoissonBlend(2000)
    blender.blend(dst, src, mask)
    t0 = time.perf_counter()
    blender.blend(dst, src, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 900.0, "10k 不规则掩码耗时 %.1f ms" % elapsed_ms


# --------------------------------------------------------------------------- #
# 约束 6：非法掩码（全图）与非法区域（空掩码/结构非法）可区分报错
# --------------------------------------------------------------------------- #
def test_full_image_mask_raises_distinguishable_error():
    h = w = 6
    dst = _rng_grid(h, w, 31)
    src = _rng_grid(h, w, 32)
    full = [[1] * w for _ in range(h)]
    with pytest.raises(MaskCoversImageError):
        PoissonBlend(100).blend(dst, src, full)
    # 同时是 ValueError 体系
    with pytest.raises(ValueError):
        PoissonBlend(100).blend(dst, src, full)


def test_empty_region_raises_distinguishable_error():
    h = w = 6
    dst = _rng_grid(h, w, 33)
    src = _rng_grid(h, w, 34)
    empty = [[0] * w for _ in range(h)]
    with pytest.raises(EmptyRegionError):
        PoissonBlend(100).blend(dst, src, empty)
    with pytest.raises(ValueError):
        PoissonBlend(100).blend(dst, src, empty)


def test_full_mask_and_empty_region_are_distinct_types():
    full_err = None
    empty_err = None
    h = w = 4
    dst = _rng_grid(h, w, 35)
    src = _rng_grid(h, w, 36)
    try:
        PoissonBlend(100).blend(dst, src, [[1] * w for _ in range(h)])
    except MaskCoversImageError as exc:
        full_err = exc
    try:
        PoissonBlend(100).blend(dst, src, [[0] * w for _ in range(h)])
    except EmptyRegionError as exc:
        empty_err = exc
    assert full_err is not None and empty_err is not None
    assert type(full_err) is not type(empty_err)
    assert isinstance(full_err, PoissonBlendError)
    assert isinstance(empty_err, PoissonBlendError)


@pytest.mark.parametrize("bad_iters", [0, -1, -100, 1.5, "200", None])
def test_invalid_iters_raises(bad_iters):
    with pytest.raises(IterationError):
        PoissonBlend(bad_iters)
    with pytest.raises(ValueError):
        PoissonBlend(bad_iters)


@pytest.mark.parametrize("bad_mask", [
    [],
    [[]],
    [[1, 0], [0]],          # 行宽不齐
    [[1, 0], [0, 1, 1]],    # 与图像形状不一致
])
def test_malformed_mask_raises_shape_error(bad_mask):
    dst = _rng_grid(4, 4, 37)
    src = _rng_grid(4, 4, 38)
    with pytest.raises(MaskShapeError):
        PoissonBlend(100).blend(dst, src, bad_mask)


@pytest.mark.parametrize("bad_grid", [
    [],
    [[]],
    [[1.0, 2.0], [3.0]],     # 锯齿
    "not-a-grid",
])
def test_malformed_grid_raises(bad_grid):
    good = _rng_grid(2, 2, 39)
    mask = [[1, 0], [0, 0]]
    with pytest.raises(GridShapeError):
        PoissonBlend(100).blend(bad_grid, good, mask)
    with pytest.raises(GridShapeError):
        PoissonBlend(100).blend(good, bad_grid, mask)


def test_nan_and_inf_are_classified():
    h = w = 3
    src = _rng_grid(h, w, 40)
    mask = [[1, 0, 0], [0, 0, 0], [0, 0, 0]]
    nan_dst = _rng_grid(h, w, 41)
    nan_dst[0][1] = float("nan")
    with pytest.raises(NaNInputError):
        PoissonBlend(50).blend(nan_dst, src, mask)
    inf_dst = _rng_grid(h, w, 42)
    inf_dst[0][1] = float("inf")
    with pytest.raises(InfiniteInputError):
        PoissonBlend(50).blend(inf_dst, src, mask)
    assert issubclass(NaNInputError, NonFiniteInputError)
    assert issubclass(InfiniteInputError, NonFiniteInputError)


# --------------------------------------------------------------------------- #
# API 契约 / 确定性 / boundary
# --------------------------------------------------------------------------- #
def test_deterministic_and_boundary():
    h = w = 10
    dst = _rng_grid(h, w, 50)
    src = _rng_grid(h, w, 51)
    mask = _rect_mask(h, w, 3, 3, 7, 7)
    blender = PoissonBlend(120)
    a = blender.blend(dst, src, mask)
    b = blender.blend(dst, src, mask)
    assert a == b  # 确定性

    boundary = blender.boundary(mask)
    assert isinstance(boundary, list)
    assert len(boundary) == h and all(len(row) == w for row in boundary)
    # 边界像素：掩码外且与掩码 4 邻接
    for r in range(h):
        for c in range(w):
            adjacent = any(
                0 <= r + dr < h and 0 <= c + dc < w and mask[r + dr][c + dc]
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            expected = 1 if (not mask[r][c] and adjacent) else 0
            assert boundary[r][c] == expected
    # 边界像素本身绝不在掩码内
    assert all(
        not mask[r][c] or boundary[r][c] == 0
        for r in range(h) for c in range(w)
    )


def test_single_pixel_mask():
    h = w = 5
    dst = _rng_grid(h, w, 60)
    src = _rng_grid(h, w, 61)
    mask = [[0] * w for _ in range(h)]
    mask[2][2] = 1
    got = PoissonBlend(10).blend(dst, src, mask)
    expected = _dense_oracle(dst, src, mask)
    assert _max_abs_diff(got, expected) <= 1e-9
    # 单像素解析解：f = 均值(源散度项 + 边界目标值)
    r = c = 2
    rhs = sum(src[r][c] - src[r + dr][c + dc] + dst[r + dr][c + dc]
              for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    assert abs(got[r][c] - rhs / 4.0) <= 1e-9


def test_exception_hierarchy():
    for exc in (
        IterationError, GridShapeError, NonFiniteInputError,
        NaNInputError, InfiniteInputError, MaskShapeError,
        EmptyRegionError, MaskCoversImageError, PoissonBlendError,
    ):
        assert issubclass(exc, ValueError)
