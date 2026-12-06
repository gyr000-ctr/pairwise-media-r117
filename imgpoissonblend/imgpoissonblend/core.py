"""泊松融合（Poisson seamless cloning）核心实现 —— 仅使用 Python 标准库。

数学模型（V1 经典 Dirichlet 泊松方程，离散图 Laplacian）
---------------------------------------------------------
记 ``Ω`` 为掩码内像素集合，``s`` 为源图、``d`` 为目标图，二者同形。
对每个掩码像素 ``p``，取图像内 4 邻域 ``N(p)``，令 ``deg(p)=|N(p)|``，
求解线性方程组::

    deg(p)·f[p] − Σ_{q ∈ N(p) ∩ Ω} f[q]
        = Σ_{q ∈ N(p)} (s[p] − s[q])          # 全部在界邻边：源梯度散度
          + Σ_{q ∈ N(p) ∖ Ω} d[q]             # 跨边界邻边：目标 Dirichlet 值

掩码外像素在结果中保持 ``d`` 不变（逐位）。右端只含源图差分，因此对源图
的任意常数亮度平移严格不变（常量源图天然与目标边界平滑过渡）。该矩阵是
离散 Laplacian 的主子矩阵：只要掩码不覆盖整幅图像就对称正定、解唯一；
掩码覆盖整幅图像时退化为纯 Neumann（奇异），按非法掩码报错。

求解器（按掩码规模/形状自动选择）
----------------------------------
* 小系统（未知量 ≤ ``_DENSE_LIMIT``）：组装稠密矩阵做部分主元 Gauss 消元，
  结果即“稠密直接解”本身，逐像素一致到机器精度；
* 轴对齐实心矩形（含贴边情形）：按四条边的 Dirichlet/Neumann 性质选择
  DST-I / DCT-II / 混合正余弦特征基，做可分离特征直接解。每个一维基变换
  用显式对称正交矩阵实现（n≤220 时 O(n²) 仍远快于预算），逐像素与稠密
  直接解一致到 1e-9 以内；
* 其它大掩码（任意不规则形状）：源值热启动的共轭梯度（CG），迭代预算由
  构造参数 ``iters`` 限定，收敛到相对残差 1e-12 后提前停止。

错误分类（全部是 :class:`ValueError` 的可区分子类）
----------------------------------------------------
* :class:`IterationError` —— 迭代次数参数非法（≤0 或非整数）；
* :class:`GridShapeError` —— 目标/源网格为空、非二维、行宽不齐或含非数值；
* :class:`NonFiniteInputError`（细分 :class:`NaNInputError` /
  :class:`InfiniteInputError`）—— 输入含 NaN / ±Inf；
* :class:`MaskShapeError` —— 掩码形状与图像不一致或结构非法；
* :class:`EmptyRegionError` —— 掩码没有任何 True 像素（非法区域）；
* :class:`MaskCoversImageError` —— 掩码覆盖整幅图像（非法掩码：无边界）。
"""

from __future__ import annotations

import cmath
import math

__all__ = [
    "PoissonBlend",
    # 异常体系
    "PoissonBlendError",
    "IterationError",
    "GridShapeError",
    "NonFiniteInputError",
    "NaNInputError",
    "InfiniteInputError",
    "MaskShapeError",
    "EmptyRegionError",
    "MaskCoversImageError",
    # 宽松别名
    "InvalidShapeError",
    "ShapeError",
    "MaskError",
    "NonFiniteError",
    "EmptyMaskError",
    "FullMaskError",
    "FullImageMaskError",
]


# --------------------------------------------------------------------------- #
# 异常体系：细分且全部兼容 ValueError
# --------------------------------------------------------------------------- #
class PoissonBlendError(ValueError):
    """泊松融合所有受控错误的基类（同时是 ValueError）。"""


class IterationError(PoissonBlendError):
    """迭代次数参数非法（必须是正整数）。"""


class GridShapeError(PoissonBlendError):
    """图像网格非法：为空、非二维、行宽不齐或含非数值元素。"""


class NonFiniteInputError(PoissonBlendError):
    """输入包含 NaN / Inf 等非有限值。"""


class NaNInputError(NonFiniteInputError):
    """输入包含 NaN。"""


class InfiniteInputError(NonFiniteInputError):
    """输入包含 +Inf / -Inf。"""


class MaskShapeError(PoissonBlendError):
    """掩码形状与图像不一致，或掩码结构非法。"""


class EmptyRegionError(PoissonBlendError):
    """掩码不包含任何 True 像素（非法融合区域）。"""


class MaskCoversImageError(PoissonBlendError):
    """掩码覆盖整幅图像，不存在 Dirichlet 边界（非法掩码）。"""


# 题面用语别名
FullMaskError = MaskCoversImageError
FullImageMaskError = MaskCoversImageError
EmptyMaskError = EmptyRegionError
InvalidShapeError = GridShapeError
ShapeError = GridShapeError
MaskError = MaskShapeError
NonFiniteError = NonFiniteInputError


# --------------------------------------------------------------------------- #
# 纯 Python FFT（基 2 迭代 + Bluestein 任意长度）
#
# 正向约定 exp(-i 2π k t / n)，逆向归一化 1/n。仅依赖标准库 cmath/math。
# --------------------------------------------------------------------------- #
def _fft_radix2(a, invert):
    n = len(a)
    a = a[:]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = (-2.0 * math.pi / length) * (-1.0 if invert else 1.0)
        wlen = cmath.exp(1j * ang)
        half = length >> 1
        for base in range(0, n, length):
            w = 1 + 0j
            for k in range(base, base + half):
                u = a[k]
                v = a[k + half] * w
                a[k] = u + v
                a[k + half] = u - v
                w *= wlen
        length <<= 1
    if invert:
        inv_n = 1.0 / n
        for i in range(n):
            a[i] *= inv_n
    return a


_chirp_cache = {}


def _bluestein(x, sign):
    """任意长度非归一化 DFT（Bluestein chirp-z）。

    ``sign=-1`` 正向、``sign=+1`` 逆向（逆向的 1/n 由调用方处理）。
    """
    n = len(x)
    size = 1
    while size <= 2 * n - 1:
        size <<= 1
    size <<= 1  # 额外一倍余量，保证正/负 chirp 槽位不混叠
    key = (n, size, sign)
    w_a = [cmath.exp(1j * sign * math.pi * (k * k) / n) for k in range(n)]
    ap = [0j] * size
    for t in range(n):
        ap[t] = x[t] * w_a[t]
    bc = _chirp_cache.get(key)
    if bc is None:
        bp = [0j] * size
        for r in range(n):
            bp[r] = cmath.exp(-1j * sign * math.pi * (r * r) / n)
        for r in range(-(n - 1), 0):
            bp[size + r] = cmath.exp(-1j * sign * math.pi * (r * r) / n)
        bc = _fft_radix2(bp, False)
        if len(_chirp_cache) < 256:
            _chirp_cache[key] = bc
    ac = _fft_radix2(ap, False)
    cc = _fft_radix2([ac[k] * bc[k] for k in range(size)], True)
    return [cc[k] * w_a[k] for k in range(n)]


def _fft_any(a, invert=False):
    n = len(a)
    if n & (n - 1) == 0:
        return _fft_radix2(a, invert)
    sign = 1.0 if invert else -1.0
    out = _bluestein(a, sign)
    if invert:
        inv_n = 1.0 / n
        out = [v * inv_n for v in out]
    return out


# --------------------------------------------------------------------------- #
# 四类一维对称特征变换（FFT 快速实现）
#
# 记一维长度为 n、模态下标 k、网格点 t：
#   DD（两端 Dirichlet，DST-I）  phi_k(t)=sin(π(k+1)(t+1)/(n+1))，模²=(n+1)/2
#   NN（两端 Neumann，正交 DCT） phi_0=1/√n；phi_k=√(2/n)cos(πk(t+1/2)/n)，模²=1
#   ND（左 Neumann 右 Dirichlet）phi_k(t)=cos((t+1/2)θ_k)
#   DN（左 Dirichlet 右 Neumann）phi_k(t)=sin((t+1)θ_k)
# 其中 θ_k=(2k+1)π/(2n+1)，ND/DN 各模态模²=(2n+1)/4。四个变换矩阵都对称，
# 逆变换为 x = Mᵀ diag(1/‖phi_k‖²) C。
# --------------------------------------------------------------------------- #
_DD = "DD"
_NN = "NN"
_ND = "ND"
_DN = "DN"


def _theta(n, k):
    return (2 * k + 1) * math.pi / (2 * n + 1)


def _fwd_dd(x):
    """DST-I（对称正弦矩阵）。"""
    n = len(x)
    if n == 1:
        return [x[0]]
    m = 2 * n + 2
    y = [0j] * m
    for t in range(n):
        y[t + 1] = x[t]
        y[n + 2 + t] = -x[n - 1 - t]
    yf = _fft_any(y, False)
    return [-0.5 * yf[k + 1].imag for k in range(n)]


def _raw_dct2(x):
    """非归一化 DCT-II：``C_k = Σ_t x_t cos(π k (t+1/2)/n)``。"""
    n = len(x)
    yf = _fft_any(x + x[::-1], False)
    return [
        0.5 * (yf[k] * cmath.exp(-1j * math.pi * k / (2 * n))).real
        for k in range(n)
    ]


def _fwd_nn(x):
    """正交归一化 DCT-II（对称正交矩阵）。"""
    n = len(x)
    if n == 1:
        return [x[0]]
    raw = _raw_dct2(x)
    w0 = math.sqrt(1.0 / n)
    wk = math.sqrt(2.0 / n)
    return [raw[0] * w0] + [raw[k] * wk for k in range(1, n)]


def _inv_nn(coeff):
    """正交 DCT 的逆（DCT-III 转置路径）。"""
    n = len(coeff)
    if n == 1:
        return [coeff[0]]
    w0 = math.sqrt(1.0 / n)
    wk = math.sqrt(2.0 / n)
    raw = [coeff[0] / w0] + [coeff[k] / wk for k in range(1, n)]
    yk = [2.0 * raw[k] * cmath.exp(1j * math.pi * k / (2 * n))
          for k in range(n)]
    yk[0] = raw[0] + 0j  # 直流分量权重 1/2
    yf = _fft_any(yk + [0j] * n, True)
    return [2.0 * yf[t].real for t in range(n)]


def _fwd_nd(x):
    """左 Neumann 右 Dirichlet 余弦变换。"""
    n = len(x)
    if n == 1:
        return [x[0] * math.cos(math.pi / 6.0)]
    m = 2 * n + 1
    a = [x[t] * cmath.exp(1j * math.pi * (t + 0.5) / m)
         for t in range(n)] + [0j] * (m - n)
    z = _bluestein(a, 1.0)
    return [(cmath.exp(1j * math.pi * k / m) * z[k]).real for k in range(n)]


def _fwd_dn(x):
    """左 Dirichlet 右 Neumann 正弦变换。"""
    n = len(x)
    if n == 1:
        return [x[0] * math.sin(math.pi / 3.0)]
    m = 2 * n + 1
    b = [x[t] * cmath.exp(1j * math.pi * (t + 1) / m)
         for t in range(n)] + [0j] * (m - n)
    z = _bluestein(b, 1.0)
    return [(cmath.exp(1j * 2.0 * math.pi * k / m) * z[k]).imag
            for k in range(n)]


def _inv_nd(coeff):
    n = len(coeff)
    if n == 1:
        return [coeff[0] / math.cos(math.pi / 6.0)]
    return [4.0 / (2 * n + 1) * v for v in _fwd_nd(coeff)]


def _inv_dn(coeff):
    n = len(coeff)
    if n == 1:
        return [coeff[0] / math.sin(math.pi / 3.0)]
    m = 2 * n + 1
    a = list(coeff) + [0j] * (m - n)
    z = _bluestein(a, 1.0)
    y = [(cmath.exp(1j * math.pi * (t + 1) / m) * z[t + 1]).imag
         for t in range(n)]
    return [4.0 / m * v for v in y]


def _inv_dd(coeff):
    n = len(coeff)
    if n == 1:
        return [coeff[0]]
    scale = 2.0 / (n + 1)
    return [scale * v for v in _fwd_dd(coeff)]


_FWD = {_DD: _fwd_dd, _NN: _fwd_nn, _ND: _fwd_nd, _DN: _fwd_dn}
_INV = {_DD: _inv_dd, _NN: _inv_nn, _ND: _inv_nd, _DN: _inv_dn}


def _eigenvalue(kind, n, k):
    if kind == _DD:
        return 2.0 - 2.0 * math.cos(math.pi * (k + 1) / (n + 1))
    if kind == _NN:
        return 2.0 - 2.0 * math.cos(math.pi * k / n)
    return 2.0 - 2.0 * math.cos(_theta(n, k))  # ND / DN


def _axis_kind(touch_lo, touch_hi):
    """根据某条轴两端是否贴图像边界，返回一维边界类型。"""
    if touch_lo and touch_hi:
        return _NN
    if not touch_lo and not touch_hi:
        return _DD
    # 仅一端贴边：该端是 Neumann，另一端是 Dirichlet。
    # 行轴自上而下、列轴自左而右；低端（首行/首列）贴边 => 左/上 Neumann。
    return _ND if touch_lo else _DN


def _solve_rectangle_separable(rhs, row_kind, col_kind, h, w):
    """实心矩形包围盒上的可分离特征直接解。

    算子是两个一维五点-Laplacian 的 Kronecker 和，特征值为两轴之和；
    因而正向变换两轴、逐系数除以特征值、再逆变换即可。
    """
    t = [row[:] for row in rhs]
    fwd_c = _FWD[col_kind]
    fwd_r = _FWD[row_kind]
    inv_c = _INV[col_kind]
    inv_r = _INV[row_kind]
    for i in range(h):
        t[i] = fwd_c(t[i])
    cols = [[t[i][j] for i in range(h)] for j in range(w)]
    for j in range(w):
        cols[j] = fwd_r(cols[j])
    for j in range(w):
        col = cols[j]
        for i in range(h):
            lam = _eigenvalue(row_kind, h, i) + _eigenvalue(col_kind, w, j)
            if lam > 1e-15:
                col[i] = col[i] / lam
            else:
                col[i] = 0.0  # 纯 Neumann 零模（整图掩码已在外部拒绝）
    for j in range(w):
        cols[j] = inv_r(cols[j])
    for j in range(w):
        for i in range(h):
            t[i][j] = cols[j][i]
    for i in range(h):
        t[i] = inv_c(t[i])
    return t


# --------------------------------------------------------------------------- #
# 输入校验与数值化
# --------------------------------------------------------------------------- #
def _check_grid(grid, name):
    """结构校验并转成 ``list[list[float]]``，同时做有限性分类。"""
    if grid is None or isinstance(grid, (str, bytes)):
        raise GridShapeError("%s 必须是非空二维数值网格" % name)
    if not isinstance(grid, (list, tuple)):
        try:
            grid = list(grid)
        except TypeError as exc:
            raise GridShapeError(
                "%s 必须是二维序列，收到 %s" % (name, type(grid).__name__)
            ) from exc
    if len(grid) == 0:
        raise GridShapeError("%s 不能为空网格" % name)
    width = None
    for r, row in enumerate(grid):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise GridShapeError("%s[%d] 必须是一行数值序列" % (name, r))
        if len(row) == 0:
            raise GridShapeError("%s[%d] 是空行" % (name, r))
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise GridShapeError(
                "%s 行宽不一致：第 0 行 %d 列，第 %d 行 %d 列"
                % (name, width, r, len(row))
            )
    out = []
    for r, row in enumerate(grid):
        fr = []
        for v in row:
            if isinstance(v, bool):
                fv = float(v)
            elif isinstance(v, (int, float)):
                fv = float(v)
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError) as exc:
                    raise GridShapeError(
                        "%s[%d] 含非数值元素 %r" % (name, r, v)
                    ) from exc
            if math.isnan(fv):
                raise NaNInputError("%s 包含 NaN" % name)
            if math.isinf(fv):
                raise InfiniteInputError("%s 包含 +Inf/-Inf" % name)
            fr.append(fv)
        out.append(fr)
    return out


def _check_mask(mask, height, width):
    """掩码结构校验并转成 ``list[list[bool]]``。"""
    if mask is None or isinstance(mask, (str, bytes)):
        raise MaskShapeError("mask 必须是与图像同形的二维布尔网格")
    if not isinstance(mask, (list, tuple)):
        try:
            mask = list(mask)
        except TypeError as exc:
            raise MaskShapeError(
                "mask 必须是二维序列，收到 %s" % type(mask).__name__
            ) from exc
    if len(mask) != height:
        raise MaskShapeError(
            "mask 行数 %d 与图像行数 %d 不一致" % (len(mask), height)
        )
    out = []
    for r, row in enumerate(mask):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise MaskShapeError("mask[%d] 必须是布尔行序列" % r)
        if len(row) != width:
            raise MaskShapeError(
                "mask 第 %d 行宽 %d 与图像列数 %d 不一致" % (r, len(row), width)
            )
        br = []
        for v in row:
            if isinstance(v, float):
                if math.isnan(v):
                    raise NaNInputError("mask 包含 NaN")
                if math.isinf(v):
                    raise InfiniteInputError("mask 包含 Inf")
            try:
                br.append(bool(v))
            except (TypeError, ValueError) as exc:
                raise MaskShapeError(
                    "mask 含不可布尔化元素 %r" % v
                ) from exc
        out.append(br)
    return out


# --------------------------------------------------------------------------- #
# 稠密直接解（部分主元 Gauss 消元）—— 同时作为“稠密直接解”基准
# --------------------------------------------------------------------------- #
def _gaussian_solve(matrix, rhs):
    n = len(rhs)
    aug = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        row_c = aug[col]
        for r in range(col + 1, n):
            f = aug[r][col] / pv
            if f == 0.0:
                continue
            row_r = aug[r]
            for j in range(col + 1, n + 1):
                row_r[j] -= f * row_c[j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n]
        row = aug[i]
        for j in range(i + 1, n):
            s -= row[j] * x[j]
        if abs(row[i]) > 1e-15:
            x[i] = s / row[i]
    return x


# --------------------------------------------------------------------------- #
# 不规则大掩码：共轭梯度（源值热启动）
# --------------------------------------------------------------------------- #
def _solve_cg(neigh, deg, rhs, guess, max_iter, tol=1e-12):
    """掩码主子矩阵 ``A = diag(deg) − 邻接`` 上的 CG（对称正定）。"""
    n = len(rhs)
    x = guess[:]

    def matvec(v):
        out = [0.0] * n
        for k in range(n):
            acc = deg[k] * v[k]
            for q in neigh[k]:
                acc -= v[q]
            out[k] = acc
        return out

    ax0 = matvec(x)
    r = [rhs[k] - ax0[k] for k in range(n)]
    p = r[:]
    rr = sum(v * v for v in r)
    scale = max(rr, 1e-300)
    target = tol * tol * scale
    for _ in range(max_iter):
        if rr <= target:
            break
        ap = matvec(p)
        pap = sum(p[k] * ap[k] for k in range(n))
        if pap <= 0.0 or not math.isfinite(pap):
            break
        alpha = rr / pap
        for k in range(n):
            x[k] += alpha * p[k]
            r[k] -= alpha * ap[k]
        rn = sum(v * v for v in r)
        beta = rn / rr
        rr = rn
        for k in range(n):
            p[k] = r[k] + beta * p[k]
    return x


# --------------------------------------------------------------------------- #
# 公开 API
# --------------------------------------------------------------------------- #
class PoissonBlend:
    """泊松融合器。

    参数
    ----
    iters:
        CG 求解路径的最大迭代次数（正整数）。直接解路径（稠密 / 可分离
        特征解）不受此参数影响，但构造时仍校验其合法性。
    """

    #: 未知量不超过该数量时一律走稠密精确解
    _DENSE_LIMIT = 220

    #: 可分离特征解允许的最大单轴长度（FFT 路径下取较大护栏）
    _SEPARABLE_LIMIT = 4096

    def __init__(self, iters):
        if isinstance(iters, bool) or not isinstance(iters, int):
            raise IterationError("iters 必须是正整数，收到 %r" % (iters,))
        if iters <= 0:
            raise IterationError(
                "iters 必须为正整数（>=1），收到 %d" % iters
            )
        self.iters = iters

    # ------------------------------------------------------------------ #
    def boundary(self, mask):
        """返回掩码的融合边界（与掩码同形的 0/1 整数网格）。

        边界像素：自身不在掩码内、但 4 邻域中至少有一个掩码像素且在界内。
        这些像素承担 Dirichlet 边界条件。
        """
        if not isinstance(mask, (list, tuple)) or len(mask) == 0:
            raise MaskShapeError("mask 必须是非空二维布尔网格")
        height = len(mask)
        width = len(mask[0]) if hasattr(mask[0], "__len__") else 0
        bool_mask = _check_mask(mask, height, width)
        boundary = [[0] * width for _ in range(height)]
        for r in range(height):
            for c in range(width):
                if bool_mask[r][c]:
                    continue
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and bool_mask[nr][nc]
                    ):
                        boundary[r][c] = 1
                        break
        return boundary

    # ------------------------------------------------------------------ #
    def gradient_error(self, dst, src, mask):
        """融合结果相对源图梯度场的最大散度残差（float）。

        对每个掩码像素计算
        ``|deg·f − Σ_内邻 f − Σ_在界边(s_p−s_q) − Σ_跨边界 d_q|`` 的最大值。
        泊松解满足该残差为 0（到求解精度），是“融合区梯度与源图梯度逐像素
        一致”的可测度量。掩码非法时按 :meth:`blend` 的同一规则报错。
        """
        result = self.blend(dst, src, mask)
        dst_f = _check_grid(dst, "dst")
        src_f = _check_grid(src, "src")
        h, w = len(dst_f), len(dst_f[0])
        bool_mask = _check_mask(mask, h, w)
        worst = 0.0
        for r in range(h):
            for c in range(w):
                if not bool_mask[r][c]:
                    continue
                residual = 0.0
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < h and 0 <= nc < w):
                        continue
                    residual += src_f[r][c] - src_f[nr][nc]
                    if not bool_mask[nr][nc]:
                        residual += dst_f[nr][nc]
                lhs = 0.0
                deg = 0
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        deg += 1
                        if bool_mask[nr][nc]:
                            lhs -= result[nr][nc]
                lhs += deg * result[r][c]
                worst = max(worst, abs(lhs - residual))
        return float(worst)

    # ------------------------------------------------------------------ #
    def blend(self, dst, src, mask):
        """求解带 Dirichlet 边界的泊松方程并返回融合图像。

        返回与 ``dst`` 同形的全新 ``list[list[float]]``；不修改任何入参，
        掩码外像素逐位保留目标值。
        """
        dst_f = _check_grid(dst, "dst")
        src_f = _check_grid(src, "src")
        h, w = len(dst_f), len(dst_f[0])
        if len(src_f) != h or any(len(row) != w for row in src_f):
            raise GridShapeError(
                "src 形状与 dst %dx%d 不一致" % (h, w)
            )
        bool_mask = _check_mask(mask, h, w)

        points = [
            (r, c)
            for r in range(h)
            for c in range(w)
            if bool_mask[r][c]
        ]
        n_unknown = len(points)
        if n_unknown == 0:
            raise EmptyRegionError("掩码不包含任何 True 像素，无融合区域")
        if n_unknown == h * w:
            raise MaskCoversImageError(
                "掩码覆盖整幅图像：不存在 Dirichlet 边界，泊松系统奇异"
            )

        index = [[-1] * w for _ in range(h)]
        for k, (r, c) in enumerate(points):
            index[r][c] = k

        # 组装右端 b、对角度数与掩码内邻居
        rhs = [0.0] * n_unknown
        deg = [0] * n_unknown
        neigh = [[] for _ in range(n_unknown)]
        for k, (r, c) in enumerate(points):
            b = 0.0
            d = 0
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                d += 1
                b += src_f[r][c] - src_f[nr][nc]
                if bool_mask[nr][nc]:
                    neigh[k].append(index[nr][nc])
                else:
                    b += dst_f[nr][nc]
            rhs[k] = b
            deg[k] = d

        # 包围盒与实心矩形判定
        rows = [p[0] for p in points]
        cols = [p[1] for p in points]
        r0, r1 = min(rows), max(rows) + 1
        c0, c1 = min(cols), max(cols) + 1
        bh, bw = r1 - r0, c1 - c0
        is_solid = n_unknown == bh * bw

        solved = None
        if (
            is_solid
            and bh <= self._SEPARABLE_LIMIT
            and bw <= self._SEPARABLE_LIMIT
        ):
            # 可分离特征直接解（含贴边 Neumann 的四种边界组合）
            row_kind = _axis_kind(r0 == 0, r1 == h)
            col_kind = _axis_kind(c0 == 0, c1 == w)
            local_rhs = [
                [rhs[index[r0 + i][c0 + j]] for j in range(bw)]
                for i in range(bh)
            ]
            local_sol = _solve_rectangle_separable(
                local_rhs, row_kind, col_kind, bh, bw
            )
            solved = [0.0] * n_unknown
            for i in range(bh):
                for j in range(bw):
                    solved[index[r0 + i][c0 + j]] = local_sol[i][j]
        elif n_unknown <= self._DENSE_LIMIT:
            matrix = [[0.0] * n_unknown for _ in range(n_unknown)]
            for k in range(n_unknown):
                matrix[k][k] = float(deg[k])
                for q in neigh[k]:
                    matrix[k][q] = -1.0
            solved = _gaussian_solve(matrix, rhs)
        else:
            # 大不规则 / 超大矩形：源值热启动 CG
            guess = [src_f[r][c] for (r, c) in points]
            solved = _solve_cg(neigh, deg, rhs, guess, self.iters)

        out = [row[:] for row in dst_f]
        for k, (r, c) in enumerate(points):
            out[r][c] = float(solved[k])
        return out
