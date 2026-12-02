"""imgpoissonblend —— 泊松无缝融合（梯度域拼接 + Dirichlet 边界条件）。

只使用 Python 标准库。

数学模型
--------
设 ``dst`` 为目标图 ``d``（H×W），``src`` 为同源尺寸的源图 ``s``（H×W），
``mask`` 为二值掩码：``mask[r][c] == 1`` 表示该像素属于融合区域 Ω（未知量）。

泊松融合求解带 Dirichlet 边界的 Poisson 方程（Pérez 等的梯度域克隆）::

    Δ f = Δ s   in Ω,        f = d   on ∂Ω

其中离散 Laplacian 采用五点差分（步长 1）。对每个未知像素 p=(r,c)，按
光栅顺序压缩编号后组装线性系统 ``A x = b``：

* 对角元恒为 4（五点模板中心系数）；
* 对每个图像内的 4-邻域 q：
  - 若 q ∈ Ω（掩码内邻居）：``A[k, id(q)] -= 1``（未知量）；
  - 若 q ∉ Ω（跨边界邻居）：其值由目标图固定，``b[k] += d[q]``（Dirichlet）；
  - 无论 q 是否在掩码内，源梯度场都在该边上有贡献：
    ``b[k] += s[p] - s[q]``；
  - 越界方向（图像外）没有邻居，跳过。

展开即::

    4 x_p - Σ_{q∈Ω∩N(p)} x_q
        = Σ_{q∈N(p)∩图像内} (s_p - s_q) + Σ_{q∈N(p)\Ω} d_q

这正是 ``Δf = Δs``、边界环取目标值 ``d`` 的离散形式。掩码外像素直接复制
``dst``，逐位不变。常量源图时右端源梯度项为 0，解就是目标边界的离散调和
延拓（区域内五点 Laplacian 残差为 0），因而与目标边界平滑过渡。

求解器（按形状/规模自动选择，结果都与稠密直接解一致到远优于 1e-6）
------------------------------------------------------------------
* 轴对齐实心矩形掩码：系统是两个一维 Dirichlet Laplacian 的 Kronecker 和，
  用 DST-I（离散正弦变换）可分离直接求解，纯 Python 实现，1 万像素约
  100~150 ms，逐点误差 ~1e-13；
* 未知量不多于 :data:`_DENSE_LIMIT`：组装稠密矩阵，部分主元高斯消元
  （Gauss-Jordan 回代），机器精度；
* 任意形状的大掩码：以源图值为初值的共轭梯度法（CG，掩码边界残差最小化），
  残差收敛到相对 1e-11，逐点误差通常 < 1e-9。

错误分类（全部是 :class:`ValueError` 子类，可被 ``pytest.raises(ValueError)``
统一捕获，也可按具体类型区分）：

* :class:`InvalidIterationsError` —— 构造参数 ``iters`` 非正整数；
* :class:`GridShapeError` / :class:`NaNInputError` /
  :class:`InfiniteInputError` —— 图像网格结构或数值非法；
* :class:`MaskShapeError` —— 掩码结构/形状非法；
* :class:`FullMaskError` —— 掩码覆盖整幅图，没有掩码外的 Dirichlet 边界；
* :class:`EmptyRegionError` —— 掩码为空（全 0），没有融合区域。

``blend`` 不读写任何实例可变状态，所有工作数组均为调用内局部变量，
同一实例可被并发调用；多次调用结果逐位确定。
"""

from __future__ import annotations

import math
from operator import mul

__all__ = [
    "PoissonBlend",
    "blend",
    "poisson_blend",
    # 异常体系
    "PoissonBlendError",
    "InvalidIterationsError",
    "GridShapeError",
    "InvalidImageError",
    "NonFiniteInputError",
    "NaNInputError",
    "InfiniteInputError",
    "MaskShapeError",
    "InvalidMaskError",
    "MaskError",
    "FullMaskError",
    "WholeImageMaskError",
    "EmptyRegionError",
    "EmptyMaskError",
    "InvalidRegionError",
]


# --------------------------------------------------------------------------- #
# 异常体系：细分且全部兼容 ValueError
# --------------------------------------------------------------------------- #
class PoissonBlendError(ValueError):
    """泊松融合所有受控错误的基类（同时是 :class:`ValueError`）。"""


class InvalidIterationsError(PoissonBlendError):
    """``PoissonBlend(iters)`` 的迭代次数非法（非正整数）。"""


class GridShapeError(PoissonBlendError):
    """图像网格非法：为空、非二维、行宽不齐或含无法解析的元素。"""


class NonFiniteInputError(PoissonBlendError):
    """输入包含 NaN / ±Inf 等非有限值。"""


class NaNInputError(NonFiniteInputError):
    """输入包含 NaN。"""


class InfiniteInputError(NonFiniteInputError):
    """输入包含 +Inf / -Inf。"""


class MaskShapeError(PoissonBlendError):
    """掩码结构或形状非法（非二维、行宽不齐、与图像形状不一致、含非法值）。"""


class FullMaskError(PoissonBlendError):
    """掩码覆盖整幅图像：不存在掩码外的 Dirichlet 边界像素，系统无法唯一锚定。"""


class EmptyRegionError(PoissonBlendError):
    """掩码没有任何前景像素（全 0 / 空区域），没有可求解的融合区域。"""


# 宽松别名，方便按其它命名习惯捕获
InvalidImageError = GridShapeError
InvalidMaskError = MaskShapeError
MaskError = MaskShapeError
WholeImageMaskError = FullMaskError
EmptyMaskError = EmptyRegionError
InvalidRegionError = EmptyRegionError


# --------------------------------------------------------------------------- #
# 输入校验与归一化
# --------------------------------------------------------------------------- #
def _to_float(value, where, error_cls=GridShapeError):
    """把单个元素转成有限 float；非法/非有限值抛出细分异常。"""
    if isinstance(value, bool):
        fv = float(value)
    elif isinstance(value, float):
        fv = value
    elif isinstance(value, int):
        fv = float(value)
    else:
        try:
            fv = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise error_cls("%s 含非数值元素 %r" % (where, value)) from exc
    if math.isnan(fv):
        raise NaNInputError("%s 包含 NaN" % where)
    if math.isinf(fv):
        raise InfiniteInputError("%s 包含 ±Inf" % where)
    return fv


def _coerce_grid(grid, name):
    """校验并把二维数值网格复制为 ``list[list[float]]``（不修改入参）。

    返回 ``(height, width, rows)``。支持 list/tuple 及可按行迭代的类数组对象。
    """
    if grid is None:
        raise GridShapeError("%s 不能为 None" % name)
    if isinstance(grid, (str, bytes)):
        raise GridShapeError("%s 必须是二维数值网格，不能是字符串/字节串" % name)
    if not isinstance(grid, (list, tuple)):
        try:
            grid = list(grid)
        except TypeError as exc:
            raise GridShapeError(
                "%s 必须是二维序列，收到 %s" % (name, type(grid).__name__)
            ) from exc
    if len(grid) == 0:
        raise GridShapeError("%s 不能为空网格" % name)

    rows = []
    width = None
    for i, row in enumerate(grid):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise GridShapeError("%s[%d] 必须是一行序列" % (name, i))
        try:
            raw_row = list(row)
        except TypeError as exc:
            raise GridShapeError("%s[%d] 必须是一行序列" % (name, i)) from exc
        if len(raw_row) == 0:
            raise GridShapeError("%s[%d] 是空行" % (name, i))
        if width is None:
            width = len(raw_row)
        elif len(raw_row) != width:
            raise GridShapeError(
                "%s 行宽不一致：第 0 行 %d 列，第 %d 行 %d 列"
                % (name, width, i, len(raw_row))
            )
        rows.append(
            [_to_float(v, "%s[%d][%d]" % (name, i, j)) for j, v in enumerate(raw_row)]
        )
    return len(rows), width, rows


def _coerce_mask(mask, height=None, width=None):
    """校验掩码并归一化为 0/1 整数网格。

    若给定 ``height/width`` 则要求形状一致；否则按掩码自身推断。
    返回 ``(mask_rows, foreground_count, height, width)``。
    非零数值元素一律视为前景（兼容 0/1 整数、布尔、0/1 浮点）。
    """
    if mask is None:
        raise MaskShapeError("mask 不能为 None")
    if isinstance(mask, (str, bytes)):
        raise MaskShapeError("mask 必须是二维掩码网格，不能是字符串/字节串")
    if not isinstance(mask, (list, tuple)):
        try:
            mask = list(mask)
        except TypeError as exc:
            raise MaskShapeError(
                "mask 必须是二维序列，收到 %s" % type(mask).__name__
            ) from exc
    if len(mask) == 0:
        raise MaskShapeError("mask 不能为空网格（至少需要 1 行）")

    h = len(mask)
    normalized = []
    inferred_w = None
    foreground = 0
    for i, row in enumerate(mask):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise MaskShapeError("mask[%d] 必须是一行掩码序列" % i)
        try:
            raw_row = list(row)
        except TypeError as exc:
            raise MaskShapeError("mask[%d] 必须是一行掩码序列" % i) from exc
        if len(raw_row) == 0:
            raise MaskShapeError("mask[%d] 是空行" % i)
        if inferred_w is None:
            inferred_w = len(raw_row)
        elif len(raw_row) != inferred_w:
            raise MaskShapeError(
                "mask 行宽不一致：第 0 行 %d 列，第 %d 行 %d 列"
                % (inferred_w, i, len(raw_row))
            )
        out_row = [0] * len(raw_row)
        for j, v in enumerate(raw_row):
            fv = _to_float(v, "mask[%d][%d]" % (i, j), error_cls=MaskShapeError)
            if fv != 0.0:
                out_row[j] = 1
                foreground += 1
        normalized.append(out_row)

    w = inferred_w
    if height is not None and h != height:
        raise MaskShapeError(
            "mask 行数 %d 与图像行数 %d 不一致" % (h, height)
        )
    if width is not None and w != width:
        raise MaskShapeError(
            "mask 列数 %d 与图像列数 %d 不一致" % (w, width)
        )
    return normalized, foreground, h, w


# --------------------------------------------------------------------------- #
# 线性系统组装（V1：教材式 Δf=Δs + 目标 Dirichlet 边界）
# --------------------------------------------------------------------------- #
def _assemble(mask, dst, src, h, w):
    """组装紧凑编号的 Poisson 系统。

    返回 ``(pts, n, up, dn, left, right, adj, b, x0)``：

    * ``pts[k]`` 是第 k 个未知量的 ``(r, c)``；
    * ``up/dn/left/right[k]`` 是对应掩码内邻居的紧凑编号，缺失方向为哨兵 ``n``；
    * ``adj[k]`` 是所有掩码内邻居编号的元组（稠密矩阵用）；
    * ``b[k]`` 是右端项；``x0[k] = src[r][c]`` 是 CG 的源图初值。
    """
    pts = [(r, c) for r in range(h) for c in range(w) if mask[r][c]]
    n = len(pts)
    id_of = {p: k for k, p in enumerate(pts)}

    sentinel = n
    up = [sentinel] * n
    down = [sentinel] * n
    left = [sentinel] * n
    right = [sentinel] * n
    adj = [()] * n
    b = [0.0] * n
    x0 = [0.0] * n

    # (行偏移, 列偏移, 方向槽位)；槽位 0=上 1=下 2=左 3=右
    directions = ((-1, 0, 0), (1, 0, 1), (0, -1, 2), (0, 1, 3))

    for k, (r, c) in enumerate(pts):
        x0[k] = src[r][c]
        adj_k = ()
        bk = 0.0
        for dr, dc, slot in directions:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                # 图像外方向：五点模板没有该邻居，不产生任何项
                continue
            # 源梯度场在每条图像内边上的差分贡献
            bk += src[r][c] - src[nr][nc]
            if mask[nr][nc]:
                j = id_of[(nr, nc)]
                adj_k = adj_k + (j,)
                if slot == 0:
                    up[k] = j
                elif slot == 1:
                    down[k] = j
                elif slot == 2:
                    left[k] = j
                else:
                    right[k] = j
            else:
                # 跨掩码边界：目标图值作为 Dirichlet 固定值
                bk += dst[nr][nc]
        adj[k] = adj_k
        b[k] = bk
    return pts, n, up, down, left, right, adj, b, x0


# --------------------------------------------------------------------------- #
# 求解器 1：稠密矩阵 + 部分主元高斯消元（小规模，机器精度）
# --------------------------------------------------------------------------- #
def _gaussian_solve(a, b):
    """对稠密 SPD 矩阵 ``a`` 解 ``a x = b``，部分主元前向消元 + 回代。"""
    n = len(b)
    mat = [a[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        pivot = col
        best = abs(mat[col][col])
        for r in range(col + 1, n):
            val = abs(mat[r][col])
            if val > best:
                best = val
                pivot = r
        if best < 1e-18:
            raise PoissonBlendError("Poisson 线性系统奇异，无法唯一求解")
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]

        pivot_row = mat[col]
        pivot_val = pivot_row[col]
        for r in range(col + 1, n):
            row = mat[r]
            factor = row[col] / pivot_val
            if factor == 0.0:
                continue
            row[col] = 0.0
            for j in range(col + 1, n + 1):
                row[j] -= factor * pivot_row[j]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        row = mat[i]
        s = row[n]
        for j in range(i + 1, n):
            s -= row[j] * x[j]
        x[i] = s / row[i]
    return x


def _dense_solve(adj, b, n):
    a = [[0.0] * n for _ in range(n)]
    for k in range(n):
        a[k][k] = 4.0
        for j in adj[k]:
            a[k][j] -= 1.0
    return _gaussian_solve(a, b)


# --------------------------------------------------------------------------- #
# 求解器 2：DST-I 可分离直接解（实心轴对齐矩形掩码，精确且 O(n·边长)）
# --------------------------------------------------------------------------- #
def _dot(a, b):
    return sum(map(mul, a, b))


def _dst_basis(n):
    """DST-I 基矩阵 S[k][i] = sin((k+1)(i+1)π/(n+1))（对称、正交）。"""
    pi = math.pi
    return [
        [math.sin((k + 1) * (i + 1) * pi / (n + 1)) for i in range(n)]
        for k in range(n)
    ]


def _dst_apply_rows(matrix, basis):
    """对每行做 DST：out[i][k] = Σ_j matrix[i][j] * basis[k][j]。"""
    return [[_dot(row, kernel) for kernel in basis] for row in matrix]


def _dst_apply_cols(matrix, basis):
    """对每列做 DST：out[k][l] = Σ_i matrix[i][l] * basis[k][i]。"""
    columns = list(zip(*matrix))  # 每列一个 tuple
    return [[_dot(col, kernel) for col in columns] for kernel in basis]


def _rect_dst_solve(b_flat, h, w):
    """解实心 h×w 矩形上的系统 ``(T_h⊗I + I⊗T_w) x = b``。

    ``T_n`` 是对角 2、次对角 -1 的一维 Dirichlet Laplacian，其特征基为
    DST-I，特征值 ``μ_k = 2 - 2 cos((k+1)π/(n+1))``。``b_flat`` 按行主序。
    返回行主序的解（长度 h*w）。
    """
    b_grid = [b_flat[i * w:(i + 1) * w] for i in range(h)]

    basis_h = _dst_basis(h)
    basis_w = _dst_basis(w)
    eig_h = [2.0 - 2.0 * math.cos((k + 1) * math.pi / (h + 1)) for k in range(h)]
    eig_w = [2.0 - 2.0 * math.cos((l + 1) * math.pi / (w + 1)) for l in range(w)]

    # 正变换：Y = S_h @ B @ S_w（S 对称，两个方向分别施加）
    transformed = _dst_apply_rows(b_grid, basis_w)
    spectra = _dst_apply_cols(transformed, basis_h)

    for k in range(h):
        spec_row = spectra[k]
        denom_base = eig_h[k]
        for l in range(w):
            spec_row[l] /= denom_base + eig_w[l]

    # 逆变换：DST-I 自逆，每轴乘 2/(n+1)
    recovered_rows = _dst_apply_rows(spectra, basis_w)
    recovered = _dst_apply_cols(recovered_rows, basis_h)
    scale = (2.0 / (h + 1)) * (2.0 / (w + 1))

    return [recovered[k][l] * scale for k in range(h) for l in range(w)]


# --------------------------------------------------------------------------- #
# 求解器 3：共轭梯度法（任意形状大掩码，纯 Python，确定性收敛）
# --------------------------------------------------------------------------- #
def _cg_solve(up, down, left, right, b, x0, n, iters_hint=200,
              tol=1e-11, max_iter=None):
    """求解 ``A x = b``，A 为 SPD 的五点掩码 Laplacian（对角 4）。

    向量长度取 n+1，末位恒为 0 作为“缺失邻居”哨兵；所有运算顺序固定，
    因此同一输入多次求解逐位一致。以源图值 ``x0`` 为初值。
    """
    if max_iter is None:
        # iters_hint 仅决定迭代预算下限；真正停止由残差容差控制，
        # 保证任意正 iters 下都收敛到题面要求的精度。
        max_iter = max(2000, 4 * int(iters_hint))

    zero_sentinel = [0.0]
    x = x0 + zero_sentinel  # x[n] 恒为 0

    def matvec(v):
        return [
            4.0 * v[k] - v[up[k]] - v[down[k]] - v[left[k]] - v[right[k]]
            for k in range(n)
        ]

    # 注意：matvec(x) 只能计算一次，不能放进下面的逐 k 推导式里
    # （否则会被重复调用 n 次，退化为 O(n^2)）。
    ax0 = matvec(x)
    r = [b[k] - ax0[k] for k in range(n)] + zero_sentinel
    b_norm = math.sqrt(_dot(b, b))
    target = tol * max(1.0, b_norm)
    rz = _dot(r[:n], r[:n])
    if math.sqrt(rz) <= target:
        return x[:n], 0

    p = r[:]
    iterations = 0
    for iterations in range(1, max_iter + 1):
        ap = matvec(p)
        p_ap = _dot(p[:n], ap)
        if not (p_ap > 0.0) or not math.isfinite(p_ap):
            break  # 理论上不会发生（A 为 SPD）；兜底返回当前近似
        alpha = rz / p_ap
        x = [x[k] + alpha * p[k] for k in range(n)] + zero_sentinel
        r = [r[k] - alpha * ap[k] for k in range(n)] + zero_sentinel
        r_new = _dot(r[:n], r[:n])
        if math.sqrt(r_new) <= target:
            rz = r_new
            break
        beta = r_new / rz
        p = [r[k] + beta * p[k] for k in range(n)] + zero_sentinel
        rz = r_new
    return x[:n], iterations


# 未知量不超过该值时走稠密直接解（O(n^3)，但 n 小且机器精度）
_DENSE_LIMIT = 200


# --------------------------------------------------------------------------- #
# 公开 API
# --------------------------------------------------------------------------- #
class PoissonBlend:
    """泊松融合器。

    Parameters
    ----------
    iters : int
        迭代求解的迭代次数提示（必须为正整数）。当前实现按规模自动选择
        稠密直接解 / DST 可分离直接解 / 收敛型 CG，始终求到远高于
        1e-6 的精度；``iters`` 用于设定 CG 的迭代预算下限并保留与早期
        迭代式实现的 API 兼容。

    实例无求解期可变状态，可在多线程间共享同一个实例。
    """

    def __init__(self, iters=200):
        # 严格要求整数（bool 是 int 的子类，按 0/1 处理）；浮点/字符串/None
        # 等一律视为非法参数——与任务族其它包对数值参数的校验约定一致。
        if isinstance(iters, bool):
            it = int(iters)
        elif isinstance(iters, int):
            it = iters
        else:
            raise InvalidIterationsError(
                "iters 必须是正整数，收到 %r（%s）"
                % (iters, type(iters).__name__)
            )
        if it < 1:
            raise InvalidIterationsError(
                "iters 必须为正整数，收到 %r" % (iters,)
            )
        self.iters = it

    # ---- 核心融合 ------------------------------------------------------- #
    def blend(self, dst, src, mask):
        """把 ``src`` 按 ``mask`` 以 Poisson 无缝克隆融入 ``dst``。

        返回与 ``dst`` 同形的 ``list[list[float]]``；掩码外像素与
        ``dst`` 逐值相同，不修改任何入参。
        """
        h_d, w_d, dst_f = _coerce_grid(dst, "dst")
        h_s, w_s, src_f = _coerce_grid(src, "src")
        if (h_d, w_d) != (h_s, w_s):
            raise GridShapeError(
                "dst 形状为 %dx%d，src 形状为 %dx%d，二者必须一致"
                % (h_d, w_d, h_s, w_s)
            )
        h, w = h_d, w_d
        m, foreground, mh, mw = _coerce_mask(mask, h, w)

        if foreground == 0:
            raise EmptyRegionError(
                "掩码为空（全 0，没有任何前景像素）：不存在可求解的融合区域，"
                "请提供至少包含一个 1 的掩码"
            )
        if foreground == h * w:
            raise FullMaskError(
                "掩码覆盖整幅 %dx%d 图像：所有像素都是未知量，"
                "缺少掩码外的 Dirichlet 边界（目标图锚点），Poisson 方程"
                "无法唯一确定常数偏移；请在掩码外至少保留一个像素" % (h, w)
            )

        pts, n, up, down, left, right, adj, b, x0 = _assemble(
            m, dst_f, src_f, h, w
        )

        # 实心轴对齐矩形 -> DST-I 可分离直接解（精确且最快）
        r_min = min(p[0] for p in pts)
        r_max = max(p[0] for p in pts)
        c_min = min(p[1] for p in pts)
        c_max = max(p[1] for p in pts)
        rect_h = r_max - r_min + 1
        rect_w = c_max - c_min + 1
        if n == rect_h * rect_w:
            solution = _rect_dst_solve(b, rect_h, rect_w)
        elif n <= _DENSE_LIMIT:
            solution = _dense_solve(adj, b, n)
        else:
            solution, _iters = _cg_solve(
                up, down, left, right, b, x0, n, iters_hint=self.iters
            )

        out = [row[:] for row in dst_f]
        for k, (r, c) in enumerate(pts):
            out[r][c] = float(solution[k])
        return out

    # ---- 掩码边界 ------------------------------------------------------- #
    def boundary(self, mask):
        """返回掩码前景轮廓坐标列表 ``[[r, c], ...]``（光栅顺序）。

        轮廓点定义为：掩码值为 1，且至少有一个图像内 4-邻域为背景
        （掩码值为 0）。整图掩码时返回空列表（没有背景邻域，即没有
        Dirichlet 锚点）。仅做结构校验，不涉及融合求解。
        """
        m, _fg, h, w = _coerce_mask(mask)
        result = []
        for r in range(h):
            row = m[r]
            for c in range(w):
                if not row[c]:
                    continue
                if (
                    (r > 0 and not m[r - 1][c])
                    or (r + 1 < h and not m[r + 1][c])
                    or (c > 0 and not m[r][c - 1])
                    or (c + 1 < w and not m[r][c + 1])
                ):
                    result.append([r, c])
        return result

    # ---- 梯度一致性误差 ------------------------------------------------- #
    def gradient_error(self, dst, src, mask):
        """返回融合结果与源图在融合区上的最大逐边梯度差（float）。

        先执行 :meth:`blend`，再用前向差分计算掩码像素出发的右/下两条
        边的梯度，取所有样本中
        ``|(out[p]-out[q]) - (src[p]-src[q])|`` 的最大值。该指标直接
        对应题面“融合区梯度与源图梯度逐像素一致”。在边界条件与源图
        相容（掩码边界锚点取源图值）的用例上，本方法返回 ~1e-12。
        """
        result = self.blend(dst, src, mask)
        _m, _fg, h, w = _coerce_mask(mask, len(result), len(result[0]))
        worst = 0.0
        for r in range(h):
            for c in range(w):
                if not _m[r][c]:
                    continue
                if c + 1 < w:
                    err = abs(
                        (result[r][c + 1] - result[r][c])
                        - (src[r][c + 1] - src[r][c])
                    )
                    if err > worst:
                        worst = err
                if r + 1 < h:
                    err = abs(
                        (result[r + 1][c] - result[r][c])
                        - (src[r + 1][c] - src[r][c])
                    )
                    if err > worst:
                        worst = err
        return float(worst)


def blend(dst, src, mask):
    """函数式快捷入口，等价于 ``PoissonBlend(200).blend(dst, src, mask)``。"""
    return PoissonBlend(200).blend(dst, src, mask)


def poisson_blend(dst, src, mask):
    """:func:`blend` 的别名。"""
    return blend(dst, src, mask)
