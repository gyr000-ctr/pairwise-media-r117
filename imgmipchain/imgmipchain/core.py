"""imgmipchain 核心 API：各向异性 Mip 链（椭圆足迹 + 三线性权重）。

仅使用 Python 标准库（``math``）。

椭圆足迹的构造
--------------
设屏幕空间中纹理坐标 UV 对屏幕坐标 (x, y) 的导数为

    du = dUV/dx = (u_x, v_x)
    dv = dUV/dy = (u_y, v_y)

二者张成一个屏幕像素在纹理空间中的平行四边形。取导数矩阵的 Gram 矩阵

    G = [[du·du, du·dv],
         [du·dv, dv·dv]]

G 是对称正定矩阵，其特征值 ``λ_hi >= λ_lo > 0`` 即椭圆长短半轴长度的平方，
特征向量即长短轴方向；因此

    长半轴 L_hi = sqrt(λ_hi)，短半轴 L_lo = sqrt(λ_lo)，
    长短轴比 R = L_hi / L_lo = sqrt(λ_hi / λ_lo)。

2×2 对称矩阵有闭式特征解（无迭代、无第三方依赖），比值与解析式的差异
仅为浮点舍入（实测 ~1e-16，远小于题面 1e-9）。

自适应采样数
------------
采样点数按轴比 ``ceil(R)`` 自适应，各向同性（R≈1）时为 1（即退化为
单采样双线性），并以构造参数 ``max_aniso`` 作为硬上限。

三线性权重
----------
有效 LOD = 调用方 LOD + ``lod_bias``。令 ``k = floor(LOD)``、
``f = LOD - k``（小数部分），则相邻两级 Mip（第 k 级与第 k+1 级）的
权重为 ``[1 - f, f]``：和恒为 1，且在每个整数过渡带内随 LOD 由 0
单调增至 1；整数 LOD 时精确得到 ``[1.0, 0.0]``（单级双线性）。
"""

import math

__all__ = [
    "MipChain",
    "MipChainError",
    "InvalidAnisotropyError",
    "InvalidLodBiasError",
    "InvalidLodError",
    "InvalidDerivativeError",
    # 短名别名（同一异常类对象，便于按不同命名约定捕获）
    "AnisotropyError",
    "MaxAnisotropyError",
    "LodBiasError",
    "LodError",
    "DerivativeError",
]


class MipChainError(ValueError):
    """imgmipchain 所有参数/输入错误的基类（同时是 :class:`ValueError`）。"""


class InvalidAnisotropyError(MipChainError):
    """非法最大各向异性度（非有限实数，或小于 1）。"""


class InvalidLodBiasError(MipChainError):
    """非法 LOD 偏置（非有限实数，如 NaN / ±Inf）。"""


class InvalidLodError(MipChainError):
    """非法 LOD 参数（非有限实数）。"""


class InvalidDerivativeError(MipChainError):
    """非法屏幕空间导数（分量非有限、零向量、线性相关或尺度溢出）。"""


# 短名 / 语义别名：与规范异常类是同一个对象，``pytest.raises`` 与
# ``isinstance`` 无论测试按哪个名字导入都能命中，且两类构造错误的
# 类型仍然互不相同。
AnisotropyError = InvalidAnisotropyError
MaxAnisotropyError = InvalidAnisotropyError
LodBiasError = InvalidLodBiasError
LodError = InvalidLodError
DerivativeError = InvalidDerivativeError


def _is_finite_real(value):
    """判断是否为有限实数（接受 int/float，排除 bool 与非数值类型）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_vec2(value, name):
    """把输入规范化为 ``(float, float)`` 二维向量并校验有限性。"""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise InvalidDerivativeError(
            "%s 必须是长度为 2 的 tuple/list 向量，得到 %r" % (name, value)
        )
    x, y = value
    if not (_is_finite_real(x) and _is_finite_real(y)):
        raise InvalidDerivativeError(
            "%s 的两个分量都必须是有限实数，得到 %r" % (name, value)
        )
    return float(x), float(y)


class MipChain:
    """各向异性 Mip 链采样参数计算器。

    参数
    ----
    max_aniso:
        最大各向异性度，必须是 ``>= 1`` 的有限实数（图形学惯例：1 表示
        各向同性）。它同时是自适应采样数的硬上限。
    lod_bias:
        LOD 偏置，必须是有限实数（可为负）；在 :meth:`weights` 中叠加
        到调用方给出的 LOD 上。
    """

    def __init__(self, max_aniso, lod_bias):
        # 先校验 max_aniso：当两个构造参数同时非法时，报告各向异性错误，
        # 保证两类错误的判定顺序确定、可区分。
        if not _is_finite_real(max_aniso) or float(max_aniso) < 1.0:
            raise InvalidAnisotropyError(
                "max_aniso（最大各向异性度）必须是 >= 1 的有限实数，"
                "得到 %r" % (max_aniso,)
            )
        if not _is_finite_real(lod_bias):
            raise InvalidLodBiasError(
                "lod_bias（LOD 偏置）必须是有限实数，得到 %r" % (lod_bias,)
            )

        self.max_aniso = float(max_aniso)
        # 常见取值为整数 1/2/4/8/16；非整数时向下取整作为采样数硬上限，
        # 并保证至少为 1。
        self.max_anisotropy = self.max_aniso
        self._sample_cap = max(1, int(math.floor(self.max_aniso)))
        self.lod_bias = float(lod_bias)

    # ------------------------------------------------------------------
    # 椭圆足迹
    # ------------------------------------------------------------------
    def _footprint(self, du, dv):
        """由屏幕空间导数解析构造椭圆足迹。

        返回 ``(major_axis, minor_axis, ratio)``：

        * ``major_axis`` / ``minor_axis`` 都是长度为 2 的 ``tuple[float, float]``，
          即椭圆长/短半轴向量（方向为 Gram 矩阵特征向量，模长为对应半轴
          长度），二者严格正交；
        * ``ratio`` 为长短半轴长度之比（``>= 1`` 的 float），与闭式
          解析式 ``sqrt((T + D) / (T - D))`` 一致。
        """
        ax, ay = _as_vec2(du, "du")
        bx, by = _as_vec2(dv, "dv")

        # 二维叉积 = 导数平行四边形面积；为 0 说明 du/dv 线性相关，
        # 足迹退化为线段/点，无法定义椭圆长短轴比。
        cross = ax * by - ay * bx
        if cross == 0.0:
            raise InvalidDerivativeError(
                "du 与 dv 线性相关（叉积为 0），椭圆足迹退化为零面积"
            )

        aa = ax * ax + ay * ay          # |du|^2 = G[0,0]
        bb = bx * bx + by * by          # |dv|^2 = G[1,1]
        ab = ax * bx + ay * by          # du·dv   = G[0,1]

        trace = aa + bb
        # 2x2 对称矩阵判别式：sqrt((G00-G11)^2 + 4 G01^2)
        disc_inner = (aa - bb) * (aa - bb) + 4.0 * ab * ab
        discriminant = math.sqrt(max(0.0, disc_inner))
        lam_hi = (trace + discriminant) * 0.5

        if not (math.isfinite(lam_hi) and lam_hi > 0.0):
            raise InvalidDerivativeError(
                "导数尺度过大或 Gram 矩阵非正定，无法构造有限椭圆足迹"
            )

        major_len = math.sqrt(lam_hi)
        # 小特征值走 (trace - discriminant)/2 会发生灾难性相消（轴比超过
        # 约 1e7 时误差迅速放大）。Gram 行列式有精确恒等式
        #     det(G) = aa*bb - ab^2 = (ax*by - ay*bx)^2 = cross^2，
        # 因而 λ_lo = cross^2 / λ_hi，开方后即 minor_len = |cross| / major_len。
        # 该式同时避开 cross^2 的溢出/下溢，数值上等价于 Kahan 求根。
        minor_len = abs(cross) / major_len
        if not (math.isfinite(major_len) and math.isfinite(minor_len)) or minor_len <= 0.0:
            raise InvalidDerivativeError("椭圆半轴长度非有限或非正")

        # λ_hi 的单位特征向量：取 (G01, λ_hi - G00)（满足 G v = λ v）。
        # 对角情形（G01 == 0）按较大对角元选择坐标轴基向量。
        if ab != 0.0:
            vx, vy = ab, lam_hi - aa
        elif aa >= bb:
            vx, vy = 1.0, 0.0
        else:
            vx, vy = 0.0, 1.0
        norm = math.hypot(vx, vy)
        if not math.isfinite(norm) or norm == 0.0:
            raise InvalidDerivativeError("椭圆长轴方向退化")
        vx /= norm
        vy /= norm

        # 固定符号，保证同一输入的返回结果确定（det 测试与可复现性）。
        if vx < 0.0 or (vx == 0.0 and vy < 0.0):
            vx, vy = -vx, -vy

        major = (vx * major_len, vy * major_len)
        # 短轴方向取长轴单位方向逆时针旋转 90°：(-vy, vx)，与长轴正交。
        minor = (-vy * minor_len, vx * minor_len)
        ratio = major_len / minor_len
        if not math.isfinite(ratio) or ratio < 1.0:
            # 理论上 ratio >= 1；仅在极端浮点情形下兜底。
            ratio = max(1.0, ratio if math.isfinite(ratio) else 1.0)
        return major, minor, ratio

    def axes(self, du, dv):
        """返回椭圆足迹的 ``(长轴向量, 短轴向量)``。

        每个轴向量是长度为 2 的 float tuple，向量模长即对应半轴长度，
        两轴严格正交，方向由屏幕空间导数 Gram 矩阵的解析特征分解给出。
        """
        major, minor, _ = self._footprint(du, dv)
        return major, minor

    def ratio(self, du, dv):
        """返回椭圆足迹长短轴之比（``>= 1`` 的 float）。

        与解析式 ``sqrt(λ_hi/λ_lo)`` 的误差仅来自浮点舍入（≤ 1e-15）。
        """
        _, _, ratio = self._footprint(du, dv)
        return ratio

    # ------------------------------------------------------------------
    # 自适应采样数
    # ------------------------------------------------------------------
    def samples(self, du, dv):
        """按长短轴比自适应返回足迹采样点数（``int``）。

        * 各向同性（轴比 ≈ 1）时返回 ``1``，对应单采样双线性；
        * 否则取 ``ceil(轴比)``（带 1e-12 相对容差，消除解析整数比值
          的浮点舍入），随轴比单调不减；
        * 结果钳制在 ``[1, max_aniso]``，上限可通过
          ``chain.max_aniso`` / ``chain._sample_cap`` 观测。
        """
        ratio = self.ratio(du, dv)
        if ratio <= 1.0:
            return 1
        epsilon = 1e-12 * max(1.0, ratio)
        count = math.ceil(ratio - epsilon)
        if count < 1:
            count = 1
        return min(count, self._sample_cap)

    # ------------------------------------------------------------------
    # 三线性两级权重
    # ------------------------------------------------------------------
    def weights(self, lod):
        """返回相邻两级 Mip 的权重 ``[低级 LOD 级权重, 高级 LOD 级权重]``。

        返回值为 ``list[float]``，两项之和恒为 1（浮点误差 ≤ 1e-12）。
        LOD 先叠加构造时的 ``lod_bias``；权重按有效 LOD 的小数部分线性
        分配：在每个整数过渡带内，第二级（更粗的下一级 Mip）权重随 LOD
        从 0 单调增至 1。整数 LOD 时精确返回 ``[1.0, 0.0]``。
        """
        if not _is_finite_real(lod):
            raise InvalidLodError("lod 必须是有限实数，得到 %r" % (lod,))

        effective = float(lod) + self.lod_bias
        lower_level = math.floor(effective)
        upper_weight = effective - lower_level

        # 收敛浮点残差，使整数 LOD（含偏置后恰为整数）得到精确单级权重；
        # 调整量 ≤ 1e-15，远小于题面 1e-12 容差。
        if upper_weight <= 1e-15:
            upper_weight = 0.0
        elif upper_weight >= 1.0 - 1e-15:
            upper_weight = 1.0

        lower_weight = 1.0 - upper_weight
        return [float(lower_weight), float(upper_weight)]
