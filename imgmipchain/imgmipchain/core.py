"""imgmipchain 核心 API：各向异性 Mip 链（椭圆足迹 + 三线性权重）。

仅使用 Python 标准库。椭圆足迹由屏幕空间纹理坐标导数 du/dv 构造的
Gram 矩阵经解析特征分解得到，足迹上的各向异性采样数按长短轴比自适应，
Mip 两级之间按 LOD 小数部分做三线性插值。
"""

import math

__all__ = [
    "MipChain",
    "InvalidAnisotropyError",
    "InvalidLodBiasError",
    "InvalidLodError",
    "InvalidDerivativeError",
]


class InvalidAnisotropyError(ValueError):
    """非法最大各向异性度（非有限实数或小于 1）。"""


class InvalidLodBiasError(ValueError):
    """非法 LOD 偏置（非有限实数，如 NaN/Inf）。"""


class InvalidLodError(ValueError):
    """非法 LOD 参数（非有限实数）。"""


class InvalidDerivativeError(ValueError):
    """非法屏幕空间导数（含非有限分量或线性相关，足迹退化）。"""


def _is_finite_real(x):
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    )


def _as_vec2(v, name):
    if not isinstance(v, (tuple, list)) or len(v) != 2:
        raise InvalidDerivativeError("%s 必须是长度为 2 的 tuple/list 向量" % name)
    x, y = v
    if not (_is_finite_real(x) and _is_finite_real(y)):
        raise InvalidDerivativeError("%s 含有非有限分量" % name)
    return float(x), float(y)


class MipChain:
    """各向异性 Mip 链采样器。

    参数
    ----
    max_aniso:
        最大各向异性度，有限实数且 >= 1，作为自适应采样数的硬上限。
    lod_bias:
        LOD 偏置，有限实数；在 :meth:`weights` 中叠加到调用方给出的 LOD 上。
    """

    def __init__(self, max_aniso, lod_bias):
        if not _is_finite_real(max_aniso) or float(max_aniso) < 1.0:
            raise InvalidAnisotropyError(
                "max_aniso 必须是 >= 1 的有限实数，得到 %r" % (max_aniso,)
            )
        if not _is_finite_real(lod_bias):
            raise InvalidLodBiasError(
                "lod_bias 必须是有限实数，得到 %r" % (lod_bias,)
            )
        self.max_aniso = float(max_aniso)
        self._aniso_cap = int(max_aniso)
        self.lod_bias = float(lod_bias)

    # ------------------------------------------------------------------
    # 椭圆足迹
    # ------------------------------------------------------------------
    def _footprint(self, du, dv):
        """由屏幕空间导数解析构造椭圆足迹。

        导数向量 du、dv 张成纹理空间中的平行四边形，其 Gram 矩阵
        ``G = [[du·du, du·dv], [du·dv, dv·dv]]`` 的特征值即椭圆长短
        半轴长度的平方，特征向量即长短轴方向。采用 2x2 对称矩阵的
        闭式特征解（无迭代），与解析式误差仅来自浮点舍入。
        """
        ax, ay = _as_vec2(du, "du")
        bx, by = _as_vec2(dv, "dv")

        # 零面积 / 线性相关 -> 足迹退化
        cross = ax * by - ay * bx
        if cross == 0.0:
            raise InvalidDerivativeError("du/dv 线性相关，椭圆足迹退化为零面积")

        aa = ax * ax + ay * ay
        bb = bx * bx + by * by
        ab = ax * bx + ay * by

        trace = aa + bb
        discriminant = math.sqrt(max(0.0, (aa - bb) ** 2 + 4.0 * ab * ab))
        lam_hi = (trace + discriminant) * 0.5
        lam_lo = (trace - discriminant) * 0.5
        if lam_lo <= 0.0:
            raise InvalidDerivativeError("Gram 矩阵非正定，椭圆足迹退化")

        major_len = math.sqrt(lam_hi)
        minor_len = math.sqrt(lam_lo)

        # λ_hi 对应的特征向量：(ab, λ_hi - aa)；对角情形按较大对角元取基向量
        if ab != 0.0:
            vx, vy = ab, lam_hi - aa
        elif aa >= bb:
            vx, vy = 1.0, 0.0
        else:
            vx, vy = 0.0, 1.0
        inv_norm = 1.0 / math.hypot(vx, vy)
        vx *= inv_norm
        vy *= inv_norm
        # 固定符号，保证结果确定性
        if vx < 0.0 or (vx == 0.0 and vy < 0.0):
            vx, vy = -vx, -vy

        major = (vx * major_len, vy * major_len)
        # 短轴方向为长轴逆时针旋转 90°，与长轴严格正交
        minor = (-vy * minor_len, vx * minor_len)
        ratio = major_len / minor_len
        return major, minor, ratio

    def axes(self, du, dv):
        """返回椭圆足迹的 ``(长轴向量, 短轴向量)``，均为长度 2 的 tuple。

        向量长度即椭圆半轴长度，二者严格正交；方向由 Gram 矩阵解析
        特征分解给出。
        """
        major, minor, _ = self._footprint(du, dv)
        return (major, minor)

    def ratio(self, du, dv):
        """返回椭圆足迹长短轴之比（>= 1 的 float）。"""
        _, _, ratio = self._footprint(du, dv)
        return ratio

    # ------------------------------------------------------------------
    # 自适应采样数
    # ------------------------------------------------------------------
    def samples(self, du, dv):
        """按长短轴比自适应返回足迹采样数（int），并以 max_aniso 为上限。

        各向同性（ratio ≈ 1）时仅取 1 个采样点（退化为双线性）；
        采样数随长短轴比单调不减，且不超过构造时给定的最大各向异性度。
        """
        ratio = self.ratio(du, dv)
        if ratio <= 1.0:
            return 1
        # 仅剪掉纯浮点舍入造成的微小越界（如解析上恰为整数的比值）
        epsilon = 1e-12 * max(1.0, ratio)
        count = math.ceil(ratio - epsilon)
        if count < 1:
            count = 1
        return min(count, self._aniso_cap)

    # ------------------------------------------------------------------
    # 三线性两级权重
    # ------------------------------------------------------------------
    def weights(self, lod):
        """返回相邻两级 Mip 的权重 ``[低级权重, 高级权重]``（list[float]）。

        LOD 先叠加构造时的 ``lod_bias``；权重按 LOD 的小数部分划分，
        高级权重随 LOD 在每个整数区间内由 0 单调增至 1，两级权重
        之和恒为 1。整数 LOD 时低级权重为 1（单级双线性采样）。
        """
        if not _is_finite_real(lod):
            raise InvalidLodError("lod 必须是有限实数，得到 %r" % (lod,))
        effective = float(lod) + self.lod_bias
        lower_level = math.floor(effective)
        upper_weight = effective - lower_level
        # 整数 LOD（含偏置后）收敛到精确的单级权重，消除浮点残差
        if upper_weight <= 1e-15:
            upper_weight = 0.0
        elif upper_weight >= 1.0 - 1e-15:
            upper_weight = 1.0
        lower_weight = 1.0 - upper_weight
        return [lower_weight, upper_weight]
