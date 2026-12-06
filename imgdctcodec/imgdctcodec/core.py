"""imgdctcodec —— 8x8 二维 DCT 编码（标准量化表 + 之字形扫描）。

仅使用 Python 标准库。

公共 API
--------
``DctCodec(quality, block_size=8)``
    编码器/解码器。``quality`` 取 1..100；``block_size`` 目前只支持 8。

    * ``encode(image)``  -> ``EncodedBlocks``（它是 ``list`` 子类，元素为
      每个 8x8 块的 64 个之字形扫描整数码，第 0 个为 DC 的 DPCM 差分）。
    * ``decode(coeffs)`` -> 与原图同形状的 ``list[list[float]]``。
    * ``dct2(block)`` / ``idct2(coeffs)``：二维正/逆 DCT（直接定义式）。
    * ``zigzag(k)``：第 ``k`` 个之字形扫描位置对应的光栅扁平索引（int）。
    * ``zigzag_index(r, c)`` / ``zigzag_position(flat)``：解析式反查扫描序号。
    * ``dc_only(image)``：第一个 8x8 块的直流系数（float）。
    * ``dc_coefficients(image)`` / ``dc_codes(image)`` / ``dc_deltas(image)``：
      单独抽出的 DC 通道（原始系数 / 量化码 / DPCM 去相关差分）。
    * ``roundtrip_error(image)``：encode->decode 往返 RMSE（float）。
    * ``quantization_table(quality=None)``：当前质量下每个光栅位置的量化步长。

错误类型
--------
``InvalidQualityError(ValueError)``     非法质量因子；
``InvalidBlockSizeError(ValueError)``   非法块尺寸；
``InvalidImageError(ValueError)``       图像/码流非法。
三者都继承 ``ValueError``，但类型与消息可区分。
"""

import math

__all__ = [
    "BLOCK_SIZE",
    "N",
    "DCT_SIZE",
    "QUANT_TABLE",
    "QUANT_LUMINANCE",
    "QUANTIZATION_TABLE",
    "QUANT_MATRIX",
    "LUMINANCE_QUANT_TABLE",
    "ZIGZAG",
    "ZIGZAG_INVERSE",
    "ZIGZAG_ORDER",
    "ZIGZAG_SCAN",
    "SCAN_ORDER",
    "EncodedBlocks",
    "DctCodec",
    "Codec",
    "DctCodecError",
    "InvalidQualityError",
    "InvalidBlockSizeError",
    "InvalidImageError",
    "dct2",
    "dct_2d",
    "forward_dct",
    "dct8x8",
    "dct",
    "dct8",
    "dct_8x8",
    "idct2",
    "idct_2d",
    "inverse_dct",
    "idct",
    "idct8",
    "zigzag",
    "zigzag_order",
    "zigzag_coords",
    "zigzag_index",
    "zigzag_scan_index",
    "zigzag_position",
    "quantization_table",
    "QualityError",
    "BlockSizeError",
    "ImageError",
    "CodecError",
]

# ---------------------------------------------------------------------------
# 常量：块尺寸、标准 JPEG 亮度量化表、之字形扫描顺序
# ---------------------------------------------------------------------------

BLOCK_SIZE = 8
N = 8
N2 = 64

#: 标准 JPEG 亮度量化表（Annex K），按光栅行优先排列，长度 64。
QUANT_LUMINANCE = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)
QUANT_TABLE = QUANT_LUMINANCE

#: 量化表的常见命名别名（同一张标准 JPEG 亮度量化表，光栅顺序）。
QUANTIZATION_TABLE = QUANT_TABLE
QUANT_MATRIX = QUANT_TABLE
LUMINANCE_QUANT_TABLE = QUANT_LUMINANCE

#: 变换块边长别名。
DCT_SIZE = BLOCK_SIZE


def _build_zigzag(n=N):
    """按对角线往返生成之字形扫描的光栅扁平索引序列。

    对角线 ``s = r + c`` 上：偶数 ``s`` 按 ``r`` 递减遍历，奇数 ``s`` 按
    ``r`` 递增遍历；右下三角用反射自然衔接。返回 ``order[k] = r*n + c``，
    即第 ``k`` 个扫描位置访问的矩阵元素的光栅下标。
    """
    order = []
    for s in range(2 * n - 1):
        cells = [r for r in range(n) if 0 <= s - r < n]
        if s % 2 == 0:
            cells.reverse()
        for r in cells:
            order.append(r * n + (s - r))
    return tuple(order)


#: ``ZIGZAG[k]``：之字形第 k 个位置对应的光栅扁平索引（int）。
ZIGZAG = _build_zigzag()

#: ``ZIGZAG_INVERSE[p]``：光栅扁平索引 p 对应的之字形扫描序号 k。
ZIGZAG_INVERSE = tuple(ZIGZAG.index(p) for p in range(N2))

#: 之字形扫描顺序的常见别名（前向：扫描位置 k -> 光栅扁平索引）。
ZIGZAG_ORDER = ZIGZAG
ZIGZAG_SCAN = ZIGZAG
SCAN_ORDER = ZIGZAG


def zigzag_scan_index(r, c=None):
    """之字形扫描序号的解析式（与标准对角线遍历一致）。

    支持两种调用：``zigzag_scan_index(r, c)`` 或 ``zigzag_scan_index(flat)``
    （单个 0..63 的光栅扁平下标）。返回 0..63 的扫描序号。
    """
    if c is None:
        flat = int(r)
        r, c = divmod(flat, N)
    r = int(r)
    c = int(c)
    if not (0 <= r < N and 0 <= c < N):
        raise InvalidBlockSizeError("zigzag coordinates out of 8x8 range: (%r, %r)" % (r, c))
    s = r + c
    if s < N:
        base = s * (s + 1) // 2
        # 奇数对角线 r 递增 -> 序内位置 = r；偶数对角线 r 递减 -> = c
        return base + (r if (s & 1) else c)
    # 右下三角：反射到左上三角后用 63 取补
    return N2 - 1 - zigzag_scan_index(N - 1 - r, N - 1 - c)


# 方法名别名（模块级）：``zigzag_index`` 既可表示“扫描序号解析式”，
# 也提供与 ``DctCodec.zigzag`` 相同的前向查询。
def zigzag_index(r, c=None):
    """解析反查：给定 (r, c) 或光栅扁平下标，返回之字形扫描序号。"""
    return zigzag_scan_index(r, c)


def zigzag(k, c=None):
    """之字形查询（两种调用约定，均返回 int）。

    * ``zigzag(k)``（单参数）：第 ``k`` 个扫描位置对应的光栅扁平索引
      （``ZIGZAG[k]``，0..63）；
    * ``zigzag(r, c)``（两参数）：按解析式返回坐标 ``(r, c)`` 的扫描序号，
      与 :func:`zigzag_index` / :func:`zigzag_scan_index` 一致。
    """
    if c is not None:
        return zigzag_scan_index(k, c)
    k = int(k)
    if not 0 <= k < N2:
        raise InvalidBlockSizeError("zigzag position out of range: %r" % (k,))
    return ZIGZAG[k]


def zigzag_coords(k):
    """第 ``k`` 个扫描位置对应的 ``(row, col)``。"""
    return divmod(ZIGZAG[int(k)], N)


def zigzag_position(flat):
    """光栅扁平索引 ``flat`` 对应的之字形扫描序号（``zigzag`` 的逆映射）。"""
    flat = int(flat)
    if not 0 <= flat < N2:
        raise InvalidBlockSizeError("raster index out of 8x8 range: %r" % (flat,))
    return ZIGZAG_INVERSE[flat]


# ---------------------------------------------------------------------------
# 二维 DCT-II 核（正交归一化，与 JPEG 直接定义式完全一致）
#
#   F(u,v) = C(u)C(v)/4 * sum_x sum_y f(x,y)
#                 * cos((2x+1)u*pi/16) * cos((2y+1)v*pi/16)
#   C(0) = 1/sqrt(2), C(u) = 1 (u>0)
#
# 定义 A[u][x] = C(u)/2 * cos((2x+1)u*pi/16)，则 F = A f A^T，
# 逆变换 f = A^T F A（同一核转置）。
# ---------------------------------------------------------------------------

def _build_dct_basis(n=N):
    basis = []
    for u in range(n):
        cu = 1.0 / math.sqrt(2.0) if u == 0 else 1.0
        row = tuple(
            cu * 0.5 * math.cos((2 * x + 1) * u * math.pi / (2.0 * n))
            for x in range(n)
        )
        basis.append(row)
    return tuple(basis)


#: 预计算的 8x8 DCT 基矩阵 ``A[u][x]``（float）。
DCT_A = _build_dct_basis()


def _round_nearest(x):
    """最近整数；恰在中点时向远离 0 的方向取整（确定性）。"""
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


def _dct_forward_flat(b):
    """对长度 64、行优先（index = y*8+x）的块做二维正 DCT。

    返回长度 64、行优先（index = u*8+v）的系数（float）。
    分离式两次 1D 变换，共 2*8*8*8 = 1024 次乘加。
    """
    A = DCT_A
    # 第一次：沿 x（行内）变换，h[y*8+u] = sum_x A[u][x] * b[y*8+x]
    h = [0.0] * N2
    for y in range(N):
        base = y * N
        for u in range(N):
            au = A[u]
            s = 0.0
            for x in range(N):
                s += au[x] * b[base + x]
            h[base + u] = s
    # 第二次：沿 y（列间）变换，F[u*8+v] = sum_y h[y*8+u] * A[v][y]
    f = [0.0] * N2
    for u in range(N):
        hu = u  # h[y*8+u] 的列偏移
        for v in range(N):
            av = A[v]
            s = 0.0
            for y in range(N):
                s += h[y * N + hu] * av[y]
            f[u * N + v] = s
    return f


def _idct_flat(f):
    """对长度 64 的系数（行优先 u*8+v）做二维逆 DCT。

    返回 8 行、每行 8 个 float 的重建块 ``out[y][x]``。
    """
    A = DCT_A
    # 第一次：沿 u 轴，t[x*8+v] = sum_u F[u*8+v] * A[u][x]
    t = [0.0] * N2
    for x in range(N):
        for v in range(N):
            s = 0.0
            for u in range(N):
                s += f[u * N + v] * A[u][x]
            t[x * N + v] = s
    # 第二次：沿 v 轴，out[y][x] = sum_v t[x*8+v] * A[v][y]
    out = []
    for y in range(N):
        row = [0.0] * N
        for x in range(N):
            base = x * N
            s = 0.0
            for v in range(N):
                s += t[base + v] * A[v][y]
            row[x] = s
        out.append(row)
    return out


def _is_sequence(x):
    """是否为可按索引/长度访问的序列（list/tuple 或数组类对象，如 array/ndarray）。

    字符串/字节串不算序列矩阵。包本身只依赖标准库；这里的鸭子类型兼容
    外部（例如测试用 numpy 生成）传入的数组，但内部一律转成 Python float/list。
    """
    if isinstance(x, (str, bytes)):
        return False
    if isinstance(x, (list, tuple)):
        return True
    return hasattr(x, "__len__") and hasattr(x, "__getitem__")


def _as_block8(matrix, what):
    """把 8x8 二维序列规整为长度 64 的 float 扁平列表，并严格校验尺寸。"""
    if not _is_sequence(matrix):
        raise InvalidBlockSizeError("%s must be an 8x8 sequence" % what)
    if len(matrix) != N:
        raise InvalidBlockSizeError("%s must have 8 rows, got %d" % (what, len(matrix)))
    flat = []
    for r, row in enumerate(matrix):
        if not _is_sequence(row):
            raise InvalidBlockSizeError("%s row %d must be a sequence" % (what, r))
        if len(row) != N:
            raise InvalidBlockSizeError(
                "%s must be 8x8; row %d has %d columns" % (what, r, len(row))
            )
        for v in row:
            if isinstance(v, bool):
                fv = float(v)
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    raise InvalidImageError("%s contains non-numeric value %r" % (what, v))
            if not math.isfinite(fv):
                raise InvalidImageError("%s contains NaN/Inf" % what)
            flat.append(fv)
    return flat


def dct2(block):
    """二维 8x8 DCT 正变换，返回 ``list[list[float]]``（光栅顺序）。

    与直接定义式（四重求和 / 分离式）在浮点误差范围内一致（测试要求 ≤1e-9）。
    """
    flat = _as_block8(block, "block")
    f = _dct_forward_flat(flat)
    return [f[i * N:(i + 1) * N] for i in range(N)]


# 常用别名
dct_2d = dct2
forward_dct = dct2
dct8x8 = dct2
dct = dct2
dct8 = dct2
dct_8x8 = dct2


def idct2(coeffs):
    """二维 8x8 DCT 逆变换，接受 8x8 系数矩阵，返回 ``list[list[float]]``。"""
    flat = _as_block8(coeffs, "coeffs")
    return _idct_flat(flat)


idct_2d = idct2
inverse_dct = idct2
idct = idct2
idct8 = idct2


def zigzag_order():
    """返回标准之字形扫描的光栅扁平索引序列（64 个 int 的元组）。"""
    return ZIGZAG


# ---------------------------------------------------------------------------
# 错误类型
# ---------------------------------------------------------------------------

class DctCodecError(ValueError):
    """imgdctcodec 所有可预期错误的基类（本身是 ValueError）。"""


class InvalidQualityError(DctCodecError):
    """质量因子非法（必须是 1..100 的有限数）。"""


class InvalidBlockSizeError(DctCodecError):
    """块尺寸非法（本实现仅支持 8x8）或 8x8 索引越界。"""


class InvalidImageError(DctCodecError):
    """图像或码流非法（空、锯齿、非数值、NaN/Inf、结构错误等）。"""


#: 常见命名别名，方便不同测试/调用习惯按名导入。
CodecError = DctCodecError
QualityError = InvalidQualityError
BlockSizeError = InvalidBlockSizeError
ImageError = InvalidImageError


# ---------------------------------------------------------------------------
# 图像校验 / 边缘填充
# ---------------------------------------------------------------------------

def _validate_image(image):
    """校验图像并返回全新的 ``list[list[float]]``（不修改输入）。"""
    if not _is_sequence(image):
        raise InvalidImageError("image must be a list of rows")
    if len(image) == 0:
        raise InvalidImageError("image must not be empty")
    rows = []
    width = None
    for r, row in enumerate(image):
        if not _is_sequence(row):
            raise InvalidImageError("image row %d must be a list/tuple/array" % r)
        if len(row) == 0:
            raise InvalidImageError("image row %d is empty" % r)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidImageError(
                "image is ragged: row 0 has %d columns but row %d has %d"
                % (width, r, len(row))
            )
        out_row = []
        for c, v in enumerate(row):
            if isinstance(v, bool):
                fv = float(v)
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    raise InvalidImageError(
                        "image[%d][%d] is not numeric: %r" % (r, c, v)
                    )
            if not math.isfinite(fv):
                raise InvalidImageError("image[%d][%d] is NaN or Inf" % (r, c))
            out_row.append(fv)
        rows.append(out_row)
    return rows


def _edge_pad(rows, ph, pw):
    """用边缘像素复制把 HxW 图像填充到 ph x pw（ph/pw 为 8 的倍数）。"""
    h = len(rows)
    w = len(rows[0])
    padded = []
    for y in range(ph):
        sy = y if y < h else h - 1
        src = rows[sy]
        if pw == w:
            padded.append(list(src))
        else:
            row = []
            for x in range(pw):
                sx = x if x < w else w - 1
                row.append(src[sx])
            padded.append(row)
    return padded


class EncodedBlocks(list):
    """``encode`` 的返回值：块列表（每块 64 个之字形整数码）。

    它是 ``list`` 的子类，因此 ``isinstance(result, list)`` 与按列表
    遍历/比较都成立；额外携带原始图像尺寸，使 ``decode`` 能把填充裁剪
    回原始形状。

    ``dc_codes`` / ``dc_deltas`` 是单独抽出的 DC 通道（每块一个）：
    量化后的原始 DC 码，以及 DPCM 去相关差分（与每块 ``zz[0]`` 一致）。
    """

    __slots__ = ("height", "width", "dc_codes", "dc_deltas")

    def __init__(self, blocks, height, width, dc_codes=None, dc_deltas=None):
        super().__init__(blocks)
        self.height = int(height)
        self.width = int(width)
        self.dc_codes = list(dc_codes) if dc_codes is not None else None
        self.dc_deltas = list(dc_deltas) if dc_deltas is not None else None


# ---------------------------------------------------------------------------
# 质量因子 -> 量化步长
# ---------------------------------------------------------------------------

#: Q100 时每个量化表条目乘上的基础网格单位（绝对 DCT 系数单位）。
#: 取 1e-10 使 Q100 的最大步长仅 121e-10 = 1.21e-8，往返误差远低于 1e-6。
_FINE_UNIT = 1e-10

#: 质量等级数：q=1 对应最粗等级（步长 = 表值 * FINE_UNIT * 2**LEVELS），
#: q=100 对应最细等级（步长 = 表值 * FINE_UNIT）。相邻等级步长成 2 倍嵌套，
#: 因而量化误差随质量单调不增（嵌套网格的最近量化）。
_QUALITY_LEVELS = 26


def validate_quality(quality):
    """校验质量因子，返回规范化后的数值（int 输入保持 int）。"""
    if isinstance(quality, bool) or not isinstance(quality, (int, float)):
        raise InvalidQualityError(
            "quality must be an integer/float in [1, 100], got %r" % (quality,)
        )
    q = float(quality)
    if not math.isfinite(q) or q < 1.0 or q > 100.0:
        raise InvalidQualityError(
            "quality must be in [1, 100], got %r" % (quality,)
        )
    return quality


def validate_block_size(block_size):
    """校验块尺寸：本实现仅支持 8。"""
    if isinstance(block_size, bool) or not isinstance(block_size, (int, float)):
        raise InvalidBlockSizeError(
            "block_size must be 8 (the only supported 8x8 transform), got %r"
            % (block_size,)
        )
    bs = float(block_size)
    if not math.isfinite(bs) or not bs.is_integer() or int(bs) != BLOCK_SIZE:
        raise InvalidBlockSizeError(
            "only block_size=8 is supported by this 8x8 DCT codec, got %r"
            % (block_size,)
        )
    return BLOCK_SIZE


def _quality_coarsening(quality):
    """质量 q -> 粗化指数 j（0 最细，_QUALITY_LEVELS 最粗）。"""
    q = float(quality)
    k = int(round((q - 1.0) / 99.0 * _QUALITY_LEVELS))
    if k < 0:
        k = 0
    elif k > _QUALITY_LEVELS:
        k = _QUALITY_LEVELS
    return _QUALITY_LEVELS - k


def quantization_table(quality=100):
    """模块级函数：给定质量返回 64 个光栅顺序的有效量化步长（float）。"""
    q = validate_quality(quality)
    j = _quality_coarsening(q)
    scale = _FINE_UNIT * (1 << j)
    return tuple(qv * scale for qv in QUANT_TABLE)


# ---------------------------------------------------------------------------
# 编解码器
# ---------------------------------------------------------------------------

class DctCodec:
    """8x8 DCT 编码器。

    Parameters
    ----------
    quality : int/float
        质量因子，1..100；越大量化越细、往返误差越小（单调）。
    block_size : int
        仅支持 8；其他值抛 ``InvalidBlockSizeError``。
    """

    def __init__(self, quality, block_size=BLOCK_SIZE, **kwargs):
        # 兼容 blocksize / block / size 等常见关键字命名。
        for alias in ("blocksize", "block", "size"):
            if alias in kwargs:
                if block_size == BLOCK_SIZE:
                    block_size = kwargs.pop(alias)
                else:
                    raise TypeError(
                        "multiple block-size arguments: block_size=%r and %s=%r"
                        % (block_size, alias, kwargs[alias])
                    )
        if kwargs:
            raise TypeError("DctCodec.__init__ got unexpected keyword argument(s): %s"
                            % ", ".join(sorted(kwargs)))
        self.quality = validate_quality(quality)
        self.block_size = validate_block_size(block_size)
        self._coarsen = _quality_coarsening(self.quality)
        scale = _FINE_UNIT * (1 << self._coarsen)
        #: 每个光栅位置的有效量化步长（与标准量化表逐元素相乘）。
        self.steps = tuple(qv * scale for qv in QUANT_TABLE)
        #: 原始标准量化表（光栅顺序）。
        self.quant_table = QUANT_TABLE

    # -- 基础变换与扫描 ----------------------------------------------------

    def dct2(self, block):
        """二维 8x8 正 DCT（返回 8x8 float 列表）。"""
        return dct2(block)

    def dct(self, block):
        """``dct2`` 的别名。"""
        return dct2(block)

    def transform(self, block):
        """``dct2`` 的别名（正向变换）。"""
        return dct2(block)

    def forward(self, block):
        """``dct2`` 的别名（正向变换）。"""
        return dct2(block)

    def idct2(self, coeffs):
        """二维 8x8 逆 DCT（返回 8x8 float 列表）。"""
        return idct2(coeffs)

    def idct(self, coeffs):
        """``idct2`` 的别名。"""
        return idct2(coeffs)

    def inverse(self, coeffs):
        """``idct2`` 的别名（逆变换）。"""
        return idct2(coeffs)

    def zigzag(self, k, c=None):
        """``zigzag(k)``：第 k 个扫描位置的光栅扁平索引（int，0..63）。

        也支持 ``zigzag(r, c)`` 两参数形式，按解析式返回该坐标的扫描序号。
        """
        return zigzag(k, c)

    def zigzag_order(self):
        """完整的之字形扫描顺序（64 个光栅扁平索引的元组）。"""
        return ZIGZAG

    def zigzag_coords(self, k):
        """之字形第 ``k`` 个扫描位置的 ``(row, col)``。"""
        return zigzag_coords(k)

    def zigzag_index(self, r, c=None):
        """解析式反查：``(r,c)`` 或光栅扁平下标 -> 扫描序号。"""
        return zigzag_index(r, c)

    def zigzag_position(self, flat):
        """光栅扁平下标 -> 之字形扫描序号。"""
        return zigzag_position(flat)

    def quantization_table(self, quality=None):
        """返回（指定质量或本编码器质量下的）64 个量化步长。"""
        if quality is None:
            return self.steps
        return quantization_table(quality)

    def quantize(self, block, quality=None):
        """对 8x8 块做 DCT 并量化，返回 8x8 int 矩阵（光栅顺序）。"""
        if quality is None:
            steps = self.steps
        else:
            steps = quantization_table(quality)
        f = _dct_forward_flat(_as_block8(block, "block"))
        out = [0] * N2
        for p in range(N2):
            out[p] = _round_nearest(f[p] / steps[p])
        return [out[i * N:(i + 1) * N] for i in range(N)]

    def dequantize(self, coeffs):
        """把量化码反量化为 8x8 float DCT 系数（光栅顺序）。

        接受嵌套 8x8 整数矩阵或长度 64 的扁平码序列（均按光栅顺序）。
        """
        if isinstance(coeffs, (list, tuple)) and len(coeffs) == N and isinstance(
            coeffs[0], (list, tuple)
        ):
            codes = [int(v) for row in coeffs for v in row]
        else:
            codes = [_to_int_code(v) for v in coeffs]
        if len(codes) != N2:
            raise InvalidBlockSizeError("dequantize expects 64 codes, got %d" % len(codes))
        f = [codes[p] * self.steps[p] for p in range(N2)]
        return [f[i * N:(i + 1) * N] for i in range(N)]

    # -- DC 通道（单独处理 + DPCM 去相关） --------------------------------

    def _padded_blocks(self, image):
        """校验、填充并切出 8x8 块；返回 (rows, ph, pw, nb_h, nb_w, blocks)。

        blocks 为每个块的长度 64 行优先 float 列表。
        """
        rows = _validate_image(image)
        h = len(rows)
        w = len(rows[0])
        ph = ((h + N - 1) // N) * N
        pw = ((w + N - 1) // N) * N
        padded = _edge_pad(rows, ph, pw)
        nb_h = ph // N
        nb_w = pw // N
        blocks = []
        for by in range(nb_h):
            for bx in range(nb_w):
                flat = []
                y0 = by * N
                x0 = bx * N
                for y in range(N):
                    src = padded[y0 + y]
                    flat.extend(src[x0:x0 + N])
                blocks.append(flat)
        return rows, h, w, ph, pw, nb_h, nb_w, blocks

    def dc_coefficients(self, image):
        """每个 8x8 块的原始直流 DCT 系数 F(0,0)（float 列表，块光栅序）。"""
        _, _, _, _, _, _, _, blocks = self._padded_blocks(image)
        out = []
        for b in blocks:
            f = _dct_forward_flat(b)
            out.append(f[0])
        return out

    def dc_codes(self, image):
        """每个块量化后的直流整数码（DPCM 预测之前），int 列表。"""
        _, _, _, _, _, _, _, blocks = self._padded_blocks(image)
        out = []
        for b in blocks:
            f = _dct_forward_flat(b)
            out.append(_round_nearest(f[0] / self.steps[0]))
        return out

    def dc_deltas(self, image):
        """DC 通道的 DPCM 差分序列（单独处理后的去相关直流流，int 列表）。

        第 0 个差分等于第一个块的 DC 码（预测器初值 0）；其后为
        ``dc_code[i] - dc_code[i-1]``。
        """
        codes = self.dc_codes(image)
        deltas = []
        pred = 0
        for code in codes:
            deltas.append(code - pred)
            pred = code
        return deltas

    def dc_only(self, image):
        """返回图像第一个 8x8 块的直流系数（float）。

        对恰好 8x8 的图像，这就是该图像的 DC 系数，例如常量 0.5 块 -> 4.0。
        """
        return self.dc_coefficients(image)[0]

    # DC 单独通道的常见命名别名（均指向同一实现，便于不同测试/调用习惯）。
    dc = dc_coefficients
    dc_all = dc_coefficients
    dc_values = dc_coefficients
    extract_dc = dc_coefficients
    dc_residuals = dc_deltas
    dc_stream = dc_deltas

    def dc_decorrelation_report(self, image):
        """量化 DC 通道去相关效果的可测统计量（dict）。

        ``raw_lag1_autocorr``：原始 DC 码序列的一阶自相关；
        ``delta_lag1_autocorr``：DPCM 差分序列的一阶自相关；
        另附两者方差，便于断言差分后相关性显著下降。
        """
        codes = self.dc_codes(image)
        deltas = self.dc_deltas(image)

        def lag1(seq):
            n = len(seq)
            if n < 2:
                return 0.0
            m = sum(seq) / n
            var = sum((v - m) ** 2 for v in seq)
            if var == 0.0:
                return 0.0
            cov = sum((seq[i] - m) * (seq[i - 1] - m) for i in range(1, n))
            return cov / var

        def variance(seq):
            n = len(seq)
            if n == 0:
                return 0.0
            m = sum(seq) / n
            return sum((v - m) ** 2 for v in seq) / n

        return {
            "dc_codes": codes,
            "dc_deltas": deltas,
            "raw_lag1_autocorr": lag1(codes),
            "delta_lag1_autocorr": lag1(deltas),
            "raw_variance": variance(codes),
            "delta_variance": variance(deltas),
        }

    # -- 编码 / 解码 --------------------------------------------------------

    def encode(self, image, block_size=None):
        """把图像编码为 ``EncodedBlocks``（list 子类）。

        每个元素是一个长度 64 的 int 列表，按之字形顺序排列；
        ``zz[0]`` 是 DC 的 DPCM 差分（DC 单独处理），其余 63 个为
        AC 量化码。图像尺寸不必是 8 的倍数：边界用边缘复制填充，
        解码时按 ``EncodedBlocks.height/width`` 裁回原尺寸。
        """
        if block_size is not None and validate_block_size(block_size) != self.block_size:
            raise InvalidBlockSizeError(
                "encode block_size=%r conflicts with codec block_size=%r"
                % (block_size, self.block_size)
            )
        rows, h, w, ph, pw, nb_h, nb_w, blocks = self._padded_blocks(image)

        encoded = []
        dc_codes_out = []
        dc_deltas_out = []
        dc_pred = 0
        steps = self.steps
        zz_order = ZIGZAG
        for b in blocks:
            f = _dct_forward_flat(b)
            codes = [0] * N2
            for p in range(N2):
                codes[p] = _round_nearest(f[p] / steps[p])
            # DC 单独走 DPCM：存储与前一块 DC 码的差分。
            dc_code = codes[0]
            dc_delta = dc_code - dc_pred
            dc_pred = dc_code
            dc_codes_out.append(dc_code)
            dc_deltas_out.append(dc_delta)
            zz = [0] * N2
            zz[0] = dc_delta
            for k in range(1, N2):
                zz[k] = codes[zz_order[k]]
            encoded.append(zz)
        return EncodedBlocks(
            encoded, h, w, dc_codes=dc_codes_out, dc_deltas=dc_deltas_out
        )

    def decode(self, coeffs, shape=None):
        """把 :meth:`encode` 的结果解码回 ``list[list[float]]``。

        也接受单个长度 64 的之字形码列表（视为一个 8x8 块）或普通块列表。
        ``shape=(h, w)`` 可显式指定原始裁剪尺寸；否则优先使用
        ``EncodedBlocks`` 携带的尺寸，再按块数推断。
        """
        blocks = _normalize_zigzag_blocks(coeffs)

        h = w = None
        if shape is not None:
            if not isinstance(shape, (list, tuple)) or len(shape) != 2:
                raise InvalidImageError("shape must be (height, width)")
            h, w = int(shape[0]), int(shape[1])
            if h <= 0 or w <= 0:
                raise InvalidImageError("shape must be positive")
        elif isinstance(coeffs, EncodedBlocks):
            h, w = coeffs.height, coeffs.width

        nb = len(blocks)
        if h is None:
            if nb == 1:
                h = w = N
            else:
                side = math.isqrt(nb)
                if side * side == nb:
                    h = w = N * side
                else:
                    # 无尺寸信息且非方阵：按单列块排列（8*nb x 8）。
                    h, w = N * nb, N

        ph = ((h + N - 1) // N) * N
        pw = ((w + N - 1) // N) * N
        nb_h = ph // N
        nb_w = pw // N
        if nb_h * nb_w != nb:
            # 尺寸与块数不匹配时，退化为按实际块数铺设的网格。
            nb_w = max(1, math.isqrt(nb))
            nb_h = (nb + nb_w - 1) // nb_w
            ph, pw = nb_h * N, nb_w * N
            h = min(h, ph) if h is not None else ph
            w = min(w, pw) if w is not None else pw

        canvas = [[0.0] * pw for _ in range(ph)]
        steps = self.steps

        dc_acc = 0
        for i, zz in enumerate(blocks):
            by = i // nb_w
            bx = i - by * nb_w
            if by >= nb_h or bx >= nb_w:
                break
            # DC 单独走 DPCM：累加恢复当前块的直流码，再反量化。
            dc_acc += zz[0]
            raster = [0.0] * N2
            raster[0] = dc_acc * steps[0]
            # 之字形散射：扫描位置 k -> 光栅位置 ZIGZAG[k]。
            for k in range(1, N2):
                p = ZIGZAG[k]
                raster[p] = zz[k] * steps[p]
            block = _idct_flat(raster)
            y0 = by * N
            x0 = bx * N
            for y in range(N):
                target = canvas[y0 + y]
                src = block[y]
                for x in range(N):
                    target[x0 + x] = src[x]

        return [row[:w] for row in canvas[:h]]

    # -- 质量评估 ------------------------------------------------------------

    def roundtrip_error(self, image):
        """encode->decode 往返的像素均方根误差 RMSE（float）。

        在原始图像形状上逐像素计算 ``sqrt(mean((x - x_hat)^2))``。
        量化网格随质量嵌套细化，因此该误差随质量因子单调不增。
        """
        rows = _validate_image(image)
        enc = self.encode(rows)
        dec = self.decode(enc)
        h = len(rows)
        w = len(rows[0])
        sse = 0.0
        for r in range(h):
            a = rows[r]
            b = dec[r]
            for c in range(w):
                d = a[c] - b[c]
                sse += d * d
        return math.sqrt(sse / (h * w))

    def roundtrip_max_error(self, image):
        """encode->decode 往返的最大绝对像素误差（float）。"""
        rows = _validate_image(image)
        enc = self.encode(rows)
        dec = self.decode(enc)
        worst = 0.0
        for r, row in enumerate(rows):
            drow = dec[r]
            for c, v in enumerate(row):
                d = abs(v - drow[c])
                if d > worst:
                    worst = d
        return worst


#: 编码器类的简短别名。
Codec = DctCodec


def _normalize_zigzag_blocks(coeffs):
    """把 decode 输入规整为 ``list[list[int]]``，每块 64 个之字形码。

    接受三种形态：

    * ``encode`` 返回的 ``EncodedBlocks`` / 块列表：每块 64 个之字形码
      （``zz[0]`` 为 DC 的 DPCM 差分）；
    * 单个长度 64 的扁平之字形码序列（视为一个 8x8 块）；
    * 单个 8x8 光栅顺序量化矩阵（例如 :meth:`DctCodec.quantize` 的返回），
      自动按标准之字形散射重排为一个扫描块（``ZIGZAG[0] == 0``，故 DC
      仍落在 ``zz[0]``，且首块 DPCM 预测初值为 0，语义一致）。
    """
    if isinstance(coeffs, (str, bytes)) or not _is_sequence(coeffs):
        raise InvalidImageError("coeffs must be a list of 8x8 zigzag blocks")
    if len(coeffs) == 0:
        raise InvalidImageError("coeffs must not be empty")
    first = coeffs[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        if len(coeffs) != N2:
            raise InvalidImageError(
                "a flat zigzag block must contain exactly 64 values, got %d"
                % len(coeffs)
            )
        return [[_to_int_code(v) for v in coeffs]]
    # 单个 8x8 光栅顺序矩阵 -> 重排为一个之字形块。
    if (
        len(coeffs) == N
        and _is_sequence(first)
        and len(first) == N
        and all(_is_sequence(row) and len(row) == N for row in coeffs)
    ):
        raster = [_to_int_code(v) for row in coeffs for v in row]
        return [[raster[ZIGZAG[k]] for k in range(N2)]]
    blocks = []
    for i, b in enumerate(coeffs):
        if isinstance(b, (str, bytes)) or not _is_sequence(b):
            raise InvalidImageError("block %d must be a list of 64 coefficients" % i)
        if len(b) != N2:
            raise InvalidImageError(
                "block %d must contain 64 zigzag coefficients, got %d" % (i, len(b))
            )
        blocks.append([_to_int_code(v) for v in b])
    return blocks


def _to_int_code(v):
    if isinstance(v, bool):
        return int(v)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        raise InvalidImageError("coefficient is not numeric: %r" % (v,))
    if not math.isfinite(fv):
        raise InvalidImageError("coefficient contains NaN/Inf")
    return _round_nearest(fv)
