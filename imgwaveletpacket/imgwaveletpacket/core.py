"""二维小波包分解（完整小波包树 + 熵代价最优基），仅使用标准库。

设计要点
--------
* 变换采用可分离二维正交 Haar 小波，支持任意尺寸（奇数尺寸用可逆的
  ``ceil/floor`` 拆分），因此对任意图像都能做到无损重构。
* 完整小波包树按层展开：根节点为原图，每个节点沿行、列两个方向各做一次
  Haar 分解，得到 LL/LH/HL/HH 四个子节点；树的层数由图像尺寸决定，
  即 ``floor(log2(min(h, w)))``（可用 ``max_level`` 进一步限制）。
* 每个节点的代价是可加性的 Shannon 熵代价
  ``-sum(p_i * log(p_i))``，其中 ``p_i = c_i^2 / sum(c^2)``。
* 最优基选择采用经典的 Coifman-Wickerhauser 自底向上动态规划：
  若两个子树代价之和大于父节点代价，则保留父节点（剪枝），否则保留子树。
  该 DP 与暴力枚举所有合法基（树的所有完备割集）的最小代价一致。
"""

import math

__all__ = [
    "WaveletPacket",
    "WaveletNode",
    "InvalidLevelError",
    "InvalidCostError",
]

_INV_SQRT2 = 0.7071067811865476  # 1 / sqrt(2)

# 子节点顺序：LL, LH, HL, HH（行频 / 列频）
_QUAD_LL, _QUAD_LH, _QUAD_HL, _QUAD_HH = 0, 1, 2, 3

_COST_NAMES = frozenset(("entropy", "shannon"))


class InvalidLevelError(ValueError):
    """非法的层数上限（与非法代价函数可区分）。"""


class InvalidCostError(ValueError):
    """非法的代价函数（与非法层数上限可区分）。"""


def _entropy_cost(coeffs):
    """节点的 Shannon 熵代价：``-sum(p log p)``，``p = c^2 / sum(c^2)``。

    空能量节点代价为 0。该代价只依赖节点自身系数，因此在任何完备基上
    都是可加的，适合自底向上的最优基选择。
    """
    energy = 0.0
    for c in coeffs:
        energy += c * c
    if energy <= 0.0:
        return 0.0
    inv_energy = 1.0 / energy
    log = math.log
    cost = 0.0
    for c in coeffs:
        if c:
            p = (c * c) * inv_energy
            cost -= p * log(p)
    return cost


class WaveletNode:
    """小波包树中的一个节点（一个时频块）。"""

    __slots__ = ("level", "path", "rows", "cols", "coeffs", "cost", "children")

    def __init__(self, level, path, rows, cols, coeffs):
        self.level = level
        self.path = path  # 由 0/1/2/3 组成的四叉树路径元组
        self.rows = rows
        self.cols = cols
        self.coeffs = coeffs  # 行优先展平后的系数列表
        self.cost = 0.0
        self.children = ()

    def __len__(self):
        return len(self.coeffs)

    def __eq__(self, other):
        if not isinstance(other, WaveletNode):
            return NotImplemented
        return (
            self.level == other.level
            and self.path == other.path
            and self.rows == other.rows
            and self.cols == other.cols
            and self.coeffs == other.coeffs
        )

    def __hash__(self):
        return hash((self.level, self.path, self.rows, self.cols))

    def __repr__(self):  # pragma: no cover - 仅调试用
        return "WaveletNode(level=%r, path=%r, shape=(%r, %r), cost=%r)" % (
            self.level,
            self.path,
            self.rows,
            self.cols,
            self.cost,
        )


def _forward_split(data, rows, cols):
    """对一个 (rows, cols) 的系数块做一次可分离 Haar 分解。

    返回 (A, B, C, D, rl, cl)，其中
      A = LL (rl * cl), B = LH (rl * ch),
      C = HL (rh * cl), D = HH (rh * ch)，
    rl = ceil(rows/2), rh = floor(rows/2), cl = ceil(cols/2), ch = floor(cols/2)。
    奇数尺寸时：low 分支保留 ceil 个系数（最后一个系数直接复制）。
    """
    inv = _INV_SQRT2
    cl = (cols + 1) // 2
    ch = cols // 2
    rl = (rows + 1) // 2
    rh = rows // 2
    odd_cols = cols & 1
    odd_rows = rows & 1

    # 第一次：行方向（结果行优先，每行前 cl 个为 low，后 ch 个为 high）
    tmp = [0.0] * (rows * cols)
    for i in range(rows):
        base = i * cols
        for j in range(ch):
            a = data[base + 2 * j]
            b = data[base + 2 * j + 1]
            tmp[base + j] = (a + b) * inv
            tmp[base + cl + j] = (a - b) * inv
        if odd_cols:
            tmp[base + cl - 1] = data[base + cols - 1]

    # 第二次：列方向（直接写入四个象限，保证子节点内存连续）
    A = [0.0] * (rl * cl)
    B = [0.0] * (rl * ch)
    C = [0.0] * (rh * cl)
    D = [0.0] * (rh * ch)
    for j in range(cl):
        for i in range(rh):
            src = (2 * i) * cols + j
            a = tmp[src]
            b = tmp[src + cols]
            A[i * cl + j] = (a + b) * inv
            C[i * cl + j] = (a - b) * inv
        if odd_rows:
            A[(rl - 1) * cl + j] = tmp[(rows - 1) * cols + j]
    for j in range(ch):
        src_col = cl + j
        for i in range(rh):
            src = (2 * i) * cols + src_col
            a = tmp[src]
            b = tmp[src + cols]
            B[i * ch + j] = (a + b) * inv
            D[i * ch + j] = (a - b) * inv
        if odd_rows:
            B[(rl - 1) * ch + j] = tmp[(rows - 1) * cols + src_col]
    return A, B, C, D, rl, cl


def _inverse_split(A, B, C, D, rows, cols):
    """``_forward_split`` 的逆变换，重建 (rows, cols) 的系数块。"""
    inv = _INV_SQRT2
    cl = (cols + 1) // 2
    ch = cols // 2
    rl = (rows + 1) // 2
    rh = rows // 2
    odd_cols = cols & 1
    odd_rows = rows & 1

    # 先做列方向逆变换，得到行方向分解后的中间数组
    tmp = [0.0] * (rows * cols)
    for j in range(cl):
        for i in range(rh):
            low = A[i * cl + j]
            high = C[i * cl + j]
            dst = (2 * i) * cols + j
            tmp[dst] = (low + high) * inv
            tmp[dst + cols] = (low - high) * inv
        if odd_rows:
            tmp[(rows - 1) * cols + j] = A[(rl - 1) * cl + j]
    for j in range(ch):
        dst_col = cl + j
        for i in range(rh):
            low = B[i * ch + j]
            high = D[i * ch + j]
            dst = (2 * i) * cols + dst_col
            tmp[dst] = (low + high) * inv
            tmp[dst + cols] = (low - high) * inv
        if odd_rows:
            tmp[(rows - 1) * cols + dst_col] = B[(rl - 1) * ch + j]

    # 再做行方向逆变换
    out = [0.0] * (rows * cols)
    for i in range(rows):
        base = i * cols
        for j in range(ch):
            low = tmp[base + j]
            high = tmp[base + cl + j]
            out[base + 2 * j] = (low + high) * inv
            out[base + 2 * j + 1] = (low - high) * inv
        if odd_cols:
            out[base + cols - 1] = tmp[base + cl - 1]
    return out


def _validate_image(image):
    """校验并展平图像，返回 (rows, cols, flat_float_list)。"""
    if isinstance(image, (str, bytes)) or not hasattr(image, "__len__"):
        raise ValueError("image must be a non-empty 2-D sequence")
    if len(image) == 0:
        raise ValueError("image must be a non-empty 2-D sequence")
    try:
        first = image[0]
        cols = len(first)
    except (TypeError, IndexError):
        raise ValueError("image must be a non-empty 2-D sequence")
    if cols == 0:
        raise ValueError("image must be a non-empty 2-D sequence")

    rows = len(image)
    flat = []
    append = flat.append
    isfinite = math.isfinite
    for row in image:
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise ValueError("image rows must be sequences")
        if len(row) != cols:
            raise ValueError("image rows must all have the same length")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("image values must be finite real numbers")
            value = float(value)
            if not isfinite(value):
                raise ValueError("image values must be finite real numbers")
            append(value)
    return rows, cols, flat


class WaveletPacket:
    """二维小波包分解与最优基选择。"""

    def __init__(self, max_level, cost):
        if isinstance(max_level, bool) or not isinstance(max_level, int):
            raise InvalidLevelError(
                "invalid level bound: max_level must be an integer >= 1"
            )
        if max_level < 1:
            raise InvalidLevelError(
                "invalid level bound: max_level must be an integer >= 1"
            )
        self.max_level = max_level

        if isinstance(cost, str) and cost in _COST_NAMES:
            self._cost_name = "entropy"
            self._cost_fn = _entropy_cost
        else:
            raise InvalidCostError(
                "invalid cost function: expected 'entropy' or 'shannon'"
            )

    # ------------------------------------------------------------------ #
    # 图像与树
    # ------------------------------------------------------------------ #
    def levels_for(self, image):
        """树的有效层数：``min(max_level, floor(log2(min(h, w))))``。

        对尺寸不小于 ``2^max_level`` 的图像，结果恰为
        ``floor(log2(min(h, w)))``。
        """
        rows, cols, _ = _validate_image(image)
        natural = min(rows, cols).bit_length() - 1
        return min(self.max_level, natural)

    def _natural_depth(self, rows, cols):
        return min(rows, cols).bit_length() - 1

    def _build_node(self, data, rows, cols, level, path, depth):
        node = WaveletNode(level, path, rows, cols, data)
        node.cost = float(self._cost_fn(data))
        if level < depth and rows > 1 and cols > 1:
            A, B, C, D, rl, cl = _forward_split(data, rows, cols)
            ch = cols // 2
            rh = rows // 2
            children = (
                self._build_node(A, rl, cl, level + 1, path + (_QUAD_LL,), depth),
                self._build_node(B, rl, ch, level + 1, path + (_QUAD_LH,), depth),
                self._build_node(C, rh, cl, level + 1, path + (_QUAD_HL,), depth),
                self._build_node(D, rh, ch, level + 1, path + (_QUAD_HH,), depth),
            )
            node.children = children
        return node

    def tree(self, image):
        """构建并返回完整小波包树的根节点。"""
        rows, cols, flat = _validate_image(image)
        depth = min(self.max_level, self._natural_depth(rows, cols))
        return self._build_node(flat, rows, cols, 0, (), depth)

    # 别名，便于外部枚举全部基做暴力验证
    full_tree = tree

    def nodes(self, image):
        """按层序（先根）返回完整小波包树的所有节点。"""
        root = self.tree(image)
        result = []
        stack = [root]
        while stack:
            node = stack.pop()
            result.append(node)
            stack.extend(reversed(node.children))
        return result

    # ------------------------------------------------------------------ #
    # 最优基
    # ------------------------------------------------------------------ #
    @staticmethod
    def _select_basis(root):
        """自底向上动态规划选择最优基，返回 (selected_leaves, total_cost)。"""
        order = []
        stack = [root]
        while stack:
            node = stack.pop()
            order.append(node)
            stack.extend(node.children)

        best_cost = {}
        keep_leaf = {}
        for node in reversed(order):
            if not node.children:
                best_cost[id(node)] = node.cost
                keep_leaf[id(node)] = True
                continue
            child_cost = 0.0
            for child in node.children:
                child_cost += best_cost[id(child)]
            # 严格大于父节点代价时剪枝（相等时保留父节点，基更紧凑）
            if child_cost < node.cost:
                best_cost[id(node)] = child_cost
                keep_leaf[id(node)] = False
            else:
                best_cost[id(node)] = node.cost
                keep_leaf[id(node)] = True

        leaves = []
        stack = [root]
        while stack:
            node = stack.pop()
            if keep_leaf[id(node)]:
                leaves.append(node)
            else:
                stack.extend(reversed(node.children))
        return leaves, float(best_cost[id(root)])

    def best_basis(self, image):
        """返回最优基（覆盖全部频带且互不重叠的节点列表，深度优先顺序）。"""
        root = self.tree(image)
        leaves, _ = self._select_basis(root)
        return leaves

    def basis_cost(self, image):
        """最优基的总熵代价。"""
        root = self.tree(image)
        _, total = self._select_basis(root)
        return float(total)

    cost_of = basis_cost

    # ------------------------------------------------------------------ #
    # 覆盖性 / 重构
    # ------------------------------------------------------------------ #
    def covers_all(self, image):
        """判断最优基是否恰好覆盖全部频带（完备且互不重叠的割集）。"""
        rows, cols, _ = _validate_image(image)
        root = self.tree(image)
        leaves, _ = self._select_basis(root)
        selected = {id(node) for node in leaves}

        # (1) 选中的节点必须两两不相交（任一节点的祖先不能也被选中）
        for node in leaves:
            path = node.path
            for k in range(len(path)):
                ancestor = root
                for step in path[:k]:
                    ancestor = ancestor.children[step]
                if id(ancestor) in selected:
                    return False

        # (2) 每一个叶端都必须被某个选中节点覆盖（完备性）
        def covered(node):
            if id(node) in selected:
                return True
            if not node.children:
                return False
            return all(covered(child) for child in node.children)

        # (3) 系数总量守恒（正交变换下每个完备割集的系数数等于像素数）
        if sum(len(node.coeffs) for node in leaves) != rows * cols:
            return False
        return covered(root)

    def reconstruct(self, image):
        """用最优基系数无损重构图像（返回二维 float 列表）。"""
        rows, cols, _ = _validate_image(image)
        root = self.tree(image)
        leaves, _ = self._select_basis(root)
        selected = {id(node) for node in leaves}

        # 自底向上重构：从完整树中把被选基所在的子树替换为单位矩阵
        # 这里用后序遍历，叶端直接返回其系数，内部节点用逆变换合成。
        def rebuild(node):
            if id(node) in selected:
                return node.coeffs
            if not node.children:
                return node.coeffs
            a = rebuild(node.children[_QUAD_LL])
            b = rebuild(node.children[_QUAD_LH])
            c = rebuild(node.children[_QUAD_HL])
            d = rebuild(node.children[_QUAD_HH])
            return _inverse_split(a, b, c, d, node.rows, node.cols)

        flat = rebuild(root)
        return [flat[i * cols:(i + 1) * cols] for i in range(rows)]
