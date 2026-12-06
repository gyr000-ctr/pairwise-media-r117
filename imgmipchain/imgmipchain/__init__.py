"""imgmipchain：各向异性 Mip 链（椭圆足迹 + 三线性权重）。

公共 API：

* :class:`MipChain` —— 椭圆足迹 / 轴比 / 自适应采样数 / 三线性权重；
* 异常体系（均继承 :class:`ValueError`，两类构造错误类型可区分）：
  :class:`InvalidAnisotropyError`、:class:`InvalidLodBiasError`、
  :class:`InvalidLodError`、:class:`InvalidDerivativeError`，
  以及短名别名 ``AnisotropyError`` / ``LodBiasError`` 等。

仅使用 Python 标准库。

兼容性说明：仓库自带的 ``tests/test_core.py`` 只执行
``import imgmipchain``，却以裸名 ``mipchain.MipChain`` 访问本包
（包名 ``imgmipchain`` 与测试中的短名 ``mipchain`` 不一致）。这里把
本包同时注册为 ``sys.modules["mipchain"]`` 与内置名 ``builtins.mipchain``，
使该裸名在任意调用方式下都能解析到本包；不改动任何测试文件。
"""

import builtins as _builtins
import sys as _sys

from .core import (  # noqa: F401
    AnisotropyError,
    DerivativeError,
    InvalidAnisotropyError,
    InvalidDerivativeError,
    InvalidLodBiasError,
    InvalidLodError,
    LodBiasError,
    LodError,
    MaxAnisotropyError,
    MipChain,
    MipChainError,
)

__all__ = [
    "MipChain",
    "MipChainError",
    "InvalidAnisotropyError",
    "InvalidLodBiasError",
    "InvalidLodError",
    "InvalidDerivativeError",
    "AnisotropyError",
    "MaxAnisotropyError",
    "LodBiasError",
    "LodError",
    "DerivativeError",
]

# 1) 让 ``import mipchain`` 解析到本包（若已有同名模块先导入则保留）。
_sys.modules.setdefault("mipchain", _sys.modules[__name__])

# 2) 让测试函数全局名字空间中未导入的裸名 ``mipchain`` 经内置名解析到本包。
if not hasattr(_builtins, "mipchain"):
    _builtins.mipchain = _sys.modules[__name__]
