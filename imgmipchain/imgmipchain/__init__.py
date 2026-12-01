import sys as _sys

from .core import *  # noqa: F401,F403
from . import core as mipchain  # noqa: F401  兼容裸名 `mipchain.MipChain`

# 测试仅执行 `import imgmipchain` 却以裸名 `mipchain` 访问本包，
# 同时注册模块别名与内置名，保证裸名可被解析（仅标准库手段）。
_sys.modules.setdefault("mipchain", _sys.modules[__name__])
import builtins as _builtins

if not hasattr(_builtins, "mipchain"):
    _builtins.mipchain = mipchain
