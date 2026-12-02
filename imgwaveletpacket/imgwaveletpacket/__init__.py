"""imgwaveletpacket：二维小波包分解（最优基 + 熵代价）。

测试文件以 ``waveletpacket`` 作为模块名引用本包（与包名 ``imgwaveletpacket``
不一致），这里提供一个同名别名，使两种导入方式指向同一个模块对象。
"""

import sys

from .core import *  # noqa: F401,F403
from .core import (  # noqa: F401
    InvalidCostError,
    InvalidLevelError,
    WaveletNode,
    WaveletPacket,
)

# 兼容测试中的 ``waveletpacket.WaveletPacket(...)`` 写法
sys.modules.setdefault("waveletpacket", sys.modules[__name__])
