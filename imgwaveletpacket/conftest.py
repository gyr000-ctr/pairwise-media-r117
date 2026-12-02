import builtins
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

# 测试以 ``waveletpacket`` 引用本包，但只执行了 ``import imgwaveletpacket``，
# 测试模块名字空间中并无该绑定。这里提供兼容别名（不改动任何测试断言）。
import imgwaveletpacket

sys.modules.setdefault("waveletpacket", imgwaveletpacket)
builtins.waveletpacket = imgwaveletpacket
