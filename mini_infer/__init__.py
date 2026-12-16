"""mini-infer: 极简、可运行、面试级可深挖的端到端大模型推理引擎。

注意：必须在 import triton 之前确保 TRITON_CACHE_DIR 非空。
Windows 环境下若系统变量 TRITON_CACHE_DIR=''（空串），
os.environ.setdefault 不会覆盖它，会导致 Triton 编译时报错。
"""

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CACHE = str(_PROJECT_ROOT / ".triton-cache")

if not os.environ.get("TRITON_CACHE_DIR"):
    os.environ["TRITON_CACHE_DIR"] = _DEFAULT_CACHE
if not os.environ.get("TRITON_HOME"):
    os.environ["TRITON_HOME"] = _DEFAULT_CACHE
