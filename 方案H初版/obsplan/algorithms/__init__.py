"""算法注册表与接入约定，见 base.py 与 docs/算法接入模板.md。"""
from .base import ID_PATTERN, Algorithm, AlgorithmError, SolveOptions, SolveResult
from .registry import (all_algorithms, get, ids, label, plugin_dirs, register, skipped_plugins,
                       snapshot, unregister)

__all__ = ["Algorithm", "AlgorithmError", "SolveOptions", "SolveResult", "ID_PATTERN", "all_algorithms", "get",
           "ids", "label", "plugin_dirs", "register", "skipped_plugins", "snapshot", "unregister"]
