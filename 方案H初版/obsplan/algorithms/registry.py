"""算法注册表：内置 H/E/B + 从插件目录加载的 .py 文件。

插件目录（按顺序）：plugins/algorithms/（随仓库）、环境变量 OBSPLAN_PLUGIN_DIR（多个目录用系统路径分隔符隔开）；
环境变量 OBSPLAN_EXAMPLES=1 时再加载 plugins/examples/（示例算法，默认不出现在界面里）。
文件名以下划线开头的（如 _template.py）不加载。坏插件（语法错、导入失败、定义不合法、id 重复）被跳过并写日志，
原因可在 GET /api/algorithms 的 skipped 里看到，不影响其他算法和 API。
文件修改后下一次读取注册表时自动重新加载，不用重启服务。
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
from pathlib import Path

from ..config import SCHEME_DIR
from .base import Algorithm
from .builtin import BUILTINS

LOG = logging.getLogger("obsplan.algorithms")
PLUGIN_ROOT = SCHEME_DIR / "plugins"
_lock = threading.RLock()
_extra: dict[str, Algorithm] = {}                   # 代码里直接 register 的算法（测试用）
_cache: dict[Path, tuple[tuple, str, list]] = {}    # 文件(resolved) -> (签名, 模块名, [Algorithm])
_skipped: dict[Path, str] = {}


def plugin_dirs() -> list[Path]:
    raw = [PLUGIN_ROOT / "algorithms"]
    for item in os.environ.get("OBSPLAN_PLUGIN_DIR", "").split(os.pathsep):
        if item.strip():
            raw.append(Path(item.strip()).expanduser())
    if os.environ.get("OBSPLAN_EXAMPLES", "") not in ("", "0"):
        raw.append(PLUGIN_ROOT / "examples")
    seen: set[Path] = set()
    dirs: list[Path] = []
    for folder in raw:
        key = folder.resolve()
        if key not in seen:
            seen.add(key)
            dirs.append(key)
    return dirs


def _signature(path: Path):
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def _module_name(path: Path) -> str:
    return f"obsplan_plugin_{path.stem}_{abs(hash(str(path.resolve()))) % 10**8}"


def _load_file(path: Path) -> tuple[str, list[Algorithm]]:
    resolved = path.resolve()
    name = _module_name(resolved)
    spec = importlib.util.spec_from_file_location(name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError("无法作为 Python 模块导入")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    declared = []
    if hasattr(module, "ALGORITHMS"):
        declared += list(module.ALGORITHMS)
    if hasattr(module, "ALGORITHM"):
        declared.append(module.ALGORITHM)
    if not declared:
        sys.modules.pop(name, None)
        raise ValueError("文件里没有 ALGORITHM（或 ALGORITHMS）定义")
    out = []
    for item in declared:
        if isinstance(item, dict):
            item = Algorithm(id=item.get("id"), name=item.get("name", ""), description=item.get("description", ""),
                             solve=item.get("solve") or getattr(module, "solve", None),
                             supports_weather_aware=bool(item.get("supports_weather_aware", False)))
        elif not isinstance(item, Algorithm):
            sys.modules.pop(name, None)
            raise TypeError("ALGORITHM 必须是 dict 或 Algorithm")
        item = Algorithm(item.id, item.name, item.description or "", item.solve, False,
                         item.supports_weather_aware, resolved.name)
        item.validate()
        out.append(item)
    return name, out


def _scan() -> list[Algorithm]:
    """扫描插件目录，返回有效的插件算法（同一文件未改动时沿用缓存）。"""
    found: list[Algorithm] = []
    seen: set[Path] = set()
    for folder in plugin_dirs():
        try:
            files = sorted(p for p in folder.glob("*.py") if not p.name.startswith("_") and p.is_file())
        except OSError as exc:
            LOG.warning("插件目录 %s 读取失败：%s", folder, exc)
            continue
        for raw_path in files:
            path = raw_path.resolve()
            if path in seen:
                continue
            seen.add(path)
            try:
                sig = _signature(path)
                cached = _cache.get(path)
                if cached is None or cached[0] != sig:
                    if cached is not None and cached[1]:
                        sys.modules.pop(cached[1], None)
                    mod_name, algs, error = "", [], None
                    try:
                        mod_name, algs = _load_file(path)
                    except BaseException as exc:         # noqa: BLE001  坏插件什么错都不能影响服务
                        if isinstance(exc, KeyboardInterrupt):
                            raise
                        error = f"{type(exc).__name__}: {exc}"
                        LOG.warning("跳过算法插件 %s：%s", path.name, error)
                    _cache[path] = (sig, mod_name, algs)
                    if error:
                        _skipped[path] = error
                    else:
                        _skipped.pop(path, None)
                found += _cache[path][2]
            except OSError as exc:
                LOG.warning("跳过算法插件 %s：%s", path.name, exc)
    for path in list(_cache):
        if path not in seen:
            _, mod_name, _ = _cache.pop(path)
            if mod_name:
                sys.modules.pop(mod_name, None)
            _skipped.pop(path, None)
    return found


def _collect():
    """(算法字典, 被跳过的 [{file, error}])。内置优先；重名的插件被跳过。"""
    with _lock:
        algs = {a.id: a for a in BUILTINS}
        plugins = _scan()
        skipped = [{"file": p.name, "error": e} for p, e in _skipped.items()]
        for alg in plugins + list(_extra.values()):
            if alg.id in algs:
                skipped.append({"file": alg.source or "(代码注册)", "error": f"算法 id「{alg.id}」已被占用"})
                LOG.warning("跳过算法 %s（来自 %s）：id 重复", alg.id, alg.source)
                continue
            algs[alg.id] = alg
        return algs, skipped


def snapshot() -> tuple[list[Algorithm], list[dict]]:
    algs, skipped = _collect()
    return list(algs.values()), skipped


def all_algorithms() -> list[Algorithm]:
    algs, _ = _collect()
    return list(algs.values())


def skipped_plugins() -> list[dict]:
    return _collect()[1]


def ids() -> list[str]:
    return [a.id for a in all_algorithms()]


def get(algo_id: str) -> Algorithm:
    algs, _ = _collect()
    if algo_id not in algs:
        raise KeyError(f"未知算法「{algo_id}」，可用：{'、'.join(algs)}")
    return algs[algo_id]


def label(algo_id: str) -> str:
    """结果里显示的算法名：内置沿用 app_backend.ALGOS 的名字，插件为「id 名字」。"""
    from ..app_backend import ALGOS
    if algo_id in ALGOS:
        return ALGOS[algo_id]
    try:
        return f"{algo_id} {get(algo_id).name}"
    except KeyError:
        return algo_id


def register(algorithm: Algorithm) -> Algorithm:
    """代码里直接注册（测试、临时试验）。正常接入新算法请放进插件目录。"""
    algorithm.validate()
    with _lock:
        _extra[algorithm.id] = algorithm
    return algorithm


def unregister(algo_id: str):
    with _lock:
        _extra.pop(algo_id, None)
