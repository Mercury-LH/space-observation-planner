"""算法注册表、插件加载、示例插件端到端、环境因素接线。"""
import json
import textwrap

import pytest

from obsplan import algorithms, env_options
from obsplan.algorithms import registry

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from obsplan.api import create_app  # noqa: E402
from obsplan.jobs import Store  # noqa: E402
from obsplan.worker import work_one  # noqa: E402

REQUEST = {"date": "2026-07-31", "days": 1, "stations": [1, 2], "algo": "B", "tier": "fast"}


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    folder = tmp_path / "plugins"
    folder.mkdir()
    monkeypatch.setenv("OBSPLAN_PLUGIN_DIR", str(folder))
    return folder


def test_builtin_algorithms_registered():
    found = {a.id: a for a in algorithms.all_algorithms()}
    assert {"H", "E", "B"} <= set(found)
    assert all(found[i].builtin for i in "HEB")
    assert found["H"].supports_weather_aware and not found["B"].supports_weather_aware
    assert algorithms.label("H") == "H 价格协调（推荐）"
    assert "EARLIEST" not in found                       # 示例默认不加载


def test_examples_only_with_env(monkeypatch):
    monkeypatch.setenv("OBSPLAN_EXAMPLES", "1")
    assert "EARLIEST" in algorithms.ids()
    assert algorithms.label("EARLIEST").startswith("EARLIEST ")


def test_bad_plugins_skipped_good_one_loaded(plugin_dir, caplog):
    (plugin_dir / "syntax.py").write_text("def broken(:\n")
    (plugin_dir / "noimport.py").write_text("import module_that_does_not_exist\n")
    (plugin_dir / "empty.py").write_text("x = 1\n")
    (plugin_dir / "badid.py").write_text("ALGORITHM = {'id': 'lower', 'name': 'x', 'solve': lambda *a: None}\n")
    (plugin_dir / "dupe.py").write_text("ALGORITHM = {'id': 'H', 'name': 'x', 'solve': lambda *a: None}\n")
    (plugin_dir / "_hidden.py").write_text("raise RuntimeError('不应被加载')\n")
    (plugin_dir / "good.py").write_text(textwrap.dedent("""
        ALGORITHM = {'id': 'GOOD', 'name': '好插件', 'description': 'd', 'solve': lambda *a: None}
    """))
    ids = algorithms.ids()
    assert "GOOD" in ids and "lower" not in ids and ids.count("H") == 1
    skipped = {s["file"] for s in algorithms.skipped_plugins()}
    assert {"syntax.py", "noimport.py", "empty.py", "badid.py", "dupe.py"} <= skipped
    assert "_hidden.py" not in skipped


def test_api_lists_and_validates_algorithms(plugin_dir, tmp_path):
    (plugin_dir / "good.py").write_text("ALGORITHM = {'id': 'GOOD', 'name': '好插件', 'description': 'd', 'solve': lambda *a: None}\n")
    (plugin_dir / "bad.py").write_text("raise SystemExit(3)\n")
    with TestClient(create_app(tmp_path / "store")) as client:
        data = client.get("/api/algorithms").json()
        by_id = {a["id"]: a for a in data["algorithms"]}
        assert by_id["H"]["builtin"] and not by_id["GOOD"]["builtin"] and by_id["GOOD"]["description"] == "d"
        assert [s["file"] for s in data["skipped"]] == ["bad.py"]
        assert client.get("/api/config").json()["algorithms"] == [a["id"] for a in data["algorithms"]]
        ok = client.post("/api/runs", json={**REQUEST, "algo": "GOOD"}, headers={"Idempotency-Key": "plugin-ok"})
        assert ok.status_code == 202
        no = client.post("/api/runs", json={**REQUEST, "algo": "NOPE"}, headers={"Idempotency-Key": "plugin-no"})
        assert no.status_code == 422


def run_job(tmp_path, request, name="job"):
    store = Store(tmp_path / "store")
    row, _ = store.submit("owner", name, request)
    assert work_one(store)
    return store, store.get(row["id"])


@pytest.fixture(scope="module", autouse=True)
def isolated_cache(tmp_path_factory):
    import os
    old = os.environ.get("OBSPLAN_CACHE")
    yield
    if old is None:
        os.environ.pop("OBSPLAN_CACHE", None)


def test_example_plugin_end_to_end(tmp_path, monkeypatch, cfg):
    monkeypatch.setenv("OBSPLAN_EXAMPLES", "1")
    store, row = run_job(tmp_path, {**REQUEST, "algo": "EARLIEST"})
    assert row["state"] == "ready", row["error"]
    folder = store.artifact_dir(row["id"], 1)
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["algo"].startswith("EARLIEST") and summary["notes"]["plugin"]["id"] == "EARLIEST"
    assert summary["metrics"]["tasks"] > 50 and summary["notes"]["algo_check"]["removed_tasks"] == 0
    assert (folder / "submission.json").stat().st_size > 100


def test_plugin_violations_are_dropped_and_crash_is_reported(tmp_path, plugin_dir, cfg):
    (plugin_dir / "sloppy.py").write_text(textwrap.dedent("""
        import numpy as np
        from obsplan.schedule import Schedule
        def solve(pb, options, tier, progress):
            # 同一站点同一时刻放两个任务：违反站点冲突，第二个应被丢掉
            t = int(pb.t_win[pb.t_ptr[0]]) if pb.t_ptr[1] > pb.t_ptr[0] else None
            w = pb.t_win[pb.t_ptr[0]:pb.t_ptr[1]]
            return Schedule.from_cells(pb.cfg, [0, 0, 0], [0, 1, 0], [10, 10, 10], [4, 4, 4])
        ALGORITHM = {'id': 'SLOPPY', 'name': 'sloppy', 'solve': solve}
    """))
    (plugin_dir / "crash.py").write_text(textwrap.dedent("""
        def solve(pb, options, tier, progress):
            raise RuntimeError('炸了')
        ALGORITHM = {'id': 'CRASH', 'name': 'crash', 'solve': solve}
    """))
    _, row = run_job(tmp_path, {**REQUEST, "algo": "CRASH"}, "crash")
    assert row["state"] == "failed" and "算法 CRASH" in row["error"] and "炸了" in row["error"]
    _, row = run_job(tmp_path / "x", {**REQUEST, "algo": "SLOPPY"}, "sloppy")
    # 这几个任务多半不在合法窗口内：全部被丢掉时报错，而不是产出非法计划
    assert row["state"] == "failed" and "违反约束" in row["error"]


def test_environment_off_is_identical_and_dropped(tmp_path):
    base_store, base = run_job(tmp_path / "a", REQUEST, "a")
    off_store, off = run_job(tmp_path / "b", {**REQUEST}, "b")
    from obsplan.api import PlanRequest
    body = PlanRequest(**REQUEST, environment={"enabled": True, "moon": True})
    assert body.environment.moon
    assert env_options.normalize({"enabled": False, "moon": True}) is None
    assert env_options.normalize({"enabled": True}) is None
    a = (base_store.artifact_dir(base["id"], 1) / "submission.json").read_bytes()
    b = (off_store.artifact_dir(off["id"], 1) / "submission.json").read_bytes()
    assert a == b
    assert "environment" not in json.loads((base_store.artifact_dir(base["id"], 1) / "result.json").read_text())


def test_moon_environment_adds_comparison_section(tmp_path, cfg):
    request = {**REQUEST, "environment": {"enabled": True, "moon": True, "moon_sep_deg": 30.0, "brightness": True,
                                          "limiting_mag": 15.0}}
    store, row = run_job(tmp_path, request, "moon")
    assert row["state"] == "ready", row["error"]
    result = json.loads((store.artifact_dir(row["id"], 1) / "result.json").read_text())
    env = result["environment"]
    assert env["options"]["moon"] and env["planning"]["moon_avoidance_deg"] == 30.0
    report = env["report"]
    assert report["affected_tasks"]["moon"] == 0              # 规划时已避开月亮
    assert report["nominal"]["tasks"] >= report["after_moon_dim"]["tasks"]
    assert [r["label"] for r in report["summary"]["rows"]][0].startswith("标准结果")
    assert result["summary"]["config"]["moon_sep_deg"] == 30.0


def test_missing_cloud_data_gives_chinese_message(tmp_path, monkeypatch, cfg):
    for stale in __import__("pathlib").Path(cfg.cache_dir).glob("api-v3/*/*/cloud_07-31_24h_*.npz"):
        stale.unlink()                        # 上一次运行从随包文件里裁出的缓存
    monkeypatch.setenv("OBSPLAN_WEATHER_OFFLINE", "1")
    monkeypatch.setattr(env_options, "_weather_dirs", lambda cfg: [tmp_path / "nothing"])
    request = {**REQUEST, "environment": {"enabled": True, "weather_replay": True}}
    _, row = run_job(tmp_path, request, "weather")
    assert row["state"] == "failed" and "云量" in row["error"] and "Open-Meteo" in row["error"]


def test_weather_replay_uses_bundled_cloud_file_and_ignores_unsupported_aware(tmp_path, monkeypatch, cfg):
    assert (env_options.BUNDLE_DIR / "cloud_07-31_168h_2016-2025.npz").exists()
    monkeypatch.setenv("OBSPLAN_WEATHER_OFFLINE", "1")           # 不联网也能用随包云量
    monkeypatch.setattr(env_options, "_weather_dirs", lambda cfg: [env_options.BUNDLE_DIR])
    request = {**REQUEST, "environment": {"enabled": True, "weather_replay": True, "weather_aware": True}}
    store, row = run_job(tmp_path, request, "weather-ok")
    assert row["state"] == "ready", row["error"]
    result = json.loads((store.artifact_dir(row["id"], 1) / "result.json").read_text())
    env = result["environment"]
    assert env["planning"]["weather_aware"] is False and "不支持天气感知规划" in env["planning"]["note"]
    rows = env["report"]["summary"]["rows"]
    assert len(rows) == 2 and rows[1]["combined"] < rows[0]["combined"]      # 天气期望一定低于名义结果
    assert "environment" not in result["summary"]["notes"]                   # 顶层与 summary.notes 不重复存两份


def test_unsupported_weather_aware_does_not_fetch_cloud(tmp_path, monkeypatch, cfg):
    monkeypatch.setenv("OBSPLAN_WEATHER_OFFLINE", "1")
    monkeypatch.setattr(env_options, "_weather_dirs", lambda cfg: [tmp_path / "nothing"])
    request = {**REQUEST, "algo": "B", "environment": {"enabled": True, "weather_aware": True}}
    store, row = run_job(tmp_path, request, "aware-only")
    assert row["state"] == "ready", row["error"]
    result = json.loads((store.artifact_dir(row["id"], 1) / "result.json").read_text())
    assert result["environment"]["planning"]["weather_aware"] is False
    assert "不支持天气感知规划" in result["environment"]["planning"]["note"]


def test_plugin_output_guards_and_api_sanitization(tmp_path, plugin_dir, cfg):
    (plugin_dir / "bad_notes.py").write_text(textwrap.dedent("""
        from obsplan.algorithms import SolveResult
        from obsplan.schedule import Schedule
        def solve(pb, options, tier, progress):
            return SolveResult(Schedule.from_cells(pb.cfg, [], [], [], []), notes="not-a-dict")
        ALGORITHM = {'id': 'BADNOTES', 'name': 'bad notes', 'solve': solve}
    """))
    (plugin_dir / "overflow.py").write_text(textwrap.dedent("""
        from obsplan.schedule import Schedule
        def solve(pb, options, tier, progress):
            return Schedule([0], [0], [1e30], [120])
        ALGORITHM = {'id': 'OVERFLOW', 'name': 'overflow', 'solve': solve}
    """))
    _, r1 = run_job(tmp_path / "n", {**REQUEST, "algo": "BADNOTES"}, "badnotes")
    assert r1["state"] == "failed" and "notes" in r1["error"]
    _, r2 = run_job(tmp_path / "o", {**REQUEST, "algo": "OVERFLOW"}, "overflow")
    assert r2["state"] == "failed" and "格式不对" in r2["error"]
    with TestClient(create_app(tmp_path / "store")) as client:
        dirs = client.get("/api/algorithms").json()["plugin_dirs"]
        assert all(str(tmp_path) not in d for d in dirs)
    from obsplan.api import EnvironmentRequest
    req = EnvironmentRequest(enabled=True, moon=True, moon_sep_deg=30.37, limiting_mag=15.26)
    assert req.moon_sep_deg == 30.5 and req.limiting_mag == 15.5


def test_corrupted_cloud_cache_is_rebuilt(tmp_path, monkeypatch, cfg):
    from obsplan.data import load
    monkeypatch.setenv("OBSPLAN_WEATHER_OFFLINE", "1")
    monkeypatch.setattr(env_options, "_weather_dirs", lambda c: [env_options.BUNDLE_DIR])
    c = cfg.with_(days=1, cache_dir=str(tmp_path / "cache"))
    ds = load(c)
    bad = tmp_path / "cache" / "cloud_07-31_24h_2016-2025.npz"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"corrupted-not-a-zip")
    cloud = env_options.load_cloud(c, ds)
    assert cloud.ndim == 3 and cloud.shape[1] == ds.n_stations and cloud.shape[2] == 24
