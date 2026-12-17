"""Offline tests for the console's restricted script language and experiment store."""

import json
from pathlib import Path

import pytest

from rflyarm.agent.experiments import ExperimentStore, parse_script, proposed_files, valid_artifact


def test_script_accepts_only_valid_actions_for_the_current_flight_state():
    script = """# 夹爪测试
wait(seconds=.1)
takeoff()
move_to(x=-0.5, y=+1, z=1.2)
hold(seconds=1)
gripper(value=-1)
"""
    steps = parse_script(script, active=False)
    assert [s["action"] for s in steps] == ["wait", "takeoff", "move_to", "hold", "gripper"]
    assert steps[2] == {"action": "move_to", "x": -0.5, "y": 1, "z": 1.2}
    assert parse_script("hold(seconds=1)", active=True) == [steps[3]]
    with pytest.raises(ValueError):
        parse_script("takeoff()", active=True)


@pytest.mark.parametrize(
    "script",
    [
        "", None, "takeoff(", "takeoff()\n" * 2, "takeoff()\nhold(seconds=31)",
        "hold(seconds=1)", "gripper(value=True)", "gripper(value=1e999)",
        "wait(1)", "wait(seconds=1+1)", "wait(seconds=1,seconds=1)",
        "wait(**{})", "wait(seconds=float(1))", "wait(seconds=1)\n" * 13,
        "import os", "ctl.takeoff()", "while True: takeoff()", "exec('takeoff()')",
        "x = wait(seconds=1)", "takeoff()\n#" + "测" * 3000,
    ],
)
def test_script_rejects_code_expressions_bad_parameters_and_size(script):
    with pytest.raises(ValueError):
        parse_script(script, active=False)


@pytest.fixture
def store(tmp_path):
    return ExperimentStore(tmp_path / "experiments")


@pytest.mark.parametrize("name", ["", "..", "../a", "a/b", "a\\b", "A:", "con", "LPT1", "x" * 65, None])
def test_project_paths_are_single_safe_names(store, name):
    with pytest.raises(ValueError):
        store.create(name)
    assert store.names() == []


def test_drafts_allow_partial_edits_and_detect_conflicts(store):
    original = store.create("悬停_实验-1")
    assert store.names() == [original["name"]]
    assert parse_script(original["script"], active=False)
    with pytest.raises(ValueError):
        store.create(original["name"])
    draft = store.save(original["name"], "move_to(", original["revision"])
    assert draft["revision"] != original["revision"]
    with pytest.raises(ValueError):
        store.save(original["name"], "takeoff()", original["revision"])
    with pytest.raises(ValueError):
        store.snapshot(original["name"], original["revision"])
    with pytest.raises(ValueError):
        store.save(original["name"], "测" * 3000, draft["revision"])
    assert store.open(original["name"]) == draft


def test_runs_keep_approved_script_and_outcome_across_edits_and_restarts(store):
    draft = store.create("飞行")
    snapshot = store.snapshot("飞行", draft["revision"])
    store.save("飞行", "# 新草稿", draft["revision"])
    ids = []
    for status in ("completed", "failed", "cancelled"):
        details = dict(
            status=status, steps=parse_script(snapshot["script"], active=False),
            logs=[{"text": "起飞"}], result={"duration_s": 1.2} if status == "completed" else None,
            error=None if status == "completed" else "已中止",
        )
        run_id = store.record(snapshot, **details)
        ids.append(run_id)
        path = store.root / "飞行" / "runs" / run_id
        assert (path / "experiment.py").read_text(encoding="utf-8") == draft["script"]
        assert json.loads((path / "result.json").read_bytes())["status"] == status
        reopened = ExperimentStore(store.root).read_result("飞行", run_id)
        assert reopened == dict(id=run_id, **snapshot, **details)
    current = store.open("飞行")
    assert current["script"] == "# 新草稿"
    assert {run["id"] for run in current["runs"]} == set(ids)
    with pytest.raises(ValueError):
        store.read_result("飞行", "../experiment.py")
    (path / "experiment.py").write_text("takeoff()", encoding="utf-8")
    with pytest.raises(ValueError):
        store.read_result("飞行", run_id)
    (path / "result.json").write_text("{", encoding="utf-8")
    assert len(store.open("飞行")["runs"]) == 2


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e500"])
def test_do_not_serve_corrupt_non_finite_results(store, number):
    draft = store.create("test")
    run_id = store.record(
        draft, status="completed", steps=[], result={"n": 99}, logs=[], error=None
    )
    path = store.root / "test" / "runs" / run_id / "result.json"
    data = path.read_text(encoding="utf-8").replace('"n": 99', f'"n": {number}')
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError):
        store.read_result("test", run_id)
    assert store.open("test")["runs"] == []


def test_links_cannot_redirect_drafts_or_archives(store, tmp_path):
    outside = tmp_path / "other"
    outside.mkdir()
    try:
        store.root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symbolic links requires additional Windows permissions")
    with pytest.raises(ValueError):
        store.create("test")
    assert not list(outside.iterdir())
    store.root.unlink()
    draft = store.create("test")
    (store.root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        store.open("link")
    project = store.root / "test"
    (project / "runs").rmdir()
    (project / "runs").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        store.record(draft, status="failed", steps=[], result=None, logs=[], error="failed")
    assert not list(outside.iterdir())
    other = outside / "private"
    other.write_text(draft["script"], encoding="utf-8")
    (project / "experiment.py").unlink()
    (project / "experiment.py").symlink_to(other)
    with pytest.raises(ValueError):
        store.snapshot("test", draft["revision"])
    assert store.names() == []


FILES = {
    "main.py": "from src import 飞行\n",
    "README.md": "# ROS 2 示例",
    "src/飞行.py": "import rclpy\n",
    "config/view.rviz": "Panels: []\n",
}


@pytest.mark.parametrize("changes", [
    {"../main.py": "x"}, {"runs/x.py": "x"}, {"src/../x.py": "x"},
    {"main.py": None}, {"main.py": "  "}, {"src/A.py": "", "src/a.py": ""},
    {"config/x.yaml": "x" * (256 * 1024)}, {f"src/{i}.py": "" for i in range(30)},
])
def test_model_file_proposals_use_project_limits_and_cannot_erase_files(changes):
    snapshot = {"name": "test", "files": FILES.copy()}
    with pytest.raises(ValueError):
        proposed_files(snapshot, changes)
    assert snapshot["files"] == FILES


def test_project_drafts_and_old_scripts_are_separate(store):
    old = store.create("old")
    draft = store.create_project("new", FILES)
    assert store.names() == ["new", "old"]
    assert draft["files"] == FILES and draft["kind"] == "ros2"
    with pytest.raises(ValueError):
        store.create_project("old", FILES)
    with pytest.raises(ValueError):
        store.create("new")
    with pytest.raises(ValueError):
        store.save("new", "takeoff()", draft["revision"])
    with pytest.raises(ValueError):
        store.save_project("old", FILES, old["revision"])
    project = store.root / "new"
    (project / "src" / "local.bin").write_bytes(b"user")
    (project / "notes.md").write_bytes(b"user")
    files = {"main.py": "print(1)", "config/参数.yaml": "v: 1"}
    saved = store.save_project("new", files, draft["revision"])
    assert saved["files"] == files
    assert not (project / "src" / "飞行.py").exists()
    assert (project / "src" / "local.bin").read_bytes() == b"user"
    assert (project / "notes.md").read_bytes() == b"user"
    with pytest.raises(ValueError):
        store.save_project("new", FILES, draft["revision"])
    (project / "config" / "参数.yaml").write_bytes(b"v: 2")
    with pytest.raises(ValueError):
        store.project_snapshot("new", saved["revision"])
    assert store.open("new")["files"]["config/参数.yaml"] == "v: 2"


@pytest.mark.parametrize(
    "files",
    [
        None, {}, {"main.py": 0}, {"main.py": "\0"}, {"main.py": "测" * 90000},
        {"main.py": "", **{f"src/{i}.py": "" for i in range(32)}},
        {"main.py": "", "src/A.py": "", "src/a.py": ""},
        *[{"main.py": "", key: ""} for key in (
            "src/../main.py", "src/a/b.py", "config\\a.json", "runs/x.py",
            "config/NUL.yaml", "../new.py", "/tmp/p.py", "src/a.exe", "lib.py",
        )],
    ],
)
def test_project_rejects_invalid_sources_without_partial_writes(store, files):
    with pytest.raises(ValueError):
        store.create_project("test", files)
    assert not (store.root / "test").exists()


def test_project_save_rolls_back_partial_failure(store, monkeypatch):
    draft = store.create_project("test", FILES)
    rename = Path.rename

    def fail(path, target):
        if target == store.root / "test" / "src" / "new.py":
            raise OSError("disk full")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(ValueError):
        store.save_project("test", {"main.py": "# changed", "src/new.py": ""}, draft["revision"])
    assert store.open("test") == draft


def test_project_runs_preserve_sources_and_serve_only_listed_outputs(store):
    rev = store.create_project("test", FILES)["revision"]
    snapshot = store.project_snapshot("test", rev)
    store.save_project("test", {"main.py": "# next"}, rev)
    details = dict(status="completed", result=[1, {"n": 2}], logs=["done"], error=None)
    outputs = {"地图.pgm": b"P5\n\xff", "data.csv": b"x,y"}
    run = store.record_project(snapshot, artifacts=outputs, **details)
    assert store.open("test")["runs"] == [{"id": run, "status": "completed"}]
    assert store.read_result("test", run) == dict(
        **snapshot, id=run, **details, artifacts=sorted(outputs)
    )
    path = store.root / "test" / "runs" / run
    for file, data in outputs.items():
        assert store.read_artifact("test", run, file) == data
    (path / "output" / "extra.txt").write_bytes(b"local")
    with pytest.raises(ValueError):
        store.read_artifact("test", run, "extra.txt")
    (path / "source" / "main.py").write_bytes(b"# changed")
    with pytest.raises(ValueError):
        store.read_result("test", run)
    for key in ("../result.json", "out/child.txt", "C:\\f.txt", "x.html", "aux.txt", None):
        assert not valid_artifact(key)
        with pytest.raises(ValueError):
            store.record_project(snapshot, artifacts={key: b"x"}, **details)
        with pytest.raises(ValueError):
            store.read_artifact("test", run, key)
    assert len(store.open("test")["runs"]) == 1


def test_project_rejects_linked_sources_and_outputs(store, tmp_path):
    rev = store.create_project("test", FILES)["revision"]
    run = store.record_project(
        store.project_snapshot("test", rev), status="cancelled", result=None,
        logs=[], error="aborted", artifacts={"a.txt": b"old"},
    )
    outside = tmp_path / "outside"
    outside.write_bytes(b"private")
    project = store.root / "test"
    for path in (project / "src" / "飞行.py", project / "runs" / run / "output" / "a.txt"):
        path.unlink()
        path.hardlink_to(outside)
    with pytest.raises(ValueError):
        store.read_artifact("test", run, "a.txt")
    with pytest.raises(ValueError):
        store.save_project("test", {"main.py": ""}, rev)
    assert outside.read_bytes() == b"private"
