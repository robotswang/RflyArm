"""Local action scripts, ROS 2 projects and per-run source and result archives."""

import ast
from contextlib import ExitStack
from datetime import datetime
from functools import wraps
import hashlib
import json
from pathlib import Path
import re
import secrets
import stat
import tempfile
import threading
import unicodedata

from rflyarm.agent.plan import validate_steps

MAX_SCRIPT = 8192
MAX_RESULT = 512 * 1024
MAX_PROJECT = 256 * 1024
MAX_OUTPUT = 32 * 1024 * 1024
SOURCE_DIRS = ("src", "config")
SOURCE_EXT = set("py yaml yml json txt xml cfg md rviz".split())
OUTPUT_EXT = set("png jpg jpeg pgm csv yaml yml json txt npy npz pcd ply log pdf bin db3".split())
_LOCK = threading.RLock()
TEMPLATE = "takeoff()\nmove_to(x=0, y=0, z=1.25)\nhold(seconds=1)\n"
RUN_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9]{6}-[a-f0-9]{6}")
STATUSES = ("completed", "failed", "cancelled")


def _script_bytes(script):
    if not isinstance(script, str):
        raise ValueError("请输入实验脚本")
    data = script.encode()
    if len(data) > MAX_SCRIPT:
        raise ValueError("实验脚本不能超过 8192 字节")
    return data


def parse_script(script, *, active: bool) -> list[dict]:
    _script_bytes(script)
    try:
        tree = ast.parse(script)
    except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
        line = getattr(exc, "lineno", None) or 1
        raise ValueError(f"脚本第 {line} 行语法错误") from None
    steps = []
    for stmt in tree.body:
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            raise ValueError(f"脚本第 {stmt.lineno} 行仅支持动作调用，请使用具名参数")
        step = {"action": call.func.id}
        for kw in call.keywords:
            node = kw.value
            sign = 1
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                sign = -1 if isinstance(node.op, ast.USub) else 1
                node = node.operand
            if not kw.arg or kw.arg in step:
                raise ValueError(f"脚本第 {kw.lineno} 行参数重复或无效")
            if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
                raise ValueError(f"脚本第 {kw.lineno} 行参数必须是数字")
            step[kw.arg] = sign * node.value
        steps.append(step)
    return validate_steps(steps, active=active)


def _name(name):
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[\w-]{1,64}", name)
        or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]", name, re.I)
    ):
        raise ValueError("实验名限 1 至 64 个中文、字母、数字、下划线或短横线，请避开系统保留名")
    return name


def _check(path, *, directory=True):
    # lstat checks each component, including Windows junctions, without following links.
    info = path.lstat()
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("实验目录不允许使用链接")
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("实验目录无效或使用了链接")
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("实验文件无效或使用了链接")
    return path


def _read_bytes(path, limit):
    with _check(path, directory=False).open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("实验文件过大")
    return data


def _read(path, limit):
    return _read_bytes(path, limit).decode("utf-8")


def _filename(name, extensions):
    return (
        isinstance(name, str)
        and bool(re.fullmatch(r"[\w-]+(?:\.[\w-]+)+", name))
        and len(name.encode()) <= 128
        and name.rsplit(".", 1)[-1].lower() in extensions
        and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]", name.split(".")[0], re.I)
    )


def valid_artifact(name) -> bool:
    return _filename(name, OUTPUT_EXT)


def _source(name):
    if not isinstance(name, str):
        return False
    folder, _, file = name.partition("/")
    return name in ("main.py", "README.md") or (
        folder in SOURCE_DIRS and _filename(file, SOURCE_EXT)
    )


def _unique_names(names, valid):
    if not all(map(valid, names)) or len({unicodedata.normalize("NFC", n).casefold() for n in names}) != len(names):
        raise ValueError("文件名无效或重复，请检查文件路径和类型")


def _project_data(name, files):
    if not isinstance(files, dict) or "main.py" not in files or len(files) > 32:
        raise ValueError("项目必须包含 main.py，文件总数不能超过 32")
    _unique_names(files, _source)
    if not all(isinstance(text, str) and "\x00" not in text for text in files.values()):
        raise ValueError("项目文件必须为 UTF-8 文本")
    if sum(len(text.encode()) for text in files.values()) > MAX_PROJECT:
        raise ValueError("项目文件总大小不能超过 256 KiB")
    revision = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(name=name, kind="ros2", files=files, revision=revision)


def proposed_files(snapshot, changes):
    """Validate an in-memory proposal with the same limits as a saved project."""
    original = snapshot["files"]
    if not isinstance(changes, dict) or any(
        not isinstance(text, str) or (not text.strip() and original.get(key, "").strip())
        for key, text in changes.items()
    ):
        raise ValueError("项目建议包含无效内容或试图清空文件，已保留原项目")
    merged = {**original, **changes}
    _project_data(snapshot["name"], merged)
    return merged


def _read_sources(project):
    files = {}
    remaining = MAX_PROJECT
    for folder in ("", *SOURCE_DIRS):
        for path in _check(project / folder).iterdir():
            key = path.relative_to(project).as_posix()
            if _source(key):
                if len(files) >= 32:
                    raise ValueError("项目文件总数不能超过 32")
                data = _read_bytes(path, remaining)
                remaining -= len(data)
                files[key] = data.decode("utf-8")
    return files


def _write_sources(directory, files):
    for folder in SOURCE_DIRS:
        (directory / folder).mkdir(parents=True)
    for key, text in files.items():
        (directory / key).write_bytes(text.encode())


def _storage(method):
    @wraps(method)
    def wrapped(*args, **kwargs):
        try:
            with _LOCK:
                return method(*args, **kwargs)
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("无法读写实验文件，请检查目录、内容和权限") from exc

    return wrapped


class ExperimentStore:
    """Serialize local edits and reject stale browser revisions."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _project(self, name):
        return _check(_check(self.root) / _name(name))

    def _is_ros2(self, name):
        project = self._project(name)
        try:
            _check(project / "experiment.py", directory=False)
        except FileNotFoundError:
            _check(project / "main.py", directory=False)
            return True
        return False

    @_storage
    def names(self):
        if not self.root.exists():
            return []
        names = []
        for path in _check(self.root).iterdir():
            try:
                self._is_ros2(path.name)
            except (OSError, ValueError):
                continue
            names.append(path.name)
        return sorted(names)

    def _create(self, name, files=None):
        project = self.root / _name(name)
        self.root.mkdir(exist_ok=True)
        _check(self.root)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".new-") as staging:
            temp = Path(staging)
            (temp / "runs").mkdir()
            if files is None:
                (temp / "experiment.py").write_bytes(TEMPLATE.encode())
            else:
                _write_sources(temp, files)
            if project.exists() or project.is_symlink():
                raise ValueError("实验名已存在，请更换名称或打开已有实验")
            temp.rename(project)
        return self.open(name)

    @_storage
    def create(self, name):
        return self._create(name)

    @_storage
    def create_project(self, name, files):
        _project_data(name, files)
        return self._create(name, files)

    def _draft(self, name):
        if self._is_ros2(name):
            return _project_data(name, _read_sources(self._project(name)))
        script = _read(self._project(name) / "experiment.py", MAX_SCRIPT)
        return dict(name=name, script=script, revision=hashlib.sha256(script.encode()).hexdigest())

    @_storage
    def snapshot(self, name, revision):
        draft = self._draft(name)
        if "script" not in draft or revision != draft["revision"]:
            raise ValueError("脚本已更改，请重新打开实验")
        return draft

    @_storage
    def project_snapshot(self, name, revision):
        draft = self._draft(name)
        if draft.get("kind") != "ros2" or revision != draft["revision"]:
            raise ValueError("项目已更改，请重新打开实验")
        return draft

    @_storage
    def open(self, name):
        draft = self._draft(name)
        runs = []
        for path in sorted(_check(self._project(name) / "runs").iterdir(), reverse=True):
            if not RUN_ID.fullmatch(path.name):
                continue
            try:
                data = self._result(name, path.name)
            except (ValueError, OSError, RecursionError):
                continue  # One damaged archive must not block editing the current draft.
            runs.append(dict(id=path.name, status=data["status"]))
        return dict(**draft, runs=runs)

    @_storage
    def save(self, name, script, revision):
        data = _script_bytes(script)
        self.snapshot(name, revision)
        project = self._project(name)
        _check(project / "runs")
        with tempfile.TemporaryDirectory(dir=project) as staging:
            temp = Path(staging) / "experiment.py"
            temp.write_bytes(data)
            temp.replace(project / "experiment.py")
        return self.open(name)

    @_storage
    def save_project(self, name, files, revision):
        _project_data(name, files)
        project = self._project(name)
        _check(project / "runs")
        # Stage all writes first. Move only changed, previously managed files to
        # a rollback area, leaving runs and any unrelated local files in place.
        with tempfile.TemporaryDirectory(dir=project) as staging, ExitStack() as rollback:
            temp = Path(staging)
            _write_sources(temp, files)
            old = self.project_snapshot(name, revision)["files"]
            for index, (key, text) in enumerate(old.items()):
                if files.get(key) != text:
                    backup = (project / key).rename(temp / str(index))
                    rollback.callback(backup.rename, project / key)
            for key, text in files.items():
                if old.get(key) != text:
                    path = project / key
                    if path.exists() or path.is_symlink():
                        raise ValueError("目标文件已存在，请重新打开实验")
                    (temp / key).rename(path)
                    rollback.callback(path.unlink)
            updated = self.open(name)
            rollback.pop_all()
        return updated

    @_storage
    def record(self, snapshot, *, status, steps, result, logs, error):
        return self._record(snapshot, status, result, logs, error, steps=steps)

    @_storage
    def record_project(self, snapshot, *, status, result, logs, error, artifacts):
        if snapshot != _project_data(snapshot["name"], snapshot["files"]):
            raise ValueError("项目快照已更改")
        if not isinstance(artifacts, dict) or not all(isinstance(v, bytes) for v in artifacts.values()):
            raise ValueError("项目输出文件无效")
        _unique_names(artifacts, valid_artifact)
        if sum(map(len, artifacts.values())) > MAX_OUTPUT:
            raise ValueError("输出文件总大小不能超过 32 MiB")
        return self._record(snapshot, status, result, logs, error, artifacts=artifacts)

    def _record(self, snapshot, status, result, logs, error, *, steps=None, artifacts=None):
        if status not in STATUSES:
            raise ValueError("无效的实验状态")
        runs = _check(self._project(snapshot["name"]) / "runs")
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f-") + secrets.token_hex(3)
        record = dict(
            id=run_id, name=snapshot["name"], revision=snapshot["revision"], status=status,
            result=result, logs=list(logs), error=error,
        )
        if artifacts is None:
            record.update(steps=steps)
        else:
            record.update(kind="ros2", artifacts=sorted(artifacts))
        data = json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
        if len(data) > MAX_RESULT:
            raise ValueError("实验结果过大")
        with tempfile.TemporaryDirectory(dir=runs) as staging:
            directory = Path(staging)
            if artifacts is None:
                (directory / "experiment.py").write_bytes(_script_bytes(snapshot["script"]))
            else:
                _write_sources(directory / "source", snapshot["files"])
                (directory / "output").mkdir()
                for file, content in artifacts.items():
                    (directory / "output" / file).write_bytes(content)
            (directory / "result.json").write_bytes(data)
            directory.rename(runs / run_id)
        return run_id

    def _result(self, name, run_id):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ValueError("无效的实验记录编号")
        path = _check(_check(self._project(name) / "runs") / run_id)
        data = json.loads(_read(path / "result.json", MAX_RESULT))
        # Reject non-finite numbers, including overflow such as 1e500, before serving.
        json.dumps(data, allow_nan=False)
        if not isinstance(data, dict) or data.get("id") != run_id or data.get("status") not in STATUSES:
            raise ValueError("实验记录无效")
        if data.get("kind") == "ros2":
            if not isinstance(data.get("artifacts"), list):
                raise ValueError("输出文件清单无效")
            _unique_names(data["artifacts"], valid_artifact)
        return data

    @_storage
    def read_result(self, name, run_id):
        data = self._result(name, run_id)
        path = self.root / name / "runs" / run_id
        if data.get("kind") == "ros2":
            source = _project_data(name, _read_sources(path / "source"))
            if source["revision"] != data.get("revision"):
                raise ValueError("项目源码快照已损坏")
            return dict(data, files=source["files"])
        script = _read(path / "experiment.py", MAX_SCRIPT)
        if hashlib.sha256(script.encode()).hexdigest() != data.get("revision"):
            raise ValueError("实验脚本快照已损坏")
        return dict(data, script=script)

    @_storage
    def read_artifact(self, name, run_id, file):
        data = self._result(name, run_id)
        if data.get("kind") != "ros2" or not valid_artifact(file) or file not in data["artifacts"]:
            raise ValueError("输出文件不存在")
        directory = _check(self.root / name / "runs" / run_id / "output")
        return _read_bytes(directory / file, MAX_OUTPUT)
