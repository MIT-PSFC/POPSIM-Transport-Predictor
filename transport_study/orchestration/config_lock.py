"""The config lock, config_lock.toml in every study's working dir.

It records the setup a study's results were produced under, so a later run can never mix them with another one.
The identity and locked fields (see transport_study/config.py) must match on every run.
The case-grid axes are kept current by the orchestrator as the record of the study's grid.
Orchestration fields are left out, they never change what a case produces.

The [lock] table, written last, holds the study type, a stamp, the parent's stamp,
and the code the lock was created on (code_commits).
The lock is deleted whenever models or results are cleaned and written fresh with a new stamp,
so a stamp identifies one consistent set of results.
A child study records its parent's stamp when its own lock is created (see lineage.py),
so a reset parent is caught by every descendant.
"""

import functools
import hashlib
import os
import subprocess
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path

import popsim
import toml
import transport_validation_datasets
from loguru import logger

import transport_study
from transport_study.config import ROLE_TABLES, FieldRole, StudyConfig

CONFIG_LOCK_FILENAME = "config_lock.toml"
LOCK_TABLE = "lock"
LOCK_ROLES = (FieldRole.IDENTITY, FieldRole.LOCKED, FieldRole.CASE_AXIS)
# The packages whose code a config lock records
CODE_PACKAGES = {"transport_study": transport_study, "popsim": popsim, "transport_validation_datasets": transport_validation_datasets}
# A git call answers in well under a second, the timeout only keeps a hung filesystem from stalling a study
GIT_TIMEOUT_S = 60
DIRTY_DIGEST_LENGTH = 12


@dataclass(frozen=True)
class ConfigLock:
    config: StudyConfig
    study_type: str
    stamp: str
    # The parent study's stamp when this lock was created, None without a parent
    parent_stamp: str | None
    # code_commits() when this lock was created
    code_commits: dict[str, str]


def new_stamp() -> str:
    return uuid.uuid4().hex


def _git_output(directory: Path, *args: str) -> str | None:
    """Output of a git command run in directory, None when git refuses it (no checkout there, or a path it does not track)

    A git that cannot run, or that does not answer within GIT_TIMEOUT_S, is logged and gives None too.
    """
    # No optional lock: no call writes the index of a checkout that jobs are reading
    git_env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    command = ["git", "-C", str(directory), *args]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=GIT_TIMEOUT_S, env=git_env, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        logger.warning(f"{' '.join(command)} did not run: {error!r}")
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _uncommitted_digest(package_dir: Path) -> str | None:
    """Digest of the uncommitted code under package_dir, None when there is none, and "unknown" when git does not answer

    Covers the changes to tracked files against HEAD, and the name and content of every file git neither tracks nor ignores.
    """
    tracked_changes = _git_output(package_dir, "diff", "HEAD", "--", ".")
    untracked_listing = _git_output(package_dir, "ls-files", "--others", "--exclude-standard", "-z", "--", ".")
    if tracked_changes is None or untracked_listing is None:
        return "unknown"
    untracked_names = sorted(name for name in untracked_listing.split("\0") if name)
    if not tracked_changes and not untracked_names:
        return None
    digest = hashlib.sha1(tracked_changes.encode())
    for name in untracked_names:
        digest.update(name.encode())
        untracked_path = package_dir / name
        digest.update(untracked_path.read_bytes())
    return digest.hexdigest()[:DIRTY_DIGEST_LENGTH]


@functools.cache
def code_commits() -> dict[str, str]:
    """Commit of the git checkout each of the CODE_PACKAGES is imported from, read once per process

    Uncommitted code under the package directory adds +dirty.<digest> (_uncommitted_digest),
    so two states of one checkout read the same only when their code is the same.
    A package git does not track has no entry: one imported from outside a checkout, or a copy in an ignored directory of one.
    """
    commits = {}
    for name, package in CODE_PACKAGES.items():
        package_file = package.__file__
        assert package_file is not None
        package_dir = Path(package_file).parent
        if _git_output(package_dir, "ls-files", "--error-unmatch", "__init__.py") is None:
            continue
        head_output = _git_output(package_dir, "rev-parse", "HEAD")
        if head_output is None:
            continue
        head = head_output.strip()
        digest = _uncommitted_digest(package_dir)
        commits[name] = head if digest is None else f"{head}+dirty.{digest}"
    return commits


def config_from_lock_data(current_config: StudyConfig, data: dict) -> StudyConfig:
    """A config of current_config's class from the tables of a config lock.

    Unlike from_toml it reads the [datasets] paths alone, without PTPS_DATASET_PATHS,
    so a comparison sees exactly the devices the lock recorded.
    The lock records no orchestration fields, so they come from current_config,
    and the lock's config validates exactly when current_config does, whatever the environment holds.
    Fields the class no longer has are dropped with a warning,
    so removing a config field never makes every existing lock unreadable.
    """
    config_cls = type(current_config)
    data = dict(data)
    datasets = dict(data.pop("datasets", {}))
    target_device = datasets.pop("target", None)
    entries = {}
    for name, value in data.items():
        if name in ROLE_TABLES.values():
            entries.update(value)
        else:
            entries[name] = value
    unknown = sorted(name for name in entries if name not in config_cls.model_fields)
    if unknown:
        logger.warning(f"Ignoring config lock fields {config_cls.__qualname__} no longer has: {unknown}")
    kwargs = {name: value for name, value in entries.items() if name in config_cls.model_fields}
    orchestration = {name: getattr(current_config, name) for name in config_cls.fields_with_role(FieldRole.ORCHESTRATION)}
    dataset_paths = {device: Path(path) for device, path in datasets.items()}
    return config_cls(**kwargs, **orchestration, dataset_paths=dataset_paths, target_device=target_device)


def read_config_lock(path: Path, current_config: StudyConfig, study_type: str) -> ConfigLock:
    """The config lock at path, its config built by config_from_lock_data.

    A lock of another study type raises before its config is built, its fields would not validate.
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    lock_table = data.pop(LOCK_TABLE, None)
    if lock_table is None or "code_commits" not in lock_table:
        raise RuntimeError(
            f"Config lock {path} has no [{LOCK_TABLE}] table with code_commits. "
            "Start the study over with clean_models, or with reset_study for a parallel study."
        )
    if lock_table["study_type"] != study_type:
        raise RuntimeError(
            f"{path} is the config lock of a {lock_table['study_type']} study, not of a {study_type} study.\n"
            "A study only works in, and borrows from, studies of its own type."
        )
    lock_config = config_from_lock_data(current_config, data)
    return ConfigLock(
        config=lock_config,
        study_type=lock_table["study_type"],
        stamp=lock_table["stamp"],
        parent_stamp=lock_table.get("parent_stamp"),
        code_commits=lock_table["code_commits"],
    )


def write_config_lock(path: Path, lock: ConfigLock) -> None:
    """Write the lock through a uniquely named temporary file, so a concurrent reader never sees a partial lock."""
    lock_data = lock.config.toml_data(LOCK_ROLES)
    lock_data[LOCK_TABLE] = {"study_type": lock.study_type, "stamp": lock.stamp, "code_commits": dict(lock.code_commits)}
    if lock.parent_stamp is not None:
        lock_data[LOCK_TABLE]["parent_stamp"] = lock.parent_stamp
    write_toml_atomic(path, lock_data)


def write_toml_atomic(path: Path, data: dict) -> None:
    """Write data through a uniquely named temporary file, so a concurrent reader never sees a partial file."""
    tmp_path = path.with_name(f"{path.name}.{new_stamp()}.tmp")
    with open(tmp_path, "w") as f:
        toml.dump(data, f)
    tmp_path.replace(path)
