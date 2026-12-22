"""Run the orchestrator job script against fake SLURM commands and a fake study module"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ORCHESTRATOR_SCRIPT = Path(__file__).parents[2] / "orchestration" / "orchestrator.sh"
STUDY_NAME = "fake_study"
WAIT_S = 20

# Logs its arguments, and refuses the first SBATCH_REFUSALS submissions
FAKE_SBATCH = """#!/bin/bash
echo "sbatch $*" >> "$CALL_LOG"
[ "$(grep -c '^sbatch' "$CALL_LOG")" -gt "${SBATCH_REFUSALS:-0}" ] && echo 8
"""
FAKE_SCANCEL = """#!/bin/bash
echo "scancel $*" >> "$CALL_LOG"
"""
# Prints the comma-separated LAST_JOB_STATES one per call, then holds the last one
FAKE_SACCT = """#!/bin/bash
echo "sacct $*" >> "$CALL_LOG"
IFS=, read -r -a states <<< "$LAST_JOB_STATES"
position=$(($(grep -c '^sacct' "$CALL_LOG") - 1))
last=$((${#states[@]} - 1))
echo "${states[$((position < last ? position : last))]}"
"""
FAKE_STUDY_MODULE = """
import os, sys, time
from pathlib import Path
with open(os.environ["CALL_LOG"], "a") as call_log:
    call_log.write("driver\\n")
if os.environ["DRIVER_BEHAVIOR"] == "complete":
    Path(os.environ["COMPLETE_PATH"]).touch()
elif os.environ["DRIVER_BEHAVIOR"] == "fail":
    sys.exit(1)
else:
    time.sleep(60)
"""


@pytest.fixture
def start_orchestrator(tmp_path):
    """Start an orchestrator of the fake study in a process, its environment extended by the given variables"""
    command_dir = tmp_path / "bin"
    command_dir.mkdir()
    for name, script in {"sbatch": FAKE_SBATCH, "scancel": FAKE_SCANCEL, "sacct": FAKE_SACCT}.items():
        command_path = command_dir / name
        command_path.write_text(script)
        command_path.chmod(0o755)
    (command_dir / "python").symlink_to(sys.executable)

    result_dir = tmp_path / "working_dirs" / STUDY_NAME / "results"
    result_dir.mkdir(parents=True)
    (tmp_path / "study.py").write_text(FAKE_STUDY_MODULE)
    (tmp_path / f"{STUDY_NAME}.toml").write_text(f'study_name = "{STUDY_NAME}"\n')
    wrapper_path = tmp_path / f"{STUDY_NAME}.sh"
    wrapper_path.write_text(f'REPO="{tmp_path}"\nSTUDY_PATH="{STUDY_NAME}"\nSTUDY_MODULE="study.py"\nsource "{ORCHESTRATOR_SCRIPT}"\n')

    def start(**variables: str) -> subprocess.Popen:
        environment = {
            **os.environ,
            "PATH": f"{command_dir}:{os.environ['PATH']}",
            "PTPS_WORKING_DIR_BASE": str(tmp_path / "working_dirs"),
            "SUBMITTED_BY_ORCHESTRATOR": "",
            "SLURM_JOB_ID": "7",
            "SLURM_RETRY_WAIT_S": "0",
            "DRIVER_RETRY_WAIT_S": "0",
            "PARENT_LOCK_WAIT_S": "0",
            "CALL_LOG": str(tmp_path / "calls.log"),
            "COMPLETE_PATH": str(result_dir / "study_complete"),
            **variables,
        }
        return subprocess.Popen(["bash", wrapper_path], env=environment, stdout=subprocess.PIPE, text=True)

    return start


def _calls(tmp_path: Path) -> list[str]:
    call_log = tmp_path / "calls.log"
    return call_log.read_text().splitlines() if call_log.exists() else []


def _call_names(tmp_path: Path) -> list[str]:
    return [call.split()[0] for call in _calls(tmp_path)]


def _write_state(tmp_path: Path, driver_failures: int) -> None:
    """Write the files job 6 of the fake study left for its successor"""
    study_dir = tmp_path / "working_dirs" / STUDY_NAME
    (study_dir / "orchestrator_job").write_text("6\n")
    (study_dir / "driver_failures").write_text(f"{driver_failures}\n")


def _driver_failures(tmp_path: Path) -> int:
    return int((tmp_path / "working_dirs" / STUDY_NAME / "driver_failures").read_text())


def _signal_once_driver_runs(process: subprocess.Popen, tmp_path: Path) -> None:
    deadline = time.monotonic() + WAIT_S
    while "driver" not in _call_names(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.05)
    process.send_signal(signal.SIGUSR1)


def test_complete_study_cancels_successor_queued_before_driver(start_orchestrator, tmp_path):
    process = start_orchestrator(DRIVER_BEHAVIOR="complete")
    assert process.wait(WAIT_S) == 0
    assert _call_names(tmp_path) == ["sbatch", "driver", "scancel"]
    assert _calls(tmp_path)[-1] == "scancel 8"


def test_driver_starts_only_with_successor_in_queue(start_orchestrator, tmp_path):
    process = start_orchestrator(DRIVER_BEHAVIOR="complete", SBATCH_REFUSALS="2")
    assert process.wait(WAIT_S) == 0
    assert _call_names(tmp_path) == ["sbatch", "sbatch", "sbatch", "driver", "scancel"]


def test_failed_driver_leaves_successor_and_count(start_orchestrator, tmp_path):
    _write_state(tmp_path, driver_failures=1)
    process = start_orchestrator(DRIVER_BEHAVIOR="fail", SUBMITTED_BY_ORCHESTRATOR="1", LAST_JOB_STATES="FAILED")
    assert process.wait(WAIT_S) == 1
    assert _call_names(tmp_path) == ["sbatch", "sacct", "driver"]
    assert _driver_failures(tmp_path) == 2


def test_third_failure_in_row_stops_study(start_orchestrator, tmp_path):
    _write_state(tmp_path, driver_failures=2)
    process = start_orchestrator(DRIVER_BEHAVIOR="fail", SUBMITTED_BY_ORCHESTRATOR="1", LAST_JOB_STATES="FAILED")
    output, _ = process.communicate(timeout=WAIT_S)
    assert process.returncode == 1
    assert "STUDY STOPPED" in output
    assert _call_names(tmp_path) == ["sbatch", "sacct", "driver", "scancel"]


def test_only_submission_by_hand_restarts_stopped_study(start_orchestrator, tmp_path):
    _write_state(tmp_path, driver_failures=3)
    successor = start_orchestrator(DRIVER_BEHAVIOR="complete", SUBMITTED_BY_ORCHESTRATOR="1")
    assert successor.wait(WAIT_S) == 0
    assert _calls(tmp_path) == []
    by_hand = start_orchestrator(DRIVER_BEHAVIOR="fail")
    assert by_hand.wait(WAIT_S) == 1
    assert _call_names(tmp_path) == ["sbatch", "driver"]
    assert _driver_failures(tmp_path) == 1


@pytest.mark.parametrize(
    ("last_job_states", "continues"),
    [
        ("FAILED", True),
        ("NODE_FAIL", True),
        ("CANCELLED by 0", True),
        (f"CANCELLED by {os.getuid()}", False),
        # Accounting behind the queue
        (f",RUNNING,CANCELLED by {os.getuid()}", False),
        ("RUNNING", True),
    ],
)
def test_successor_continues_unless_user_cancelled_last_job(start_orchestrator, tmp_path, last_job_states, continues):
    _write_state(tmp_path, driver_failures=0)
    process = start_orchestrator(DRIVER_BEHAVIOR="complete", SUBMITTED_BY_ORCHESTRATOR="1", LAST_JOB_STATES=last_job_states)
    assert process.wait(WAIT_S) == 0
    assert ("driver" in _call_names(tmp_path)) == continues
    assert _calls(tmp_path)[-1] == "scancel 8"


def test_time_limit_signal_stops_driver_and_keeps_successor(start_orchestrator, tmp_path):
    _write_state(tmp_path, driver_failures=2)
    process = start_orchestrator(DRIVER_BEHAVIOR="run", SUBMITTED_BY_ORCHESTRATOR="1", LAST_JOB_STATES="FAILED")
    _signal_once_driver_runs(process, tmp_path)
    assert process.wait(WAIT_S) == 0
    assert _call_names(tmp_path) == ["sbatch", "sacct", "driver"]
    assert _driver_failures(tmp_path) == 0


def test_missing_parent_lock_ends_chain(start_orchestrator, tmp_path):
    study_config = tmp_path / f"{STUDY_NAME}.toml"
    study_config.write_text(f'study_name = "{STUDY_NAME}"\nparent_study = "fake_parent"\n')
    process = start_orchestrator(DRIVER_BEHAVIOR="complete")
    assert process.wait(WAIT_S) == 1
    assert _call_names(tmp_path) == ["sbatch", "scancel"]
