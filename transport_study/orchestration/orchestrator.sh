# Orchestrator job of a study, sourced by the SLURM wrapper of the study.
#
# A wrapper is one file with three roles:
#   sbatch <wrapper>            orchestrator batch job, which keeps itself alive until the study is complete
#   bash   <wrapper> --driver   run the study in this shell
#   bash   <wrapper> --reset    start the study over (Study.reset_study)
#
# The wrapper holds the #SBATCH header and exports the environment of the study,
# PTPS_WORKING_DIR_BASE included, which the study and this file both read, then sets
#   REPO            root of this repository
#   STUDY_PATH      path of the study files from REPO, without the .sh and .toml endings
#   STUDY_MODULE    path of the study module from REPO
# and sources this file. Its header needs
#   #SBATCH -J <study name>_orchestrator
#   #SBATCH --dependency=singleton      one orchestrator of a study runs at a time
#   #SBATCH --no-requeue                SLURM restarts no orchestrator by itself, the successor does it
#   #SBATCH --signal=B:USR1@900         the driver stops before the time limit
#
# Every orchestrator queues its successor before it waits for anything or starts its driver.
# The singleton dependency holds the successor until this job has ended, whatever ended it:
# the time limit, a node failure, or a SIGKILL that leaves this script no time to react.
# The successor resumes the study from its state on disk.
# Four things end the chain: a complete study, MAX_DRIVER_FAILURES failures of the driver in a row,
# an orchestrator the user cancelled with scancel, and a parent study without a config lock.
#
# Two files in the working dir tell a successor how the job before it ended, and a submission by hand clears them:
#   orchestrator_job   job id of the last orchestrator that ran
#   driver_failures    failures of the driver in a row, where a driver stopped at the time limit sets it back to 0

set -u

MAX_DRIVER_FAILURES=3
DRIVER_RETRY_WAIT_S="${DRIVER_RETRY_WAIT_S:-600}"
SLURM_RETRY_WAIT_S="${SLURM_RETRY_WAIT_S:-60}"
ACCOUNTING_TRIES=10
PARENT_LOCK_WAIT_S="${PARENT_LOCK_WAIT_S:-7200}"

STUDY_NAME=$(basename "$STUDY_PATH")
STUDY_CONFIG="$STUDY_PATH.toml"
STUDY_WRAPPER="$REPO/$STUDY_PATH.sh"
STUDY_DIR="$PTPS_WORKING_DIR_BASE/$STUDY_NAME"
STUDY_COMPLETE_PATH="$STUDY_DIR/results/study_complete"
LAST_JOB_PATH="$STUDY_DIR/orchestrator_job"
DRIVER_FAILURES_PATH="$STUDY_DIR/driver_failures"
# Set by the orchestrator that submitted this one
SUBMITTED_BY_ORCHESTRATOR="${SUBMITTED_BY_ORCHESTRATOR:-}"
SUCCESSOR_JOB=""
DRIVER_PID=""

_log() {
    echo "ORCHESTRATOR: $*"
}

# Replaces the calling shell, so a signal to it reaches the driver
_exec_driver() {
    exec python "$STUDY_MODULE" run_study \
        --config "$STUDY_CONFIG" \
        --enable_parallelism True \
        --skip_tuning False \
        --skip_visualization False \
        --clean_models False \
        --clean_results False \
        --clean_figures False
}

# Tries until sbatch succeeds. A submission that timed out but was accepted leaves a second successor,
# which the singleton dependency holds behind the first
_submit_successor() {
    until SUCCESSOR_JOB=$(sbatch --parsable --export=ALL,SUBMITTED_BY_ORCHESTRATOR=1 "$STUDY_WRAPPER"); do
        _log "sbatch refused the successor, trying again in ${SLURM_RETRY_WAIT_S}s"
        sleep "$SLURM_RETRY_WAIT_S"
    done
    # sbatch prints <job id>;<cluster> on a federated cluster
    SUCCESSOR_JOB="${SUCCESSOR_JOB%%;*}"
    _log "successor $SUCCESSOR_JOB is in the queue"
}

# End the chain. A successor this cannot cancel comes to the same end by itself
_end_chain() {
    local exit_code="$1"
    scancel "$SUCCESSOR_JOB"
    exit "$exit_code"
}

# A child study cannot start before its parent has written its config lock
_wait_for_parent_lock() {
    local parent_study lock_path
    local waited_s=0
    parent_study=$(sed -n 's/^parent_study *= *"\(.*\)".*/\1/p' "$STUDY_CONFIG")
    if [ -z "$parent_study" ]; then
        return
    fi
    lock_path="$PTPS_WORKING_DIR_BASE/$parent_study/config_lock.toml"
    until [ -f "$lock_path" ]; do
        if [ "$waited_s" -ge "$PARENT_LOCK_WAIT_S" ]; then
            _log "no parent lock at $lock_path after ${waited_s}s, not starting"
            _end_chain 1
        fi
        sleep 30
        waited_s=$((waited_s + 30))
    done
}

# Accounting can still show a job that has ended as running, or not answer at all
_ended_job_state() {
    local job_id="$1"
    local attempt state
    for attempt in $(seq "$ACCOUNTING_TRIES"); do
        state=$(sacct -j "$job_id" -X -n -P -o State)
        case "$state" in
            "" | PENDING | RUNNING | COMPLETING) sleep "$SLURM_RETRY_WAIT_S" ;;
            *) break ;;
        esac
    done
    echo "$state"
}

# Exit when the study is complete or stopped, read from disk
_exit_if_study_ended() {
    local driver_failures
    if [ -f "$STUDY_COMPLETE_PATH" ]; then
        _log "the study is complete, nothing to do"
        exit 0
    fi
    driver_failures=$(cat "$DRIVER_FAILURES_PATH")
    if [ "$driver_failures" -ge "$MAX_DRIVER_FAILURES" ]; then
        _log "the driver failed $driver_failures times in a row, so the study stays stopped"
        exit 0
    fi
}

# A job cancelled by an administrator names another user, and the study goes on
_end_chain_if_user_cancelled() {
    local last_job="$1"
    local last_job_state
    last_job_state=$(_ended_job_state "$last_job")
    _log "the orchestrator before this one, job $last_job, ended as ${last_job_state:-unknown}"
    if [ "$last_job_state" = "CANCELLED by $UID" ]; then
        _log "it was cancelled, so the study stays stopped. Submit $STUDY_WRAPPER to continue it"
        _end_chain 0
    fi
}

_stop_at_time_limit() {
    _log "time limit approaching, stopping, the successor takes over"
    if [ -n "$DRIVER_PID" ]; then
        kill "$DRIVER_PID"
        wait "$DRIVER_PID"
        echo 0 > "$DRIVER_FAILURES_PATH"
    fi
    exit 0
}

_run_orchestrator() {
    local driver_exit_code driver_failures
    local last_job=""

    _log "job $SLURM_JOB_ID on $(hostname)"
    if [ -n "$SUBMITTED_BY_ORCHESTRATOR" ]; then
        _exit_if_study_ended
    else
        mkdir -p "$STUDY_DIR"
        rm -f "$STUDY_COMPLETE_PATH" "$LAST_JOB_PATH"
        echo 0 > "$DRIVER_FAILURES_PATH"
    fi

    # The signal of the time limit must not end the script before the successor is in the queue
    trap '' USR1
    _submit_successor
    trap _stop_at_time_limit USR1

    # This job takes its place on disk before the check, so its successor sees a cancel during the check
    if [ -f "$LAST_JOB_PATH" ]; then
        last_job=$(cat "$LAST_JOB_PATH")
    fi
    echo "$SLURM_JOB_ID" > "$LAST_JOB_PATH"
    if [ -n "$last_job" ]; then
        _end_chain_if_user_cancelled "$last_job"
    fi

    _wait_for_parent_lock
    driver_failures=$(cat "$DRIVER_FAILURES_PATH")
    if [ "$driver_failures" -gt 0 ]; then
        _log "the driver has failed $driver_failures times in a row, starting it again in ${DRIVER_RETRY_WAIT_S}s"
        sleep "$DRIVER_RETRY_WAIT_S"
    fi

    _exec_driver &
    DRIVER_PID=$!
    wait "$DRIVER_PID"
    driver_exit_code=$?
    trap '' USR1

    if [ -f "$STUDY_COMPLETE_PATH" ]; then
        _log "the study is complete"
        _end_chain 0
    fi
    driver_failures=$((driver_failures + 1))
    echo "$driver_failures" > "$DRIVER_FAILURES_PATH"
    _log "the driver ended with exit code $driver_exit_code and the study is not complete, failure $driver_failures of $MAX_DRIVER_FAILURES in a row"
    if [ "$driver_failures" -ge "$MAX_DRIVER_FAILURES" ]; then
        _log "STUDY STOPPED. Fix the cause of the failure above, then submit $STUDY_WRAPPER"
        _end_chain 1
    fi
    exit 1
}

cd "$REPO" || exit 1
case "${1:-}" in
    --driver) _exec_driver ;;
    --reset) exec python "$STUDY_MODULE" reset_study --config "$STUDY_CONFIG" ;;
    "") _run_orchestrator ;;
    *)
        _log "unknown role $1, the roles are --driver and --reset"
        exit 1
        ;;
esac
