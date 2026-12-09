"""Serial runs of the cases of a real study, for the tests that train one."""

from transport_study.config import config
from transport_study.orchestration.study import Study


def run_case_seeds(study: Study, case: Study.Case) -> None:
    """Run every seed of a case and merge them, as the serial orchestrator does.

    Its prereqs without a result go first, then every seed through run_case,
    which writes the tuned config of a hyperparam case before training (the anchor terms read those of the submodules),
    then the seed merge into the result file.
    A seed of a case merged before trains nothing, run_case tests its kept best checkpoint again.
    """
    for prereq in case.prereqs or []:
        if not study.result_path(prereq).exists():
            run_case_seeds(study, prereq)
    for seed in range(config.num_seeds):
        study.run_case(case, seed, skip_tuning=True, enable_parallelism=False)
    study.merge_seed_results(case)
