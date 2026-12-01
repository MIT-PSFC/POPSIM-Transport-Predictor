"""TORAX config construction for the torax-backed transport predictors."""

import copy

from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules.profile_predictor.train_configs import (
    TORAX_CONFIG_BASE,
    TORAX_TRANSPORT_BLOCKS,
)

# Solver per transport model, replacing the solver of the profile relaxation.
# Without a fixed-point iteration the transient n_e is taken at the old state,
# so the step solves n dT/dt instead of d(nT)/dt and loses -T dn/dt at any dt.
# One iteration puts the 1 ms step within 2 percent of a converged reference on all four devices.
# Pereverzev at the TORAX defaults damps shape changes by ~dt chi / a^2,
# up to 40 percent in ne over 100 ms on C-Mod and TCV, so the smooth models run without it.
# QLKNN is stiff enough that its iterations need Pereverzev to stay bounded.
# Each iteration costs about one more full step, and a second one barely helps QLKNN.
TRANSPORT_SOLVER_BLOCKS = {
    "constant": {"use_pereverzev": False, "use_fixed_point": True, "n_fixed_point_iterations": 1},
    "gyrobohm": {"use_pereverzev": False, "use_fixed_point": True, "n_fixed_point_iterations": 1},
    "qlknn": {"use_pereverzev": True, "use_fixed_point": True, "n_fixed_point_iterations": 1},
}

# How the TORAX-backed transport predictors carry state between steps:
# "rebuild" (TransportPredictorTorax) re-seeds TORAX from the stored ne / te every step,
# "carry" (TransportPredictorToraxCarry) also keeps T_i and psi, so the ion channel and the current evolve
VALID_TORAX_STATES = ("rebuild", "carry")


def make_transport_torax_config(transport_model: str) -> dict:
    """One-step TORAX config for the transport predictor.

    Reuses the TORAX skeleton and transport blocks of the profile predictor,
    with the time step calculator set to one solver step of the dataset timebase per module call.
    Angioni-Sauter neoclassical transport runs on top of the core transport model, unlike the profile relaxation.
    The current evolves (evolve_current of the shared base) with the Sauter bootstrap current,
    the carried psi persists between steps.
    """
    if transport_model not in TORAX_TRANSPORT_BLOCKS:
        raise ValueError(f"Unknown transport model '{transport_model}', valid: {sorted(TORAX_TRANSPORT_BLOCKS)}")
    torax_config = copy.deepcopy(TORAX_CONFIG_BASE)
    torax_config["transport"] = copy.deepcopy(TORAX_TRANSPORT_BLOCKS[transport_model])
    torax_config["solver"].update(TRANSPORT_SOLVER_BLOCKS[transport_model])
    # Neoclassical chi, D and V including the Ware pinch
    torax_config["neoclassical"]["transport"] = {"model_name": "angioni_sauter"}
    # psi evolves over the whole rollout, so the current profile needs the bootstrap current,
    # which can be a large share of the total in H-mode
    torax_config["neoclassical"]["bootstrap_current"] = {"model_name": "sauter"}
    torax_config["time_step_calculator"].update(
        {
            "t_initial": 0.0,
            "t_final": UNIFORM_TIMEBASE_DT,
            "dt": UNIFORM_TIMEBASE_DT,
            "min_dt": UNIFORM_TIMEBASE_DT / 10,
        }
    )
    return torax_config
