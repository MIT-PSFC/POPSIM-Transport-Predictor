"""TORAX config construction for the torax-backed transport predictors."""

import copy

from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules.profile_predictor.train_configs import (
    TORAX_CONFIG_BASE,
    TORAX_TRANSPORT_BLOCKS,
)
from transport_study.modules.torax_common import DENSITY_TRANSPORT_KEY

# Solver per transport model, replacing the solver of the profile relaxation.
# Without a fixed-point iteration the transient n_e is taken at the old state,
# so the step solves n dT/dt instead of d(nT)/dt and loses -T dn/dt at any dt.
# Pereverzev at the TORAX defaults damps shape changes by ~dt chi / a^2,
# up to 40 percent in ne over 100 ms on C-Mod and TCV, so the smooth models run without it.
# QLKNN is stiff enough that its iterations need Pereverzev to stay bounded.
# Each iteration costs about one more full step, and a second one barely helps QLKNN.
# The diffusivities of gyrobohm rise with the profile gradients and an iteration takes them from its last guess,
# so where they rise steeply it can amplify cell-to-cell wiggles until the gradient of a rollout explodes.
# Two things damp the wiggles, the guess whose temperatures take a share of their update (torax_overrides.TEMPERATURE_GUESS_SHARE)
# and the smoothing of TRANSPORT_BLOCK_UPDATES.
TRANSPORT_SOLVER_BLOCKS = {
    "constant": {"use_pereverzev": False, "use_fixed_point": True, "n_fixed_point_iterations": 1},
    "gyrobohm": {"use_pereverzev": False, "use_fixed_point": True, "n_fixed_point_iterations": 1},
    "qlknn": {"use_pereverzev": True, "use_fixed_point": True, "n_fixed_point_iterations": 1},
}

# Entries of the TORAX transport block that differ from those of the profile relaxation.
# smoothing_width is the half width at half maximum [rho_norm] of the Gaussian
# TORAX smooths the diffusivities and the density pinch with
TRANSPORT_BLOCK_UPDATES = {
    "constant": {},
    "gyrobohm": {"smoothing_width": 0.06},
    "qlknn": {},
}

# The scaling laws of TransportPredictorSciMLToraxGyroBohm set the temperature at this pedestal top [rho_norm]
PEDESTAL_TOP_RHO_NORM = 0.9
# Decay length [rho_norm] of the edge fueling of gyrobohm, whose density control needs more than a thin edge layer to act on
GYROBOHM_PUFF_DECAY_LENGTH = 0.1
# Smallest particle diffusivity [m^2 / s] of gyrobohm
MIN_DENSITY_DIFFUSIVITY = 0.02
# Largest pinch [m / s] of gyrobohm, more than its density laws give on any of the four devices.
# They reach 130 at the LCFS of MAST plasmas with a few ms of confinement time, where TORAX allows 50 by default
MAX_DENSITY_PINCH = 1e3


def make_transport_torax_config(transport_model: str) -> dict:
    """One-step TORAX config for the transport predictor.

    Reuses the TORAX skeleton and transport blocks of the profile predictor,
    with the time step calculator set to one solver step of the dataset timebase per module call.
    Angioni-Sauter neoclassical transport runs on top of the core transport model, unlike the profile relaxation.
    The current is not evolved, psi is prescribed every step:
    the module supplies the current-profile formula psi at the measured Ip, the geometry of the step,
    and the exponent its sources network predicts (TransportPredictorSciMLTorax.build_provider).
    A current evolved over a whole shot peaks on axis and takes q there to 0.2 to 0.5,
    and the sawtooth model of TORAX that would hold it near 1 runs psi away on low-density ohmic plasmas once the bootstrap current is on.
    The bootstrap current stays off (the zeros default of TORAX), so the ohmic heating counts the whole prescribed current:
    a bootstrap current taken off a formula current that vanishes at the LCFS reverses the electric field in a pedestal,
    and the squared field then heats the edge.
    """
    if transport_model not in TORAX_TRANSPORT_BLOCKS:
        raise ValueError(f"Unknown transport model '{transport_model}', valid: {sorted(TORAX_TRANSPORT_BLOCKS)}")
    torax_config = copy.deepcopy(TORAX_CONFIG_BASE)
    torax_config["transport"] = copy.deepcopy(TORAX_TRANSPORT_BLOCKS[transport_model])
    torax_config["transport"].update(TRANSPORT_BLOCK_UPDATES[transport_model])
    torax_config["solver"].update(TRANSPORT_SOLVER_BLOCKS[transport_model])
    if transport_model == "gyrobohm":
        # Pins T_e and T_i at the cell nearest to the pedestal top, to values every provider overrides
        torax_config["pedestal"] = {
            "structure_model": {
                "model_name": "set_T_top_n_top",
                "rho_norm_top": PEDESTAL_TOP_RHO_NORM,
                "pedestal_profile_form": "set_at_top",
            }
        }
        torax_config["sources"]["gas_puff"]["puff_decay_length"] = GYROBOHM_PUFF_DECAY_LENGTH
    # Neoclassical chi, D and V including the Ware pinch
    torax_config["neoclassical"]["transport"] = {"model_name": "angioni_sauter"}
    if transport_model == "gyrobohm":
        # The density laws of TransportPredictorSciMLToraxGyroBohm give the whole particle transport on both sides of the pedestal top,
        # to profiles every provider overrides. Neither the Bohm-gyroBohm nor the neoclassical model adds to it
        torax_config["transport"]["core_transport_models"]["gyrobohm"].update({"disable_D_e": True, "disable_V_e": True})
        for domain in ("core_transport_models", "pedestal_transport_models"):
            torax_config["transport"].setdefault(domain, {})[DENSITY_TRANSPORT_KEY] = {
                "model_name": "prescribed",
                "disable_chi_i": True,
                "disable_chi_e": True,
                "D_e": 1.0,
                "V_e": -0.1,
            }
        torax_config["transport"] |= {"D_e_min": MIN_DENSITY_DIFFUSIVITY, "V_e_min": -MAX_DENSITY_PINCH, "V_e_max": MAX_DENSITY_PINCH}
        torax_config["neoclassical"]["transport"] |= {"D_e_max": 1e-6, "V_e_min": -1e-6, "V_e_max": 1e-6}
    torax_config["numerics"]["evolve_current"] = False
    # TORAX holds a psi_source "j" psi at its initial profile when the current is not evolved,
    # a prescribed profile_conditions psi is read again every step
    torax_config["profile_conditions"]["psi_source"] = "profile_conditions"
    # [Wb] Placeholder every provider overrides: the override needs a psi entry to replace,
    # and its single time point keeps the prescribed psi constant in TORAX time
    torax_config["profile_conditions"]["psi"] = {0: {0: 0.0, 1: 1.0}}
    del torax_config["profile_conditions"]["initial_j_is_total_current"]
    torax_config["time_step_calculator"].update(
        {
            "t_initial": 0.0,
            "t_final": UNIFORM_TIMEBASE_DT,
            "dt": UNIFORM_TIMEBASE_DT,
            "min_dt": UNIFORM_TIMEBASE_DT / 10,
            # No step is cut at t_final, every module call is one whole step
            "exact_t_final": False,
        }
    )
    return torax_config
