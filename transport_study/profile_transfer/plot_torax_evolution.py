"""Visualize how a trained TORAX profile predictor relaxes ne/Te towards the target shape.

Rebuilds one torax case of a profile study through its make_train_config,
runs it on a single (shot, timestep) slice of a device store,
records the core profiles after every internal TORAX step,
and plots the density and temperature evolution against the measured target profiles.

Example:
    python -m transport_study.profile_transfer.plot_torax_evolution \
        --study_config path/to/study.toml \
        --case case.sciml-torax-gyrobohm.td_cmod.norm_dimensionless-fgw.freeze_True.geom_circular.targ_10.da_transfer \
        --shot 206663 --timestep 264 \
        --prescribed '{"chi_bohm_multiplier": 2.0, "S_total": 1.0}'
"""

from pathlib import Path

import fire
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from loguru import logger
from matplotlib import cm

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_DIM
from transport_study.config import config
from transport_study.modules.profile_predictor.module import PROFILE_INPUT_VARS
from transport_study.modules.profile_predictor.sciml_torax import (
    SOURCE_COEFFICIENT_NAMES,
    ProfilePredictorSciMLTorax,
)
from transport_study.modules.torax_common import TRANSPORT_COEFFICIENT_NAMES
from transport_study.orchestration.organize_data import add_volumetric_elongation
from transport_study.plot_style import (
    FIGURE_THEMES,
    TEXT_COLOR,
    figure_theme,
    style_axis,
    theme_figure_dir,
)
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.profile_transfer.restore_predictor import (
    restore_profile_predictor,
)
from transport_study.signals import convert_to_working_units

TITLE_FONTSIZE = 20
LABEL_FONTSIZE = 18
TICK_FONTSIZE = 16
LEGEND_FONTSIZE = 13

# Part of the viridis colormap the solver steps take in each figure theme, without the end that fades into the axes
STEP_COLORMAP_RANGES = {"dark": (0.25, 1.0), "light": (0.0, 0.85)}


def valid_timesteps(shot_ds: xr.Dataset) -> np.ndarray:
    """Timesteps where all inputs are finite and the target profiles are freshly measured."""
    valid = np.ones(shot_ds.sizes[TIME_DIM], dtype=bool)
    for var in PROFILE_INPUT_VARS:
        valid &= ~np.isnan(shot_ds[var].values)
    valid &= shot_ds["fresh_profile"].values.astype(bool)
    valid &= ~np.all(np.isnan(shot_ds["n_e_1e20"].values), axis=-1)
    valid &= ~np.all(np.isnan(shot_ds["t_e_keV"].values), axis=-1)
    return np.flatnonzero(valid)


def _load_timeslice(device: str, shot: int, timestep: int) -> xr.Dataset:
    """One timeslice of a device store in working units, the inputs a profile predictor takes.

    Raises when the timeslice has NaN inputs or stale or all-NaN target profiles.
    """
    ds_store = xr.open_dataset(config.dataset_paths[device])
    ds_shot = ds_store.sel({EPISODE_DIM: [shot]})
    # The stores hold float32, in which the squared field times charge inside the QLKNN model of TORAX
    # underflows to 0 below about 0.7 T and gives NaN fluxes
    ds_shot = ds_shot.astype(np.float64)
    ds_working = convert_to_working_units(ds_shot)
    shot_ds = add_volumetric_elongation(ds_working).isel({EPISODE_DIM: 0})
    valid = valid_timesteps(shot_ds)
    if timestep not in valid:
        if len(valid) == 0:
            raise ValueError(f"Shot {shot} has no timestep with finite inputs and fresh target profiles")
        nearest = valid[np.argmin(np.abs(valid - timestep))]
        raise ValueError(
            f"Timestep {timestep} of shot {shot} has NaN inputs, stale profiles, or all-NaN target profiles. "
            f"Nearest valid timestep: {nearest} (valid range {valid.min()}-{valid.max()}, {len(valid)} total)"
        )
    timeslice = shot_ds.isel({TIME_DIM: timestep})
    # Raw device stores lack the device index organize_data assigns,
    # the module's normalizer needs it to pick the per-device statistics
    timeslice["ds_source_idx"] = float(config.ds_source_to_idx[device])
    return timeslice


def _plot_relaxation(
    steps: list[dict],
    coeffs: dict,
    timeslice: xr.Dataset,
    transport_model: str,
    title_context: str,
    theme: str,
    plot_path: Path,
    prescribed_names: set[str] | None = None,
):
    """Render the recorded TORAX relaxation steps against the measured target profiles.

    Args:
        steps: Recorded TORAX states from ProfilePredictorSciMLTorax.evolve.
        coeffs: Transport/source coefficients actually used, from evolve.
        timeslice: The single-timeslice dataset the module was evaluated on.
        transport_model: TORAX transport model name, for the title.
        title_context: Shot / time description appended to the title.
        theme: The figure theme of the enclosing figure_theme.
        plot_path: Where to save the figure.
        prescribed_names: Coefficient names that were prescribed instead of NN-predicted.
    """
    prescribed_names = prescribed_names or set()

    rho = timeslice[RADIAL_DIM].values
    ne_targ = timeslice["n_e_1e20"].values
    te_targ = timeslice["t_e_keV"].values

    # Constrained layout keeps the multi-line suptitle clear of the top panel
    fig, (ax_ne, ax_te) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, layout="constrained")

    def _coeff_label(name: str) -> str:
        source = "prescribed" if name in prescribed_names else "NN"
        return f"{name}={coeffs[name]:.2f} ({source})"

    coeff_line = ", ".join(_coeff_label(name) for name in TRANSPORT_COEFFICIENT_NAMES[transport_model])
    source_line = ", ".join(_coeff_label(name) for name in SOURCE_COEFFICIENT_NAMES)
    bc_line = ", ".join(_coeff_label(name) for name in ["n_e_right_bc", "T_e_right_bc"])
    fig.suptitle(
        f"TORAX profile relaxation ({transport_model}) - {title_context}\n{coeff_line}\n{source_line}\n{bc_line}",
        fontsize=TITLE_FONTSIZE - 4,
    )

    colormap_first, colormap_last = STEP_COLORMAP_RANGES[theme]
    colors = cm.viridis(np.linspace(colormap_first, colormap_last, len(steps)))
    for i, step in enumerate(steps):
        label = f"t={step['t'] * 1e3:.0f} ms"
        ax_ne.plot(step[RADIAL_DIM], step["n_e_1e20"], color=colors[i], linewidth=2, label=label)
        ax_te.plot(step[RADIAL_DIM], step["t_e_keV"], color=colors[i], linewidth=2, label=label)

    ax_ne.plot(rho, ne_targ, color=TEXT_COLOR.active, linewidth=3, linestyle="--", label="Measured target")
    ax_te.plot(rho, te_targ, color=TEXT_COLOR.active, linewidth=3, linestyle="--", label="Measured target")

    ax_ne.set_ylabel(r"$n_e$ [$10^{20}$ m$^{-3}$]", fontsize=LABEL_FONTSIZE)
    ax_te.set_ylabel(r"$T_e$ [keV]", fontsize=LABEL_FONTSIZE)
    # TORAX evolves profiles on rho_norm, its normalized toroidal flux coordinate,
    # which is the rho_tor_norm the measured targets are on.
    ax_te.set_xlabel(r"$\rho_{tor,N}$", fontsize=LABEL_FONTSIZE)

    for ax in (ax_ne, ax_te):
        style_axis(ax, TICK_FONTSIZE)
        ax.legend(
            fontsize=LEGEND_FONTSIZE,
            ncols=2,
            loc="upper right",
        )

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot to {plot_path}")


def plot_torax_evolution(
    study_config: str,
    case: str,
    shot: int,
    timestep: int,
    device: str | None = None,
    prescribed: dict | None = None,
    output_dir: str | None = None,
):
    """Plot ne/Te profile evolution across the internal TORAX relaxation steps of one trained torax case.

    The module is built through the study's make_train_config,
    so its tuned network size, geometry builder and solver settings match the checkpoint.

    Args:
        study_config: TOML of the profile study the case belongs to.
        case: Case string, the name of the case's checkpoint directory.
        shot: Shot number to select.
        timestep: time_idx index of the timeslice to predict.
        device: Device key of the shot, the study's target device by default.
        prescribed: Optional dict of coefficients bypassing the NN outputs.
            Valid keys are the transport coefficients of the case's TORAX model
            (constant: chi_i, chi_e, D_e [m^2/s], V_e [m/s],
            gyrobohm: chi_bohm_multiplier, chi_gyrobohm_multiplier, D_face_c1, D_face_c2, V_face_coeff,
            qlknn: ITG_flux_ratio_correction, ETG_correction_factor, collisionality_multiplier),
            the source coefficients (S_total [1e21 /s], P_aux_total [MW],
            gaussian_location, gaussian_width, electron_heat_fraction)
            and n_e_right_bc [1e20 m^-3], T_e_right_bc [keV].
            From the CLI pass a dict literal, e.g. --prescribed '{"S_total": 1.0}'.
        output_dir: Directory to save the figure in, below it one directory per figure theme (default: current directory).
    """
    study = ProfileStudy(study_config)
    profile_case = study.case_by_name(case)
    if profile_case.model_type not in ProfilePredictorSciMLTorax.TRANSPORT_MODELS:
        raise ValueError(f"Case {case} is not a torax case")
    transport_model = ProfilePredictorSciMLTorax.TRANSPORT_MODELS[profile_case.model_type]
    timeslice = _load_timeslice(device or config.target_device, shot, timestep)
    time_s = float(timeslice["time"].values)
    train_config = study.make_train_config(profile_case)
    module = restore_profile_predictor(train_config)

    prescribed = prescribed or {}
    prescribed_names = {name for name, value in prescribed.items() if value is not None}
    steps, coeffs = module.evolve(timeslice, prescribed=prescribed)
    logger.info(f"TORAX relaxation recorded {len(steps)} states (initial + {len(steps) - 1} steps)")

    out_dir = Path(output_dir) if output_dir is not None else Path.cwd()
    for theme in FIGURE_THEMES:
        theme_dir = theme_figure_dir(out_dir, theme)
        with figure_theme(theme):
            _plot_relaxation(
                steps,
                coeffs,
                timeslice,
                transport_model,
                title_context=f"{case}\nshot {shot} @ t={time_s:.3f}s (time_idx {timestep})",
                theme=theme,
                plot_path=theme_dir / f"torax_evolution_{case}_shot{shot}_ts{timestep}.png",
                prescribed_names=prescribed_names,
            )


if __name__ == "__main__":
    fire.Fire(plot_torax_evolution)
