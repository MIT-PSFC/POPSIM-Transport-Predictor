"""Figure themes, dark for slides and light for the paper, and the styling every figure shares.

A figure is drawn inside figure_theme, which sets the surfaces and the text through the matplotlib rcParams.
A color that differs between the themes is a ThemedColor, read as color.active.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt

FIGURE_THEMES = ("dark", "light")
_active_theme: ContextVar[str] = ContextVar("active_figure_theme")


class ThemedColor(NamedTuple):
    """One color in each figure theme"""

    dark: str
    light: str

    @property
    def active(self) -> str:
        """Return the color in the theme of the enclosing figure_theme, or raise a LookupError outside of one"""
        theme = _active_theme.get()
        return getattr(self, theme)


FIGURE_SURFACE_COLOR = ThemedColor("#2F2F2F", "white")
AXES_SURFACE_COLOR = ThemedColor("#1A1A1A", "white")
TEXT_COLOR = ThemedColor("white", "black")

# One color per device, the same in every figure.
# Any two are at least 18 apart in OKLab x 100 under normal vision
# and at least 11 apart under protanopia and deuteranopia (Machado et al. 2009), in each theme
DEVICE_COLORS = {
    "cmod": ThemedColor("#f7051c", "#e70013"),
    "d3d": ThemedColor("#538e70", "#3f7f5b"),
    "mast": ThemedColor("#0667fb", "#1451ae"),
    "tcv": ThemedColor("#e3a435", "#ff8000"),
}

# Font sizes of the study comparison figures and the case report pages
LABEL_FONTSIZE = 11
TICK_FONTSIZE = 9
LEGEND_FONTSIZE = 10


@contextmanager
def figure_theme(theme: str) -> Generator[None, None, None]:
    """Draw every figure of the block, or of the decorated function, in one of FIGURE_THEMES"""
    token = _active_theme.set(theme)
    try:
        with plt.rc_context(
            {
                "figure.facecolor": FIGURE_SURFACE_COLOR.active,
                "axes.facecolor": AXES_SURFACE_COLOR.active,
                "axes.edgecolor": TEXT_COLOR.active,
                "axes.labelcolor": TEXT_COLOR.active,
                "text.color": TEXT_COLOR.active,
                "xtick.color": TEXT_COLOR.active,
                "ytick.color": TEXT_COLOR.active,
                "grid.color": TEXT_COLOR.active,
                "legend.facecolor": FIGURE_SURFACE_COLOR.active,
                "legend.edgecolor": TEXT_COLOR.active,
            }
        ):
            yield
    finally:
        _active_theme.reset(token)


def theme_figure_dir(figure_dir: Path | str, theme: str) -> Path:
    """Return the directory below figure_dir that holds the figures of a theme, a figure has the same path below it in every theme"""
    return Path(figure_dir) / f"{theme}_mode"


def style_axis(ax, tick_fontsize: int = TICK_FONTSIZE):
    """Set the tick font size and draw the faint grid of one axis"""
    ax.tick_params(labelsize=tick_fontsize)
    ax.grid(True, alpha=0.2)
