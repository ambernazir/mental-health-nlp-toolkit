"""Shared plotting style: fixed colours per entity, recessive axes and grid.

Colours are the validated default categorical palette (light surface). Each
class/subreddit always gets the same colour, in every chart.
"""

from __future__ import annotations

import matplotlib as mpl

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

LABEL_COLORS = {
    "Drug and Alcohol": SERIES[0],
    "Early Life": SERIES[1],
    "Personality": SERIES[2],
    "Trauma and Stress": SERIES[3],
}
SUBREDDIT_COLORS = {
    "Anxiety": SERIES[0],
    "depression": SERIES[1],
    "lonely": SERIES[2],
    "mentalhealth": SERIES[3],
    "SuicideWatch": SERIES[4],
}


def set_style() -> None:
    """Apply the project's matplotlib style."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "legend.frameon": False,
            "font.size": 10,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
