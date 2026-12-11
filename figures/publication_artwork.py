"""Export the same figure at its journal print width for reading and submission."""
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
ARTWORK = PROJECT / "extension" / "submission" / "artwork"
PRINT_WIDTH = 6.27  # 159.3 mm, within JPA's 160 mm two-column width


def print_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "legend.frameon": False, "axes.linewidth": 0.57, "axes.labelpad": 3.5,
        "xtick.major.size": 2.27, "ytick.major.size": 2.27, "xtick.direction": "out",
        "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def panel_label(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=10.5, fontweight="bold", pad=3)


def export(fig, manuscript_stem, submission_name):
    ARTWORK.mkdir(parents=True, exist_ok=True)
    fig.savefig(manuscript_stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(manuscript_stem.with_suffix(".png"), dpi=320, facecolor="white")
    save_tiff(fig, ARTWORK / f"{submission_name}.tif")
    plt.close(fig)


def save_tiff(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with BytesIO() as stream:
        fig.savefig(stream, format="png", dpi=600, facecolor="white")
        stream.seek(0)
        with Image.open(stream) as source:
            source.convert("RGB").save(target, dpi=(600, 600), compression="tiff_lzw")
