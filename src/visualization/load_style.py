"""Shared paper typography and portable vector/raster export for V3.5."""
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
from PIL import Image


POLICY_COLORS = {"S0": "#63747b", "S1": "#286696", "S2": "#a5572b", "S12": "#267b63"}


def style():
    available = set(font_manager.get_font_names())
    choices = ("Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "SimHei",
               "Source Han Sans SC", "WenQuanYi Zen Hei", "PingFang SC")
    font = next((name for name in choices if name in available), None)
    if font is None:
        raise RuntimeError("Install Noto Sans CJK SC (Ubuntu: fonts-noto-cjk) to render the Chinese figures.")
    mpl.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.titleweight": "semibold", "axes.titlepad": 10,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#707b80",
        "axes.labelcolor": "#27363b", "text.color": "#27363b", "xtick.color": "#38484e",
        "ytick.color": "#38484e", "grid.color": "#b7c2c5", "axes.axisbelow": True,
        "axes.unicode_minus": False, "svg.fonttype": "path", "svg.hashsalt": "coalchem-v35",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save(fig, figures_dir, basename):
    """Embed vector glyphs for GitHub/Word and export a 600 dpi indexed PNG."""
    folder = Path(figures_dir)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (basename + ".svg"), metadata={"Date": None, "Title": basename})
    png = folder / (basename + ".png")
    fig.savefig(png, dpi=600, metadata={"Software": "CoalChem-Lean V3.5"})
    with Image.open(png) as raster:
        indexed = raster.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    indexed.save(png, dpi=(600, 600), optimize=True)
    plt.close(fig)
