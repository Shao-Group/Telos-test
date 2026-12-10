"""Assembler x model colors for the AuPR bar figures (same assembler hues as the PR curves).

Color encodes the assembler (StringTie blue, IsoQuant/Scallop2 orange); the model is a shade of it
(baseline darkest, Telos-RF a light tint, Telos-XGB close to the full color). Blue/orange is
colorblind-safe, and every model pair differs by CIELAB dE >= 20 also under simulated CVD.
"""
from __future__ import annotations

import colorsys

from matplotlib.colors import to_hex, to_rgb

ASSEMBLER_BASE_COLORS: dict[str, str] = {
    "stringtie": "#1f77b4",
    "isoquant": "#ff7f0e",
    "scallop2": "#ff7f0e",
}
MODEL_SHADE_FACTORS: dict[str, float] = {"xgb": 0.9, "rf": 1.4}
BASELINE_SHADE_FACTOR = 0.50


def shade_hex_color(hex_color: str, lightness_factor: float) -> str:
    r, g, b = to_rgb(hex_color)
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    new_l = max(0.0, min(1.0, lightness * lightness_factor))
    nr, ng, nb = colorsys.hls_to_rgb(h, new_l, s)
    return to_hex((nr, ng, nb))


def model_color(assembler: str, model: str) -> str:
    """Color for one assembler x model ("baseline", "rf", "xgb")."""
    base = ASSEMBLER_BASE_COLORS.get(assembler, "#333333")
    factor = BASELINE_SHADE_FACTOR if model == "baseline" else MODEL_SHADE_FACTORS[model]
    return shade_hex_color(base, factor)
