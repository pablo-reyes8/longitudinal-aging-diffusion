"""Build the paper's three statistical figures from saved data, with no inference.

Presentation layer tuned for ICML / NeurIPS camera-ready figures:
true-size widths (6.75 in = ICML text width), 7 pt sans-serif type, Okabe-Ito
colour-blind-safe palette with redundant line styles for grayscale printing,
offset spines, recessive grids and embedded TrueType fonts.
"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, PathPatch, Rectangle
from matplotlib.path import Path as DrawPath
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- palette ---
# Okabe-Ito (validated for deuteranopia / protanopia / tritanopia).
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
GRAY = "#6B7280"            # base model / reference ink
INK = "#1F2430"             # text
MUTED = "#5F6878"           # secondary text, ticks
SPINE = "#8A93A3"
GRID = "#ECEFF3"
BAND = "#EEF1F5"            # reference (oracle) band

MEASURES = ("wrinkle_forehead", "wrinkle_nasolabial", "geom_jaw_sag")
LABELS = ("Forehead wrinkles", "Nasolabial fold", "Jaw sagging")
STRENGTHS = (0.1, 0.2, 0.3, 0.4)

FULL_WIDTH = 6.75           # ICML \textwidth in inches (NeurIPS: 5.5)


def _font_family():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Helvetica Neue", "Helvetica", "Arial", "Liberation Sans",
                 "Nimbus Sans", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


STYLE = {
    "font.family": "sans-serif", "font.sans-serif": [_font_family(), "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": _font_family(),
    "mathtext.it": f"{_font_family()}:italic", "mathtext.bf": f"{_font_family()}:bold",
    "mathtext.sf": _font_family(), "mathtext.cal": _font_family(), "mathtext.tt": "DejaVu Sans Mono",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": SPINE, "axes.linewidth": .6,
    "axes.labelcolor": INK, "text.color": INK, "axes.labelpad": 3,
    "xtick.color": SPINE, "ytick.color": SPINE,
    "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "xtick.direction": "out", "ytick.direction": "out",
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 2.4, "legend.handletextpad": .6,
    "legend.columnspacing": 1.6, "legend.borderaxespad": 0,
    "axes.unicode_minus": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 600, "figure.dpi": 150,
}

# Redundant dash patterns so curves stay distinguishable in grayscale.
DASHES = {"solid": (0, ()), "dash": (0, (4.2, 1.8)), "dashdot": (0, (5, 1.6, 1.1, 1.6))}


# ---------------------------------------------------------------- helpers ---
def _tint(color, amount):
    """Mix ``color`` with white; amount=0 -> white, 1 -> color."""
    rgb = np.array(to_rgb(color))
    return tuple(1 - amount * (1 - rgb))


def _panel(ax, letter, label=None, x_offset=-24, y_ref=None):
    """Bold panel letter + plain title, aligned to the axes' left edge.

    ``y_ref``: axes whose top edge sets the baseline (keeps titles level when
    one panel has a fixed aspect ratio).
    """
    coords = (ax.transAxes, (y_ref or ax).transAxes)
    ax.annotate(letter, xy=(0, 1), xycoords=coords, xytext=(x_offset, 9),
                textcoords="offset points", weight="bold", fontsize=9, va="baseline",
                ha="left", color=INK)
    if label:
        ax.annotate(label, xy=(0, 1), xycoords=coords,
                    xytext=(x_offset + 10, 9), textcoords="offset points",
                    fontsize=7.5, va="baseline", ha="left", color=INK)


def _style_axes(ax, grid="y"):
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", 3))
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=.5)
    ax.set_axisbelow(True)


def _thousands(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))


def _save(fig, path):
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=.02,
                metadata={"Creator": None, "Producer": None})
    plt.close(fig)
    print(path)


# ------------------------------------------------- data (unchanged) ---
def _age(name):
    match = re.fullmatch(r"(\d+)(?:_\d+)?\.(?:jpg|jpeg|png|webp)", name, re.I)
    if not match:
        return None
    digits = match[1]
    age = int(digits)
    if age > 100:
        for i in range(1, len(digits)-1):
            if digits[i] == "0":
                normalized = int(digits[:i] + digits[i+1:])
                if normalized <= 100:
                    return normalized
    return age if age <= 120 else None


def _inventory(root):
    if root.name.lower() in {"train", "test", "val", "valid", "validation"}:
        raise ValueError("Usa la raíz del dataset completo, por ejemplo dataset_unificado.")
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    splits = [p for p in folders if p.name.lower() in {"train", "test", "val", "valid", "validation"}]
    if splits:
        if len(splits) != len(folders):
            raise ValueError("La raíz mezcla carpetas de splits e identidades.")
        folders = [p for s in splits for p in sorted(s.iterdir())
                   if p.is_dir() and not p.name.startswith(".")]
    people = {}
    for folder in folders:
        ages = Counter(a for f in folder.iterdir() if f.is_file()
                       if (a := _age(f.name)) is not None)
        if ages:
            if folder.name in people:
                raise ValueError("Hay IDs duplicados en el inventario; usa el dataset unificado.")
            people[folder.name] = ages
    if not people:
        raise ValueError("Se esperaba una carpeta por persona con fotos edad[_índice].jpg/png.")
    return people


def _hist(ax, values, width, color, xlabel, ylabel):
    last = int(max(values) // width + 1) * width
    bins = np.arange(0, last + 1, width)
    counts = np.histogram(list(values), bins=bins, weights=list(values.values()))[0]
    ax.bar(bins[:-1], counts, width=width, align="edge", color=_tint(color, .85),
           edgecolor="white", linewidth=.7, zorder=3)
    ax.set(xlim=(0, last), xlabel=xlabel, ylabel=ylabel)
    ax.set_ylim(0, counts.max() * 1.12)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    _thousands(ax)
    _style_axes(ax)


def _dataset_figure(dataset, output):
    people = _inventory(dataset)
    ages, gaps = Counter(), Counter()
    for person in people.values():
        ages.update(person)
        for a, b in combinations(sorted(person), 2):
            gaps[b - a] += person[a] * person[b]
    tracks = sorted((tuple(sorted(c)) for c in people.values() if len(c) >= 3),
                    key=lambda c: (c[-1] - c[0], c))
    if not gaps or not tracks:
        raise ValueError("Faltan pares o trayectorias de al menos tres edades en el dataset.")
    picks = np.unique(np.rint(np.linspace(.2, .9, 4) * (len(tracks)-1)).astype(int))

    fig, axs = plt.subplots(1, 3, figsize=(FULL_WIDTH, 1.95),
                            gridspec_kw={"width_ratios": [1, 1, 1.15]})
    fig.subplots_adjust(wspace=.42)

    _hist(axs[0], ages, 5, BLUE, "Age at capture (years)", "Photographs")
    _panel(axs[0], "a", "Ages in the dataset")

    _hist(axs[1], gaps, 5, GREEN, "Age gap within person (years)", "Aging pairs")
    ymax = axs[1].get_ylim()[1]
    axs[1].axvspan(20, axs[1].get_xlim()[1], color=BAND, zorder=0, lw=0)
    axs[1].axvline(20, lw=.7, ls=DASHES["dash"], color=MUTED, zorder=5)
    long_share = sum(n for g, n in gaps.items() if g >= 20) / sum(gaps.values())
    axs[1].annotate(f"{long_share:.1%} of pairs\n$\\geq$20 years apart", xy=(20, ymax * .93),
                    xytext=(5, 0), textcoords="offset points", ha="left", va="top",
                    size=6.5, color=INK, zorder=6, linespacing=1.25)
    _panel(axs[1], "b", "Within-person age gaps")

    ax = axs[2]
    for i, idx in enumerate(picks, 1):
        visit = tracks[idx]
        ax.plot([visit[0], visit[-1]], [i, i], lw=2.6, color=_tint(GREEN, .3),
                solid_capstyle="round", zorder=2)
        ax.scatter(visit, [i] * len(visit), s=16, color=GREEN, zorder=3,
                   edgecolor="white", linewidth=.7)
        ax.annotate(f"{visit[-1] - visit[0]} yr", xy=(visit[-1], i), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left", size=6,
                    color=MUTED)
    xmax = 5 * ((max(ages) + 4) // 5)
    ax.set(xlim=(0, xmax), ylim=(len(picks) + .6, .4), xlabel="Observed age (years)",
           yticks=np.arange(1, len(picks)+1),
           yticklabels=[f"Person {i}" for i in range(1, len(picks)+1)])
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    _style_axes(ax, grid="x")
    ax.tick_params(axis="y", length=0, pad=4, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    _panel(ax, "c", "Example trajectories", x_offset=-38)
    _save(fig, output / "dataset_overview.pdf")


def spline_basis(ages, knots):
    ages = np.clip(np.asarray(ages, float), knots[0], knots[-1]).reshape(-1)
    left = np.clip(np.searchsorted(knots, ages, side="right")-1, 0, len(knots)-2)
    weight = (ages-knots[left]) / (knots[left+1]-knots[left])
    basis = np.zeros((len(ages), len(knots)))
    rows = np.arange(len(ages))
    basis[rows, left] = 1-weight
    basis[rows, left+1] = weight
    return basis


def fit_panel_fe(ages, values, identities, knots, capture):
    """Module 1 age spline with within-identity demeaning and capture controls."""
    basis = spline_basis(ages, knots)
    coef = np.full((len(knots), values.shape[1]), np.nan)
    for j, y in enumerate(values.T):
        valid = np.isfinite(y) & np.isfinite(capture).all(axis=1)
        if valid.sum() < 3:
            continue
        x = np.column_stack([basis[valid, 1:], capture[valid]])
        y = y[valid]
        _, inverse, counts = np.unique(identities[valid], return_inverse=True, return_counts=True)
        sums = np.zeros((len(counts), x.shape[1]+1))
        np.add.at(sums, inverse, np.column_stack([x, y]))
        means = sums / counts[:, None]
        fit = np.linalg.lstsq(x-means[inverse, :-1], y-means[inverse, -1], rcond=None)[0]
        coef[0, j], coef[1:, j] = 0, fit[:len(knots)-1]
    return coef


def _load_reference(root):
    """Read the frozen bundle without importing the project's image pipeline."""
    meta = json.loads((root / "references.json").read_text(encoding="utf-8"))
    if meta["version"] != "aging-bias-reference-v1":
        raise ValueError("Unsupported reference version")
    data = {}
    legacy_ids = False
    with np.load(root / "references.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("knots", "p_ages", "mean", "sd")}
        for key in archive.files:
            if not key.startswith("training__"):
                continue
            try:
                data[key[10:]] = archive[key]
            except ValueError as exc:
                if key != "training__c_ids" or "Object arrays" not in str(exc):
                    raise
                legacy_ids = True
    ref = SimpleNamespace(**arrays, attributes=meta["attributes"], support=meta["support"])
    if legacy_ids:
        path = root / "train_features.parquet"
        if not path.is_file():
            raise ValueError("Legacy identity IDs need train_features.parquet")
        frame = pd.read_parquet(path)
        values = (frame[["phi__"+a for a in ref.attributes]].to_numpy(float)-ref.mean)/ref.sd
        ages = frame.age.to_numpy(float)
        if ("c_age" not in data or "c_phi" not in data or
                ages.shape != data["c_age"].shape or values.shape != data["c_phi"].shape or
                not np.allclose(ages, data["c_age"], equal_nan=True) or
                not np.allclose(values, data["c_phi"], equal_nan=True) or frame.identity_id.isna().any()):
            raise ValueError("train_features.parquet does not match the frozen reference rows")
        data["c_ids"] = frame.identity_id.to_numpy(dtype=str)
    return ref, data


def _face(ax, ref_root):
    table = pd.read_csv(ref_root / "population_contrasts.csv")
    zones = ["zone_upper", "zone_mid", "zone_lower"]
    transitions = {(30, 60), (40, 70), (50, 75)}
    values = []
    for zone in zones:
        selected = table[table.attribute.eq(zone)]
        rows = [(a, b, d) for a, b, d in zip(selected.source_age, selected.target_age,
                                            selected.difference_cross) if (a, b) in transitions]
        if len(rows) != 3 or {(a, b) for a, b, _ in rows} != transitions or not np.isfinite([d for _, _, d in rows]).all():
            raise ValueError(f"Faltan los tres contrastes transversales de {zone}.")
        values.append(np.mean([d for _, _, d in rows]))

    line = "#3B465A"
    outline = DrawPath(
        [(0, 2.96), (-.83, 2.96), (-1.04, 2.47), (-.98, 1.85),
         (-.96, 1.14), (-.62, .45), (0, .32), (.62, .45), (.96, 1.14),
         (.98, 1.85), (1.04, 2.47), (.83, 2.96), (0, 2.96), (0, 2.96)],
        [DrawPath.MOVETO] + [DrawPath.CURVE4] * 12 + [DrawPath.CLOSEPOLY])
    clip = PathPatch(outline, facecolor="none", edgecolor=line, lw=.9, zorder=6)
    ax.add_patch(clip)
    # Fill intensity encodes |difference| on a common scale (diverging, gray-free midpoint).
    scale = max(.30, max(abs(v) for v in values))
    for name, val, y, label_y in zip(("Upper", "Mid", "Lower"), values,
                                      (2.20, 1.34, 0), (2.58, 1.77, .95)):
        color = BLUE if val < 0 else ORANGE
        band = Rectangle((-1.1, y), 2.2, 1.34 if y == 0 else .86,
                         color=_tint(color, .12 + .55 * abs(val) / scale), lw=0, zorder=1)
        ax.add_patch(band)
        band.set_clip_path(clip)
        x0 = .92 if y else .60
        ax.plot([x0, 1.22], [label_y, label_y], color=color, lw=.6, zorder=7)
        ax.scatter([x0], [label_y], s=5, color=color, zorder=8, lw=0)
        ax.text(1.30, label_y + .13, name, va="center", ha="left", color=INK, size=6.5)
        ax.text(1.30, label_y - .15, f"{val:+.2f}", va="center", ha="left", color=color,
                size=7, weight="bold")
    for y in (1.34, 2.20):
        ax.plot([-1.1, 1.1], [y, y], color="white", lw=1.2, zorder=3)[0].set_clip_path(clip)
    # Minimal facial features.
    for x in (-.39, .39):
        ax.add_patch(Ellipse((x, 2.0), .27, .105, fill=False, edgecolor=line, lw=.7, zorder=5))
        ax.plot([x - .17, x, x + .17], [2.17, 2.22, 2.17], color=line, lw=.7, zorder=5)
    ax.plot([0, -.10, .07], [1.95, 1.53, 1.48], color=line, lw=.7, zorder=5,
            solid_joinstyle="round")
    ax.plot([-.30, 0, .30], [1.13, 1.07, 1.13], color=line, lw=.7, zorder=5,
            solid_joinstyle="round")
    ax.set(xlim=(-1.12, 2.02), ylim=(-.05, 3.05), aspect="equal")
    ax.axis("off")
    ax.text(0, .12, "FFHQ $-$ LATAM (SD)", ha="center", va="top", size=6.3, color=MUTED)
    ax.text(0, -.18, "blue: FFHQ ages less\norange: FFHQ ages more", ha="center", va="top",
            size=5.6, color=MUTED, linespacing=1.3)


def _contrast_intervals(root, contrasts, transitions, confidence, n_boot, seed):
    if confidence == 95:
        return contrasts
    ref, data = _load_reference(root)
    required = {"c_age", "c_phi", "c_ids", "c_capture", "p_age", "p_phi"}
    if not required <= data.keys():
        raise ValueError(f"Faltan arrays para el bootstrap: {sorted(required - data.keys())}")
    idx = [ref.attributes.index(m) for m in MEASURES]
    a, b = np.array(transitions).T
    delta = spline_basis(np.clip(b, *ref.support), ref.knots) - spline_basis(
        np.clip(a, *ref.support), ref.knots)
    _, inverse = np.unique(data["c_ids"], return_inverse=True)
    clusters = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
    if len(clusters) < 2:
        raise ValueError("El bootstrap necesita al menos dos identidades.")
    longitudinal = data.get("c_longitudinal", np.ones(len(inverse), dtype=bool)).astype(bool)
    basis = spline_basis(data["c_age"], ref.knots)
    capture = data["c_capture"].astype(float)
    values = data["c_phi"][:, idx]
    proxy = [data["p_phi"][data["p_age"] == age][:, idx] for age in ref.p_ages]
    if any(len(group) == 0 for group in proxy):
        raise ValueError("Faltan observaciones en un grupo de edad de FFHQ.")
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, 2, len(transitions), len(MEASURES)), np.nan)
    for i in range(n_boot):
        sampled = [clusters[j] for j in rng.integers(len(clusters), size=len(clusters))]
        rows = np.concatenate(sampled)
        ids = np.repeat(np.arange(len(sampled)), [len(group) for group in sampled])
        keep = longitudinal[rows]
        q, y, x = capture[rows], values[rows], basis[rows]
        coef = fit_panel_fe(data["c_age"][rows][keep], y[keep], ids[keep], ref.knots, q[keep])
        cross = np.full_like(coef, np.nan)
        for j in range(len(MEASURES)):
            valid = np.isfinite(y[:, j]) & np.isfinite(q).all(axis=1)
            if valid.any():
                cross[:, j] = np.linalg.lstsq(x[valid], y[valid, j], rcond=None)[0]
        proxy_mean = np.stack([np.nanmean(g[rng.integers(len(g), size=len(g))], axis=0)
                               for g in proxy])
        ffhq = np.column_stack([np.interp(b, ref.p_ages, v) - np.interp(a, ref.p_ages, v)
                                for v in proxy_mean.T])
        draws[i] = (ffhq - delta @ cross, ffhq - delta @ coef)
        if (i + 1) % 100 == 0:
            print(f"Bootstrap módulo 1: {i + 1}/{n_boot}", flush=True)
    tail = (100 - confidence) / 2
    low, high = np.nanpercentile(draws, [tail, 100-tail], axis=0)
    result = contrasts.copy()
    for j, measure in enumerate(MEASURES):
        for k, (start, end) in enumerate(transitions):
            mask = result.attribute.eq(measure) & result.source_age.eq(start) & result.target_age.eq(end)
            for c, design in enumerate(("cross", "long")):
                result.loc[mask, f"ci_low_{design}"] = low[c, k, j]
                result.loc[mask, f"ci_high_{design}"] = high[c, k, j]
    return result


def _aging_figure(root, output, confidence, n_boot, seed):
    transitions = [(30, 60), (40, 70), (50, 75)]
    contrasts = _contrast_intervals(root, pd.read_csv(root / "population_contrasts.csv"),
                                    transitions, confidence, n_boot, seed)
    series = (
        ("cross", BLUE, "o", -.10, "FFHQ − LATAM (cross-sectional)"),
        ("long", GREEN, "s", .10, "FFHQ − Colombia (longitudinal)"),
    )
    fig, axs = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.4),
                            gridspec_kw={"width_ratios": [1.0, 1, 1, 1]})
    fig.subplots_adjust(wspace=.42, left=.02, right=.99, bottom=.25, top=.88)
    _face(axs[0], root)
    _panel(axs[0], "a", "Regional gap", x_offset=-4, y_ref=axs[1])
    axs[2].sharey(axs[1])
    axs[3].sharey(axs[1])
    for ax, measure, label, letter in zip(axs[1:], MEASURES, LABELS, "bcd"):
        table = contrasts[contrasts.attribute.eq(measure)].set_index(
            ["source_age", "target_age"], verify_integrity=True
        ).reindex(transitions)
        ax.axhline(0, color=MUTED, lw=.8, ls=DASHES["dash"], zorder=2)
        for comparison, color, marker, offset, _ in series:
            point, low, high = table[
                [f"difference_{comparison}", f"ci_low_{comparison}", f"ci_high_{comparison}"]
            ].to_numpy(float).T
            if not np.isfinite([point, low, high]).all() or np.any(low > high):
                raise ValueError(f"Faltan contrastes o intervalos válidos para {measure} ({comparison}).")
            x = np.arange(len(transitions)) + offset
            ax.vlines(x, low, high, color=color, linewidth=1, zorder=3)
            ax.hlines([*low, *high], np.tile(x-.035, 2), np.tile(x+.035, 2),
                      color=color, linewidth=.8, zorder=3)
            ax.scatter(x, point, marker=marker, s=18, color=color, edgecolor="white",
                       linewidth=.5, zorder=4)
        ax.set(xlim=(-.38, 2.38), xlabel="Age transition (years)")
        ax.set_xticks(range(len(transitions)), [f"{a}→{b}" for a, b in transitions])
        _style_axes(ax)
        _panel(ax, letter, label)
    axs[1].set_ylabel("FFHQ minus reference (SD)")
    axs[1].yaxis.set_major_locator(MaxNLocator(5))
    for ax in axs[2:]:
        ax.tick_params(axis="y", labelleft=False)
    keys = [Line2D([], [], color=color, marker=marker, ms=4.5, lw=0, label=label)
            for _, color, marker, _, label in series]
    fig.legend(handles=keys, loc="lower center", ncol=2,
               bbox_to_anchor=(.62, -.015), handlelength=1,
               title=f"Whiskers: {confidence:g}% bootstrap CI", title_fontsize=6.5)
    _save(fig, output / "aging_curves.pdf")


def _strength_data(parquet, n_boot, seed):
    models = [f"{model}@{s:g}" for model in ("SD15_vanilla", "ours") for s in STRENGTHS]
    names = [*models, "source_noedit", "oracle_target"]
    paper_measures = ("zone_upper", "zone_mid", "wrinkle_forehead")
    measures = ("zone_upper", "zone_mid", "zone_lower", "wrinkle_forehead")
    metadata = ["identity_id", "source_age", "target_age"]
    def feature_columns(selected):
        return [f"phi_{role}__{measure}"
                for role in ("source", "target", "generated") for measure in selected]
    ages = ["independent_age_source", "independent_age_generated"]
    numbers = ages + feature_columns(measures)
    raw = pd.read_parquet(parquet, columns=["sample_id", "model_name", "reliability_age_supported",
                                           *metadata, *numbers])
    raw = raw[raw.model_name.isin(names) & raw.target_age.gt(raw.source_age)
              & raw.reliability_age_supported.astype(str).str.lower().isin({"true", "1", "1.0"})]
    if raw.duplicated(["sample_id", "model_name"]).any():
        raise ValueError("Hay filas duplicadas por transición y modelo.")
    raw = raw.dropna(subset=["sample_id", *metadata])
    raw = raw[np.isfinite(raw[ages + feature_columns(paper_measures)].to_numpy(float)).all(axis=1)]
    groups = {name: raw[raw.model_name.eq(name)].set_index("sample_id") for name in names}
    common = groups[names[0]].index
    for frame in groups.values():
        common = common.intersection(frame.index, sort=False)
    if common.empty:
        raise ValueError("No hay un panel común para los ocho modelos, anclas y tres medidas.")
    lower = common
    lower_columns = feature_columns(("zone_lower",))
    for frame in groups.values():
        lower = lower.intersection(frame.index[np.isfinite(
            frame[lower_columns].to_numpy(float)).all(axis=1)], sort=False)
    slopes, sizes = {}, {}
    for measure in measures:
        selected = lower if measure == "zone_lower" else common
        base = groups[names[0]].loc[selected]
        ids, inverse = np.unique(base.identity_id.astype(str), return_inverse=True)
        sizes[measure] = (len(selected), len(ids))
        print(f"Panel SD1.5 {measure}: {len(selected)} pares / {len(ids)} personas")
        if len(ids) < 2:
            continue
        counts = np.random.default_rng(seed).multinomial(
            len(ids), np.full(len(ids), 1/len(ids)), size=n_boot)
        weights = np.vstack((np.ones(len(selected)), counts[:, inverse]))
        fields = ["independent_age_source", f"phi_source__{measure}", f"phi_target__{measure}"]
        for name in names:
            f = groups[name].loc[selected]
            if not f[metadata].equals(base[metadata]) or not np.allclose(f[fields], base[fields]):
                raise ValueError(f"La transición no coincide entre variantes: {name} ({measure}).")
            if name == "source_noedit":
                continue
            x = (f.independent_age_generated-f.independent_age_source).to_numpy(float)
            y = (f[f"phi_generated__{measure}"]-f[f"phi_source__{measure}"]).to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = 10 * (weights @ (x*y)) / (weights @ (x*x))
            valid = v[1:][np.isfinite(v[1:])]
            bounds = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
            slopes[measure, name] = (v[0], *bounds)
    return slopes, sizes



def _strength_figure(parquet, output, n_boot, seed):
    values, sizes = _strength_data(parquet, n_boot, seed)
    fig, grid = plt.subplots(2, 2, figsize=(FULL_WIDTH * .87, 4.25), sharey=True)
    axes = grid.ravel()
    fig.subplots_adjust(wspace=.22, hspace=.55, bottom=.16, top=.92)
    strengths = np.array(STRENGTHS)
    dodge = .009        # horizontal offset so the two models' CIs never overlap
    for i, (ax, measure, label, letter) in enumerate(zip(
            axes, ("zone_upper", "zone_mid", "zone_lower", "wrinkle_forehead"),
            ("Upper region", "Mid region", "Lower region", "Forehead wrinkles"), "abcd")):
        n_pairs, n_identities = sizes[measure]
        _panel(ax, letter, f"{label}  ($n={n_pairs}$)", x_offset=-30 if i % 2 == 0 else -10)
        if n_identities < 2:
            ax.text(.5, .5, "Insufficient matched pairs", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_axis_off()
            continue
        ref, lo, hi = values[measure, "oracle_target"]
        ax.axhspan(lo, hi, color=BAND, zorder=0, lw=0)
        ax.axhline(ref, color=INK, ls=DASHES["dash"], lw=.8, zorder=1)
        ax.axhline(0, color=SPINE, lw=.5, zorder=1)
        for model, color, marker, shift in (("SD15_vanilla", GRAY, "o", -dodge),
                                            ("ours", BLUE, "s", dodge)):
            point, low, high = np.array([values[measure, f"{model}@{s:g}"] for s in STRENGTHS]).T
            x = strengths + shift
            ax.vlines(x, low, high, color=color, lw=1.0, zorder=3)
            ax.plot(x, point, color=color, lw=1.1, zorder=3, alpha=.9)
            ax.scatter(x, point, marker=marker, s=20, color=color, edgecolor="white",
                       linewidth=.7, zorder=4)
        ax.set(xlabel=r"Edit strength $\rho$" if i >= 2 else None,
               xticks=STRENGTHS, xlim=(.065, .435))
        ax.set_xticklabels([f"{s:.1f}" for s in STRENGTHS])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        _style_axes(ax)
        if i % 2 == 0:
            ax.set_ylabel("Slope (SD / decade)")
        else:
            ax.tick_params(axis="y", labelleft=False)
    fig.legend(handles=[
        Line2D([], [], color=GRAY, marker="o", ms=4.5, mec="white", mew=.6, lw=1.1,
               label="SD1.5 base"),
        Line2D([], [], color=BLUE, marker="s", ms=4.5, mec="white", mew=.6, lw=1.1,
               label="Fine-tuned (ours)"),
        (Patch(facecolor=BAND, edgecolor="none"),
         Line2D([], [], color=INK, ls=DASHES["dash"], lw=.8)),
    ], labels=["SD1.5 base", "Fine-tuned (ours)", "Real target (95% CI)"],
        loc="lower center", ncol=3, bbox_to_anchor=(.53, 0))
    _save(fig, output / "strength_curves.pdf")


def run_strength(sd15_parquet, *, output_dir="/content/figs", n_boot=2000, seed=2026):
    """Regenerate only the SD1.5 figure from saved per-transition metrics."""
    if n_boot < 2:
        raise ValueError("Se requieren al menos dos réplicas de bootstrap.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        _strength_figure(Path(sd15_parquet), output, n_boot, seed)
    return output / "strength_curves.pdf"


def run_aging(reference_dir, *, output_dir="/content/figs", confidence=90, n_boot=1000, seed=2026):
    """Regenerate the Module 1 figure using percentile bootstrap intervals."""
    if not 0 < confidence < 100 or n_boot < 2:
        raise ValueError("El nivel debe estar entre 0 y 100 y se necesitan al menos dos réplicas.")
    root, output = Path(reference_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        _aging_figure(root, output, confidence, n_boot, seed)
    return output / "aging_curves.pdf"


def run(dataset_root, *, reference_dir, sd15_parquet, output_dir="/content/figs",
        n_boot_sd15=2000, seed=2026):
    """Write three vector PDFs. Uses recorded ages and frozen results only."""
    if n_boot_sd15 < 2:
        raise ValueError("Se requieren al menos dos réplicas de bootstrap.")
    dataset, ref, parquet, output = map(Path, (dataset_root, reference_dir, sd15_parquet, output_dir))
    for path in (dataset, ref / "population_contrasts.csv", ref / "references.json",
                 ref / "references.npz", parquet):
        if not path.exists():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        _dataset_figure(dataset, output)
        _aging_figure(ref, output, confidence=90, n_boot=1000, seed=seed)
        _strength_figure(parquet, output, n_boot_sd15, seed)
    return [output / name for name in ("dataset_overview.pdf", "aging_curves.pdf", "strength_curves.pdf")]
