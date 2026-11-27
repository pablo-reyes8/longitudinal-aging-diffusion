"""Print draft statistics for SD1.5 on one common complete-case panel."""

from pathlib import Path

import numpy as np
import pandas as pd


STRENGTHS = (0.1, 0.2, 0.3, 0.4)
MODELS = tuple(f"{name}@{strength:g}" for name in ("SD15_vanilla", "ours")
               for strength in STRENGTHS)
ANCHORS = ("source_noedit", "oracle_target")
MEASURES = ("zone_upper", "zone_mid", "wrinkle_forehead")
META = ("identity_id", "source_age", "target_age")


def _panel(raw, supported_only):
    columns = ["independent_age_source", "independent_age_generated"] + [
        f"phi_{role}__{measure}"
        for role in ("source", "generated", "target") for measure in MEASURES
    ]
    required = {"sample_id", "model_name", *META, *columns}
    if supported_only:
        required.add("reliability_age_supported")
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Faltan columnas del Parquet: {sorted(missing)}")
    raw = raw[raw.model_name.isin((*MODELS, *ANCHORS))].copy()
    raw = raw[raw.target_age.gt(raw.source_age)]
    if supported_only:
        raw = raw[raw.reliability_age_supported.astype(str).str.lower().isin({"true", "1", "1.0"})]
    if raw.duplicated(["sample_id", "model_name"]).any():
        raise ValueError("Hay más de una fila para la misma transición y modelo.")
    raw = raw.dropna(subset=["sample_id", *META])
    raw = raw[np.isfinite(raw[columns].to_numpy(float)).all(axis=1)]
    groups = {
        model: raw[raw.model_name.eq(model)].set_index("sample_id")
        for model in (*MODELS, *ANCHORS)
    }
    common = groups[MODELS[0]].index
    for group in groups.values():
        common = common.intersection(group.index, sort=False)
    if common.empty:
        raise ValueError("No hay pares válidos para todas las fuerzas, anclas y medidas.")
    matched = {model: group.loc[common] for model, group in groups.items()}
    origin = matched[MODELS[0]]
    fixed_columns = ["independent_age_source"] + [
        f"phi_{role}__{measure}"
        for role in ("source", "target") for measure in MEASURES
    ]
    for model, group in matched.items():
        if not group[list(META)].equals(origin[list(META)]) or not np.allclose(
                group[fixed_columns].to_numpy(float), origin[fixed_columns].to_numpy(float)):
            raise ValueError(f"Fuente u objetivo incompatible para las mismas transiciones: {model}")
    return matched, origin


def _estimate(frame, requested, measure, weights):
    age = (frame.independent_age_generated - frame.independent_age_source).to_numpy(float)
    source, generated, target = (
        frame[f"phi_{role}__{measure}"].to_numpy(float) for role in ("source", "generated", "target"))
    delta, error = generated - source, generated - target
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = 10 * (weights @ (age * delta)) / (weights @ (age * age))
    return np.column_stack((slope, weights @ error, weights @ np.abs(error),
                            weights @ age, weights @ (age / requested >= .5)))


def _format(point, draws):
    if not np.isfinite(point):
        return "indefinido"
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return f"{point:+.3f}"
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def run(parquet, *, supported_only=True, n_boot=2000, seed=2026):
    """Print both estimands with equal row weights and a shared identity bootstrap."""
    raw = pd.read_parquet(Path(parquet))
    matched, origin = _panel(raw, supported_only)
    if n_boot < 1:
        raise ValueError("n_boot debe ser positivo.")
    requested = (origin.target_age - origin.source_age).to_numpy(float)
    ids, inverse = np.unique(origin.identity_id.astype(str), return_inverse=True)
    weights = np.ones((1, len(origin))) / len(origin)
    if len(ids) > 1:
        counts = np.random.default_rng(seed).multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
        draws = counts[:, inverse]
        weights = np.vstack((weights, draws / draws.sum(axis=1, keepdims=True)))
    print(f"Panel común {'con soporte de edad' if supported_only else 'todas las edades (exploratorio)'}: "
          f"{len(origin)} pares / {len(ids)} personas")
    print("Mismos pares para las tres medidas, las ocho configuraciones y ambas anclas.")
    print("Medias sin ponderación por salto. IC95% por identidad. Pendiente en DE/década; errores en DE.")

    age_means = {}
    for model, frame in matched.items():
        age = (frame.independent_age_generated - frame.independent_age_source).to_numpy(float)
        age_means[model] = age.mean()
        print(f"{model}: edad lograda {age.mean():.2f} años; ediciones efectivas {(age/requested >= .5).mean():.1%}")
    strength_matches = {
        f"ours@{s:g}": min(MODELS[:len(STRENGTHS)], key=lambda m: abs(age_means[m] - age_means[f"ours@{s:g}"]))
        for s in STRENGTHS
    }
    for measure in MEASURES:
        print(f"\n{measure} | modelo | pendiente [IC] | error con signo [IC] | MAE [IC]")
        estimates = {m: _estimate(f, requested, measure, weights) for m, f in matched.items()}
        for model, values in estimates.items():
            print(f"{model} | " + " | ".join(_format(values[0, j], values[1:, j]) for j in range(3)))
        print("Diferencias pareadas: fine-tuning − SD1.5")
        comparisons = [(f"ours@{s:g}", f"SD15_vanilla@{s:g}") for s in STRENGTHS]
        comparisons.extend(x for x in strength_matches.items() if x not in comparisons)
        for ours, base in comparisons:
            delta = estimates[ours] - estimates[base]
            gap = age_means[ours] - age_means[base]
            print(f"{ours} vs {base} (brecha de edad lograda {gap:+.2f} años) | "
                  + " | ".join(_format(delta[0, j], delta[1:, j]) for j in range(3)))
