"""Print paper statistics from a Colombian dataset and optional saved evaluations.

The image inventory uses folder names for identities and the project's
age[_index].jpg/jpeg/png/webp convention. It never decodes the photographs.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median


IMAGE_NAME = re.compile(r"(\d+)(?:_\d+)?\.(jpg|jpeg|png|webp)", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLIT_FOLDERS = {"train", "validation", "val", "valid", "test"}
REAL = "paper_comparison_zones_v2/literature"
SD15 = "paper_comparison_zones_v2/sd15_counterfactual/metrics"
LONG = "paper_long_gap_counterfactual_v1"


def _age_from_filename(name):
    match = IMAGE_NAME.fullmatch(name)
    if not match:
        return None, False
    digits = match[1]
    age = int(digits)
    # Match the dataset indexer's correction for e.g. 501 → 51.
    if age > 100:
        for i in range(1, len(digits) - 1):
            if digits[i] == "0":
                fixed = int(digits[:i] + digits[i + 1:])
                if fixed <= 100:
                    return fixed, True
    return (age, False) if age <= 120 else (None, False)


def _inventory(root):
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    split_dirs = [p for p in dirs if p.name.lower() in SPLIT_FOLDERS]
    if split_dirs and len(split_dirs) != len(dirs):
        raise ValueError("La ruta mezcla carpetas de identidad y de splits. Indica la raíz del dataset.")
    people = (sorted(p for parent in split_dirs for p in parent.iterdir()
                     if p.is_dir() and not p.name.startswith("."))
              if split_dirs else dirs)
    by_person, skips = defaultdict(Counter), Counter()
    normalized = 0
    identities = set()
    for person in people:
        ages = Counter()
        for image in person.iterdir():
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            age, fixed = _age_from_filename(image.name)
            if age is None:
                skips["nombre/edad no admitidos"] += 1
                continue
            ages[age] += 1
            normalized += int(fixed)
        if ages:
            if person.name in identities:
                raise ValueError("Una identidad aparece en más de una carpeta. Usa el origen unificado "
                                 "para evitar duplicar fotos o combinar homónimos.")
            identities.add(person.name)
            by_person[person.name].update(ages)
    if not by_person:
        raise ValueError("No encontré fotos con formato identidad/edad[_índice].jpg (o PNG/JPEG/WebP).")
    return by_person, skips, normalized


def _weighted_median(counts):
    n = sum(counts.values())
    if not n:
        return None
    first, second = (n - 1) // 2, n // 2
    low = None
    seen = 0
    for value, count in sorted(counts.items()):
        seen += count
        if low is None and seen > first:
            low = value
        if seen > second:
            return (low + value) / 2


def _dataset(root):
    if root.name.lower() in SPLIT_FOLDERS:
        print("Aviso: la ruta parece ser un solo split. Para las cifras del paper, usa la raíz del conjunto completo.")
    people, skips, normalized = _inventory(root)
    ages, gaps = Counter(), Counter()
    for person in people.values():
        ages.update(person)
        for source, target in combinations(sorted(person), 2):
            gaps[target - source] += person[source] * person[target]
    n_pairs = sum(gaps.values())
    long_pairs = sum(n for gap, n in gaps.items() if gap >= 20)
    gap_median = _weighted_median(gaps)
    print("\nDataset colombiano | abstract, contribución, tab:datasets y tab:stats")
    print(f"Personas: {len(people):,} | Fotos: {sum(ages.values()):,} | Pares de envejecimiento: {n_pairs:,}")
    print(f"Rango de edad: {min(ages)}–{max(ages)} años | Mediana de edad: {_weighted_median(ages):g}")
    print(f"Mediana del salto: {f'{gap_median:g} años' if gap_median is not None else 'sin pares'}")
    percent = f" ({long_pairs/n_pairs:.1%})" if n_pairs else ""
    print(f"Pares con salto ≥20 años: {long_pairs:,}{percent}")
    print(f"Personas con al menos dos edades distintas: {sum(len(c) >= 2 for c in people.values()):,}")
    print(f"Fotos por persona: mediana {median(sum(c.values()) for c in people.values()):g}")
    print("Fotos por edad (años: fotos):", dict(sorted(ages.items())))
    print("Pares por salto (años: pares):", dict(sorted(gaps.items())))
    print(f"Inventario: {normalized} edades corregidas por la regla del proyecto; {sum(skips.values())} imágenes omitidas.")
    print("Pares = todas las combinaciones de dos fotos de una persona a edades distintas, una dirección.")


def _read(folder, *names):
    for name in names:
        path = folder / name
        if not path.is_file():
            continue
        if path.suffix == ".parquet":
            import pandas as pd

            return pd.read_parquet(path).to_dict("records"), path
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream)), path
    return [], None


def _number(row, key):
    try:
        value = float(row.get(key))
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _panel(folder, label):
    rows, path = _read(folder, "transitions.csv")
    if not rows:
        rows, path = _read(folder, "per_sample.csv", "per_sample.parquet")
    if not rows or any(not row.get("sample_id") or not row.get("identity_id") for row in rows):
        print(f"{label}: falta un manifiesto con sample_id e identity_id en {folder}")
        return
    unique = {str(row["sample_id"]): row for row in rows}
    identities = {str(row["identity_id"]) for row in unique.values()}
    source_photos = {str(row["source_path"]) for row in unique.values() if row.get("source_path")}
    gaps = Counter()
    for row in unique.values():
        source, target = _number(row, "source_age"), _number(row, "target_age")
        if source is not None and target is not None:
            gaps[target - source] += 1
    print(f"{label}: {len(unique):,} transiciones | {len(identities):,} personas | {len(source_photos):,} fotos fuente registradas")
    if gaps:
        print(f"  Mediana del salto: {_weighted_median(gaps):g} años | "
              f"Envejecimiento: {sum(v for g, v in gaps.items() if g > 0):,} | "
              f"Rejuvenecimiento: {sum(v for g, v in gaps.items() if g < 0):,} | "
              f"Saltos ≥20 años: {sum(v for g, v in gaps.items() if g >= 20):,}")
    print(f"  Fuente: {path}")


def _signed_errors(folder):
    rows, path = _read(folder, "tables/zone_errors_aging.csv", "tablas/zone_errors_aging.csv",
                       "longitudinal_feature_errors.csv")
    print("\nSD1.5 vs fine-tuning | tab:sd_signed, panel común con soporte de edad")
    matched = []
    for row in rows:
        model = str(row.get("model_name", ""))
        if (row.get("measure") not in {"zone_upper", "zone_mid"} or
                not model.startswith(("SD15_vanilla@", "ours@")) or
                any(row.get(key) != value for key, value in (
                    ("subset", "aging"), ("age_support", "supported"),
                    ("panel", "common"), ("scheme", "bin_balanced")))):
            continue
        value = _number(row, "signed_error_mean")
        if value is not None:
            matched.append((row["measure"], model, value, row.get("n_pairs", "")))
    if not matched:
        print(f"Sin cifras para esta tabla en {folder}")
        return
    print("Zona | Modelo@strength | Error generado − real (DE) | Pares")
    for zone, model, value, n in sorted(matched):
        print(f"{zone} | {model} | {value:+.3f} | {n}")
    print(f"Fuente: {path}")


def _fading(real, long):
    print("\nFADING | apéndice de métodos")
    summaries, path = _read(long, "summary.csv")
    selected = [r for r in summaries if r.get("model_name") == "FADING" and r.get("group") == "all"]
    raw, raw_path = _read(long, "per_sample.csv", "per_sample.parquet")
    edits, slopes = [], defaultdict(list)
    for row in raw:
        if row.get("model_name") != "FADING":
            continue
        source, target, estimated_source, estimated_generated = (
            _number(row, key) for key in ("source_age", "target_age",
                                         "independent_age_source", "independent_age_generated"))
        if None in (source, target, estimated_source, estimated_generated) or target <= source:
            continue
        achieved = estimated_generated - estimated_source
        edits.append(achieved / (target - source) >= .5)
        if str(row.get("reliability_age_supported", "")).lower() not in {"true", "1"}:
            continue
        for measure in ("zone_upper", "wrinkle_forehead"):
            a = _number(row, "phi_source__"+measure)
            b = _number(row, "phi_generated__"+measure)
            if a is not None and b is not None:
                slopes[measure].append((achieved, b - a))
    if edits:
        print(f"Long gap, ediciones efectivas: {mean(edits):.1%} (n={len(edits)})")
        for measure in ("zone_upper", "wrinkle_forehead"):
            pairs = slopes[measure]
            denominator = sum(x*x for x, _ in pairs)
            if denominator > 0:
                slope = 10 * sum(x*y for x, y in pairs) / denominator
                print(f"  {measure}: {slope:+.3f} DE/década (n={len(pairs)}, eje congelado, sin intercepto)")
            else:
                print(f"  {measure}: pendiente sin soporte")
        print(f"  Fuente: {raw_path}")
    elif selected:
        print(f"Long gap: FADING aparece en {path}, pero faltan filas válidas de edad por transición.")
    else:
        print("Long gap: no encontré resultados de FADING para completar la fila.")
    raw_real, path_real = _read(real, "per_sample.csv", "per_sample.parquet")
    differences = []
    for row in raw_real:
        if row.get("model_name") != "FADING":
            continue
        source, target = _number(row, "source_age"), _number(row, "target_age")
        a, b = (_number(row, key) for key in ("raw_source__skin_ita", "raw_generated__skin_ita"))
        if None not in (source, target, a, b) and target > source:
            differences.append(b - a)
    if differences:
        print(f"ΔITA en pares reales de envejecimiento: media {mean(differences):+.3f}°, "
              f"mediana {median(differences):+.3f}° (n={len(differences)}); {path_real}")
    else:
        print("ΔITA pendiente: necesita ITA crudo (grados) de fuente y generada. Las medidas estandarizadas no sirven como grados.")


def run(dataset_root, *, results_root=None):
    """Print aggregates only. Optional results_root is the parent of the Colab run directories."""
    dataset = Path(dataset_root).expanduser().resolve(strict=True)
    if not dataset.is_dir():
        raise NotADirectoryError(dataset)
    _dataset(dataset)
    if results_root is None:
        results = next((p for p in (dataset, *dataset.parents)
                        if (p / "paper_comparison_zones_v2").is_dir() or (p / LONG).is_dir()), None)
    else:
        results = Path(results_root).expanduser().resolve(strict=True)
    if results is None:
        print("\nTablas de evaluación no localizadas. Pasa results_root al directorio que contiene las corridas de Colab.")
    else:
        real, sd15, long = results / REAL, results / SD15, results / LONG
        if (long / "metrics").is_dir() and not any((long / f"per_sample.{ext}").is_file() for ext in ("csv", "parquet")):
            long = long / "metrics"
        print("\nProtocolo de evaluación | sec:protocol")
        _panel(real, "Pares reales")
        _panel(long, "Inferencia larga")
        _signed_errors(sd15)
        _fading(real, long)
    print("\nImplementación: confirmar época, hiperparámetros, GPU y tiempo en el checkpoint, config y logs de la corrida real.")
