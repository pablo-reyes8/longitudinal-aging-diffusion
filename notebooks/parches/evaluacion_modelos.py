"""Read the saved Colab runs and export E1–E7 in one local workbook."""

from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


AGES = ((30, 60), (40, 70), (50, 75))
MEASURES = ("zone_upper", "zone_mid", "zone_lower", "wrinkle_forehead",
            "wrinkle_nasolabial", "geom_jaw_sag")
PANELS = {
    "long_gap": ("paper_long_gap_counterfactual_v1", "paper_long_gap_counterfactual_v1/metrics"),
    "pares_reales": ("paper_comparison_zones_v2/literature",),
    "sd_vs_finetuning": ("paper_comparison_zones_v2/sd15_counterfactual/metrics",),
}


def _read_panel(drive, paths):
    for folder in paths:
        for extension in ("parquet", "csv"):
            path = drive / folder / f"per_sample.{extension}"
            if path.is_file():
                frame = (pd.read_parquet(path) if extension == "parquet" else
                         pd.read_csv(path, dtype={"identity_id": str, "sample_id": str}))
                return frame, path
    raise FileNotFoundError(f"Falta per_sample.csv o .parquet en {paths}")


def _prepare(frame):
    frame = frame.copy()
    required = ["sample_id", "identity_id", "model_name", "source_age", "target_age",
                "independent_age_source", "independent_age_generated", "adaface_id_source"]
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"Faltan columnas de la evaluación guardada: {sorted(missing)}")
    if frame.duplicated(["sample_id", "model_name"]).any():
        raise ValueError("Hay filas duplicadas por transición y modelo")
    frame["requested"] = frame.target_age - frame.source_age
    frame = frame[frame.requested.gt(0)].copy()
    frame["achieved"] = (frame.independent_age_generated - frame.independent_age_source).replace(
        [np.inf, -np.inf], np.nan)
    frame["ratio"] = frame.achieved / frame.requested
    return frame


def _ci(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return tuple(np.percentile(values, [2.5, 97.5])) if len(values) else (np.nan, np.nan)


def _clusters(data):
    return [np.asarray(rows) for rows in data.groupby("identity_id", sort=False).indices.values()]


def _draws(data, n_boot, rng):
    clusters = _clusters(data)
    if len(clusters) < 2:
        return
    for draw in rng.integers(len(clusters), size=(n_boot, len(clusters))):
        yield np.concatenate([clusters[i] for i in draw])


def _means(data, metrics, n_boot, rng):
    values = data[metrics].to_numpy(float)
    clusters = _clusters(data)
    finite = np.isfinite(values)
    totals = np.stack([np.where(finite[i], values[i], 0).sum(axis=0) for i in clusters])
    counts = np.stack([finite[i].sum(axis=0) for i in clusters])
    with np.errstate(invalid="ignore", divide="ignore"):
        point = totals.sum(axis=0) / counts.sum(axis=0)
        if len(clusters) > 1:
            weights = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                                      size=n_boot)
            draws = (weights @ totals) / (weights @ counts)
        else:
            draws = np.empty((0, len(metrics)))
    return point, draws


def _effectiveness(frame, panel, policy, n_boot, rng):
    rows = []
    for model, group in frame.groupby("model_name"):
        data = group.dropna(subset=["achieved"]).reset_index(drop=True)
        base = dict(panel=panel, policy=policy, model=model, n=len(data),
                    n_identities=data.identity_id.nunique(), n_requested=len(group))
        if data.empty:
            rows.append({**base, "status": "no_age_data"})
            continue
        metrics = ["achieved", "ratio", "adaface_id_source"]
        for threshold in (.5, .33, .67):
            name = f"effective_{threshold:g}"
            data[name] = data.ratio.ge(threshold)
            metrics.append(name)
        points, draws = _means(data, metrics, n_boot, rng)
        median_draws = [np.median(data.achieved.to_numpy()[i]) for i in _draws(data, n_boot, rng)]
        row = {**base, "status": "ok", "median_achieved": data.achieved.median(),
               "median_achieved_low": _ci(median_draws)[0], "median_achieved_high": _ci(median_draws)[1]}
        for j, metric in enumerate(metrics):
            row[metric] = points[j]
            row[metric + "_low"], row[metric + "_high"] = _ci(draws[:, j])
        rows.append(row)
    return rows


def _reference_slopes(table):
    rows = []
    for measure in MEASURES:
        group = table[table.attribute.eq(measure)].set_index(["source_age", "target_age"])
        if not set(AGES) <= set(group.index):
            continue
        selected = group.loc[list(AGES)]
        if "extrapolated" in selected and selected.extrapolated.any():
            continue
        years = np.array([b - a for a, b in AGES])
        rows.append(dict(measure=measure, latam_cross=(selected.d_C_cross_sectional / years).mean(),
                         latam_long=(selected.d_C / years).mean(),
                         ffhq=(selected.d_P / years).mean()))
    return pd.DataFrame(rows, columns=["measure", "latam_cross", "latam_long", "ffhq"])


def _fit(x, y, intercept=False):
    if not len(x) or np.allclose(x, 0):
        return np.nan, np.nan
    if not intercept:
        return float((x @ y) / (x @ x)), 0.
    center = x - x.mean()
    if np.allclose(center, 0):
        return np.nan, np.nan
    slope = float((center @ y) / (center @ center))
    return slope, float(y.mean() - slope * x.mean())


def _zone_data(frame, measure, age_min, effective):
    source, generated = f"phi_source__{measure}", f"phi_generated__{measure}"
    data = frame.copy()
    # Use the native frozen standardized axis on both sides of the comparison.
    if {source, generated} <= set(data):
        data["zone_delta"] = data[generated] - data[source]
    else:
        data["zone_delta"] = np.nan
    eligible = data[["source_age", "target_age"]].min(axis=1).ge(age_min)
    if effective:
        eligible &= data.ratio.ge(.5)
    return data[eligible & np.isfinite(data.achieved) & np.isfinite(data.zone_delta)]


def _paired_models(models, panel):
    if panel == "sd_vs_finetuning":
        for model in models:
            if model.startswith("ours@"):
                comparator = "SD15_vanilla@" + model.split("@", 1)[1]
                if comparator in models:
                    yield model, comparator
    else:
        for model in models:
            if model.startswith("ours"):
                for comparator in ("SAM", "FADING", "FRAN", "HRFAE"):
                    if comparator in models:
                        yield model, comparator


def _slopes(frame, panel, policy, age_mins, refs, n_boot, rng, min_reference_gap):
    rows, paired = [], []
    reference = refs.set_index("measure").to_dict("index")
    models = sorted(frame.model_name.unique())
    comparisons = list(_paired_models(models, panel))
    if panel == "sd_vs_finetuning":
        for match in _strength_matches(frame).itertuples():
            if (match.model, match.sd15) not in comparisons:
                comparisons.append((match.model, match.sd15))
    for measure in MEASURES:
        for effective in (False, True):
            data = _zone_data(frame, measure, age_mins[measure], effective)
            info = dict(panel=panel, policy=policy, measure=measure,
                        sample="effective" if effective else "all", min_age=age_mins[measure])
            for model in models:
                group = data[data.model_name.eq(model)].reset_index(drop=True)
                x, y = group.achieved.to_numpy(float), group.zone_delta.to_numpy(float)
                reference_row = reference.get(measure, {})
                for intercept in (False, True):
                    slope, offset = _fit(x, y, intercept)
                    draws = np.array([_fit(x[i], y[i], intercept) for i in _draws(group, n_boot, rng)
                                      ]).reshape(-1, 2) if np.isfinite(slope) else np.empty((0, 2))
                    latam = reference_row.get("latam_cross", np.nan)
                    ffhq = reference_row.get("ffhq", np.nan)
                    gap = ffhq - latam
                    pi = (slope - latam) / gap if abs(gap) >= min_reference_gap else np.nan
                    side = ("toward_FFHQ" if pi > 0 else "opposite_FFHQ" if pi < 0 else "at_LATAM"
                            ) if np.isfinite(pi) else "undefined"
                    rows.append({**info, "model": model, "fit": "intercept" if intercept else "origin",
                                 "n": len(group), "n_identities": group.identity_id.nunique(),
                                 "status": ("no_edit" if model == "source_noedit" else
                                            "ok" if np.isfinite(slope) else "insufficient_age_signal"),
                                 "slope": slope, "slope_low": _ci(draws[:, 0])[0],
                                 "slope_high": _ci(draws[:, 0])[1], "intercept": offset,
                                 "intercept_low": _ci(draws[:, 1])[0], "intercept_high": _ci(draws[:, 1])[1],
                                 **reference_row, "bias_vs_latam_cross": slope-latam,
                                 "pi": pi, "direction_from_latam": side})
            for a, b in comparisons:
                cols = ["sample_id", "identity_id", "achieved", "zone_delta"]
                joined = data.loc[data.model_name.eq(a), cols].merge(
                    data.loc[data.model_name.eq(b), cols], on=["sample_id", "identity_id"],
                    suffixes=("_a", "_b"), validate="one_to_one")
                x1, y1, x2, y2 = joined[["achieved_a", "zone_delta_a", "achieved_b", "zone_delta_b"]].to_numpy().T
                delta = _fit(x1, y1)[0] - _fit(x2, y2)[0]
                draws = [_fit(x1[i], y1[i])[0] - _fit(x2[i], y2[i])[0]
                         for i in _draws(joined, n_boot, rng)] if np.isfinite(delta) else []
                lo, hi = _ci(draws)
                paired.append({**info, "model_a": a, "model_b": b, "n": len(joined),
                               "n_identities": joined.identity_id.nunique(),
                               "delta_slope": delta, "ci_low": lo, "ci_high": hi})
    return rows, paired


def _frontier(frame, panel, policy, n_boot, rng):
    bins, fixed = [], []
    for model, group in frame.groupby("model_name"):
        data = group[np.isfinite(group.achieved) & np.isfinite(group.adaface_id_source)].copy()
        data["bin"] = pd.cut(data.achieved, [0, 10, 20, 30, np.inf], right=False,
                             labels=["0–10", "10–20", "20–30", "30+"])
        info = dict(panel=panel, policy=policy, model=model)
        for label, subset in data.groupby("bin", observed=True):
            point, draws = _means(subset, ["achieved", "adaface_id_source"], n_boot, rng)
            lo, hi = _ci(draws[:, 1])
            bins.append({**info, "bin": label, "n": len(subset), "n_identities": subset.identity_id.nunique(),
                         "age_change": point[0], "adaface": point[1], "ci_low": lo, "ci_high": hi})
        local = data[data.achieved.between(20, 30)].reset_index(drop=True)
        x = local.achieved.to_numpy(float) - 25
        y = local.adaface_id_source.to_numpy(float)
        def at_25(x, y):
            return _fit(x, y, intercept=True)[1] if len(x) and x.min() <= 0 <= x.max() else np.nan
        point = at_25(x, y)
        draws = [at_25(x[i], y[i]) for i in _draws(local, n_boot, rng)] if np.isfinite(point) else []
        lo, hi = _ci(draws)
        fixed.append({**info, "n_near_25": len(local), "adaface_at_25": point,
                      "ci_low": lo, "ci_high": hi,
                      "status": "ok" if np.isfinite(point) else "no_support_at_25"})
    return bins, fixed


def icc_2_1(measurements):
    """Absolute-agreement ICC(2,1), as used by module 1."""
    x = np.asarray(measurements, float)
    x = x[np.isfinite(x).all(axis=1)]
    n, k = x.shape
    if n < 2 or k < 2:
        return np.nan
    grand, row, column = x.mean(), x.mean(axis=1), x.mean(axis=0)
    msr = k * np.sum((row-grand)**2) / (n-1)
    msc = n * np.sum((column-grand)**2) / (k-1)
    mse = np.sum((x-row[:, None]-column[None, :]+grand)**2) / ((n-1)*(k-1))
    denominator = msr + (k-1)*mse + k*(msc-mse)/n
    return float((msr-mse)/denominator) if denominator > 0 else np.nan


def _icc(ref_root, metadata, n_boot, rng):

    path = ref_root / "train_features.parquet"
    if not path.is_file():
        return pd.DataFrame([{"status": "missing_train_features.parquet"}])
    frame = pd.read_parquet(path)
    config = metadata.get("config", {})
    limit = config.get("retest_max_expression_delta")
    minimum = max(2, config.get("min_retest_pairs", 10))
    frame = frame[~frame.identity_id.astype(str).str.startswith("fairface::")]
    if "population_source" in frame:
        frame = frame[frame.population_source.ne("fairface_latino_hispanic")]
    frame = frame.drop_duplicates(["identity_id", "image_sha256"])
    if limit is not None and not {"smile_score", "jaw_open_score"} & set(frame):
        return pd.DataFrame([{"status": "missing_expression_columns"}])
    rows = []
    for label, selected in [("18–29", frame[frame.age.ge(18) & frame.age.lt(30)]),
                             ("30+", frame[frame.age.ge(30)])]:
        pairs = {m: [] for m in MEASURES}
        for identity, group in selected.groupby("identity_id"):
            for a, b in combinations(group.to_dict("records"), 2):
                if abs(a["age"] - b["age"]) > 1:
                    continue
                keys = [k for k in ("smile_score", "jaw_open_score") if k in group]
                if limit is not None and any(not np.isfinite([a[k], b[k]]).all() or
                                             abs(a[k]-b[k]) > limit for k in keys):
                    continue
                for measure in MEASURES:
                    v = [a.get("phi__"+measure, np.nan), b.get("phi__"+measure, np.nan)]
                    if np.isfinite(v).all():
                        pairs[measure].append([identity, *v])
        for measure, records in pairs.items():
            pair = pd.DataFrame(records, columns=["identity_id", "a", "b"])
            values = pair[["a", "b"]].to_numpy(float)
            n_ids = pair.identity_id.nunique()
            icc = icc_2_1(values) if len(pair) >= minimum and n_ids >= 2 else np.nan
            lo, hi = _ci([icc_2_1(values[i]) for i in _draws(pair, n_boot, rng)]) if np.isfinite(icc) else (np.nan, np.nan)
            rows.append(dict(measure=measure, age_range=label, icc=icc, n_pairs=len(pair),
                             n_identities=n_ids, ci_low=lo, ci_high=hi,
                             extends_to_18=label=="18–29" and np.isfinite(icc) and icc>=.30,
                             status="ok" if np.isfinite(icc) else "insufficient_retests"))
    return pd.DataFrame(rows)


def _strength_matches(frame):
    rows = []
    means = frame.groupby("model_name").achieved.agg(["mean", "count"])
    baseline = means[means.index.str.startswith("SD15_vanilla@")].dropna()
    for model, row in means[means.index.str.startswith("ours@")].dropna().iterrows():
        if baseline.empty:
            break
        other = (baseline["mean"]-row["mean"]).abs().idxmin()
        rows.append(dict(model=model, sd15=other, achieved_ours=row["mean"],
                         achieved_sd15=baseline.loc[other, "mean"],
                         achieved_gap=row["mean"]-baseline.loc[other, "mean"],
                         n_ours=row["count"], n_sd15=baseline.loc[other, "count"]))
    return pd.DataFrame(rows)


def _fading_coverage(long, drive):
    source = long[long.model_name.eq("source_noedit")].copy()
    if source.empty:
        source = long.drop_duplicates("sample_id").copy()
    fading = long[long.model_name.eq("FADING")].set_index("sample_id")
    records = []
    for row in source.itertuples():
        present = row.sample_id in fading.index
        prediction = fading.loc[row.sample_id] if present else None
        path = prediction.get("generated_path") if present else None
        if not isinstance(path, str) or not Path(path).is_file():
            for root in (drive / "paper_long_gap_counterfactual_v1",
                         drive / "paper_long_gap_counterfactual_v1/.state/generation",
                         drive / "paper_long_gap_counterfactual_v1/generation_run/generation"):
                candidate = root / "generated" / "FADING" / str(row.identity_id) / f"{row.sample_id}.png"
                if candidate.is_file():
                    path = str(candidate)
                    break
        has_image = isinstance(path, str) and Path(path).is_file()
        has_age = present and np.isfinite(prediction.achieved)
        status = ("metrics_available" if has_age else "image_needs_measurement" if has_image
                  else "no_saved_image_found")
        records.append(dict(sample_id=row.sample_id, identity_id=row.identity_id,
                            source_path=getattr(row, "source_path", None), target_age=row.target_age,
                            status=status, generated_path=path))
    return pd.DataFrame(records)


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


def _aggregate_reference(table, root, n_boot, rng):
    selected = table[table.apply(lambda row: (row.source_age, row.target_age) in AGES, axis=1)]
    selected = selected[selected.attribute.isin(MEASURES)]
    if "extrapolated" in selected:
        selected = selected[~selected.extrapolated]
    rows = []
    for measure, group in selected.groupby("attribute"):
        if len(group) == len(AGES):
            for design, column in (("transversal", "d_C_cross_sectional"), ("longitudinal", "d_C")):
                rows.append(dict(measure=measure, design=design, estimate=(group.d_P-group[column]).mean(),
                                 ci_low=np.nan, ci_high=np.nan, status="no_bootstrap_inputs"))
    if not (root / "references.npz").is_file() or not rows:
        return pd.DataFrame(rows)
    try:
        ref, d = _load_reference(root)
    except (OSError, ValueError) as exc:
        return pd.DataFrame([{**row, "status": f"reference_unavailable: {exc}"} for row in rows])
    keys = {"c_age", "c_phi", "c_ids", "c_capture", "p_age", "p_phi"}
    if not keys <= set(d):
        # The same standardized values can be rebuilt from the frozen feature tables.
        train, proxy = root / "train_features.parquet", root / "proxy_features.parquet"
        if not train.is_file() or not proxy.is_file():
            return pd.DataFrame(rows)
        c, p = pd.read_parquet(train), pd.read_parquet(proxy)
        columns = ["phi__" + a for a in ref.attributes]
        capture = ["is_grayscale", "log_min_side", "blur_laplacian_var"]
        d = dict(c_age=c.age.to_numpy(), c_phi=(c[columns].to_numpy(float)-ref.mean)/ref.sd,
                 c_ids=c.identity_id.astype(str).to_numpy(), p_age=p.age.to_numpy(),
                 p_phi=(p[columns].to_numpy(float)-ref.mean)/ref.sd,
                 c_capture=c.reindex(columns=capture, fill_value=0).to_numpy(float))
    _, ids = np.unique(d["c_ids"], return_inverse=True)
    ordering = np.argsort(ids, kind="stable")
    clusters = np.split(ordering, np.cumsum(np.bincount(ids))[:-1])
    if len(clusters) < 2:
        return pd.DataFrame(rows)
    p_groups = [d["p_phi"][d["p_age"] == age] for age in ref.p_ages]
    if any(not len(group) for group in p_groups):
        return pd.DataFrame(rows)
    # The same identity/FFHQ draw supplies all three transitions in each replicate.
    source, target = np.array(AGES).T
    contrast = (spline_basis(np.clip(target, *ref.support), ref.knots) -
                spline_basis(np.clip(source, *ref.support), ref.knots)).mean(axis=0)
    use_long = d.get("c_longitudinal", ~np.char.startswith(d["c_ids"].astype(str), "fairface::"))
    draws = {"transversal": [], "longitudinal": []}
    for _ in range(n_boot):
        sample = [clusters[j] for j in rng.integers(0, len(clusters), len(clusters))]
        ix = np.concatenate(sample)
        draws_ids = np.repeat(np.arange(len(sample)), [len(i) for i in sample])
        keep = use_long[ix]
        long = fit_panel_fe(d["c_age"][ix][keep], d["c_phi"][ix][keep],
                               draws_ids[keep], ref.knots, d["c_capture"][ix][keep])
        basis = spline_basis(d["c_age"][ix], ref.knots)
        pooled = np.full_like(long, np.nan)
        for j in range(len(ref.attributes)):
            y = d["c_phi"][ix, j]
            valid = np.isfinite(y) & np.isfinite(d["c_capture"][ix]).all(axis=1)
            if valid.any():
                pooled[:, j] = np.linalg.lstsq(basis[valid], y[valid], rcond=None)[0]
        proxy_mean = np.array([np.nanmean(v[rng.integers(0, len(v), len(v))], axis=0) for v in p_groups])
        ffhq = np.array([(np.interp(target, ref.p_ages, v)-np.interp(source, ref.p_ages, v)).mean()
                         for v in proxy_mean.T])
        draws["transversal"].append(ffhq - contrast @ pooled)
        draws["longitudinal"].append(ffhq - contrast @ long)
    for row in rows:
        j = ref.attributes.index(row["measure"])
        row["ci_low"], row["ci_high"] = _ci(np.asarray(draws[row["design"]])[:, j])
        row["status"] = "ok" if np.isfinite(row["ci_low"]) else "bootstrap_unavailable"
    return pd.DataFrame(rows)


def _paper(e1, e2, fixed, refs):
    e1 = e1.query("panel == 'long_gap' and policy == 'original'").set_index("model")
    e2 = e2.query("panel == 'long_gap' and policy == 'original' and sample == 'all' and fit == 'origin'")
    fixed = fixed.query("panel == 'long_gap' and policy == 'original'").set_index("model")
    rows = []
    components = ["wrinkle_forehead", "wrinkle_nasolabial", "geom_jaw_sag"]
    for model, group in e2.groupby("model"):
        row = dict(model=model, achieved=e1.loc[model].get("achieved"), effective=e1.loc[model].get("effective_0.5"),
                   adaface_at_25=fixed.loc[model].get("adaface_at_25"),
                   status=e1.loc[model]["status"])
        by_measure = group.set_index("measure")
        for measure in components:
            result = by_measure.loc[measure]
            row[f"b_{measure}"] = result.slope
            row[f"n_{measure}"] = result.n
            row[f"direction_{measure}"] = result.direction_from_latam
        rows.append(row)
    if "FADING" not in set(e1.index):
        rows.append({"model": "FADING", "status": "no_long_gap_metrics; see E5"})
    for model, column in (("LATAM transversal", "latam_cross"), ("FFHQ", "ffhq")):
        row = {"model": model}
        for measure in components:
            r = refs[refs.measure.eq(measure)]
            row[f"b_{measure}"] = r[column].iloc[0] if len(r) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run(drive="/content/drive/MyDrive", output="/content/parche_evaluacion.xlsx", *,
        n_boot=2000, seed=2026, min_reference_gap=.001, panel_paths=None):
    """Export a single XLSX. Drive inputs are read in place."""
    from tempfile import NamedTemporaryFile
    from openpyxl.chart import ScatterChart, Reference, Series
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    drive, output = Path(drive).resolve(), Path(output).resolve()
    if output == drive or drive in output.parents or Path("/content/drive") in output.parents:
        raise ValueError("El Excel debe guardarse fuera de Drive.")
    if n_boot < 1 or min_reference_gap <= 0:
        raise ValueError("n_boot y min_reference_gap deben ser positivos.")
    root = drive / "aging_bias_references_v2"
    metadata = json.loads((root / "references.json").read_text(encoding="utf-8"))["metadata"]
    contrasts = pd.read_csv(root / "population_contrasts.csv")
    refs = _reference_slopes(contrasts)
    rng = np.random.default_rng(seed)
    panels, provenance = {}, []
    for panel, defaults in PANELS.items():
        locations = (panel_paths or {}).get(panel, defaults)
        if isinstance(locations, (str, Path)):
            locations = (locations,)
        frame, location = _read_panel(drive, locations)
        panels[panel] = _prepare(frame)
        if panels[panel].empty:
            raise ValueError(f"El panel {panel} no contiene transiciones de envejecimiento.")
        provenance.append(dict(panel=panel, input=str(location), n_rows=len(panels[panel])))

    baseline_age = metadata.get("reliability_policy", {}).get("retest_min_age")
    baseline_age = 30 if baseline_age is None else baseline_age
    icc = _icc(root, metadata, n_boot, rng)
    active = set(contrasts.attribute)
    extended = (set(icc.loc[icc.extends_to_18, "measure"]) & active
                if "extends_to_18" in icc else set())
    effectiveness, slopes, paired, frontier, fixed = [], [], [], [], []
    for panel, frame in panels.items():
        print(f"{panel}: {len(frame):,} filas; calculando E1–E3", flush=True)
        effectiveness.extend(_effectiveness(frame, panel, "original", n_boot, rng))
        f, z = _frontier(frame, panel, "original", n_boot, rng)
        frontier.extend(f)
        fixed.extend(z)
        a, b = _slopes(frame, panel, "original", dict.fromkeys(MEASURES, baseline_age),
                       refs, n_boot, rng, min_reference_gap)
        slopes.extend(a)
        paired.extend(b)
        if extended:
            # E1/E3 are operational and do not need a regional ICC. Show their
            # coverage sensitivity on age-eligible panels for the extended measures.
            for policy, age in (("age_eligible_original", baseline_age), ("E4_extended", 18)):
                subset = frame[frame[["source_age", "target_age"]].min(axis=1).ge(age)]
                effectiveness.extend(_effectiveness(subset, panel, policy, n_boot, rng))
                f, z = _frontier(subset, panel, policy, n_boot, rng)
                frontier.extend(f)
                fixed.extend(z)
            a, b = _slopes(frame, panel, "E4_extended",
                           {m: 18 if m in extended else baseline_age for m in MEASURES},
                           refs, n_boot, rng, min_reference_gap)
            slopes.extend(a)
            paired.extend(b)

    e1, e2, e3 = map(pd.DataFrame, (effectiveness, slopes, fixed))
    e5 = _fading_coverage(panels["long_gap"], drive)
    print("E5 FADING:", e5.status.value_counts().to_dict(), flush=True)
    print("E6: calculando el IC conjunto del módulo 1", flush=True)
    e6 = _aggregate_reference(contrasts, root, n_boot, rng)
    notes = pd.DataFrame([
        ("E1", "Edición efectiva si Δ FairFace / salto solicitado ≥ 0.5; 0.33 y 0.67 son sensibilidad."),
        ("E2", f"Pendiente en DE/año; π se omite si la brecha entre referencias es menor que {min_reference_gap:g}. π negativo indica dirección opuesta a FFHQ."),
        ("E3", "AdaFace a +25 se estima entre +20 y +30, solo con soporte alrededor de +25. En el gráfico, azul a naranja indica pendiente superior baja a alta; gris indica falta de pendiente."),
        ("E4", "ICC por identidad con la misma regla de pares. La extensión solo afecta a las medidas activas que pasan ICC ≥ 0.30."),
        ("E5", "Inventario exacto del long gap. Las imágenes sin métricas y los casos ausentes requieren otra corrida."),
        ("E6", "FFHQ menos LATAM; se promedian las tres transiciones dentro de cada réplica."),
        ("E7", "Resumen del panel largo. Una celda vacía indica falta de soporte o de datos."),
        ("IC", f"Bootstrap por identidad, {n_boot} réplicas, semilla {seed}. En E6 FFHQ se remuestrea por imagen y grupo de edad."),
    ] + [(row["panel"], f'{row["input"]} | {row["n_rows"]} filas de envejecimiento')
         for row in provenance], columns=["section", "reading"])
    sheets = {"E1": e1, "E1.1 Lectura": notes, "E2": e2,
              "E2.1 Pareadas": pd.DataFrame(paired), "E2.2 Referencias": refs,
              "E2.3 Strength": _strength_matches(panels["sd_vs_finetuning"]),
              "E3": pd.DataFrame(frontier), "E3.1 AdaFace a 25": e3, "E4": icc,
              "E5": e5, "E6": e6, "E7": _paper(e1, e2, e3, refs)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            for name, table in sheets.items():
                if not len(table.columns):
                    table = pd.DataFrame([{"status": "no_data"}])
                table.to_excel(writer, sheet_name=name, index=False)
            for ws in writer.book:
                ws.freeze_panes = "B2"
                ws.auto_filter.ref = ws.dimensions
                for j, column in enumerate(ws.iter_cols(), 1):
                    ws.column_dimensions[get_column_letter(j)].width = min(
                        100 if ws.title == "E1.1 Lectura" else 44,
                        max(13, max(len(str(c.value or "")) for c in column)+2))
                    column[0].fill = PatternFill("solid", fgColor="18334B")
                    column[0].font = Font(color="FFFFFF", bold=True)
                    for cell in column[1:]:
                        if isinstance(cell.value, float):
                            cell.number_format = "0.0000"
            bins = sheets["E3"]
            if not bins.empty:
                chart = ScatterChart()
                chart.title = "Edad lograda e identidad | long gap"
                chart.x_axis.title, chart.y_axis.title = "Cambio estimado en años", "AdaFace"
                ws = writer.book["E3"]
                colors = e2.query("panel == 'long_gap' and policy == 'original' and "
                                  "sample == 'all' and fit == 'origin' and measure == 'zone_upper'").set_index("model").slope
                valid_colors = colors.dropna()
                for model, rows in bins.query("panel == 'long_gap' and policy == 'original'").groupby("model"):
                    start, end = int(rows.index[0])+2, int(rows.index[-1])+2
                    series = Series(Reference(ws, min_col=8, min_row=start, max_row=end),
                                    Reference(ws, min_col=7, min_row=start, max_row=end), title=model)
                    series.marker.symbol = "circle"
                    slope = colors.get(model, np.nan)
                    if np.isfinite(slope):
                        low, high = valid_colors.min(), valid_colors.max()
                        fraction = (slope-low)/(high-low) if high>low else .5
                        color = f"{int(48+178*fraction):02X}55{int(210-164*fraction):02X}"
                    else:
                        color = "777777"
                    series.marker.graphicalProperties.solidFill = color
                    series.marker.graphicalProperties.line.solidFill = color
                    series.graphicalProperties.line.noFill = True
                    chart.series.append(series)
                if chart.series:
                    ws.add_chart(chart, "M2")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
