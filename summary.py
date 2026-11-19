"""Aggregate validated experimental repeats by model and training percentage."""

from collections import defaultdict
from math import isfinite
from statistics import mean, stdev


METRICS = (
    "train_seconds", "inference_seconds",
    "train_peak_rss_mib", "inference_peak_rss_mib",
    "train_energy_kwh", "inference_energy_kwh",
    "accuracy", "precision", "recall", "f1",
)


def _summary_row(model, percent, expected_n, status, issues, samples):
    row = {
        "model": model, "train_percent": percent,
        "n": len(samples), "expected_n": expected_n,
        "status": status, "issues": " | ".join(issues),
    }
    for metric in METRICS:
        values = [sample[metric] for sample in samples]
        row[metric + "_mean"] = mean(values) if values else None
        row[metric + "_std"] = stdev(values) if len(values) >= 2 else None
    return row


def build_summary(rows, settings, validate_row):
    """Report each planned group, including diagnostics for discarded input.

    The caller supplies the same row validator as the experiment verifier.
    An ambiguous (duplicated) seed contributes no sample. Incomplete groups
    show statistics for the valid samples and leave undefined cells empty.
    """
    for field in ("models", "train_percents", "seeds"):
        values = settings[field]
        if not values or len(set(values)) != len(values):
            raise ValueError(f"Deney ayarı boş veya yinelenmiş değer içeriyor: {field}")
    seeds = settings["seeds"]
    groups = {
        (model, percent): defaultdict(list)
        for model in settings["models"] for percent in settings["train_percents"]
    }
    problems = defaultdict(list)
    unexpected = []
    for line, row in enumerate(rows, start=2):
        model = row.get("model", "")
        raw_percent = row.get("train_percent", "")
        try:
            group = (model, int(str(raw_percent)))
            observations = groups[group]
        except (KeyError, ValueError):
            reason = f"CSV satırı {line}: beklenmeyen model/boyut, seed={row.get('seed')!r}"
            unexpected.append(_summary_row(model, raw_percent, 0, "unexpected", [reason], []))
            continue
        try:
            seed = int(str(row["seed"]))
            if seed not in seeds:
                raise ValueError
        except (ValueError, KeyError):
            problems[group].append(f"CSV satırı {line}: geçersiz veya beklenmeyen seed={row.get('seed')!r}")
            continue
        observations[seed].append((line, row))

    report = []
    for (model, percent), observations in groups.items():
        issues = problems[model, percent]
        samples = []
        missing = []
        for seed in seeds:
            entries = observations.get(seed, [])
            if not entries:
                missing.append(str(seed))
                continue
            if len(entries) > 1:
                lines = ", ".join(str(line) for line, _ in entries)
                issues.append(f"seed={seed} yinelenmiş (CSV satırları {lines})")
                continue
            line, row = entries[0]
            try:
                if None in row:
                    raise ValueError("CSV satırında başlıksız sütun var")
                validate_row(row)
                sample = {metric: float(row[metric]) for metric in METRICS}
                if not all(isfinite(value) for value in sample.values()):
                    raise ValueError("Metriklerde sonlu olmayan değer var")
                samples.append(sample)
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                issues.append(f"CSV satırı {line}, seed={seed}: {error}")
        if missing:
            issues.append("Eksik tohumlar: " + ", ".join(missing))
        status = "incomplete" if issues else "complete"
        report.append(_summary_row(model, percent, len(seeds), status, issues, samples))
    return report + unexpected
