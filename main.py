"""Kurulum, örnek deney, tam matris ve sonuç doğrulama giriş noktası."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import NamedTemporaryFile
import tomllib

from summary import build_summary

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.toml"


def jobs(settings):
    order = list(itertools.product(settings["models"], settings["seeds"], settings["train_percents"]))
    random.Random(settings["order_seed"]).shuffle(order)
    return order


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    with NamedTemporaryFile("w", dir=path.parent, prefix="." + path.name, suffix=".tmp",
                            encoding="utf-8", newline="", delete=False) as file:
        temp = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def key(row):
    return row["model"], int(row["seed"]), int(row["train_percent"])


def make_row_validator(settings):
    import numpy as np
    from dataset import load_data, split_indices
    from experiments import index_digest
    from measurement import TASK_SUFFIX, validate_phase_energy

    X, y = load_data()
    groups = np.unique(X, axis=0, return_inverse=True)[1]
    expected = {}
    for seed in settings["seeds"]:
        test_digest = None
        for percent in settings["train_percents"]:
            train, test = split_indices(y, seed, percent, X=X)
            digest = index_digest(test)
            if test_digest is not None and test_digest != digest:
                raise ValueError(f"Tohum {seed} için sabit test kümesi bozuldu.")
            if np.intersect1d(groups[train], groups[test]).size:
                raise ValueError(f"Eğitim ve test arasında ortak özellik grubu var: {seed}, %{percent}")
            test_digest = digest
            expected[seed, percent] = (
                len(train), len(test), index_digest(train), digest,
                int(np.count_nonzero(y[test] == settings["positive_class"])),
            )
    n_features = X.shape[1]

    def validate(row):
        name, seed, percent = key(row)
        if name not in settings["models"] or (seed, percent) not in expected:
            raise ValueError(f"Beklenmeyen deney: {key(row)}")
        n_train, n_test, train_hash, test_hash, n_positive = expected[seed, percent]
        if (n_train, n_test, n_features, train_hash, test_hash) != (
            int(row["n_train"]), int(row["n_test"]), int(row["n_features"]),
            row["train_indices_sha256"], row["test_indices_sha256"],
        ):
            raise ValueError(f"Bölme uyuşmuyor: {key(row)}")
        tn, fp, fn, tp = (int(row[col]) for col in ("tn", "fp", "fn", "tp"))
        if (min(tn, fp, fn, tp) < 0 or tn + fp + fn + tp != n_test
                or row["positive_class"] != settings["positive_class"] or tp + fn != n_positive):
            raise ValueError(f"Sınıf sayıları uyuşmuyor: {key(row)}")
        def ratio(numerator, denominator):
            return numerator / denominator if denominator else 0.0
        metrics = ((tp + tn) / n_test, ratio(tp, tp + fp), ratio(tp, tp + fn),
                   ratio(2 * tp, 2 * tp + fp + fn))
        for col, value in zip(("accuracy", "precision", "recall", "f1"), metrics):
            if not math.isclose(float(row[col]), value, abs_tol=1e-12):
                raise ValueError(f"{col} uyuşmuyor: {key(row)}")
        for phase in ("train", "inference"):
            def number(field):
                return float(row[f"{phase}_{field}"])
            for field in ("seconds", "cpu_seconds", "peak_rss_mib"):
                if not (math.isfinite(number(field)) and number(field) > 0):
                    raise ValueError(f"Geçersiz {phase}_{field}: {key(row)}")
            if not (number("peak_rss_mib") >= number("baseline_rss_mib") > 0
                    and number("batch_seconds") >= settings["min_phase_seconds"]
                    and number("batch_calls").is_integer() and number("batch_calls") >= 1
                    and math.isclose(number("batch_seconds"), number("batch_calls") * number("seconds"))):
                raise ValueError(f"Faz ölçümü uyuşmuyor: {key(row)} / {phase}")
            validate_phase_energy(row, phase)
            if not row[f"{phase}_energy_method"].endswith(TASK_SUFFIX):
                raise ValueError(f"Eski enerji ölçüm yöntemi: {key(row)} / {phase}")
        if row["train_energy_method"] != row["inference_energy_method"]:
            raise ValueError(f"Eğitim ve tahmin enerji yöntemleri farklı: {key(row)}")
    return validate


def require_complete(summary_rows):
    issues = [f"{r['model']} %{r['train_percent']}: {r['issues']}"
              for r in summary_rows if r["status"] != "complete"]
    if issues:
        raise ValueError("Eksik veya geçersiz deney verisi:\n" + "\n".join(issues))


def verify(rows, settings, summary_path=None):
    calculated = build_summary(rows, settings, make_row_validator(settings))
    require_complete(calculated)
    if summary_path is not None:
        expected = [{k: "" if v is None else str(v) for k, v in r.items()} for r in calculated]
        if read_rows(summary_path) != expected:
            raise ValueError("summary.csv eksik veya ham verilerle uyuşmuyor. 'summary' komutuyla yeniden üret.")
    print(f"Doğrulandı: {len(rows)} benzersiz koşum, bağımsız bölmeler, metrikler ve iki ölçüm penceresi.")


def environment():
    import psutil
    def sysctl(name):
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    files = [CONFIG, *(ROOT / f for f in ("dataset.py", "models.py", "experiments.py", "measurement.py",
                                          "summary.py", "main.py"))]
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string") if sys.platform == "darwin" else platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total, "training_device": "CPU", "gpu_used": False,
        "threads_per_model": 1, "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in (
            "scikit-learn", "numpy", "scipy", "psutil", "codecarbon", "threadpoolctl")},
        "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
    }


def isolated_job(model, seed, percent, resources):
    args = [sys.executable, str(ROOT / "main.py"), "_worker", model, str(seed), str(percent),
            "resources" if resources else "baseline"]
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    process = subprocess.run(args, env=env, capture_output=True, text=True)
    if process.returncode:
        try:
            failure = json.loads(process.stdout)
            raise WorkerFailure(failure["error_type"], failure["error_message"])
        except (ValueError, KeyError, TypeError):
            detail = process.stderr.strip() or f"İşçi çıkış kodu {process.returncode}"
            raise WorkerFailure("CalledProcessError", detail)
    return json.loads(process.stdout)


class WorkerFailure(RuntimeError):
    def __init__(self, error_type, message):
        self.error_type = error_type
        super().__init__(message)


def run_logged(output, job, resources, validate=None):
    try:
        row = isolated_job(*job, resources=resources)
        if key(row) != job:
            raise ValueError(f"İşçi beklenmeyen deney kimliği döndürdü: {key(row)}")
        if validate is not None:
            validate(row)
        return row
    except (Exception, KeyboardInterrupt) as error:
        model, seed, percent = job
        failure = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "model": model, "seed": seed,
            "train_percent": percent, "mode": "resources" if resources else "baseline",
            "error_type": getattr(error, "error_type", type(error).__name__),
            "error_message": str(error) or type(error).__name__,
        }
        with (output / "failures.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(failure, ensure_ascii=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
        raise


def run_matrix(output, config):
    import fcntl
    from measurement import verify_peak_rss

    # macOS/Linux release this advisory lock automatically when a run exits.
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = environment()
        manifest = output / "environment.json"
        if manifest.exists() and json.loads(manifest.read_text()) != metadata:
            raise ValueError("Kod, ayarlar veya ortam değişti. Yeni deney için --output ile ayrı klasör seç.")
        raw = output / "raw_results.csv"
        if raw.exists() and not manifest.exists():
            raise ValueError("Ham sonuçların ortam kaydı eksik. Yeni deney için ayrı klasör seç.")
        if not manifest.exists():
            manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        rows = read_rows(raw)
        settings = config["experiment"]
        order = jobs(settings)
        validate = make_row_validator(settings)
        summary_path = output / "summary.csv"
        def refresh_summary():
            summary_rows = build_summary(rows, settings, validate)
            write_rows(summary_path, summary_rows)
            return summary_rows

        current = refresh_summary()
        if sum(r["n"] for r in current) != len(rows):
            require_complete(current)
        completed = {key(row) for row in rows}
        probe = output / "ram_check.json"
        if not probe.exists():
            probe.write_text(json.dumps(verify_peak_rss(), indent=2) + "\n")
        for job in order:
            if job in completed:
                continue
            row = run_logged(output, job, resources=True, validate=validate)
            rows.append(row)
            write_rows(raw, rows)
            current = refresh_summary()
            print(f"{len(rows):2}/{len(order)}  {job[0]}  %{job[2]}  seed={job[1]}", flush=True)
        require_complete(current)
        print(f"Tamamlandı: {len(rows)} doğrulanmış koşum, {len(current)} istatistik grubu.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "baseline", "run", "verify", "summary"))
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Deney sonuçları klasörü")
    args = parser.parse_args()
    config = tomllib.loads(CONFIG.read_text())
    if args.command == "prepare":
        from dataset import prepare_data
        print(json.dumps(prepare_data(), ensure_ascii=False, indent=2))
        return
    path = args.output
    settings = config["experiment"]
    if args.command == "verify":
        verify(read_rows(path / "raw_results.csv"), settings, path / "summary.csv")
        return
    path.mkdir(parents=True, exist_ok=True)
    if args.command == "summary":
        import fcntl
        with (path / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            calculated = build_summary(read_rows(path / "raw_results.csv"), settings, make_row_validator(settings))
            write_rows(path / "summary.csv", calculated)
            require_complete(calculated)
        print(f"{len(calculated)} grup yazıldı: {path / 'summary.csv'}")
    elif args.command == "baseline":
        seed = settings["seeds"][0]
        rows = [run_logged(path, (name, seed, 100), resources=False) for name in settings["models"]]
        write_rows(path / "baseline.csv", rows)
        for row in rows:
            print(f"{row['model']:20}  fit {row['train_seconds']:.4f} s  predict "
                  f"{row['inference_seconds']:.4f} s  F1 {row['f1']:.4f}")
    else:
        run_matrix(path, config)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        try:
            from experiments import run_one
            _, _, model, seed, percent, mode = sys.argv
            print(json.dumps(run_one(tomllib.loads(CONFIG.read_text()), model, int(seed),
                                     int(percent), resources=mode == "resources")))
        except Exception as error:
            print(json.dumps({"error_type": type(error).__name__, "error_message": str(error)}))
            sys.exit(1)
    else:
        main()
