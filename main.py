"""Kurulum, örnek deney, tam matris ve sonuç doğrulama giriş noktası."""

import argparse
import csv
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
import tomllib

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
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def key(row):
    return row["model"], int(row["seed"]), int(row["train_percent"])


def verify(rows, settings):
    from dataset import load_data, split_indices
    from experiments import index_digest

    expected = set(jobs(settings))
    if {key(row) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"Deney matrisi eksik veya yinelenmiş ({len(rows)}/{len(expected)}).")
    _, y = load_data()
    for row in rows:
        _, seed, percent = key(row)
        train, test = split_indices(y, seed, percent)
        if (len(train), len(test), index_digest(train), index_digest(test)) != (
            int(row["n_train"]), int(row["n_test"]), row["train_indices_sha256"], row["test_indices_sha256"]
        ):
            raise ValueError(f"Bölme uyuşmuyor: {key(row)}")
        tn, fp, fn, tp = (int(row[col]) for col in ("tn", "fp", "fn", "tp"))
        if (tn + fp + fn + tp != len(test) or row["positive_class"] != settings["positive_class"]
                or tp + fn != sum(y[test] == settings["positive_class"])):
            raise ValueError(f"Sınıf sayıları uyuşmuyor: {key(row)}")
        def ratio(numerator, denominator):
            return numerator / denominator if denominator else 0.0
        metrics = ((tp + tn) / len(test), ratio(tp, tp + fp), ratio(tp, tp + fn),
                   ratio(2 * tp, 2 * tp + fp + fn))
        for col, value in zip(("accuracy", "precision", "recall", "f1"), metrics):
            if not math.isclose(float(row[col]), value, abs_tol=1e-12):
                raise ValueError(f"{col} uyuşmuyor: {key(row)}")
        for phase in ("train", "inference"):
            def number(field):
                return float(row[f"{phase}_{field}"])
            for field in ("seconds", "cpu_seconds", "energy_kwh", "peak_rss_mib", "batch_cpu_energy_kwh"):
                if not (math.isfinite(number(field)) and number(field) > 0):
                    raise ValueError(f"Geçersiz {phase}_{field}: {key(row)}")
            if not (number("peak_rss_mib") >= number("baseline_rss_mib") > 0
                    and number("batch_seconds") >= settings["min_phase_seconds"]
                    and number("batch_calls") >= 1
                    and math.isclose(number("batch_energy_kwh"), number("batch_calls") * number("energy_kwh"))
                    and math.isclose(number("batch_seconds"), number("batch_calls") * number("seconds"))):
                raise ValueError(f"Faz ölçümü uyuşmuyor: {key(row)} / {phase}")
    print(f"Doğrulandı: {len(rows)} benzersiz koşum, ortak bölmeler, metrikler ve iki ölçüm penceresi.")


def environment():
    import psutil
    def sysctl(name):
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    files = [CONFIG, *(ROOT / f for f in ("dataset.py", "models.py", "experiments.py", "measurement.py", "main.py"))]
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
    return json.loads(subprocess.check_output(args, env=env, text=True))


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
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        raw = output / "raw_results.csv"
        rows = read_rows(raw)
        completed = {key(row) for row in rows}
        settings = config["experiment"]
        order = jobs(settings)
        if len(rows) != len(completed) or not completed.issubset(set(order)):
            raise ValueError("Mevcut CSV deney matrisiyle uyuşmuyor.")
        probe = output / "ram_check.json"
        if not probe.exists():
            probe.write_text(json.dumps(verify_peak_rss(), indent=2) + "\n")
        for job in order:
            if job in completed:
                continue
            row = isolated_job(*job, resources=True)
            rows.append(row)
            write_rows(raw, rows)
            print(f"{len(rows):2}/{len(order)}  {job[0]}  %{job[2]}  seed={job[1]}", flush=True)
        verify(rows, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "baseline", "run", "verify"))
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
        verify(read_rows(path / "raw_results.csv"), settings)
        return
    path.mkdir(parents=True, exist_ok=True)
    if args.command == "baseline":
        seed = settings["seeds"][0]
        rows = [isolated_job(name, seed, 100, resources=False) for name in settings["models"]]
        write_rows(path / "baseline.csv", rows)
        for row in rows:
            print(f"{row['model']:20}  fit {row['train_seconds']:.4f} s  predict "
                  f"{row['inference_seconds']:.4f} s  F1 {row['f1']:.4f}")
    else:
        run_matrix(path, config)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        from experiments import run_one
        _, _, model, seed, percent, mode = sys.argv
        print(json.dumps(run_one(tomllib.loads(CONFIG.read_text()), model, int(seed),
                                 int(percent), resources=mode == "resources")))
    else:
        main()
