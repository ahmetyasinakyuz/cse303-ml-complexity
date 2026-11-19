"""Tek bir model/veri oranı/tohum birleşiminin CPU deneyi."""

import hashlib
import pickle
from time import perf_counter

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from dataset import load_data, split_indices
from models import build_model


def index_digest(indices):
    return hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()


def run_one(config, name, seed, percent, resources):
    X, y = load_data()
    train, test = split_indices(y, seed, percent, X=X)
    X_train, y_train = X[train], y[train]
    X_test, y_test = X[test], y[test]
    del X, y
    settings = config["experiment"]
    row = dict(model=name, seed=seed, train_percent=percent, n_train=len(train),
               n_test=len(test), n_features=X_train.shape[1],
               train_indices_sha256=index_digest(train), test_indices_sha256=index_digest(test))

    def fit():
        return build_model(name, config, seed).fit(X_train, y_train)

    with threadpool_limits(limits=1):
        if resources:
            from measurement import measure_phase

            window = settings["min_phase_seconds"]
            model, train_stats = measure_phase(fit, phase="train", min_seconds=window)
            prediction, infer_stats = measure_phase(
                lambda: model.predict(X_test), phase="inference", min_seconds=window
            )
            for prefix, stats in (("train", train_stats), ("inference", infer_stats)):
                row.update({f"{prefix}_{k}": v for k, v in stats.items()})
        else:
            start = perf_counter()
            model = fit()
            row["train_seconds"] = perf_counter() - start
            start = perf_counter()
            prediction = model.predict(X_test)
            row["inference_seconds"] = perf_counter() - start

    positive = settings["positive_class"]
    negative = (set(y_test) - {positive}).pop()
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[negative, positive]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, prediction, average="binary", pos_label=positive, zero_division=0
    )
    row.update(positive_class=positive, accuracy=float(accuracy_score(y_test, prediction)),
               precision=float(precision), recall=float(recall), f1=float(f1),
               tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
               model_pickle_bytes=len(pickle.dumps(model, protocol=5)))
    return row
