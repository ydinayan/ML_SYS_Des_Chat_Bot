import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from finance_io import (
    DATA,
    OUTPUT,
    ROOT,
    read_jsonl,
    read_turns,
    run_directory,
    write_json,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier

CONTEXT_OPTIONS = (0, 2, 4)
SEED = 917


def feature_text(history, window):
    current = history[-1][1] or "empty_turn"
    previous = history[-window - 1 : -1] if window else []
    context = " ".join(f"previous_{role} {text}" for role, text in previous)
    return f"current_customer {current} {context}"


def dialogue_split(identifier):
    bucket = (
        int(hashlib.sha256(f"{SEED}:{identifier}".encode()).hexdigest()[:8], 16) % 100
    )
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"


def examples(dialogues, labels, synthetic=False):
    for identifier, turns in dialogues.items():
        history = []
        for number, role, text in turns:
            history.append((role, text))
            label = labels.get((identifier, number))
            if role == "customer" and label is not None:
                yield (
                    "train" if synthetic else dialogue_split(identifier),
                    history[-5:],
                    label,
                )


def fit_classifier(features, targets):
    return LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        C=2,
        max_iter=150,
        random_state=SEED,
    ).fit(features, targets)


def thresholds_for(probabilities, truth):
    candidates = np.arange(0.10, 0.96, 0.05)
    return float(
        max(
            candidates,
            key=lambda threshold: f1_score(truth, probabilities >= threshold),
        )
    )


def fit_partition(splits, window):
    def texts(part):
        return [feature_text(history, window) for history, _ in splits[part]]

    def labels(part):
        return np.array([label for _, label in splits[part]])

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=45_000,
        sublinear_tf=True,
        dtype=np.float64,
    )
    train_x = vectorizer.fit_transform(texts("train"))
    dev_x = vectorizer.transform(texts("dev"))
    train_y, dev_y = labels("train"), labels("dev")
    classifier = OneVsRestClassifier(
        LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            C=2,
            max_iter=150,
            random_state=SEED,
        )
    ).fit(train_x, train_y)
    flags = [fit_classifier(train_x, train_y == label) for label in (0, 1)]
    thresholds = [
        thresholds_for(flag.predict_proba(dev_x)[:, 1], dev_y == label)
        for label, flag in enumerate(flags)
    ]
    dev_f1 = f1_score(dev_y, classifier.predict(dev_x), average="macro")
    return {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "flags": flags,
        "thresholds": thresholds,
        "context": window,
    }, float(dev_f1)


def predict_labels(model, histories):
    features = model["vectorizer"].transform(
        [feature_text(history, model["context"]) for history in histories]
    )
    labels = model["classifier"].predict(features)
    flags = [
        head.predict_proba(features)[:, 1] >= threshold
        for head, threshold in zip(model["flags"], model["thresholds"], strict=True)
    ]
    return labels, flags


def train(model_path=OUTPUT / "baseline.joblib"):
    started = perf_counter()
    raw = read_turns(ROOT / "data/multidogo_finance/unannotated/finance.tsv")
    eda = json.loads(
        (ROOT / "notebooks/multidogo_finance_llm_labels.json").read_text(
            encoding="utf-8"
        )
    )
    original_labels = {
        (identifier, int(turn)): label for identifier, turn, label in eda["labels"]
    }
    generated = read_turns(DATA / "train/finance.tsv")
    synthetic_labels = {
        (row["conversationId"], row["turnNumber"]): 0 if row["negative"] else 1
        for row in read_jsonl(DATA / "train/labels.jsonl")
    }
    splits = defaultdict(list)
    for partition, history, label in examples(raw, original_labels):
        splits[partition].append((history, label))
    for partition, history, label in examples(
        generated, synthetic_labels, synthetic=True
    ):
        splits[partition].append((history, label))
    assert sum(map(len, splits.values())) == len(original_labels) + len(
        synthetic_labels
    )
    best_model, best_score = None, -1
    trials = []
    for window in CONTEXT_OPTIONS:
        model, score = fit_partition(splits, window)
        trials.append({"previous_turns": window, "dev_macro_f1": score})
        print(f"Previous turns: {window}; dev macro-F1: {score:.4f}", flush=True)
        if window > 0 and score > best_score:
            best_model, best_score = model, score
    test_histories, truth = zip(*splits["test"], strict=True)
    prediction, flags = predict_labels(best_model, test_histories)
    metrics = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro")),
    }
    for label, name in enumerate(("negative", "urgent")):
        precision, recall, f1, _ = precision_recall_fscore_support(
            np.asarray(truth) == label,
            flags[label],
            average="binary",
            zero_division=0,
        )
        metrics[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    output = run_directory("train")
    draft = output / "baseline.joblib"
    joblib.dump(best_model, draft, compress=3)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    draft.replace(model_path)
    report = {
        "split_seed": SEED,
        "labels": eda["categories"],
        "dialogues": dict(
            (p, sum(dialogue_split(id_) == p for id_ in raw))
            for p in ("train", "dev", "test")
        ),
        "examples": {p: len(items) for p, items in splits.items()},
        "synthetic_train_examples": len(synthetic_labels),
        "trials": trials,
        "selection_rule": "Highest dev macro-F1 with at least one previous turn, per system design. Zero turns is an ablation.",
        "selected_context": best_model["context"],
        "flag_thresholds": best_model["thresholds"],
        "multidogo_test": metrics,
        "training_seconds": round(perf_counter() - started, 2),
    }
    write_json(output / "baseline_training.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(f"Training report: {output / 'baseline_training.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=OUTPUT / "baseline.joblib",
        help="Destination for the trained model",
    )
    train(parser.parse_args().model_path)
