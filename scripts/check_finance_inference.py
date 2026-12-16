"""Compare the HTTP classifier input and final routes against the fixed test split."""

import hashlib
import json
from collections import Counter

import joblib
import numpy as np
from finance_api import Query
from finance_inference import (
    DemoConversation,
    baseline_path,
    classify,
    local_predict,
    predict,
    service_version,
)
from finance_io import OUTPUT, ROOT, read_turns, write_json
from sklearn.metrics import f1_score
from train_finance_baseline import dialogue_split, feature_text, predict_labels


def test_rows():
    raw = read_turns(ROOT / "data/multidogo_finance/unannotated/finance.tsv")
    data = json.loads(
        (ROOT / "notebooks/multidogo_finance_llm_labels.json").read_text(
            encoding="utf-8"
        )
    )
    labels = {(key, int(i)): label for key, i, label in data["labels"]}
    for key, turns in raw.items():
        if dialogue_split(key) != "test":
            continue
        history = []
        for i, role, text in turns:
            history.append((role, text))
            if role == "customer" and (key, i) in labels:
                yield (key, i), history[-5:], labels[key, i]


def metrics(gold, labels, flags):
    return {
        "macro_f1": float(f1_score(gold, labels, average="macro")),
        "negative_recall": float(flags[0][gold == 0].mean()),
        "urgent_recall": float(flags[1][gold == 1].mean()),
    }


def main():
    model = joblib.load(baseline_path())
    keys, histories, truth = zip(*test_rows(), strict=True)
    truth = np.array(truth)
    labels, flags = predict_labels(model, histories)
    short, short_flags = predict_labels(model, [h[-1:] for h in histories])
    matches = Counter()
    outcomes = []
    for i, history in enumerate(histories):
        message = history[-1][1]
        q = Query(
            message=message, history=[{"role": r, "text": t} for r, t in history[:-1]]
        )
        previous = [(t.role, t.text) for t in q.history]
        chat = DemoConversation(q.message, previous, [], None)
        current = chat.classification_history
        matches["feature_text"] += int(
            feature_text(history, model["context"])
            == feature_text(current, model["context"])
        )
        predicted = classify(model, current)
        matches["class_and_flags"] += int(
            predicted == (labels[i], flags[0][i], flags[1][i])
        )
        body = predict(lambda c: local_predict(model, c), q.message, previous, [])
        outcomes.append(body["action"])
    actions = np.array(outcomes)
    report = {
        "n": len(keys),
        "test_ids_sha256": hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
        "version": {k: v for k, v in service_version("baseline").items() if k != "pid"},
        "context": model["context"],
        "matches": dict(matches),
        "changed_labels": int((labels != short).sum()),
        "offline": metrics(truth, labels, flags),
        "last_only": metrics(truth, short, short_flags),
        "routes": {
            "counts": dict(Counter(outcomes)),
            "negative_handoff_recall": float(
                np.isin(actions[truth == 0], ["handoff", "handoff_priority"]).mean()
            ),
            "urgent_priority_recall": float(
                (actions[truth == 1] == "handoff_priority").mean()
            ),
        },
    }
    print(json.dumps(report, indent=2))
    write_json(OUTPUT / ".runs" / "http_parity.json", report)
    if any(n != len(keys) for n in matches.values()):
        raise RuntimeError("HTTP and training inputs differ")


if __name__ == "__main__":
    main()
