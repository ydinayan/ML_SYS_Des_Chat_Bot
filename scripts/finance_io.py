import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/synthetic_finance"
OUTPUT = ROOT / "artifacts/finance_models"
TSV_COLUMNS = ("conversationId", "turnNumber", "utteranceId", "utterance", "authorRole")


def read_key():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    env_file = DATA / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, marker, value = line.partition("=")
            if marker and name.strip() == "OPENAI_API_KEY":
                return value.strip().strip("\"'").strip()
    return key


def read_turns(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, strict=True):
            grouped[row["conversationId"]].append(
                (int(row["turnNumber"]), row["authorRole"], row["utterance"].strip())
            )
    for turns in grouped.values():
        turns.sort()
    return grouped


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            writer(handle)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    write_file(
        path, lambda handle: json.dump(value, handle, ensure_ascii=False, indent=2)
    )


def run_directory(prefix):
    directory = OUTPUT / ".runs"
    directory.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{prefix}-", dir=directory))
