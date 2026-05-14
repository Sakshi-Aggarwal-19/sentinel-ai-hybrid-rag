"""
Read line-crossing events from JSONL, embed with sentence-transformers, persist in ChromaDB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def _default_paths() -> tuple[Path, Path]:
    root = Path(__file__).resolve().parent
    return root / "events" / "line_crossings.jsonl", root / "vectordb"


def event_to_document(record: dict) -> str:
    """Turn structured JSON into a short natural-language string for embedding."""
    event = record.get("event", "UNKNOWN")
    person_id = record.get("person_id")
    ts = record.get("timestamp", "")
    return f"{event}: person {person_id} crossed the line at {ts}."


def load_events(path: Path) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}") from e
            rows.append((f"line_cross_{line_no:06d}", obj))
    return rows


def main() -> None:
    default_jsonl, default_db = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=default_jsonl,
        help="Path to line_crossings.jsonl",
    )
    parser.add_argument(
        "--vectordb",
        type=Path,
        default=default_db,
        help="ChromaDB persistence directory (created if missing)",
    )
    parser.add_argument(
        "--collection",
        default="line_crossings",
        help="Chroma collection name",
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="sentence-transformers model name",
    )
    args = parser.parse_args()

    if not args.events.is_file():
        raise SystemExit(f"Events file not found: {args.events}")

    args.vectordb.mkdir(parents=True, exist_ok=True)

    id_rows = load_events(args.events)
    if not id_rows:
        raise SystemExit(f"No events loaded from {args.events}")

    ids = [i for i, _ in id_rows]
    records = [r for _, r in id_rows]
    documents = [event_to_document(r) for r in records]
    metadatas = [
        {
            "event": str(r.get("event", "")),
            "person_id": int(r["person_id"]) if r.get("person_id") is not None else -1,
            "timestamp": str(r.get("timestamp", "")),
        }
        for r in records
    ]

    model = SentenceTransformer(args.model)
    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=len(documents) > 8,
    )
    embedding_list = embeddings.tolist()

    client = chromadb.PersistentClient(
        path=str(args.vectordb),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=args.collection,
        metadata={"embedding_model": args.model},
    )
    collection.upsert(
        ids=ids,
        embeddings=embedding_list,
        documents=documents,
        metadatas=metadatas,
    )

    print(
        f"Upserted {len(ids)} events into ChromaDB at {args.vectordb} "
        f"(collection={args.collection!r}, model={args.model!r})."
    )


if __name__ == "__main__":
    main()
