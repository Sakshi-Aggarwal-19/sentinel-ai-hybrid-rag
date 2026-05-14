"""
Read events/line_crossings.jsonl and load all rows into surveillance.db (SQLite).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def _defaults() -> tuple[Path, Path]:
    root = Path(__file__).resolve().parent
    return root / "events" / "line_crossings.jsonl", root / "surveillance.db"


def load_jsonl(path: Path) -> list[tuple[int, str, str]]:
    rows: list[tuple[int, str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}") from e
            event = obj.get("event")
            person_id = obj.get("person_id")
            ts = obj.get("timestamp")
            if person_id is None or event is None or ts is None:
                raise ValueError(
                    f"Line {line_no} of {path} missing required keys "
                    "(need event, person_id, timestamp)"
                )
            rows.append((int(person_id), str(event), str(ts)))
    return rows


def main() -> None:
    default_jsonl, default_db = _defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=default_jsonl,
        help="Path to line_crossings.jsonl",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=default_db,
        help="Path to SQLite database file",
    )
    parser.add_argument(
        "--table",
        default="line_crossings",
        help="Table name (default: line_crossings)",
    )
    args = parser.parse_args()

    if not args.table.isidentifier() or not args.table.replace("_", "").isalnum():
        raise SystemExit(
            f"Invalid table name {args.table!r}: use letters, digits, underscore only."
        )

    if not args.jsonl.is_file():
        raise SystemExit(f"JSONL file not found: {args.jsonl}")

    rows = load_jsonl(args.jsonl)
    if not rows:
        raise SystemExit(f"No events found in {args.jsonl}")

    args.db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.db)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {args.table} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            """
        )
        conn.execute(f"DELETE FROM {args.table};")
        conn.executemany(
            f"INSERT INTO {args.table} (person_id, event, timestamp) VALUES (?, ?, ?);",
            rows,
        )
        conn.commit()
        cur = conn.execute(f"SELECT COUNT(*) FROM {args.table};")
        (n,) = cur.fetchone()
    finally:
        conn.close()

    print(f"Wrote {n} row(s) to {args.db} (table {args.table!r}).")


if __name__ == "__main__":
    main()
