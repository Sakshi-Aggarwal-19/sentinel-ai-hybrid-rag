"""
Hybrid surveillance assistant: Ollama classifies intent (JSON), then routes to
safe SQLite templates or Chroma semantic retrieval. No LLM-generated SQL.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

INTENTS = frozenset(
    {"analytical", "filtering", "semantic_analysis", "temporal_reasoning"}
)
AGGREGATIONS = frozenset(
    {"none", "count_rows", "count_by_person", "distinct_persons"}
)
TEMPORAL_MODES = frozenset({"none", "earliest", "latest", "chronological"})


@dataclass(frozen=True)
class IntentPayload:
    intent: str
    confidence: float
    person_id: int | None
    event: str | None
    time_start: str | None
    time_end: str | None
    aggregation: str
    temporal_mode: str
    list_all_matching: bool
    rationale: str | None


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _read_question(args: argparse.Namespace) -> str:
    if args.question:
        return args.question.strip()
    if args.question_words:
        return " ".join(args.question_words).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    raise SystemExit("Provide a question via arguments, -q/--question, or stdin.")


def _ollama_chat(base_url: str, model: str, user_prompt: str, timeout_s: float) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_prompt}],
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.load(resp)
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Ollama HTTP {e.code}: {err}") from e
    except urllib.error.URLError as e:
        raise SystemExit(
            f"Could not reach Ollama at {url!r} ({e}). "
            "Start the server (e.g. `ollama serve`) and ensure the model is pulled."
        ) from e
    msg = body.get("message") or {}
    content = msg.get("content")
    if not content:
        raise SystemExit(f"Unexpected Ollama response: {body!r}")
    return str(content).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model output")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(text, start)
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON must be an object")
    return obj


def _coerce_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes"}
    return False


def _coerce_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _coerce_int_or_none(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _coerce_str_or_none(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def classify_intent_json(
    question: str,
    ollama_url: str,
    ollama_model: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Ask Ollama for a single JSON object describing intent and structured slots."""
    prompt = (
        "You are an intent classifier for surveillance LINE_CROSS events stored in SQLite.\n"
        "Reply with a single JSON object ONLY. No markdown fences, no commentary before or after.\n\n"
        "Schema (use null where unknown; booleans true/false):\n"
        '{\n'
        '  "intent": one of "analytical", "filtering", "semantic_analysis", "temporal_reasoning",\n'
        '  "confidence": number from 0 to 1,\n'
        '  "person_id": integer or null,\n'
        '  "event": string or null (event type such as LINE_CROSS),\n'
        '  "time_start": ISO-8601 timestamp string or null,\n'
        '  "time_end": ISO-8601 timestamp string or null,\n'
        '  "aggregation": one of "none", "count_rows", "count_by_person", "distinct_persons",\n'
        '  "temporal_mode": one of "none", "earliest", "latest", "chronological",\n'
        '  "list_all_matching": boolean,\n'
        '  "rationale": short string explaining the choice\n'
        "}\n\n"
        "Guidance:\n"
        "- analytical: counts, totals, breakdowns by person, distinct people.\n"
        "- filtering: list or show concrete events matching person/time/event constraints.\n"
        "- temporal_reasoning: first/last crossing, timeline order, before/after in time.\n"
        "- semantic_analysis: vague, qualitative, similarity, or narrative questions not "
        "fully captured by exact filters.\n"
        "- If unsure, prefer semantic_analysis with lower confidence.\n\n"
        f"User question:\n{question}"
    )
    raw = _ollama_chat(ollama_url, ollama_model, prompt, timeout_s)
    return _extract_json_object(raw)


def normalize_intent_payload(data: dict[str, Any]) -> IntentPayload:
    intent = str(data.get("intent", "semantic_analysis")).strip().lower()
    if intent not in INTENTS:
        intent = "semantic_analysis"

    agg = str(data.get("aggregation", "none")).strip().lower()
    if agg not in AGGREGATIONS:
        agg = "none"

    tm = str(data.get("temporal_mode", "none")).strip().lower()
    if tm not in TEMPORAL_MODES:
        tm = "none"

    return IntentPayload(
        intent=intent,
        confidence=max(0.0, min(1.0, _coerce_float(data.get("confidence"), 0.0))),
        person_id=_coerce_int_or_none(data.get("person_id")),
        event=_coerce_str_or_none(data.get("event")),
        time_start=_coerce_str_or_none(data.get("time_start")),
        time_end=_coerce_str_or_none(data.get("time_end")),
        aggregation=agg,
        temporal_mode=tm,
        list_all_matching=_coerce_bool(data.get("list_all_matching")),
        rationale=_coerce_str_or_none(data.get("rationale")),
    )


def fallback_intent_payload(question: str) -> IntentPayload:
    return IntentPayload(
        intent="semantic_analysis",
        confidence=0.0,
        person_id=None,
        event=None,
        time_start=None,
        time_end=None,
        aggregation="none",
        temporal_mode="none",
        list_all_matching=False,
        rationale="Classifier output was invalid; defaulting to semantic_analysis.",
    )


def _validate_table_name(table: str) -> str:
    if not table.isidentifier():
        raise ValueError(f"Invalid table name: {table!r}")
    return table


def _where_filters(payload: IntentPayload) -> tuple[str, list[Any]]:
    parts: list[str] = []
    params: list[Any] = []
    if payload.person_id is not None:
        parts.append("person_id = ?")
        params.append(payload.person_id)
    if payload.event is not None:
        parts.append("event = ?")
        params.append(payload.event)
    if payload.time_start is not None:
        parts.append("timestamp >= ?")
        params.append(payload.time_start)
    if payload.time_end is not None:
        parts.append("timestamp <= ?")
        params.append(payload.time_end)
    if not parts:
        return "", []
    return " WHERE " + " AND ".join(parts), params


@dataclass(frozen=True)
class SafeQuery:
    sql: str
    params: tuple[Any, ...]
    label: str


def build_safe_query(table: str, payload: IntentPayload) -> SafeQuery:
    """Map intent + slots to a parameterized SELECT (no string concatenation of user values)."""
    t = _validate_table_name(table)
    base_cols = "id, person_id, event, timestamp"
    where_sql, where_params = _where_filters(payload)
    wp = list(where_params)

    if payload.intent == "semantic_analysis":
        raise ValueError("semantic_analysis must not use SQL builder")

    # temporal_reasoning: ordering / endpoints
    if payload.intent == "temporal_reasoning":
        mode = payload.temporal_mode
        if mode == "earliest":
            sql = f"SELECT {base_cols} FROM {t}{where_sql} ORDER BY timestamp ASC LIMIT 1"
            return SafeQuery(sql, tuple(wp), "temporal: earliest matching row")
        if mode == "latest":
            sql = f"SELECT {base_cols} FROM {t}{where_sql} ORDER BY timestamp DESC LIMIT 1"
            return SafeQuery(sql, tuple(wp), "temporal: latest matching row")
        if mode == "chronological":
            sql = (
                f"SELECT {base_cols} FROM {t}{where_sql} "
                "ORDER BY timestamp ASC LIMIT 200"
            )
            return SafeQuery(sql, tuple(wp), "temporal: chronological list (max 200)")
        # temporal but mode none: still give ordered slice
        sql = (
            f"SELECT {base_cols} FROM {t}{where_sql} ORDER BY timestamp ASC LIMIT 200"
        )
        return SafeQuery(sql, tuple(wp), "temporal: ordered list (max 200)")

    # filtering: explicit row lists
    if payload.intent == "filtering" or payload.list_all_matching:
        sql = f"SELECT {base_cols} FROM {t}{where_sql} ORDER BY timestamp ASC LIMIT 500"
        return SafeQuery(sql, tuple(wp), "filtering: matching events (max 500)")

    # analytical
    agg = payload.aggregation
    if agg == "count_by_person":
        sql = (
            f"SELECT person_id, COUNT(*) AS cnt FROM {t}{where_sql} "
            "GROUP BY person_id ORDER BY cnt DESC"
        )
        return SafeQuery(sql, tuple(wp), "analytical: counts grouped by person_id")
    if agg == "distinct_persons":
        sql = f"SELECT COUNT(DISTINCT person_id) AS distinct_persons FROM {t}{where_sql}"
        return SafeQuery(sql, tuple(wp), "analytical: distinct person_id count")
    if agg == "count_rows":
        sql = f"SELECT COUNT(*) AS row_count FROM {t}{where_sql}"
        return SafeQuery(sql, tuple(wp), "analytical: row count")

    # Default analytical without explicit aggregation: row count
    sql = f"SELECT COUNT(*) AS row_count FROM {t}{where_sql}"
    return SafeQuery(sql, tuple(wp), "analytical: default row count")


def _run_sql_params(db_path: Path, sql: str, params: tuple[Any, ...]) -> tuple[list[str], list[tuple]]:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    finally:
        conn.close()
    return cols, rows


def _format_sql_context(cols: list[str], rows: list[tuple]) -> str:
    if not cols:
        return "(no columns — empty result)"
    lines = [" | ".join(cols), "-" * min(120, 8 * len(cols) + 10)]
    for r in rows[:500]:
        lines.append(" | ".join(repr(c) for c in r))
    if len(rows) > 500:
        lines.append(f"... ({len(rows) - 500} more rows omitted)")
    return "\n".join(lines)


def _format_chroma_context(
    documents: list[str],
    metadatas: list[dict] | None,
    distances: list[float] | None,
) -> str:
    lines: list[str] = []
    for i, doc in enumerate(documents):
        meta = (metadatas or [{}])[i] if metadatas else {}
        dist = distances[i] if distances is not None and i < len(distances) else None
        header = f"Event {i + 1}"
        if dist is not None:
            header += f" (similarity distance: {dist:.4f})"
        pid = meta.get("person_id")
        ts = meta.get("timestamp", "")
        lines.append(f"{header}\n  Text: {doc}\n  person_id: {pid}, timestamp: {ts}")
    return "\n\n".join(lines)


def _answer_from_structured_data(
    question: str,
    intent_json: dict[str, Any],
    data_label: str,
    cols: list[str],
    rows: list[tuple],
    ollama_url: str,
    ollama_model: str,
    timeout_s: float,
) -> str:
    ctx = _format_sql_context(cols, rows)
    intent_block = json.dumps(intent_json, indent=2, ensure_ascii=False)
    prompt = (
        "You answer questions about surveillance line-crossing events using ONLY "
        "the structured intent JSON and the tabular query result below.\n"
        "Rules:\n"
        "- Do not invent rows or values; use only what appears in the result.\n"
        "- Do not claim you ran arbitrary SQL; a safe internal query produced the result.\n"
        "- If the result is empty or does not support an answer, output exactly:\n"
        "No relevant surveillance event found.\n"
        "- Otherwise answer in clear natural language.\n\n"
        f"Question: {question}\n\n"
        f"Classifier JSON:\n{intent_block}\n\n"
        f"Internal plan: {data_label}\n\n"
        f"Result:\n{ctx}"
    )
    return _ollama_chat(ollama_url, ollama_model, prompt, timeout_s)


def _answer_from_chroma(
    question: str,
    context: str,
    ollama_url: str,
    ollama_model: str,
    timeout_s: float,
) -> str:
    prompt = (
        "You answer questions about surveillance line-crossing events.\n"
        "Rules:\n"
        "- Use ONLY facts stated in the \"Retrieved surveillance events\" block below. "
        "Do not use outside knowledge, guesses, or similarity scores as facts.\n"
        "- If the block does not contain enough information to answer the question, "
        "output exactly this single line and nothing else:\n"
        "No relevant surveillance event found.\n"
        "- Otherwise answer in clear natural language, citing only what those events support.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved surveillance events:\n{context}"
    )
    return _ollama_chat(ollama_url, ollama_model, prompt, timeout_s)


def main() -> None:
    root = _project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question_words", nargs="*", help="Question as words")
    parser.add_argument("-q", "--question", default=None, help="Question string")
    parser.add_argument(
        "--db",
        type=Path,
        default=root / "surveillance.db",
        help="SQLite database path",
    )
    parser.add_argument(
        "--table",
        default="line_crossings",
        help="SQLite table name (must match import script)",
    )
    parser.add_argument(
        "--vectordb",
        type=Path,
        default=root / "vectordb",
        help="Chroma persistence directory",
    )
    parser.add_argument("--collection", default="line_crossings")
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Must match embed_line_crossings.py",
    )
    parser.add_argument("--n-results", type=int, default=5)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="tinyllama")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--force-intent",
        choices=sorted(INTENTS),
        default=None,
        help="Skip classifier; use this intent (slots still default unless --intent-json)",
    )
    parser.add_argument(
        "--intent-json",
        default=None,
        help='JSON string overriding classifier slots, e.g. \'{"person_id":5}\' (requires --force-intent)',
    )
    parser.add_argument(
        "--show-intent",
        action="store_true",
        help="Print classifier JSON (stderr) before the answer",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print classifier JSON to stdout and exit (no retrieval / second LLM call)",
    )
    args = parser.parse_args()

    if not args.table.isidentifier():
        raise SystemExit(f"Invalid table name: {args.table!r}")

    question = _read_question(args)
    if not question:
        raise SystemExit("Question is empty.")

    if args.force_intent and args.intent_json:
        try:
            extra = json.loads(args.intent_json)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--intent-json must be valid JSON: {e}") from e
        if not isinstance(extra, dict):
            raise SystemExit("--intent-json must be a JSON object")
        payload = normalize_intent_payload({**extra, "intent": args.force_intent})
        raw_obj: dict[str, Any] = {
            "intent": payload.intent,
            "confidence": payload.confidence,
            "person_id": payload.person_id,
            "event": payload.event,
            "time_start": payload.time_start,
            "time_end": payload.time_end,
            "aggregation": payload.aggregation,
            "temporal_mode": payload.temporal_mode,
            "list_all_matching": payload.list_all_matching,
            "rationale": payload.rationale,
            "source": "cli_override",
        }
    elif args.force_intent:
        payload = normalize_intent_payload({"intent": args.force_intent})
        raw_obj = {
            "intent": payload.intent,
            "confidence": payload.confidence,
            "person_id": payload.person_id,
            "event": payload.event,
            "time_start": payload.time_start,
            "time_end": payload.time_end,
            "aggregation": payload.aggregation,
            "temporal_mode": payload.temporal_mode,
            "list_all_matching": payload.list_all_matching,
            "rationale": payload.rationale,
            "source": "cli_force_intent",
        }
    else:
        try:
            raw_obj = classify_intent_json(
                question, args.ollama_url, args.ollama_model, args.timeout
            )
        except (ValueError, json.JSONDecodeError) as e:
            raw_obj = {
                "intent": "semantic_analysis",
                "confidence": 0.0,
                "person_id": None,
                "event": None,
                "time_start": None,
                "time_end": None,
                "aggregation": "none",
                "temporal_mode": "none",
                "list_all_matching": False,
                "rationale": f"Classifier parse failed ({e}); routed to semantic_analysis.",
                "source": "fallback",
            }
        if "source" not in raw_obj:
            raw_obj = {**raw_obj, "source": "ollama_classifier"}

    payload = normalize_intent_payload(raw_obj)

    out_intent = {
        "intent": payload.intent,
        "confidence": payload.confidence,
        "person_id": payload.person_id,
        "event": payload.event,
        "time_start": payload.time_start,
        "time_end": payload.time_end,
        "aggregation": payload.aggregation,
        "temporal_mode": payload.temporal_mode,
        "list_all_matching": payload.list_all_matching,
        "rationale": payload.rationale,
        "source": raw_obj.get("source", "unknown"),
    }

    if args.show_intent:
        print(json.dumps(out_intent, indent=2, ensure_ascii=False), file=sys.stderr)

    if args.json_only:
        print(json.dumps(out_intent, indent=2, ensure_ascii=False))
        return

    if payload.intent == "semantic_analysis":
        if not args.vectordb.is_dir():
            raise SystemExit(
                f"Vector DB not found: {args.vectordb}. Run embed_line_crossings.py first."
            )
        embedder = SentenceTransformer(args.embedding_model)
        q_emb = embedder.encode(
            question,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).tolist()
        client = chromadb.PersistentClient(
            path=str(args.vectordb),
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            collection = client.get_collection(name=args.collection)
        except Exception as e:
            raise SystemExit(f"Chroma collection error: {e}") from e
        n = collection.count()
        if n == 0:
            raise SystemExit(f"Collection {args.collection!r} is empty.")
        result = collection.query(
            query_embeddings=[q_emb],
            n_results=min(args.n_results, n),
            include=["documents", "metadatas", "distances"],
        )
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        context = _format_chroma_context(docs, metas, dists)
        print(
            _answer_from_chroma(
                question,
                context,
                args.ollama_url,
                args.ollama_model,
                args.timeout,
            )
        )
        return

    if not args.db.is_file():
        raise SystemExit(f"SQLite database not found: {args.db}")

    try:
        plan = build_safe_query(args.table, payload)
    except ValueError as e:
        raise SystemExit(f"Could not build safe query: {e}") from e

    try:
        cols, rows = _run_sql_params(args.db, plan.sql, plan.params)
    except sqlite3.Error as e:
        raise SystemExit(f"SQLite execution failed: {e}") from e

    print(
        _answer_from_structured_data(
            question,
            out_intent,
            plan.label,
            cols,
            rows,
            args.ollama_url,
            args.ollama_model,
            args.timeout,
        )
    )


if __name__ == "__main__":
    main()
