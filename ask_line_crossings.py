"""
Answer a question about line-crossing events using Chroma retrieval + Ollama TinyLlama.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def _default_vectordb() -> Path:
    return Path(__file__).resolve().parent / "vectordb"


def _read_question(args: argparse.Namespace) -> str:
    if args.question:
        return args.question.strip()
    if args.question_words:
        return " ".join(args.question_words).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    raise SystemExit("Provide a question via arguments, --question, or stdin.")


def _format_context(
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "question_words",
        nargs="*",
        help="Question as words (e.g. python ask_line_crossings.py who crossed most often)",
    )
    parser.add_argument(
        "-q",
        "--question",
        default=None,
        help="Question as a single string",
    )
    parser.add_argument(
        "--vectordb",
        type=Path,
        default=_default_vectordb(),
        help="ChromaDB persistence directory",
    )
    parser.add_argument(
        "--collection",
        default="line_crossings",
        help="Chroma collection name",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Must match the model used when running embed_line_crossings.py",
    )
    parser.add_argument(
        "--n-results",
        type=int,
        default=5,
        help="Number of events to retrieve",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="Ollama server base URL",
    )
    parser.add_argument(
        "--ollama-model",
        default="tinyllama",
        help="Ollama model name (default: tinyllama)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for the Ollama request",
    )
    args = parser.parse_args()

    question = _read_question(args)
    if not question:
        raise SystemExit("Question is empty.")

    if not args.vectordb.is_dir():
        raise SystemExit(
            f"Vector DB directory not found: {args.vectordb}. Run embed_line_crossings.py first."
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
        raise SystemExit(
            f"Could not open collection {args.collection!r} in {args.vectordb}: {e}"
        ) from e

    count = collection.count()
    if count == 0:
        raise SystemExit(
            f"Collection {args.collection!r} is empty. Run embed_line_crossings.py first."
        )

    result = collection.query(
        query_embeddings=[q_emb],
        n_results=min(args.n_results, count),
        include=["documents", "metadatas", "distances"],
    )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    context = _format_context(docs, metas, dists)
    user_prompt = (
        "You answer questions about surveillance line-crossing events.\n"
        "Rules:\n"
        "- Use ONLY facts stated in the \"Retrieved surveillance events\" block below. "
        "Do not use outside knowledge, guesses, or similarity scores as facts.\n"
        "- If the block does not contain enough information to answer the question "
        "(including counting or comparing only what appears there), output exactly this "
        "single line and nothing else:\n"
        "No relevant surveillance event found.\n"
        "- Otherwise answer in clear natural language, citing only what those events support.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved surveillance events:\n{context}"
    )

    answer = _ollama_chat(
        args.ollama_url,
        args.ollama_model,
        user_prompt,
        timeout_s=args.timeout,
    )
    print(answer)


if __name__ == "__main__":
    main()
