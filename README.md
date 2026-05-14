# Hybrid AI surveillance investigation system built

A hybrid AI surveillance investigation system built using YOLOv8, tracking, SQLite, ChromaDB, and Ollama.

This project detects and tracks people from surveillance videos, generates line crossing events, stores them in both SQLite and ChromaDB, and allows users to ask questions using a hybrid RAG pipeline.

---

## Features

- Person detection using YOLOv8
- Person tracking using BoT-SORT
- Virtual line crossing detection
- Event logging with timestamps
- SQLite-based analytics
- ChromaDB semantic retrieval
- Hybrid RAG architecture
- Local LLM using Ollama + TinyLlama

---

## Tech Stack

- Python
- YOLOv8
- OpenCV
- BoT-SORT
- SQLite
- ChromaDB
- Sentence Transformers
- Ollama
- TinyLlama

---

## Project Flow

```text
Video
 ↓
YOLO Detection
 ↓
Tracking
 ↓
Line Crossing Events
 ↓
SQLite + ChromaDB
 ↓
Hybrid RAG Assistant
 ↓
LLM Answers

Project Structure

enterprise-rag-assistant/
│
├── person_detect_video.py
├── embed_line_crossings.py
├── import_line_crossings_sqlite.py
├── hybrid_surveillance_assistant.py
├── ask_line_crossings.py
├── events/
├── vectordb/
├── videos/
└── surveillance.db