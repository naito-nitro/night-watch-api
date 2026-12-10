# Night Watch — Real-Time Banking Fraud Rule Engine

Submission for **RUET CSE Fest 2K27 — Byte City AI Hackathon (Mission 01: Online Preliminary)**.

## Overview
An HTTP API (`GET /health` and `POST /decide`) implementing Byte City Bank's real-time Night Watch fraud detection engine:
- **Natural-Language Rule Compiler (`compiler.py`):** Compiles spoken English rulesets on `SESSION_START` and `RULES_UPDATE` into structured JSON ASTs aligned with the official Keyword Table, with in-memory caching by rule text.
- **Facts, Features & Rule Evaluator (`engine.py`):** Computes all 8 built-in facts and all 49 windowed/history features in Dhaka time (`+06:00`) with strict JSON typing and operator semantics.
- **Session Sequencer & Ledger (`main.py`):** Isolates state per `session_id`, handles concurrent rush-hour traffic safely, buffers out-of-order deliveries with `gap_timeout_ms`, enforces idempotency (`409 PAYLOAD_MISMATCH` / `409 STALE_SEQ`), and runs the 7-step decision pipeline (money-in, freeze, balance, rules, hourly hold capacity, freeze actions, analyst verdicts).
- **Schema Validation (`validator.py`):** Validates every incoming request before mutating state or consuming a sequence number.

## Tech Stack
- **Language:** Python 3.11+
- **Web Framework & Server:** FastAPI, Uvicorn (single worker for shared in-memory session state)
- **Rule Compilation Model:** Google Gemini API (`gemini-2.5-flash` with fallback to `gemini-2.5-flash-lite`) via `google-genai`
- **Hosting:** Render (HTTPS Web Service)

## Local Setup & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
