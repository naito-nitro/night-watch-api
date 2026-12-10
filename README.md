# Night Watch — Real-Time Banking Fraud Rule Engine

Submission for RUET CSE Fest 2K27 — Byte City AI Hackathon (Mission 01: Online Preliminary).

## Overview
An HTTP API (GET /health and POST /decide) implementing Byte City Bank's real-time Night Watch fraud detection engine:
- Natural-Language Rule Compiler (compiler.py): Compiles spoken English rulesets on SESSION_START and RULES_UPDATE into structured JSON ASTs aligned with the official Keyword Table, with in-memory caching by rule text and multi-model fallback.
- Facts, Features & Rule Evaluator (engine.py): Computes all 8 built-in facts and all 49 windowed/history features in Dhaka time (+06:00) with strict JSON typing and operator semantics.
- Session Sequencer & Ledger (main.py): Isolates state per session_id, handles concurrent rush-hour traffic safely, buffers out-of-order deliveries with gap_timeout_ms, enforces idempotency (409 PAYLOAD_MISMATCH / 409 STALE_SEQ), and runs the 7-step decision pipeline.
- Schema Validation (validator.py): Validates every incoming request before mutating state or consuming a sequence number.

## Tech Stack
- Language: Python 3.11+
- Web Framework & Server: FastAPI, Uvicorn (single worker for shared in-memory session state)
- Rule Compilation Model: Google Gemini API (gemini-3.5-flash-lite with fallback to gemini-3.6-flash, gemini-3.1-flash-lite, gemini-4-hydrogen, and gemini-3.8-flash) via google-genai
- Hosting: Render (HTTPS Web Service)

## Local Setup & Run
1. Install dependencies:
   pip install -r requirements.txt
2. Set your Gemini API key:
   export GEMINI_API_KEY="your_api_key_here"
3. Start the API server:
   uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
4. Verify health:
   curl http://localhost:8000/health

## AI Models, Libraries & Tools Credits
- AI Coding Assistant: Google Gemini (used to design, implement, review, and test the API code and documentation).
- AI API Models: Google Gemini API (gemini-3.5-flash-lite, gemini-3.6-flash, gemini-3.1-flash-lite, gemini-4-hydrogen, gemini-3.8-flash) via Google AI Studio for translating natural-language rulesets into structured rule ASTs.
- Open-Source Libraries: fastapi, uvicorn, google-genai.
