# CarePulse — Stateful AI Symptom Triage Agent

A full-stack healthcare symptom triage agent built with **Python, FastAPI, LangGraph, Google Gemini, RAG, SQLite, and Docker**.

## Key Engineering Highlights
- **Stateful Multi-Step Agent (LangGraph):** Uses a `StateGraph` with conditional routing across safety screening, RAG lookup, adaptive follow-up questions, and structured assessment synthesis.
- **Hybrid Safety Guardrails:** Deterministic emergency detection catches critical symptoms (`Chest Pain`, `Shortness of Breath`) before invoking the LLM.
- **RAG over Clinical Guidelines:** Embeds curated guidelines using `gemini-embedding-001` with cosine similarity retrieval and local caching.
- **Structured Outputs:** Pydantic v2 schemas enforce strict JSON responses from `gemini-3.8-flash`.
- **Persistence & Testing:** Stores symptom checks in SQLite via SQLAlchemy and includes `pytest` verification for safety guardrails and database operations.
