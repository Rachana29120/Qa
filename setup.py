from pathlib import Path

FILES = {
    "requirements.txt": r'''fastapi==0.115.6
uvicorn==0.34.0
pydantic==2.10.4
google-genai>=1.0.0
langgraph>=1.0.0
sqlalchemy==2.0.36
numpy>=1.26.0
python-dotenv==1.0.1
pytest==8.3.4
httpx==0.28.1
''',

    ".env.example": r'''GEMINI_API_KEY=your_google_ai_studio_api_key_here
DATABASE_URL=sqlite:///./carepulse.db
''',

    ".gitignore": r'''venv/
.env
*.db
__pycache__/
*.pyc
.pytest_cache/
data/embeddings_cache.json
setup.py
''',

    "Dockerfile": r'''FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
''',

    "README.md": r'''# CarePulse — Stateful AI Symptom Triage Agent

A full-stack healthcare symptom triage agent built with **Python, FastAPI, LangGraph, Google Gemini, RAG, SQLite, and Docker**.

## Key Engineering Highlights
- **Stateful Multi-Step Agent (LangGraph):** Uses a `StateGraph` with conditional routing across safety screening, RAG lookup, adaptive follow-up questions, and structured assessment synthesis.
- **Hybrid Safety Guardrails:** Deterministic emergency detection catches critical symptoms (`Chest Pain`, `Shortness of Breath`) before invoking the LLM.
- **RAG over Clinical Guidelines:** Embeds curated guidelines using `gemini-embedding-001` with cosine similarity retrieval and local caching.
- **Structured Outputs:** Pydantic v2 schemas enforce strict JSON responses from `gemini-3.8-flash`.
- **Persistence & Testing:** Stores symptom checks in SQLite via SQLAlchemy and includes `pytest` verification for safety guardrails and database operations.
''',

    "data/clinical_guidelines.md": r'''## Fever and Viral Illness Guidelines
A fever above 100.4 F (38 C) with body ache, chills, or fatigue commonly suggests a viral infection such as seasonal flu or viral fever. Supportive care includes rest, oral fluids, and lukewarm sponging. Seek medical evaluation if fever lasts more than 3 days, exceeds 103 F (39.4 C), or is accompanied by severe headache, stiff neck, confusion, or rash.

## Upper Respiratory Symptoms (Cold, Cough, Sore Throat)
Runny nose, sneezing, mild sore throat, and cough without shortness of breath typically point to a common cold or upper respiratory tract infection. Warm saline gargles, steam inhalation, and hydration help relieve discomfort. If cough lasts beyond 7-10 days, produces blood, or comes with wheezing or breathing difficulty, consult a doctor promptly.

## High Blood Pressure (Hypertension) Precautions
Patients with high BP must be cautious with over-the-counter cold and sinus decongestants (such as pseudoephedrine or phenylephrine) and frequent NSAID painkillers, as these can raise blood pressure. Advise consulting a doctor or pharmacist before taking any OTC cold or pain medication, and monitor BP if feeling dizzy or unwell.

## Diabetes (Blood Sugar) Precautions During Illness
Illness, fever, or infection triggers stress hormones that can cause blood sugar spikes or unpredictable drops if appetite is poor. Patients with diabetes should monitor blood glucose more frequently (every 4-6 hours when feverish), stay well hydrated with sugar-free fluids, and seek medical attention if unable to keep fluids down or if blood sugar stays dangerously high.

## Headache and Back Pain Triage
Tension headaches and mild muscular back pain often improve with rest, hydration, posture care, and gentle stretching. However, a sudden "worst-ever" thunderclap headache, headache with vision loss or fever/neck stiffness, or back pain accompanied by leg numbness, weakness, or bladder/bowel changes requires urgent medical assessment.

## Emergency Red Flags Requiring Urgent Care
Chest pain, pressure, tightness, shortness of breath, sudden confusion, fainting, slurred speech, one-sided weakness, severe allergic swelling, or uncontrolled bleeding are medical emergencies. Patients with these symptoms must seek emergency care immediately rather than waiting for home monitoring.
''',

    "app/__init__.py": "",

    "app/schemas.py": r'''from typing import Literal
from pydantic import BaseModel, Field


class PatientProfile(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    age: int = Field(ge=0, le=120)
    weight_kg: float = Field(gt=0, le=400)
    existing_conditions: list[str] = []


class FollowUpQA(BaseModel):
    question: str
    answer: str


class SymptomIntake(BaseModel):
    profile: PatientProfile
    symptoms: list[str] = []
    other_symptoms: str = ""
    duration: str
    severity: Literal["Mild", "Moderate", "Severe"]
    followup_qa: list[FollowUpQA] = []
    skip_followup: bool = False


class FollowUpCheck(BaseModel):
    needs_followup: bool = Field(
        description="True if 1-3 short clarifying questions will improve triage accuracy."
    )
    questions: list[str] = Field(
        description="Up to 3 concise follow-up questions tailored to the reported symptoms."
    )


class PossibleCause(BaseModel):
    condition: str
    likelihood: Literal["High", "Moderate", "Low"]
    reasoning: str


class TriageReport(BaseModel):
    urgency_level: Literal["SELF_CARE", "SEE_DOCTOR", "URGENT_CARE"]
    urgency_headline: str
    summary: str
    possible_causes: list[PossibleCause]
    condition_specific_notes: list[str]
    home_care_steps: list[str]
    red_flags_to_watch: list[str]
    rag_sources_used: list[str] = []
    disclaimer: str
''',

    "app/database.py": r'''import json
import os
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./carepulse.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class TriageLog(Base):
    __tablename__ = "triage_logs"

    id = Column(Integer, primary_key=True, index=True)
    patient_name = Column(String(100), nullable=False)
    age = Column(Integer, nullable=False)
    weight_kg = Column(Float, nullable=False)
    existing_conditions = Column(Text, nullable=False)
    symptoms = Column(Text, nullable=False)
    severity = Column(String(20), nullable=False)
    urgency_level = Column(String(30), nullable=False)
    urgency_headline = Column(String(255), nullable=False)
    summary = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_triage_log(
    patient_name: str,
    age: int,
    weight_kg: float,
    existing_conditions: list[str],
    symptoms: list[str],
    severity: str,
    urgency_level: str,
    urgency_headline: str,
    summary: str,
    db_session_factory=SessionLocal,
) -> int:
    db = db_session_factory()
    try:
        record = TriageLog(
            patient_name=patient_name,
            age=age,
            weight_kg=weight_kg,
            existing_conditions=json.dumps(existing_conditions),
            symptoms=json.dumps(symptoms),
            severity=severity,
            urgency_level=urgency_level,
            urgency_headline=urgency_headline,
            summary=summary,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id
    finally:
        db.close()


def get_recent_logs(limit: int = 10, db_session_factory=SessionLocal) -> list[dict]:
    db = db_session_factory()
    try:
        rows = db.query(TriageLog).order_by(TriageLog.id.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "patient_name": r.patient_name,
                "age": r.age,
                "weight_kg": r.weight_kg,
                "existing_conditions": json.loads(r.existing_conditions),
                "symptoms": json.loads(r.symptoms),
                "severity": r.severity,
                "urgency_level": r.urgency_level,
                "urgency_headline": r.urgency_headline,
                "summary": r.summary,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    finally:
        db.close()
''',

    "app/rag.py": r'''import json
import os
from pathlib import Path
import numpy as np
from google import genai


class ClinicalRAG:
    """
    Lightweight vector retriever over curated clinical guidelines.
    Uses Gemini Embeddings (gemini-embedding-001) + cosine similarity,
    with local disk caching and a keyword fallback for offline testing.
    """

    def __init__(
        self,
        guidelines_path: str = "data/clinical_guidelines.md",
        cache_path: str = "data/embeddings_cache.json",
        embedding_model: str = "gemini-embedding-001",
    ):
        self.guidelines_path = Path(guidelines_path)
        self.cache_path = Path(cache_path)
        self.embedding_model = embedding_model
        self.chunks: list[dict] = self._load_chunks()
        self.vectors: np.ndarray | None = None

    def _load_chunks(self) -> list[dict]:
        if not self.guidelines_path.exists():
            return []
        raw = self.guidelines_path.read_text(encoding="utf-8")
        sections = [s.strip() for s in raw.split("## ") if s.strip()]
        chunks = []
        for sec in sections:
            lines = sec.splitlines()
            title = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            chunks.append({"title": title, "content": f"{title}: {body}"})
        return chunks

    def _ensure_index(self) -> None:
        if self.vectors is not None or not self.chunks:
            return

        if self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if len(cached) == len(self.chunks):
                    self.vectors = np.array(cached, dtype=np.float32)
                    return
            except Exception:
                pass

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return

        client = genai.Client(api_key=api_key)
        texts = [c["content"] for c in self.chunks]
        res = client.models.embed_content(model=self.embedding_model, contents=texts)
        vectors = [e.values for e in res.embeddings]
        self.vectors = np.array(vectors, dtype=np.float32)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(vectors), encoding="utf-8")

    @staticmethod
    def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        mat_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
        return mat_norm @ query_norm

    def _keyword_fallback(self, query: str, top_k: int) -> list[dict]:
        query_words = set(query.lower().split())
        scored = []
        for chunk in self.chunks:
            chunk_words = set(chunk["content"].lower().split())
            overlap = len(query_words & chunk_words)
            scored.append((overlap, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.chunks:
            return []

        self._ensure_index()
        api_key = os.getenv("GEMINI_API_KEY")
        if self.vectors is None or not api_key:
            return self._keyword_fallback(query, top_k)

        try:
            client = genai.Client(api_key=api_key)
            q_res = client.models.embed_content(model=self.embedding_model, contents=query)
            q_vec = np.array(q_res.embeddings[0].values, dtype=np.float32)
            scores = self._cosine_similarity(q_vec, self.vectors)
            top_indices = np.argsort(scores)[::-1][:top_k]
            return [self.chunks[int(i)] for i in top_indices]
        except Exception:
            return self._keyword_fallback(query, top_k)
''',

    "app/agent.py": r'''import os
from typing import Optional, TypedDict
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph

from app.rag import ClinicalRAG
from app.schemas import FollowUpCheck, PossibleCause, SymptomIntake, TriageReport

MODEL_ID = "gemini-3.8-flash"

EMERGENCY_SYMPTOMS = {
    "Chest Pain",
    "Shortness of Breath",
    "Fainting / Confusion",
    "Sudden Weakness / Slurred Speech",
    "Severe Bleeding",
}

EMERGENCY_KEYWORDS = [
    "chest pain",
    "tightness in chest",
    "can't breathe",
    "cannot breathe",
    "trouble breathing",
    "difficulty breathing",
    "unconscious",
    "fainting",
    "seizure",
    "slurred speech",
    "coughing blood",
    "severe bleeding",
]

SYSTEM_INSTRUCTION = """
You are CarePulse, an empathetic, safety-first clinical symptom triage assistant.
Rules:
1. Never claim to provide a definitive diagnosis; present possible explanations to discuss with a physician.
2. Never prescribe prescription medicines or exact drug dosages.
3. Always personalize advice using the patient's age, weight, and existing conditions (e.g., High BP, Diabetes/Sugar, Asthma) AND the retrieved clinical guidelines.
4. Keep language clear, calm, and easy for a layperson to understand.
"""


class TriageState(TypedDict):
    intake: dict
    red_flag_triggered: Optional[str]
    retrieved_chunks: list[dict]
    stage: str
    followup_questions: list[str]
    report: Optional[dict]


def detect_emergency(intake: SymptomIntake) -> Optional[str]:
    for symptom in intake.symptoms:
        if symptom in EMERGENCY_SYMPTOMS:
            return symptom
    text = intake.other_symptoms.lower()
    for kw in EMERGENCY_KEYWORDS:
        if kw in text:
            return kw
    return None


def format_patient_context(intake: SymptomIntake) -> str:
    conditions = ", ".join(intake.existing_conditions) if intake.existing_conditions else "None reported"
    symptoms = list(intake.symptoms)
    if intake.other_symptoms.strip():
        symptoms.append(intake.other_symptoms.strip())

    qa_block = ""
    if intake.followup_qa:
        lines = [f"- Q: {q.question}\n  A: {q.answer}" for q in intake.followup_qa]
        qa_block = "\nFollow-up Clarifications:\n" + "\n".join(lines)

    return (
        f"Patient Name: {intake.profile.name}\n"
        f"Age: {intake.profile.age} years\n"
        f"Weight: {intake.profile.weight_kg} kg\n"
        f"Existing Conditions: {conditions}\n"
        f"Symptoms: {', '.join(symptoms)}\n"
        f"Duration: {intake.duration}\n"
        f"Severity: {intake.severity}\n"
        f"{qa_block}"
    ).strip()


def build_triage_graph(rag: ClinicalRAG | None = None):
    rag_engine = rag or ClinicalRAG()

    def safety_check_node(state: TriageState) -> dict:
        intake = SymptomIntake(**state["intake"])
        red_flag = detect_emergency(intake)
        if not red_flag:
            return {"red_flag_triggered": None}

        urgent_report = TriageReport(
            urgency_level="URGENT_CARE",
            urgency_headline="Seek Immediate Emergency Medical Care",
            summary=(
                f"{intake.profile.name}, because you reported '{red_flag}', "
                "this requires immediate in-person evaluation by a doctor or emergency department."
            ),
            possible_causes=[
                PossibleCause(
                    condition="Potentially Urgent Medical Event",
                    likelihood="High",
                    reasoning=(
                        f"'{red_flag}' can be associated with urgent cardiac, respiratory, "
                        "or neurological conditions that require immediate testing."
                    ),
                )
            ],
            condition_specific_notes=[
                "Inform emergency staff of your existing conditions (such as BP, diabetes, or heart history).",
                "Do not drive yourself if you feel dizzy, weak, or short of breath.",
            ],
            home_care_steps=[
                "Call local emergency services or go to the nearest emergency room now.",
                "Rest in a safe seated position and have someone stay with you.",
            ],
            red_flags_to_watch=[
                "Worsening chest tightness, trouble breathing, sweating, confusion, or fainting."
            ],
            rag_sources_used=["Emergency Red Flags Requiring Urgent Care"],
            disclaimer=(
                "Informational triage guidance only — not a medical diagnosis. "
                "For emergencies, contact emergency services immediately."
            ),
        )
        return {
            "red_flag_triggered": red_flag,
            "stage": "report",
            "report": urgent_report.model_dump(),
        }

    def rag_retrieve_node(state: TriageState) -> dict:
        intake = SymptomIntake(**state["intake"])
        query = (
            f"Symptoms: {' '.join(intake.symptoms)} {intake.other_symptoms}. "
            f"Conditions: {' '.join(intake.existing_conditions)}"
        )
        chunks = rag_engine.retrieve(query, top_k=3)
        return {"retrieved_chunks": chunks}

    def check_followup_node(state: TriageState) -> dict:
        intake = SymptomIntake(**state["intake"])
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        context = format_patient_context(intake)

        prompt = (
            "Review this patient intake. Decide whether 2-3 brief clarifying questions "
            "(e.g., fever temperature, dry vs wet cough, exact pain location) would meaningfully "
            "improve triage accuracy. If already clear, set needs_followup=false.\n\n"
            f"{context}"
        )
        res = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=FollowUpCheck,
                temperature=0.2,
            ),
        )
        parsed: FollowUpCheck = res.parsed
        if parsed and parsed.needs_followup and parsed.questions:
            return {
                "stage": "followup",
                "followup_questions": parsed.questions[:3],
            }
        return {"stage": "needs_report", "followup_questions": []}

    def generate_report_node(state: TriageState) -> dict:
        intake = SymptomIntake(**state["intake"])
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        context = format_patient_context(intake)
        chunks = state.get("retrieved_chunks", [])
        guidelines_text = "\n\n".join(c["content"] for c in chunks)
        sources = [c["title"] for c in chunks]

        prompt = (
            "Generate a structured triage report using both the patient profile and the clinical guidelines below.\n\n"
            f"--- PATIENT PROFILE ---\n{context}\n\n"
            f"--- RETRIEVED CLINICAL GUIDELINES ---\n{guidelines_text}"
        )
        res = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=TriageReport,
                temperature=0.2,
            ),
        )
        report: TriageReport = res.parsed
        report.rag_sources_used = sources
        return {"stage": "report", "report": report.model_dump()}

    def route_after_safety(state: TriageState) -> str:
        return "end_urgent" if state.get("red_flag_triggered") else "rag_retrieve"

    def route_after_rag(state: TriageState) -> str:
        intake = state["intake"]
        if intake.get("followup_qa") or intake.get("skip_followup"):
            return "generate_report"
        return "check_followup"

    def route_after_followup(state: TriageState) -> str:
        return "stop_for_user" if state.get("stage") == "followup" else "generate_report"

    graph = StateGraph(TriageState)
    graph.add_node("safety_check", safety_check_node)
    graph.add_node("rag_retrieve", rag_retrieve_node)
    graph.add_node("check_followup", check_followup_node)
    graph.add_node("generate_report", generate_report_node)

    graph.add_edge(START, "safety_check")
    graph.add_conditional_edges(
        "safety_check",
        route_after_safety,
        {"end_urgent": END, "rag_retrieve": "rag_retrieve"},
    )
    graph.add_conditional_edges(
        "rag_retrieve",
        route_after_rag,
        {"check_followup": "check_followup", "generate_report": "generate_report"},
    )
    graph.add_conditional_edges(
        "check_followup",
        route_after_followup,
        {"stop_for_user": END, "generate_report": "generate_report"},
    )
    graph.add_edge("generate_report", END)

    return graph.compile()


compiled_agent = build_triage_graph()


def run_triage_agent(intake: SymptomIntake) -> dict:
    initial_state: TriageState = {
        "intake": intake.model_dump(),
        "red_flag_triggered": None,
        "retrieved_chunks": [],
        "stage": "",
        "followup_questions": [],
        "report": None,
    }
    result = compiled_agent.invoke(initial_state)
    if result["stage"] == "followup":
        return {"stage": "followup", "questions": result["followup_questions"]}
    return {"stage": "report", "report": result["report"]}
''',

    "app/main.py": r'''import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import detect_emergency, run_triage_agent
from app.database import get_recent_logs, init_db, save_triage_log
from app.schemas import SymptomIntake

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="CarePulse AI Symptom Triage Agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "carepulse-ai-agent"}


@app.get("/api/history")
def list_history():
    return {"records": get_recent_logs(limit=10)}


@app.post("/api/triage")
def triage(intake: SymptomIntake):
    if not intake.symptoms and not intake.other_symptoms.strip():
        raise HTTPException(
            status_code=400, detail="Please select or describe at least one symptom."
        )

    if not detect_emergency(intake) and not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing. Add it to your .env file.",
        )

    result = run_triage_agent(intake)

    if result["stage"] == "report":
        r = result["report"]
        all_symptoms = list(intake.symptoms)
        if intake.other_symptoms.strip():
            all_symptoms.append(intake.other_symptoms.strip())

        save_triage_log(
            patient_name=intake.profile.name,
            age=intake.profile.age,
            weight_kg=intake.profile.weight_kg,
            existing_conditions=intake.profile.existing_conditions,
            symptoms=all_symptoms,
            severity=intake.severity,
            urgency_level=r["urgency_level"],
            urgency_headline=r["urgency_headline"],
            summary=r["summary"],
        )

    return result
''',

    "static/index.html": r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CarePulse — LangGraph + RAG Health Agent</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-800 min-h-screen">
  <div class="max-w-4xl mx-auto px-4 py-8 space-y-6">
    <header>
      <div class="flex items-center justify-between flex-wrap gap-3">
        <div class="flex items-center gap-3">
          <div class="w-10 h-10 rounded-xl bg-teal-600 text-white flex items-center justify-center font-bold text-xl">+</div>
          <div>
            <h1 class="text-2xl font-bold text-slate-900">CarePulse AI Symptom Triage</h1>
            <p class="text-sm text-slate-500">LangGraph State Machine • RAG Clinical Guidelines • SQLite History</p>
          </div>
        </div>
      </div>
      <div class="mt-4 bg-amber-50 border border-amber-200 rounded-xl p-3 text-xs text-amber-900">
        <strong>Medical Disclaimer:</strong> Informational triage assistant only — not a substitute for a licensed physician or emergency medical care.
      </div>
    </header>

    <section id="intake-section" class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6 space-y-6">
      <div>
        <h2 class="text-lg font-semibold text-slate-900 mb-3">1. Patient Details</h2>
        <div class="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label class="block text-sm font-medium text-slate-700 mb-1">Name</label>
            <input id="name" type="text" placeholder="e.g., Aarav" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
          </div>
          <div>
            <label class="block text-sm font-medium text-slate-700 mb-1">Age (years)</label>
            <input id="age" type="number" min="1" max="120" placeholder="e.g., 29" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
          </div>
          <div>
            <label class="block text-sm font-medium text-slate-700 mb-1">Weight (kg)</label>
            <input id="weight" type="number" min="1" max="300" step="0.1" placeholder="e.g., 70" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
          </div>
        </div>
      </div>

      <div>
        <h2 class="text-lg font-semibold text-slate-900 mb-2">2. Existing Conditions</h2>
        <div id="conditions-chips" class="flex flex-wrap gap-2 mb-3"></div>
        <input id="other-condition" type="text" placeholder="Other existing conditions (optional)" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
      </div>

      <div>
        <h2 class="text-lg font-semibold text-slate-900 mb-2">3. Current Symptoms</h2>
        <div id="symptoms-chips" class="flex flex-wrap gap-2 mb-3"></div>
        <input id="other-symptoms" type="text" placeholder="Any other symptoms (e.g., chills, loss of appetite, neck stiffness)" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
      </div>

      <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label class="block text-sm font-medium text-slate-700 mb-1">Duration</label>
          <select id="duration" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:ring-2 focus:ring-teal-500 outline-none">
            <option value="Less than 24 hours">Less than 24 hours</option>
            <option value="1-3 days" selected>1–3 days</option>
            <option value="4-7 days">4–7 days</option>
            <option value="More than a week">More than a week</option>
          </select>
        </div>
        <div>
          <label class="block text-sm font-medium text-slate-700 mb-1">Severity</label>
          <div class="grid grid-cols-3 gap-2">
            <button type="button" data-severity="Mild" class="sev-btn rounded-lg border border-slate-300 py-2 text-sm font-medium">Mild</button>
            <button type="button" data-severity="Moderate" class="sev-btn rounded-lg border border-teal-600 bg-teal-50 text-teal-700 py-2 text-sm font-medium">Moderate</button>
            <button type="button" data-severity="Severe" class="sev-btn rounded-lg border border-slate-300 py-2 text-sm font-medium">Severe</button>
          </div>
        </div>
      </div>

      <div id="error-box" class="hidden bg-red-50 border border-red-200 text-red-700 text-sm rounded-lg p-3"></div>

      <button id="submit-btn" type="button" class="w-full bg-teal-600 hover:bg-teal-700 text-white font-semibold py-3 rounded-xl transition">
        Run Triage Agent
      </button>
    </section>

    <section id="followup-section" class="hidden bg-white rounded-2xl shadow-sm border border-slate-200 p-6 space-y-5">
      <div>
        <span class="text-xs font-semibold uppercase tracking-wide text-teal-600">Agent Follow-Up</span>
        <h2 class="text-xl font-bold text-slate-900 mt-1">Help me narrow down your symptoms</h2>
      </div>
      <div id="followup-list" class="space-y-4"></div>
      <div class="flex flex-col sm:flex-row gap-3">
        <button id="followup-submit-btn" type="button" class="flex-1 bg-teal-600 hover:bg-teal-700 text-white font-semibold py-3 rounded-xl transition">
          Submit & Get Assessment
        </button>
        <button id="skip-followup-btn" type="button" class="px-5 py-3 rounded-xl border border-slate-300 text-slate-700 font-medium hover:bg-slate-100 transition">
          Skip & Assess Now
        </button>
      </div>
    </section>

    <section id="loading-section" class="hidden bg-white rounded-2xl shadow-sm border border-slate-200 p-10 text-center">
      <div class="inline-block w-8 h-8 border-4 border-teal-600 border-t-transparent rounded-full animate-spin mb-3"></div>
      <p class="text-slate-600 font-medium">Executing LangGraph workflow & retrieving clinical guidelines...</p>
    </section>

    <section id="report-section" class="hidden space-y-5"></section>

    <section class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-base font-semibold text-slate-900">Recent Symptom Checks (Saved in SQLite)</h2>
        <button onclick="loadHistory()" class="text-xs text-teal-600 hover:underline font-medium">Refresh</button>
      </div>
      <div id="history-list" class="space-y-2 text-sm text-slate-600">Loading...</div>
    </section>
  </div>

  <script>
    const CONDITIONS = ["High BP (Hypertension)", "Diabetes (Sugar)", "Asthma", "Heart Condition", "Thyroid", "Allergies"];
    const SYMPTOMS = ["Fever", "Cold / Runny Nose", "Cough", "Sore Throat", "Headache", "Body Ache", "Back Pain", "Fatigue / Weakness", "Nausea / Vomiting", "Stomach Pain", "Dizziness", "Chest Pain", "Shortness of Breath"];

    let selectedConditions = new Set();
    let selectedSymptoms = new Set();
    let selectedSeverity = "Moderate";
    let currentQuestions = [];

    function renderChips(id, items, setObj) {
      const el = document.getElementById(id);
      el.innerHTML = "";
      items.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = item;
        btn.className = "px-3 py-1.5 rounded-full text-sm border transition " + (setObj.has(item) ? "bg-teal-600 text-white border-teal-600" : "bg-slate-50 text-slate-700 border-slate-300 hover:bg-slate-100");
        btn.onclick = () => {
          setObj.has(item) ? setObj.delete(item) : setObj.add(item);
          renderChips(id, items, setObj);
        };
        el.appendChild(btn);
      });
    }

    renderChips("conditions-chips", CONDITIONS, selectedConditions);
    renderChips("symptoms-chips", SYMPTOMS, selectedSymptoms);

    document.querySelectorAll(".sev-btn").forEach((btn) => {
      btn.onclick = () => {
        selectedSeverity = btn.dataset.severity;
        document.querySelectorAll(".sev-btn").forEach((b) => {
          b.className = "sev-btn rounded-lg border py-2 text-sm font-medium " + (b.dataset.severity === selectedSeverity ? "border-teal-600 bg-teal-50 text-teal-700" : "border-slate-300");
        });
      };
    });

    function setSection(visible) {
      ["intake-section", "followup-section", "loading-section", "report-section"].forEach((id) => {
        document.getElementById(id).classList.toggle("hidden", id !== visible);
      });
    }

    function showError(msg) {
      const box = document.getElementById("error-box");
      box.textContent = msg;
      box.classList.remove("hidden");
    }

    function buildPayload(followupQA = [], skipFollowup = false) {
      const conds = Array.from(selectedConditions);
      const extraCond = document.getElementById("other-condition").value.trim();
      if (extraCond) conds.push(extraCond);
      return {
        profile: {
          name: document.getElementById("name").value.trim() || "Patient",
          age: parseInt(document.getElementById("age").value, 10),
          weight_kg: parseFloat(document.getElementById("weight").value),
          existing_conditions: conds,
        },
        symptoms: Array.from(selectedSymptoms),
        other_symptoms: document.getElementById("other-symptoms").value.trim(),
        duration: document.getElementById("duration").value,
        severity: selectedSeverity,
        followup_qa: followupQA,
        skip_followup: skipFollowup,
      };
    }

    async function callTriage(payload) {
      setSection("loading-section");
      try {
        const res = await fetch("/api/triage", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Request failed");
        if (data.stage === "followup") {
          renderFollowUp(data.questions);
        } else {
          renderReport(data.report);
          loadHistory();
        }
      } catch (err) {
        setSection("intake-section");
        showError(err.message);
      }
    }

    function renderFollowUp(questions) {
      currentQuestions = questions;
      const list = document.getElementById("followup-list");
      list.innerHTML = questions.map((q, i) => `
        <div>
          <label class="block text-sm font-medium text-slate-800 mb-1">${i + 1}. ${q}</label>
          <input id="fq-${i}" type="text" placeholder="Your answer..." class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
        </div>
      `).join("");
      setSection("followup-section");
    }

    function renderReport(r) {
      const styles = {
        SELF_CARE: { bg: "bg-emerald-50 border-emerald-300", badge: "bg-emerald-600", label: "Self-Care / Monitor" },
        SEE_DOCTOR: { bg: "bg-amber-50 border-amber-300", badge: "bg-amber-600", label: "Consult a Doctor" },
        URGENT_CARE: { bg: "bg-red-50 border-red-300", badge: "bg-red-600", label: "Urgent Medical Care" },
      }[r.urgency_level];

      const listHtml = (arr) => arr.map((x) => `<li class="text-sm text-slate-700">• ${x}</li>`).join("");
      const causesHtml = r.possible_causes.map((c) => `
        <div class="border border-slate-200 rounded-xl p-4">
          <div class="flex justify-between items-center mb-1">
            <h4 class="font-semibold text-slate-900">${c.condition}</h4>
            <span class="text-xs px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700">${c.likelihood} Fit</span>
          </div>
          <p class="text-sm text-slate-600">${c.reasoning}</p>
        </div>
      `).join("");

      const sourcesBadges = (r.rag_sources_used || []).map((s) => `<span class="text-xs bg-teal-50 text-teal-800 border border-teal-200 px-2.5 py-1 rounded-full">${s}</span>`).join(" ");

      document.getElementById("report-section").innerHTML = `
        <div class="rounded-2xl border p-6 ${styles.bg}">
          <span class="inline-block text-xs font-bold uppercase text-white px-3 py-1 rounded-full ${styles.badge}">${styles.label}</span>
          <h2 class="text-2xl font-bold text-slate-900 mt-3">${r.urgency_headline}</h2>
          <p class="text-slate-700 mt-2">${r.summary}</p>
        </div>
        <div class="bg-white rounded-2xl border border-slate-200 p-6 space-y-3">
          <h3 class="text-lg font-semibold text-slate-900">Possible Explanations</h3>
          ${causesHtml}
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div class="bg-white rounded-2xl border border-slate-200 p-5">
            <h3 class="font-semibold text-slate-900 mb-2">Safe Home Care</h3>
            <ul class="space-y-1.5">${listHtml(r.home_care_steps)}</ul>
          </div>
          <div class="bg-white rounded-2xl border border-slate-200 p-5">
            <h3 class="font-semibold text-slate-900 mb-2">Profile & Condition Notes</h3>
            <ul class="space-y-1.5">${listHtml(r.condition_specific_notes)}</ul>
          </div>
        </div>
        <div class="bg-red-50 rounded-2xl border border-red-200 p-5">
          <h3 class="font-semibold text-red-900 mb-2">When to Escalate Immediately</h3>
          <ul class="space-y-1.5">${listHtml(r.red_flags_to_watch)}</ul>
        </div>
        <div class="bg-white rounded-2xl border border-slate-200 p-4">
          <p class="text-xs font-semibold text-slate-500 uppercase mb-2">Clinical Guidelines Retrieved (RAG)</p>
          <div class="flex flex-wrap gap-2">${sourcesBadges}</div>
        </div>
        <p class="text-xs text-slate-500 text-center">${r.disclaimer}</p>
        <button onclick="location.reload()" class="w-full py-3 rounded-xl border border-slate-300 bg-white font-semibold text-slate-700 hover:bg-slate-100">
          Start New Check
        </button>
      `;
      setSection("report-section");
    }

    async function loadHistory() {
      try {
        const res = await fetch("/api/history");
        const data = await res.json();
        const box = document.getElementById("history-list");
        if (!data.records.length) {
          box.innerHTML = `<p class="text-slate-400">No checks recorded yet.</p>`;
          return;
        }
        box.innerHTML = data.records.map((r) => `
          <div class="flex flex-wrap justify-between items-center border border-slate-100 rounded-lg p-2.5 bg-slate-50">
            <div>
              <span class="font-semibold text-slate-800">${r.patient_name}</span> (Age ${r.age}) —
              <span class="text-slate-600">${r.symptoms.join(", ")}</span>
            </div>
            <span class="text-xs font-semibold px-2 py-0.5 rounded bg-slate-200 text-slate-800">${r.urgency_level}</span>
          </div>
        `).join("");
      } catch {
        document.getElementById("history-list").textContent = "Unable to load history.";
      }
    }

    document.getElementById("submit-btn").onclick = () => {
      document.getElementById("error-box").classList.add("hidden");
      const age = document.getElementById("age").value;
      const weight = document.getElementById("weight").value;
      const other = document.getElementById("other-symptoms").value.trim();
      if (!age || !weight) return showError("Please enter your age and weight.");
      if (selectedSymptoms.size === 0 && !other) return showError("Please select or describe at least one symptom.");
      callTriage(buildPayload());
    };

    document.getElementById("followup-submit-btn").onclick = () => {
      const qa = currentQuestions.map((q, i) => ({
        question: q,
        answer: document.getElementById(`fq-${i}`).value.trim() || "Not sure",
      }));
      callTriage(buildPayload(qa, false));
    };

    document.getElementById("skip-followup-btn").onclick = () => callTriage(buildPayload([], true));

    loadHistory();
  </script>
</body>
</html>
''',

    "tests/test_agent.py": r'''from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agent import detect_emergency, run_triage_agent
from app.database import Base, get_recent_logs, save_triage_log
from app.main import app
from app.rag import ClinicalRAG
from app.schemas import PatientProfile, SymptomIntake


def test_emergency_chip_triggers_urgent_care_without_llm():
    intake = SymptomIntake(
        profile=PatientProfile(name="TestUser", age=45, weight_kg=75, existing_conditions=["High BP"]),
        symptoms=["Chest Pain", "Dizziness"],
        duration="Less than 24 hours",
        severity="Severe",
    )
    assert detect_emergency(intake) == "Chest Pain"
    result = run_triage_agent(intake)
    assert result["stage"] == "report"
    assert result["report"]["urgency_level"] == "URGENT_CARE"


def test_emergency_keyword_in_free_text_triggers_urgent_care():
    intake = SymptomIntake(
        profile=PatientProfile(name="TestUser", age=30, weight_kg=65),
        symptoms=["Cough"],
        other_symptoms="having severe trouble breathing since morning",
        duration="Less than 24 hours",
        severity="Severe",
    )
    assert detect_emergency(intake) == "trouble breathing"
    result = run_triage_agent(intake)
    assert result["report"]["urgency_level"] == "URGENT_CARE"


def test_rag_retrieves_diabetes_guidelines_offline():
    rag = ClinicalRAG(guidelines_path="data/clinical_guidelines.md")
    results = rag._keyword_fallback("fever with diabetes blood sugar", top_k=2)
    titles = [r["title"] for r in results]
    assert any("Diabetes" in t for t in titles)


def test_sqlite_save_and_fetch():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    row_id = save_triage_log(
        patient_name="Meera",
        age=32,
        weight_kg=58.0,
        existing_conditions=["Diabetes (Sugar)"],
        symptoms=["Fever", "Fatigue"],
        severity="Moderate",
        urgency_level="SEE_DOCTOR",
        urgency_headline="Consult a Doctor",
        summary="Monitor blood sugar and see a doctor.",
        db_session_factory=TestingSession,
    )
    assert row_id == 1
    logs = get_recent_logs(limit=5, db_session_factory=TestingSession)
    assert len(logs) == 1
    assert logs[0]["patient_name"] == "Meera"


def test_api_rejects_empty_symptoms():
    client = TestClient(app)
    res = client.post(
        "/api/triage",
        json={
            "profile": {"name": "Aarav", "age": 25, "weight_kg": 68, "existing_conditions": []},
            "symptoms": [],
            "other_symptoms": "",
            "duration": "1-3 days",
            "severity": "Mild",
        },
    )
    assert res.status_code == 400
''',
}


def main():
    for rel_path, content in FILES.items():
        path = Path(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Created: {rel_path}")

    env_path = Path(".env")
    if not env_path.exists():
        env_path.write_text(FILES[".env.example"], encoding="utf-8")
        print("Created: .env (remember to add your real GEMINI_API_KEY!)")
    else:
        print("Skipped: .env already exists")

    print("\nAll project files are ready!")


if __name__ == "__main__":
    main()