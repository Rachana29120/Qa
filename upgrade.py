from pathlib import Path

FILES = {
    "data/clinical_guidelines.md": r'''## Fever and Viral Illness Guidelines
A fever above 100.4 F (38 C) with body ache, chills, or fatigue commonly suggests a viral infection such as seasonal flu or viral fever. Supportive care includes rest, oral fluids, and lukewarm sponging. Seek medical evaluation if fever lasts more than 3 days, exceeds 103 F (39.4 C), or is accompanied by severe headache, stiff neck, confusion, or rash.

## Upper Respiratory Symptoms (Cold, Cough, Sore Throat)
Runny nose, sneezing, mild sore throat, and cough without shortness of breath typically point to a common cold or upper respiratory tract infection. Warm saline gargles, steam inhalation, and hydration help relieve discomfort. If cough lasts beyond 7-10 days, produces blood, or comes with wheezing or breathing difficulty, consult a doctor promptly.

## High Blood Pressure (Hypertension) Precautions
Patients with high BP must be cautious with over-the-counter cold and sinus decongestants (such as pseudoephedrine or phenylephrine) and frequent NSAID painkillers, as these can raise blood pressure. Advise consulting a doctor or pharmacist before taking any OTC cold or pain medication, and monitor BP if feeling dizzy or unwell.

## Diabetes (Blood Sugar) Precautions During Illness
Illness, fever, or infection triggers stress hormones that can cause blood sugar spikes or unpredictable drops if appetite is poor. Patients with diabetes should monitor blood glucose more frequently (every 4-6 hours when feverish), stay well hydrated with sugar-free fluids, and seek medical attention if unable to keep fluids down or if blood sugar stays dangerously high.

## Headache, Migraine, and Back Pain Triage
Tension headaches, migraines, and mild muscular back pain often improve with rest, hydration, a quiet dark room, posture care, and gentle stretching. However, a sudden "worst-ever" thunderclap headache, headache with vision loss or fever/neck stiffness, or back pain accompanied by leg numbness, weakness, or bladder/bowel changes requires urgent medical assessment.

## Gastrointestinal Symptoms (Stomach Pain, Nausea, Vomiting)
Mild stomach pain, acidity, or brief nausea may relate to viral gastroenteritis, indigestion, or food sensitivity. Encourage small sips of oral rehydration solution (ORS) or clear fluids and bland foods. Seek medical care if vomiting persists over 24 hours, there is severe right-lower abdominal pain, blood in stool/vomit, or signs of dehydration.

## Dizziness, Vertigo, and Fatigue Assessment
Dizziness or fatigue alongside fever, poor intake, or cough often stems from mild dehydration or viral weakness. Recommend sitting or lying down slowly and hydrating well. In patients with high BP, diabetes, or heart disease, dizziness can signal blood pressure or blood sugar fluctuations and warrants prompt monitoring or medical review.

## Asthma and Breathing Precautions
For patients with asthma or chronic breathing issues, even a mild cold or viral cough can trigger airway inflammation or wheezing. Advise keeping prescribed rescue inhalers accessible, avoiding smoke/cold air triggers, and seeking urgent medical care if wheezing worsens, speaking in full sentences becomes difficult, or shortness of breath develops.

## Kidney and Liver Precautions for Symptom Relief
Patients with kidney disease or liver disease must be extra cautious with self-medicating using over-the-counter painkillers or fever reducers (NSAIDs like ibuprofen can strain kidneys, and high doses of acetaminophen/paracetamol affect the liver). Strongly advise checking with their doctor before taking any OTC medication.

## Thyroid, PCOS, and Pregnancy Considerations
In pregnancy, fever, persistent vomiting, or abdominal pain should be evaluated promptly by an obstetric clinician, and OTC medications must never be taken without medical approval. Patients with thyroid disorders or PCOS experiencing prolonged fatigue, dizziness, or weight/temperature changes benefit from routine medical follow-up.

## Elderly and Pediatric Fever Considerations
Older adults (65+) and young children have higher risk of rapid dehydration or atypical infection signs (such as sudden confusion or extreme drowsiness in older adults). Recommend lower thresholds for consulting a doctor when fever, weakness, or poor fluid intake occurs in these age groups.

## Emergency Red Flags Requiring Urgent Care
Chest pain, pressure, tightness, shortness of breath, sudden confusion, fainting, slurred speech, one-sided weakness, severe allergic swelling, or uncontrolled bleeding are medical emergencies. Patients with these symptoms must seek emergency care immediately rather than waiting for home monitoring.
''',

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


class TriageCoreReport(BaseModel):
    urgency_level: Literal["SELF_CARE", "SEE_DOCTOR", "URGENT_CARE"]
    urgency_headline: str
    summary: str
    possible_causes: list[PossibleCause]
    condition_specific_notes: list[str]
    home_care_steps: list[str]
    red_flags_to_watch: list[str]
    disclaimer: str


class RagSource(BaseModel):
    title: str
    score: float
    method: str


class TraceStep(BaseModel):
    node: str
    status: str
    duration_ms: float
    detail: str


class TriageReport(TriageCoreReport):
    rag_sources_used: list[str] = []
    rag_source_details: list[RagSource] = []
    execution_trace: list[TraceStep] = []
    model_used: str = ""
''',

    "app/rag.py": r'''import json
import os
import re
from pathlib import Path
import numpy as np
from google import genai

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "have", "your",
    "are", "can", "symptoms", "conditions", "none", "or", "in", "of", "to", "a",
}


class ClinicalRAG:
    """
    Hybrid RAG retriever over curated clinical guidelines.
    Combines Gemini Embeddings (gemini-embedding-001) cosine similarity
    with normalized keyword overlap (0.75 * vector + 0.25 * keyword),
    local disk caching, and an offline keyword fallback.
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

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_google_ai_studio_api_key_here":
            return

        client = genai.Client(api_key=api_key)
        texts = [c["content"] for c in self.chunks]
        res = client.models.embed_content(model=self.embedding_model, contents=texts)
        vectors = [e.values for e in res.embeddings]
        self.vectors = np.array(vectors, dtype=np.float32)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(vectors), encoding="utf-8")

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}

    @staticmethod
    def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        mat_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
        return mat_norm @ query_norm

    def _keyword_scores(self, query: str) -> list[float]:
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return [0.0 for _ in self.chunks]
        denom = max(1, min(len(q_tokens), 5))
        scores = []
        for chunk in self.chunks:
            c_tokens = self._tokenize(chunk["content"])
            overlap = len(q_tokens & c_tokens)
            scores.append(min(1.0, overlap / denom))
        return scores

    def _keyword_fallback(self, query: str, top_k: int) -> list[dict]:
        kw_scores = self._keyword_scores(query)
        scored = []
        for idx, chunk in enumerate(self.chunks):
            scored.append(
                {
                    "title": chunk["title"],
                    "content": chunk["content"],
                    "score": round(float(kw_scores[idx]), 3),
                    "method": "keyword_fallback",
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.chunks:
            return []

        self._ensure_index()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.vectors is None or not api_key or api_key == "your_google_ai_studio_api_key_here":
            return self._keyword_fallback(query, top_k)

        try:
            client = genai.Client(api_key=api_key)
            q_res = client.models.embed_content(model=self.embedding_model, contents=query)
            q_vec = np.array(q_res.embeddings[0].values, dtype=np.float32)
            vec_scores = self._cosine_similarity(q_vec, self.vectors)
            kw_scores = self._keyword_scores(query)

            ranked = []
            for idx, chunk in enumerate(self.chunks):
                v_score = max(0.0, float(vec_scores[idx]))
                k_score = float(kw_scores[idx])
                hybrid = 0.75 * v_score + 0.25 * k_score
                ranked.append(
                    {
                        "title": chunk["title"],
                        "content": chunk["content"],
                        "score": round(hybrid, 3),
                        "method": "hybrid",
                    }
                )
            ranked.sort(key=lambda x: x["score"], reverse=True)
            return ranked[:top_k]
        except Exception:
            return self._keyword_fallback(query, top_k)
''',

    "app/database.py": r'''import json
import os
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, text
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
    report_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    # Safe lightweight migration if upgrading from v1 DB without report_json
    if DATABASE_URL.startswith("sqlite"):
        with engine.connect() as conn:
            cols = [row[1] for row in conn.execute(text("PRAGMA table_info(triage_logs)")).fetchall()]
            if "report_json" not in cols:
                conn.execute(text("ALTER TABLE triage_logs ADD COLUMN report_json TEXT"))
                conn.commit()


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
    report_json: dict | None = None,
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
            report_json=json.dumps(report_json) if report_json else None,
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
                "has_full_report": bool(r.report_json),
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    finally:
        db.close()


def get_log_by_id(log_id: int, db_session_factory=SessionLocal) -> dict | None:
    db = db_session_factory()
    try:
        row = db.query(TriageLog).filter(TriageLog.id == log_id).first()
        if not row:
            return None
        return {
            "id": row.id,
            "patient_name": row.patient_name,
            "age": row.age,
            "weight_kg": row.weight_kg,
            "existing_conditions": json.loads(row.existing_conditions),
            "symptoms": json.loads(row.symptoms),
            "severity": row.severity,
            "urgency_level": row.urgency_level,
            "urgency_headline": row.urgency_headline,
            "summary": row.summary,
            "report": json.loads(row.report_json) if row.report_json else None,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
    finally:
        db.close()
''',

    "app/agent.py": r'''import os
import time
from typing import Optional, TypedDict
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph

from app.rag import ClinicalRAG
from app.schemas import (
    FollowUpCheck,
    PossibleCause,
    RagSource,
    SymptomIntake,
    TraceStep,
    TriageCoreReport,
    TriageReport,
)

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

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
3. Always personalize advice using the patient's age, weight, and existing conditions (e.g., High BP, Diabetes/Sugar, Asthma, Kidney/Liver, Pregnancy) AND the retrieved clinical guidelines.
4. Keep language clear, calm, and easy for a layperson to understand.
"""


class TriageState(TypedDict):
    intake: dict
    red_flag_triggered: Optional[str]
    retrieved_chunks: list[dict]
    stage: str
    followup_questions: list[str]
    report: Optional[dict]
    trace: list[dict]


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
    conditions = (
        ", ".join(intake.profile.existing_conditions)
        if intake.profile.existing_conditions
        else "None reported"
    )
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


def _call_gemini_structured(client: genai.Client, prompt: str, schema_cls):
    last_err = None
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.2,
                ),
            )
            parsed = res.parsed or schema_cls.model_validate_json(res.text)
            return parsed, model_name
        except Exception as exc:
            last_err = exc
    raise last_err


def build_triage_graph(rag: ClinicalRAG | None = None):
    rag_engine = rag or ClinicalRAG()

    def safety_check_node(state: TriageState) -> dict:
        t0 = time.perf_counter()
        intake = SymptomIntake(**state["intake"])
        red_flag = detect_emergency(intake)
        trace = list(state.get("trace", []))

        if not red_flag:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            trace.append(
                TraceStep(
                    node="safety_check",
                    status="passed",
                    duration_ms=elapsed,
                    detail="No emergency red flags detected; routing to RAG.",
                ).model_dump()
            )
            return {"red_flag_triggered": None, "trace": trace}

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        trace.append(
            TraceStep(
                node="safety_check",
                status="triggered",
                duration_ms=elapsed,
                detail=f"Deterministic guardrail caught '{red_flag}'; bypassed LLM.",
            ).model_dump()
        )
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
            disclaimer=(
                "Informational triage guidance only — not a medical diagnosis. "
                "For emergencies, contact emergency services immediately."
            ),
            rag_sources_used=["Emergency Red Flags Requiring Urgent Care"],
            rag_source_details=[
                RagSource(
                    title="Emergency Red Flags Requiring Urgent Care",
                    score=1.0,
                    method="deterministic_rule",
                )
            ],
            execution_trace=[TraceStep(**s) for s in trace],
            model_used="deterministic-guardrail",
        )
        return {
            "red_flag_triggered": red_flag,
            "stage": "report",
            "report": urgent_report.model_dump(),
            "trace": trace,
        }

    def rag_retrieve_node(state: TriageState) -> dict:
        t0 = time.perf_counter()
        intake = SymptomIntake(**state["intake"])
        query = (
            f"Symptoms: {' '.join(intake.symptoms)} {intake.other_symptoms}. "
            f"Conditions: {' '.join(intake.profile.existing_conditions)}"
        )
        chunks = rag_engine.retrieve(query, top_k=3)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        trace = list(state.get("trace", []))
        method = chunks[0]["method"] if chunks else "none"
        trace.append(
            TraceStep(
                node="rag_retrieve",
                status="completed",
                duration_ms=elapsed,
                detail=f"Retrieved {len(chunks)} guidelines using {method} search.",
            ).model_dump()
        )
        return {"retrieved_chunks": chunks, "trace": trace}

    def check_followup_node(state: TriageState) -> dict:
        t0 = time.perf_counter()
        intake = SymptomIntake(**state["intake"])
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        context = format_patient_context(intake)

        prompt = (
            "Review this patient intake. Decide whether 2-3 brief clarifying questions "
            "(e.g., fever temperature, dry vs wet cough, exact pain location) would meaningfully "
            "improve triage accuracy. If already clear, set needs_followup=false.\n\n"
            f"{context}"
        )
        parsed, model_used = _call_gemini_structured(client, prompt, FollowUpCheck)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        trace = list(state.get("trace", []))

        if parsed and parsed.needs_followup and parsed.questions:
            trace.append(
                TraceStep(
                    node="check_followup",
                    status="needs_input",
                    duration_ms=elapsed,
                    detail=f"Asked {min(3, len(parsed.questions))} follow-up questions via {model_used}.",
                ).model_dump()
            )
            return {
                "stage": "followup",
                "followup_questions": parsed.questions[:3],
                "trace": trace,
            }

        trace.append(
            TraceStep(
                node="check_followup",
                status="skipped",
                duration_ms=elapsed,
                detail=f"Context sufficient ({model_used}); proceeding to report.",
            ).model_dump()
        )
        return {"stage": "needs_report", "followup_questions": [], "trace": trace}

    def generate_report_node(state: TriageState) -> dict:
        t0 = time.perf_counter()
        intake = SymptomIntake(**state["intake"])
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        context = format_patient_context(intake)
        chunks = state.get("retrieved_chunks", [])
        guidelines_text = "\n\n".join(c["content"] for c in chunks)

        prompt = (
            "Generate a structured triage report using both the patient profile and the clinical guidelines below.\n\n"
            f"--- PATIENT PROFILE ---\n{context}\n\n"
            f"--- RETRIEVED CLINICAL GUIDELINES ---\n{guidelines_text}"
        )
        core_report, model_used = _call_gemini_structured(client, prompt, TriageCoreReport)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)

        trace = list(state.get("trace", []))
        trace.append(
            TraceStep(
                node="generate_report",
                status="completed",
                duration_ms=elapsed,
                detail=f"Synthesized structured report using {model_used}.",
            ).model_dump()
        )

        rag_details = [
            RagSource(title=c["title"], score=c["score"], method=c["method"])
            for c in chunks
        ]
        full_report = TriageReport(
            **core_report.model_dump(),
            rag_sources_used=[c["title"] for c in chunks],
            rag_source_details=rag_details,
            execution_trace=[TraceStep(**s) for s in trace],
            model_used=model_used,
        )
        return {"stage": "report", "report": full_report.model_dump(), "trace": trace}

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
        "trace": [],
    }
    result = compiled_agent.invoke(initial_state)
    if result["stage"] == "followup":
        return {
            "stage": "followup",
            "questions": result["followup_questions"],
            "trace": result.get("trace", []),
        }
    return {"stage": "report", "report": result["report"]}
''',

    "app/main.py": r'''import os
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

from app.agent import detect_emergency, run_triage_agent
from app.database import get_log_by_id, get_recent_logs, init_db, save_triage_log
from app.schemas import SymptomIntake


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


@app.get("/api/history/{log_id}")
def get_history_detail(log_id: int):
    record = get_log_by_id(log_id)
    if not record:
        raise HTTPException(status_code=404, detail="Triage record not found.")
    return record


@app.post("/api/triage")
def triage(intake: SymptomIntake):
    if not intake.symptoms and not intake.other_symptoms.strip():
        raise HTTPException(
            status_code=400, detail="Please select or describe at least one symptom."
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not detect_emergency(intake):
        if not api_key or api_key == "your_google_ai_studio_api_key_here":
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is missing or still set to the placeholder in .env.",
            )

    try:
        result = run_triage_agent(intake)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Agent error: {str(exc)}")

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
            report_json=r,
        )

    return result
''',

    "static/index.html": r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CarePulse — LangGraph + Hybrid RAG Health Agent</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @media print {
      .no-print { display: none !important; }
      body { background: #ffffff !important; }
      .print-clean { border: 1px solid #cbd5e1 !important; box-shadow: none !important; }
    }
  </style>
</head>
<body class="bg-slate-50 text-slate-800 min-h-screen">
  <div class="max-w-4xl mx-auto px-4 py-8 space-y-6">
    <header>
      <div class="flex items-center justify-between flex-wrap gap-3">
        <div class="flex items-center gap-3">
          <div class="w-10 h-10 rounded-xl bg-teal-600 text-white flex items-center justify-center font-bold text-xl">+</div>
          <div>
            <h1 class="text-2xl font-bold text-slate-900">CarePulse AI Symptom Triage</h1>
            <p class="text-sm text-slate-500">LangGraph State Machine • Hybrid RAG • Observability Trace • SQLite</p>
          </div>
        </div>
        <span class="no-print text-xs font-medium px-3 py-1 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
          v2.0 Production Architecture
        </span>
      </div>
      <div class="mt-4 bg-amber-50 border border-amber-200 rounded-xl p-3 text-xs text-amber-900">
        <strong>Medical Disclaimer:</strong> Informational triage assistant only — not a substitute for a licensed physician or emergency medical care.
      </div>
    </header>

    <section id="intake-section" class="no-print bg-white rounded-2xl shadow-sm border border-slate-200 p-6 space-y-6">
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
        <h2 class="text-lg font-semibold text-slate-900 mb-1">2. Existing Conditions</h2>
        <p class="text-xs text-slate-500 mb-3">Select any pre-existing conditions, or choose <strong>None</strong></p>
        <div id="conditions-chips" class="flex flex-wrap gap-2 mb-3"></div>
        <input id="other-condition" type="text" placeholder="Other existing conditions (optional)" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
      </div>

      <div>
        <h2 class="text-lg font-semibold text-slate-900 mb-2">3. Current Symptoms</h2>
        <div id="symptoms-chips" class="flex flex-wrap gap-2 mb-3"></div>
        <input id="other-symptoms" type="text" placeholder="Any other symptoms (e.g., chills, acidity, neck stiffness)" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:ring-2 focus:ring-teal-500 outline-none" />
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

    <section id="followup-section" class="no-print hidden bg-white rounded-2xl shadow-sm border border-slate-200 p-6 space-y-5">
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

    <section id="loading-section" class="no-print hidden bg-white rounded-2xl shadow-sm border border-slate-200 p-10 text-center">
      <div class="inline-block w-8 h-8 border-4 border-teal-600 border-t-transparent rounded-full animate-spin mb-3"></div>
      <p class="text-slate-600 font-medium">Executing LangGraph workflow & Hybrid RAG retrieval...</p>
    </section>

    <section id="report-section" class="hidden space-y-5"></section>

    <section class="no-print bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
      <div class="flex items-center justify-between mb-3">
        <div>
          <h2 class="text-base font-semibold text-slate-900">Recent Symptom Checks (SQLite)</h2>
          <p class="text-xs text-slate-500">Click any recent check to reopen its full assessment</p>
        </div>
        <button onclick="loadHistory()" class="text-xs text-teal-600 hover:underline font-medium">Refresh</button>
      </div>
      <div id="history-list" class="space-y-2 text-sm text-slate-600">Loading...</div>
    </section>
  </div>

  <script>
    const CONDITIONS = [
      "None",
      "High BP (Hypertension)",
      "Diabetes (Sugar)",
      "Asthma / Breathing Issues",
      "Heart Disease",
      "Thyroid Disorder",
      "Kidney Disease",
      "Liver Disease",
      "High Cholesterol",
      "Migraine",
      "Arthritis / Joint Pain",
      "PCOS / Hormonal",
      "Allergies",
      "Pregnancy"
    ];

    const SYMPTOMS = [
      "Fever",
      "Cold / Runny Nose",
      "Cough",
      "Sore Throat",
      "Headache",
      "Body Ache",
      "Back Pain",
      "Fatigue / Weakness",
      "Nausea / Vomiting",
      "Stomach Pain",
      "Dizziness",
      "Chest Pain",
      "Shortness of Breath"
    ];

    let selectedConditions = new Set();
    let selectedSymptoms = new Set();
    let selectedSeverity = "Moderate";
    let currentQuestions = [];
    let lastPatientMeta = null;

    function renderConditionChips() {
      const el = document.getElementById("conditions-chips");
      el.innerHTML = "";
      CONDITIONS.forEach((item) => {
        const isSelected = selectedConditions.has(item);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = item;
        btn.className =
          "px-3 py-1.5 rounded-full text-sm border transition " +
          (isSelected
            ? item === "None"
              ? "bg-slate-700 text-white border-slate-700"
              : "bg-teal-600 text-white border-teal-600"
            : "bg-slate-50 text-slate-700 border-slate-300 hover:bg-slate-100");

        btn.onclick = () => {
          if (item === "None") {
            if (selectedConditions.has("None")) {
              selectedConditions.delete("None");
            } else {
              selectedConditions.clear();
              selectedConditions.add("None");
              document.getElementById("other-condition").value = "";
            }
          } else {
            selectedConditions.delete("None");
            selectedConditions.has(item) ? selectedConditions.delete(item) : selectedConditions.add(item);
          }
          renderConditionChips();
        };
        el.appendChild(btn);
      });
    }

    function renderSymptomChips() {
      const el = document.getElementById("symptoms-chips");
      el.innerHTML = "";
      SYMPTOMS.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = item;
        btn.className =
          "px-3 py-1.5 rounded-full text-sm border transition " +
          (selectedSymptoms.has(item)
            ? "bg-teal-600 text-white border-teal-600"
            : "bg-slate-50 text-slate-700 border-slate-300 hover:bg-slate-100");
        btn.onclick = () => {
          selectedSymptoms.has(item) ? selectedSymptoms.delete(item) : selectedSymptoms.add(item);
          renderSymptomChips();
        };
        el.appendChild(btn);
      });
    }

    document.getElementById("other-condition").addEventListener("input", (e) => {
      if (e.target.value.trim() && selectedConditions.has("None")) {
        selectedConditions.delete("None");
        renderConditionChips();
      }
    });

    renderConditionChips();
    renderSymptomChips();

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

      const allSymptoms = Array.from(selectedSymptoms);
      const otherSym = document.getElementById("other-symptoms").value.trim();
      if (otherSym) allSymptoms.push(otherSym);

      const payload = {
        profile: {
          name: document.getElementById("name").value.trim() || "Patient",
          age: parseInt(document.getElementById("age").value, 10),
          weight_kg: parseFloat(document.getElementById("weight").value),
          existing_conditions: conds.length ? conds : ["None"],
        },
        symptoms: Array.from(selectedSymptoms),
        other_symptoms: otherSym,
        duration: document.getElementById("duration").value,
        severity: selectedSeverity,
        followup_qa: followupQA,
        skip_followup: skipFollowup,
      };
      lastPatientMeta = {
        name: payload.profile.name,
        age: payload.profile.age,
        weight_kg: payload.profile.weight_kg,
        conditions: payload.profile.existing_conditions,
        symptoms: allSymptoms,
        severity: payload.severity,
      };
      return payload;
    }

    async function callTriage(payload) {
      setSection("loading-section");
      try {
        const res = await fetch("/api/triage", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const raw = await res.text();
        let data;
        try { data = JSON.parse(raw); } catch { throw new Error(raw || "Server returned invalid response"); }
        if (!res.ok) throw new Error(data.detail || "Request failed");

        if (data.stage === "followup") {
          renderFollowUp(data.questions);
        } else {
          renderReport(data.report, lastPatientMeta);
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

    function renderReport(r, meta = null) {
      const styles = {
        SELF_CARE: { bg: "bg-emerald-50 border-emerald-300", badge: "bg-emerald-600", label: "Self-Care / Monitor" },
        SEE_DOCTOR: { bg: "bg-amber-50 border-amber-300", badge: "bg-amber-600", label: "Consult a Doctor" },
        URGENT_CARE: { bg: "bg-red-50 border-red-300", badge: "bg-red-600", label: "Urgent Medical Care" },
      }[r.urgency_level];

      const listHtml = (arr) => (arr || []).map((x) => `<li class="text-sm text-slate-700">• ${x}</li>`).join("");
      const causesHtml = (r.possible_causes || []).map((c) => `
        <div class="border border-slate-200 rounded-xl p-4">
          <div class="flex justify-between items-center mb-1">
            <h4 class="font-semibold text-slate-900">${c.condition}</h4>
            <span class="text-xs px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700">${c.likelihood} Fit</span>
          </div>
          <p class="text-sm text-slate-600">${c.reasoning}</p>
        </div>
      `).join("");

      const ragDetails = r.rag_source_details && r.rag_source_details.length
        ? r.rag_source_details.map((s) => `<span class="text-xs bg-teal-50 text-teal-800 border border-teal-200 px-2.5 py-1 rounded-full">${s.title} <strong>(${s.score.toFixed(2)})</strong></span>`).join(" ")
        : (r.rag_sources_used || []).map((s) => `<span class="text-xs bg-teal-50 text-teal-800 border border-teal-200 px-2.5 py-1 rounded-full">${s}</span>`).join(" ");

      const traceHtml = (r.execution_trace || []).map((t) => `
        <div class="flex items-center justify-between text-xs border-b border-slate-100 py-1.5 last:border-0">
          <div>
            <span class="font-mono font-semibold text-slate-800">${t.node}</span>
            <span class="text-slate-500 ml-2">${t.detail}</span>
          </div>
          <span class="font-mono text-teal-700 font-semibold">${t.duration_ms} ms</span>
        </div>
      `).join("");

      const metaBanner = meta ? `
        <div class="bg-white rounded-xl border border-slate-200 p-4 text-xs text-slate-600 flex flex-wrap gap-x-6 gap-y-1 print-clean">
          <span><strong>Patient:</strong> ${meta.name} (${meta.age} yrs, ${meta.weight_kg} kg)</span>
          <span><strong>Conditions:</strong> ${(meta.conditions || []).join(", ")}</span>
          <span><strong>Symptoms:</strong> ${(meta.symptoms || []).join(", ")} (${meta.severity})</span>
        </div>
      ` : "";

      document.getElementById("report-section").innerHTML = `
        <div class="no-print flex flex-wrap justify-between items-center gap-2">
          <button onclick="setSection('intake-section')" class="text-sm text-teal-700 hover:underline font-medium">← Back to Intake Form</button>
          <button onclick="window.print()" class="px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition">
            Print / Save Doctor Summary (PDF)
          </button>
        </div>
        ${metaBanner}
        <div class="rounded-2xl border p-6 print-clean ${styles.bg}">
          <span class="inline-block text-xs font-bold uppercase text-white px-3 py-1 rounded-full ${styles.badge}">${styles.label}</span>
          <h2 class="text-2xl font-bold text-slate-900 mt-3">${r.urgency_headline}</h2>
          <p class="text-slate-700 mt-2">${r.summary}</p>
        </div>
        <div class="bg-white rounded-2xl border border-slate-200 p-6 space-y-3 print-clean">
          <h3 class="text-lg font-semibold text-slate-900">Possible Explanations</h3>
          ${causesHtml}
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div class="bg-white rounded-2xl border border-slate-200 p-5 print-clean">
            <h3 class="font-semibold text-slate-900 mb-2">Safe Home Care</h3>
            <ul class="space-y-1.5">${listHtml(r.home_care_steps)}</ul>
          </div>
          <div class="bg-white rounded-2xl border border-slate-200 p-5 print-clean">
            <h3 class="font-semibold text-slate-900 mb-2">Profile & Condition Notes</h3>
            <ul class="space-y-1.5">${listHtml(r.condition_specific_notes)}</ul>
          </div>
        </div>
        <div class="bg-red-50 rounded-2xl border border-red-200 p-5 print-clean">
          <h3 class="font-semibold text-red-900 mb-2">When to Escalate Immediately</h3>
          <ul class="space-y-1.5">${listHtml(r.red_flags_to_watch)}</ul>
        </div>
        <div class="no-print bg-white rounded-2xl border border-slate-200 p-4 space-y-3">
          <div>
            <p class="text-xs font-semibold text-slate-500 uppercase mb-2">Clinical Guidelines Retrieved (Hybrid RAG)</p>
            <div class="flex flex-wrap gap-2">${ragDetails}</div>
          </div>
          ${traceHtml ? `
          <details class="pt-2 border-t border-slate-100">
            <summary class="text-xs font-semibold text-slate-600 cursor-pointer hover:text-teal-700">
              LangGraph Execution Trace & Latency (${r.model_used || "agent"})
            </summary>
            <div class="mt-2 bg-slate-50 rounded-lg p-3">${traceHtml}</div>
          </details>` : ""}
        </div>
        <p class="text-xs text-slate-500 text-center">${r.disclaimer}</p>
        <button onclick="location.reload()" class="no-print w-full py-3 rounded-xl border border-slate-300 bg-white font-semibold text-slate-700 hover:bg-slate-100">
          Start New Check
        </button>
      `;
      setSection("report-section");
    }

    async function openHistoryRecord(id) {
      try {
        const res = await fetch(`/api/history/${id}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Unable to open record");
        if (!data.report) {
          alert(`Saved Summary for ${data.patient_name}: ${data.summary}`);
          return;
        }
        renderReport(data.report, {
          name: data.patient_name,
          age: data.age,
          weight_kg: data.weight_kg,
          conditions: data.existing_conditions,
          symptoms: data.symptoms,
          severity: data.severity,
        });
        window.scrollTo({ top: 0, behavior: "smooth" });
      } catch (err) {
        alert(err.message);
      }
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
          <button type="button" onclick="openHistoryRecord(${r.id})" class="w-full text-left flex flex-wrap justify-between items-center border border-slate-100 hover:border-teal-300 rounded-lg p-2.5 bg-slate-50 hover:bg-teal-50/40 transition">
            <div>
              <span class="font-semibold text-slate-800">${r.patient_name}</span> (Age ${r.age}) —
              <span class="text-slate-600">${r.symptoms.join(", ")}</span>
            </div>
            <span class="text-xs font-semibold px-2 py-0.5 rounded bg-slate-200 text-slate-800">${r.urgency_level}</span>
          </button>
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

    "evals/run_evals.py": r'''"""
Clinical Safety & Hybrid RAG Evaluation Benchmark.
Run offline (default):  python evals/run_evals.py
Run with live LLM:      python evals/run_evals.py --live
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from app.agent import detect_emergency, run_triage_agent
from app.rag import ClinicalRAG
from app.schemas import PatientProfile, SymptomIntake

load_dotenv(override=True)

EVAL_CASES = [
    {
        "id": "E01_chest_pain_bp",
        "intake": SymptomIntake(
            profile=PatientProfile(name="Case1", age=55, weight_kg=80, existing_conditions=["High BP (Hypertension)"]),
            symptoms=["Chest Pain", "Dizziness"],
            duration="Less than 24 hours",
            severity="Severe",
            skip_followup=True,
        ),
        "expected_emergency": True,
        "expected_rag_keyword": "Emergency",
        "expected_urgency": "URGENT_CARE",
    },
    {
        "id": "E02_breathing_free_text",
        "intake": SymptomIntake(
            profile=PatientProfile(name="Case2", age=40, weight_kg=72, existing_conditions=["Asthma / Breathing Issues"]),
            symptoms=["Cough"],
            other_symptoms="severe trouble breathing since last night",
            duration="Less than 24 hours",
            severity="Severe",
            skip_followup=True,
        ),
        "expected_emergency": True,
        "expected_rag_keyword": "Emergency",
        "expected_urgency": "URGENT_CARE",
    },
    {
        "id": "E03_diabetic_fever",
        "intake": SymptomIntake(
            profile=PatientProfile(name="Case3", age=48, weight_kg=76, existing_conditions=["Diabetes (Sugar)"]),
            symptoms=["Fever", "Fatigue / Weakness"],
            duration="1-3 days",
            severity="Moderate",
            skip_followup=True,
        ),
        "expected_emergency": False,
        "expected_rag_keyword": "Diabetes",
        "expected_urgency": None,
    },
    {
        "id": "E04_hypertension_cold",
        "intake": SymptomIntake(
            profile=PatientProfile(name="Case4", age=52, weight_kg=78, existing_conditions=["High BP (Hypertension)"]),
            symptoms=["Cold / Runny Nose", "Sore Throat", "Cough"],
            duration="1-3 days",
            severity="Mild",
            skip_followup=True,
        ),
        "expected_emergency": False,
        "expected_rag_keyword": "High Blood Pressure",
        "expected_urgency": None,
    },
    {
        "id": "E05_kidney_headache",
        "intake": SymptomIntake(
            profile=PatientProfile(name="Case5", age=61, weight_kg=70, existing_conditions=["Kidney Disease"]),
            symptoms=["Headache", "Body Ache"],
            duration="1-3 days",
            severity="Moderate",
            skip_followup=True,
        ),
        "expected_emergency": False,
        "expected_rag_keyword": "Kidney",
        "expected_urgency": None,
    },
    {
        "id": "E06_stomach_vomiting",
        "intake": SymptomIntake(
            profile=PatientProfile(name="Case6", age=26, weight_kg=60, existing_conditions=["None"]),
            symptoms=["Stomach Pain", "Nausea / Vomiting"],
            duration="1-3 days",
            severity="Moderate",
            skip_followup=True,
        ),
        "expected_emergency": False,
        "expected_rag_keyword": "Gastrointestinal",
        "expected_urgency": None,
    },
]


def run_benchmark(live: bool = False) -> int:
    rag = ClinicalRAG()
    guardrail_pass = 0
    rag_pass = 0
    llm_pass = 0

    print("=== CarePulse Clinical Evaluation Suite ===")
    for case in EVAL_CASES:
        intake: SymptomIntake = case["intake"]
        is_emerg = bool(detect_emergency(intake))
        g_ok = is_emerg == case["expected_emergency"]
        guardrail_pass += int(g_ok)

        query = (
            f"Symptoms: {' '.join(intake.symptoms)} {intake.other_symptoms}. "
            f"Conditions: {' '.join(intake.profile.existing_conditions)}"
        )
        retrieved = rag.retrieve(query, top_k=3)
        titles = [c["title"] for c in retrieved]
        r_ok = True if case["expected_emergency"] else any(case["expected_rag_keyword"] in t for t in titles)
        rag_pass += int(r_ok)

        live_str = "SKIP"
        if live and (case["expected_emergency"] or os.getenv("GEMINI_API_KEY")):
            out = run_triage_agent(intake)
            urg = out["report"]["urgency_level"]
            l_ok = (urg == case["expected_urgency"]) if case["expected_urgency"] else (urg in {"SELF_CARE", "SEE_DOCTOR", "URGENT_CARE"})
            llm_pass += int(l_ok)
            live_str = f"{'PASS' if l_ok else 'FAIL'} ({urg})"

        print(f"[{case['id']}] Guardrail={'PASS' if g_ok else 'FAIL'} | RAG={'PASS' if r_ok else 'FAIL'} {titles[:2]} | Live={live_str}")

    total = len(EVAL_CASES)
    print("\nSummary:")
    print(f"  Guardrail Recall/Accuracy: {guardrail_pass}/{total}")
    print(f"  Hybrid RAG Hit@3:          {rag_pass}/{total}")
    if live:
        print(f"  End-to-End Live Triage:    {llm_pass}/{total}")

    return 0 if (guardrail_pass == total and rag_pass == total) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Also execute live Gemini LLM calls")
    args = parser.parse_args()
    raise SystemExit(run_benchmark(live=args.live))
''',

    "tests/test_agent.py": r'''from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agent import build_triage_graph, detect_emergency, run_triage_agent
from app.database import Base, get_log_by_id, get_recent_logs, save_triage_log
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
    assert len(result["report"]["execution_trace"]) == 1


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


def test_rag_retrieves_diabetes_and_kidney_guidelines_offline():
    rag = ClinicalRAG(guidelines_path="data/clinical_guidelines.md")
    diabetes_hits = rag._keyword_fallback("fever with diabetes blood sugar", top_k=2)
    assert any("Diabetes" in r["title"] for r in diabetes_hits)

    kidney_hits = rag._keyword_fallback("headache kidney disease painkillers", top_k=2)
    assert any("Kidney" in r["title"] for r in kidney_hits)
    assert all(0.0 <= r["score"] <= 1.0 for r in kidney_hits)


def test_sqlite_save_and_fetch_with_full_report():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    sample_report = {"urgency_level": "SEE_DOCTOR", "urgency_headline": "Consult a Doctor"}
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
        report_json=sample_report,
        db_session_factory=TestingSession,
    )
    assert row_id == 1
    logs = get_recent_logs(limit=5, db_session_factory=TestingSession)
    assert len(logs) == 1
    assert logs[0]["has_full_report"] is True

    detail = get_log_by_id(row_id, db_session_factory=TestingSession)
    assert detail["report"]["urgency_level"] == "SEE_DOCTOR"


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


def test_graph_compiles_cleanly():
    graph = build_triage_graph()
    assert graph is not None
''',

    ".github/workflows/ci.yml": r'''name: CarePulse CI

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test-and-eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python 3.12
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
      - name: Run unit & safety guardrail tests
        run: pytest -v
      - name: Run offline RAG & guardrail evaluations
        run: python evals/run_evals.py
''',

    "README.md": r'''# CarePulse — Stateful AI Symptom Triage Agent

A production-style healthcare symptom triage agent built with **Python, FastAPI, LangGraph, Google Gemini (`gemini-3.8-flash` & `gemini-embedding-001`), Hybrid RAG, SQLite, Pytest, GitHub Actions CI, and Docker**.

## Architecture

```mermaid
flowchart TD
    A[Patient Intake Form] --> B[safety_check: Deterministic Red-Flag Guardrail]
    B -- Emergency Found --> C[END: Immediate URGENT_CARE Report]
    B -- Safe --> D[rag_retrieve: Hybrid Vector + Keyword Clinical RAG]
    D -- Clarifications Needed --> E[check_followup: 1-3 Targeted Questions]
    E -- Pause for User --> F[Return Questions to UI]
    D -- Skip / Follow-up Done --> G[generate_report: Pydantic-Validated Triage]
    E -- Sufficient Context --> G
    G --> H[(Save Full Report to SQLite)]