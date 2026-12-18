import asyncio
import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from groq import AsyncGroq, RateLimitError
from pydantic import BaseModel, Field

from hindsight_adapter import HindsightAdapter

load_dotenv()

BASE_DIR = Path(__file__).parent
SEED_PATH = BASE_DIR / "seed_signals.json"
INDEX_HTML = BASE_DIR / "static" / "index.html"

PRIMARY_MODEL = os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")

_groq_client: AsyncGroq | None = None
hindsight = HindsightAdapter()


def get_groq_client() -> AsyncGroq:
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key in {"your_groq_api_key_here", "gsk_your_actual_groq_key"}:
            raise HTTPException(
                status_code=500,
                detail="GROQ_API_KEY is missing or still set to a placeholder in .env.",
            )
        _groq_client = AsyncGroq(api_key=api_key)
    return _groq_client


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await hindsight.startup()
    yield
    await hindsight.shutdown()


app = FastAPI(title="SignalArc", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SignalIn(BaseModel):
    competitor: str = "VeloScale"
    category: str = Field(..., examples=["hiring", "pricing", "product", "security", "messaging"])
    source: str = "Manual Entry"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).date().isoformat())
    summary: str


class AnalyzeRequest(BaseModel):
    competitor: str = "VeloScale"
    question: str = "What is VeloScale's likely Q1 2027 strategic move, and how should we counter?"
    latest_signal: str | None = None


class FeedbackIn(BaseModel):
    competitor: str = "VeloScale"
    verdict: str = Field(..., examples=["validated", "corrected", "rejected"])
    correction_note: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).date().isoformat())


BRIEF_SYSTEM = """You are SignalArc, a B2B competitive intelligence strategist.
Return ONLY valid JSON matching:
{
  "headline": "concise 6-10 word strategic headline",
  "threat_level": "low | medium | high | critical",
  "confidence": 0.0,
  "predicted_move": "2-3 crisp sentences forecasting the competitor move",
  "evidence_citations": ["YYYY-MM-DD - exact clue or analyst correction"],
  "counter_moves": ["specific action 1", "specific action 2", "specific action 3"]
}
If you have no historical evidence, keep confidence under 0.35 and avoid inventing facts.
Strictly obey any [ANALYST CORRECTED] guidance over older assumptions."""


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)
    try:
        parsed = json.loads(cleaned)
        parsed.setdefault("evidence_citations", [])
        parsed.setdefault("counter_moves", [])
        parsed.setdefault("confidence", 0.5)
        parsed.setdefault("threat_level", "medium")
        return parsed
    except json.JSONDecodeError:
        return {
            "headline": "Unstructured model output",
            "threat_level": "medium",
            "confidence": 0.4,
            "predicted_move": cleaned[:500] or "No text returned.",
            "evidence_citations": [],
            "counter_moves": ["Retry analysis or inspect model output."],
        }


async def call_groq_json(
    system_prompt: str,
    user_prompt: str,
    preferred_model: str,
    backup_model: str,
) -> tuple[dict[str, Any], str]:
    """Call Groq GPT-OSS models (or return mock data when MOCK_LLM=true in .env)."""
    if os.getenv("MOCK_LLM", "false").lower() == "true":
        if "NO prior history" in user_prompt:
            return {
                "headline": "Routine enterprise hiring signal detected",
                "threat_level": "low",
                "confidence": 0.25,
                "predicted_move": (
                    "VeloScale appears to be hiring solution engineers, suggesting general team growth. "
                    "Without historical context, strategic intent is unclear."
                ),
                "evidence_citations": [],
                "counter_moves": [
                    "Monitor careers page next month",
                    "Keep current messaging unchanged",
                ],
            }, "mock-stateless"

        has_correction = "ANALYST CORRECTED" in user_prompt
        return {
            "headline": (
                "Q1 2027 RBI fintech & UK bank enterprise push"
                if has_correction
                else "Imminent Q1 2027 regulated enterprise push"
            ),
            "threat_level": "critical",
            "confidence": 0.91 if has_correction else 0.84,
            "predicted_move": (
                "Field correction prioritized: ignore healthcare/HIPAA. VeloScale is targeting "
                "RBI-regulated Indian fintechs and UK digital banks with waived onboarding fees and Private VPC."
                if has_correction
                else "Across 6 months of pricing hikes, RBAC audit logs, SOC 2/data residency posts, "
                "and a $180K fintech win, VeloScale is moving upmarket into regulated enterprise accounts."
            ),
            "evidence_citations": [
                "2026-06-15 - Pro raised $49 to $79/seat",
                "2026-09-04 - SOC 2 & EU/India data residency",
                "2026-10-14 - $180K fintech win with $45K waived onboarding",
                *(
                    ["2026-12-18 - [ANALYST CORRECTED] RBI fintechs & UK banks first"]
                    if has_correction
                    else []
                ),
            ],
            "counter_moves": [
                "Offer zero-fee migration guarantee to threatened fintech prospects",
                "Highlight RBI/UK banking compliance parity in Q1 battlecards",
                "Alert sales leadership on deals above $50K ACV",
            ],
        }, "mock-hindsight"

    groq_client = get_groq_client()
    last_err: Exception | None = None
    hit_rate_limit = False

    for model in dict.fromkeys([preferred_model, backup_model]):
        for attempt_params in (
            {
                "reasoning_effort": "low",
                "include_reasoning": False,
                "response_format": {"type": "json_object"},
                "max_completion_tokens": 1024,
            },
            {
                "reasoning_effort": "low",
                "include_reasoning": False,
                "max_completion_tokens": 1024,
            },
        ):
            try:
                resp = await groq_client.chat.completions.create(
                    model=model,
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    **attempt_params,
                )
                content = resp.choices[0].message.content or "{}"
                return _extract_json(content), model
            except RateLimitError as exc:
                hit_rate_limit = True
                last_err = exc
                break
            except Exception as exc:
                last_err = exc
                continue

    status_code = 429 if hit_rate_limit else 502
    detail = (
        "Groq free-tier rate limit reached (10 RPM / 100 RPD / 8K TPM per model). Wait 60s and retry."
        if hit_rate_limit
        else f"Groq call failed on both models. Last error: {last_err}"
    )
    raise HTTPException(status_code=status_code, detail=detail)


@app.get("/")
async def serve_dashboard():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="static/index.html missing.")
    return FileResponse(INDEX_HTML)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "hindsight_mode": hindsight.mode,
        "hindsight_bank": hindsight.bank_id,
        "primary_model": PRIMARY_MODEL,
        "fallback_model": FALLBACK_MODEL,
        "mock_llm": os.getenv("MOCK_LLM", "false").lower() == "true",
    }


@app.get("/api/demo-presets")
async def demo_presets() -> dict[str, Any]:
    if not SEED_PATH.exists():
        return {}
    return json.loads(SEED_PATH.read_text(encoding="utf-8"))


@app.post("/api/seed")
async def seed_timeline() -> dict[str, Any]:
    if not SEED_PATH.exists():
        raise HTTPException(status_code=404, detail="seed_signals.json not found.")
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    seeded = 0
    for sig in data.get("timeline_signals", []):
        content = f"[{sig['competitor']} | {sig['category']} | {sig['source']}] {sig['summary']}"
        await hindsight.retain(
            content=content,
            timestamp=sig["timestamp"],
            context="competitor_signal",
            document_id=sig["id"],
            metadata={
                "competitor": sig["competitor"],
                "category": sig["category"],
                "source": sig["source"],
            },
        )
        seeded += 1
    return {"seeded_count": seeded, "mode": hindsight.mode}


@app.post("/api/signals")
async def ingest_signal(signal: SignalIn) -> dict[str, Any]:
    content = f"[{signal.competitor} | {signal.category} | {signal.source}] {signal.summary}"
    stored = await hindsight.retain(
        content=content,
        timestamp=signal.timestamp,
        context="competitor_signal",
        metadata={
            "competitor": signal.competitor,
            "category": signal.category,
            "source": signal.source,
        },
    )
    return {"status": "ingested", "stored": stored}


@app.post("/api/feedback")
async def submit_feedback(fb: FeedbackIn) -> dict[str, Any]:
    content = f"[ANALYST {fb.verdict.upper()} | {fb.competitor}] {fb.correction_note}"
    stored = await hindsight.retain(
        content=content,
        timestamp=fb.timestamp,
        context="analyst_correction",
        metadata={"competitor": fb.competitor, "verdict": fb.verdict},
    )
    return {"status": "feedback_retained", "stored": stored}


@app.get("/api/timeline")
async def get_timeline() -> dict[str, Any]:
    items = await hindsight.list_memories(limit=50)
    return {"mode": hindsight.mode, "count": len(items), "items": items}


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    latest = req.latest_signal or "No new signal supplied."
    query = f"{req.competitor} {req.question} {latest}"

    recalled, reflected = await asyncio.gather(
        hindsight.recall(query, limit=10),
        hindsight.reflect(
            f"Analyze {req.competitor}'s 6-month trajectory and answer: {req.question}. "
            f"Latest clue: {latest}. Prioritize any analyst corrections over older clues."
        ),
    )

    memory_block = "\n".join(
        f"- ({m.get('context', 'signal')}) {m.get('text', '')}" for m in recalled
    ) or "No memories recalled."

    stateless_prompt = (
        f"Competitor: {req.competitor}\n"
        f"Latest single clue: {latest}\n"
        f"Question: {req.question}\n"
        "You have NO prior history beyond that single clue."
    )
    hindsight_prompt = (
        f"Competitor: {req.competitor}\n"
        f"Latest clue: {latest}\n"
        f"Question: {req.question}\n\n"
        f"RECALLED MEMORIES:\n{memory_block}\n\n"
        f"REFLECT SYNTHESIS:\n{reflected[:2000]}\n\n"
        "Cite exact YYYY-MM-DD dates and respect analyst corrections."
    )

    (stateless_out, stateless_model), (memory_out, memory_model) = await asyncio.gather(
        call_groq_json(BRIEF_SYSTEM, stateless_prompt, FALLBACK_MODEL, PRIMARY_MODEL),
        call_groq_json(BRIEF_SYSTEM, hindsight_prompt, PRIMARY_MODEL, FALLBACK_MODEL),
    )

    return {
        "hindsight_mode": hindsight.mode,
        "question": req.question,
        "latest_signal": latest,
        "stateless": {"model": stateless_model, "brief": stateless_out},
        "with_hindsight": {
            "model": memory_model,
            "brief": memory_out,
            "recalled_count": len(recalled),
            "recalled_memories": recalled,
            "reflect_summary": reflected,
        },
    }
