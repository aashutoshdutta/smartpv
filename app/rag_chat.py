"""Token-efficient pharmacovigilance RAG chatbot powered by Google Gemini."""

from __future__ import annotations

from typing import Any

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.db import get_drug_detail, list_drugs, search_knowledge_chunks

SYSTEM_PROMPT = (
    "You are a concise, evidence-grounded Pharmacovigilance & Drug Safety AI Assistant "
    "for GSK (GlaxoSmithKline) products. Answer strictly using the provided regulatory context "
    "(openFDA Drug Labels, openFDA FAERS adverse event statistics, and ClinicalTrials.gov v2 studies). "
    "Rules:\n"
    "1. Cite exact source tags like [FDA Label], [openFDA FAERS], or [ClinicalTrials.gov NCT...].\n"
    "2. Never invent numbers, trial IDs, or warnings not in the context.\n"
    "3. When quoting FAERS counts, note briefly that FAERS reflects reported events and does not establish causality.\n"
    "4. Keep responses structured, clinical, and concise."
)


def _format_drug_snapshot(drug: dict[str, Any]) -> str:
    top_rx = ", ".join(f"{r['term']} ({r['count']})" for r in drug.get("top_reactions", [])[:8])
    return (
        f"[Structured Record] {drug['brand_name']} ({drug['generic_name']}) | "
        f"Area: {drug['therapeutic_area']} | Signal: {drug['safety_signal_level']} | "
        f"FAERS Total: {drug['faers_total_reports']:,}, Serious: {drug['faers_serious_reports']:,} "
        f"({drug['serious_pct']}%), Hospitalizations: {drug['faers_hospitalization_reports']:,}, "
        f"Deaths: {drug['faers_death_reports']:,} | "
        f"Trials: {drug['total_trials_count']} ({drug['active_trials_count']} active, "
        f"{drug['terminated_trials_count']} terminated/withdrawn) | "
        f"Top Reactions: {top_rx or 'N/A'}"
    )


def _detect_drug_id_from_query(message: str) -> int | None:
    msg_lower = message.lower()
    for drug in list_drugs():
        brand = drug["brand_name"].lower()
        first_word = brand.split()[0]
        if brand in msg_lower or (len(first_word) >= 5 and first_word in msg_lower):
            return int(drug["id"])
    return None


def _build_context(message: str, drug_id: int | None) -> tuple[str, list[dict[str, Any]]]:
    resolved_id = drug_id or _detect_drug_id_from_query(message)
    chunks = search_knowledge_chunks(message, drug_id=resolved_id, top_k=5)
    # If scoped search returned few chunks, supplement with global search
    if resolved_id is not None and len(chunks) < 3:
        extra = search_knowledge_chunks(message, drug_id=None, top_k=3)
        seen = {c["id"] for c in chunks}
        chunks.extend(c for c in extra if c["id"] not in seen)

    blocks: list[str] = []
    if resolved_id is not None:
        detail = get_drug_detail(resolved_id)
        if detail:
            blocks.append(_format_drug_snapshot(detail))

    for ch in chunks[:5]:
        blocks.append(f"[{ch['source_type']} | {ch['title']}]\n{ch['content'][:650]}")

    return "\n\n".join(blocks), chunks[:5]


def generate_safety_answer(
    message: str,
    drug_id: int | None = None,
    history: list[dict[str, str]] | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Generate a grounded pharmacovigilance answer using Gemini or local RAG fallback."""
    context_text, sources = _build_context(message, drug_id)
    if not context_text:
        return {
            "answer": (
                "No GSK drug safety records are loaded yet. Click **Sync Live Data** in the sidebar "
                "to ingest openFDA and ClinicalTrials.gov v2 safety data first."
            ),
            "model_used": "local-empty",
            "sources": [],
            "used_gemini": False,
        }

    api_key = (api_key_override or GEMINI_API_KEY or "").strip()
    model_name = (model_override or GEMINI_MODEL or "gemini-2.5-flash").strip()

    if not api_key:
        summary_lines = [
            "**Gemini API key not configured** — showing direct local RAG matches from SQLite "
            "(add `GEMINI_API_KEY` in `.env` or the sidebar to enable conversational Gemini synthesis):\n"
        ]
        for s in sources:
            summary_lines.append(f"- **{s['title']}** (`{s['source_type']}`): {s['content'][:320]}")
        return {
            "answer": "\n".join(summary_lines),
            "model_used": "local-rag-fallback",
            "sources": sources,
            "used_gemini": False,
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        recent_history = (history or [])[-4:]
        history_lines = []
        for turn in recent_history:
            role = "User" if turn.get("role") == "user" else "Assistant"
            history_lines.append(f"{role}: {turn.get('content', '')[:300]}")
        history_block = "\n".join(history_lines)

        user_prompt = (
            f"### Regulatory Safety Context\n{context_text}\n\n"
            + (f"### Recent Conversation\n{history_block}\n\n" if history_block else "")
            + f"### User Question\n{message}"
        )

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=700,
            ),
        )
        answer_text = (response.text or "").strip() or "No response generated by Gemini."
        return {
            "answer": answer_text,
            "model_used": model_name,
            "sources": sources,
            "used_gemini": True,
        }
    except Exception as exc:
        return {
            "answer": (
                f"Gemini API call failed (`{exc}`). Showing retrieved local safety context instead:\n\n"
                + "\n\n".join(f"**{s['title']}**: {s['content']}" for s in sources[:3])
            ),
            "model_used": f"fallback-after-error ({model_name})",
            "sources": sources,
            "used_gemini": False,
        }
