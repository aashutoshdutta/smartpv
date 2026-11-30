"""Pharmacovigilance & drug safety data ingestion from openFDA and ClinicalTrials.gov v2."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import (
    CLINICALTRIALS_URL,
    DEFAULT_GSK_DRUGS,
    KNOWLEDGE_MD_PATH,
    OPENFDA_API_KEY,
    OPENFDA_EVENT_URL,
    OPENFDA_LABEL_URL,
)
from app.db import (
    init_db,
    list_drugs,
    replace_drug_chunks,
    replace_drug_trials,
    upsert_drug,
)

_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any, max_len: int = 900) -> str:
    """Normalize list/string label fields into compact readable text."""
    if not value:
        return ""
    if isinstance(value, list):
        text = " ".join(str(v) for v in value if v)
    else:
        text = str(value)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def _fda_params(extra: dict[str, Any]) -> dict[str, Any]:
    params = dict(extra)
    if OPENFDA_API_KEY:
        params["api_key"] = OPENFDA_API_KEY
    return params


async def _fetch_openfda_label(
    client: httpx.AsyncClient, brand_name: str, generic_name: str
) -> dict[str, Any]:
    """Fetch FDA Structured Product Labeling (warnings, boxed warning, reactions)."""
    queries = [
        f'openfda.brand_name:"{brand_name}"',
    ]
    if generic_name:
        first_generic = generic_name.split(",")[0].split(" and ")[0].strip()
        if first_generic:
            queries.append(f'openfda.generic_name:"{first_generic}"')

    for q in queries:
        try:
            resp = await client.get(
                OPENFDA_LABEL_URL,
                params=_fda_params({"search": q, "limit": 1}),
                timeout=15.0,
            )
            if resp.status_code == 200:
                results = resp.json().get("results") or []
                if results:
                    return results[0]
        except httpx.HTTPError:
            continue
    return {}


async def _fetch_faers_count(client: httpx.AsyncClient, search_expr: str) -> int:
    try:
        resp = await client.get(
            OPENFDA_EVENT_URL,
            params=_fda_params({"search": search_expr, "limit": 1}),
            timeout=15.0,
        )
        if resp.status_code == 200:
            return int(resp.json().get("meta", {}).get("results", {}).get("total", 0))
    except (httpx.HTTPError, ValueError, TypeError):
        pass
    return 0


async def _fetch_faers_top_reactions(
    client: httpx.AsyncClient, drug_expr: str, limit: int = 12
) -> list[dict[str, Any]]:
    try:
        resp = await client.get(
            OPENFDA_EVENT_URL,
            params=_fda_params(
                {
                    "search": drug_expr,
                    "count": "patient.reaction.reactionmeddrapt.exact",
                }
            ),
            timeout=15.0,
        )
        if resp.status_code == 200:
            results = resp.json().get("results") or []
            return [
                {"term": r.get("term", "UNKNOWN"), "count": int(r.get("count", 0))}
                for r in results[:limit]
            ]
    except (httpx.HTTPError, ValueError, TypeError):
        pass
    return []


async def _fetch_openfda_faers(
    client: httpx.AsyncClient, brand_name: str, generic_name: str
) -> dict[str, Any]:
    """Fetch FAERS adverse event totals, seriousness breakdown, and top reactions."""
    base_name = brand_name.split()[0] if " " in brand_name else brand_name
    drug_expr = f'patient.drug.medicinalproduct:"{brand_name}"'
    total = await _fetch_faers_count(client, drug_expr)

    if total == 0 and base_name != brand_name:
        alt_expr = f'patient.drug.medicinalproduct:"{base_name}"'
        alt_total = await _fetch_faers_count(client, alt_expr)
        if alt_total > 0:
            drug_expr = alt_expr
            total = alt_total

    if total == 0 and generic_name:
        gen_token = generic_name.split(",")[0].split(" and ")[0].strip()
        if gen_token:
            gen_expr = f'patient.drug.medicinalproduct:"{gen_token}"'
            gen_total = await _fetch_faers_count(client, gen_expr)
            if gen_total > 0:
                drug_expr = gen_expr
                total = gen_total

    if total == 0:
        return {
            "total": 0,
            "serious": 0,
            "death": 0,
            "hospitalization": 0,
            "top_reactions": [],
        }

    serious, death, hosp, top_reactions = await asyncio.gather(
        _fetch_faers_count(client, f"{drug_expr} AND serious:1"),
        _fetch_faers_count(client, f"{drug_expr} AND seriousnessdeath:1"),
        _fetch_faers_count(client, f"{drug_expr} AND seriousnesshospitalization:1"),
        _fetch_faers_top_reactions(client, drug_expr),
    )

    return {
        "total": total,
        "serious": serious,
        "death": death,
        "hospitalization": hosp,
        "top_reactions": top_reactions,
    }


def _parse_clinical_trial(study: dict[str, Any]) -> dict[str, Any]:
    proto = study.get("protocolSection", {})
    ident = proto.get("identificationModule", {})
    status_mod = proto.get("statusModule", {})
    design = proto.get("designModule", {})
    sponsor_mod = proto.get("sponsorCollaboratorsModule", {})
    cond_mod = proto.get("conditionsModule", {})
    ae_mod = study.get("resultsSection", {}).get("adverseEventsModule", {})

    nct_id = ident.get("nctId", "UNKNOWN")
    phases = design.get("phases") or []
    phase_str = ", ".join(phases) if phases else "N/A"
    sponsor = sponsor_mod.get("leadSponsor", {}).get("name", "GlaxoSmithKline")

    deaths_affected = 0
    for grp in ae_mod.get("eventGroups") or []:
        deaths_affected += int(grp.get("deathsNumAffected") or 0)

    serious_events = ae_mod.get("seriousEvents") or []
    other_events = ae_mod.get("otherEvents") or []

    parsed_aes: list[dict[str, Any]] = []
    for kind, events in (("Serious", serious_events[:8]), ("Other", other_events[:6])):
        for ev in events:
            total_affected = sum(int(st.get("numAffected") or 0) for st in (ev.get("stats") or []))
            parsed_aes.append(
                {
                    "severity": kind,
                    "term": ev.get("term", ""),
                    "organ_system": ev.get("organSystem", ""),
                    "affected": total_affected,
                }
            )

    return {
        "nct_id": nct_id,
        "title": ident.get("briefTitle", "Untitled Study"),
        "phase": phase_str,
        "status": status_mod.get("overallStatus", "UNKNOWN"),
        "sponsor": sponsor,
        "conditions": (cond_mod.get("conditions") or [])[:4],
        "serious_events_count": len(serious_events),
        "other_events_count": len(other_events),
        "deaths_affected": deaths_affected,
        "adverse_events": parsed_aes,
        "url": f"https://clinicaltrials.gov/study/{nct_id}",
        "last_updated": status_mod.get("lastUpdatePostDateStruct", {}).get("date", ""),
    }


async def _fetch_clinical_trials(
    client: httpx.AsyncClient, brand_name: str, generic_name: str
) -> list[dict[str, Any]]:
    """Fetch GSK-sponsored studies for the drug from ClinicalTrials.gov API v2."""
    terms = [brand_name]
    if generic_name:
        first_gen = generic_name.split(",")[0].split(" and ")[0].strip()
        if first_gen and first_gen.lower() != brand_name.lower():
            terms.append(first_gen)

    for term in terms:
        try:
            resp = await client.get(
                CLINICALTRIALS_URL,
                params={
                    "query.spons": "GlaxoSmithKline",
                    "query.intr": term,
                    "pageSize": 8,
                    "format": "json",
                },
                timeout=20.0,
            )
            if resp.status_code == 200:
                studies = resp.json().get("studies") or []
                if len(studies) >= 3:
                    return [_parse_clinical_trial(s) for s in studies]
                if studies:
                    # Also check ViiV Healthcare (GSK HIV subsidiary) if few GSK trials found
                    viiv_resp = await client.get(
                        CLINICALTRIALS_URL,
                        params={
                            "query.spons": "ViiV Healthcare",
                            "query.intr": term,
                            "pageSize": 8,
                            "format": "json",
                        },
                        timeout=20.0,
                    )
                    if viiv_resp.status_code == 200:
                        seen_ids = {s.get("protocolSection", {}).get("identificationModule", {}).get("nctId") for s in studies}
                        for vs in viiv_resp.json().get("studies") or []:
                            vid = vs.get("protocolSection", {}).get("identificationModule", {}).get("nctId")
                            if vid not in seen_ids:
                                studies.append(vs)
                                seen_ids.add(vid)
                    return [_parse_clinical_trial(s) for s in studies[:8]]
        except httpx.HTTPError:
            continue

    # Broader fallback without sponsor lock in case ViiV Healthcare is lead sponsor
    try:
        resp = await client.get(
            CLINICALTRIALS_URL,
            params={
                "query.term": f'"{brand_name}" AND (GlaxoSmithKline OR GSK OR ViiV)',
                "pageSize": 6,
                "format": "json",
            },
            timeout=20.0,
        )
        if resp.status_code == 200:
            studies = resp.json().get("studies") or []
            return [_parse_clinical_trial(s) for s in studies]
    except httpx.HTTPError:
        pass
    return []


def _compute_signal_level(
    boxed_warning: str,
    faers_total: int,
    faers_serious: int,
    faers_deaths: int,
    trials: list[dict[str, Any]],
) -> str:
    if boxed_warning:
        return "Boxed Warning"
    serious_ratio = (faers_serious / faers_total) if faers_total > 0 else 0.0
    trial_deaths = sum(t.get("deaths_affected", 0) for t in trials)
    if serious_ratio >= 0.5 or faers_deaths >= 500 or trial_deaths > 0:
        return "Elevated"
    if serious_ratio >= 0.2 or any(t.get("serious_events_count", 0) > 0 for t in trials):
        return "Moderate"
    return "Low"


def _build_chunks(drug: dict[str, Any], trials: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Create compact, token-efficient RAG chunks for local vector search."""
    brand = drug["brand_name"]
    chunks: list[dict[str, str]] = []

    top_rx_str = ", ".join(
        f"{r['term']} ({r['count']})" for r in drug.get("top_reactions", [])[:10]
    ) or "None reported"
    chunks.append(
        {
            "source_type": "faers",
            "title": f"{brand} ({drug['generic_name']}) — FAERS Post-Market Safety Summary",
            "content": (
                f"Drug: {brand} ({drug['generic_name']}) | Area: {drug['therapeutic_area']} | "
                f"Signal: {drug['safety_signal_level']}. "
                f"openFDA FAERS reports: {drug['faers_total_reports']} total, "
                f"{drug['faers_serious_reports']} serious, "
                f"{drug['faers_hospitalization_reports']} hospitalizations, "
                f"{drug['faers_death_reports']} deaths. "
                f"Top reported MedDRA reactions: {top_rx_str}."
            ),
        }
    )

    if drug["boxed_warning"] or drug["warnings_summary"] or drug["contraindications"]:
        chunks.append(
            {
                "source_type": "fda_label",
                "title": f"{brand} — FDA Label Warnings & Contraindications",
                "content": (
                    f"Boxed Warning: {drug['boxed_warning'] or 'None'}. "
                    f"Warnings & Precautions: {drug['warnings_summary'] or 'N/A'}. "
                    f"Contraindications: {drug['contraindications'] or 'N/A'}."
                ),
            }
        )

    if drug["adverse_reactions_label"]:
        chunks.append(
            {
                "source_type": "fda_label",
                "title": f"{brand} — FDA Label Adverse Reactions",
                "content": drug["adverse_reactions_label"],
            }
        )

    for tr in trials[:5]:
        sae_terms = ", ".join(
            f"{ae['term']} ({ae['affected']})"
            for ae in tr.get("adverse_events", [])
            if ae["severity"] == "Serious" and ae["term"]
        )[:300]
        chunks.append(
            {
                "source_type": "clinical_trial",
                "title": f"{brand} — Trial {tr['nct_id']} ({tr['status']})",
                "content": (
                    f"NCT: {tr['nct_id']} | Phase: {tr['phase']} | Status: {tr['status']} | "
                    f"Title: {tr['title'][:160]}. "
                    f"Reported serious event types: {tr['serious_events_count']}, "
                    f"other event types: {tr['other_events_count']}, "
                    f"deaths affected: {tr['deaths_affected']}. "
                    f"Key SAEs: {sae_terms or 'No posted SAE table'}."
                ),
            }
        )

    return chunks


def update_knowledge_markdown() -> None:
    """Refresh the auto-synced snapshot inside KNOWLEDGE.md to avoid token burn."""
    if not KNOWLEDGE_MD_PATH.exists():
        return
    drugs = list_drugs()
    start_marker = "<!-- AUTO-SYNCED GSK SAFETY SNAPSHOT START -->"
    end_marker = "<!-- AUTO-SYNCED GSK SAFETY SNAPSHOT END -->"

    lines = [
        start_marker,
        "## 5. Current Synced GSK Drug Snapshot",
        "",
        f"_Last refreshed: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Tracked drugs: {len(drugs)}_",
        "",
        "| Drug (Brand) | Generic | Area | Signal | FAERS Total | Serious | Deaths | Trials | Top Reported Reactions |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for d in drugs:
        top_rx = ", ".join(r["term"] for r in d.get("top_reactions", [])[:3]) or "-"
        lines.append(
            f"| {d['brand_name']} | {d['generic_name'][:28]} | {d['therapeutic_area']} | "
            f"{d['safety_signal_level']} | {d['faers_total_reports']:,} | "
            f"{d['faers_serious_reports']:,} | {d['faers_death_reports']:,} | "
            f"{d['total_trials_count']} | {top_rx} |"
        )
    lines.append(end_marker)
    new_block = "\n".join(lines)

    text = KNOWLEDGE_MD_PATH.read_text(encoding="utf-8")
    if start_marker in text and end_marker in text:
        before = text.split(start_marker, 1)[0]
        after = text.split(end_marker, 1)[1]
        KNOWLEDGE_MD_PATH.write_text(before + new_block + after, encoding="utf-8")
    else:
        KNOWLEDGE_MD_PATH.write_text(text.rstrip() + "\n\n" + new_block + "\n", encoding="utf-8")


async def sync_single_drug(
    client: httpx.AsyncClient,
    brand_name: str,
    generic_name: str = "",
    therapeutic_area: str = "General",
) -> dict[str, Any]:
    """Fetch openFDA + ClinicalTrials.gov v2 safety data for one GSK drug and persist."""
    brand_clean = brand_name.strip().upper()

    label, faers, trials = await asyncio.gather(
        _fetch_openfda_label(client, brand_clean, generic_name),
        _fetch_openfda_faers(client, brand_clean, generic_name),
        _fetch_clinical_trials(client, brand_clean, generic_name),
    )

    openfda_meta = label.get("openfda", {})
    resolved_generic = generic_name or ", ".join(openfda_meta.get("generic_name") or [])
    manufacturer = ", ".join(openfda_meta.get("manufacturer_name") or []) or "GlaxoSmithKline"
    app_no = ", ".join(openfda_meta.get("application_number") or [])

    boxed_warning = _clean_text(label.get("boxed_warning"), max_len=700)
    warnings_summary = _clean_text(
        label.get("warnings_and_cautions") or label.get("warnings"), max_len=800
    )
    contraindications = _clean_text(label.get("contraindications"), max_len=500)
    adverse_label = _clean_text(label.get("adverse_reactions"), max_len=900)

    active_statuses = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION", "NOT_YET_RECRUITING"}
    terminated_statuses = {"TERMINATED", "SUSPENDED", "WITHDRAWN"}
    active_count = sum(1 for t in trials if t["status"] in active_statuses)
    terminated_count = sum(1 for t in trials if t["status"] in terminated_statuses)

    signal = _compute_signal_level(
        boxed_warning,
        faers["total"],
        faers["serious"],
        faers["death"],
        trials,
    )

    mode = "live" if (label or faers["total"] > 0 or trials) else "unavailable"
    record = {
        "brand_name": brand_clean,
        "generic_name": resolved_generic,
        "therapeutic_area": therapeutic_area,
        "manufacturer": manufacturer[:120],
        "fda_application_no": app_no[:80],
        "boxed_warning": boxed_warning,
        "warnings_summary": warnings_summary,
        "contraindications": contraindications,
        "adverse_reactions_label": adverse_label,
        "faers_total_reports": faers["total"],
        "faers_serious_reports": faers["serious"],
        "faers_death_reports": faers["death"],
        "faers_hospitalization_reports": faers["hospitalization"],
        "top_reactions": faers["top_reactions"],
        "active_trials_count": active_count,
        "terminated_trials_count": terminated_count,
        "total_trials_count": len(trials),
        "safety_signal_level": signal,
        "data_source_mode": mode,
    }

    drug_id = upsert_drug(record)
    replace_drug_trials(drug_id, trials)
    replace_drug_chunks(drug_id, brand_clean, _build_chunks(record, trials))
    return {"id": drug_id, **record, "trials_ingested": len(trials)}


async def sync_portfolio(
    drugs: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Sync the curated GSK portfolio (bounded concurrency to respect openFDA rate limits)."""
    init_db()
    targets = drugs or DEFAULT_GSK_DRUGS
    sem = asyncio.Semaphore(3)
    results: list[dict[str, Any]] = []

    async with httpx.AsyncClient(headers={"User-Agent": "GSK-Safety-Monitor/1.0"}) as client:
        async def _worker(item: dict[str, str]) -> dict[str, Any]:
            async with sem:
                return await sync_single_drug(
                    client,
                    brand_name=item["brand_name"],
                    generic_name=item.get("generic_name", ""),
                    therapeutic_area=item.get("therapeutic_area", "General"),
                )

        results = await asyncio.gather(*(_worker(item) for item in targets))

    update_knowledge_markdown()
    return list(results)


if __name__ == "__main__":
    synced = asyncio.run(sync_portfolio())
    print(f"Synced {len(synced)} GSK drugs into SQLite & updated KNOWLEDGE.md.")
    for item in synced:
        print(
            f" - {item['brand_name']}: FAERS={item['faers_total_reports']}, "
            f"Trials={item['total_trials_count']}, Signal={item['safety_signal_level']}"
        )
