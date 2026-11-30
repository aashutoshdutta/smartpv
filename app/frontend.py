"""Streamlit frontend for GSK Pharmacovigilance & Drug Safety AI Monitor."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="GSK Pharmacovigilance & Safety AI",
    page_icon="🛡️",
    layout="wide",
)


def _api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def _api_post(path: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> Any:
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{API_URL}{path}", json=payload or {})
        resp.raise_for_status()
        return resp.json()


SIGNAL_ICON = {
    "Boxed Warning": "🔴 Boxed Warning",
    "Elevated": "🟠 Elevated",
    "Moderate": "🟡 Moderate",
    "Low": "🟢 Low",
}

st.title("🛡️ GSK Pharmacovigilance & Drug Safety Monitor")
st.caption(
    "Lightweight safety dashboard powered by **openFDA (FAERS + Drug Labels)**, "
    "**ClinicalTrials.gov API v2**, **SQLite local vector search**, and **Google Gemini**."
)

# Check backend health
try:
    health = _api_get("/health")
except httpx.HTTPError as exc:
    st.error(
        f"FastAPI backend is unreachable at `{API_URL}` ({exc}).\n\n"
        "Start it with:\n```powershell\nuvicorn app.backend:app --port 8000\n```"
    )
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Controls & Sync")
    st.success(
        f"Backend OK · {health['drugs_count']} drugs cached"
    )

    if st.button("🔄 Sync All GSK Portfolio (Live APIs)", use_container_width=True, type="primary"):
        with st.spinner("Fetching openFDA labels, FAERS counts, and ClinicalTrials.gov v2..."):
            res = _api_post("/sync")
            st.success(f"Synced {res.get('count', 0)} drugs & updated KNOWLEDGE.md")
            st.rerun()

    with st.expander("➕ Sync Specific GSK Drug"):
        custom_brand = st.text_input("Brand Name", placeholder="e.g., FLONASE or REQUIP")
        custom_generic = st.text_input("Generic Name (optional)", placeholder="e.g., fluticasone")
        custom_area = st.selectbox(
            "Therapeutic Area",
            ["General", "Vaccines", "Respiratory & Immunology", "Oncology", "HIV (ViiV / GSK)"],
        )
        if st.button("Sync Drug", use_container_width=True) and custom_brand.strip():
            with st.spinner(f"Syncing {custom_brand.strip().upper()}..."):
                _api_post(
                    "/sync",
                    {
                        "brand_name": custom_brand.strip(),
                        "generic_name": custom_generic.strip(),
                        "therapeutic_area": custom_area,
                    },
                )
                st.success(f"Synced {custom_brand.strip().upper()}")
                st.rerun()

    st.divider()
    st.header("🔎 Filters")
    area_filter = st.selectbox(
        "Therapeutic Area",
        ["All", "Vaccines", "Respiratory & Immunology", "Oncology", "HIV (ViiV / GSK)", "General", "Custom Lookup"],
    )
    signal_filter = st.selectbox(
        "Safety Signal Level",
        ["All", "Boxed Warning", "Elevated", "Moderate", "Low"],
    )
    search_query = st.text_input("Search Drug / Warning", placeholder="e.g., SHINGRIX, anaphylaxis")

    st.divider()
    st.header("🤖 Gemini Settings")
    env_ok = health.get("gemini_configured", False)
    if env_ok:
        st.caption("✅ `GEMINI_API_KEY` loaded from `.env`")
    else:
        st.caption("⚠️ No `GEMINI_API_KEY` in `.env` — enter below or use local RAG fallback")

    session_api_key = st.text_input(
        "Gemini API Key (session override)",
        type="password",
        placeholder="AIza...",
    )
    model_choice = st.selectbox(
        "Gemini Model",
        [
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
            "Custom...",
        ],
        index=0,
    )
    if model_choice == "Custom...":
        selected_model = st.text_input("Custom Model ID", value="gemini-3.8-flash").strip() or "gemini-3.8-flash"
    else:
        selected_model = model_choice

# Fetch filtered drugs
drugs = _api_get(
    "/drugs",
    params={
        "therapeutic_area": area_filter,
        "safety_signal": signal_filter,
        "q": search_query or None,
    },
)

tab_overview, tab_detail, tab_chat, tab_knowledge = st.tabs(
    ["📊 Portfolio Overview", "🔬 Drug Safety Deep Dive", "💬 AI Safety Chatbot", "📘 Local Knowledge (.md)"]
)

with tab_overview:
    if not drugs:
        st.info(
            "No drugs match the current filter (or database is empty). "
            "Click **Sync All GSK Portfolio** in the sidebar to load live pharmacovigilance data."
        )
    else:
        total_faers = sum(d["faers_total_reports"] for d in drugs)
        total_serious = sum(d["faers_serious_reports"] for d in drugs)
        high_signal_cnt = sum(
            1 for d in drugs if d["safety_signal_level"] in ("Boxed Warning", "Elevated")
        )
        total_trials = sum(d["total_trials_count"] for d in drugs)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tracked GSK Drugs", len(drugs))
        k2.metric("Total FAERS Reports", f"{total_faers:,}")
        k3.metric("Boxed / Elevated Signals", high_signal_cnt)
        k4.metric("GSK Clinical Trials", total_trials)

        st.subheader("Post-Market FAERS Reports by GSK Product")
        chart_df = pd.DataFrame(
            [
                {
                    "Drug": d["brand_name"],
                    "Serious Reports": d["faers_serious_reports"],
                    "Non-Serious Reports": max(
                        0, d["faers_total_reports"] - d["faers_serious_reports"]
                    ),
                }
                for d in drugs
            ]
        ).set_index("Drug")
        st.bar_chart(chart_df)

        st.subheader("GSK Drug Safety Parameter Matrix")
        table_df = pd.DataFrame(
            [
                {
                    "Brand": d["brand_name"],
                    "Generic": d["generic_name"],
                    "Therapeutic Area": d["therapeutic_area"],
                    "Safety Signal": SIGNAL_ICON.get(d["safety_signal_level"], d["safety_signal_level"]),
                    "FAERS Total": d["faers_total_reports"],
                    "Serious (%)": f"{d['faers_serious_reports']:,} ({d['serious_pct']}%)",
                    "Deaths": d["faers_death_reports"],
                    "Hospitalizations": d["faers_hospitalization_reports"],
                    "Trials (Active)": f"{d['total_trials_count']} ({d['active_trials_count']})",
                    "Last Synced": d["last_synced_at"],
                }
                for d in drugs
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

with tab_detail:
    if not drugs:
        st.info("Sync or select a filter with at least one drug to inspect its safety parameters.")
    else:
        drug_map = {f"{d['brand_name']} ({d['generic_name'][:40]})": d["id"] for d in drugs}
        selected_label = st.selectbox("Select GSK Product", list(drug_map.keys()))
        detail = _api_get(f"/drugs/{drug_map[selected_label]}")

        st.subheader(f"{detail['brand_name']} — {detail['generic_name']}")
        st.caption(
            f"Therapeutic Area: **{detail['therapeutic_area']}** | "
            f"Manufacturer: **{detail['manufacturer']}** | "
            f"FDA App#: **{detail['fda_application_no'] or 'N/A'}** | "
            f"Last Synced: {detail['last_synced_at']}"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Signal Level", SIGNAL_ICON.get(detail["safety_signal_level"], detail["safety_signal_level"]))
        m2.metric("FAERS Total", f"{detail['faers_total_reports']:,}")
        m3.metric("Serious Reports", f"{detail['serious_pct']}%", f"{detail['faers_serious_reports']:,}")
        m4.metric("Hospitalizations", f"{detail['hospitalization_pct']}%", f"{detail['faers_hospitalization_reports']:,}")
        m5.metric("Deaths Reported", f"{detail['faers_death_reports']:,}", f"{detail['death_pct']}%")

        if detail["boxed_warning"]:
            st.error(f"**FDA BOXED WARNING**\n\n{detail['boxed_warning']}")
        else:
            st.success("No FDA Boxed Warning found in current SPL label.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top Reported FAERS MedDRA Reactions")
            top_rx = detail.get("top_reactions") or []
            if top_rx:
                rx_df = pd.DataFrame(top_rx).rename(columns={"term": "MedDRA Reaction", "count": "Reports"})
                st.bar_chart(rx_df.set_index("MedDRA Reaction"))
                st.dataframe(rx_df, use_container_width=True, hide_index=True)
            else:
                st.info("No FAERS reaction counts returned for this query.")
            st.caption("Note: FAERS counts reflect spontaneous reports and do not prove causality or incidence.")

        with c2:
            st.markdown("#### FDA Product Label Safety Sections")
            with st.expander("⚠️ Warnings & Precautions", expanded=True):
                st.write(detail["warnings_summary"] or "Not listed / unavailable in openFDA label.")
            with st.expander("🚫 Contraindications"):
                st.write(detail["contraindications"] or "Not listed / unavailable.")
            with st.expander("📋 Label Adverse Reactions"):
                st.write(detail["adverse_reactions_label"] or "Not listed / unavailable.")

        st.divider()
        st.markdown(f"#### ClinicalTrials.gov v2 Studies ({len(detail.get('trials', []))})")
        trials = detail.get("trials") or []
        if not trials:
            st.info("No ClinicalTrials.gov studies matched for this drug.")
        else:
            for tr in trials:
                title_line = f"{tr['nct_id']} · {tr['status']} · {tr['phase']} — {tr['title'][:110]}"
                with st.expander(title_line):
                    st.markdown(
                        f"- **Sponsor:** {tr['sponsor']}\n"
                        f"- **Conditions:** {', '.join(tr['conditions']) or 'N/A'}\n"
                        f"- **Serious Event Types:** {tr['serious_events_count']} | "
                        f"**Other Event Types:** {tr['other_events_count']} | "
                        f"**Deaths Affected:** {tr['deaths_affected']}\n"
                        f"- **Registry Link:** [{tr['nct_id']}]({tr['url']})"
                    )
                    if tr["adverse_events"]:
                        st.dataframe(
                            pd.DataFrame(tr["adverse_events"]),
                            use_container_width=True,
                            hide_index=True,
                        )

with tab_chat:
    st.subheader("💬 AI Pharmacovigilance Assistant (Gemini + Local RAG)")
    scope_options = {"All GSK Drugs": None}
    for d in drugs:
        scope_options[f"{d['brand_name']} ({d['therapeutic_area']})"] = d["id"]
    selected_scope = st.selectbox("Scope Context", list(scope_options.keys()))
    scoped_drug_id = scope_options[selected_scope]

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    q_cols = st.columns(3)
    quick_prompts = [
        "Which GSK drugs have FDA Boxed Warnings and why?",
        "Summarize top FAERS adverse reactions and trial SAEs for the selected scope.",
        "Compare serious report rates across tracked GSK drugs.",
    ]
    clicked_prompt = None
    for idx, qp in enumerate(quick_prompts):
        if q_cols[idx].button(qp, use_container_width=True):
            clicked_prompt = qp

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 Grounded Sources ({msg.get('model_used', 'RAG')})"):
                    for src in msg["sources"]:
                        st.markdown(f"- **{src['title']}** (`{src['source_type']}`, score `{src['score']}`): {src['content'][:220]}...")

    user_input = st.chat_input("Ask about GSK drug safety warnings, FAERS signals, or clinical trial AEs...")
    prompt = clicked_prompt or user_input

    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving local safety context & querying Gemini..."):
                history_payload = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_messages[:-1]
                ]
                reply = _api_post(
                    "/chat",
                    {
                        "message": prompt,
                        "drug_id": scoped_drug_id,
                        "history": history_payload,
                        "api_key": session_api_key or None,
                        "model": selected_model,
                    },
                    timeout=60.0,
                )
                st.markdown(reply["answer"])
                if reply.get("sources"):
                    with st.expander(f"📚 Grounded Sources ({reply.get('model_used', 'RAG')})"):
                        for src in reply["sources"]:
                            st.markdown(
                                f"- **{src['title']}** (`{src['source_type']}`, score `{src['score']}`): {src['content'][:220]}..."
                            )
                st.session_state.chat_messages.append(
                    {
                        "role": "assistant",
                        "content": reply["answer"],
                        "sources": reply.get("sources", []),
                        "model_used": reply.get("model_used", ""),
                    }
                )

with tab_knowledge:
    st.subheader("📘 Local Knowledge Base (`KNOWLEDGE.md`)")
    st.caption(
        "Stored locally in Markdown to minimize token burn by keeping API schemas, "
        "safety definitions, and pre-aggregated GSK drug snapshots cached on disk."
    )
    kb = _api_get("/knowledge")
    st.markdown(kb.get("content", "_KNOWLEDGE.md not found._"))
