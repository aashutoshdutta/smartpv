# GSK Pharmacovigilance & Drug Safety Local Knowledge Base

> **Purpose:** This file stores architecture notes, API query templates, regulatory safety definitions, and a compact auto-updated snapshot of ingested GSK drug safety parameters. Reading this file locally avoids redundant LLM calls and prevents unnecessary token burn.

---

## 1. Tech Stack & Lightweight Architecture

- **Frontend:** Streamlit (`app/frontend.py`) — interactive portfolio overview, drug safety deep dive, FAERS/trial charts, and AI chatbot UI.
- **Backend:** FastAPI (`app/backend.py`) — REST endpoints (`/drugs`, `/drugs/{id}`, `/sync`, `/chat`, `/knowledge`).
- **Storage & Vector Search:** SQLite (`data/gsk_safety.db`) + `numpy` cosine similarity on `float32` embedding BLOBs. No Docker or external database server required.
  - Uses Gemini embeddings (`gemini-embedding-001` / `text-embedding-004`) when `GEMINI_API_KEY` is configured.
  - Automatically falls back to deterministic local TF-IDF / token-hashing embeddings when running without an API key.
- **LLM Chatbot:** Google GenAI SDK (`google-genai`), defaulting to `gemini-2.5-flash` for low-latency, low-token RAG synthesis.

---

## 2. Authoritative Public Data Sources

### A. openFDA Drug Label API (SPL / Package Inserts)
- **Endpoint:** `https://api.fda.gov/drug/label.json`
- **Query Pattern:** `search=(openfda.brand_name:"<BRAND>"+OR+openfda.generic_name:"<GENERIC>")&limit=1`
- **Safety Parameters Extracted:**
  - `boxed_warning` (FDA Black Box Warning — highest severity)
  - `warnings_and_cautions` / `warnings`
  - `contraindications`
  - `adverse_reactions`
  - `openfda.manufacturer_name`, `openfda.application_number`, `effective_time`

### B. openFDA FAERS API (Post-Market Adverse Event Reports)
- **Endpoint:** `https://api.fda.gov/drug/event.json`
- **Queries Used:**
  - Total reports: `search=patient.drug.medicinalproduct:"<BRAND>"&limit=1` -> `meta.results.total`
  - Serious reports: `+AND+serious:1`
  - Death reports: `+AND+seriousnessdeath:1`
  - Hospitalization reports: `+AND+seriousnesshospitalization:1`
  - Top MedDRA reactions: `count=patient.reaction.reactionmeddrapt.exact`
- **Important Caveat:** FAERS counts reflect *reported* events and do not prove causality or true incidence rates.

### C. ClinicalTrials.gov API v2
- **Endpoint:** `https://clinicaltrials.gov/api/v2/studies`
- **Query Pattern:** `query.spons=GlaxoSmithKline&query.intr=<DRUG>&pageSize=8`
- **Safety Parameters Extracted:**
  - `protocolSection.identificationModule` (`nctId`, `briefTitle`)
  - `protocolSection.statusModule` (`overallStatus`)
  - `protocolSection.designModule` (`phases`)
  - `resultsSection.adverseEventsModule` (`eventGroups`, `seriousEvents`, `otherEvents`, `deathsNumAffected`)

---

## 3. Token-Saving & Prompt-Efficiency Rules

1. **Pre-aggregate before prompting:** Store truncated, structured summaries (top 10–15 MedDRA reactions, counts, concise boxed warning excerpts) in SQLite and this file rather than passing raw openFDA/ClinicalTrials JSON to Gemini.
2. **Scoped RAG retrieval:** Retrieve at most top-5 compact chunks (`<= 600` chars each) + 1 structured drug summary row per chat turn.
3. **Cache-first UI:** All dashboard views read directly from `data/gsk_safety.db` with zero LLM calls; Gemini is invoked only on user chat messages (and optionally for embeddings during sync).
4. **Update snapshot on sync:** The section below is refreshed when `/sync` completes so agents/scripts can read the current state in one file read.

---

## 4. Safety Signal Heuristic Used in Dashboard

- **Boxed Warning:** FDA label contains `boxed_warning`.
- **Elevated:** No boxed warning, but FAERS serious report ratio >= 50% or death reports >= 500 or trial deaths/SAEs reported.
- **Moderate:** FAERS serious ratio between 20% and 50%, or active clinical trials with reported SAEs.
- **Low:** Low serious report ratio (< 20%) and no boxed warning.

---

<!-- AUTO-SYNCED GSK SAFETY SNAPSHOT START -->
## 5. Current Synced GSK Drug Snapshot

_Last refreshed: 2026-11-30 22:46 UTC | Tracked drugs: 12_

| Drug (Brand) | Generic | Area | Signal | FAERS Total | Serious | Deaths | Trials | Top Reported Reactions |
|---|---|---|---|---:|---:|---:|---:|---|
| ADVAIR DISKUS | fluticasone propionate and s | Respiratory & Immunology | Elevated | 54,250 | 22,905 | 2,695 | 8 | DYSPNOEA, DRUG INEFFECTIVE, PRODUCT QUALITY ISSUE |
| TRELEGY ELLIPTA | fluticasone furoate, umeclid | Respiratory & Immunology | Elevated | 43,222 | 17,621 | 3,388 | 8 | DYSPNOEA, DRUG INEFFECTIVE, PRODUCT DOSE OMISSION ISSUE |
| NUCALA | mepolizumab | Respiratory & Immunology | Elevated | 34,377 | 16,119 | 2,984 | 8 | ASTHMA, DYSPNOEA, PRODUCT DOSE OMISSION ISSUE |
| BENLYSTA | belimumab | Respiratory & Immunology | Elevated | 27,428 | 9,479 | 644 | 8 | PRODUCT DOSE OMISSION ISSUE, SYSTEMIC LUPUS ERYTHEMATOSUS, FATIGUE |
| ZEJULA | niraparib | Oncology | Elevated | 15,677 | 9,335 | 864 | 8 | NAUSEA, FATIGUE, PLATELET COUNT DECREASED |
| CABENUVA | cabotegravir and rilpivirine | HIV (ViiV / GSK) | Elevated | 6,544 | 1,294 | 123 | 8 | PRODUCT DOSE OMISSION ISSUE, INJECTION SITE PAIN, VIRAL LOAD INCREASED |
| DOVATO | dolutegravir and lamivudine | HIV (ViiV / GSK) | Boxed Warning | 3,610 | 1,379 | 121 | 8 | PRODUCT DOSE OMISSION ISSUE, INAPPROPRIATE SCHEDULE OF PRODUCT ADMINISTRATION, PRODUCT DOSE OMISSION IN ERROR |
| SHINGRIX | zoster vaccine recombinant,  | Vaccines | Elevated | 2,461 | 1,515 | 79 | 8 | PAIN, FATIGUE, DRUG INEFFECTIVE |
| JEMPERLI | dostarlimab-gxly | Oncology | Elevated | 1,035 | 721 | 105 | 8 | OFF LABEL USE, RASH, FATIGUE |
| OJJAARA | momelotinib | Oncology | Moderate | 765 | 300 | 59 | 2 | DEATH, DIARRHOEA, FATIGUE |
| BEXSERO | meningococcal group b vaccin | Vaccines | Elevated | 392 | 356 | 19 | 8 | PYREXIA, VACCINATION FAILURE, MENINGOCOCCAL INFECTION |
| AREXVY | respiratory syncytial virus  | Vaccines | Moderate | 139 | 66 | 8 | 3 | COUGH, PAIN, ARTHRALGIA |
<!-- AUTO-SYNCED GSK SAFETY SNAPSHOT END -->
