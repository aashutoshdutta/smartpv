"""Application configuration and curated GSK drug catalog."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "gsk_safety.db")))
if not DB_PATH.is_absolute():
    DB_PATH = BASE_DIR / DB_PATH

KNOWLEDGE_MD_PATH = BASE_DIR / "KNOWLEDGE.md"
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
OPENFDA_API_KEY = os.getenv("OPENFDA_API_KEY", "").strip()

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
OPENFDA_EVENT_URL = "https://api.fda.gov/drug/event.json"
CLINICALTRIALS_URL = "https://clinicaltrials.gov/api/v2/studies"

# Curated GSK / ViiV Healthcare portfolio across key therapeutic areas
DEFAULT_GSK_DRUGS: list[dict[str, str]] = [
    {
        "brand_name": "SHINGRIX",
        "generic_name": "zoster vaccine recombinant, adjuvanted",
        "therapeutic_area": "Vaccines",
    },
    {
        "brand_name": "AREXVY",
        "generic_name": "respiratory syncytial virus vaccine, adjuvanted",
        "therapeutic_area": "Vaccines",
    },
    {
        "brand_name": "BEXSERO",
        "generic_name": "meningococcal group b vaccine",
        "therapeutic_area": "Vaccines",
    },
    {
        "brand_name": "NUCALA",
        "generic_name": "mepolizumab",
        "therapeutic_area": "Respiratory & Immunology",
    },
    {
        "brand_name": "TRELEGY ELLIPTA",
        "generic_name": "fluticasone furoate, umeclidinium, and vilanterol",
        "therapeutic_area": "Respiratory & Immunology",
    },
    {
        "brand_name": "ADVAIR DISKUS",
        "generic_name": "fluticasone propionate and salmeterol",
        "therapeutic_area": "Respiratory & Immunology",
    },
    {
        "brand_name": "BENLYSTA",
        "generic_name": "belimumab",
        "therapeutic_area": "Respiratory & Immunology",
    },
    {
        "brand_name": "JEMPERLI",
        "generic_name": "dostarlimab-gxly",
        "therapeutic_area": "Oncology",
    },
    {
        "brand_name": "ZEJULA",
        "generic_name": "niraparib",
        "therapeutic_area": "Oncology",
    },
    {
        "brand_name": "OJJAARA",
        "generic_name": "momelotinib",
        "therapeutic_area": "Oncology",
    },
    {
        "brand_name": "DOVATO",
        "generic_name": "dolutegravir and lamivudine",
        "therapeutic_area": "HIV (ViiV / GSK)",
    },
    {
        "brand_name": "CABENUVA",
        "generic_name": "cabotegravir and rilpivirine",
        "therapeutic_area": "HIV (ViiV / GSK)",
    },
]
