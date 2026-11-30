# GSK Pharmacovigilance & Drug Safety AI Monitor

Lightweight AI-powered pharmacovigilance app tracking **GSK** drugs using **openFDA** (FAERS Adverse Events + FDA Drug Labels), **ClinicalTrials.gov API v2**, **SQLite + NumPy vector search**, **FastAPI**, **Streamlit**, and **Google Gemini**.

## Quick Start

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Configure Gemini API key (optional for UI/data browsing, required for Gemini chat synthesis):**
   Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (or paste it in the Streamlit sidebar).

3. **Populate initial GSK safety data (optional — you can also click "Sync" inside the UI):**
   ```powershell
   python -m app.ingest
   ```

4. **Run the app:**
   ```powershell
   .\run_app.ps1
   ```
   Or start backend and frontend in separate terminals:
   ```powershell
   python -m uvicorn app.backend:app --port 8000
   python -m streamlit run app/frontend.py --server.port 8501
   ```
