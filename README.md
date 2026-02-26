# HealthBill Explainer Agent (MVP)

Python web app that ingests a medical bill PDF/image and uses an AI agent to output:

- Plain-English summary
- Evidence-backed extracted claims
- Line-item table
- Red flags
- Next-step checklist
- Call script
- Email template

## Run locally

1. Create virtual environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Install OCR engine (required for image uploads):

- Windows: install Tesseract OCR and ensure `tesseract.exe` is on PATH.

3. Set API key (PowerShell):

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
# Optional model override
# $env:OPENAI_MODEL="gpt-4.1-mini"
```

4. Start app:

```powershell
python app.py
```

5. Open:

- `http://127.0.0.1:5000`

## Notes

- Primary flow uses an LLM agent. If the API key/model call fails, the app falls back to local heuristics.
- Every extracted claim includes an evidence snippet or `not found`.
- For production, add robust table extraction, stronger PHI safeguards, and model-based parsing.
