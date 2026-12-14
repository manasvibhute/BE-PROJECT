# Reliable RAG

Baseline RAG project for PDF documents.

## Setup (Windows PowerShell)

```powershell
cd "c:\Users\bhute\Desktop\BE PROJECT IMPLEMENTATION\reliable-rag"
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Test

```powershell
python -m pytest tests/test_setup.py -v
```

Expected: 1 test passes.

## Run the API

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

Open `http://127.0.0.1:8001/health`. It should return:

```json
{"status":"ok"}
```

The `/ask` endpoint accepts `context_mode` values `auto` (default),
`force_context`, and `force_no_context`. Configure `RELEVANCE_THRESHOLD`,
`USE_LLM_GATE`, and `REFUSAL_PATTERNS` in `.env`.

`generation_path` and gate fields in `/ask` responses are for debugging and
evaluation logging only. Verification layers must never read or use these
fields.

## Run the Separate Frontend

Start the API in one terminal from the project root:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

In a second terminal, start the React/Vite frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal (usually `http://localhost:5173/`).
The frontend uses `VITE_API_URL` from `frontend/.env.example`; the current
live setup uses `http://127.0.0.1:8001`.

The interface supports:

- Uploading one or more PDF documents
- Listing and deleting documents
- Asking grounded questions and viewing source page references
- Viewing the answer's separate factual claims as a Claim decomposition card
- Viewing claim-level evidence passages in an Evidence found card

