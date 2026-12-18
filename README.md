# ArokiyaDoss Hospital PATIENT CARE SYSTEMS

A patient-care portal with a responsive frontend, FastAPI backend, SQLite database, care assistant, and saved patient preferences.

## Key Capabilities

1. **Care Assistant (`/api/chat`)**:
   - Answers patient questions grounded in verified hospital knowledge covering **departments, doctors, appointment procedures, visiting hours, campus facilities, billing & insurance, and hospital services**.
   - Search grounded in hospital information, with an emergency guidance safeguard.
   - Runs locally or can use a configured compatible chat completion service.
2. **Saved Preferences (`/api/memories`, `/api/sessions`)**:
   - Persists conversation sessions and message history in SQLite across page reloads.
   - Automatically extracts and remembers patient profile facts (name, insurance provider, language preference, schedule preference, wheelchair/accessibility needs, allergies, explicit `"Remember that..."` notes) and supports `"Forget ..."` commands plus a live Memory Management panel.
3. **Patient Portal (`frontend/`)**:
   - Care assistant, searchable doctor directory, visit guide, INR service prices, and appointment requests.
   - Appointment requests are stored in SQLite (`/api/appointments`).

## Quick Start

```powershell
cd "c:\Users\COMMON\Downloads\FINANCE FRAUD DETECTION\hospital-assistance"
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

The interface looks for an optional hospital background image at `frontend/images/hospital-bg.jpg`. Add a suitable image there; the soft gradient background remains in place when the file is absent. Sample prices are converted using an illustrative ₹83 exchange rate and should be confirmed with hospital finance.

## Running Tests

```powershell
python -m pytest -v
```
