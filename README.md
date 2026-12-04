# ForensiX — Adaptive Behavioral Trust for Non-Human Identities

ForensiX is a real-time, lightweight behavioral trust layer for synthetic Non-Human Identities (NHIs). It continuously evaluates identity-specific behavior and adapts trusted baselines only through a protected learning gate.

## Detection approach
- Behavioral feature analysis: novelty, frequency, temporal, sequence, context and accumulated evidence.
- **Hybrid unsupervised ensemble:** Isolation Forest + One-Class SVM + robust statistical drift signals.
- EWMA-style smoothing and CUSUM-like accumulation for persistent/slow deviations.
- Evidence-based states: NORMAL, DRIFTING, SUSPICIOUS, HIGH-RISK.
- Separate candidate/shadow behavior from the trusted baseline.
- Candidate/suspicious observations are excluded from ML warm-up so they cannot directly poison the detector.
- Per-NHI models: each identity has its own behavioral profile and model.

## Adaptation protection
New behavior is observed first, not immediately trusted. Promotion requires repeated, stable, low-risk and context-consistent behavior. Risky or unstable behavior is kept outside the trusted baseline.

## Scenarios
- Normal behavior
- Legitimate behavioral drift
- Sudden attack
- Slow-burn deviation
- Baseline poisoning

All traffic is synthetic/simulated for hackathon evaluation. No real credentials, production systems or customer data are used.

## Stack
Frontend: HTML, CSS, JavaScript, Chart.js
Backend: Python, FastAPI, Uvicorn
ML: scikit-learn Isolation Forest + One-Class SVM
Storage: SQLite
Real-time: WebSocket

## Run
```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Then open http://localhost:8000
