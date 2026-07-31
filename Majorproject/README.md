# ARIP — Autonomous Research Intelligence Platform

A full-stack AI platform where students can get project ideas from latest research papers.

## Tech Stack
- **Frontend**: Next.js 14 (Vercel)
- **Backend**: FastAPI (Railway)
- **ML Models**: SciBERT NER | DeBERTa RE | GraphSAGE | XGBoost

## ML Model Accuracy
| Model | Accuracy | AUC-ROC |
|---|---|---|
| SciBERT NER | 96.00% | 97.60% |
| DeBERTa RE | 95.71% | 97.39% |
| GraphSAGE Gap | 97.17% | 97.69% |
| XGBoost Novelty | 96.86% | 96.84% |

## Local Development
```bash
# Backend
cd backend && pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend && npm install && npm run dev
```

## Deploy
- Frontend → Vercel
- Backend → Railway
