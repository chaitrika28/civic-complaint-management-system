# AI-Driven Civic Complaint Management System

An end-to-end system that ingests free-text citizen complaints and automatically:

1. **Classifies the responsible department** — TF-IDF (1–2 grams) + a calibrated linear SVM
2. **Predicts a priority level** (Low / Medium / High / Critical) — Random Forest trained on a
   fused feature space of SVD-reduced TF-IDF text features **and** hand-engineered signals
   (urgency keywords, negativity score, critical-location mentions, recurrence)
3. **Retrieves similar historical complaints** — Sentence-Transformers embeddings indexed in
   FAISS (RAG), used both as a recurrence feature for the priority model and to ground a
   drafted staff response in real past resolutions
4. **Persists and tracks** complaints through a FastAPI backend + MySQL (SQLAlchemy ORM),
   surfaced through a live analytics dashboard

```
Citizen complaint text
        │
        ▼
┌───────────────────┐      ┌──────────────────────┐
│ TF-IDF + SVM       │      │ Sentence-Transformers │
│ → Department        │      │ + FAISS (RAG)         │
└─────────┬──────────┘      └──────────┬────────────┘
          │                            │  similar cases
          │                            ▼
          │                 recurrence_count feature
          │                            │
          ▼                            ▼
┌────────────────────────────────────────────┐
│ Random Forest (SVD-text + engineered feats) │
│ → Priority (Low/Medium/High/Critical)       │
└───────────────────┬──────────────────────────┘
                     ▼
        FastAPI persists to MySQL, RAG
        drafts a context-aware response,
        dashboard visualizes in real time
```

## Project layout

```
app/
├── main.py                  FastAPI app, startup model loading, routes mount
├── config.py                Central settings (DB, model paths, department/priority lists)
├── database.py               SQLAlchemy engine/session (MySQL, SQLite fallback for demo)
├── models.py                  ORM: Complaint, ComplaintFeedback
├── schemas.py                Pydantic request/response models
├── ml_service.py              Singleton that loads all 3 trained artifacts once and
│                              exposes classify_complaint()
├── seed_db.py                 Seeds DB with historical data (matches the RAG index)
├── ml/
│   ├── feature_engineering.py  Urgency keywords, negativity score, etc.
│   ├── department_classifier.py TF-IDF + calibrated LinearSVC
│   ├── priority_predictor.py    Random Forest on fused text+engineered features
│   ├── rag.py                   Sentence-Transformers + FAISS retrieval & response drafting
│   ├── data_generator.py        Synthetic-but-realistic training data generator
│   └── train.py                 One-command training pipeline for all 3 artifacts
├── routers/
│   ├── complaints.py          Submit / list / get / update status / feedback
│   └── dashboard.py           Aggregate stats + priority queue
└── static/index.html          Dashboard UI (submission form, priority queue, charts)
sql/schema.sql                 Explicit MySQL DDL (SQLAlchemy can also auto-create tables)
```

## Setup

```bash
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 1. Configure the database

By default the app runs against a local SQLite file (`USE_SQLITE_FALLBACK=true` in
`app/config.py`) so it works out of the box with zero setup — good for a demo or for
grading. For the real MySQL-backed version described in the project:

```bash
cp .env.example .env
# edit .env:
#   DATABASE_URL=mysql+pymysql://civic_user:civic_pass@localhost:3306/civic_complaints
#   USE_SQLITE_FALLBACK=false
mysql -u root -p < sql/schema.sql       # or let SQLAlchemy auto-create the tables
```

### 2. Train the ML pipeline

This generates a labeled synthetic dataset (replace with real historical complaints
whenever available — see `app/ml/data_generator.py`), trains the department SVM and
priority Random Forest, and builds the FAISS retrieval index:

```bash
python -m app.ml.train
```

> Note: the first run downloads the `all-MiniLM-L6-v2` sentence-embedding model from
> Hugging Face (~80MB), so it needs internet access once. After that it's cached locally.

This prints accuracy/macro-F1 for both models and writes artifacts to `models/`.

### 3. Seed the database (optional, recommended for a populated dashboard)

This also creates two ready-to-use demo accounts so you can log in immediately:

```bash
python -m app.seed_db
```
```
Demo accounts created:
  citizen  -> email: citizen@demo.local   password: citizen123
  admin    -> email: admin@demo.local     password: admin123
```

To create additional real admin (government staff) accounts, run:
```bash
python -m app.create_admin
```
Admins can't self-register through the public API — only citizens can — so this is an
intentionally separate, operator-run step.

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000** for the dashboard, or **http://localhost:8000/docs**
for the interactive Swagger API docs (auto-generated by FastAPI).

Log in with the demo accounts above (or register a new citizen account from the login
screen). Citizens see a complaint-submission form and their own history only; admins see
the live priority queue, analytics, and can update complaint status.

## Roles & access control

| | Citizen | Admin (government staff) |
|---|---|---|
| Register via `/api/auth/register` | ✅ | ❌ (provisioned via `app/create_admin.py` only) |
| Submit a complaint | ✅ | ❌ |
| View complaints | Only their own | All complaints |
| Update complaint status / add resolution notes | ❌ | ✅ |
| View dashboard analytics & priority queue | ❌ | ✅ |
| Submit feedback / corrections | ❌ | ✅ |

Authentication is JWT-based (`python-jose`), passwords are hashed with bcrypt
(`passlib`), and every protected route checks role via a FastAPI dependency
(`app/auth.py: require_citizen`, `require_admin`, `require_any`) rather than trusting
anything the client sends.

## API overview

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/register` | Public | Register a new citizen account |
| `POST` | `/api/auth/login` | Public | Log in (citizen or admin), returns a JWT |
| `GET` | `/api/auth/me` | Any | Current logged-in user |
| `POST` | `/api/complaints` | Citizen | Submit a complaint → runs full ML pipeline, returns classification + drafted response |
| `GET` | `/api/complaints` | Any | List complaints — citizens see only their own, admins see all, filterable |
| `GET` | `/api/complaints/{id}` | Owner or Admin | Fetch a single complaint |
| `GET` | `/api/complaints/{id}/similar` | Owner or Admin | RAG: top-k similar historical complaints |
| `PATCH` | `/api/complaints/{id}/status` | Admin | Update status / add resolution notes |
| `POST` | `/api/complaints/{id}/feedback` | Admin | Record staff corrections (feeds future retraining) |
| `GET` | `/api/dashboard/stats` | Admin | Aggregate counts, breakdowns, average resolution time, trend |
| `GET` | `/api/dashboard/high-priority-queue` | Admin | Open complaints sorted by priority |

## Design notes worth highlighting

- **Why SVM for department, Random Forest for priority?** Department is largely a linear,
  vocabulary-driven signal ("pothole" → Roads), which a calibrated linear SVM over TF-IDF
  handles efficiently and interpretably. Priority depends on *interacting, non-linear*
  combinations of signals (e.g. an urgent-sounding complaint near a hospital with several
  recent duplicates is Critical even if no single feature alone implies that) — tree
  ensembles capture that kind of interaction more naturally than a linear/kernel boundary.
- **RAG feeds back into the priority model.** The FAISS retrieval step isn't just for
  showing similar cases — the number of highly-similar recent complaints becomes a
  `recurrence_count` engineered feature the Random Forest uses directly, so a recurring,
  previously-unresolved issue is scored as higher priority automatically.
- **Grounded response drafting.** The "drafted response" isn't free-form generation; it's
  templated and explicitly grounded in the resolution notes of the most similar resolved
  historical case, so it stays factually anchored to what the department actually did before.
- **Feedback loop.** `ComplaintFeedback` captures staff/citizen corrections as a first-class
  table rather than silently overwriting predictions — the natural hook for periodic
  retraining in a production deployment.
- **SQLite fallback.** `USE_SQLITE_FALLBACK` keeps `DATABASE_URL`/MySQL as the real target
  (per the project spec) while making the repo runnable and demoable without any external
  service — useful for interviews where you want to spin it up in one command.

## Extending toward production

- Swap `app/ml/data_generator.py` for a loader over real historical complaint records.
- Add authentication (e.g. OAuth2 + JWT via FastAPI's built-in security utils) to separate
  citizen-facing submission from staff-only status updates.
- Add a scheduled retraining job that folds `ComplaintFeedback` corrections back into the
  training set.
- Move FAISS to `IndexIVFFlat` or a managed vector store if the complaint volume grows well
  beyond what an in-memory flat index comfortably serves.
