from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.database import Base, engine
from app.routers import complaints, dashboard, auth
from app.ml_service import ml_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create DB tables if they don't exist yet
    Base.metadata.create_all(bind=engine)
    # Load ML artifacts once at startup (department SVM, priority RF, FAISS/RAG)
    try:
        ml_service.load()
        print("[startup] ML models loaded successfully.")
    except RuntimeError as e:
        print(f"[startup][WARNING] {e}")
        print("[startup] API will start, but /api/complaints (POST) will fail "
              "until you run `python -m app.ml.train`.")
    yield


app = FastAPI(
    title="AI-Driven Civic Complaint Management System",
    description=(
        "Classifies citizen complaints by department (TF-IDF + SVM), predicts "
        "priority (Random Forest on fused text + engineered features), and uses "
        "a Sentence-Transformers + FAISS RAG pipeline to retrieve similar past "
        "cases and draft context-aware responses."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(complaints.router)
app.include_router(dashboard.router)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
def serve_dashboard():
    return FileResponse("app/static/index.html")


@app.get("/api/health")
def health_check():
    return {"status": "ok", "models_loaded": ml_service.loaded}
