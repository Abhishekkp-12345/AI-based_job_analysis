"""
main_with_datasets.py
=====================
Extended FastAPI backend that adds dataset-powered endpoints
on top of the original AI analysis pipeline.

New endpoints:
  GET  /dataset/stats
  GET  /dataset/jobs/{title}
  GET  /dataset/benchmark/{category}
  POST /dataset/match-jobs
  POST /analyze-enriched     ← full pipeline + market data enrichment
"""
import os
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# ── Add original backend to path ──────────────────────────────────────────────
BACKEND_DIR  = Path(__file__).parent.parent / "ai-onboarding-engine" / "backend"
DATASET_DIR  = Path(__file__).parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(DATASET_DIR))

from modules.parser          import extract_text
from modules.skill_extractor import extract_skills
from modules.gap_analyzer    import analyze_gaps
from modules.level_classifier import classify_level
from modules.roadmap_generator import generate_roadmap
from modules.pdf_exporter    import export_roadmap_pdf
from dataset_enricher        import enrich_roadmap, suggest_target_roles, get_benchmark_skills
from dataset_loader          import DatasetLoader

app = FastAPI(
    title="AI-Adaptive Onboarding Engine (Dataset-Enhanced)",
    version="2.0.0",
    description="Resume + JD analysis with real Kaggle dataset enrichment",
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ── Load dataset once at startup ───────────────────────────────────────────────
_dataset_loader: DatasetLoader = None

@app.on_event("startup")
async def load_datasets():
    global _dataset_loader
    try:
        _dataset_loader = DatasetLoader(use_kaggle=True)
        print(f"✅ Datasets loaded: {_dataset_loader.dataset_stats()}")
    except Exception as e:
        print(f"⚠️  Dataset load failed: {e}. Running without enrichment.")


# ════════════════════════════════════════════════════════════════════════════════
# CORE ANALYSIS ENDPOINTS
# ════════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    stats = _dataset_loader.dataset_stats() if _dataset_loader else None
    return {"status": "ok", "dataset": stats}


@app.post("/analyze")
async def analyze(
    resume: UploadFile = File(...),
    job_description: UploadFile = File(...),
):
    """Full file-upload analysis pipeline."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=_ext(resume.filename)) as rf:
        rf.write(await resume.read()); rp = rf.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=_ext(job_description.filename)) as jf:
        jf.write(await job_description.read()); jp = jf.name
    try:
        return _run_pipeline(extract_text(rp), extract_text(jp), enrich=True)
    finally:
        os.unlink(rp); os.unlink(jp)


@app.post("/analyze-text")
async def analyze_text(
    resume_text: str = Form(...),
    jd_text:     str = Form(...),
):
    """Plain-text analysis pipeline."""
    return _run_pipeline(resume_text, jd_text, enrich=True)


@app.post("/export-pdf")
async def export_pdf(payload: dict):
    try:
        path = export_roadmap_pdf(payload)
        return FileResponse(path, media_type="application/pdf", filename="learning_roadmap.pdf")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


# ════════════════════════════════════════════════════════════════════════════════
# DATASET ENDPOINTS
# ════════════════════════════════════════════════════════════════════════════════

@app.get("/dataset/stats")
def dataset_stats():
    """Overview of loaded datasets."""
    if not _dataset_loader:
        raise HTTPException(503, "Dataset not loaded")
    return _dataset_loader.dataset_stats()


@app.get("/dataset/job-titles")
def job_titles():
    if not _dataset_loader:
        raise HTTPException(503, "Dataset not loaded")
    return {"job_titles": _dataset_loader.all_job_titles()}


@app.get("/dataset/categories")
def resume_categories():
    if not _dataset_loader:
        raise HTTPException(503, "Dataset not loaded")
    return {"categories": _dataset_loader.all_resume_categories()}


@app.get("/dataset/jobs/{title}")
def jobs_by_title(title: str, limit: int = 10):
    """Get job postings for a specific title."""
    if not _dataset_loader:
        raise HTTPException(503, "Dataset not loaded")
    jobs = _dataset_loader.get_jobs_by_title(title).head(limit)
    return {
        "title": title,
        "count": len(jobs),
        "salary_stats": _dataset_loader.salary_stats_for_title(title),
        "required_skills": _dataset_loader.required_skills_for_title(title),
        "jobs": jobs.fillna("").to_dict("records"),
    }


@app.get("/dataset/benchmark/{category}")
def skill_benchmark(category: str):
    """Get skill benchmarks for a resume category from the dataset."""
    return get_benchmark_skills(category)


@app.get("/dataset/skills/{category}")
def skills_for_category(category: str):
    if not _dataset_loader:
        raise HTTPException(503, "Dataset not loaded")
    return {
        "category": category,
        "skills": _dataset_loader.skills_for_category(category),
    }


@app.post("/dataset/match-jobs")
async def match_jobs(resume_text: str = Form(...), top_k: int = Form(5)):
    """Find best matching job postings for a resume (TF-IDF similarity)."""
    return {
        "matches": suggest_target_roles(resume_text, top_k=top_k)
    }


# ════════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def _run_pipeline(resume_text: str, jd_text: str, enrich: bool = True) -> dict:
    resume_skills = extract_skills(resume_text, context="resume")
    jd_skills     = extract_skills(jd_text,     context="jd")
    gap_report    = analyze_gaps(resume_skills, jd_skills)
    level         = classify_level(resume_text, resume_skills)
    roadmap       = generate_roadmap(gap_report, level, resume_skills, jd_skills)

    if enrich and _dataset_loader:
        roadmap = enrich_roadmap(roadmap, gap_report, level)
        # Attach suggested roles
        suggested_roles = suggest_target_roles(resume_text, top_k=3)
    else:
        suggested_roles = []

    return {
        "status": "success",
        "resume_skills":   resume_skills,
        "jd_skills":       jd_skills,
        "gap_report":      gap_report,
        "user_level":      level,
        "roadmap":         roadmap,
        "suggested_roles": suggested_roles,
    }


def _ext(filename: str) -> str:
    return os.path.splitext(filename or ".txt")[1] or ".txt"
