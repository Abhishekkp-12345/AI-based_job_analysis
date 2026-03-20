"""
dataset_enricher.py
===================
Enriches the AI-generated roadmap with signals from the resume/JD datasets:
  - Market demand scores for each skill
  - Salary impact data
  - How many real resumes already have a skill
  - Category-to-skill benchmarking

Plugs into the FastAPI backend as an optional enrichment layer.
"""

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy-load dataset to avoid cold-start penalty
_loader = None


def get_loader():
    global _loader
    if _loader is None:
        try:
            import sys
            sys.path.insert(0, str(Path(__file__).parent.parent.parent / "dataset-integration"))
            from dataset_loader import DatasetLoader
            _loader = DatasetLoader(use_kaggle=True)
            logger.info("DatasetLoader initialized: source=%s", _loader.source)
        except Exception as e:
            logger.warning("DatasetLoader unavailable (%s); enrichment disabled", e)
    return _loader


def enrich_roadmap(roadmap: dict, gap_report: dict, user_level: dict) -> dict:
    """
    Add market-data enrichment to an existing roadmap dict.
    Returns the same roadmap with extra fields added to each module.
    """
    loader = get_loader()
    if loader is None:
        return roadmap  # graceful no-op

    try:
        skill_demand  = _build_skill_demand_map(loader)
        skill_supply  = _build_skill_supply_map(loader)
        salary_impact = _build_salary_impact_map(loader)

        for phase in roadmap.get("phases", []):
            for mod in phase.get("modules", []):
                skill = mod.get("skill", "")
                mod["market_demand_score"] = _score(skill, skill_demand)
                mod["supply_in_resumes"]   = skill_supply.get(skill, 0)
                mod["salary_impact_usd"]   = salary_impact.get(skill, 0)
                mod["demand_label"]        = _demand_label(mod["market_demand_score"])

        # Append market summary
        roadmap["market_insights"] = _market_summary(
            loader, gap_report.get("missing", []), user_level
        )
    except Exception as e:
        logger.warning("Enrichment failed: %s", e)

    return roadmap


def suggest_target_roles(resume_text: str, top_k: int = 3) -> list:
    """Return top matching job roles from the dataset for a given resume."""
    loader = get_loader()
    if loader is None:
        return []
    return loader.match_resume_to_jobs(resume_text, top_k=top_k)


def get_benchmark_skills(category: str) -> dict:
    """
    Return skill benchmark for a category:
    { "common_skills": [...], "rare_skills": [...], "avg_experience": float }
    """
    loader = get_loader()
    if loader is None:
        return {}
    resumes = loader.get_resumes_by_category(category)
    if resumes.empty:
        return {}
    common = loader.skills_for_category(category)
    avg_exp = resumes["experience_years"].mean() if "experience_years" in resumes.columns else 0
    return {
        "category": category,
        "sample_size": len(resumes),
        "common_skills": common[:15],
        "avg_experience_years": round(float(avg_exp), 1),
    }


# ─── Helpers ────────────────────────────────────────────────────────────────────

def _build_skill_demand_map(loader) -> dict:
    """skill → count of JD postings requiring it"""
    demand = {}
    for _, row in loader.get_jobs().iterrows():
        skills = _parse_skills(row.get("skills_list", "[]"))
        for s in skills:
            demand[s] = demand.get(s, 0) + 1
    return demand


def _build_skill_supply_map(loader) -> dict:
    """skill → count of resumes mentioning it"""
    supply = {}
    for _, row in loader.get_resumes().iterrows():
        skills = _parse_skills(row.get("skills_extracted", "[]"))
        for s in skills:
            supply[s] = supply.get(s, 0) + 1
    return supply


def _build_salary_impact_map(loader) -> dict:
    """skill → median salary delta for jobs requiring that skill"""
    jobs = loader.get_jobs()
    global_median = jobs["Salary_USD"].median() if "Salary_USD" in jobs.columns else 0
    impact = {}
    for _, row in jobs.iterrows():
        sal = row.get("Salary_USD", 0)
        if not sal:
            continue
        skills = _parse_skills(row.get("skills_list", "[]"))
        delta = sal - global_median
        for s in skills:
            if s not in impact:
                impact[s] = []
            impact[s].append(delta)
    return {s: int(sum(v) / len(v)) for s, v in impact.items() if v}


def _score(skill: str, demand_map: dict) -> int:
    # Exact match
    if skill in demand_map:
        return demand_map[skill]
    # Case-insensitive
    skill_lower = skill.lower()
    for k, v in demand_map.items():
        if k.lower() == skill_lower:
            return v
    return 0


def _demand_label(score: int) -> str:
    if score >= 30: return "🔥 Very High Demand"
    if score >= 15: return "📈 High Demand"
    if score >= 5:  return "📊 Moderate Demand"
    if score >= 1:  return "📉 Low Demand"
    return "❓ Unknown"


def _market_summary(loader, missing_skills: list, user_level: dict) -> dict:
    demand_map = _build_skill_demand_map(loader)
    top_missing = sorted(
        missing_skills,
        key=lambda s: demand_map.get(s.get("skill", ""), 0),
        reverse=True
    )[:5]
    stats = loader.dataset_stats()
    return {
        "top_demanded_missing_skills": [s.get("skill") for s in top_missing],
        "dataset_source": stats.get("source", "synthetic"),
        "total_job_postings_analyzed": stats.get("total_jobs", 0),
        "total_resumes_analyzed": stats.get("total_resumes", 0),
    }


def _parse_skills(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip().startswith("["):
        try:
            return json.loads(val)
        except Exception:
            pass
    if isinstance(val, str):
        return [s.strip() for s in val.split(",") if s.strip()]
    return []
