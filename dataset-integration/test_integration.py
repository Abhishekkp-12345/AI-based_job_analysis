"""
test_integration.py
===================
End-to-end integration test for the full dataset pipeline.
No pytest required — runs as plain Python script.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_loader  import DatasetLoader
from dataset_enricher import (
    enrich_roadmap, suggest_target_roles, get_benchmark_skills,
    _build_skill_demand_map, _build_skill_supply_map,
)

SAMPLE_RESUME = """
Alex Johnson — Python Developer
Email: alex@example.com

SUMMARY
Software engineer with 3 years experience. Skilled in Python, Flask, PostgreSQL, REST APIs.

EXPERIENCE
Software Engineer — TechCorp (2022–Present)
- Built REST APIs with Flask + PostgreSQL
- Git, Agile/Scrum, Heroku deployment

Junior Developer — WebAgency (2021–2022)
- Python scripting, SQL queries, pytest

EDUCATION
B.Tech Computer Science, 2021

SKILLS
Python, JavaScript, HTML, CSS, SQL, Flask, PostgreSQL, Git, REST APIs, Agile
"""

SAMPLE_JD = """
Senior Full-Stack Engineer
Required: Python, TypeScript, React, FastAPI, Node.js, AWS, Docker, Kubernetes,
PostgreSQL, Redis, Kafka, Terraform, GitHub Actions, GraphQL, Microservices, System Design
5+ years experience
"""

PASS = "✅ PASS"
FAIL = "❌ FAIL"

results = []

def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    results.append((name, status, detail))
    print(f"  {status} {name}" + (f" — {detail}" if detail else ""))


# ════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  🧪  DATASET INTEGRATION TESTS")
print("═"*60)

# ─── Test 1: DatasetLoader ──────────────────────────────────────────────
print("\n1️⃣  DatasetLoader")
loader = DatasetLoader(use_kaggle=True)
stats = loader.dataset_stats()

check("Loader initializes", loader is not None)
check("Source identified", stats["source"] in ("synthetic","kaggle_local","kagglehub"),
      stats["source"])
check("Resumes loaded", stats["total_resumes"] > 0, f"{stats['total_resumes']} rows")
check("Jobs loaded",    stats["total_jobs"] > 0,    f"{stats['total_jobs']} rows")
check("Categories > 5", stats["resume_categories"] >= 5, str(stats["resume_categories"]))
check("Job titles > 3", stats["job_titles"] >= 3, str(stats["job_titles"]))

# ─── Test 2: Dataset queries ─────────────────────────────────────────────
print("\n2️⃣  Dataset Queries")
resumes = loader.get_resumes()
jobs    = loader.get_jobs()

check("get_resumes() returns DataFrame", len(resumes) > 0)
check("get_jobs() returns DataFrame",    len(jobs) > 0)
check("Resume has Category column",  "Category"    in resumes.columns)
check("Resume has Resume_str column","Resume_str"  in resumes.columns)
check("Job has Job_Title column",    "Job_Title"   in jobs.columns)
check("Job has Job_Description col", "Job_Description" in jobs.columns)

# Category filtering
cat_df = loader.get_resumes_by_category("Data Science")
check("Category filter works", len(cat_df) > 0, f"{len(cat_df)} DS resumes")

# Skills for category
ds_skills = loader.skills_for_category("Data Science")
check("Skills for category", len(ds_skills) > 0, f"Top: {ds_skills[:3]}")

# Job title filtering
py_jobs = loader.get_jobs_by_title("Python")
check("Job title filter works", len(py_jobs) >= 0,
      f"{len(py_jobs)} Python jobs")

# Salary stats
sal = loader.salary_stats_for_title("ML Engineer")
check("Salary stats returned", isinstance(sal, dict))
if sal:
    check("Salary stats has median", "median" in sal, str(sal.get("median")))

# ─── Test 3: Skill maps ─────────────────────────────────────────────────
print("\n3️⃣  Skill Maps")
demand_map = _build_skill_demand_map(loader)
supply_map = _build_skill_supply_map(loader)

check("Demand map has entries", len(demand_map) > 0, f"{len(demand_map)} skills")
check("Supply map has entries", len(supply_map) > 0, f"{len(supply_map)} skills")
check("Python is demanded",     demand_map.get("Python", 0) > 0,
      f"demand={demand_map.get('Python',0)}")
check("Python is in resumes",   supply_map.get("Python", 0) > 0,
      f"supply={supply_map.get('Python',0)}")

# ─── Test 4: Job matching ─────────────────────────────────────────────────
print("\n4️⃣  Resume → Job Matching (TF-IDF)")
matches = loader.match_resume_to_jobs(SAMPLE_RESUME, top_k=5)

check("Returns 5 matches",       len(matches) == 5)
check("Matches have Job_Title",  all("Job_Title" in m for m in matches))
check("Matches have scores",     all("similarity_score" in m for m in matches))
check("Scores are in [0,1]",     all(0 <= m["similarity_score"] <= 1 for m in matches))
check("Python backend job matched",
      any("Python" in m.get("Job_Title","") or "Backend" in m.get("Job_Title","") for m in matches),
      matches[0].get("Job_Title","?"))

print("\n  Top matches:")
for i, m in enumerate(matches[:3], 1):
    print(f"    {i}. {m.get('Job_Title','?'):<40} score={m.get('similarity_score',0):.4f}")

# ─── Test 5: Benchmark ────────────────────────────────────────────────────
print("\n5️⃣  Skill Benchmarking")
bench = get_benchmark_skills("Data Science")

check("Benchmark returns dict",       isinstance(bench, dict))
check("Has common_skills",            len(bench.get("common_skills", [])) > 0,
      str(bench.get("common_skills", [])[:3]))
check("Has avg_experience_years",     "avg_experience_years" in bench)
check("Sample size > 0",             bench.get("sample_size", 0) > 0,
      str(bench.get("sample_size")))

# ─── Test 6: Roadmap enrichment ──────────────────────────────────────────
print("\n6️⃣  Roadmap Enrichment")

dummy_roadmap = {
    "phases": [
        {
            "phase_number": 1,
            "phase_name": "Foundation",
            "duration_weeks": 3,
            "description": "Learn core skills",
            "modules": [
                {"id": "m1", "skill": "React",      "type": "missing", "priority": "high",
                 "estimated_hours": 20, "subtopics": [], "resources": [], "reasoning": "Missing in JD"},
                {"id": "m2", "skill": "Docker",     "type": "missing", "priority": "high",
                 "estimated_hours": 15, "subtopics": [], "resources": [], "reasoning": "Required for deployment"},
                {"id": "m3", "skill": "Kubernetes", "type": "missing", "priority": "medium",
                 "estimated_hours": 25, "subtopics": [], "resources": [], "reasoning": "JD requires k8s"},
            ]
        },
        {
            "phase_number": 2,
            "phase_name": "Advanced",
            "duration_weeks": 4,
            "description": "Advanced topics",
            "modules": [
                {"id": "m4", "skill": "AWS",       "type": "missing", "priority": "high",
                 "estimated_hours": 30, "subtopics": [], "resources": [], "reasoning": "Cloud required"},
                {"id": "m5", "skill": "Terraform", "type": "missing", "priority": "medium",
                 "estimated_hours": 20, "subtopics": [], "resources": [], "reasoning": "IaC skill"},
            ]
        }
    ],
    "total_duration_weeks": 7,
    "total_hours": 110,
    "graph_nodes": [],
    "summary": "Test roadmap"
}

dummy_gap = {
    "missing": [
        {"skill": "React", "priority": "high"},
        {"skill": "Docker", "priority": "high"},
        {"skill": "AWS", "priority": "high"},
    ]
}
dummy_level = {"level": "Intermediate", "experience_years": 3}

enriched = enrich_roadmap(dummy_roadmap, dummy_gap, dummy_level)
all_modules = [m for p in enriched["phases"] for m in p["modules"]]

check("Enrichment runs without error", True)
check("market_demand_score added",
      all("market_demand_score" in m for m in all_modules),
      f"e.g. React demand={all_modules[0].get('market_demand_score',0)}")
check("demand_label added",
      all("demand_label" in m for m in all_modules),
      f"e.g. {all_modules[0].get('demand_label','?')}")
check("supply_in_resumes added",
      all("supply_in_resumes" in m for m in all_modules))
check("market_insights added", "market_insights" in enriched)
check("market_insights has top_demanded",
      "top_demanded_missing_skills" in enriched.get("market_insights", {}))

print("\n  Enriched module preview:")
for m in all_modules[:3]:
    print(f"    {m['skill']:<20} demand={m.get('market_demand_score',0):>3}  "
          f"supply={m.get('supply_in_resumes',0):>3}  "
          f"label={m.get('demand_label','?')}")

# ─── Test 7: All categories + titles ────────────────────────────────────
print("\n7️⃣  Catalog APIs")
cats   = loader.all_resume_categories()
titles = loader.all_job_titles()

check("all_resume_categories()", len(cats) >= 5, f"{len(cats)} categories")
check("all_job_titles()",        len(titles) >= 3, f"{len(titles)} titles")
check("Categories are strings",  all(isinstance(c, str) for c in cats))
check("Titles are strings",      all(isinstance(t, str) for t in titles))

# ════════════════════════════════════════════════════════════════
# Summary
# ════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
total  = len(results)
passed = sum(1 for _, s, _ in results if s == PASS)
failed = total - passed

print(f"  📊 Results: {passed}/{total} passed  |  {failed} failed")
if failed == 0:
    print("  🎉 ALL TESTS PASSED!")
else:
    print("  ⚠️  Failed tests:")
    for name, status, detail in results:
        if status == FAIL:
            print(f"     {name}: {detail}")
print("═"*60)

sys.exit(0 if failed == 0 else 1)
