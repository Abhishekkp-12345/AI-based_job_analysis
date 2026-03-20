"""
dataset_analytics.py
====================
Exploratory Data Analysis + skill frequency analysis on the resume/JD datasets.
Run standalone:  python dataset_analytics.py
"""

import json
import re
import sys
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset_loader import DatasetLoader, _parse_skills_field, _extract_skills_regex


# ════════════════════════════════════════════════════════════════
# 1.  RESUME DATASET ANALYSIS
# ════════════════════════════════════════════════════════════════

def analyze_resumes(df: pd.DataFrame) -> dict:
    print("\n" + "═"*60)
    print("  📄  RESUME DATASET ANALYSIS")
    print("═"*60)

    print(f"\n📊 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"🏷️  Columns: {list(df.columns)}")

    # Category distribution
    print("\n📂 Category Distribution:")
    cat_counts = df["Category"].value_counts()
    for cat, cnt in cat_counts.items():
        bar = "█" * (cnt // max(1, cat_counts.max() // 20))
        print(f"   {cat:<35} {cnt:>4}  {bar}")

    # Experience distribution
    if "experience_years" in df.columns:
        exp = df["experience_years"].dropna()
        print(f"\n⏳ Experience Years:")
        print(f"   Mean:   {exp.mean():.1f} yrs")
        print(f"   Median: {exp.median():.1f} yrs")
        print(f"   Range:  {int(exp.min())} – {int(exp.max())} yrs")

        buckets = pd.cut(exp, bins=[0,1,3,5,8,100], labels=["0-1yr","1-3yr","3-5yr","5-8yr","8+yr"])
        print(f"\n   Distribution:")
        for lbl, cnt in buckets.value_counts().sort_index().items():
            bar = "█" * (cnt // max(1, len(df)//40))
            print(f"   {lbl:<8} {cnt:>4}  {bar}")

    # Skill frequency across all resumes
    all_skills = []
    for _, row in df.iterrows():
        skills = _parse_skills_field(row.get("skills_extracted", "[]"))
        if not skills:
            skills = _extract_skills_regex(str(row.get("Resume_str", "")))
        all_skills.extend(skills)

    skill_counts = Counter(s.strip() for s in all_skills if s.strip())
    print(f"\n🔧 Top 25 Skills Across All Resumes:")
    for i, (skill, cnt) in enumerate(skill_counts.most_common(25), 1):
        pct = cnt / len(df) * 100
        bar = "█" * int(pct / 3)
        print(f"   {i:>2}. {skill:<35} {cnt:>4} ({pct:5.1f}%)  {bar}")

    # Skills per category
    print(f"\n🗂️  Top Skills by Category (top 5):")
    for cat in df["Category"].unique()[:8]:
        cat_df = df[df["Category"] == cat]
        cat_skills = []
        for _, row in cat_df.iterrows():
            cat_skills.extend(_parse_skills_field(row.get("skills_extracted", "[]")))
        top_cat = [s for s, _ in Counter(cat_skills).most_common(5)]
        print(f"   {cat:<35} → {', '.join(top_cat)}")

    return {
        "total_resumes": len(df),
        "categories": df["Category"].nunique(),
        "top_skills": [s for s, _ in skill_counts.most_common(30)],
        "skill_counts": dict(skill_counts.most_common(50)),
        "category_distribution": cat_counts.to_dict(),
    }


# ════════════════════════════════════════════════════════════════
# 2.  JOB DESCRIPTION DATASET ANALYSIS
# ════════════════════════════════════════════════════════════════

def analyze_jobs(df: pd.DataFrame) -> dict:
    print("\n" + "═"*60)
    print("  💼  JOB DESCRIPTION DATASET ANALYSIS")
    print("═"*60)

    print(f"\n📊 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"🏷️  Columns: {list(df.columns)}")

    # Title distribution
    print("\n📂 Job Title Distribution:")
    title_counts = df["Job_Title"].value_counts()
    for title, cnt in title_counts.items():
        bar = "█" * (cnt // max(1, title_counts.max() // 20))
        print(f"   {title:<40} {cnt:>4}  {bar}")

    # Salary analysis
    if "Salary_USD" in df.columns:
        sal = df["Salary_USD"].dropna()
        print(f"\n💰 Salary Analysis (USD):")
        print(f"   Mean:   ${sal.mean():>10,.0f}")
        print(f"   Median: ${sal.median():>10,.0f}")
        print(f"   Min:    ${sal.min():>10,.0f}")
        print(f"   Max:    ${sal.max():>10,.0f}")

        print(f"\n   By Job Title:")
        for title in df["Job_Title"].unique():
            t_sal = df[df["Job_Title"]==title]["Salary_USD"].dropna()
            if len(t_sal):
                print(f"   {title:<40} ${t_sal.median():>9,.0f} median")

    # Required skills frequency
    all_skills = []
    for _, row in df.iterrows():
        skills = _parse_skills_field(row.get("skills_list", "[]"))
        if not skills and "Skills_Required" in row:
            skills = [s.strip() for s in str(row["Skills_Required"]).split(",") if s.strip()]
        all_skills.extend(skills)

    skill_counts = Counter(s for s in all_skills if s and s != "nan")
    print(f"\n🔧 Top 25 Most Required Skills in Job Descriptions:")
    for i, (skill, cnt) in enumerate(skill_counts.most_common(25), 1):
        pct = cnt / len(df) * 100
        bar = "█" * int(pct / 4)
        print(f"   {i:>2}. {skill:<35} {cnt:>4} ({pct:5.1f}%)  {bar}")

    # Location distribution
    if "Location" in df.columns:
        print(f"\n📍 Top Locations:")
        for loc, cnt in df["Location"].value_counts().head(8).items():
            print(f"   {loc:<30} {cnt:>4}")

    return {
        "total_jobs": len(df),
        "unique_titles": df["Job_Title"].nunique(),
        "top_required_skills": [s for s, _ in skill_counts.most_common(30)],
        "skill_counts": dict(skill_counts.most_common(50)),
        "title_distribution": title_counts.to_dict(),
    }


# ════════════════════════════════════════════════════════════════
# 3.  CROSS-DATASET SKILL GAP ANALYSIS
# ════════════════════════════════════════════════════════════════

def cross_dataset_gap_analysis(resume_stats: dict, job_stats: dict):
    print("\n" + "═"*60)
    print("  🔍  CROSS-DATASET GAP ANALYSIS")
    print("═"*60)

    resume_skills = set(resume_stats["top_skills"][:20])
    jd_skills = set(job_stats["top_required_skills"][:20])

    common = resume_skills & jd_skills
    only_in_jd = jd_skills - resume_skills   # Required but rarely in resumes → GAP
    only_in_resumes = resume_skills - jd_skills  # In resumes but not much demanded

    print(f"\n✅ Skills both common in resumes AND demanded in JDs ({len(common)}):")
    for s in sorted(common):
        r = resume_stats["skill_counts"].get(s, 0)
        j = job_stats["skill_counts"].get(s, 0)
        print(f"   {s:<35} Resume: {r:>3}  JD demand: {j:>3}")

    print(f"\n❌ Skills demanded in JDs but RARE in resumes ({len(only_in_jd)}) — GAPS:")
    for s in sorted(only_in_jd):
        j = job_stats["skill_counts"].get(s, 0)
        print(f"   {s:<35} JD demand: {j:>3}")

    print(f"\n📋 Skills on resumes but less demanded ({len(only_in_resumes)}):")
    for s in sorted(only_in_resumes):
        r = resume_stats["skill_counts"].get(s, 0)
        print(f"   {s:<35} Resume freq: {r:>3}")

    return {
        "common_skills": list(common),
        "market_gaps": list(only_in_jd),
        "over_supplied_skills": list(only_in_resumes),
    }


# ════════════════════════════════════════════════════════════════
# 4.  MATCH RESUME → JOBS DEMO
# ════════════════════════════════════════════════════════════════

SAMPLE_RESUME = """
John Smith — Python Developer
3 years experience

SKILLS: Python, Flask, PostgreSQL, REST APIs, Git, JavaScript, HTML, CSS

EXPERIENCE:
Software Engineer — TechCorp 2022–Present
- Flask backend APIs, PostgreSQL, Agile/Scrum

EDUCATION: B.Tech CS 2021
"""

def demo_matching(loader):
    print("\n" + "═"*60)
    print("  🎯  RESUME → JOB MATCHING DEMO")
    print("═"*60)
    print("\nSample Resume Skills: Python, Flask, PostgreSQL, REST APIs, Git")
    print("\nTop 5 Matching Jobs:")
    matches = loader.match_resume_to_jobs(SAMPLE_RESUME, top_k=5)
    for i, m in enumerate(matches, 1):
        print(f"\n  {i}. {m.get('Job_Title','?')} @ {m.get('Company','?')}")
        print(f"     📍 {m.get('Location','?')}  |  💰 ${m.get('Salary_USD',0):,}")
        print(f"     🔧 {m.get('Skills_Required','')[:80]}...")
        print(f"     ⭐ Similarity: {m.get('similarity_score',0):.3f}")


# ════════════════════════════════════════════════════════════════
# 5.  SAVE PROCESSED SUMMARIES
# ════════════════════════════════════════════════════════════════

def save_summaries(resume_stats, job_stats, gap_stats, loader):
    proc_dir = Path(__file__).parent / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    # Skill frequency tables
    pd.DataFrame([
        {"skill": s, "resume_count": c}
        for s, c in resume_stats["skill_counts"].items()
    ]).sort_values("resume_count", ascending=False).to_csv(
        proc_dir / "resume_skill_frequencies.csv", index=False
    )

    pd.DataFrame([
        {"skill": s, "jd_demand": c}
        for s, c in job_stats["skill_counts"].items()
    ]).sort_values("jd_demand", ascending=False).to_csv(
        proc_dir / "jd_skill_frequencies.csv", index=False
    )

    # Category → skills mapping
    category_skills = {}
    for cat in loader.all_resume_categories():
        category_skills[cat] = loader.skills_for_category(cat)
    with open(proc_dir / "category_skill_map.json", "w") as f:
        json.dump(category_skills, f, indent=2)

    # Job title → required skills mapping
    title_skills = {}
    for title in loader.all_job_titles():
        title_skills[title] = loader.required_skills_for_title(title)
    with open(proc_dir / "title_skill_map.json", "w") as f:
        json.dump(title_skills, f, indent=2)

    # Full gap report
    with open(proc_dir / "market_gap_report.json", "w") as f:
        json.dump({
            "dataset_stats": loader.dataset_stats(),
            "common_skills": gap_stats["common_skills"],
            "market_gaps": gap_stats["market_gaps"],
            "over_supplied": gap_stats["over_supplied_skills"],
        }, f, indent=2)

    print(f"\n✅ Processed files saved to: {proc_dir}")
    print(f"   • resume_skill_frequencies.csv")
    print(f"   • jd_skill_frequencies.csv")
    print(f"   • category_skill_map.json")
    print(f"   • title_skill_map.json")
    print(f"   • market_gap_report.json")


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🚀 AI-Adaptive Onboarding Engine — Dataset Analytics")
    print("=" * 60)

    loader = DatasetLoader(use_kaggle=True)
    print(f"\n📦 Data source: {loader.source.upper()}")
    print(f"   Dataset stats: {loader.dataset_stats()}")

    resume_stats = analyze_resumes(loader.get_resumes())
    job_stats = analyze_jobs(loader.get_jobs())
    gap_stats = cross_dataset_gap_analysis(resume_stats, job_stats)
    demo_matching(loader)
    save_summaries(resume_stats, job_stats, gap_stats, loader)

    print("\n🎉 Analysis complete!")
