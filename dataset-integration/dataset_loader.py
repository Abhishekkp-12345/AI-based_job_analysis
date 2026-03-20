"""
dataset_loader.py
=================
Unified loader for:
  1. Kaggle Resume Dataset  (snehaanbhawal/resume-dataset)
  2. Job Title + Description Dataset
  3. Synthetic fallback datasets (identical schema)

Usage:
    from dataset_loader import DatasetLoader
    loader = DatasetLoader()
    resumes = loader.get_resumes()
    jobs    = loader.get_jobs()
    matched = loader.match_resume_to_jobs(resume_text, top_k=5)
"""

import os
import json
import re
import logging
import pandas as pd
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
SYNTH_DIR  = DATA_DIR / "synthetic"
RAW_DIR    = DATA_DIR / "raw"
PROC_DIR   = DATA_DIR / "processed"

SYNTH_RESUME_CSV = SYNTH_DIR / "resume_dataset.csv"
SYNTH_JOB_CSV    = SYNTH_DIR / "job_descriptions_dataset.csv"


class DatasetLoader:
    """
    Single entry-point for all dataset operations.
    Automatically falls back to synthetic data if Kaggle data is unavailable.
    """

    def __init__(self, use_kaggle: bool = True):
        self._resume_df: Optional[pd.DataFrame] = None
        self._job_df:    Optional[pd.DataFrame] = None
        self.source = "unknown"
        self._load(use_kaggle)

    # ── Public API ──────────────────────────────────────────────────────

    def get_resumes(self) -> pd.DataFrame:
        return self._resume_df.copy()

    def get_jobs(self) -> pd.DataFrame:
        return self._job_df.copy()

    def get_jobs_by_title(self, title: str) -> pd.DataFrame:
        mask = self._job_df["Job_Title"].str.contains(title, case=False, na=False)
        return self._job_df[mask].copy()

    def get_resumes_by_category(self, category: str) -> pd.DataFrame:
        mask = self._resume_df["Category"].str.contains(category, case=False, na=False)
        return self._resume_df[mask].copy()

    def all_job_titles(self) -> list:
        return sorted(self._job_df["Job_Title"].unique().tolist())

    def all_resume_categories(self) -> list:
        return sorted(self._resume_df["Category"].unique().tolist())

    def skills_for_category(self, category: str) -> list:
        """Return aggregated skill list for a job category from the dataset."""
        rows = self.get_resumes_by_category(category)
        all_skills = []
        for _, row in rows.iterrows():
            skills = _parse_skills_field(row.get("skills_extracted", "[]"))
            all_skills.extend(skills)
        # Frequency-sorted deduplicated list
        from collections import Counter
        counter = Counter(s.strip() for s in all_skills if s.strip())
        return [skill for skill, _ in counter.most_common(30)]

    def required_skills_for_title(self, title: str) -> list:
        """Aggregate required skills across all postings for a job title."""
        jobs = self.get_jobs_by_title(title)
        all_skills = []
        for _, row in jobs.iterrows():
            skills = _parse_skills_field(row.get("skills_list", "[]"))
            all_skills.extend(skills)
        from collections import Counter
        return [s for s, _ in Counter(all_skills).most_common(25)]

    def salary_stats_for_title(self, title: str) -> dict:
        jobs = self.get_jobs_by_title(title)
        if jobs.empty:
            return {}
        salaries = jobs["Salary_USD"].dropna()
        return {
            "min": int(salaries.min()),
            "max": int(salaries.max()),
            "median": int(salaries.median()),
            "mean": int(salaries.mean()),
            "count": len(salaries),
        }

    def match_resume_to_jobs(self, resume_text: str, top_k: int = 5) -> list:
        """
        Simple TF-IDF cosine similarity between resume text and job descriptions.
        Returns top_k matching job postings.
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            docs = self._job_df["Job_Description"].fillna("").tolist()
            all_docs = [resume_text] + docs
            vec = TfidfVectorizer(stop_words="english", max_features=5000)
            tfidf = vec.fit_transform(all_docs)
            scores = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
            top_idx = np.argsort(scores)[::-1][:top_k]

            results = []
            for idx in top_idx:
                row = self._job_df.iloc[idx]
                results.append({
                    "Job_Title": row["Job_Title"],
                    "Company": row.get("Company", "N/A"),
                    "Location": row.get("Location", "N/A"),
                    "Salary_USD": int(row.get("Salary_USD", 0)),
                    "similarity_score": round(float(scores[idx]), 4),
                    "Skills_Required": row.get("Skills_Required", ""),
                })
            return results
        except ImportError:
            logger.warning("scikit-learn not installed; returning first %d jobs", top_k)
            return self._job_df.head(top_k).to_dict("records")

    def dataset_stats(self) -> dict:
        return {
            "source": self.source,
            "total_resumes": len(self._resume_df),
            "resume_categories": self._resume_df["Category"].nunique(),
            "total_jobs": len(self._job_df),
            "job_titles": self._job_df["Job_Title"].nunique(),
            "avg_experience_years": round(self._resume_df["experience_years"].mean(), 1)
            if "experience_years" in self._resume_df.columns else "N/A",
        }

    # ── Loading logic ───────────────────────────────────────────────────

    def _load(self, use_kaggle: bool):
        if use_kaggle:
            loaded = self._try_kaggle()
            if loaded:
                return
        self._load_synthetic()

    def _try_kaggle(self) -> bool:
        """Attempt to load from Kaggle via kagglehub or pre-downloaded CSVs."""
        # 1. Check for pre-downloaded files in data/raw/
        resume_raw = RAW_DIR / "Resume.csv"
        jd_raw     = RAW_DIR / "job_descriptions.csv"

        if resume_raw.exists() and jd_raw.exists():
            logger.info("Loading Kaggle datasets from %s", RAW_DIR)
            self._resume_df = _load_kaggle_resume_csv(resume_raw)
            self._job_df    = _load_kaggle_job_csv(jd_raw)
            self.source = "kaggle_local"
            return True

        # 2. Try kagglehub download
        try:
            import kagglehub
            logger.info("Downloading Kaggle resume dataset via kagglehub...")
            resume_path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")
            resume_csv = _find_csv(resume_path)
            if resume_csv:
                self._resume_df = _load_kaggle_resume_csv(resume_csv)
                self.source = "kagglehub"
                logger.info("Resume dataset loaded from kagglehub: %s rows", len(self._resume_df))
            else:
                raise FileNotFoundError("No CSV found in kagglehub download")

            # Job descriptions dataset
            jd_path = kagglehub.dataset_download("ravindrasinghrana/job-description-dataset")
            jd_csv = _find_csv(jd_path)
            if jd_csv:
                self._job_df = _load_kaggle_job_csv(jd_csv)
            else:
                logger.warning("Job description CSV not found; using synthetic jobs")
                self._job_df = _load_synthetic_jobs()

            return True
        except Exception as e:
            logger.info("kagglehub not available (%s); falling back to synthetic data", e)
            return False

    def _load_synthetic(self):
        logger.info("Loading synthetic datasets from %s", SYNTH_DIR)
        self._resume_df = _load_synthetic_resumes()
        self._job_df    = _load_synthetic_jobs()
        self.source = "synthetic"


# ── CSV Loaders ─────────────────────────────────────────────────────────

def _load_kaggle_resume_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    # Normalize Kaggle schema: ID, Resume_str, Resume_html, Category
    if "Resume_str" not in df.columns and "resume" in df.columns:
        df.rename(columns={"resume": "Resume_str"}, inplace=True)
    if "Category" not in df.columns and "category" in df.columns:
        df.rename(columns={"category": "Category"}, inplace=True)
    # Extract skills from resume text
    if "skills_extracted" not in df.columns:
        df["skills_extracted"] = df["Resume_str"].apply(
            lambda t: json.dumps(_extract_skills_regex(str(t)))
        )
    if "experience_years" not in df.columns:
        df["experience_years"] = df["Resume_str"].apply(_extract_experience_years)
    return df


def _load_kaggle_job_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    col_map = {
        "job title": "Job_Title", "jobtitle": "Job_Title",
        "job description": "Job_Description", "jobdescription": "Job_Description",
        "job_description": "Job_Description",
        "skills": "Skills_Required", "required_skills": "Skills_Required",
        "company name": "Company", "company": "Company",
        "location": "Location", "salary": "Salary_USD",
    }
    df.rename(columns={c: col_map[c.lower()] for c in df.columns if c.lower() in col_map}, inplace=True)

    if "skills_list" not in df.columns and "Skills_Required" in df.columns:
        df["skills_list"] = df["Skills_Required"].apply(
            lambda s: json.dumps([x.strip() for x in str(s).split(",") if x.strip()])
        )
    return df


def _load_synthetic_resumes() -> pd.DataFrame:
    if SYNTH_RESUME_CSV.exists():
        return pd.read_csv(SYNTH_RESUME_CSV, encoding="utf-8")
    raise FileNotFoundError(f"Synthetic resume dataset not found at {SYNTH_RESUME_CSV}. "
                            "Run scripts/generate_resume_dataset.py first.")


def _load_synthetic_jobs() -> pd.DataFrame:
    if SYNTH_JOB_CSV.exists():
        return pd.read_csv(SYNTH_JOB_CSV, encoding="utf-8")
    raise FileNotFoundError(f"Synthetic job dataset not found at {SYNTH_JOB_CSV}. "
                            "Run scripts/generate_job_dataset.py first.")


# ── Helpers ──────────────────────────────────────────────────────────────

def _find_csv(directory: str) -> Optional[Path]:
    """Find the first CSV file in a directory tree."""
    for p in Path(directory).rglob("*.csv"):
        return p
    return None


def _parse_skills_field(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("["):
            try:
                return json.loads(val)
            except json.JSONDecodeError:
                pass
        return [s.strip() for s in val.split(",") if s.strip()]
    return []


SKILL_KEYWORDS = [
    "Python","Java","JavaScript","TypeScript","C++","C#","Go","Rust","Ruby","PHP","Swift","Kotlin",
    "React","Angular","Vue","Node.js","Django","FastAPI","Flask","Spring","Laravel",
    "TensorFlow","PyTorch","scikit-learn","Pandas","NumPy","Keras","Spark","Hadoop",
    "AWS","Azure","GCP","Docker","Kubernetes","Terraform","Ansible","Jenkins","GitHub Actions",
    "SQL","PostgreSQL","MySQL","MongoDB","Redis","Elasticsearch","Cassandra","DynamoDB",
    "Machine Learning","Deep Learning","NLP","Computer Vision","MLOps","Data Engineering",
    "Git","GitHub","JIRA","Agile","Scrum","Linux","Bash","PowerShell","REST APIs","GraphQL",
    "Kafka","RabbitMQ","Celery","Airflow","dbt","Snowflake","BigQuery","Tableau","Power BI",
]


def _extract_skills_regex(text: str) -> list:
    found = []
    for skill in SKILL_KEYWORDS:
        if re.search(rf'\b{re.escape(skill)}\b', text, re.IGNORECASE):
            found.append(skill)
    return found


def _extract_experience_years(text: str) -> int:
    match = re.search(r'(\d+)\+?\s*years?', str(text), re.IGNORECASE)
    return int(match.group(1)) if match else 0
