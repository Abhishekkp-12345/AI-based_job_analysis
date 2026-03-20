#!/usr/bin/env python3
"""
kaggle_setup.py
===============
Downloads both Kaggle datasets and preprocesses them into the
standard format used by the AI-Adaptive Onboarding Engine.

Run once:
    python kaggle_setup.py

Requirements:
    pip install kagglehub pandas
    # Set Kaggle API credentials:
    # Option A: Environment variables
    #   KAGGLE_USERNAME=your_username
    #   KAGGLE_KEY=your_api_key
    # Option B: ~/.kaggle/kaggle.json
    #   {"username":"...","key":"..."}
"""

import os
import sys
import json
import shutil
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
RAW_DIR  = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ─── Dataset identifiers ────────────────────────────────────────────────────────
RESUME_DATASET  = "snehaanbhawal/resume-dataset"
JD_DATASET      = "ravindrasinghrana/job-description-dataset"

# ─── Alternative JD datasets (fallback order) ────────────────────────────────────
ALT_JD_DATASETS = [
    "ravindrasinghrana/job-description-dataset",
    "promptcloud/jobs-on-naukricom",
    "madhab/jobposts",
]


def check_kaggle_credentials() -> bool:
    """Verify Kaggle API credentials are set."""
    # Check env vars
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        logger.info("✅ Kaggle credentials found in environment variables")
        return True
    # Check ~/.kaggle/kaggle.json
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        logger.info(f"✅ Kaggle credentials found at {kaggle_json}")
        return True
    logger.error(
        "❌ Kaggle credentials not found!\n"
        "  Option A: Set environment variables:\n"
        "    export KAGGLE_USERNAME=your_username\n"
        "    export KAGGLE_KEY=your_api_key\n\n"
        "  Option B: Create ~/.kaggle/kaggle.json:\n"
        '    {"username":"your_username","key":"your_api_key"}\n\n'
        "  Get your API key at: https://www.kaggle.com/account"
    )
    return False


def download_resume_dataset() -> Path:
    """Download snehaanbhawal/resume-dataset and return path to CSV."""
    logger.info(f"⬇️  Downloading resume dataset: {RESUME_DATASET}")
    try:
        import kagglehub
        path = kagglehub.dataset_download(RESUME_DATASET)
        logger.info(f"📁 Downloaded to: {path}")
        # Find CSV
        for csv_file in Path(path).rglob("*.csv"):
            dest = RAW_DIR / "Resume.csv"
            shutil.copy(csv_file, dest)
            logger.info(f"✅ Copied to {dest}")
            return dest
        raise FileNotFoundError("No CSV found in downloaded dataset")
    except Exception as e:
        logger.error(f"Failed to download resume dataset: {e}")
        raise


def download_jd_dataset() -> Path:
    """Download job description dataset and return path to CSV."""
    import kagglehub
    for dataset_id in ALT_JD_DATASETS:
        try:
            logger.info(f"⬇️  Downloading JD dataset: {dataset_id}")
            path = kagglehub.dataset_download(dataset_id)
            for csv_file in Path(path).rglob("*.csv"):
                dest = RAW_DIR / "job_descriptions.csv"
                shutil.copy(csv_file, dest)
                logger.info(f"✅ Copied to {dest}")
                return dest
        except Exception as e:
            logger.warning(f"  {dataset_id} failed: {e}. Trying next...")
    raise RuntimeError("All JD dataset downloads failed")


def preprocess_resume_csv(path: Path) -> pd.DataFrame:
    """Normalize Kaggle resume CSV to standard schema."""
    logger.info(f"🔧 Preprocessing resume CSV: {path}")
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    logger.info(f"   Raw columns: {list(df.columns)}")
    logger.info(f"   Raw shape:   {df.shape}")

    # Rename to standard schema
    rename_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl in ("resume_str", "resume", "resume_text", "text"):
            rename_map[col] = "Resume_str"
        elif cl in ("category", "label", "job_category", "industry"):
            rename_map[col] = "Category"
        elif cl in ("id", "resume_id", "index"):
            rename_map[col] = "ID"
    df.rename(columns=rename_map, inplace=True)

    # Ensure required columns exist
    if "Resume_str" not in df.columns:
        # Try concatenating all text columns
        text_cols = [c for c in df.columns if df[c].dtype == object and c not in ("ID",)]
        df["Resume_str"] = df[text_cols].fillna("").agg(" ".join, axis=1)

    if "Category" not in df.columns:
        df["Category"] = "Unknown"

    if "ID" not in df.columns:
        df["ID"] = range(1, len(df) + 1)

    # Extract skills + experience
    from dataset_loader import _extract_skills_regex, _extract_experience_years
    logger.info("   Extracting skills from resume texts (this may take a minute)...")
    df["skills_extracted"] = df["Resume_str"].apply(
        lambda t: json.dumps(_extract_skills_regex(str(t)[:3000]))
    )
    df["experience_years"] = df["Resume_str"].apply(
        lambda t: _extract_experience_years(str(t))
    )

    # Save processed version
    out = RAW_DIR / "Resume_processed.csv"
    df.to_csv(out, index=False)
    logger.info(f"✅ Preprocessed resumes saved: {out} ({len(df):,} rows, {df['Category'].nunique()} categories)")
    return df


def preprocess_jd_csv(path: Path) -> pd.DataFrame:
    """Normalize JD CSV to standard schema."""
    logger.info(f"🔧 Preprocessing JD CSV: {path}")
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    logger.info(f"   Raw columns: {list(df.columns)}")
    logger.info(f"   Raw shape:   {df.shape}")

    # Normalize column names
    rename_map = {}
    for col in df.columns:
        cl = col.lower().strip().replace(" ", "_")
        if cl in ("job_title", "jobtitle", "title", "position"):
            rename_map[col] = "Job_Title"
        elif cl in ("job_description", "description", "jobdescription", "job_desc"):
            rename_map[col] = "Job_Description"
        elif cl in ("company", "company_name", "employer"):
            rename_map[col] = "Company"
        elif cl in ("location", "city", "job_location"):
            rename_map[col] = "Location"
        elif cl in ("salary", "salary_range", "salary_usd", "pay"):
            rename_map[col] = "Salary_USD"
        elif cl in ("skills", "required_skills", "skills_required", "key_skills"):
            rename_map[col] = "Skills_Required"
    df.rename(columns=rename_map, inplace=True)

    if "Job_Title" not in df.columns:
        df["Job_Title"] = "Unknown"
    if "Job_Description" not in df.columns:
        text_cols = [c for c in df.columns if df[c].dtype == object]
        df["Job_Description"] = df[text_cols[:2]].fillna("").agg(" ".join, axis=1) if text_cols else ""

    if "skills_list" not in df.columns and "Skills_Required" in df.columns:
        df["skills_list"] = df["Skills_Required"].apply(
            lambda s: json.dumps([x.strip() for x in str(s).split(",") if x.strip() and x != "nan"])
        )

    if "Job_ID" not in df.columns:
        df["Job_ID"] = range(1, len(df) + 1)

    out = RAW_DIR / "job_descriptions_processed.csv"
    df.to_csv(out, index=False)
    logger.info(f"✅ Preprocessed JDs saved: {out} ({len(df):,} rows, {df['Job_Title'].nunique()} titles)")
    return df


def print_dataset_summary(resume_df: pd.DataFrame, jd_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("  📦  DATASET DOWNLOAD COMPLETE")
    print("=" * 60)
    print(f"\n📄 Resume Dataset:")
    print(f"   Rows:       {len(resume_df):,}")
    print(f"   Categories: {resume_df['Category'].nunique()}")
    print(f"   Top categories: {', '.join(resume_df['Category'].value_counts().head(5).index.tolist())}")

    print(f"\n💼 Job Description Dataset:")
    print(f"   Rows:        {len(jd_df):,}")
    print(f"   Job Titles:  {jd_df['Job_Title'].nunique()}")
    print(f"   Top titles:  {', '.join(jd_df['Job_Title'].value_counts().head(5).index.tolist())}")

    print(f"\n📁 Files saved to: {RAW_DIR}")
    print("\n✅ You can now run the full application with real Kaggle data!")
    print("   Run: python dataset_analytics.py")
    print("   Or:  uvicorn main:app --reload  (in backend/)")


def main():
    print("🚀 Kaggle Dataset Setup for AI-Adaptive Onboarding Engine")
    print("=" * 60)

    if not check_kaggle_credentials():
        print("\n💡 To use synthetic data instead, run:")
        print("   python dataset_analytics.py")
        print("   (It will use pre-generated synthetic datasets automatically)")
        sys.exit(1)

    try:
        resume_path = download_resume_dataset()
        resume_df   = preprocess_resume_csv(resume_path)
    except Exception as e:
        logger.error(f"Resume dataset failed: {e}")
        logger.info("Falling back to synthetic resume data...")
        resume_df = pd.read_csv(BASE_DIR / "data" / "synthetic" / "resume_dataset.csv")

    try:
        jd_path = download_jd_dataset()
        jd_df   = preprocess_jd_csv(jd_path)
    except Exception as e:
        logger.error(f"JD dataset failed: {e}")
        logger.info("Falling back to synthetic JD data...")
        jd_df = pd.read_csv(BASE_DIR / "data" / "synthetic" / "job_descriptions_dataset.csv")

    print_dataset_summary(resume_df, jd_df)


if __name__ == "__main__":
    main()
