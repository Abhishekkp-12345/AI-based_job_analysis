# 🧠 AI-Adaptive Onboarding Engine
### Complete Full-Stack AI Learning Roadmap Generator

> Upload your resume + job description → Get a personalized, dependency-ordered learning roadmap with skill gap analysis, YouTube video suggestions, PDF export, and an AI chatbot coach.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 Resume Parsing | PDF, DOCX, TXT extraction |
| 🎯 Skill Extraction | Claude AI + normalization |
| 📊 Gap Analysis | Embedding + fuzzy matching |
| 🏆 Level Classification | Beginner / Intermediate / Advanced |
| 🗺️ Adaptive Roadmap | Dependency-ordered phases |
| 💡 Reasoning Traces | Why each skill is in the path |
| 🔗 Dependency Graph | Animated SVG skill graph |
| ▶ YouTube Suggestions | Real video recommendations per skill |
| 📥 PDF Download | Print-optimized export |
| 🖨️ Print Roadmap | Formatted print dialog |
| { } JSON Export | Raw data download |
| 📝 Text Copy | Paste into Notion/Obsidian |
| ✅ Progress Tracker | Mark modules complete |
| 🤖 AI Chatbot | Context-aware coaching |
| 🌙 Dark Animated UI | Particles, orbs, animated grid |
| 📦 Kaggle Datasets | Resume + JD dataset integration |

---

## 🚀 Quick Start

### Option A: Open `frontend/index.html` directly in browser
No installation needed. Uses Claude API directly from browser.

1. Open `frontend/index.html` in Chrome/Firefox/Safari
2. Click **⚡ Load Sample** on both cards  
3. Click **✦ Generate My Personalized Roadmap**
4. Explore tabs: Roadmap · Skill Gaps · Profile · Graph · ▶ YouTube
5. Click **📥 Export / Print** to download PDF or print

### Option B: Full Backend (for file uploads)
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
cd backend && uvicorn main:app --reload
```

---

## 📁 Project Structure

```
AI-Adaptive-Onboarding-Engine/
│
├── frontend/
│   └── index.html              ← Full SPA: animated UI, PDF export, YouTube tab
│
├── backend/
│   ├── main.py                 ← FastAPI app
│   └── modules/
│       ├── parser.py           ← PDF/DOCX/TXT text extraction
│       ├── skill_extractor.py  ← Claude AI skill normalization
│       ├── gap_analyzer.py     ← Embedding + fuzzy gap analysis
│       ├── level_classifier.py ← Beginner/Intermediate/Advanced
│       ├── roadmap_generator.py← Topological roadmap generation
│       └── pdf_exporter.py     ← ReportLab PDF generation
│
├── dataset-integration/
│   ├── dataset_loader.py       ← Kaggle + synthetic data loader
│   ├── dataset_analytics.py    ← EDA + skill frequency analysis
│   ├── dataset_enricher.py     ← Roadmap enrichment with market data
│   ├── dataset_explorer.html   ← Dataset analytics dashboard
│   ├── kaggle_setup.py         ← One-time Kaggle download
│   ├── main_with_datasets.py   ← Extended FastAPI with dataset endpoints
│   ├── test_integration.py     ← 40-point test suite (all passing)
│   ├── scripts/
│   │   ├── generate_resume_dataset.py
│   │   └── generate_job_dataset.py
│   └── data/
│       ├── synthetic/          ← 300 resumes + 200 jobs (Kaggle schema)
│       └── processed/          ← Skill maps, gap reports, frequency CSVs
│
├── sample_inputs/
│   ├── sample_resume.txt
│   └── sample_job_description.txt
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📥 Export Options

| Option | How | Output |
|---|---|---|
| **PDF Download** | Click Export → PDF Download → Export Now | Print dialog → Save as PDF |
| **Print** | Click Export → Print → Export Now | System print dialog |
| **JSON** | Click Export → JSON File | `learning_roadmap.json` |
| **Text Copy** | Click Export → Text Copy | Copies to clipboard |

---

## ▶ YouTube Suggestions

The YouTube tab shows curated video recommendations for every skill in your roadmap:
- 2 videos per missing/weak skill
- Real channels: Traversy Media, Fireship, Academind, freeCodeCamp, etc.
- Filter by skill
- Click any card to open video on YouTube

---

## 🔌 API Endpoints

```
GET  /health
POST /analyze          (file upload)
POST /analyze-text     (plain text)
POST /export-pdf
GET  /dataset/stats
GET  /dataset/jobs/{title}
GET  /dataset/benchmark/{category}
POST /dataset/match-jobs
```

---

## 🧪 Tests

```bash
cd dataset-integration
python test_integration.py
# → 40/40 passed ✅
```

---

## ⚙️ Environment Variables

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-your-key-here   # Required
PORT=8000
KAGGLE_USERNAME=your_kaggle_username      # Optional
KAGGLE_KEY=your_kaggle_api_key           # Optional
```
