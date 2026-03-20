from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import tempfile, os, json
from modules.parser import extract_text
from modules.skill_extractor import extract_skills
from modules.gap_analyzer import analyze_gaps
from modules.level_classifier import classify_level
from modules.roadmap_generator import generate_roadmap

app = FastAPI(title="AI-Adaptive Onboarding Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "service": "AI-Adaptive Onboarding Engine"}


@app.post("/extract-text")
async def extract_text_endpoint(file: UploadFile = File(...)):
    try:
        suffix = os.path.splitext(file.filename or "file.txt")[1] or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        text = extract_text(tmp_path)
        os.unlink(tmp_path)
        return {"text": text, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-text")
async def analyze_text(
    resume_text: str = Form(...),
    jd_text: str = Form(...),
):
    try:
        resume_skills = extract_skills(resume_text, context="resume")
        jd_skills = extract_skills(jd_text, context="jd")
        gap_report = analyze_gaps(resume_skills, jd_skills)
        level = classify_level(resume_text, resume_skills)
        roadmap = generate_roadmap(gap_report, level, resume_skills, jd_skills)

        return {
            "status": "success",
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "gap_report": gap_report,
            "user_level": level,
            "roadmap": roadmap,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze")
async def analyze(
    resume: UploadFile = File(...),
    job_description: UploadFile = File(...),
):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(resume.filename)[1]) as rf:
            rf.write(await resume.read())
            resume_path = rf.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(job_description.filename)[1]) as jf:
            jf.write(await job_description.read())
            jd_path = jf.name

        resume_text = extract_text(resume_path)
        jd_text = extract_text(jd_path)
        resume_skills = extract_skills(resume_text, context="resume")
        jd_skills = extract_skills(jd_text, context="jd")
        gap_report = analyze_gaps(resume_skills, jd_skills)
        level = classify_level(resume_text, resume_skills)
        roadmap = generate_roadmap(gap_report, level, resume_skills, jd_skills)

        os.unlink(resume_path)
        os.unlink(jd_path)

        return {
            "status": "success",
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "gap_report": gap_report,
            "user_level": level,
            "roadmap": roadmap,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/youtube-suggestions")
async def youtube_suggestions(payload: dict):
    try:
        import httpx, re, json as jsonlib

        api_key = os.getenv("ANTHROPIC_API_KEY", "") or payload.get("api_key", "")
        missing_skills = payload.get("missing_skills", [])

        if not missing_skills:
            return {"suggestions": []}

        if not api_key:
            raise HTTPException(status_code=400, detail="No API key provided")

        prompt = f"""For each skill: {', '.join(missing_skills[:5])}

Return ONLY a JSON array like this:
[
  {{
    "skill": "React",
    "videos": [
      {{
        "title": "React JS Full Course for Beginners",
        "channel": "freeCodeCamp",
        "url": "https://www.youtube.com/watch?v=CgkZ7MvWUAA",
        "duration": "11:55:27",
        "level": "Beginner",
        "description": "Complete React course from scratch",
        "views": "3.2M"
      }},
      {{
        "title": "React in 100 Seconds",
        "channel": "Fireship",
        "url": "https://www.youtube.com/watch?v=Tn6-PIqc4UM",
        "duration": "2:07",
        "level": "Beginner",
        "description": "Quick React overview",
        "views": "1.8M"
      }}
    ]
  }}
]

Rules:
- 2 videos per skill
- Use real channels: freeCodeCamp, Fireship, Traversy Media, Academind, Tech With Tim
- Return ONLY valid JSON array, no markdown, no explanation"""

        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-haiku-4-5",
                "max_tokens": 2000,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )

        data = response.json()

        # Check for API errors
        if "error" in data:
            raise HTTPException(status_code=400, detail=str(data["error"]))

        if "content" not in data or not data["content"]:
            raise HTTPException(status_code=500, detail="Empty response from Claude")

        raw = data["content"][0]["text"]
        clean = raw.replace("```json", "").replace("```", "").strip()
        match = re.search(r'\[.*\]', clean, re.DOTALL)
        suggestions = jsonlib.loads(match.group() if match else "[]")
        return {"suggestions": suggestions}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))