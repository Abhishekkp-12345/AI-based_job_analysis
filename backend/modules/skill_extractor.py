"""
Skill Extraction Module
Uses Claude API to extract and normalize skills from resume and JD text.
"""
import os
import json
import re
import httpx

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = "claude-haiku-4-5"

SKILL_NORMALIZATION = {
    "js": "JavaScript", "ts": "TypeScript", "py": "Python",
    "ml": "Machine Learning", "dl": "Deep Learning", "nlp": "NLP",
    "k8s": "Kubernetes", "tf": "TensorFlow", "cv": "Computer Vision",
    "oop": "Object-Oriented Programming", "ci/cd": "CI/CD",
    "restful": "REST APIs", "rest api": "REST APIs",
    "node": "Node.js", "nodejs": "Node.js",
    "react.js": "React", "reactjs": "React",
    "vue.js": "Vue.js", "vuejs": "Vue.js",
    "postgres": "PostgreSQL", "mongo": "MongoDB",
    "aws lambda": "AWS Lambda", "gcp": "Google Cloud Platform",
    "azure devops": "Azure DevOps",
}

def normalize_skill(skill: str) -> str:
    lower = skill.lower().strip()
    return SKILL_NORMALIZATION.get(lower, skill.strip())

def extract_skills(text: str, context: str = "resume") -> dict:
    """
    Returns:
    {
        "technical_skills": [...],
        "tools_technologies": [...],
        "soft_skills": [...],
        "experience_years": int,
        "domains": [...]
    }
    """
    prompt = _build_prompt(text, context)
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    
    if not api_key:
        # Fallback: regex-based extraction
        return _fallback_extraction(text)

    try:
        response = httpx.post(
            CLAUDE_API_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": CLAUDE_MODEL,
                "max_tokens": 1500,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        response.raise_for_status()
        raw = response.json()["content"][0]["text"]
        data = _parse_json_response(raw)
        # Normalize
        data["technical_skills"] = [normalize_skill(s) for s in data.get("technical_skills", [])]
        data["tools_technologies"] = [normalize_skill(s) for s in data.get("tools_technologies", [])]
        return data
    except Exception as e:
        print(f"Claude API error: {e}. Using fallback extraction.")
        return _fallback_extraction(text)


def _build_prompt(text: str, context: str) -> str:
    role = "resume" if context == "resume" else "job description"
    return f"""Analyze this {role} and extract structured skill information.

TEXT:
{text[:4000]}

Return ONLY a valid JSON object with this exact structure:
{{
  "technical_skills": ["list of technical/programming skills"],
  "tools_technologies": ["list of tools, frameworks, platforms"],
  "soft_skills": ["communication", "leadership", etc.],
  "experience_years": <integer, 0 if unknown>,
  "domains": ["e.g. Web Development", "Data Science", "DevOps"]
}}

Rules:
- Normalize skill names (e.g. JS → JavaScript, k8s → Kubernetes)
- Include only explicitly mentioned or clearly implied skills
- Do NOT hallucinate skills not present in the text
- Return raw JSON only, no markdown fences"""


def _parse_json_response(raw: str) -> dict:
    # Strip markdown fences if present
    clean = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        # Try to extract JSON block
        match = re.search(r'\{.*\}', clean, re.DOTALL)
        if match:
            return json.loads(match.group())
        return _empty_skills()


def _fallback_extraction(text: str) -> dict:
    """Simple regex fallback when API is unavailable."""
    tech_keywords = [
        "Python", "JavaScript", "TypeScript", "Java", "C++", "C#", "Go", "Rust", "Ruby", "PHP",
        "React", "Angular", "Vue", "Node.js", "Django", "FastAPI", "Flask", "Spring",
        "TensorFlow", "PyTorch", "scikit-learn", "Pandas", "NumPy",
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
        "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch",
        "Git", "GitHub", "GitLab", "Jenkins", "CI/CD",
        "REST", "GraphQL", "gRPC", "Kafka", "RabbitMQ",
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
        "Linux", "Bash", "PowerShell",
    ]
    found = [k for k in tech_keywords if re.search(rf'\b{re.escape(k)}\b', text, re.IGNORECASE)]
    years_match = re.search(r'(\d+)\+?\s*years?', text, re.IGNORECASE)
    return {
        "technical_skills": found[:15],
        "tools_technologies": [],
        "soft_skills": [],
        "experience_years": int(years_match.group(1)) if years_match else 0,
        "domains": [],
    }


def _empty_skills() -> dict:
    return {
        "technical_skills": [],
        "tools_technologies": [],
        "soft_skills": [],
        "experience_years": 0,
        "domains": [],
    }
