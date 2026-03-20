"""
Adaptive Learning Path Generator Module
Uses Claude API to produce a structured, dependency-ordered learning roadmap.
"""
import os
import json
import re
import httpx

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = "claude-haiku-4-5"

# Skill dependency graph (simplified)
DEPENDENCY_MAP = {
    "React": ["JavaScript", "HTML", "CSS"],
    "Angular": ["JavaScript", "TypeScript", "HTML"],
    "Vue.js": ["JavaScript", "HTML", "CSS"],
    "Node.js": ["JavaScript"],
    "TypeScript": ["JavaScript"],
    "Django": ["Python"],
    "FastAPI": ["Python", "REST APIs"],
    "TensorFlow": ["Python", "Machine Learning"],
    "PyTorch": ["Python", "Machine Learning"],
    "Kubernetes": ["Docker", "Linux"],
    "Terraform": ["Cloud Computing", "Linux"],
    "AWS": ["Cloud Computing", "Linux"],
    "Docker": ["Linux"],
    "PostgreSQL": ["SQL"],
    "MongoDB": ["NoSQL Basics"],
    "Kafka": ["System Design", "Distributed Systems"],
    "GraphQL": ["REST APIs", "JavaScript"],
}

def generate_roadmap(gap_report: dict, level: dict, resume_skills: dict, jd_skills: dict) -> dict:
    """Generate a personalized, dependency-ordered learning roadmap."""
    missing_skills = [g["skill"] for g in gap_report.get("missing", [])]
    weak_skills = [g["jd_skill"] for g in gap_report.get("weak", [])]
    user_level = level.get("level", "Beginner")
    domains = list(set(
        resume_skills.get("domains", []) + jd_skills.get("domains", [])
    ))

    api_key = os.getenv("ANTHROPIC_API_KEY", "")

    if api_key and (missing_skills or weak_skills):
        try:
            return _generate_with_claude(
                missing_skills, weak_skills, user_level,
                domains, gap_report, level, api_key
            )
        except Exception as e:
            print(f"Roadmap Claude API error: {e}. Using fallback.")

    return _generate_fallback(missing_skills, weak_skills, user_level, level)


def _generate_with_claude(missing, weak, user_level, domains, gap_report, level, api_key):
    prompt = f"""You are an expert learning path designer. Create a personalized, dependency-ordered learning roadmap.

USER PROFILE:
- Level: {user_level}
- Experience: {level.get('experience_years', 0)} years
- Learning pace: {level.get('learning_pace', 'moderate')}
- Domains: {', '.join(domains) or 'General Software Engineering'}

SKILLS TO LEARN (Missing from resume, required in job):
{json.dumps(missing, indent=2)}

SKILLS TO STRENGTHEN (Present but weak):
{json.dumps(weak, indent=2)}

SKILL MATCH RATE: {gap_report.get('match_percent', 0)}%

Generate a structured learning roadmap as a JSON object:
{{
  "phases": [
    {{
      "phase_number": 1,
      "phase_name": "Foundation",
      "duration_weeks": 2,
      "description": "...",
      "modules": [
        {{
          "id": "m1",
          "skill": "Python",
          "type": "missing|weak|prerequisite",
          "priority": "high|medium|low",
          "subtopics": ["Variables & Types", "Functions", "OOP"],
          "resources": [
            {{"title": "Python.org Official Docs", "url": "https://docs.python.org", "type": "documentation"}},
            {{"title": "Python Crash Course", "url": "https://nostarch.com/pythoncrashcourse3e", "type": "book"}}
          ],
          "estimated_hours": 20,
          "reasoning": "Python is missing from resume but required in JD as the primary backend language.",
          "dependencies": []
        }}
      ]
    }}
  ],
  "total_duration_weeks": 12,
  "total_hours": 120,
  "graph_nodes": [
    {{"id": "Python", "phase": 1, "deps": []}}
  ],
  "summary": "Brief personalized summary of the roadmap."
}}

Rules:
- Order phases: Prerequisites → Basics → Intermediate → Advanced
- Include reasoning for EVERY module explaining WHY it's added
- Suggest realistic free and paid resources (books, docs, courses)
- Adapt difficulty to user level ({user_level})
- Phases should be logically named (e.g., "Foundation", "Core Skills", "Advanced Mastery")
- Return ONLY valid JSON, no markdown"""

    response = httpx.post(
        CLAUDE_API_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": CLAUDE_MODEL,
            "max_tokens": 4000,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=90,
    )
    response.raise_for_status()
    raw = response.json()["content"][0]["text"]
    clean = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', clean, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise ValueError("Could not parse roadmap JSON from Claude response")


def _generate_fallback(missing: list, weak: list, user_level: str, level: dict) -> dict:
    """Rule-based fallback roadmap."""
    pace_multiplier = {"slow": 1.5, "moderate": 1.0, "fast": 0.7}.get(
        level.get("learning_pace", "moderate"), 1.0
    )

    # Sort by dependency order
    ordered = _topological_sort(missing + weak)

    phases = []
    all_modules = []
    phase_size = 3

    for i, chunk_start in enumerate(range(0, len(ordered), phase_size)):
        chunk = ordered[chunk_start:chunk_start + phase_size]
        phase_num = i + 1
        phase_names = ["Foundation", "Core Skills", "Intermediate Mastery", "Advanced Techniques", "Expert Level"]
        pname = phase_names[min(i, len(phase_names) - 1)]

        modules = []
        for skill in chunk:
            deps = DEPENDENCY_MAP.get(skill, [])
            is_missing = skill in missing
            hours = int(15 * pace_multiplier) if user_level == "Beginner" else int(10 * pace_multiplier)
            modules.append({
                "id": f"m{chunk_start + chunk.index(skill) + 1}",
                "skill": skill,
                "type": "missing" if is_missing else "weak",
                "priority": "high" if is_missing else "medium",
                "subtopics": _default_subtopics(skill),
                "resources": _default_resources(skill),
                "estimated_hours": hours,
                "reasoning": f"{'Missing from resume but required in JD' if is_missing else 'Present but needs strengthening'}. Essential for the target role.",
                "dependencies": [d for d in deps if d in ordered],
            })
            all_modules.append(skill)

        weeks = max(1, int(len(chunk) * 1.5 * pace_multiplier))
        phases.append({
            "phase_number": phase_num,
            "phase_name": pname,
            "duration_weeks": weeks,
            "description": f"Focus on {', '.join(chunk)}.",
            "modules": modules,
        })

    total_weeks = sum(p["duration_weeks"] for p in phases)
    total_hours = sum(
        m["estimated_hours"]
        for p in phases for m in p["modules"]
    )

    return {
        "phases": phases,
        "total_duration_weeks": total_weeks,
        "total_hours": total_hours,
        "graph_nodes": [
            {"id": s, "phase": i + 1, "deps": DEPENDENCY_MAP.get(s, [])}
            for i, s in enumerate(ordered)
        ],
        "summary": f"Personalized {user_level.lower()}-level roadmap covering {len(ordered)} skills over ~{total_weeks} weeks.",
    }


def _topological_sort(skills: list) -> list:
    """Sort skills by dependency order."""
    visited = set()
    result = []

    def visit(skill):
        if skill in visited:
            return
        visited.add(skill)
        for dep in DEPENDENCY_MAP.get(skill, []):
            if dep not in visited and dep in skills:
                visit(dep)
        result.append(skill)

    for s in skills:
        visit(s)
    return result


def _default_subtopics(skill: str) -> list:
    defaults = {
        "Python": ["Syntax & Types", "Functions & Modules", "OOP", "Error Handling", "File I/O"],
        "JavaScript": ["ES6+", "DOM Manipulation", "Async/Await", "Modules", "Closures"],
        "React": ["Components & Props", "State & Hooks", "Routing", "Context API", "Performance"],
        "Docker": ["Images & Containers", "Dockerfile", "Compose", "Networking", "Volumes"],
        "Kubernetes": ["Pods & Services", "Deployments", "ConfigMaps", "Ingress", "Helm"],
        "AWS": ["IAM", "EC2 & S3", "Lambda", "RDS", "CloudFormation"],
        "SQL": ["SELECT & JOINs", "Aggregations", "Indexes", "Transactions", "Query Optimization"],
        "Machine Learning": ["Supervised Learning", "Unsupervised Learning", "Model Evaluation", "Feature Engineering", "Deployment"],
    }
    return defaults.get(skill, [f"{skill} Basics", f"{skill} Core Concepts", f"Advanced {skill}", "Best Practices"])


def _default_resources(skill: str) -> list:
    resources_map = {
        "Python": [
            {"title": "Python Official Docs", "url": "https://docs.python.org/3/", "type": "documentation"},
            {"title": "Real Python", "url": "https://realpython.com", "type": "tutorial"},
        ],
        "JavaScript": [
            {"title": "MDN Web Docs", "url": "https://developer.mozilla.org/en-US/docs/Web/JavaScript", "type": "documentation"},
            {"title": "javascript.info", "url": "https://javascript.info", "type": "tutorial"},
        ],
        "React": [
            {"title": "React Official Docs", "url": "https://react.dev", "type": "documentation"},
            {"title": "Scrimba React Course", "url": "https://scrimba.com/learn/learnreact", "type": "course"},
        ],
        "Docker": [
            {"title": "Docker Docs", "url": "https://docs.docker.com", "type": "documentation"},
            {"title": "Play with Docker", "url": "https://labs.play-with-docker.com", "type": "interactive"},
        ],
        "AWS": [
            {"title": "AWS Free Tier", "url": "https://aws.amazon.com/free/", "type": "platform"},
            {"title": "AWS Skill Builder", "url": "https://explore.skillbuilder.aws", "type": "course"},
        ],
        "Machine Learning": [
            {"title": "fast.ai", "url": "https://course.fast.ai", "type": "course"},
            {"title": "Scikit-learn Docs", "url": "https://scikit-learn.org/stable/", "type": "documentation"},
        ],
    }
    return resources_map.get(skill, [
        {"title": f"{skill} Official Documentation", "url": f"https://www.google.com/search?q={skill}+documentation", "type": "documentation"},
        {"title": f"{skill} on freeCodeCamp", "url": f"https://www.freecodecamp.org/news/tag/{skill.lower().replace(' ', '-')}/", "type": "tutorial"},
    ])
