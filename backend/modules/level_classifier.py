"""
User Level Classifier Module
Classifies user as Beginner / Intermediate / Advanced based on experience and skill depth.
"""
import re

ADVANCED_SIGNALS = [
    "architect", "principal", "staff engineer", "lead", "senior", "manager",
    "director", "vp", "head of", "founder", "cto", "chief",
]
INTERMEDIATE_SIGNALS = [
    "mid-level", "mid level", "software engineer", "developer", "analyst",
    "specialist", "consultant", "engineer ii", "engineer 2",
]
ADVANCED_SKILLS = [
    "system design", "distributed systems", "kubernetes", "terraform",
    "machine learning", "deep learning", "llm", "reinforcement learning",
    "microservices", "event-driven", "data engineering", "mlops",
]


def classify_level(resume_text: str, resume_skills: dict) -> dict:
    text_lower = resume_text.lower()
    years = resume_skills.get("experience_years", 0)
    skills_count = len(
        resume_skills.get("technical_skills", []) +
        resume_skills.get("tools_technologies", [])
    )

    # Heuristic scoring
    score = 0

    # Years of experience
    if years >= 7:
        score += 3
    elif years >= 3:
        score += 2
    elif years >= 1:
        score += 1

    # Title signals
    if any(sig in text_lower for sig in ADVANCED_SIGNALS):
        score += 3
    elif any(sig in text_lower for sig in INTERMEDIATE_SIGNALS):
        score += 1

    # Skill breadth
    if skills_count >= 15:
        score += 2
    elif skills_count >= 7:
        score += 1

    # Advanced skill presence
    all_skills_lower = [s.lower() for s in
        resume_skills.get("technical_skills", []) +
        resume_skills.get("tools_technologies", [])
    ]
    adv_count = sum(1 for s in ADVANCED_SKILLS if any(s in sk for sk in all_skills_lower))
    score += min(adv_count, 3)

    # Classify
    if score >= 7:
        level = "Advanced"
        description = "Strong technical foundation with senior-level expertise."
        learning_pace = "fast"
    elif score >= 3:
        level = "Intermediate"
        description = "Solid core skills; ready to tackle complex topics."
        learning_pace = "moderate"
    else:
        level = "Beginner"
        description = "Early-career profile; foundational learning recommended."
        learning_pace = "slow"

    return {
        "level": level,
        "score": score,
        "description": description,
        "experience_years": years,
        "skills_count": skills_count,
        "learning_pace": learning_pace,
    }
