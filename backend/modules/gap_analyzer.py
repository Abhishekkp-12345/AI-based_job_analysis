"""
Skill Gap Analyzer Module
Compares resume skills with JD requirements using fuzzy/embedding matching.
"""
from difflib import SequenceMatcher
import os

def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def _best_match(skill: str, candidates: list, threshold: float = 0.75) -> tuple:
    """Returns (best_candidate, score) or (None, 0)"""
    best, best_score = None, 0.0
    for c in candidates:
        score = _similarity(skill, c)
        if score > best_score:
            best, best_score = c, score
    if best_score >= threshold:
        return best, best_score
    return None, 0.0

def _embed_match(skill: str, candidates: list) -> tuple:
    """Try sentence-transformer based matching if available."""
    try:
        from sentence_transformers import SentenceTransformer, util
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        if not candidates:
            return None, 0.0
        emb_skill = _model.encode(skill, convert_to_tensor=True)
        emb_cands = _model.encode(candidates, convert_to_tensor=True)
        scores = util.cos_sim(emb_skill, emb_cands)[0]
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])
        if best_score >= 0.72:
            return candidates[best_idx], best_score
    except ImportError:
        pass
    return None, 0.0

def analyze_gaps(resume_skills: dict, jd_skills: dict) -> dict:
    """
    Returns gap report:
    {
        "matched": [{"jd_skill": ..., "resume_skill": ..., "score": ...}],
        "missing": [{"skill": ..., "category": ..., "priority": "high/medium/low"}],
        "weak": [...],
        "match_percent": float,
        "total_jd_skills": int,
    }
    """
    jd_all = list(set(
        jd_skills.get("technical_skills", []) +
        jd_skills.get("tools_technologies", [])
    ))
    resume_all = list(set(
        resume_skills.get("technical_skills", []) +
        resume_skills.get("tools_technologies", [])
    ))

    matched = []
    missing = []
    weak = []

    for jd_skill in jd_all:
        # Try embedding match first, fall back to fuzzy
        res_match, embed_score = _embed_match(jd_skill, resume_all)
        if res_match and embed_score >= 0.72:
            matched.append({"jd_skill": jd_skill, "resume_skill": res_match, "score": round(embed_score, 3)})
            continue
        # Fuzzy fallback
        res_match, fuzz_score = _best_match(jd_skill, resume_all, threshold=0.75)
        if res_match:
            if fuzz_score >= 0.90:
                matched.append({"jd_skill": jd_skill, "resume_skill": res_match, "score": round(fuzz_score, 3)})
            else:
                weak.append({"jd_skill": jd_skill, "resume_skill": res_match, "score": round(fuzz_score, 3)})
        else:
            # Determine priority: tech skills = high, tools = medium
            cat = "technical" if jd_skill in jd_skills.get("technical_skills", []) else "tool"
            priority = "high" if cat == "technical" else "medium"
            missing.append({"skill": jd_skill, "category": cat, "priority": priority})

    match_pct = round(len(matched) / max(len(jd_all), 1) * 100, 1)

    return {
        "matched": matched,
        "missing": missing,
        "weak": weak,
        "match_percent": match_pct,
        "total_jd_skills": len(jd_all),
        "total_resume_skills": len(resume_all),
    }
