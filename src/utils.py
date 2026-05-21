import csv
import io
import re
from typing import List, Dict, Any
from src.nlp_processor import SKILL_KB


def highlight_keywords(text: str, keywords: List[str], color: str = "#ffff00") -> str:
    for kw in sorted(keywords, key=len, reverse=True):
        pattern = re.compile(r"(" + re.escape(kw) + r")", re.IGNORECASE)
        text = pattern.sub(r'<mark style="background-color: {};">\1</mark>'.format(color), text)
    return text


def export_to_csv(candidates: List[Dict[str, Any]]) -> bytes:
    output = io.StringIO()
    if not candidates:
        return b""
    fieldnames = [
        "rank", "name", "filename", "combined_score", "tfidf_score",
        "sentence_score", "skills_matched", "skills_missing",
        "experience_years", "education", "email", "phone",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for c in candidates:
        row = {
            "rank": c.get("rank", ""),
            "name": c.get("name", ""),
            "filename": c.get("filename", ""),
            "combined_score": c.get("combined_score", 0),
            "tfidf_score": c.get("tfidf_score", 0),
            "sentence_score": c.get("sentence_score", 0),
            "skills_matched": ", ".join(c.get("skills_matched", [])),
            "skills_missing": ", ".join(c.get("skills_missing", [])),
            "experience_years": c.get("experience_years", 0),
            "education": "; ".join(c.get("education", [])),
            "email": c.get("email", ""),
            "phone": c.get("phone", ""),
        }
        writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")


def generate_summary_stats(candidates: List[Dict]) -> Dict:
    if not candidates:
        return {}
    scores = [c.get("combined_score", 0) for c in candidates]
    exps = [c.get("experience_years", 0) for c in candidates]
    all_matched = set()
    for c in candidates:
        all_matched.update(c.get("skills_matched", []))
    return {
        "total_candidates": len(candidates),
        "avg_score": round(sum(scores) / len(scores), 3),
        "max_score": round(max(scores), 3),
        "min_score": round(min(scores), 3),
        "avg_experience": round(sum(exps) / len(exps), 1),
        "unique_skills_found": len(all_matched),
        "top_skill": max(set([s for c in candidates for s in c.get("skills_matched", [])]),
                         key=lambda s: sum(1 for c in candidates if s in c.get("skills_matched", [])))
        if candidates and any(c.get("skills_matched") for c in candidates)
        else "N/A",
    }
