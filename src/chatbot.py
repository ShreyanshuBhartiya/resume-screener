import random
from typing import List, Dict, Any


class SelectionExplainer:
    def __init__(self):
        self.templates = {
            "top_candidate": [
                "**{name}** ranks #1 with a combined score of **{score:.2f}**. "
                "They match **{matched}/{total}** required skills ({coverage:.0f}%) "
                "and have **{years} years** of experience.",
                "The top candidate is **{name}** (score: {score:.2f}). "
                "Key strengths: {skills_short}. {matched}/{total} skills matched.",
            ],
            "comparison": [
                "Between **{name1}** (score: {score1:.2f}) and **{name2}** (score: {score2:.2f}), "
                "{better} edges ahead due to {reason}.",
                "Comparing #{rank1} **{name1}** and #{rank2} **{name2}**: "
                "{name1} leads with {matched1} matched skills vs {matched2}, "
                "and {exp1} years experience vs {exp2}.",
            ],
            "skill_gap": [
                "**{name}** is missing these key skills: {missing}. "
                "Consider upskilling in these areas to improve the match.",
                "Skill gap analysis for **{name}**: {missing_count} missing skills. "
                "Top priority: {top_missing}.",
            ],
            "general": [
                "I've analyzed all resumes against the job description. "
                "The system ranked {total} candidates using TF-IDF + Sentence Transformer embeddings.",
                "Here's the ranking summary. The top {n} candidates all score above {threshold:.2f}.",
            ],
        }

    def explain_top_candidate(self, candidate: Dict) -> str:
        name = candidate.get("name", "Unknown")
        skills = candidate.get("skills_matched", [])
        missing = candidate.get("skills_missing", [])
        return random.choice(self.templates["top_candidate"]).format(
            name=name,
            score=candidate.get("combined_score", 0),
            matched=len(skills),
            total=len(skills) + len(missing),
            coverage=(len(skills) / (len(skills) + len(missing) or 1)) * 100,
            years=candidate.get("experience_years", 0),
            skills_short=", ".join(skills[:5]) + ("..." if len(skills) > 5 else ""),
        )

    def explain_comparison(self, c1: Dict, c2: Dict) -> str:
        better = c1 if c1["combined_score"] > c2["combined_score"] else c2
        worse = c2 if better == c1 else c1
        reasons = []
        if len(better["skills_matched"]) > len(worse["skills_matched"]):
            reasons.append("a stronger skill match")
        if better["experience_years"] > worse["experience_years"]:
            reasons.append("more experience")
        return random.choice(self.templates["comparison"]).format(
            name1=c1["name"],
            name2=c2["name"],
            score1=c1["combined_score"],
            score2=c2["combined_score"],
            rank1=c1["rank"],
            rank2=c2["rank"],
            better=better["name"],
            reason=reasons[0] if reasons else "a higher semantic similarity score",
            matched1=len(c1["skills_matched"]),
            matched2=len(c2["skills_matched"]),
            exp1=c1["experience_years"],
            exp2=c2["experience_years"],
        )

    def explain_skill_gap(self, candidate: Dict) -> str:
        missing = candidate.get("skills_missing", [])
        return random.choice(self.templates["skill_gap"]).format(
            name=candidate.get("name", "Unknown"),
            missing=", ".join(missing[:5]) + ("..." if len(missing) > 5 else ""),
            missing_count=len(missing),
            top_missing=missing[0] if missing else "N/A",
        )

    def get_response(self, query: str, candidates: List[Dict]) -> str:
        q = query.lower()
        if "top" in q or "best" in q or "rank 1" in q:
            if candidates:
                return self.explain_top_candidate(candidates[0])
        elif "compare" in q or "vs" in q or "versus" in q:
            if len(candidates) >= 2:
                return self.explain_comparison(candidates[0], candidates[1])
        elif "gap" in q or "missing" in q or "improve" in q:
            if candidates:
                return self.explain_skill_gap(candidates[0])
        else:
            return random.choice(self.templates["general"]).format(
                total=len(candidates),
                n=min(3, len(candidates)),
                threshold=candidates[2]["combined_score"] if len(candidates) > 2 else 0,
            )
