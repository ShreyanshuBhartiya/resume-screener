import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field


@dataclass
class CandidateScore:
    name: str
    filename: str
    tfidf_score: float = 0.0
    sentence_score: float = 0.0
    combined_score: float = 0.0
    skills_matched: List[str] = field(default_factory=list)
    skills_missing: List[str] = field(default_factory=list)
    experience_years: float = 0.0
    education: List[str] = field(default_factory=list)
    email: str = ""
    phone: str = ""


class CandidateRanker:
    def __init__(self, tfidf_weight: float = 0.3, sentence_weight: float = 0.7):
        self.tfidf_weight = tfidf_weight
        self.sentence_weight = sentence_weight

    def normalize_scores(self, scores: List[float]) -> List[float]:
        arr = np.array(scores)
        if arr.max() - arr.min() == 0:
            return [0.5] * len(arr)
        return ((arr - arr.min()) / (arr.max() - arr.min())).tolist()

    def rank(
        self,
        candidates: List[CandidateScore],
    ) -> List[CandidateScore]:
        tfidf_scores = [c.tfidf_score for c in candidates]
        sent_scores = [c.sentence_score for c in candidates]

        tfidf_norm = self.normalize_scores(tfidf_scores) if any(tfidf_scores) else [0] * len(candidates)
        sent_norm = self.normalize_scores(sent_scores) if any(sent_scores) else [0] * len(candidates)

        for i, c in enumerate(candidates):
            c.combined_score = (
                self.tfidf_weight * tfidf_norm[i] + self.sentence_weight * sent_norm[i]
            )

        candidates.sort(key=lambda x: x.combined_score, reverse=True)
        return candidates

    def compute_skill_match(
        self, candidate_skills: set, required_skills: set
    ) -> Tuple[List[str], List[str]]:
        matched = list(candidate_skills & required_skills)
        missing = list(required_skills - candidate_skills)
        return matched, missing

    def to_dict(self, candidates: List[CandidateScore]) -> List[Dict[str, Any]]:
        return [
            {
                "rank": i + 1,
                "name": c.name,
                "filename": c.filename,
                "combined_score": round(c.combined_score, 4),
                "tfidf_score": round(c.tfidf_score, 4),
                "sentence_score": round(c.sentence_score, 4),
                "skills_matched": c.skills_matched,
                "skills_missing": c.skills_missing,
                "experience_years": c.experience_years,
                "education": c.education,
                "email": c.email,
                "phone": c.phone,
            }
            for i, c in enumerate(candidates)
        ]
