import re
from typing import Dict, List, Tuple


class ATSSimulator:
    def __init__(self):
        self.sections_weight = {
            "skills": 30,
            "experience": 25,
            "education": 20,
            "projects": 10,
            "certifications": 10,
            "summary": 5,
        }

    def analyze_keyword_density(self, text: str, keywords: List[str]) -> Dict[str, float]:
        text_lower = text.lower()
        total_words = len(text_lower.split()) or 1
        keyword_density = {}
        for kw in keywords:
            count = len(re.findall(r"\b" + re.escape(kw.lower()) + r"\b", text_lower))
            keyword_density[kw] = round((count / total_words) * 100, 2)
        return keyword_density

    def compute_ats_score(
        self, resume_text: str, jd_text: str, resume_skills: set, jd_skills: set
    ) -> Dict:
        score = 0
        max_score = 100

        skill_match_ratio = len(resume_skills & jd_skills) / len(jd_skills) if jd_skills else 0
        score += skill_match_ratio * self.sections_weight["skills"]

        keywords = list(jd_skills)
        density = self.analyze_keyword_density(resume_text, keywords)
        avg_density = sum(density.values()) / len(density) if density else 0
        density_score = min(avg_density * 5, self.sections_weight["experience"])
        score += density_score

        edu_patterns = [
            r"(?i)(b\.?tech|b\.?e|bachelor|master|m\.?tech|ph\.?d|phd|b\.?sc|m\.?sc)",
            r"(?i)(university|college|institute)",
        ]
        edu_score = 0
        for pattern in edu_patterns:
            if re.search(pattern, resume_text):
                edu_score += self.sections_weight["education"] / len(edu_patterns)
        score += edu_score

        years_match = re.search(r"(?i)(\d+)\+?\s*years?\s*(?:of)?\s*(?:experience|exp)", resume_text)
        jd_years_match = re.search(r"(?i)(\d+)\+?\s*years?\s*(?:of)?\s*(?:experience|exp)", jd_text)
        if years_match and jd_years_match:
            resume_years = float(years_match.group(1))
            jd_years = float(jd_years_match.group(1))
            if resume_years >= jd_years:
                score += self.sections_weight["experience"]

        score = min(score, max_score)

        return {
            "ats_score": round(score, 1),
            "skill_match_ratio": round(skill_match_ratio * 100, 1),
            "keyword_density": density,
            "avg_keyword_density": round(avg_density, 2),
            "breakdown": {
                "skills_weight": round(skill_match_ratio * self.sections_weight["skills"], 1),
                "density_weight": round(density_score, 1),
                "education_weight": round(edu_score, 1),
            },
        }

    def format_feedback(self, result: Dict) -> str:
        lines = []
        lines.append(f"**ATS Score: {result['ats_score']}/100**")
        lines.append(f"- Skill Match: {result['skill_match_ratio']}%")
        lines.append(f"- Avg Keyword Density: {result['avg_keyword_density']}%")
        lines.append("\n**Suggestions to improve:**")
        if result["skill_match_ratio"] < 50:
            lines.append("- Add more relevant skills from the job description")
        if result["avg_keyword_density"] < 1.0:
            lines.append("- Increase keyword usage naturally in your resume")
        if result["breakdown"]["education_weight"] < 10:
            lines.append("- Highlight your educational qualifications more prominently")
        return "\n".join(lines)
