from typing import List, Dict, Set, Tuple
from collections import Counter


class SkillGapAnalyzer:
    def __init__(self):
        self.skill_categories = {
            "Programming Languages": {
                "python", "java", "javascript", "typescript", "c++", "c#", "ruby",
                "go", "rust", "swift", "kotlin", "scala", "php", "html", "css",
            },
            "Frameworks & Libraries": {
                "react", "angular", "vue", "django", "flask", "fastapi", "spring",
                "express", "node.js", "next.js", "svelte", "jquery", "bootstrap",
                "tailwind",
            },
            "ML & Data Science": {
                "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy",
                "matplotlib", "seaborn", "plotly", "opencv", "nltk", "spacy",
                "transformers", "machine learning", "deep learning", "nlp",
                "computer vision", "data science", "data analysis",
            },
            "Cloud & DevOps": {
                "docker", "kubernetes", "jenkins", "aws", "azure", "gcp",
                "terraform", "ansible", "ci/cd", "devops",
            },
            "Databases": {
                "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
                "cassandra", "dynamodb", "oracle",
            },
            "Tools & Platforms": {
                "git", "github", "linux", "bash", "jira", "confluence",
                "tableau", "power bi", "excel",
            },
            "Soft Skills": {
                "communication", "leadership", "teamwork", "problem solving",
                "critical thinking", "time management", "project management",
            },
        }

    def analyze_gaps(
        self, candidate_skills: Set[str], required_skills: Set[str]
    ) -> Dict:
        matched = candidate_skills & required_skills
        missing = required_skills - candidate_skills

        matched_categorized = {cat: [] for cat in self.skill_categories}
        missing_categorized = {cat: [] for cat in self.skill_categories}

        for skill in matched:
            for cat, skills_set in self.skill_categories.items():
                if skill in skills_set:
                    matched_categorized[cat].append(skill)

        for skill in missing:
            for cat, skills_set in self.skill_categories.items():
                if skill in skills_set:
                    missing_categorized[cat].append(skill)

        coverage_pct = (
            round((len(matched) / len(required_skills)) * 100, 1)
            if required_skills
            else 0
        )

        return {
            "matched_skills": sorted(matched),
            "missing_skills": sorted(missing),
            "coverage_pct": coverage_pct,
            "matched_categorized": {k: v for k, v in matched_categorized.items() if v},
            "missing_categorized": {k: v for k, v in missing_categorized.items() if v},
            "total_required": len(required_skills),
            "total_matched": len(matched),
            "total_missing": len(missing),
        }

    def get_training_recommendations(self, missing_skills: Set[str]) -> List[Dict]:
        recommendations = []
        resources = {
            "python": "Python.org / Codecademy",
            "tensorflow": "TensorFlow.org / Coursera DL Specialization",
            "pytorch": "PyTorch.org / Fast.ai",
            "docker": "Docker Curriculum / Udemy",
            "kubernetes": "Kubernetes.io / CKAA Certification",
            "aws": "AWS Certified Solutions Architect / acloud.guru",
            "sql": "SQLZoo / LeetCode SQL",
            "react": "React.dev / Frontend Masters",
            "nlp": "Coursera NLP Specialization / Hugging Face Course",
        }
        for skill in missing_skills:
            rec = resources.get(
                skill.lower(), f"Search for '{skill}' on Coursera/Udemy"
            )
            recommendations.append({"skill": skill, "resource": rec})
        return recommendations
