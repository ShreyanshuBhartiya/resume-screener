import spacy
import re
from typing import List, Set

SKILL_KB = {
    "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "go", "rust",
    "swift", "kotlin", "scala", "php", "html", "css", "sass", "less",
    "react", "angular", "vue", "django", "flask", "fastapi", "spring", "express",
    "node.js", "next.js", "nuxt.js", "svelte", "jquery", "bootstrap", "tailwind",
    "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy", "matplotlib",
    "seaborn", "plotly", "dash", "opencv", "nltk", "spacy", "transformers",
    "docker", "kubernetes", "jenkins", "git", "github", "gitlab", "bitbucket",
    "aws", "azure", "gcp", "terraform", "ansible", "pulumi",
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch", "cassandra",
    "dynamodb", "oracle", "sqlite", "mariadb",
    "linux", "unix", "bash", "powershell", "nginx", "apache",
    "rest", "graphql", "grpc", "soap", "websocket",
    "machine learning", "deep learning", "nlp", "computer vision", "reinforcement learning",
    "data science", "data analysis", "data engineering", "data pipeline", "etl",
    "statistics", "probability", "linear algebra", "calculus",
    "agile", "scrum", "jira", "confluence", "trello", "notion",
    "excel", "tableau", "power bi", "looker", "qlik",
    "communication", "leadership", "teamwork", "problem solving", "critical thinking",
    "time management", "project management", "presentation",
    "nlp", "natural language processing", "bert", "gpt", "llm", "langchain",
    "ai", "artificial intelligence", "chatbot", "rag", "vector database",
    "faiss", "pinecone", "weaviate", "qdrant", "chromadb",
    "pytorch", "tensorflow", "jax", "onnx", "mlflow", "wandb",
    "hadoop", "spark", "airflow", "kafka", "flink", "beam",
    "ci/cd", "devops", "mlops", "sre", "monitoring", "alerting",
    "prometheus", "grafana", "datadog", "new relic", "sentry",
    "unit testing", "integration testing", "e2e testing", "jest", "pytest",
    "selenium", "cypress", "playwright", "mocha", "chai",
}

EDUCATION_KEYWORDS = [
    "b.tech", "b.e", "bachelor", "master", "m.tech", "m.e", "ph.d", "phd",
    "b.sc", "m.sc", "b.a", "m.a", "bca", "mca", "b.b.a", "m.b.a",
    "bcom", "mcom", "bcs", "mcs", "b.e.", "m.e.",
    "high school", "diploma", "associate", "doctorate",
    "computer science", "information technology", "engineering",
    "mathematics", "physics", "statistics", "data science",
]


def extract_skills(text: str) -> Set[str]:
    text_lower = text.lower()
    found = set()
    for skill in SKILL_KB:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.add(skill)
    return found


def extract_education(text: str) -> List[str]:
    lines = text.split("\n")
    edu_entries = []
    for line in lines:
        line_lower = line.lower()
        for kw in EDUCATION_KEYWORDS:
            if kw in line_lower:
                edu_entries.append(line.strip())
                break
    return edu_entries


def extract_experience_years(text: str) -> float:
    patterns = [
        r"(\d+)\+?\s*years?\s*(?:of)?\s*(?:experience|exp)",
        r"experience\s*(?:of)?\s*(\d+)\+?\s*years?",
        r"(\d+)\+?\s*yrs?\s*(?:of)?\s*(?:experience|exp)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))

    lines = text.split("\n")
    total_years = 0
    date_pattern = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*\d{4}\s*(?:-|–|to)\s*((?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*\d{4}|present|current|now)"
    for line in lines:
        matches = re.findall(date_pattern, line, re.IGNORECASE)
        for m in matches:
            if m.lower() in ("present", "current", "now"):
                total_years += 0.5
            else:
                total_years += 0.5
    return round(min(total_years, 40), 1)


def extract_name(nlp, text: str) -> str:
    doc = nlp(text[:2000])
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    return "Unknown"
