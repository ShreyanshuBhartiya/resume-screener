import re
import PyPDF2
from typing import List, Tuple


def extract_text_from_pdf(file) -> str:
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()


def extract_sections(text: str) -> dict:
    sections = {
        "contact": "",
        "education": "",
        "experience": "",
        "skills": "",
        "projects": "",
        "certifications": "",
        "summary": "",
    }
    lines = text.split("\n")
    current_section = "contact"
    section_keywords = {
        "education": r"(?i)\b(education|academic|university|college|degree|b\.?tech|m\.?tech|b\.?sc|m\.?sc|ph\.?d|bachelor|master|school|institute)\b",
        "experience": r"(?i)\b(experience|work|employment|job|intern|professional)\b",
        "skills": r"(?i)\b(skills|technical skills|core competencies|technologies|programming|tools)\b",
        "projects": r"(?i)\b(projects|project|portfolio)\b",
        "certifications": r"(?i)\b(certifications|certificates|certified|license)\b",
        "summary": r"(?i)\b(summary|profile|about me|objective)\b",
    }

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        for section, pattern in section_keywords.items():
            if re.match(pattern, line_stripped) and len(line_stripped) < 60:
                current_section = section
                break
        sections[current_section] += line_stripped + "\n"

    return sections


def extract_emails(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)


def extract_phones(text: str) -> List[str]:
    return re.findall(r"[\+]?[\d\s\-\(\)]{7,20}", text)
