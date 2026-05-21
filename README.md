# AI Resume Screening System

An end-to-end AI-powered recruitment pipeline that parses PDF resumes, extracts skills, education, and experience, and ranks candidates using semantic similarity. Built for recruiters and hiring managers who want to move beyond keyword matching and get真实的 insight into candidate fit.

## Features

- **Multi-Resume Upload** – Drag and drop multiple PDF resumes. Batch processing with a progress bar.
- **Intelligent Parsing** – Extracts text from PDFs using PyPDF2, then splits into sections (education, experience, skills, projects, etc.).
- **Skill Extraction** – A knowledge base of 150+ technical and soft skills, detected using regex pattern matching. Covers programming languages, frameworks, cloud platforms, databases, ML/DL tools, and more.
- **Dual Embedding Engine** – Compares two approaches head-to-head:
  - **TF-IDF** (30% weight) – Traditional bag-of-words, good for exact keyword overlap.
  - **Sentence Transformers** (70% weight) – Semantic embeddings via `all-MiniLM-L6-v2`, captures contextual meaning.
- **FAISS Vector Search** – Fast similarity search using Facebook AI's FAISS library with L2 distance.
- **Hybrid Ranking** – Weighted combination of TF-IDF cosine similarity and Sentence-BERT cosine similarity, normalized and ranked.
- **ATS Simulation** – Scores resumes against job descriptions with a weighted section breakdown (skills 30%, experience 25%, education 20%, etc.). Includes keyword density analysis and actionable feedback.
- **Skill Gap Analysis** – Categorizes matched and missing skills into groups (Programming Languages, Frameworks, Cloud & DevOps, etc.). Generates learning resource recommendations for each gap.
- **Keyword Highlighting** – Visual highlighting of matched skills directly in the resume text.
- **Candidate Comparison** – Side-by-side comparison of any two candidates with optional LLM-generated explanations.
- **Selection Explainer Chatbot** – Ask questions like "Who is the top candidate?", "Compare rank 1 and 2", or "What skills is rank 3 missing?" and get natural language responses.
- **Admin Dashboard** – Summary metrics (avg score, top score, avg experience, unique skills found), ranked table, and score distribution chart.
- **CSV Export** – Download full results as a CSV file (UTF-8 BOM encoded, Excel-friendly).

## Tech Stack

| Component | Library |
|-----------|---------|
| Frontend | Streamlit |
| PDF Parsing | PyPDF2 |
| NLP | spaCy, Regex |
| Traditional Embeddings | scikit-learn (TF-IDF) |
| Semantic Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Search | FAISS (IndexFlatL2) |
| Visualization | Streamlit native charts |
| Deployment | Streamlit Cloud, Docker |

## Project Structure

```
resume-screener/
├── app.py                  # Main Streamlit application
├── Dockerfile              # Docker deployment config
├── requirements.txt        # Python dependencies
├── .gitignore
├── .streamlit/
│   └── config.toml         # Streamlit theme and server config
├── assets/
│   └── style.css           # Custom dark theme styles
├── data/
│   └── sample_jd.txt       # Sample job description for testing
└── src/
    ├── parser.py           # PDF text extraction and section splitting
    ├── nlp_processor.py    # Skills, education, and experience extraction
    ├── embeddings.py       # TF-IDF and Sentence Transformer embeddings
    ├── vector_store.py     # FAISS indexing and vector search
    ├── ranker.py           # Candidate scoring and hybrid ranking
    ├── ats_simulator.py    # ATS scoring with weighted section analysis
    ├── skill_analyzer.py   # Skill gap detection and learning recommendations
    ├── chatbot.py          # Natural language selection explainer
    └── utils.py            # CSV export, keyword highlighting, stats
```

## Getting Started

### Prerequisites

- Python 3.9 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/resume-screener.git
cd resume-screener

# Install dependencies
pip install -r requirements.txt

# Download the spaCy language model
python -m spacy download en_core_web_sm

# Run the application
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

### Docker

```bash
docker build -t resume-screener .
docker run -p 8501:8501 resume-screener
```

## How to Use

1. **Upload Resumes** – Click the file upload area or drag PDF files into it. You can upload one or multiple resumes.
2. **Enter Job Description** – Paste the job description in the text area. Click "Use Sample JD" if you want to test with a pre-filled example.
3. **Click Process Resumes** – The system parses each PDF, extracts skills and experience, computes TF-IDF and Sentence Transformer embeddings, and ranks candidates.
4. **Explore Results** – Use the tabs to:
   - **Dashboard** – View the ranking table, summary metrics, and score distribution chart.
   - **ATS Analysis** – See ATS scores with section breakdowns, keyword density, and actionable feedback for each candidate. View highlighted resumes with matched skills in yellow.
   - **Skill Analysis** – Drill into matched vs. missing skills by category. Get learning resource recommendations for gaps.
   - **Comparison** – Select two or more candidates and compare scores and skills side by side.
   - **Chatbot** – Ask natural language questions about the ranking, candidate strengths, or skill gaps.
   - **Export** – Download the full ranking table as CSV.

## How the Ranking Works

The system uses a hybrid approach to balance exact keyword matching with semantic understanding:

1. **TF-IDF Cosine Similarity (30%)** – Measures how similar the resume text is to the job description based on word frequency. Good for catching exact skill mentions.
2. **Sentence-BERT Cosine Similarity (70%)** – Encodes both resume and job description into dense vector embeddings using a transformer model trained on sentence pairs. Captures paraphrases and contextual meaning (e.g., "built ML models" matches "machine learning experience").
3. **Normalization** – Both scores are min-max normalized across all candidates.
4. **Weighted Combination** – Final score = 0.3 * TF-IDF + 0.7 * Sentence-BERT.

## Deployment

### Streamlit Cloud

1. Push the repository to GitHub.
2. Log in to [Streamlit Cloud](https://streamlit.io/cloud).
3. Click "New app" and select your repository.
4. Set the main file path to `app.py`.
5. Deploy.

### Docker

```bash
docker build -t resume-screener .
docker run -p 8501:8501 resume-screener
```

## License

MIT
