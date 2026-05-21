import streamlit as st
import pandas as pd
import numpy as np
import time
import io
from typing import List, Dict

from src.parser import extract_text_from_pdf, extract_sections, extract_emails, extract_phones
from src.nlp_processor import extract_skills, extract_education, extract_experience_years
from src.embeddings import EmbeddingEngine
from src.vector_store import FAISSVectorStore
from src.ranker import CandidateRanker, CandidateScore
from src.ats_simulator import ATSSimulator
from src.skill_analyzer import SkillGapAnalyzer
from src.chatbot import SelectionExplainer
from src.utils import highlight_keywords, export_to_csv, generate_summary_stats

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background: #0f1117; }
    .main-header { text-align: center; padding: 1.5rem 0; color: #fff; }
    .main-header h1 { font-size: 2.5rem; background: linear-gradient(90deg, #00d4ff, #7b2ff7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .card { background: #1a1d27; border-radius: 12px; padding: 1.5rem; margin: 0.75rem 0; border: 1px solid #2a2d3a; }
    .metric-card { text-align: center; padding: 1rem; background: #1a1d27; border-radius: 10px; border: 1px solid #2a2d3a; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #00d4ff; }
    .metric-label { font-size: 0.85rem; color: #888; text-transform: uppercase; }
    .rank-badge { display: inline-block; background: linear-gradient(135deg, #00d4ff, #7b2ff7); color: white; border-radius: 50%; width: 28px; height: 28px; text-align: center; line-height: 28px; font-weight: bold; font-size: 0.85rem; margin-right: 8px; }
    .skill-tag { display: inline-block; background: #2a3a5c; color: #8ab4f8; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; margin: 2px; }
    .skill-missing { background: #3a1a1a; color: #f88; }
    .chat-message { padding: 0.75rem; border-radius: 8px; margin: 0.5rem 0; background: #1a1d27; border-left: 3px solid #7b2ff7; }
    .stDataFrame { background: transparent; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background: #1a1d27; border-radius: 8px 8px 0 0; padding: 8px 20px; }
    .stTabs [aria-selected="true"] { background: #2a2d3a; }
    footer { display: none; }
    .badge { display: inline-block; padding: 2px 10px; border-radius: 10px; font-size: 0.75rem; font-weight: 600; }
    .badge-green { background: #1a3a2a; color: #4ade80; }
    .badge-red { background: #3a1a1a; color: #f88; }
    .badge-yellow { background: #3a3a1a; color: #fbbf24; }
    .highlight-text { background-color: #ffff00; color: #000; padding: 1px 3px; border-radius: 2px; }
    div[data-testid="stStatusWidget"] { display: none; }
</style>
""", unsafe_allow_html=True)


if "engine" not in st.session_state:
    st.session_state.engine = EmbeddingEngine()
if "vector_store" not in st.session_state:
    st.session_state.vector_store = FAISSVectorStore()
if "ranker" not in st.session_state:
    st.session_state.ranker = CandidateRanker()
if "ats" not in st.session_state:
    st.session_state.ats = ATSSimulator()
if "analyzer" not in st.session_state:
    st.session_state.analyzer = SkillGapAnalyzer()
if "explainer" not in st.session_state:
    st.session_state.explainer = SelectionExplainer()
if "candidates" not in st.session_state:
    st.session_state.candidates = []
if "candidate_scores" not in st.session_state:
    st.session_state.candidate_scores = []
if "jd_text" not in st.session_state:
    st.session_state.jd_text = ""
if "processed" not in st.session_state:
    st.session_state.processed = False
if "resume_data" not in st.session_state:
    st.session_state.resume_data = []


def process_resumes(resume_files, jd_text):
    resume_data = []
    progress_bar = st.progress(0, text="Parsing resumes...")
    for i, f in enumerate(resume_files):
        text = extract_text_from_pdf(f)
        sections = extract_sections(text)
        skills = extract_skills(text)
        education = extract_education(text)
        experience = extract_experience_years(text)
        emails = extract_emails(text)
        phones = extract_phones(text)
        resume_data.append({
            "filename": f.name,
            "text": text,
            "sections": sections,
            "skills": skills,
            "education": education,
            "experience": experience,
            "email": emails[0] if emails else "",
            "phone": phones[0] if phones else "",
        })
        progress_bar.progress((i + 1) / len(resume_files), text=f"Parsed {f.name}")

    jd_skills = extract_skills(jd_text)
    progress_bar.progress(0.9, text="Computing embeddings...")

    all_texts = [d["text"] for d in resume_data]
    tfidf_embs = st.session_state.engine.get_tfidf_embeddings(all_texts)
    sent_embs = st.session_state.engine.get_sentence_embeddings(all_texts)
    jd_sent_emb = st.session_state.engine.get_sentence_embeddings([jd_text])[0]
    jd_tfidf_emb = st.session_state.engine.get_tfidf_embeddings([jd_text])

    st.session_state.vector_store.reset()
    st.session_state.vector_store.add_embeddings(
        sent_embs,
        all_texts,
        [{"filename": d["filename"]} for d in resume_data],
    )

    candidate_scores = []
    for i, d in enumerate(resume_data):
        tfidf_sim = st.session_state.engine.compute_similarity(
            tfidf_embs[i].reshape(1, -1), jd_tfidf_emb, method="cosine"
        )[0]
        sent_sim = st.session_state.engine.compute_similarity(
            sent_embs[i].reshape(1, -1), jd_sent_emb.reshape(1, -1), method="cosine"
        )[0]
        matched, missing = st.session_state.ranker.compute_skill_match(d["skills"], jd_skills)
        cs = CandidateScore(
            name=d["filename"].replace(".pdf", "").replace("_", " ").replace("-", " ").title(),
            filename=d["filename"],
            tfidf_score=tfidf_sim,
            sentence_score=sent_sim,
            skills_matched=matched,
            skills_missing=missing,
            experience_years=d["experience"],
            education=d["education"],
            email=d["email"],
            phone=d["phone"],
        )
        candidate_scores.append(cs)

    ranked = st.session_state.ranker.rank(candidate_scores)
    candidates_dict = st.session_state.ranker.to_dict(ranked)

    progress_bar.empty()

    st.session_state.resume_data = resume_data
    st.session_state.candidate_scores = candidate_scores
    st.session_state.candidates = candidates_dict
    st.session_state.jd_text = jd_text
    st.session_state.processed = True

    return ranked, candidates_dict


def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="main-header"><h1>AI Resume Screener</h1></div>', unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("### Embedding Method")
        st.info("Using hybrid TF-IDF (30%) + Sentence-BERT (70%) with FAISS vector search")
        st.markdown("### Features")
        st.markdown("- ATS Simulation\n- Skill Gap Analysis\n- Keyword Highlighting\n- CSV Export\n- Selection Chatbot")

        if st.session_state.get("processed"):
            st.markdown("---")
            st.markdown(f"**Processed:** {len(st.session_state.candidates)} candidates")
            if st.button("Reset", use_container_width=True):
                for key in ["candidates", "candidate_scores", "jd_text", "processed", "resume_data", "jd_sample"]:
                    st.session_state.pop(key, None)
                st.rerun()

        return None, None, None, None  # placeholder, not used


def render_dashboard():
    if not st.session_state.processed:
        st.info("Upload resumes and a job description to get started.")
        return

    candidates = st.session_state.candidates
    stats = generate_summary_stats(candidates)

    st.markdown("## Dashboard Overview")
    cols = st.columns(5)
    metrics = [
        ("Total Candidates", stats.get("total_candidates", 0), ""),
        ("Avg Score", stats.get("avg_score", 0), ""),
        ("Top Score", stats.get("max_score", 0), ""),
        ("Avg Experience", f'{stats.get("avg_experience", 0)} yrs', ""),
        ("Unique Skills", stats.get("unique_skills_found", 0), ""),
    ]
    for col, (label, value, _) in zip(cols, metrics):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{value}</div><div class="metric-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("## Candidate Ranking")
    render_ranking_table(candidates)

    st.markdown("---")
    st.markdown("## Score Distribution")
    scores_df = pd.DataFrame({
        "Candidate": [c["name"] for c in candidates],
        "TF-IDF Score": [c["tfidf_score"] for c in candidates],
        "Sentence-BERT Score": [c["sentence_score"] for c in candidates],
        "Combined Score": [c["combined_score"] for c in candidates],
    })
    st.bar_chart(scores_df.set_index("Candidate")[["Combined Score"]])


def render_comparison():
    if not st.session_state.processed or len(st.session_state.candidates) < 2:
        st.info("Process at least 2 resumes to enable comparison.")
        return

    candidates = st.session_state.candidates
    names = [c["name"] for c in candidates]
    selected = st.multiselect("Select candidates to compare", names, default=names[:2])

    if len(selected) < 2:
        st.warning("Select at least 2 candidates.")
        return

    filtered = [c for c in candidates if c["name"] in selected]
    df = pd.DataFrame(filtered)
    display_cols = ["rank", "name", "combined_score", "tfidf_score", "sentence_score",
                     "experience_years", "skills_matched", "skills_missing"]
    df = df[[c for c in display_cols if c in df.columns]]
    st.dataframe(df, use_container_width=True, hide_index=True)

    if st.button("Compare with LLM"):
        with st.chat_message("assistant"):
            for i in range(len(filtered) - 1):
                resp = st.session_state.explainer.explain_comparison(filtered[i], filtered[i + 1])
                st.markdown(f'<div class="chat-message">{resp}</div>', unsafe_allow_html=True)


def render_ranking_table(candidates):
    for c in candidates:
        rank_color = {1: "badge-green", 2: "badge-yellow"}.get(c["rank"], "badge-red")
        matched_span = "".join(f'<span class="skill-tag">{s}</span>' for s in c["skills_matched"][:10])
        missing_span = "".join(f'<span class="skill-tag skill-missing">{s}</span>' for s in c["skills_missing"][:5])
        more_str = f'<span style="color: #666; font-size: 0.8rem;">...+{len(c["skills_matched"]) - 10} more</span>' if len(c["skills_matched"]) > 10 else ""
        with st.container():
            st.markdown(
                f"""
                <div class="card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span class="rank-badge">{c['rank']}</span>
                            <strong style="font-size: 1.1rem; color: #fff;">{c['name']}</strong>
                            <span style="color: #888; margin-left: 12px;">{c['filename']}</span>
                        </div>
                        <div style="text-align: right;">
                            <div style="font-size: 1.5rem; font-weight: 700; color: #00d4ff;">{c['combined_score']:.3f}</div>
                            <div style="font-size: 0.75rem; color: #666;">Combined Score</div>
                        </div>
                    </div>
                    <div style="margin-top: 12px; display: flex; gap: 24px; flex-wrap: wrap;">
                        <div><span style="color: #888;">TF-IDF:</span> {c['tfidf_score']:.3f}</div>
                        <div><span style="color: #888;">Sentence-BERT:</span> {c['sentence_score']:.3f}</div>
                        <div><span style="color: #888;">Experience:</span> {c['experience_years']} yrs</div>
                        <div><span style="color: #888;">Email:</span> {c.get('email', 'N/A')}</div>
                    </div>
                    <div style="margin-top: 8px;">
                        <span style="color: #888;">Skills: </span>
                        {matched_span}{missing_span}{more_str}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_ats_analysis():
    if not st.session_state.processed:
        st.info("Upload and process resumes first.")
        return

    candidates = st.session_state.candidates
    resume_data = st.session_state.resume_data
    jd_text = st.session_state.jd_text

    for i, c in enumerate(candidates):
        with st.expander(f"#{c['rank']} {c['name']} - ATS Analysis"):
            cols = st.columns(3)
            ats_result = st.session_state.ats.compute_ats_score(
                resume_data[i]["text"], jd_text,
                set(c["skills_matched"]) | set(c["skills_missing"]),
                set(c["skills_matched"]) | set(c["skills_missing"]),
            )

            with cols[0]:
                st.metric("ATS Score", f"{ats_result['ats_score']}/100")
            with cols[1]:
                st.metric("Skill Match", f"{ats_result['skill_match_ratio']}%")
            with cols[2]:
                st.metric("Keyword Density", f"{ats_result['avg_keyword_density']}%")

            st.markdown("### Section Breakdown")
            breakdown_df = pd.DataFrame(
                list(ats_result["breakdown"].items()),
                columns=["Section", "Score"],
            )
            st.bar_chart(breakdown_df.set_index("Section"))

            st.markdown("### ATS Feedback")
            st.markdown(st.session_state.ats.format_feedback(ats_result))

            st.markdown("### Highlighted Resume (Matched Skills)")
            highlighted = highlight_keywords(
                resume_data[i]["text"],
                c["skills_matched"],
                color="#ffff00",
            )
            st.markdown(
                f'<div style="background:#1a1d27; padding:1rem; border-radius:8px; '
                f'max-height:300px; overflow-y:auto; font-size:0.85rem; line-height:1.6;">{highlighted}</div>',
                unsafe_allow_html=True,
            )


def render_skill_analysis():
    if not st.session_state.processed:
        st.info("Upload and process resumes first.")
        return

    candidates = st.session_state.candidates

    st.markdown("## Skill Gap Analysis")
    selected_name = st.selectbox("Select candidate", [c["name"] for c in candidates])

    candidate = next(c for c in candidates if c["name"] == selected_name)
    required_skills = set(candidate["skills_matched"]) | set(candidate["skills_missing"])

    result = st.session_state.analyzer.analyze_gaps(
        set(candidate["skills_matched"]),
        required_skills,
    )

    cols = st.columns(3)
    with cols[0]:
        st.metric("Coverage", f"{result['coverage_pct']}%")
    with cols[1]:
        st.metric("Matched", result["total_matched"])
    with cols[2]:
        st.metric("Missing", result["total_missing"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Matched Skills")
        for cat, skills in result["matched_categorized"].items():
            st.markdown(f"**{cat}**")
            st.markdown(" ".join(f'<span class="skill-tag">{s}</span>' for s in skills), unsafe_allow_html=True)

    with col2:
        st.markdown("### Missing Skills")
        for cat, skills in result["missing_categorized"].items():
            st.markdown(f"**{cat}**")
            st.markdown(" ".join(f'<span class="skill-tag skill-missing">{s}</span>' for s in skills), unsafe_allow_html=True)

    if result["missing_skills"]:
        st.markdown("### Learning Recommendations")
        recs = st.session_state.analyzer.get_training_recommendations(set(result["missing_skills"]))
        rec_df = pd.DataFrame(recs)
        st.dataframe(rec_df, use_container_width=True, hide_index=True)


def render_chatbot():
    if not st.session_state.processed:
        st.info("Process resumes first to enable the selection explainer.")
        return

    st.markdown("## Selection Explainer Chatbot")
    st.markdown("Ask about the ranking, compare candidates, or understand skill gaps.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("e.g., 'Who is the top candidate?' or 'Compare rank 1 and 2'"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response = st.session_state.explainer.get_response(prompt, st.session_state.candidates)
            st.markdown(f'<div class="chat-message">{response}</div>', unsafe_allow_html=True)
            st.session_state.chat_history.append({"role": "assistant", "content": response})


def render_export():
    if not st.session_state.processed or not st.session_state.candidates:
        st.info("No data to export.")
        return

    st.markdown("## Export Results")

    csv_data = export_to_csv(st.session_state.candidates)
    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name="resume_screening_results.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

    st.markdown("### Full Ranking Table")
    df = pd.DataFrame(st.session_state.candidates)
    df["skills_matched"] = df["skills_matched"].apply(lambda x: ", ".join(x))
    df["skills_missing"] = df["skills_missing"].apply(lambda x: ", ".join(x))
    df["education"] = df["education"].apply(lambda x: "; ".join(x) if isinstance(x, list) else x)
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_upload_section():
    st.markdown("## Upload Resumes & Job Description")
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("### Resume Files")
        resume_files = st.file_uploader(
            "Choose PDF resume files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
    with col_right:
        st.markdown("### Job Description")
        default_jd = st.session_state.get("jd_sample", "")
        jd_text = st.text_area(
            "Paste job description here",
            value=default_jd,
            height=200,
            placeholder="Paste the job description...",
            label_visibility="collapsed",
        )

    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        process_btn = st.button("Process Resumes", type="primary", use_container_width=True)
    with col2:
        use_sample = st.button("Use Sample JD", use_container_width=True)
    with col3:
        if st.session_state.get("processed"):
            st.markdown(f" :green[**{len(st.session_state.candidates)} candidates processed**]")

    return resume_files, jd_text, use_sample, process_btn


def main():
    render_sidebar()

    sample_jd = """We are looking for a Senior Data Scientist with 3+ years of experience in machine learning and NLP.
Required Skills: Python, TensorFlow, PyTorch, NLP, Deep Learning, SQL, Docker, Kubernetes, AWS, Git,
Machine Learning, Data Analysis, Statistics, Problem Solving, Communication.
Bachelor's degree in Computer Science, Data Science, or related field required.
Experience with LLMs, RAG systems, and vector databases is a plus."""

    resume_files, jd_text, use_sample, process_btn = render_upload_section()

    if use_sample:
        st.session_state.jd_sample = sample_jd
        st.rerun()

    if "jd_sample" in st.session_state and not jd_text:
        jd_text = st.session_state.jd_sample

    if process_btn and resume_files and jd_text:
        with st.spinner("Processing resumes..."):
            ranked, candidates_dict = process_resumes(resume_files, jd_text)
        st.success(f"Processed {len(resume_files)} resumes successfully!")
        st.balloons()
        st.rerun()
    elif process_btn and not resume_files:
        st.warning("Please upload at least one resume.")
    elif process_btn and not jd_text:
        st.warning("Please provide a job description.")

    if st.session_state.get("processed"):
        st.markdown("---")
        tabs = st.tabs(["Dashboard", "ATS Analysis", "Skill Analysis", "Comparison", "Chatbot", "Export"])
        with tabs[0]:
            render_dashboard()
        with tabs[1]:
            render_ats_analysis()
        with tabs[2]:
            render_skill_analysis()
        with tabs[3]:
            render_comparison()
        with tabs[4]:
            render_chatbot()
        with tabs[5]:
            render_export()
    else:
        st.markdown("---")
        st.info("Upload PDF resumes and paste a job description above, then click **Process Resumes**.")


if __name__ == "__main__":
    main()
