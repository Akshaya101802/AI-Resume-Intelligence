
import streamlit as st
from pypdf import PdfReader
from io import BytesIO
import re
import pandas as pd
import joblib
from xml.sax.saxutils import escape

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Resume Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fc;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background-color: #101c36;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #123c82, #2878d0);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #e4edff;
    font-size: 16px;
}

.section-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e4eaf3;
    margin-bottom: 18px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #52627a;
}

.stButton button,
.stDownloadButton button {
    border-radius: 9px;
    font-weight: 600;
}

.skill-tag {
    display: inline-block;
    background: #e5efff;
    color: #174ea6;
    padding: 7px 12px;
    margin: 5px;
    border-radius: 20px;
    font-size: 14px;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD ML MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/job_model.pkl")


try:
    model = load_model()
    model_error = None
except Exception as e:
    model = None
    model_error = str(e)


# --------------------------------------------------
# DATABASES
# --------------------------------------------------

skills_database = [
    "Python", "Java", "SQL", "Machine Learning",
    "Deep Learning", "Data Science",
    "Artificial Intelligence", "Generative AI",
    "NLP", "HTML", "CSS", "JavaScript",
    "React", "Django", "Flask",
    "TensorFlow", "PyTorch", "Scikit-learn",
    "Pandas", "NumPy", "LangChain",
    "LangGraph", "RAG", "Git", "GitHub",
    "Streamlit"
]


job_roles = {
    "AI Engineer": [
        "Python", "Machine Learning",
        "Artificial Intelligence", "Generative AI",
        "NLP", "LangChain", "RAG", "TensorFlow"
    ],

    "Machine Learning Engineer": [
        "Python", "Machine Learning",
        "Deep Learning", "Scikit-learn",
        "TensorFlow", "PyTorch", "NumPy"
    ],

    "Python Developer": [
        "Python", "SQL", "Django", "Flask", "Git"
    ],

    "Data Analyst": [
        "Python", "SQL", "Pandas",
        "NumPy", "Data Science"
    ],

    "Web Developer": [
        "HTML", "CSS", "JavaScript",
        "React", "Python"
    ]
}


job_descriptions = {
    "AI Engineer":
        "Python Machine Learning Artificial Intelligence "
        "Generative AI NLP LangChain RAG TensorFlow",

    "Machine Learning Engineer":
        "Python Machine Learning Deep Learning "
        "Scikit-learn TensorFlow PyTorch NumPy",

    "Python Developer":
        "Python SQL Django Flask Git backend development",

    "Data Analyst":
        "Python SQL Pandas NumPy Data Science statistics",

    "Web Developer":
        "HTML CSS JavaScript React Python web development"
}


skill_suggestions = {
    "NLP": "Learn text preprocessing, tokenization, stemming, lemmatization and sentiment analysis. Build a text classification project.",
    "TensorFlow": "Learn tensors, neural networks and model training. Build an image classification project.",
    "PyTorch": "Practice tensors, neural networks, loss functions and model training.",
    "SQL": "Learn SELECT, JOIN, GROUP BY, subqueries and database operations.",
    "React": "Learn components, props, state and hooks. Build a responsive web application.",
    "Django": "Learn Django models, views, templates and REST APIs.",
    "Flask": "Learn routing, templates and REST API development.",
    "Deep Learning": "Study neural networks, activation functions, CNNs and backpropagation.",
    "Scikit-learn": "Practice classification, regression, preprocessing and model evaluation.",
    "Git": "Learn Git commands, branching, commits and GitHub collaboration.",
    "NumPy": "Practice arrays, indexing, broadcasting and numerical operations.",
    "Pandas": "Learn data cleaning, filtering, grouping and data analysis.",
    "Java": "Practice object-oriented programming, collections and exception handling.",
    "JavaScript": "Learn ES6, DOM manipulation, promises and asynchronous programming.",
    "HTML": "Learn semantic HTML, forms and accessible page structure.",
    "CSS": "Practice Flexbox, Grid, responsive design and CSS layouts.",
    "Python": "Practice functions, OOP, file handling and Python problem solving.",
    "Machine Learning": "Study supervised learning, unsupervised learning and model evaluation.",
    "Generative AI": "Learn LLM fundamentals, prompt engineering and build a small AI application.",
    "LangChain": "Learn prompts, chains, document loaders and retrieval workflows.",
    "RAG": "Learn embeddings, vector databases and retrieval-augmented generation.",
    "Streamlit": "Practice Streamlit layouts, widgets, session state and deployment."
}


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("## 🤖 AI Resume")
st.sidebar.caption("Resume Intelligence Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "💼 Job Recommendations",
        "📈 Skill Gap Analysis",
        "📥 Download Report"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### Project Features")
st.sidebar.markdown("""
- PDF Resume Analysis
- ML Job Prediction
- Skill Detection
- Job Matching
- Skill Gap Analysis
- Improvement Suggestions
- PDF Report
""")

st.sidebar.divider()
st.sidebar.caption("AI Resume Intelligence | Portfolio Project")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🤖 AI Resume Intelligence</h1>
    <p>
        Smart Resume Screening | ML Prediction |
        Job Matching | Skill Gap Analysis
    </p>
</div>
""", unsafe_allow_html=True)


if model_error:
    st.warning(
        "ML model could not be loaded. "
        "Check models/job_model.pkl and train_model.py."
    )


# --------------------------------------------------
# RESUME UPLOAD
# --------------------------------------------------

st.markdown("## 📄 Upload Your Resume")

uploaded_file = st.file_uploader(
    "Upload your resume in PDF format",
    type=["pdf"]
)


if uploaded_file:

    try:
        pdf = PdfReader(BytesIO(uploaded_file.getvalue()))
        resume_text = ""

        for page_item in pdf.pages:
            resume_text += page_item.extract_text() or ""

        if not resume_text.strip():
            st.warning("No readable text found in this PDF.")
            st.stop()

        st.success("Resume uploaded and extracted successfully!")

        # ------------------------------------------
        # SKILL DETECTION
        # ------------------------------------------

        detected_skills = []

        for skill in skills_database:
            pattern = (
                r"(?<!\w)" +
                re.escape(skill) +
                r"(?!\w)"
            )

            if re.search(pattern, resume_text, re.IGNORECASE):
                detected_skills.append(skill)

        # ------------------------------------------
        # ML PREDICTION
        # ------------------------------------------

        predicted_role = "Unavailable"
        confidence_text = "Not available"

        if model is not None:
            try:
                prediction = model.predict([resume_text])[0]
                predicted_role = str(prediction)

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(
                        [resume_text]
                    )[0]

                    confidence = max(probabilities) * 100
                    confidence_text = f"{confidence:.2f}%"

            except Exception as e:
                st.error(f"ML prediction error: {e}")

        # ------------------------------------------
        # JOB RECOMMENDATIONS
        # ------------------------------------------

        documents = [resume_text] + list(job_descriptions.values())

        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(documents)

        scores = cosine_similarity(
            matrix[0:1],
            matrix[1:]
        )[0]

        results = sorted(
            zip(job_descriptions.keys(), scores),
            key=lambda x: x[1],
            reverse=True
        )

        # ------------------------------------------
        # SKILL GAP ANALYSIS
        # ------------------------------------------

        selected_role = st.selectbox(
            "Select a job role for skill gap analysis",
            list(job_roles.keys())
        )

        required_skills = job_roles[selected_role]

        matched = [
            skill for skill in required_skills
            if skill in detected_skills
        ]

        missing = [
            skill for skill in required_skills
            if skill not in detected_skills
        ]

        coverage = (
            len(matched) / len(required_skills)
        ) * 100

        # ------------------------------------------
        # DASHBOARD PAGE
        # ------------------------------------------

        if page == "🏠 Dashboard":

            st.markdown("## 📊 Resume Dashboard")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Skills",
                len(detected_skills)
            )

            col2.metric(
                "Resume Pages",
                len(pdf.pages)
            )

            col3.metric(
                "File Size",
                f"{uploaded_file.size / 1024:.1f} KB"
            )

            st.markdown("## 🤖 ML Job Role Prediction")

            st.success(
                f"Predicted Job Role: {predicted_role}"
            )

            st.metric(
                "Model Confidence",
                confidence_text
            )

            st.caption(
                "Model confidence is not the probability of getting hired. "
                "This project uses a small practice dataset."
            )

            st.markdown("## 🎯 Detected Skills")

            if detected_skills:
                skill_html = "".join(
                    f'<span class="skill-tag">{escape(skill)}</span>'
                    for skill in detected_skills
                )

                st.markdown(
                    skill_html,
                    unsafe_allow_html=True
                )
            else:
                st.info("No matching skills detected.")

            st.markdown("## 📄 Resume Information")
            st.write("**Uploaded File:**", uploaded_file.name)

        # ------------------------------------------
        # JOB RECOMMENDATIONS PAGE
        # ------------------------------------------

        elif page == "💼 Job Recommendations":

            st.markdown("## 💼 Top Job Recommendations")

            st.write(
                "The following roles are ranked by text similarity "
                "between your resume and sample job descriptions."
            )

            for role, score in results[:3]:

                st.markdown(f"### {role}")

                st.progress(float(score))

                st.caption(
                    f"Text similarity: {score * 100:.2f}%"
                )

            chart_data = pd.DataFrame(
                results,
                columns=["Job Role", "Similarity"]
            )

            st.markdown("### 📊 Job Matching Chart")

            st.bar_chart(
                chart_data.set_index("Job Role")["Similarity"]
            )

            st.info(
                "Text similarity is not a hiring probability. "
                "Actual job suitability depends on many factors."
            )

        # ------------------------------------------
        # SKILL GAP PAGE
        # ------------------------------------------

        elif page == "📈 Skill Gap Analysis":

            st.markdown("## 📈 Skill Gap Analysis")

            st.markdown(
                f"### Selected Role: {selected_role}"
            )

            st.metric(
                "Required Skill Coverage",
                f"{coverage:.1f}%"
            )

            st.progress(coverage / 100)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### ✅ Existing Skills")

                if matched:
                    for skill in matched:
                        st.success(skill)
                else:
                    st.info("No matching skills found.")

            with col2:
                st.markdown("### 📚 Skills to Improve")

                if missing:
                    for skill in missing:
                        st.warning(skill)
                else:
                    st.success("All listed skills match!")

            st.divider()

            st.markdown(
                "## 🚀 AI-Based Skill Improvement Suggestions"
            )

            if missing:

                st.write(
                    "Improve the following skills to become more "
                    "prepared for the selected job role:"
                )

                for skill in missing:

                    suggestion = skill_suggestions.get(
                        skill,
                        f"Study {skill} fundamentals and complete a practical mini-project."
                    )

                    with st.expander(f"📌 Learn {skill}"):
                        st.write(suggestion)

            else:
                st.success(
                    "Great! All listed skills match this job role."
                )

        # ------------------------------------------
        # PDF REPORT FUNCTION
        # ------------------------------------------

        def create_pdf_report():

            buffer = BytesIO()

            doc = SimpleDocTemplate(
                buffer,
                pagesize=A4,
                rightMargin=40,
                leftMargin=40,
                topMargin=40,
                bottomMargin=40
            )

            styles = getSampleStyleSheet()
            content = []

            content.append(
                Paragraph(
                    "AI Resume Intelligence Report",
                    styles["Title"]
                )
            )

            content.append(Spacer(1, 20))

            report_items = [
                f"Resume Name: {escape(uploaded_file.name)}",
                f"Predicted Job Role: {escape(predicted_role)}",
                f"Model Confidence: {escape(confidence_text)}",
                f"Total Skills: {len(detected_skills)}",
                f"Resume Pages: {len(pdf.pages)}"
            ]

            for item in report_items:
                content.append(
                    Paragraph(item, styles["Normal"])
                )

            content.append(Spacer(1, 20))

            content.append(
                Paragraph("Detected Skills", styles["Heading2"])
            )

            content.append(
                Paragraph(
                    escape(", ".join(detected_skills) or "None"),
                    styles["Normal"]
                )
            )

            content.append(Spacer(1, 20))

            content.append(
                Paragraph(
                    "Top Job Recommendations",
                    styles["Heading2"]
                )
            )

            for role, score in results[:3]:
                content.append(
                    Paragraph(
                        f"{escape(role)}: {score * 100:.2f}% text similarity",
                        styles["Normal"]
                    )
                )

            content.append(Spacer(1, 20))

            content.append(
                Paragraph("Skill Gap Analysis", styles["Heading2"])
            )

            report_gap_items = [
                f"Selected Job Role: {escape(selected_role)}",
                f"Required Skill Coverage: {coverage:.1f}%",
                "Existing Skills: " + escape(", ".join(matched) or "None"),
                "Skills to Improve: " + escape(", ".join(missing) or "None")
            ]

            for item in report_gap_items:
                content.append(
                    Paragraph(item, styles["Normal"])
                )

            content.append(Spacer(1, 15))

            content.append(
                Paragraph(
                    "Skill Improvement Suggestions",
                    styles["Heading2"]
                )
            )

            for skill in missing:

                suggestion = skill_suggestions.get(
                    skill,
                    f"Study {skill} fundamentals and complete a practical mini-project."
                )

                content.append(
                    Paragraph(
                        f"{escape(skill)}: {escape(suggestion)}",
                        styles["Normal"]
                    )
                )

                content.append(Spacer(1, 8))

            content.append(Spacer(1, 15))

            content.append(
                Paragraph(
                    "Note: Model confidence and text similarity are not "
                    "probabilities of getting hired. This project uses a "
                    "small practice dataset. Results are indicative only.",
                    styles["Italic"]
                )
            )

            doc.build(content)

            buffer.seek(0)

            return buffer.getvalue()

        # ------------------------------------------
        # DOWNLOAD REPORT PAGE
        # ------------------------------------------

        if page == "📥 Download Report":

            st.markdown("## 📥 Download Resume Analysis Report")

            st.write(
                "Download your resume analysis as a PDF document."
            )

            st.markdown("### Report includes")

            st.markdown("""
            - Predicted Job Role
            - Model Confidence
            - Detected Skills
            - Top Job Recommendations
            - Skill Gap Analysis
            - Skill Improvement Suggestions
            """)

            report_data = create_pdf_report()

            st.download_button(
                label="📄 Download Analysis Report",
                data=report_data,
                file_name="AI_Resume_Analysis_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        # ------------------------------------------
        # EXTRACTED TEXT
        # ------------------------------------------

        st.divider()

        with st.expander("🔍 View Extracted Resume Text"):
            st.text_area(
                "Resume Content",
                resume_text,
                height=250
            )

    except Exception as e:
        st.error(f"Error processing resume: {e}")

else:

    st.markdown("""
    <div class="section-card">
        <h3>👋 Welcome to AI Resume Intelligence</h3>
        <p>
        Upload your PDF resume to explore your skills,
        predicted job role, job recommendations and skill gaps.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.info("📄 Resume Analysis")
    col2.info("🤖 ML Job Prediction")
    col3.info("📈 Skill Gap Analysis")

    st.warning("Please upload a PDF resume to start the analysis.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    AI Resume Intelligence | Machine Learning Portfolio Project
</div>
""", unsafe_allow_html=True)
