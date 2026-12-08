import re
import html
import hashlib
import textwrap
import streamlit as st
import fitz
import numpy as np
import pandas as pd

from rapidocr_onnxruntime import RapidOCR
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="CareerLens | Resume Analyzer",
    page_icon="🎯",
    layout="wide"
)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "resume_text": "",
    "resume_hash": "",
    "analysis_results": None,
    "analysis_hash": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: #ffffff;
}

h1, h2, h3, h4 {
    color: #e6c477 !important;
}

p, label, span, div {
    color: inherit;
}

/* WELCOME CARD */

.welcome-card {
    background: #1c2330;
    border: 1px solid #343d4d;
    border-radius: 14px;
    padding: 25px;
    margin-bottom: 20px;
    color: #ffffff;
}

/* FILE UPLOADER */

div[data-testid="stFileUploader"] {
    background: #1c2330 !important;
    border: 2px dashed #d6b568 !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

div[data-testid="stFileUploader"] section {
    background: #1c2330 !important;
}

div[data-testid="stFileUploader"] section > div {
    background: transparent !important;
}

div[data-testid="stFileUploader"] button {
    background-color: #d6b568 !important;
    color: #111827 !important;
    border: 1px solid #d6b568 !important;
    border-radius: 8px !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

div[data-testid="stFileUploader"] button *,
div[data-testid="stFileUploader"] button p,
div[data-testid="stFileUploader"] button span {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}

div[data-testid="stFileUploader"] button:hover {
    background-color: #f0d58b !important;
    border-color: #f0d58b !important;
}

div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] section span,
div[data-testid="stFileUploader"] section p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* SUCCESS MESSAGE */

div[data-testid="stAlert"][data-baseweb="notification"] {
    background-color: #123d2b !important;
    border: 1px solid #26965b !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"][data-baseweb="notification"] *,
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}

/* STATUS CARDS */

.status-card {
    background: #123d2b;
    border: 1px solid #26965b;
    border-radius: 10px;
    padding: 15px;
    color: #ffffff !important;
    margin: 12px 0;
}

.warning-card {
    background: #493817;
    border: 1px solid #b98c35;
    border-radius: 10px;
    padding: 15px;
    color: #ffffff !important;
}

.progress-card {
    background: #1c2330;
    border: 1px solid #343d4d;
    border-radius: 10px;
    padding: 15px;
    color: #ffffff !important;
    margin: 10px 0;
}

/* FILE CARD */

.file-card {
    background: #1c2330;
    border: 1px solid #343d4d;
    border-radius: 10px;
    padding: 15px;
    margin: 12px 0;
    color: #ffffff !important;
}

/* TEXT AREAS */

textarea,
.stTextArea textarea,
div[data-testid="stTextArea"] textarea,
div[data-testid="stTextArea"] textarea:disabled,
div[data-testid="stTextArea"] textarea[disabled] {
    background-color: #1c2330 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid #343d4d !important;
    opacity: 1 !important;
    caret-color: #ffffff !important;
}

textarea::placeholder {
    color: #aab2c0 !important;
    -webkit-text-fill-color: #aab2c0 !important;
}

/* BUTTONS */

.stButton > button {
    background-color: #d6b568 !important;
    color: #111827 !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: bold !important;
    padding: 10px 20px !important;
}

.stButton > button * {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}

.stButton > button:hover {
    background-color: #f0d58b !important;
}

/* RESULTS */

.result-card {
    background: #1c2330;
    border: 1px solid #343d4d;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}

.result-number {
    font-size: 30px;
    font-weight: bold;
    color: #e6c477;
}

.result-label {
    font-size: 14px;
    color: #c5cad3;
}

.skill-tag {
    display: inline-block;
    background: #123d2b;
    color: #a5f3c5 !important;
    border: 1px solid #26965b;
    border-radius: 20px;
    padding: 7px 13px;
    margin: 5px;
    font-size: 13px;
}

.missing-tag {
    display: inline-block;
    background: #481f25;
    color: #ffb4b4 !important;
    border: 1px solid #a94452;
    border-radius: 20px;
    padding: 7px 13px;
    margin: 5px;
    font-size: 13px;
}

/* EXPANDERS */

div[data-testid="stExpander"] {
    background: #1c2330;
    border: 1px solid #343d4d;
    border-radius: 10px;
}

div[data-testid="stExpander"] summary {
    color: #e6c477 !important;
}

/* DIVIDER */

hr {
    border-color: #343d4d !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #9ca3af;
    padding: 20px;
    font-size: 13px;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: #1c2330;
    border: 1px solid #343d4d;
    border-radius: 10px;
    padding: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #c5cad3 !important;
}

div[data-testid="stMetricValue"] {
    color: #e6c477 !important;
}

div[data-testid="stTextArea"] label {
    color: #d6b568 !important;
}

/* 1. Analysis completed successfully! */
div[data-testid="stAlert"] p {
    color: #d6b568 !important;
}

/* 2. Missing skills description */
div[data-testid="stMarkdownContainer"] p {
    color: #d6b568 !important;
}

/* 3. Download PDF button text */
div[data-testid="stDownloadButton"] button,
div[data-testid="stDownloadButton"] button p {
    color: #d6b568 !important;
}

div[data-testid="stDownloadButton"] button {
    background-color: #17243a !important;
    border: 1px solid #d6b568 !important;
}

/* Analysis completed successfully */
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
    color: #d6b568 !important;
    -webkit-text-fill-color: #d6b568 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SKILL DATABASE
# =========================================================

SKILL_DATABASE = {
    "Programming": [
        "Python", "Java", "JavaScript", "C++", "C#", "PHP",
        "HTML", "CSS", "SQL", "React", "Angular", "Node.js",
        "Django", "Flask", "Git", "GitHub", "TypeScript"
    ],

    "Databases & Data": [
        "MySQL", "PostgreSQL", "MongoDB", "Oracle", "SQLite",
        "DBMS", "Data Analysis", "Data Visualization",
        "Excel", "Microsoft Excel", "Advanced Excel",
        "Power BI", "Tableau", "Pandas", "NumPy",
        "Data Cleaning", "Data Entry"
    ],

    "IT Support & Systems": [
        "Technical Support", "IT Support", "Troubleshooting",
        "Windows", "Linux", "Operating Systems", "Hardware",
        "Software Installation", "Active Directory",
        "Microsoft Office", "MS Office", "PowerPoint",
        "Word", "System Administration"
    ],

    "Networking & Security": [
        "Networking", "TCP/IP", "DNS", "DHCP", "LAN", "WAN",
        "Cybersecurity", "Network Security", "Ethical Hacking",
        "Information Security", "Firewall", "Phishing Detection",
        "Cryptography", "Wireshark"
    ],

    "Cloud & DevOps": [
        "AWS", "Microsoft Azure", "Google Cloud", "Docker",
        "Kubernetes", "Jenkins", "DevOps", "Cloud Computing"
    ],

    "AI & ML": [
        "Machine Learning", "Artificial Intelligence",
        "Deep Learning", "NLP", "Scikit-learn",
        "TensorFlow", "Keras", "PyTorch", "OpenCV",
        "Computer Vision", "OCR", "Support Vector Machine",
        "SVM", "KNN", "Data Mining"
    ],

    "Finance & Business": [
        "Accounting", "Financial Analysis", "Financial Reporting",
        "Financial Modelling", "Financial Modeling",
        "Bookkeeping", "Taxation", "AP/AR", "Payroll",
        "Budgeting", "Auditing", "Banking", "Business Analysis",
        "Business Operations", "Recruitment",
        "Human Resources", "HR", "Workday", "SAP", "Tally",
        "FP&A", "Forecasting", "Variance Analysis"
    ],

    "Professional Skills": [
        "Communication", "Leadership", "Problem Solving",
        "Teamwork", "Time Management", "Project Management",
        "Analytical Skills", "Critical Thinking",
        "Customer Service", "Presentation Skills",
        "Research", "Adaptability", "Attention to Detail"
    ]
}


# =========================================================
# SKILL DETECTION
# =========================================================

def contains_term(text, term):
    pattern = (
        r"(?<!\w)" +
        re.escape(term) +
        r"(?!\w)"
    )
    return bool(re.search(pattern, text, re.IGNORECASE))


def detect_skills(text):
    detected = {}

    if not text:
        return detected

    for category, skills in SKILL_DATABASE.items():
        found = []

        for skill in skills:
            if contains_term(text, skill):
                found.append(skill)

        if found:
            detected[category] = list(dict.fromkeys(found))

    return detected


# =========================================================
# OCR ENGINE
# =========================================================

@st.cache_resource
def load_ocr():
    return RapidOCR()


# =========================================================
# PROGRESS DISPLAY
# =========================================================

def show_progress(placeholder, message):
    placeholder.markdown(
        f"""
        <div class="progress-card">
            ⏳ {html.escape(message)}
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# PDF TEXT EXTRACTION + OCR
# =========================================================

def extract_resume_text(uploaded_file, progress_placeholder):
    document = None

    try:
        pdf_bytes = uploaded_file.getvalue()
        document = fitz.open(stream=pdf_bytes, filetype="pdf")

        extracted_pages = []
        used_ocr = False

        total_pages = len(document)

        if total_pages == 0:
            return "", False

        for page_number, page in enumerate(document):
            show_progress(
                progress_placeholder,
                f"Reading page {page_number + 1} of {total_pages}..."
            )

            page_text = page.get_text("text").strip()

            if len(page_text) < 30:
                used_ocr = True

                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    alpha=False
                )

                image_array = np.frombuffer(
                    pix.samples,
                    dtype=np.uint8
                ).reshape(
                    pix.height,
                    pix.width,
                    pix.n
                )

                if image_array.shape[-1] == 4:
                    image_array = image_array[:, :, :3]

                ocr = load_ocr()

                result, _ = ocr(image_array)

                if result:
                    ocr_lines = [
                        item[1]
                        for item in result
                        if item and len(item) > 1
                    ]

                    page_text = "\n".join(ocr_lines)

            extracted_pages.append(page_text)

        return "\n".join(extracted_pages).strip(), used_ocr

    except Exception as error:
        st.error(f"Error extracting resume text: {error}")
        return "", False

    finally:
        if document is not None:
            document.close()


# =========================================================
# ANALYSIS
# =========================================================

def analyze_match(resume_text, job_description):

    resume_skills = detect_skills(resume_text)
    job_skills = detect_skills(job_description)

    resume_skill_list = list(dict.fromkeys(
        skill
        for skills in resume_skills.values()
        for skill in skills
    ))

    job_skill_list = list(dict.fromkeys(
        skill
        for skills in job_skills.values()
        for skill in skills
    ))

    resume_lookup = {
        skill.lower()
        for skill in resume_skill_list
    }

    matched_skills = [
        skill
        for skill in job_skill_list
        if skill.lower() in resume_lookup
    ]

    missing_skills = [
        skill
        for skill in job_skill_list
        if skill.lower() not in resume_lookup
    ]

    skills_score = (
        len(matched_skills) / len(job_skill_list) * 100
        if job_skill_list else 0
    )

    similarity = 0

    if resume_text.strip() and job_description.strip():

        try:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )

            vectors = vectorizer.fit_transform([
                resume_text,
                job_description
            ])

            similarity = (
                cosine_similarity(
                    vectors[0:1],
                    vectors[1:2]
                )[0][0] * 100
            )

        except ValueError:
            similarity = 0

    return {
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "skills_score": round(skills_score, 2),
        "similarity": round(similarity, 2)
    }


# =========================================================
# PDF REPORT
# =========================================================


def create_pdf_report(results, filename):
    pdf = fitz.open()
    W, H = 595, 842
    margin = 42
    content_w = W - 2 * margin

    navy = (0.075, 0.105, 0.16)
    navy2 = (0.11, 0.15, 0.22)
    gold = (0.84, 0.71, 0.41)
    ink = (0.15, 0.17, 0.21)
    muted = (0.40, 0.44, 0.50)
    green = (0.12, 0.43, 0.28)
    green_bg = (0.91, 0.96, 0.92)
    red = (0.68, 0.20, 0.22)
    red_bg = (0.98, 0.92, 0.92)
    pale = (0.95, 0.96, 0.97)
    white = (1, 1, 1)

    page = None
    y = 0
    page_number = 0

    def add_page():
        nonlocal page, y, page_number
        page = pdf.new_page(width=W, height=H)
        page_number += 1
        page.draw_rect(fitz.Rect(0, 0, W, H), color=None, fill=white)
        page.draw_rect(fitz.Rect(0, 0, W, 12), color=None, fill=gold)
        y = 42

    def draw_small_header():
        nonlocal y
        page.insert_text(
            (margin, 34),
            "CAREERLENS  |  RESUME ANALYSIS",
            fontsize=8,
            fontname="helv",
            color=muted
        )
        page.draw_line(
            (margin, 44),
            (W - margin, 44),
            color=(0.86, 0.87, 0.89),
            width=0.7
        )
        y = 62

    def ensure_space(height):
        nonlocal y
        if y + height > H - 58:
            add_page()
            draw_small_header()

    def wrapped_lines(text, font, size, max_width):
        words = str(text).split()
        if not words:
            return [""]

        lines = []
        current = ""

        for word in words:
            candidate = f"{current} {word}".strip()

            if fitz.get_text_length(
                candidate,
                fontname=font,
                fontsize=size
            ) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word

        if current:
            lines.append(current)

        return lines

    def draw_wrapped(
        text,
        x=margin,
        size=9.5,
        color=ink,
        bold=False,
        max_width=content_w,
        line_gap=5,
        after=7
    ):
        nonlocal y

        font = "hebo" if bold else "helv"
        lines = wrapped_lines(text, font, size, max_width)
        line_h = size + line_gap

        ensure_space(len(lines) * line_h + after)

        for line in lines:
            page.insert_text(
                (x, y + size),
                line,
                fontsize=size,
                fontname=font,
                color=color
            )
            y += line_h

        y += after

    def section_heading(title, color=navy):
        nonlocal y

        ensure_space(36)
        y += 5

        page.draw_rect(
            fitz.Rect(margin, y, margin + 4, y + 18),
            color=None,
            fill=gold
        )

        page.insert_text(
            (margin + 13, y + 14),
            title.upper(),
            fontsize=11,
            fontname="hebo",
            color=color
        )

        y += 28

    def draw_skill_chips(skills, fg, bg, border):
        nonlocal y

        if not skills:
            draw_wrapped("None detected.", color=muted, size=9)
            return

        x = margin
        chip_h = 23
        gap_x = 7
        gap_y = 7

        for skill in skills:
            label = str(skill)
            font_size = 8.5

            text_w = fitz.get_text_length(
                label,
                fontname="helv",
                fontsize=font_size
            )

            chip_w = min(text_w + 20, content_w)

            if x + chip_w > W - margin:
                x = margin
                y += chip_h + gap_y

            if y + chip_h + gap_y > H - 58:
                add_page()
                draw_small_header()
                x = margin

            rect = fitz.Rect(
                x,
                y,
                x + chip_w,
                y + chip_h
            )

            page.draw_rect(
                rect,
                color=border,
                fill=bg,
                width=0.7
            )

            page.insert_text(
                (x + 10, y + 15),
                label,
                fontsize=font_size,
                fontname="helv",
                color=fg
            )

            x += chip_w + gap_x

        y += chip_h + 13

    add_page()

    # Main header
    page.draw_rect(
        fitz.Rect(0, 12, W, 190),
        color=None,
        fill=navy
    )

    page.insert_text(
        (margin, 62),
        "CAREERLENS",
        fontsize=25,
        fontname="hebo",
        color=gold
    )

    page.insert_text(
        (margin, 91),
        "Resume & Job Match Analysis Report",
        fontsize=13,
        fontname="hebo",
        color=white
    )

    safe_filename = str(filename or "Resume")
    safe_filename = safe_filename.replace("\\", "/").split("/")[-1]
    safe_filename = re.sub(r"\s+", " ", safe_filename).strip()
    safe_filename = re.sub(r"\s*_\s*", "_", safe_filename)
    safe_filename = re.sub(
        r"\s*\.\s*pdf$",
        ".pdf",
        safe_filename,
        flags=re.IGNORECASE
    )

    page.insert_textbox(
        fitz.Rect(margin, 108, W - margin, 137),
        f"Resume: {safe_filename}",
        fontsize=9,
        fontname="helv",
        color=(0.86, 0.88, 0.91),
        lineheight=1.2
    )

    y = 155

    # Score cards
    score_gap = 12
    card_w = (content_w - score_gap) / 2

    scores = [
        ("SKILLS MATCH", f"{results.get('skills_score', 0)}%"),
        ("TEXT SIMILARITY", f"{results.get('similarity', 0)}%")
    ]

    for i, (label, value) in enumerate(scores):
        x0 = margin + i * (card_w + score_gap)

        rect = fitz.Rect(
            x0,
            y,
            x0 + card_w,
            y + 72
        )

        page.draw_rect(
            rect,
            color=(0.23, 0.28, 0.36),
            fill=navy2,
            width=0.8
        )

        page.insert_text(
            (x0 + 15, y + 23),
            label,
            fontsize=8,
            fontname="hebo",
            color=(0.78, 0.81, 0.86)
        )

        page.insert_text(
            (x0 + 15, y + 54),
            value,
            fontsize=21,
            fontname="hebo",
            color=gold
        )

    y += 94

    # Matched skills
    section_heading("Matched skills", green)

    draw_skill_chips(
        results.get("matched_skills", []),
        green,
        green_bg,
        (0.72, 0.85, 0.76)
    )

    # Missing skills
    section_heading("Missing skills", red)

    draw_skill_chips(
        results.get("missing_skills", []),
        red,
        red_bg,
        (0.91, 0.76, 0.77)
    )

    # Resume skills by category
    section_heading("Skills detected in resume")

    resume_skills = results.get("resume_skills", {}) or {}

    if resume_skills:
        for category, skills in resume_skills.items():
            ensure_space(28)

            page.insert_text(
                (margin, y + 10),
                str(category),
                fontsize=9.5,
                fontname="hebo",
                color=navy
            )

            y += 18

            draw_skill_chips(
                skills,
                (0.23, 0.29, 0.37),
                pale,
                (0.84, 0.86, 0.89)
            )
    else:
        draw_wrapped(
            "No predefined skills were detected in the resume.",
            color=muted
        )

    # Disclaimer
    ensure_space(58)
    y += 4

    page.draw_rect(
        fitz.Rect(margin, y, W - margin, y + 48),
        color=(0.87, 0.88, 0.90),
        fill=(0.97, 0.97, 0.98),
        width=0.7
    )

    note = (
        "These scores represent detected skill overlap and text similarity. "
        "They do not predict hiring outcomes or guarantee job suitability."
    )

    page.insert_textbox(
        fitz.Rect(
            margin + 12,
            y + 10,
            W - margin - 12,
            y + 40
        ),
        note,
        fontsize=8.3,
        fontname="helv",
        color=muted,
        lineheight=1.25
    )

    # Footer and page numbers
    total_pages = len(pdf)

    for index, p in enumerate(pdf):
        p.draw_line(
            (margin, H - 42),
            (W - margin, H - 42),
            color=(0.86, 0.87, 0.89),
            width=0.7
        )

        p.insert_text(
            (margin, H - 25),
            "CareerLens  |  Resume analysis",
            fontsize=7.5,
            fontname="helv",
            color=muted
        )

        p.insert_text(
            (W - margin - 55, H - 25),
            f"Page {index + 1} of {total_pages}",
            fontsize=7.5,
            fontname="helv",
            color=muted
        )

    return pdf.tobytes(garbage=4, deflate=True)


# =========================================================
# HEADER
# =========================================================

# HEADER

st.markdown(
    "<h1 style='text-align:center; color:#e6c477;'>🎯 CareerLens</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h3 style='text-align:center; color:#d6b568;'>AI-Powered Resume & Job Match Analyser</h3>",
    unsafe_allow_html=True
)

st.markdown("""
<div class="welcome-card">
    <h3>Welcome to CareerLens!</h3>
    <p>
        Discover how closely your resume matches your dream job.
        Upload your resume, paste a job description, and let
        CareerLens analyse your skills and compatibility.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption("Powered by Python, Machine Learning and OCR")

st.divider()


# =========================================================
# RESUME UPLOAD
# =========================================================

st.markdown("### 📄 Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose your resume (PDF format)",
    type=["pdf"],
    help="Upload a PDF resume. Scanned PDFs are also supported."
)

if uploaded_file:

    current_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if current_hash != st.session_state.resume_hash:

        st.session_state.resume_text = ""
        st.session_state.analysis_results = None
        st.session_state.analysis_hash = ""
        st.session_state.resume_hash = current_hash

    st.markdown(
        f"""
        <div class="file-card">
            📄 <b>{html.escape(uploaded_file.name)}</b>
            <br>
            <small>
                File size: {uploaded_file.size / 1024:.2f} KB
            </small>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not st.session_state.resume_text:

        if st.button(
            "Extract Resume Text",
            key="extract_resume"
        ):

            progress_placeholder = st.empty()

            with st.spinner("Processing your resume..."):

                extracted_text, used_ocr = extract_resume_text(
                    uploaded_file,
                    progress_placeholder
                )

            progress_placeholder.empty()

            if extracted_text:

                st.session_state.resume_text = extracted_text

                st.session_state.analysis_results = None

                st.markdown(
                    """
                    <div class="status-card">
                        <span style="color:#ffffff !important;
                        -webkit-text-fill-color:#ffffff !important;">
                            ✓ Resume text extracted successfully!
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if used_ocr:
                    st.markdown("""
<div style="
    background-color:#1c2330;
    color:#ffffff;
    padding:14px;
    border:1px solid #d6b568;
    border-radius:10px;
">
    📄 OCR was used to extract text from scanned pages.
</div>
""", unsafe_allow_html=True)

            else:

                st.markdown(
                    """
                    <div class="warning-card">
                        No readable text was found in the uploaded PDF.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    if st.session_state.resume_text:

        st.markdown(
            """
            <div class="status-card">
                <span style="color:#ffffff !important;
                -webkit-text-fill-color:#ffffff !important;">
                    ✓ Resume text extracted successfully!
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander("View Extracted Resume Text"):

            st.text_area(
                "Extracted content",
                value=st.session_state.resume_text,
                height=250,
                disabled=True,
                key="extracted_resume_display"
            )


# =========================================================
# JOB DESCRIPTION
# =========================================================

st.markdown("### 💼 Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=220,
    placeholder=(
        "Example: We are looking for a candidate "
        "with Python, SQL, communication and problem-solving skills."
    ),
    key="job_description"
)


# =========================================================
# ANALYSE BUTTON
# =========================================================

st.divider()

analyse = st.button(
    "🔍 Analyse Resume & Job Match",
    use_container_width=True
)

if analyse:

    if not uploaded_file:

        st.warning("Please upload your resume first.")

    elif not st.session_state.resume_text:

        st.warning("Please extract your resume text first.")

    elif not job_description.strip():

        st.warning("Please enter a job description.")

    else:

        with st.spinner("Analysing your resume and job description..."):

            result = analyze_match(
                st.session_state.resume_text,
                job_description
            )

            st.session_state.analysis_results = result

            st.session_state.analysis_hash = hashlib.md5(
                (
                    st.session_state.resume_hash +
                    job_description
                ).encode("utf-8")
            ).hexdigest()

        st.success("Analysis completed successfully!")


# =========================================================
# DISPLAY RESULTS
# =========================================================

result = st.session_state.analysis_results

current_analysis_hash = hashlib.md5(
    (
        st.session_state.resume_hash +
        job_description
    ).encode("utf-8")
).hexdigest()

if result and st.session_state.analysis_hash == current_analysis_hash:

    st.divider()

    st.markdown("## 📊 Resume Analysis Results")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-number">
                    {result['skills_score']}%
                </div>
                <div class="result-label">
                    Skills Match Score
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-number">
                    {result['similarity']}%
                </div>
                <div class="result-label">
                    Text Similarity Score
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        "Scores show detected skill overlap and text similarity, "
        "not a prediction of hiring outcomes."
    )

    st.divider()

    # MATCHED SKILLS

    st.markdown("### ✅ Matched Skills")

    if result["matched_skills"]:

        for skill in result["matched_skills"]:

            st.markdown(
                f'<span class="skill-tag">{html.escape(skill)}</span>',
                unsafe_allow_html=True
            )

    else:

        st.info("No matching skills were detected.")

    st.divider()

    # MISSING SKILLS

    st.markdown("### ❌ Missing Skills")

    if result["missing_skills"]:

        for skill in result["missing_skills"]:

            st.markdown(
                f'<span class="missing-tag">{html.escape(skill)}</span>',
                unsafe_allow_html=True
            )

    else:

        st.success("Your resume contains all detected job-description skills.")

    st.divider()

    # RESUME SKILLS

    st.markdown("### 🧠 Skills Detected in Resume")

    if result["resume_skills"]:

        for category, skills in result["resume_skills"].items():

            with st.expander(
                f"{category} ({len(skills)} skills)"
            ):

                for skill in skills:

                    st.markdown(
                        f'<span class="skill-tag">{html.escape(skill)}</span>',
                        unsafe_allow_html=True
                    )

    else:

        st.info(
            "No predefined skills were detected in your resume."
        )

    st.divider()

    # CHART

    st.markdown("### 📈 Skills Match Overview")

    chart_data = pd.DataFrame({
        "Category": ["Matched Skills", "Missing Skills"],
        "Count": [
            len(result["matched_skills"]),
            len(result["missing_skills"])
        ]
    })

    st.bar_chart(
        chart_data.set_index("Category")
    )

    st.divider()

    # SUGGESTIONS

    st.markdown("### 💡 Suggestions")

    if result["skills_score"] >= 75:

        st.success(
            "Your resume contains many of the skills identified "
            "in the job description. Keep your relevant experience "
            "and projects clearly highlighted."
        )

    elif result["skills_score"] >= 40:

        st.info(
            "Your resume has some relevant skills. Focus on "
            "strengthening the missing skills and highlighting "
            "your practical experience."
        )

    else:

        st.warning(
            "Review the missing skills and identify which ones "
            "you can develop through coursework, projects and "
            "practical learning."
        )

    st.divider()

    # PDF DOWNLOAD

    st.markdown("### 📥 Download Analysis Report")

    pdf_bytes = create_pdf_report(
        result,
        uploaded_file.name if uploaded_file else "Resume"
    )

    st.download_button(
        label="📄 Download PDF Report",
        data=pdf_bytes,
        file_name="CareerLens_Analysis_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

    st.caption(
        "This report summarises detected skills and text similarity. "
        "It is not a hiring prediction."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    🎯 CareerLens | AI-Powered Resume & Job Match Analyser
    <br>
    Built with Python, Streamlit and Machine Learning
</div>
""", unsafe_allow_html=True)