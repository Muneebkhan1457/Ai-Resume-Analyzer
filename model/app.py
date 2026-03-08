import streamlit as st
from langchain_mistralai.chat_models import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import List
from pypdf import PdfReader
import json
import io

load_dotenv()

@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506", temperature=0.7)

model = get_model()

class ResumeAnalyzer(BaseModel):
    match_score: int
    missing_skills: List[str]
    strengths: List[str]
    suggestion: str

parser = PydanticOutputParser(pydantic_object=ResumeAnalyzer)

prompt_template = PromptTemplate(
    input_variables=["resume_text", "job_description", "format_instructions"],
    template="""
You are an expert AI recruiter.

Analyze the resume against the job description.

Resume:
{resume_text}

Job Description:
{job_description}

Instructions:
1. Compare resume skills with job requirements.
2. Calculate a match_score from 0 to 100.
3. Identify missing skills.
4. Identify strengths from the resume.
5. Give a short suggestion to improve the resume.

Return output strictly in JSON format.

{format_instructions}
"""
)

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(io.BytesIO(uploaded_file.read()))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

st.set_page_config(
    page_title="ResumeIQ — AI Resume Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Fira+Code:wght@400;500&display=swap');

:root {
    --coral:     #ff6b6b;
    --coral2:    #ff8e53;
    --orange:    #ff9a3c;
    --yellow:    #ffd166;
    --green:     #06d6a0;
    --green2:    #04a07a;
    --green-bg:  #e8fdf6;
    --red:       #ef4444;
    --red-bg:    #fff0f0;
    --blue:      #4361ee;
    --blue2:     #4cc9f0;
    --blue-bg:   #eef2ff;
    --purple:    #7c3aed;
    --amber:     #f59e0b;
    --amber-bg:  #fffbeb;
    --white:     #ffffff;
    --bg:        #f8f7ff;
    --bg2:       #f0eff8;
    --card:      #ffffff;
    --text:      #1e1b4b;
    --text2:     #4c4f8a;
    --text3:     #9397c4;
    --border:    #e4e3f4;
    --border2:   #d0cfed;
    --shadow:    0 1px 3px rgba(67,61,238,0.06), 0 4px 16px rgba(67,61,238,0.08);
    --shadow-lg: 0 4px 24px rgba(67,61,238,0.12), 0 12px 40px rgba(67,61,238,0.08);
    --font:      'Plus Jakarta Sans', sans-serif;
    --mono:      'Fira Code', monospace;
    --r:         12px;
    --r2:        16px;
    --r3:        20px;
}

html, body, [class*="css"] {
    font-family: var(--font) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
.stApp {
    background: var(--bg) !important;
    background-image:
        radial-gradient(ellipse 60% 40% at 80% 10%, rgba(255,107,107,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 40% 30% at 10% 90%, rgba(67,97,238,0.06) 0%, transparent 55%) !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
* { box-sizing: border-box; }

/* ══════════════════ HEADER ══ */
.app-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 35%, #ff6b6b 70%, #ff8e53 100%);
    padding: 2rem 3rem;
    display: flex; align-items: center; justify-content: space-between;
    position: relative; overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute; top: -50%; right: -10%; width: 400px; height: 400px;
    background: rgba(255,255,255,0.06); border-radius: 50%;
}
.app-header::after {
    content: '';
    position: absolute; bottom: -60%; left: 20%; width: 300px; height: 300px;
    background: rgba(255,255,255,0.04); border-radius: 50%;
}
.header-left { position: relative; z-index: 1; }
.header-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 100px;
    padding: 0.25rem 0.8rem;
    font-size: 0.7rem; font-weight: 600;
    color: white; letter-spacing: 0.08em;
    text-transform: uppercase; margin-bottom: 0.6rem;
}
.header-badge span { width:6px;height:6px;border-radius:50%;background:#06d6a0;box-shadow:0 0 8px #06d6a0; animation: glow 2s ease-in-out infinite; }
@keyframes glow { 0%,100%{opacity:1} 50%{opacity:0.5} }
.header-title {
    font-size: 2.6rem; font-weight: 800;
    color: white; line-height: 1.1; letter-spacing: -0.02em;
}
.header-title em { font-style: normal; color: var(--yellow); }
.header-sub {
    font-size: 0.95rem; font-weight: 400;
    color: rgba(255,255,255,0.8); margin-top: 0.4rem;
}
.header-right { position: relative; z-index: 1; }
.header-stats {
    display: flex; gap: 1.5rem;
}
.hstat {
    text-align: center;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: var(--r);
    padding: 0.7rem 1.2rem;
    backdrop-filter: blur(10px);
}
.hstat-num { font-size: 1.4rem; font-weight: 800; color: white; line-height: 1; }
.hstat-label { font-size: 0.62rem; font-weight: 500; color: rgba(255,255,255,0.7); margin-top: 0.2rem; letter-spacing: 0.06em; text-transform: uppercase; }

/* ══════════════════ LAYOUT ══ */
.main-wrapper {
    display: grid;
    grid-template-columns: 400px 1fr;
    min-height: calc(100vh - 120px);
    gap: 0;
}

/* ══════════════════ LEFT PANEL ══ */
.left-panel {
    background: var(--white);
    border-right: 1px solid var(--border);
    padding: 1.8rem;
    overflow-y: auto;
    display: flex; flex-direction: column; gap: 1.5rem;
}
.left-panel::-webkit-scrollbar { width: 4px; }
.left-panel::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 4px; }

.step-card {
    background: var(--bg);
    border: 1.5px solid var(--border);
    border-radius: var(--r2);
    overflow: hidden;
    transition: border-color 0.2s;
}
.step-card:hover { border-color: var(--border2); }
.step-header {
    padding: 1rem 1.2rem 0.8rem;
    display: flex; align-items: center; gap: 0.8rem;
    border-bottom: 1px solid var(--border);
    background: white;
}
.step-num {
    width: 28px; height: 28px; border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.7rem; font-weight: 800; flex-shrink: 0;
}
.step-num-1 { background: linear-gradient(135deg, #667eea, #764ba2); color: white; }
.step-num-2 { background: linear-gradient(135deg, #ff6b6b, #ff8e53); color: white; }
.step-title { font-size: 0.9rem; font-weight: 700; color: var(--text); }
.step-desc { font-size: 0.72rem; font-weight: 400; color: var(--text3); margin-top: 0.1rem; }
.step-body { padding: 1rem 1.2rem; }

/* pdf success card */
.pdf-success {
    background: linear-gradient(135deg, #e8fdf6, #f0fffe);
    border: 1.5px solid #a7f3d0;
    border-radius: var(--r);
    padding: 1rem 1.2rem;
    display: flex; align-items: center; gap: 0.9rem;
    margin-bottom: 0.8rem;
}
.pdf-success-icon {
    width: 40px; height: 40px; border-radius: 10px;
    background: linear-gradient(135deg, var(--green), var(--green2));
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; flex-shrink: 0;
}
.pdf-success-name { font-size: 0.82rem; font-weight: 700; color: var(--text); }
.pdf-success-meta { font-size: 0.7rem; font-weight: 400; color: var(--text3); margin-top: 0.15rem; }

/* analyze button container */
.btn-wrapper {
    background: white; border: 1.5px solid var(--border);
    border-radius: var(--r2); padding: 1.2rem;
}
.btn-tip {
    text-align: center; font-size: 0.7rem; font-weight: 500;
    color: var(--text3); margin-top: 0.6rem;
    display: flex; align-items: center; justify-content: center; gap: 0.3rem;
}

/* ══════════════════ TEXT AREA overrides ══ */
.stTextArea textarea {
    background: white !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--r) !important;
    color: var(--text) !important;
    font-family: var(--font) !important;
    font-size: 0.88rem !important;
    font-weight: 400 !important;
    line-height: 1.7 !important;
    padding: 0.9rem 1rem !important;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.stTextArea textarea:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(67,97,238,0.1) !important;
}
.stTextArea textarea::placeholder { color: var(--text3) !important; }
.stTextArea label { display: none !important; }
.stTextArea > div > div { background: transparent !important; border: none !important; }

/* ══════════════════ FILE UPLOADER ══ */
[data-testid="stFileUploader"] {
    background: white !important;
    border: 2px dashed var(--border2) !important;
    border-radius: var(--r2) !important;
    padding: 1.5rem !important;
    text-align: center !important;
    transition: all 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--blue) !important;
    background: var(--blue-bg) !important;
}
[data-testid="stFileUploader"] label { display: none !important; }
[data-testid="stFileUploader"] section { background: transparent !important; border: none !important; }
[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] p {
    font-family: var(--font) !important;
    font-size: 0.82rem !important; color: var(--text2) !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, var(--blue), var(--purple)) !important;
    border: none !important; border-radius: 100px !important;
    color: white !important;
    font-family: var(--font) !important; font-size: 0.78rem !important;
    font-weight: 600 !important; padding: 0.5rem 1.5rem !important;
    cursor: pointer !important;
}
[data-testid="stFileUploader"] small {
    color: var(--text3) !important;
    font-family: var(--font) !important; font-size: 0.68rem !important;
}

/* ══════════════════ BUTTONS ══ */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 40%, #ff6b6b 100%) !important;
    border: none !important;
    border-radius: 100px !important;
    color: white !important;
    font-family: var(--font) !important;
    font-size: 0.9rem !important; font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    padding: 0.85rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(102,126,234,0.4) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(102,126,234,0.5) !important;
}
.stButton > button:disabled {
    background: linear-gradient(135deg, #c4c4d4, #d0d0e0) !important;
    box-shadow: none !important; transform: none !important;
    cursor: not-allowed !important;
}

/* ══════════════════ RIGHT PANEL ══ */
.right-panel {
    padding: 2rem 2.5rem;
    overflow-y: auto;
    background: var(--bg);
}
.right-panel::-webkit-scrollbar { width: 4px; }
.right-panel::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 4px; }

/* section heading */
.results-heading {
    font-size: 1.4rem; font-weight: 800; color: var(--text);
    margin-bottom: 0.3rem; letter-spacing: -0.01em;
}
.results-sub { font-size: 0.82rem; font-weight: 400; color: var(--text3); margin-bottom: 1.5rem; }

/* ══════════════════ SCORE CARD ══ */
.score-card {
    background: white;
    border-radius: var(--r3);
    padding: 2rem;
    box-shadow: var(--shadow-lg);
    margin-bottom: 1.2rem;
    display: flex; align-items: center; gap: 2.5rem;
    border: 1.5px solid var(--border);
    position: relative; overflow: hidden;
}
.score-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 4px;
}
.score-card-strong::before { background: linear-gradient(90deg, var(--green), var(--blue2)); }
.score-card-moderate::before { background: linear-gradient(90deg, var(--amber), var(--orange)); }
.score-card-weak::before { background: linear-gradient(90deg, var(--red), var(--coral)); }

.score-circle {
    width: 120px; height: 120px; border-radius: 50%;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    flex-shrink: 0; position: relative;
}
.score-circle-strong { background: linear-gradient(135deg, #e8fdf6, #ccfbef); border: 3px solid var(--green); }
.score-circle-moderate { background: linear-gradient(135deg, #fffbeb, #fef3c7); border: 3px solid var(--amber); }
.score-circle-weak { background: linear-gradient(135deg, #fff0f0, #ffe4e6); border: 3px solid var(--red); }

.score-num-big { font-size: 2.8rem; font-weight: 800; line-height: 1; }
.score-num-strong { color: var(--green2); }
.score-num-moderate { color: var(--amber); }
.score-num-weak { color: var(--red); }
.score-denom { font-size: 0.65rem; font-weight: 600; color: var(--text3); letter-spacing: 0.1em; margin-top: 0.1rem; }

.score-info { flex: 1; }
.score-label { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.3rem; }
.score-label-strong { color: var(--green2); }
.score-label-moderate { color: var(--amber); }
.score-label-weak { color: var(--red); }
.score-verdict { font-size: 1.8rem; font-weight: 800; color: var(--text); letter-spacing: -0.02em; margin-bottom: 1rem; line-height: 1.1; }
.progress-track {
    background: var(--bg2); border-radius: 100px;
    height: 12px; overflow: hidden; margin-bottom: 0.5rem;
}
.progress-fill {
    height: 100%; border-radius: 100px;
    transition: width 0.8s ease;
}
.fill-strong { background: linear-gradient(90deg, var(--green), var(--blue2)); }
.fill-moderate { background: linear-gradient(90deg, var(--amber), var(--orange)); }
.fill-weak { background: linear-gradient(90deg, var(--coral), var(--red)); }
.progress-labels {
    display: flex; justify-content: space-between;
    font-size: 0.65rem; font-weight: 500; color: var(--text3);
}

/* ══════════════════ RESULT CARDS ══ */
.result-card {
    background: white; border-radius: var(--r2);
    box-shadow: var(--shadow); margin-bottom: 1rem;
    border: 1.5px solid var(--border); overflow: hidden;
}
.rc-header {
    padding: 1rem 1.4rem;
    display: flex; align-items: center; gap: 0.8rem;
    border-bottom: 1px solid var(--border);
}
.rc-icon {
    width: 34px; height: 34px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
}
.rc-icon-miss { background: var(--red-bg); }
.rc-icon-str  { background: var(--green-bg); }
.rc-icon-sugg { background: var(--blue-bg); }
.rc-icon-data { background: var(--amber-bg); }

.rc-title { font-size: 0.92rem; font-weight: 700; color: var(--text); }
.rc-desc  { font-size: 0.7rem; font-weight: 400; color: var(--text3); margin-top: 0.05rem; }
.rc-badge {
    margin-left: auto; font-size: 0.7rem; font-weight: 700;
    padding: 0.2rem 0.7rem; border-radius: 100px;
}
.badge-miss { background: var(--red-bg); color: var(--red); }
.badge-str  { background: var(--green-bg); color: var(--green2); }

.rc-body { padding: 1.2rem 1.4rem; }

/* pill tags */
.pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.pill {
    font-size: 0.75rem; font-weight: 600;
    padding: 0.35rem 0.9rem; border-radius: 100px;
    display: inline-flex; align-items: center; gap: 0.3rem;
}
.pill-miss {
    background: var(--red-bg); color: var(--red);
    border: 1.5px solid rgba(239,68,68,0.2);
}
.pill-miss::before { content: '✕'; font-size: 0.65rem; }
.pill-str {
    background: var(--green-bg); color: var(--green2);
    border: 1.5px solid rgba(6,214,160,0.25);
}
.pill-str::before { content: '✓'; font-size: 0.7rem; font-weight: 800; }

/* suggestion */
.sugg-box {
    background: var(--blue-bg); border-radius: var(--r);
    padding: 1.2rem 1.4rem;
    border-left: 4px solid var(--blue);
    font-size: 0.9rem; font-weight: 400;
    color: var(--text); line-height: 1.75;
}

/* structured data */
.data-table { width: 100%; }
.data-row {
    display: flex; gap: 1rem; align-items: flex-start;
    padding: 0.75rem 0; border-bottom: 1px solid var(--border);
}
.data-row:last-child { border-bottom: none; }
.data-key {
    font-family: var(--mono); font-size: 0.72rem; font-weight: 500;
    color: var(--blue); min-width: 140px; padding-top: 0.1rem;
}
.data-val {
    font-size: 0.82rem; font-weight: 400;
    color: var(--text2); line-height: 1.55;
}
.data-score-val {
    font-size: 1.3rem; font-weight: 800;
}

/* ══════════════════ EMPTY STATE ══ */
.empty-state {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    min-height: 60vh; text-align: center; padding: 3rem;
}
.empty-illustration {
    width: 100px; height: 100px;
    background: linear-gradient(135deg, var(--blue-bg), #e0e7ff);
    border-radius: 28px; display: flex; align-items: center; justify-content: center;
    font-size: 3rem; margin-bottom: 1.5rem;
    box-shadow: 0 8px 30px rgba(67,97,238,0.15);
}
.empty-title { font-size: 1.4rem; font-weight: 800; color: var(--text); margin-bottom: 0.5rem; }
.empty-sub { font-size: 0.88rem; font-weight: 400; color: var(--text3); line-height: 1.7; max-width: 320px; }

.steps-list { display: flex; flex-direction: column; gap: 0.8rem; margin-top: 1.5rem; max-width: 300px; }
.step-item {
    display: flex; align-items: center; gap: 0.8rem;
    background: white; border: 1.5px solid var(--border);
    border-radius: var(--r); padding: 0.7rem 1rem;
    text-align: left;
}
.step-item-num {
    width: 24px; height: 24px; border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.65rem; font-weight: 800; color: white; flex-shrink: 0;
}
.step-item-text { font-size: 0.78rem; font-weight: 500; color: var(--text2); }

/* ══════════════════ EXPANDER ══ */
.stExpander {
    background: white !important; border: 1.5px solid var(--border) !important;
    border-radius: var(--r2) !important; overflow: hidden !important;
    box-shadow: var(--shadow) !important;
}
.stExpander summary {
    font-family: var(--font) !important; font-size: 0.82rem !important;
    font-weight: 600 !important; color: var(--text) !important;
    padding: 0.8rem 1.2rem !important;
}

/* spinner */
.stSpinner > div { border-top-color: var(--blue) !important; }
.stAlert { border-radius: var(--r2) !important; font-family: var(--font) !important; font-size: 0.82rem !important; }
[data-testid="column"] { gap: 0 !important; }
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════
st.markdown("""
<div class="app-header">
  <div class="header-left">
    <div class="header-badge"><span></span> AI Powered · Live Analysis</div>
    <div class="header-title">Resume<em>IQ</em></div>
    <div class="header-sub">Upload your resume PDF · Paste a job description · Get instant AI analysis</div>
  </div>
  <div class="header-right">
    <div class="header-stats">
      <div class="hstat"><div class="hstat-num">95%</div><div class="hstat-label">Accuracy</div></div>
      <div class="hstat"><div class="hstat-num">2s</div><div class="hstat-label">Avg Speed</div></div>
      <div class="hstat"><div class="hstat-num">AI</div><div class="hstat-label">Mistral</div></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  TWO COLUMN LAYOUT
# ══════════════════════════════════════════
left_col, right_col = st.columns([1.1, 2])

# ════════ LEFT ════════
with left_col:
    st.markdown('<div class="left-panel">', unsafe_allow_html=True)

    # Step 1: PDF Upload
    st.markdown("""
    <div class="step-card">
      <div class="step-header">
        <div class="step-num step-num-1">1</div>
        <div>
          <div class="step-title">Upload Resume PDF</div>
          <div class="step-desc">We'll extract the text automatically</div>
        </div>
      </div>
      <div class="step-body">
    """, unsafe_allow_html=True)

    uploaded_pdf = st.file_uploader(
        "Resume PDF",
        type=["pdf"],
        label_visibility="collapsed",
        key="pdf_upload"
    )

    resume_text = ""
    pdf_pages = 0
    if uploaded_pdf is not None:
        try:
            resume_text = extract_text_from_pdf(uploaded_pdf)
            pdf_bytes = uploaded_pdf.getvalue()
            pdf_pages = len(PdfReader(io.BytesIO(pdf_bytes)).pages)
            size_kb = len(pdf_bytes) // 1024
            words = len(resume_text.split())

            st.markdown(f"""
            <div class="pdf-success">
              <div class="pdf-success-icon">✅</div>
              <div>
                <div class="pdf-success-name">{uploaded_pdf.name}</div>
                <div class="pdf-success-meta">{pdf_pages} page{"s" if pdf_pages>1 else ""} · {size_kb} KB · {words:,} words extracted</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("👁 Preview Extracted Text"):
                preview = resume_text[:700] + ("…" if len(resume_text) > 700 else "")
                st.markdown(f"""
                <div style="font-family:'Fira Code',monospace;font-size:0.72rem;
                    color:#4c4f8a;background:#f8f7ff;border-radius:8px;
                    padding:1rem;line-height:1.7;white-space:pre-wrap;
                    max-height:160px;overflow-y:auto;">{preview}</div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Could not read PDF: {str(e)}")

    st.markdown("</div></div>", unsafe_allow_html=True)

    # Step 2: Job Description
    st.markdown("""
    <div class="step-card">
      <div class="step-header">
        <div class="step-num step-num-2">2</div>
        <div>
          <div class="step-title">Job Description</div>
          <div class="step-desc">Paste the full JD you want to match</div>
        </div>
      </div>
      <div class="step-body">
    """, unsafe_allow_html=True)

    job_description = st.text_area(
        "Job Description",
        height=200,
        placeholder="Paste the job description here…\n\nInclude role, responsibilities,\nrequired skills, experience level, etc.",
        label_visibility="collapsed",
        key="jd_input"
    )
    st.markdown("</div></div>", unsafe_allow_html=True)

    # Analyze button
    can_analyze = bool(resume_text and job_description.strip())
    st.markdown('<div class="btn-wrapper">', unsafe_allow_html=True)
    analyze_btn = st.button("🎯  Analyze My Resume", disabled=not can_analyze, key="analyze_btn")
    if not can_analyze:
        missing = []
        if not resume_text: missing.append("PDF resume")
        if not job_description.strip(): missing.append("job description")
        st.markdown(f'<div class="btn-tip">⚠️ Please add: {" & ".join(missing)}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="btn-tip">✅ Ready to analyze!</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # end left-panel

# ════════ RIGHT ════════
with right_col:
    st.markdown('<div class="right-panel">', unsafe_allow_html=True)

    if analyze_btn and can_analyze:
        with st.spinner("🤖 Analyzing your resume against the job description…"):
            final_prompt = prompt_template.format(
                resume_text=resume_text,
                job_description=job_description,
                format_instructions=parser.get_format_instructions()
            )
            response = model.invoke([HumanMessage(content=final_prompt)])

        try:
            raw = response.content.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1]
                raw = raw.rsplit("```", 1)[0].strip()

            analysis = parser.parse(raw)
            score = analysis.match_score

            if score >= 75:
                tier = "strong"
                verdict = "Strong Match 🎉"
                color = "#06d6a0"
            elif score >= 45:
                tier = "moderate"
                verdict = "Moderate Match 📈"
                color = "#f59e0b"
            else:
                tier = "weak"
                verdict = "Needs Work 💪"
                color = "#ef4444"

            st.markdown(f"""
            <div class="results-heading">Analysis Results</div>
            <div class="results-sub">Based on your resume and the job description provided</div>
            """, unsafe_allow_html=True)

            # ── Score Card ──
            st.markdown(f"""
            <div class="score-card score-card-{tier}">
              <div class="score-circle score-circle-{tier}">
                <div class="score-num-big score-num-{tier}">{score}</div>
                <div class="score-denom">OUT OF 100</div>
              </div>
              <div class="score-info">
                <div class="score-label score-label-{tier}">Match Score</div>
                <div class="score-verdict">{verdict}</div>
                <div class="progress-track">
                  <div class="progress-fill fill-{tier}" style="width:{score}%"></div>
                </div>
                <div class="progress-labels">
                  <span>0</span><span>25</span><span>50</span><span>75</span><span>100</span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Missing + Strengths ──
            c1, c2 = st.columns(2)

            with c1:
                miss_pills = "".join(f'<span class="pill pill-miss">{s}</span>' for s in analysis.missing_skills) \
                    or '<span style="font-size:0.82rem;color:#06d6a0;font-weight:600">✓ Full coverage!</span>'
                st.markdown(f"""
                <div class="result-card">
                  <div class="rc-header">
                    <div class="rc-icon rc-icon-miss">❌</div>
                    <div>
                      <div class="rc-title">Missing Skills</div>
                      <div class="rc-desc">Skills to add to your resume</div>
                    </div>
                    <span class="rc-badge badge-miss">{len(analysis.missing_skills)}</span>
                  </div>
                  <div class="rc-body"><div class="pill-row">{miss_pills}</div></div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                str_pills = "".join(f'<span class="pill pill-str">{s}</span>' for s in analysis.strengths) \
                    or '<span style="font-size:0.82rem;color:#9ca3af;">None found</span>'
                st.markdown(f"""
                <div class="result-card">
                  <div class="rc-header">
                    <div class="rc-icon rc-icon-str">✅</div>
                    <div>
                      <div class="rc-title">Your Strengths</div>
                      <div class="rc-desc">Skills that match the role</div>
                    </div>
                    <span class="rc-badge badge-str">{len(analysis.strengths)}</span>
                  </div>
                  <div class="rc-body"><div class="pill-row">{str_pills}</div></div>
                </div>
                """, unsafe_allow_html=True)

            # ── Suggestion ──
            st.markdown(f"""
            <div class="result-card">
              <div class="rc-header">
                <div class="rc-icon rc-icon-sugg">💡</div>
                <div>
                  <div class="rc-title">AI Recommendation</div>
                  <div class="rc-desc">How to improve your match score</div>
                </div>
              </div>
              <div class="rc-body">
                <div class="sugg-box">{analysis.suggestion}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Structured Data ──
            miss_str = ", ".join(analysis.missing_skills) if analysis.missing_skills else "None"
            str_str  = ", ".join(analysis.strengths)      if analysis.strengths      else "None"

            st.markdown(f"""
            <div class="result-card">
              <div class="rc-header">
                <div class="rc-icon rc-icon-data">📊</div>
                <div>
                  <div class="rc-title">Structured Output</div>
                  <div class="rc-desc">Raw parsed data from the model</div>
                </div>
              </div>
              <div class="rc-body">
                <div class="data-table">
                  <div class="data-row">
                    <span class="data-key">match_score</span>
                    <span class="data-val data-score-val" style="color:{color}">{analysis.match_score}</span>
                  </div>
                  <div class="data-row">
                    <span class="data-key">missing_skills</span>
                    <span class="data-val">{miss_str}</span>
                  </div>
                  <div class="data-row">
                    <span class="data-key">strengths</span>
                    <span class="data-val">{str_str}</span>
                  </div>
                  <div class="data-row">
                    <span class="data-key">suggestion</span>
                    <span class="data-val">{analysis.suggestion}</span>
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("🔍 View Raw JSON Output"):
                st.code(raw, language="json")

        except Exception as e:
            st.error(f"⚠️ Parsing failed: {str(e)}")
            with st.expander("🔍 Debug: Raw Response"):
                st.code(response.content)

    else:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-illustration">🎯</div>
          <div class="empty-title">Ready to Analyze</div>
          <div class="empty-sub">Your AI-powered resume analysis will appear here. Follow these steps to get started:</div>
          <div class="steps-list">
            <div class="step-item">
              <div class="step-item-num" style="background:linear-gradient(135deg,#667eea,#764ba2)">1</div>
              <div class="step-item-text">Upload your resume as a PDF file</div>
            </div>
            <div class="step-item">
              <div class="step-item-num" style="background:linear-gradient(135deg,#ff6b6b,#ff8e53)">2</div>
              <div class="step-item-text">Paste the job description you're targeting</div>
            </div>
            <div class="step-item">
              <div class="step-item-num" style="background:linear-gradient(135deg,#06d6a0,#4cc9f0)">3</div>
              <div class="step-item-text">Click Analyze and get instant AI insights</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)