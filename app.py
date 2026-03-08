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

# ── Model ──
@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506", temperature=0.7)

model = get_model()

# ── Pydantic ──
class ResumeAnalyzer(BaseModel):
    match_score: int
    missing_skills: List[str]
    strengths: List[str]
    suggestion: str

parser = PydanticOutputParser(pydantic_object=ResumeAnalyzer)

# ── Prompt ──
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

# ── PDF extractor ──
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(io.BytesIO(uploaded_file.read()))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

# ── Page Config ──
st.set_page_config(
    page_title="ResumeIQ — PDF Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Syne:wght@400;600;700;800&family=Lora:ital,wght@0,400;0,600;1,400&display=swap');

:root {
    --bg:      #07080f;
    --bg2:     #0c0d18;
    --bg3:     #10121f;
    --bg4:     #141728;
    --blue:    #4f8ef7;
    --blue2:   #7eb3ff;
    --blue3:   #bdd5ff;
    --teal:    #00e5c3;
    --amber:   #f59e0b;
    --red:     #ff4d6a;
    --green:   #22c55e;
    --violet:  #a78bfa;
    --dim:     #1e2235;
    --dim2:    #2a2f4a;
    --text:    #e8eaf6;
    --textmid: #8b90b8;
    --textdim: #4a5075;
    --border:  rgba(79,142,247,0.12);
    --border2: rgba(79,142,247,0.22);
    --mono:    'Share Tech Mono', monospace;
    --display: 'Syne', sans-serif;
    --serif:   'Lora', Georgia, serif;
}

html, body, [class*="css"] {
    font-family: var(--display);
    background-color: var(--bg);
    color: var(--text);
}
.stApp {
    background: var(--bg);
    background-image:
        radial-gradient(ellipse 70% 40% at 10% 0%, rgba(79,142,247,0.09) 0%, transparent 60%),
        radial-gradient(ellipse 50% 35% at 90% 100%, rgba(0,229,195,0.06) 0%, transparent 55%),
        radial-gradient(ellipse 40% 60% at 60% 30%, rgba(167,139,250,0.04) 0%, transparent 70%);
}
.stApp::before {
    content:'';
    position:fixed; top:0;left:0;right:0;bottom:0;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='400' height='400'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='400' height='400' filter='url(%23n)' opacity='0.022'/%3E%3C/svg%3E");
    pointer-events:none; z-index:0; opacity:0.5;
}
#MainMenu, footer, header { visibility:hidden; }
.block-container { padding:0 !important; max-width:100% !important; }
*,*::before,*::after { box-sizing:border-box; }

/* ── Masthead ── */
.masthead {
    background: var(--bg2);
    border-bottom: 1px solid var(--border2);
    padding: 1.4rem 2.5rem;
    display: flex; align-items: center; justify-content: space-between;
    position: relative; z-index: 1;
}
.masthead::after {
    content:'';
    position:absolute; bottom:0; left:0; right:0; height:1px;
    background: linear-gradient(90deg, transparent 0%, var(--blue) 30%, var(--teal) 70%, transparent 100%);
    opacity:0.3;
}
.brand-row { display:flex; align-items:center; gap:1rem; }
.brand-icon {
    width:38px; height:38px;
    background: linear-gradient(135deg, var(--blue) 0%, var(--teal) 100%);
    display:flex; align-items:center; justify-content:center;
    font-family:var(--serif); font-size:1.1rem; font-style:italic;
    color:#fff; font-weight:600;
    box-shadow: 0 0 20px rgba(79,142,247,0.35);
}
.brand-name {
    font-family:var(--display); font-size:1.5rem; font-weight:800;
    letter-spacing:0.1em; color:var(--text);
}
.brand-name span { color:var(--blue2); }
.brand-sub {
    font-family:var(--mono); font-size:0.55rem;
    letter-spacing:0.22em; text-transform:uppercase;
    color:var(--textdim); margin-top:0.15rem;
}
.status-row { display:flex; align-items:center; gap:0.5rem; }
.status-dot {
    width:7px; height:7px; border-radius:50%;
    background:var(--green); box-shadow:0 0 8px var(--green);
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.5} }
.status-text { font-family:var(--mono); font-size:0.6rem; color:var(--textdim); letter-spacing:0.1em; }

/* ── Main grid ── */
.main-grid {
    display:grid; grid-template-columns:420px 1fr;
    min-height: calc(100vh - 72px);
    position: relative; z-index:1;
}

/* ── Left panel: inputs ── */
.left-panel {
    background:var(--bg2);
    border-right:1px solid var(--border2);
    padding:0; display:flex; flex-direction:column;
    overflow-y:auto;
}
.left-panel::-webkit-scrollbar { width:3px; }
.left-panel::-webkit-scrollbar-thumb { background:var(--dim2); }

.panel-section {
    padding:1.4rem 1.6rem;
    border-bottom:1px solid var(--border);
}
.panel-section:last-child { border-bottom:none; flex:1; }
.section-eyebrow {
    font-family:var(--mono); font-size:0.55rem;
    letter-spacing:0.28em; text-transform:uppercase;
    color:var(--blue); margin-bottom:0.8rem;
    display:flex; align-items:center; gap:0.5rem;
}
.section-eyebrow::before {
    content:''; display:inline-block;
    width:16px; height:1px; background:var(--blue); opacity:0.5;
}
.section-title {
    font-family:var(--display); font-size:1rem; font-weight:700;
    color:var(--text); margin-bottom:0.4rem;
}
.section-desc {
    font-family:var(--display); font-size:0.75rem; font-weight:300;
    color:var(--textdim); line-height:1.5; margin-bottom:1rem;
}

/* ── PDF upload zone ── */
.upload-zone {
    border:1.5px dashed var(--border2);
    background:var(--bg3);
    padding:1.5rem 1rem;
    text-align:center;
    transition:all 0.2s;
    cursor:pointer;
    position:relative;
}
.upload-zone:hover { border-color:var(--blue); background:var(--bg4); }
.upload-icon { font-size:1.8rem; margin-bottom:0.5rem; }
.upload-label { font-family:var(--mono); font-size:0.65rem; color:var(--textdim); letter-spacing:0.1em; }

/* PDF card */
.pdf-card {
    background:var(--bg3); border:1px solid var(--border2);
    border-left:3px solid var(--blue);
    padding:0.9rem 1.1rem;
    display:flex; align-items:center; gap:0.8rem;
}
.pdf-icon { font-size:1.4rem; }
.pdf-info {}
.pdf-name { font-family:var(--mono); font-size:0.68rem; color:var(--blue2); }
.pdf-meta { font-family:var(--display); font-size:0.65rem; font-weight:300; color:var(--textdim); margin-top:0.15rem; }

/* text extracted preview */
.text-preview {
    background:var(--bg4); border:1px solid var(--border);
    padding:0.8rem 1rem; margin-top:0.8rem; max-height:120px; overflow-y:auto;
    font-family:var(--mono); font-size:0.6rem; color:var(--textdim);
    line-height:1.7; white-space:pre-wrap;
}
.text-preview::-webkit-scrollbar { width:2px; }
.text-preview::-webkit-scrollbar-thumb { background:var(--dim2); }

/* ── Text areas ── */
.stTextArea textarea {
    background:var(--bg3) !important; border:1px solid var(--border) !important;
    border-radius:0 !important; color:var(--text) !important;
    font-family:var(--display) !important; font-size:0.85rem !important;
    font-weight:300 !important; line-height:1.7 !important;
    padding:0.9rem !important; caret-color:var(--blue) !important;
    transition:border-color 0.2s, box-shadow 0.2s;
}
.stTextArea textarea:focus {
    border-color:var(--blue) !important;
    box-shadow:0 0 0 2px rgba(79,142,247,0.12), 0 0 16px rgba(79,142,247,0.06) !important;
}
.stTextArea textarea::placeholder { color:var(--textdim) !important; font-style:italic !important; }
.stTextArea label {
    font-family:var(--mono) !important; font-size:0.55rem !important;
    letter-spacing:0.25em !important; text-transform:uppercase !important;
    color:var(--blue) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background:var(--bg3) !important; border:1.5px dashed var(--border2) !important;
    border-radius:0 !important; padding:1rem !important;
}
[data-testid="stFileUploader"] label {
    font-family:var(--mono) !important; font-size:0.55rem !important;
    letter-spacing:0.25em !important; text-transform:uppercase !important;
    color:var(--blue) !important;
}
[data-testid="stFileUploader"] section {
    background:transparent !important; border:none !important;
}
[data-testid="stFileUploader"] button {
    background:var(--bg4) !important; border:1px solid var(--border2) !important;
    color:var(--blue2) !important; border-radius:0 !important;
    font-family:var(--mono) !important; font-size:0.62rem !important;
    letter-spacing:0.1em !important;
}
[data-testid="stFileUploader"] small { color:var(--textdim) !important; font-family:var(--mono) !important; font-size:0.58rem !important; }

/* ── Analyze button ── */
.stButton > button {
    background:linear-gradient(135deg, var(--blue) 0%, #3b6fd4 100%) !important;
    border:none !important; border-radius:0 !important;
    color:#fff !important;
    font-family:var(--display) !important; font-size:0.8rem !important;
    font-weight:700 !important; letter-spacing:0.18em !important;
    text-transform:uppercase !important;
    padding:0.9rem 2rem !important; width:100% !important;
    transition:all 0.15s !important;
}
.stButton > button:hover {
    background:linear-gradient(135deg, var(--blue2) 0%, var(--blue) 100%) !important;
    box-shadow:0 0 30px rgba(79,142,247,0.4) !important;
}
.stButton > button:disabled {
    opacity:0.35 !important; cursor:not-allowed !important;
}

/* ── Right panel: results ── */
.right-panel {
    padding:2rem 2.5rem;
    overflow-y:auto;
}
.right-panel::-webkit-scrollbar { width:3px; }
.right-panel::-webkit-scrollbar-thumb { background:var(--dim2); }

/* ── Empty state ── */
.empty-state {
    display:flex; flex-direction:column;
    align-items:center; justify-content:center;
    min-height:65vh; text-align:center;
}
.empty-icon {
    font-size:3.5rem; margin-bottom:1.2rem; opacity:0.18;
    filter:grayscale(100%);
}
.empty-title {
    font-family:var(--display); font-size:1.4rem; font-weight:700;
    color:var(--textdim); letter-spacing:0.04em; margin-bottom:0.4rem;
}
.empty-sub {
    font-family:var(--mono); font-size:0.62rem;
    color:var(--textdim); letter-spacing:0.1em;
    line-height:1.7; max-width:320px;
}

/* ── Score card ── */
.score-card {
    background:var(--bg2); border:1px solid var(--border2);
    border-top:3px solid var(--blue);
    padding:1.5rem 2rem; margin-bottom:1.2rem;
    display:flex; align-items:center; gap:2.5rem;
    position:relative; overflow:hidden;
}
.score-card::after {
    content:'';
    position:absolute; right:0; top:0; bottom:0; width:200px;
    background:linear-gradient(90deg, transparent, rgba(79,142,247,0.03));
}
.score-big {
    font-family:var(--display); font-size:5.5rem; font-weight:800;
    line-height:1; min-width:120px; text-align:center;
}
.score-denom {
    font-family:var(--mono); font-size:0.6rem;
    color:var(--textdim); letter-spacing:0.2em; text-align:center; margin-top:0.2rem;
}
.score-right { flex:1; }
.score-eyebrow {
    font-family:var(--mono); font-size:0.55rem;
    letter-spacing:0.25em; text-transform:uppercase;
    color:var(--textdim); margin-bottom:0.3rem;
}
.score-verdict {
    font-family:var(--display); font-size:1.4rem; font-weight:800;
    letter-spacing:0.06em; margin-bottom:0.8rem;
}
.score-track {
    background:var(--bg3); border:1px solid var(--dim);
    height:10px; overflow:hidden; position:relative;
}
.score-fill {
    height:100%; position:relative;
    background-image: repeating-linear-gradient(
        90deg, transparent, transparent 8px,
        rgba(0,0,0,0.2) 8px, rgba(0,0,0,0.2) 10px
    );
}
.score-ticks {
    display:flex; justify-content:space-between; margin-top:0.3rem;
}
.score-tick { font-family:var(--mono); font-size:0.52rem; color:var(--textdim); }

/* ── Result blocks ── */
.rblock {
    background:var(--bg2); border:1px solid var(--border);
    overflow:hidden; margin-bottom:1rem;
}
.rblock-header {
    background:var(--bg3); border-bottom:1px solid var(--border);
    padding:0.55rem 1.2rem;
    display:flex; align-items:center; gap:0.5rem;
}
.rblock-icon { font-size:0.7rem; }
.rblock-title { font-family:var(--mono); font-size:0.58rem; letter-spacing:0.25em; text-transform:uppercase; }
.rblock-count {
    margin-left:auto; font-family:var(--mono); font-size:0.58rem;
    color:var(--textdim); background:var(--bg); border:1px solid var(--dim);
    padding:0.1rem 0.5rem;
}
.rblock-body { padding:1rem 1.2rem; }

/* pills */
.pill-wrap { display:flex; flex-wrap:wrap; gap:0.4rem; }
.pill { font-family:var(--mono); font-size:0.6rem; letter-spacing:0.06em; padding:0.3rem 0.7rem; border:1px solid; }
.pill-miss { color:var(--red); border-color:rgba(255,77,106,0.35); background:rgba(255,77,106,0.07); }
.pill-miss::before { content:'✗ '; opacity:0.65; }
.pill-str  { color:var(--teal); border-color:rgba(0,229,195,0.3); background:rgba(0,229,195,0.05); }
.pill-str::before  { content:'✓ '; opacity:0.65; }

/* suggestion */
.sugg-prompt { font-family:var(--mono); font-size:0.6rem; color:var(--textdim); margin-bottom:0.5rem; }
.sugg-prompt span { color:var(--blue2); }
.sugg-text {
    font-family:var(--display); font-size:0.95rem; font-weight:300;
    color:var(--text); line-height:1.8;
    border-left:2px solid var(--dim2); padding-left:1rem;
}

/* struct block */
.sblock {
    background:var(--bg2); border:1px solid var(--border);
    border-left:3px solid var(--amber); overflow:hidden; margin-bottom:1rem;
}
.sblock-header {
    background:var(--bg3); border-bottom:1px solid var(--border);
    padding:0.55rem 1.2rem; display:flex; align-items:center; gap:0.5rem;
}
.sblock-title { font-family:var(--mono); font-size:0.58rem; letter-spacing:0.25em; text-transform:uppercase; color:var(--amber); }
.sblock-body { padding:0.5rem 1.2rem; }
.srow {
    display:flex; gap:1rem; padding:0.5rem 0;
    border-bottom:1px solid rgba(30,34,53,0.9); align-items:flex-start;
}
.srow:last-child { border-bottom:none; }
.srow-key {
    font-family:var(--mono); font-size:0.58rem; letter-spacing:0.1em;
    text-transform:uppercase; color:var(--amber); min-width:140px;
    padding-top:0.1rem; opacity:0.85;
}
.srow-key::before { content:'› '; }
.srow-val { font-family:var(--mono); font-size:0.68rem; color:var(--text); line-height:1.65; }

/* stExpander */
.stExpander { border:1px solid var(--border) !important; border-radius:0 !important; background:var(--bg2) !important; margin-bottom:1rem !important; }
.stExpander summary { font-family:var(--mono) !important; font-size:0.58rem !important; letter-spacing:0.2em !important; text-transform:uppercase !important; color:var(--textdim) !important; }

/* spinner */
.stSpinner > div { border-top-color:var(--blue) !important; }
.stAlert { border-radius:0 !important; font-family:var(--mono) !important; font-size:0.72rem !important; }
[data-testid="column"] { gap:0 !important; }

::-webkit-scrollbar { width:3px; }
::-webkit-scrollbar-track { background:var(--bg); }
::-webkit-scrollbar-thumb { background:var(--dim2); }
::-webkit-scrollbar-thumb:hover { background:var(--blue); }
</style>
""", unsafe_allow_html=True)

# ── Masthead ──
st.markdown("""
<div class="masthead">
  <div class="brand-row">
    <div class="brand-icon">R</div>
    <div>
      <div class="brand-name">Resume<span>IQ</span></div>
      <div class="brand-sub">PDF Resume Intelligence · Mistral AI + LangChain</div>
    </div>
  </div>
  <div class="status-row">
    <span class="status-dot"></span>
    <span class="status-text">Engine Online · mistral-small-2506</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Two-column layout ──
left_col, right_col = st.columns([1.1, 2])

# ════════ LEFT: INPUTS ════════
with left_col:
    st.markdown('<div class="left-panel">', unsafe_allow_html=True)

    # ── PDF Upload section ──
    st.markdown("""
    <div class="panel-section">
      <div class="section-eyebrow">01</div>
      <div class="section-title">Upload Resume PDF</div>
      <div class="section-desc">Upload your resume as a PDF file. Text will be extracted automatically.</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_pdf = st.file_uploader(
        "Resume PDF",
        type=["pdf"],
        label_visibility="collapsed",
        key="pdf_upload"
    )

    resume_text = ""
    if uploaded_pdf is not None:
        try:
            resume_text = extract_text_from_pdf(uploaded_pdf)
            pages = len(PdfReader(io.BytesIO(uploaded_pdf.getvalue())).pages)
            size_kb = len(uploaded_pdf.getvalue()) // 1024

            st.markdown(f"""
            <div style="padding:0 1.6rem 0.5rem">
              <div class="pdf-card">
                <div class="pdf-icon">📄</div>
                <div class="pdf-info">
                  <div class="pdf-name">{uploaded_pdf.name}</div>
                  <div class="pdf-meta">{pages} page{"s" if pages>1 else ""} · {size_kb} KB · {len(resume_text.split())} words extracted</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("Preview Extracted Text"):
                st.markdown(f'<div class="text-preview">{resume_text[:800]}{"…" if len(resume_text)>800 else ""}</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Failed to read PDF: {str(e)}")

    # ── JD section ──
    st.markdown("""
    <div class="panel-section">
      <div class="section-eyebrow">02</div>
      <div class="section-title">Job Description</div>
      <div class="section-desc">Paste the full job description to match against your resume.</div>
    </div>
    """, unsafe_allow_html=True)

    job_description = st.text_area(
        "Job Description",
        height=220,
        placeholder="Paste the job description here…\n\nRole responsibilities, required skills,\nnice-to-haves, experience level, etc.",
        label_visibility="collapsed",
        key="jd_input"
    )

    # ── Analyze button ──
    st.markdown('<div style="padding:1rem 1.6rem 1.6rem">', unsafe_allow_html=True)
    can_analyze = bool(resume_text and job_description.strip())
    analyze_btn = st.button(
        "⚡  Analyze Resume",
        disabled=not can_analyze,
        key="analyze_btn"
    )
    if not can_analyze:
        st.markdown('<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.58rem;color:#4a5075;text-align:center;margin-top:0.5rem;letter-spacing:0.1em">Upload PDF + paste JD to enable</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ════════ RIGHT: RESULTS ════════
with right_col:
    st.markdown('<div class="right-panel">', unsafe_allow_html=True)

    if analyze_btn and can_analyze:
        with st.spinner("Analyzing resume against job description…"):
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
                sc, verdict = "#00e5c3", "STRONG MATCH"
            elif score >= 45:
                sc, verdict = "#f59e0b", "MODERATE MATCH"
            else:
                sc, verdict = "#ff4d6a", "WEAK MATCH"

            # ── Score card ──
            st.markdown(f"""
            <div class="score-card">
              <div>
                <div class="score-big" style="color:{sc};text-shadow:0 0 30px {sc}44">{score}</div>
                <div class="score-denom">/ 100</div>
              </div>
              <div class="score-right">
                <div class="score-eyebrow">// match_score</div>
                <div class="score-verdict" style="color:{sc}">{verdict}</div>
                <div class="score-track">
                  <div class="score-fill" style="width:{score}%;background:{sc}"></div>
                </div>
                <div class="score-ticks">
                  <span class="score-tick">0</span>
                  <span class="score-tick">25</span>
                  <span class="score-tick">50</span>
                  <span class="score-tick">75</span>
                  <span class="score-tick">100</span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Missing + Strengths ──
            c1, c2 = st.columns(2)
            miss_pills = "".join(f'<span class="pill pill-miss">{s}</span>' for s in analysis.missing_skills) \
                or '<span style="font-family:\'Share Tech Mono\',monospace;font-size:0.68rem;color:#4a5075">// none — great coverage</span>'
            str_pills = "".join(f'<span class="pill pill-str">{s}</span>' for s in analysis.strengths) \
                or '<span style="font-family:\'Share Tech Mono\',monospace;font-size:0.68rem;color:#4a5075">// none detected</span>'

            with c1:
                st.markdown(f"""
                <div class="rblock">
                  <div class="rblock-header">
                    <span class="rblock-icon" style="color:#ff4d6a">✗</span>
                    <span class="rblock-title" style="color:#ff4d6a">Missing Skills</span>
                    <span class="rblock-count">{len(analysis.missing_skills)}</span>
                  </div>
                  <div class="rblock-body"><div class="pill-wrap">{miss_pills}</div></div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown(f"""
                <div class="rblock">
                  <div class="rblock-header">
                    <span class="rblock-icon" style="color:#00e5c3">✓</span>
                    <span class="rblock-title" style="color:#00e5c3">Strengths</span>
                    <span class="rblock-count">{len(analysis.strengths)}</span>
                  </div>
                  <div class="rblock-body"><div class="pill-wrap">{str_pills}</div></div>
                </div>
                """, unsafe_allow_html=True)

            # ── Suggestion ──
            st.markdown(f"""
            <div class="rblock" style="border-left:3px solid #4f8ef7">
              <div class="rblock-header">
                <span class="rblock-icon">💡</span>
                <span class="rblock-title" style="color:#7eb3ff">AI Recommendation</span>
              </div>
              <div class="rblock-body">
                <div class="sugg-prompt"><span>$</span> model.invoke(resume + jd) → suggestion</div>
                <div class="sugg-text">{analysis.suggestion}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Structured output ──
            miss_str = ", ".join(analysis.missing_skills) if analysis.missing_skills else "none"
            str_str  = ", ".join(analysis.strengths) if analysis.strengths else "none"

            st.markdown(f"""
            <div class="sblock">
              <div class="sblock-header">
                <span style="color:var(--amber);font-size:0.7rem">⬡</span>
                <span class="sblock-title">Structured Data Output</span>
                <span style="margin-left:auto;font-family:'Share Tech Mono',monospace;font-size:0.52rem;color:#4a5075">ResumeAnalyzer.model_dump()</span>
              </div>
              <div class="sblock-body">
                <div class="srow">
                  <span class="srow-key">match_score</span>
                  <span class="srow-val" style="color:{sc};font-size:1rem">{analysis.match_score}</span>
                </div>
                <div class="srow">
                  <span class="srow-key">missing_skills</span>
                  <span class="srow-val">{miss_str}</span>
                </div>
                <div class="srow">
                  <span class="srow-key">strengths</span>
                  <span class="srow-val">{str_str}</span>
                </div>
                <div class="srow">
                  <span class="srow-key">suggestion</span>
                  <span class="srow-val">{analysis.suggestion}</span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("// View Raw JSON Output"):
                st.code(raw, language="json")

        except Exception as e:
            st.error(f"// PARSE ERROR: {str(e)}")
            with st.expander("// Debug: Raw Response"):
                st.code(response.content)

    else:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-icon">📊</div>
          <div class="empty-title">No Analysis Yet</div>
          <div class="empty-sub">
            Upload your resume PDF and paste a job description<br>
            on the left panel, then click Analyze Resume<br><br>
            Results will appear here instantly
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)