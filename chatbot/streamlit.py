import streamlit as st
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

SYSTEM_PROMPT = (
    "You are ARIA — an extraordinarily intelligent AI assistant. "
    "Be insightful, articulate, and precise. "
    "Use markdown formatting in your responses when it improves clarity: "
    "use **bold** for key terms, `code` for inline code, and code blocks for longer code. "
    "Keep a professional yet approachable tone."
)

# ── Model ──
@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506", temperature=1)

model = get_model()

# ── Session State ──
def init_state():
    if "history" not in st.session_state:
        st.session_state.history = [SystemMessage(content=SYSTEM_PROMPT)]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "msg_count" not in st.session_state:
        st.session_state.msg_count = 0
    if "session_start" not in st.session_state:
        st.session_state.session_start = datetime.now()
    if "thinking" not in st.session_state:
        st.session_state.thinking = False
    if "active_panel" not in st.session_state:
        st.session_state.active_panel = None  # "help" | "history" | "model" | None
    if "pending_input" not in st.session_state:
        st.session_state.pending_input = ""

init_state()

# ── Helpers ──
def elapsed():
    delta = datetime.now() - st.session_state.session_start
    m, s = divmod(int(delta.total_seconds()), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def reset_conversation():
    st.session_state.history = [SystemMessage(content=SYSTEM_PROMPT)]
    st.session_state.messages = []
    st.session_state.msg_count = 0
    st.session_state.session_start = datetime.now()
    st.session_state.active_panel = None

# ── Page Config ──
st.set_page_config(
    page_title="ARIA — AI Assistant",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne+Mono&family=Syne:wght@400;600;700;800&family=Lora:ital,wght@0,400;0,500;1,400;1,500&display=swap');

:root {
    --bg:       #060508;
    --bg2:      #0a090e;
    --bg3:      #0f0d16;
    --bg4:      #13111b;
    --gold:     #e8c97a;
    --gold2:    #c9a84c;
    --gold3:    #f5e0a0;
    --amber:    #ff9f1c;
    --red:      #ff3d5a;
    --teal:     #00e5c3;
    --violet:   #9b72ff;
    --dim:      #2d2535;
    --dim2:     #3d3550;
    --text:     #ede8f5;
    --textmid:  #a098b8;
    --textdim:  #5a5070;
    --mono:     'Syne Mono', monospace;
    --display:  'Syne', sans-serif;
    --serif:    'Lora', Georgia, serif;
    --border:   rgba(232,201,122,0.12);
    --border2:  rgba(232,201,122,0.22);
    --glow:     rgba(232,201,122,0.08);
}

html, body, [class*="css"] {
    font-family: var(--display);
    background-color: var(--bg);
    color: var(--text);
}

.stApp {
    background: var(--bg);
    background-image:
        radial-gradient(ellipse 70% 45% at 15% 0%, rgba(155,114,255,0.08) 0%, transparent 65%),
        radial-gradient(ellipse 50% 35% at 85% 100%, rgba(0,229,195,0.06) 0%, transparent 60%),
        radial-gradient(ellipse 30% 50% at 50% 40%, rgba(232,201,122,0.03) 0%, transparent 70%);
}
.stApp::before {
    content:'';
    position:fixed; top:0;left:0;right:0;bottom:0;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='400' height='400'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.75' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='400' height='400' filter='url(%23n)' opacity='0.025'/%3E%3C/svg%3E");
    pointer-events:none; z-index:0; opacity:0.5;
}
#MainMenu, footer, header { visibility:hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
*, *::before, *::after { box-sizing: border-box; }

/* ═══════════════════════════════════ SHELL ══ */
.shell {
    display: grid;
    grid-template-columns: 300px 1fr;
    height: 100vh;
    overflow: hidden;
    position: relative;
    z-index: 1;
}

/* ═══════════════════════════════════ SIDEBAR ══ */
.sidebar {
    background: var(--bg2);
    border-right: 1px solid var(--border2);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    position: relative;
}
.sidebar::after {
    content:'';
    position:absolute; top:0;right:0; width:1px; height:100%;
    background: linear-gradient(180deg, transparent 0%, var(--gold) 30%, var(--gold) 70%, transparent 100%);
    opacity:0.15;
}

/* brand */
.brand {
    padding: 1.8rem 1.6rem 1.4rem;
    border-bottom: 1px solid var(--border);
    position: relative;
}
.brand-top {
    display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.4rem;
}
.brand-glyph {
    font-family: var(--serif);
    font-size: 2rem; font-weight: 500;
    font-style: italic;
    color: var(--gold);
    line-height:1;
    text-shadow: 0 0 20px rgba(232,201,122,0.5);
}
.brand-name {
    font-family: var(--display);
    font-size: 1.6rem; font-weight: 800;
    letter-spacing: 0.15em;
    color: var(--text);
    line-height:1;
}
.brand-name span { color: var(--gold); }
.brand-sub {
    font-family: var(--mono);
    font-size: 0.58rem; letter-spacing: 0.22em;
    text-transform: uppercase; color: var(--textdim);
    margin-top: 0.2rem;
}
.online-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    margin-top: 0.7rem;
    background: rgba(0,229,195,0.06);
    border: 1px solid rgba(0,229,195,0.2);
    padding: 0.25rem 0.7rem;
    font-family: var(--mono); font-size: 0.58rem;
    color: var(--teal); letter-spacing: 0.12em;
}
.online-dot {
    width:5px; height:5px; border-radius:50%;
    background: var(--teal);
    box-shadow: 0 0 6px var(--teal);
    animation: blink 2s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* stats block */
.stats-block {
    padding: 1rem 1.6rem;
    border-bottom: 1px solid var(--border);
}
.stats-label {
    font-family: var(--mono); font-size: 0.55rem;
    letter-spacing: 0.25em; text-transform: uppercase;
    color: var(--textdim); margin-bottom: 0.7rem;
}
.stat-row {
    display: flex; justify-content: space-between;
    align-items: center; margin-bottom: 0.45rem;
}
.stat-key { font-family: var(--display); font-size: 0.75rem; font-weight: 400; color: var(--textmid); }
.stat-val { font-family: var(--mono); font-size: 0.7rem; color: var(--gold); }
.model-chip {
    background: var(--bg4); border: 1px solid var(--border2);
    padding: 0.65rem 0.9rem; margin-top: 0.6rem;
}
.model-chip-name { font-family: var(--mono); font-size: 0.65rem; color: var(--violet); }
.model-chip-meta { font-family: var(--display); font-size: 0.65rem; font-weight:300; color: var(--textdim); margin-top:0.15rem; }

/* nav buttons */
.nav-block {
    padding: 1rem 1.2rem;
    border-bottom: 1px solid var(--border);
}
.nav-label {
    font-family: var(--mono); font-size: 0.55rem;
    letter-spacing: 0.25em; text-transform: uppercase;
    color: var(--textdim); padding: 0 0.4rem; margin-bottom: 0.5rem;
}

/* panel content */
.panel-box {
    background: var(--bg3);
    border: 1px solid var(--border2);
    border-left: 3px solid var(--gold);
    margin: 0 1.2rem 0.5rem;
    overflow: hidden;
}
.panel-header {
    background: var(--bg4);
    border-bottom: 1px solid var(--border);
    padding: 0.5rem 1rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.panel-title {
    font-family: var(--mono); font-size: 0.58rem;
    letter-spacing: 0.2em; text-transform: uppercase; color: var(--gold);
}
.panel-body { padding: 0.8rem 1rem; overflow-y: auto; max-height: 280px; }
.panel-body::-webkit-scrollbar { width: 3px; }
.panel-body::-webkit-scrollbar-thumb { background: var(--dim2); }

/* help table */
.help-row {
    display: flex; gap: 0.8rem; align-items: flex-start;
    padding: 0.4rem 0; border-bottom: 1px solid rgba(45,37,53,0.8);
}
.help-row:last-child { border-bottom: none; }
.help-cmd { font-family: var(--mono); font-size: 0.65rem; color: var(--teal); min-width: 75px; }
.help-desc { font-family: var(--display); font-size: 0.72rem; font-weight:300; color: var(--textmid); line-height:1.4; }

/* history items */
.hist-item {
    padding: 0.45rem 0; border-bottom: 1px solid rgba(45,37,53,0.8);
    display: flex; gap: 0.7rem; align-items: flex-start;
}
.hist-item:last-child { border-bottom: none; }
.hist-role { font-family: var(--mono); font-size: 0.6rem; min-width:36px; }
.hist-preview { font-family: var(--display); font-size: 0.7rem; font-weight:300; color: var(--textdim); line-height:1.4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 180px; }

/* model info */
.minfo-row {
    display: flex; gap: 0.8rem; padding: 0.35rem 0;
    border-bottom: 1px solid rgba(45,37,53,0.8);
    align-items: center;
}
.minfo-row:last-child { border-bottom: none; }
.minfo-key { font-family: var(--mono); font-size: 0.6rem; color: var(--textdim); min-width: 90px; }
.minfo-val { font-family: var(--mono); font-size: 0.65rem; color: var(--teal); }

/* reset banner */
.reset-banner {
    margin: 0 1.2rem 0.5rem;
    background: rgba(0,229,195,0.06);
    border: 1px solid rgba(0,229,195,0.2);
    border-left: 3px solid var(--teal);
    padding: 0.6rem 1rem;
    font-family: var(--mono); font-size: 0.62rem;
    color: var(--teal); letter-spacing: 0.06em;
}

/* sidebar footer */
.sidebar-footer {
    padding: 0.9rem 1.6rem;
    border-top: 1px solid var(--border);
    margin-top: auto;
}
.sidebar-footer-text {
    font-family: var(--mono); font-size: 0.55rem;
    color: var(--textdim); letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* ═══════════════════════════════════ MAIN ══ */
.main {
    display: flex; flex-direction: column;
    height: 100vh; overflow: hidden;
}

/* topbar */
.topbar {
    background: rgba(6,5,8,0.92);
    backdrop-filter: blur(24px);
    border-bottom: 1px solid var(--border2);
    padding: 0.9rem 2rem;
    display: flex; align-items: center; justify-content: space-between;
    flex-shrink: 0; z-index: 10;
    position: relative;
}
.topbar::after {
    content:'';
    position:absolute; bottom:0; left:2rem; right:2rem; height:1px;
    background: linear-gradient(90deg, transparent, var(--gold2), transparent);
    opacity:0.3;
}
.topbar-left {
    display: flex; align-items: center; gap: 1rem;
}
.topbar-prompt {
    font-family: var(--mono); font-size: 0.62rem;
    color: var(--textdim); letter-spacing: 0.08em;
}
.topbar-title {
    font-family: var(--serif);
    font-size: 1.1rem; font-weight: 500; font-style: italic;
    color: var(--text); letter-spacing: 0.02em;
}
.topbar-title span { color: var(--gold); font-style: normal; }
.topbar-right {
    display: flex; align-items: center; gap: 0.8rem;
}
.chip {
    font-family: var(--mono); font-size: 0.58rem;
    letter-spacing: 0.1em; text-transform: uppercase;
    border: 1px solid var(--border2); padding: 0.2rem 0.6rem;
    color: var(--textdim);
}
.chip-active { border-color: rgba(0,229,195,0.3); color: var(--teal); background: rgba(0,229,195,0.05); }

/* chat scroll */
.chat-scroll {
    flex: 1; overflow-y: auto;
    padding: 1.5rem 2rem 1rem;
    scroll-behavior: smooth;
}
.chat-scroll::-webkit-scrollbar { width: 3px; }
.chat-scroll::-webkit-scrollbar-track { background: transparent; }
.chat-scroll::-webkit-scrollbar-thumb { background: var(--dim); }
.chat-scroll::-webkit-scrollbar-thumb:hover { background: var(--gold2); }

/* welcome */
.welcome {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    min-height: 55vh; text-align: center; padding: 2rem;
}
.welcome-sym {
    font-family: var(--serif); font-size: 4.5rem; font-weight: 400; font-style: italic;
    color: var(--gold); opacity: 0.18; line-height: 1; margin-bottom: 1.5rem;
    text-shadow: 0 0 60px var(--gold);
}
.welcome-h {
    font-family: var(--display); font-size: 2rem; font-weight: 700;
    color: var(--text); letter-spacing: 0.04em; margin-bottom: 0.4rem;
}
.welcome-h span { color: var(--gold); }
.welcome-sub {
    font-family: var(--display); font-size: 0.85rem; font-weight: 300;
    color: var(--textdim); letter-spacing: 0.06em; margin-bottom: 2rem;
}
.starter-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; max-width: 560px; width:100%;
}
.starter {
    background: var(--bg2); border: 1px solid var(--border);
    padding: 0.9rem 1.1rem; text-align: left; cursor: pointer;
    transition: all 0.2s;
}
.starter:hover { border-color: var(--border2); background: var(--bg3); transform: translateY(-1px); }
.starter-icon { font-size: 0.9rem; margin-bottom: 0.3rem; }
.starter-text { font-family: var(--display); font-size: 0.73rem; font-weight: 300; color: var(--textmid); line-height: 1.5; }

/* messages */
.msg-wrap { margin-bottom: 1.2rem; }
.msg-header {
    display: flex; align-items: center; gap: 0.6rem;
    margin-bottom: 0.4rem;
}
.msg-header.user-h { flex-direction: row-reverse; }
.avatar {
    width: 30px; height: 30px; border-radius: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; flex-shrink: 0;
}
.avatar-ai {
    background: linear-gradient(135deg, rgba(232,201,122,0.15), rgba(155,114,255,0.1));
    border: 1px solid var(--border2);
    color: var(--gold);
    font-family: var(--serif); font-style: italic; font-size: 0.9rem;
}
.avatar-u {
    background: var(--bg4); border: 1px solid var(--dim2);
    color: var(--textdim); font-family: var(--mono); font-size: 0.65rem;
}
.msg-meta { font-family: var(--mono); font-size: 0.56rem; color: var(--textdim); letter-spacing: 0.08em; }
.msg-meta.user-m { text-align: right; }

/* bubbles */
.bubble {
    padding: 1rem 1.3rem;
    font-family: var(--display); font-size: 0.88rem; font-weight: 300;
    line-height: 1.75; position: relative;
}
.bubble-ai {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-left: 2px solid var(--gold2);
    max-width: 80%;
    color: var(--text);
}
.bubble-user {
    background: linear-gradient(135deg, rgba(155,114,255,0.1) 0%, rgba(232,201,122,0.06) 100%);
    border: 1px solid rgba(155,114,255,0.2);
    border-right: 2px solid var(--violet);
    max-width: 80%; margin-left: auto;
    color: var(--text);
}
.user-row { display: flex; justify-content: flex-end; }
.ai-row   { display: flex; justify-content: flex-start; }

/* thinking */
.thinking-row { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1rem; }
.thinking-box {
    background: var(--bg2); border: 1px solid var(--border);
    border-left: 2px solid var(--gold2);
    padding: 0.7rem 1.2rem;
    display: flex; align-items: center; gap: 0.8rem;
}
.thinking-label { font-family: var(--mono); font-size: 0.62rem; color: var(--textdim); letter-spacing: 0.12em; }
.dots { display: flex; gap: 4px; }
.d { width:5px; height:5px; border-radius:50%; background: var(--gold2); animation: jump 1.4s infinite; }
.d:nth-child(2){animation-delay:0.18s} .d:nth-child(3){animation-delay:0.36s}
@keyframes jump { 0%,80%,100%{transform:translateY(0);opacity:0.3} 40%{transform:translateY(-7px);opacity:1} }

/* input zone */
.input-zone {
    padding: 1rem 2rem 1.4rem;
    background: rgba(6,5,8,0.9);
    backdrop-filter: blur(20px);
    border-top: 1px solid var(--border2);
    flex-shrink: 0;
}
.input-frame {
    background: var(--bg2);
    border: 1px solid var(--border2);
    padding: 0.3rem 0.5rem 0.3rem 1.1rem;
    display: flex; align-items: flex-end; gap: 0.5rem;
    transition: border-color 0.2s, box-shadow 0.2s;
    position: relative;
}
.input-frame::before {
    content: '❯';
    position: absolute; left: 0.7rem; bottom: 0.9rem;
    font-family: var(--mono); font-size: 0.7rem; color: var(--gold2); opacity: 0.6;
}
.input-frame:focus-within {
    border-color: var(--gold2);
    box-shadow: 0 0 0 2px rgba(232,201,122,0.1), 0 0 20px rgba(232,201,122,0.06);
}
.stTextArea { flex:1; margin:0 !important; }
.stTextArea textarea {
    background: transparent !important; border: none !important;
    box-shadow: none !important; border-radius: 0 !important;
    color: var(--text) !important;
    font-family: var(--display) !important; font-size: 0.88rem !important;
    font-weight: 300 !important; line-height: 1.6 !important;
    padding: 0.6rem 0 0.6rem 1.1rem !important;
    resize: none !important; min-height: 46px !important;
    caret-color: var(--gold) !important;
}
.stTextArea textarea::placeholder { color: var(--textdim) !important; font-style: italic !important; }
.stTextArea label { display:none !important; }
.stTextArea > div > div { background: transparent !important; border: none !important; box-shadow: none !important; }
.stTextArea textarea:focus { outline:none !important; box-shadow:none !important; }

/* send button */
.stButton > button {
    background: var(--gold2) !important; border: none !important;
    color: var(--bg) !important; border-radius: 0 !important;
    font-family: var(--display) !important; font-size: 0.72rem !important;
    font-weight: 700 !important; letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    padding: 0.65rem 1.3rem !important;
    transition: all 0.15s !important;
    margin-bottom: 3px !important;
    white-space: nowrap !important;
}
.stButton > button:hover {
    background: var(--gold3) !important;
    box-shadow: 0 0 24px rgba(232,201,122,0.4) !important;
}

/* nav/control buttons */
.ctrl-btn > button {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--textdim) !important;
    border-radius: 0 !important;
    font-family: var(--mono) !important;
    font-size: 0.6rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    padding: 0.45rem 0.8rem !important;
    transition: all 0.15s !important;
    width: 100% !important;
    margin-bottom: 0.3rem !important;
}
.ctrl-btn > button:hover {
    border-color: var(--gold2) !important;
    color: var(--gold) !important;
    background: rgba(232,201,122,0.04) !important;
}
.ctrl-btn-active > button {
    border-color: var(--gold2) !important;
    color: var(--gold) !important;
    background: rgba(232,201,122,0.06) !important;
}
.ctrl-btn-danger > button {
    border-color: rgba(255,61,90,0.25) !important;
    color: rgba(255,61,90,0.6) !important;
}
.ctrl-btn-danger > button:hover {
    border-color: var(--red) !important;
    color: var(--red) !important;
    background: rgba(255,61,90,0.05) !important;
}

.input-hint { font-family: var(--mono); font-size: 0.55rem; color: var(--textdim); text-align: center; margin-top: 0.5rem; letter-spacing: 0.08em; }

/* stAlert */
.stAlert { border-radius:0 !important; font-family: var(--mono) !important; font-size: 0.72rem !important; }
[data-testid="column"] { gap: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════
#  LAYOUT: sidebar col + main col
# ════════════════════════════════════════
sidebar_col, main_col = st.columns([1, 3.6])

# ════════ SIDEBAR ════════
with sidebar_col:
    # Brand
    st.markdown(f"""
    <div class="sidebar">
      <div class="brand">
        <div class="brand-top">
          <div class="brand-glyph">◈</div>
          <div class="brand-name">A<span>R</span>IA</div>
        </div>
        <div class="brand-sub">Artificial Reasoning & Intelligence Assistant</div>
        <div class="online-badge"><span class="online-dot"></span> Online · Engine Active</div>
      </div>
    """, unsafe_allow_html=True)

    # Stats
    st.markdown(f"""
      <div class="stats-block">
        <div class="stats-label">Session Stats</div>
        <div class="stat-row"><span class="stat-key">Messages</span><span class="stat-val">{st.session_state.msg_count}</span></div>
        <div class="stat-row"><span class="stat-key">Context turns</span><span class="stat-val">{len(st.session_state.messages)}</span></div>
        <div class="stat-row"><span class="stat-key">Elapsed</span><span class="stat-val">{elapsed()}</span></div>
        <div class="model-chip">
          <div class="model-chip-name">mistral-small-2506</div>
          <div class="model-chip-meta">Temperature 1.0 · Full history · LangChain</div>
        </div>
      </div>
    """, unsafe_allow_html=True)

    # Nav buttons
    st.markdown('<div class="nav-block"><div class="nav-label">Commands</div>', unsafe_allow_html=True)

    nav_buttons = [
        ("help",    "◎  /help",    "Help & Commands"),
        ("history", "≡  /history", "Chat History"),
        ("model",   "⬡  /model",   "Model Info"),
    ]
    for key, label, _ in nav_buttons:
        is_active = st.session_state.active_panel == key
        cls = "ctrl-btn-active" if is_active else "ctrl-btn"
        st.markdown(f'<div class="{cls}">', unsafe_allow_html=True)
        if st.button(label, key=f"nav_{key}"):
            st.session_state.active_panel = None if is_active else key
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ctrl-btn-danger">', unsafe_allow_html=True)
    if st.button("⟳  /reset  — Clear Memory", key="nav_reset"):
        reset_conversation()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Active panel content
    if st.session_state.active_panel == "help":
        cmds = [
            ("/help",    "Show this help panel"),
            ("/history", "View conversation summary"),
            ("/reset",   "Clear all memory and restart"),
            ("/model",   "Show model information"),
        ]
        rows = "".join(f'<div class="help-row"><span class="help-cmd">{c}</span><span class="help-desc">{d}</span></div>' for c, d in cmds)
        st.markdown(f"""
        <div class="panel-box">
          <div class="panel-header"><span class="panel-title">◎ Help</span></div>
          <div class="panel-body">{rows}</div>
        </div>
        """, unsafe_allow_html=True)

    elif st.session_state.active_panel == "history":
        if len(st.session_state.messages) == 0:
            st.markdown('<div class="panel-box"><div class="panel-header"><span class="panel-title">≡ History</span></div><div class="panel-body"><span style="font-family:\'Syne Mono\',monospace;font-size:0.62rem;color:#5a5070">No messages yet.</span></div></div>', unsafe_allow_html=True)
        else:
            items = ""
            for i, m in enumerate(st.session_state.messages, 1):
                role_html = f'<span class="hist-role" style="color:#e8c97a">ARIA</span>' if m["role"] == "ai" else f'<span class="hist-role" style="color:#9b72ff">You</span>'
                preview = m["content"][:60].replace("<","&lt;").replace(">","&gt;") + ("…" if len(m["content"]) > 60 else "")
                items += f'<div class="hist-item">{role_html}<span class="hist-preview">{preview}</span></div>'
            st.markdown(f'<div class="panel-box"><div class="panel-header"><span class="panel-title">≡ History ({len(st.session_state.messages)} msgs)</span></div><div class="panel-body">{items}</div></div>', unsafe_allow_html=True)

    elif st.session_state.active_panel == "model":
        mrows = [
            ("Model",       "mistral-small-2506"),
            ("Provider",    "Mistral AI"),
            ("Temperature", "1.0"),
            ("Framework",   "LangChain"),
            ("Memory",      "Full history"),
        ]
        rows = "".join(f'<div class="minfo-row"><span class="minfo-key">{k}</span><span class="minfo-val">{v}</span></div>' for k, v in mrows)
        st.markdown(f'<div class="panel-box"><div class="panel-header"><span class="panel-title">⬡ Model Info</span></div><div class="panel-body">{rows}</div></div>', unsafe_allow_html=True)

    # Footer
    st.markdown("""
      <div class="sidebar-footer">
        <div class="sidebar-footer-text">ARIA v2.0 · Mistral · LangChain</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ════════ MAIN ════════
with main_col:
    # Topbar
    model_chip = f'<span class="chip chip-active">mistral-small-2506</span>'
    msgs_chip  = f'<span class="chip">{st.session_state.msg_count} msgs</span>'
    st.markdown(f"""
    <div class="topbar">
      <div class="topbar-left">
        <span class="topbar-prompt">aria@mistral ~ $</span>
        <span class="topbar-title">Conversation with <span>ARIA</span></span>
      </div>
      <div class="topbar-right">{model_chip}{msgs_chip}</div>
    </div>
    """, unsafe_allow_html=True)

    # Chat display
    chat_ct = st.container()
    with chat_ct:
        if not st.session_state.messages:
            st.markdown("""
            <div class="welcome">
              <div class="welcome-sym">◈</div>
              <div class="welcome-h">Hello, I'm <span>ARIA</span></div>
              <div class="welcome-sub">Artificial Reasoning &amp; Intelligence Assistant · Ask me anything</div>
              <div class="starter-grid">
                <div class="starter"><div class="starter-icon">🧠</div><div class="starter-text">Explain a complex concept in plain language</div></div>
                <div class="starter"><div class="starter-icon">💻</div><div class="starter-text">Write, debug, or review code in any language</div></div>
                <div class="starter"><div class="starter-icon">✍️</div><div class="starter-text">Draft, refine, or improve your writing</div></div>
                <div class="starter"><div class="starter-icon">🔍</div><div class="starter-text">Analyze data, research or summarize topics</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for i, msg in enumerate(st.session_state.messages):
                ts = datetime.now().strftime("%H:%M")
                if msg["role"] == "ai":
                    st.markdown(f"""
                    <div class="msg-wrap">
                      <div class="msg-header"><div class="avatar avatar-ai">◈</div><span class="msg-meta">ARIA · Mistral AI</span></div>
                      <div class="ai-row"><div class="bubble bubble-ai">{msg["content"]}</div></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    safe = msg["content"].replace("<","&lt;").replace(">","&gt;")
                    st.markdown(f"""
                    <div class="msg-wrap">
                      <div class="msg-header user-h"><div class="avatar avatar-u">U</div><span class="msg-meta user-m">You</span></div>
                      <div class="user-row"><div class="bubble bubble-user">{safe}</div></div>
                    </div>
                    """, unsafe_allow_html=True)

            if st.session_state.thinking:
                st.markdown("""
                <div class="thinking-row">
                  <div class="avatar avatar-ai">◈</div>
                  <div class="thinking-box">
                    <span class="thinking-label">aria is thinking</span>
                    <div class="dots"><div class="d"></div><div class="d"></div><div class="d"></div></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # Input
    st.markdown('<div class="input-zone"><div class="input-frame">', unsafe_allow_html=True)
    in_col, btn_col = st.columns([10, 1.6])
    with in_col:
        user_input = st.text_area("msg", height=62, placeholder="Message ARIA…  (type /help for commands)", label_visibility="collapsed", key="chat_input")
    with btn_col:
        send = st.button("Send ▶", key="send_btn")
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="input-hint">ARIA may produce errors · Full context window preserved · Powered by Mistral AI</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════════════════════════
#  LOGIC
# ════════════════════════════════════════
if send and user_input and user_input.strip():
    text = user_input.strip()

    # Handle slash commands typed into input
    if text.lower() in ("/help", "/history", "/model"):
        cmd = text.lower().lstrip("/")
        st.session_state.active_panel = None if st.session_state.active_panel == cmd else cmd
        st.rerun()
    elif text.lower() == "/reset":
        reset_conversation()
        st.rerun()
    else:
        st.session_state.messages.append({"role": "user", "content": text})
        st.session_state.history.append(HumanMessage(content=text))
        st.session_state.msg_count += 1
        st.session_state.thinking = True
        st.rerun()

if st.session_state.thinking:
    response = model.invoke(st.session_state.history)
    ai_text = response.content
    st.session_state.history.append(AIMessage(content=ai_text))
    st.session_state.messages.append({"role": "ai", "content": ai_text})
    st.session_state.msg_count += 1
    st.session_state.thinking = False
    st.rerun()