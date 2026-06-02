import streamlit as st
from src.agent import chat, chat_history
from twin import load_twin, save_twin

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PersonaTwin",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0d0d0f;
    color: #e8e6e0;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2rem 6rem 2rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #111114;
    border-right: 1px solid #222228;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'JetBrains Mono', monospace;
    color: #a78bfa;
    letter-spacing: -0.03em;
}

/* ── Sidebar inputs ── */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    background-color: #18181d !important;
    border: 1px solid #2a2a32 !important;
    border-radius: 6px !important;
    color: #e8e6e0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
}
[data-testid="stSidebar"] input:focus,
[data-testid="stSidebar"] textarea:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 2px rgba(167,139,250,0.15) !important;
}

/* ── Sidebar labels ── */
[data-testid="stSidebar"] label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    color: #888 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Save button ── */
[data-testid="stSidebar"] .stButton button {
    background: #a78bfa;
    color: #0d0d0f;
    border: none;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 0.5rem 1.2rem;
    width: 100%;
    cursor: pointer;
    transition: background 0.2s;
}
[data-testid="stSidebar"] .stButton button:hover {
    background: #c4b5fd;
}

/* ── Chat header ── */
.chat-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 600;
    color: #a78bfa;
    letter-spacing: -0.02em;
    padding-bottom: 1rem;
    border-bottom: 1px solid #1e1e24;
    margin-bottom: 1.5rem;
}
.chat-subheader {
    font-size: 0.75rem;
    color: #555;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 0.2rem;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background-color: #111114 !important;
    border: 1px solid #1e1e24 !important;
    border-radius: 10px !important;
    padding: 1rem !important;
    margin-bottom: 0.75rem !important;
    font-family: 'Syne', sans-serif !important;
}
/* User messages slightly different */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: #16161c !important;
    border-color: #2a2a38 !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background-color: #111114 !important;
    border: 1px solid #2a2a32 !important;
    border-radius: 10px !important;
}
[data-testid="stChatInput"] textarea {
    font-family: 'Syne', sans-serif !important;
    color: #e8e6e0 !important;
    background: transparent !important;
}

/* ── Section divider in sidebar ── */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #a78bfa;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-top: 1.2rem;
    margin-bottom: 0.4rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #222228;
}

/* ── Success toast ── */
.stSuccess {
    background-color: #0f2318 !important;
    border: 1px solid #1a4a2e !important;
    color: #4ade80 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────────
# st.session_state persists across Streamlit reruns within the same browser session.
# We store the display messages here (separate from agent's internal LangChain history).
if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role": "user"/"assistant", "content": "..."}


# ── Sidebar — Twin Profile Editor ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 Twin Profile")
    st.markdown("<div class='chat-subheader'>Your digital identity — editable here or via chat</div>",
                unsafe_allow_html=True)
    st.markdown("---")

    # Load current profile from disk
    profile = load_twin()

    # ── Identity ───────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Identity</div>", unsafe_allow_html=True)
    name     = st.text_input("Name",     value=profile["identity"].get("name", ""),     key="id_name")
    age      = st.text_input("Age",      value=profile["identity"].get("age", ""),      key="id_age")
    location = st.text_input("Location", value=profile["identity"].get("location", ""), key="id_location")

    # ── Work ───────────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Work</div>", unsafe_allow_html=True)
    role    = st.text_input("Role",    value=profile["work"].get("role", ""),    key="work_role")
    company = st.text_input("Company", value=profile["work"].get("company", ""), key="work_company")

    # Lists stored as comma-separated strings in the UI
    skills = st.text_input(
        "Skills  (comma separated)",
        value=", ".join(profile["work"].get("skills", [])),
        key="work_skills"
    )
    stack = st.text_input(
        "Stack  (comma separated)",
        value=", ".join(profile["work"].get("stack", [])),
        key="work_stack"
    )

    # ── Personal ───────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Personal</div>", unsafe_allow_html=True)
    interests = st.text_input(
        "Interests  (comma separated)",
        value=", ".join(profile["personal"].get("interests", [])),
        key="personal_interests"
    )
    goals = st.text_input(
        "Goals  (comma separated)",
        value=", ".join(profile["personal"].get("goals", [])),
        key="personal_goals"
    )

    # Pets stored as "dog: Pixel, cat: Whiskers" style
    pets_dict  = profile["personal"].get("pets", {})
    pets_str   = ", ".join(f"{k}: {v}" for k, v in pets_dict.items())
    pets_input = st.text_input(
        "Pets  (e.g. dog: Pixel)",
        value=pets_str,
        key="personal_pets"
    )

    # ── Context ────────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Context</div>", unsafe_allow_html=True)
    projects = st.text_input(
        "Current Projects  (comma separated)",
        value=", ".join(profile["context"].get("current_projects", [])),
        key="ctx_projects"
    )
    notes = st.text_area(
        "Notes",
        value=profile["context"].get("notes", ""),
        key="ctx_notes",
        height=80
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Save button ────────────────────────────────────────────────────────────
    if st.button("Save Profile"):
        # Parse comma-separated strings back into lists
        def to_list(s: str) -> list:
            return [x.strip() for x in s.split(",") if x.strip()]

        # Parse "dog: Pixel, cat: Whiskers" → {"dog": "Pixel", "cat": "Whiskers"}
        def to_pets_dict(s: str) -> dict:
            result = {}
            for pair in s.split(","):
                if ":" in pair:
                    k, v = pair.split(":", 1)
                    result[k.strip()] = v.strip()
            return result

        # Build updated profile dict
        updated = {
            "identity": {
                "name":     name.strip(),
                "age":      age.strip(),
                "location": location.strip()
            },
            "work": {
                "role":    role.strip(),
                "company": company.strip(),
                "skills":  to_list(skills),
                "stack":   to_list(stack)
            },
            "personal": {
                "interests": to_list(interests),
                "pets":      to_pets_dict(pets_input),
                "goals":     to_list(goals)
            },
            "context": {
                "current_projects": to_list(projects),
                "notes":            notes.strip()
            }
        }

        save_twin(updated)
        st.success("Profile saved ✓")
        # Rerun so the agent picks up new twin_as_text() on next chat turn
        st.rerun()


# ── Main panel — Chat ──────────────────────────────────────────────────────────
st.markdown("""
<div class='chat-header'>
    PersonaTwin
    <div class='chat-subheader'>your digital twin — knows you, remembers you, thinks with you</div>
</div>
""", unsafe_allow_html=True)

# Render all past messages in this session
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input at the bottom
if user_input := st.chat_input("Talk to your twin..."):

    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Call agent and stream the reply
    with st.chat_message("assistant"):
        with st.spinner(""):
            reply = chat(user_input)   # ← calls agent.py's chat()
        st.markdown(reply)

    # Store reply in display history
    st.session_state.messages.append({"role": "assistant", "content": reply})