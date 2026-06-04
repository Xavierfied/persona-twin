import os
import tempfile
import streamlit as st
from pathlib import Path
from src.agent import chat, reload_agent
from twin import load_twin, save_twin
from utils.preferences import save_preference
from persona_manager import (
    list_personas, get_active_persona, set_active_persona,
    create_persona, delete_persona, get_persona_paths,
    clear_persona_memory, clear_all_persona_data,
)

try:
    from ingestion.pipeline import (
        detect_and_parse, save_ingested,
        get_ingestion_stats,
    )
    from style.extractor import refresh_style_profile
    from style.prompt_builder import get_style_summary
    _INGESTION_AVAILABLE = True
except ImportError:
    _INGESTION_AVAILABLE = False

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

/* ── Edit / action buttons (main panel) ── */
[data-testid="stChatMessage"] .stButton button {
    background: transparent;
    color: #6b6b78;
    border: 1px solid #2a2a32;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    padding: 0.15rem 0.7rem;
    transition: all 0.2s;
}
[data-testid="stChatMessage"] .stButton button:hover {
    color: #a78bfa;
    border-color: #a78bfa;
}

/* ── Success toast ── */
.stSuccess {
    background-color: #0f2318 !important;
    border: 1px solid #1a4a2e !important;
    color: #4ade80 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
}

/* ── Voice Data sidebar section header ── */
.sidebar-section {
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

/* ── Source/doc item row ── */
.doc-item {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #6b6b78;
    padding: 0.15rem 0;
}

/* ── Thin sidebar divider ── */
hr.sdiv {
    border: none;
    border-top: 1px solid #222228;
    margin: 0.8rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────────
# st.session_state persists across Streamlit reruns within the same browser session.
# We store the display messages here (separate from agent's internal LangChain history).
if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role": "user"/"assistant", "content": "..."}
if "editing" not in st.session_state:
    st.session_state.editing = None  # index of the assistant message being edited
if "started" not in st.session_state:
    st.session_state.started = False  # has the user sent at least one message
if "active_persona" not in st.session_state:
    st.session_state["active_persona"] = get_active_persona()
if "confirm_clear" not in st.session_state:
    st.session_state["confirm_clear"] = False


# ── Sidebar ──────────────────────────────────────────────────────────────────--
with st.sidebar:
    st.markdown("### 🧠 PersonaTwin")
    st.markdown("<div class='chat-subheader'>Multi-persona digital twin — switch, edit, train</div>",
                unsafe_allow_html=True)
    st.markdown("---")

    # ── SECTION 1: Persona selector ──────────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>Persona</div>", unsafe_allow_html=True)

    personas = list_personas()
    selected = st.selectbox(
        "Active persona",
        options=personas,
        index=personas.index(st.session_state["active_persona"])
              if st.session_state["active_persona"] in personas else 0,
        label_visibility="collapsed",
        key="persona_select",
    )
    # detect a real change via session_state comparison (the source of truth)
    if selected != st.session_state["active_persona"]:
        set_active_persona(selected)
        st.session_state["active_persona"] = selected
        st.session_state["messages"]       = []
        st.session_state["started"]        = False
        try:
            reload_agent()
        except Exception as e:
            st.warning(f"Agent reload warning: {e}")
        st.rerun()

    with st.expander("+ New persona"):
        new_name = st.text_input("Name", key="new_persona_name")
        new_prompt = st.text_area(
            "Persona prompt (how they speak, who they are)",
            height=100,
            key="new_persona_prompt",
        )
        if st.button("Create", key="create_persona_btn"):
            if new_name.strip():
                create_persona(new_name.strip(), new_prompt.strip() or None)
                set_active_persona(new_name.strip())
                st.session_state["active_persona"] = new_name.strip()
                st.session_state["messages"]       = []
                st.session_state["started"]        = False
                try:
                    reload_agent()
                except Exception as e:
                    st.warning(f"Agent reload warning: {e}")
                st.rerun()
            else:
                st.warning("Enter a name first")

    st.markdown("<hr class='sdiv'>", unsafe_allow_html=True)

    # Resolve the active persona's file paths once for every section below.
    paths = get_persona_paths()

    # ── SECTION 2: Persona prompt editor ─────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>Persona Prompt</div>", unsafe_allow_html=True)

    current_prompt = paths["prompt"].read_text(encoding="utf-8") \
        if paths["prompt"].exists() else ""
    edited_prompt = st.text_area(
        "Edit how this persona speaks",
        value=current_prompt,
        height=140,
        key="persona_prompt_editor",
        label_visibility="collapsed",
    )
    if st.button("Save Prompt", key="save_prompt_btn"):
        paths["prompt"].write_text(edited_prompt, encoding="utf-8")
        reload_agent()
        st.success("Prompt saved ✓")
        st.rerun()

    st.markdown("<hr class='sdiv'>", unsafe_allow_html=True)

    # ── SECTION 3: Profile editor ────────────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>Profile</div>", unsafe_allow_html=True)

    # Load this persona's profile from disk.
    profile = load_twin(paths["profile"])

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

        save_twin(updated, paths["profile"])
        st.success("Profile saved ✓")
        # Rerun so the agent picks up new twin_as_text() on next chat turn
        st.rerun()

    st.markdown("<hr class='sdiv'>", unsafe_allow_html=True)

    # ── SECTION 4: Voice Data ────────────────────────────────────────────────────
    if _INGESTION_AVAILABLE:
        st.markdown(
            "<div class='sidebar-section'>Voice Data</div>",
            unsafe_allow_html=True
        )

        summary = get_style_summary(style_path=paths["style"])
        st.markdown(
            f"<div style='font-family:Space Mono,monospace;font-size:0.65rem;"
            f"color:#555560;margin-bottom:0.8rem;'>{summary}</div>",
            unsafe_allow_html=True
        )

        uploaded = st.file_uploader(
            "Drop your data",
            type=["zip", "txt", "csv", "js", "json"],
            help="Twitter archive zip, LinkedIn export zip, WhatsApp .txt, or plain notes",
            label_visibility="collapsed"
        )

        if uploaded is not None:
            tmp_path = None
            try:
                suffix = Path(uploaded.name).suffix
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix
                ) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                with st.spinner(f"Processing {uploaded.name}..."):
                    posts = detect_and_parse(tmp_path)
                    added = save_ingested(posts, posts_path=paths["posts"])
                    refresh_style_profile(
                        posts_path=paths["posts"],
                        style_path=paths["style"],
                    )

                if added > 0:
                    st.success(f"+ {added} new posts added to voice profile")
                else:
                    st.info("No new posts found (may already be ingested)")
                st.rerun()
            except Exception as e:
                st.error(f"Could not parse file: {str(e)}")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        stats = get_ingestion_stats(posts_path=paths["posts"])
        if stats.get("total", 0) > 0:
            for source, count in stats.items():
                if source == "total":
                    continue
                st.markdown(
                    f"<div class='doc-item'>&#9658; {source}: {count} posts</div>",
                    unsafe_allow_html=True
                )
    else:
        st.markdown(
            "<div class='sidebar-section'>Voice Data</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<div class='doc-item'>Ingestion module not available</div>",
            unsafe_allow_html=True
        )

    st.markdown("<hr class='sdiv'>", unsafe_allow_html=True)

    # ── SECTION 5: Memory controls ───────────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>Memory</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", key="clear_chat_btn"):
            st.session_state.messages = []
            st.session_state.started  = False
            reload_agent()   # resets in-session chat_history list
            st.rerun()
    with col2:
        if st.button("Clear Memory", key="clear_memory_btn"):
            clear_persona_memory()   # wipes FAISS only
            st.session_state.messages = []
            st.session_state.started  = False
            reload_agent()
            st.success("Memory cleared")
            st.rerun()

    # nuclear option — separate button with confirmation
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("⚠ Clear ALL data for this persona", key="clear_all_btn"):
        if st.session_state.get("confirm_clear"):
            clear_all_persona_data()
            st.session_state.messages = []
            st.session_state.started  = False
            st.session_state.confirm_clear = False
            reload_agent()
            st.rerun()
        else:
            st.session_state.confirm_clear = True
            st.warning("Click again to confirm — this deletes all "
                       "memory, posts, and style data for this persona")

    st.markdown("<hr class='sdiv'>", unsafe_allow_html=True)

    # ── SECTION 6: Danger zone ───────────────────────────────────────────────────
    with st.expander("Delete this persona"):
        st.markdown(
            "<div style='font-family:Space Mono,monospace;"
            "font-size:0.68rem;color:#ef4444;'>"
            "This permanently deletes the persona and all its data."
            "</div>",
            unsafe_allow_html=True
        )
        if st.button("Delete persona", key="delete_persona_btn"):
            name_to_del = get_active_persona()
            if len(list_personas()) <= 1:
                st.error("Cannot delete last persona")
            else:
                delete_persona(name_to_del)
                new_active = list_personas()[0]
                set_active_persona(new_active)
                st.session_state["active_persona"] = new_active
                st.session_state["messages"]       = []
                st.session_state["started"]        = False
                try:
                    reload_agent()
                except Exception as e:
                    st.warning(f"Agent reload warning: {e}")
                st.rerun()


# ── Main panel — Chat ──────────────────────────────────────────────────────────
st.markdown("""
<div class='chat-header'>
    PersonaTwin
    <div class='chat-subheader'>your digital twin — knows you, remembers you, thinks with you</div>
</div>
""", unsafe_allow_html=True)

# Render all past messages in this session.
# Assistant messages get an inline ✏ edit button. Editing one opens a text_area
# pre-filled with the reply, plus Save / Cancel. Saving logs the correction via
# save_preference() and updates the message in place.
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):

        # ── Edit mode for this specific assistant message ──
        if msg["role"] == "assistant" and st.session_state.editing == i:
            edited = st.text_area(
                "Edit response",
                value=msg["content"],
                key=f"edit_area_{i}",
                height=140,
            )
            col_save, col_cancel, _ = st.columns([1, 1, 6])
            with col_save:
                if st.button("Save", key=f"save_{i}"):
                    # The question is the most recent user message before this reply.
                    question = ""
                    for j in range(i - 1, -1, -1):
                        if st.session_state.messages[j]["role"] == "user":
                            question = st.session_state.messages[j]["content"]
                            break
                    save_preference(question, msg["content"], edited)
                    st.session_state.messages[i]["content"] = edited
                    st.session_state.editing = None
                    st.rerun()
            with col_cancel:
                if st.button("Cancel", key=f"cancel_{i}"):
                    st.session_state.editing = None
                    st.rerun()

        # ── Normal display mode ──
        else:
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if st.button("✏ edit", key=f"edit_btn_{i}"):
                    st.session_state.editing = i
                    st.rerun()

# Empty-state hint before the first message.
if not st.session_state.started and not st.session_state.messages:
    st.markdown(
        "<div class='chat-subheader'>Start a conversation below — "
        "your twin remembers everything.</div>",
        unsafe_allow_html=True,
    )

# Chat input at the bottom.
if user_input := st.chat_input("Talk to your twin..."):
    st.session_state.started = True
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.spinner("Thinking..."):
        reply = chat(user_input)   # ← calls agent.py's chat()
    st.session_state.messages.append({"role": "assistant", "content": reply})
    # Rerun so the new turn renders through the loop above (with its edit button).
    st.rerun()
