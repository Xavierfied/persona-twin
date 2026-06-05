import json
import streamlit as st

from agent import chat, reload, save_preference
from memory import clear as clear_memory
from ingestion import parse_txt, save_posts, load_posts
from style import extract, save_style, load_style, get_summary
from persona_manager import (
    list_personas, get_active, set_active, create, delete,
    get_paths, load_profile, save_profile, load_prompt, save_prompt,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PersonaTwin",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme: dark + Space Mono / DM Sans + amber #f59e0b ───────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0f;
    color: #e8e6e0;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2rem 6rem 2rem; }

[data-testid="stSidebar"] {
    background-color: #111114;
    border-right: 1px solid #222228;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Space Mono', monospace;
    color: #f59e0b;
    letter-spacing: -0.02em;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    background-color: #18181d !important;
    border: 1px solid #2a2a32 !important;
    border-radius: 6px !important;
    color: #e8e6e0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
}
[data-testid="stSidebar"] input:focus,
[data-testid="stSidebar"] textarea:focus {
    border-color: #f59e0b !important;
    box-shadow: 0 0 0 2px rgba(245,158,11,0.15) !important;
}
[data-testid="stSidebar"] label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    color: #888 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="stSidebar"] .stButton button {
    background: #f59e0b;
    color: #0d0d0f;
    border: none;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 0.8rem;
    padding: 0.5rem 1.2rem;
    width: 100%;
    transition: background 0.2s;
}
[data-testid="stSidebar"] .stButton button:hover { background: #fbbf24; }

.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #f59e0b;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-top: 1.1rem;
    margin-bottom: 0.4rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #222228;
}
.tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    color: #f59e0b;
    border: 1px solid #3a2e12;
    background: #1a1407;
    border-radius: 5px;
    padding: 0.1rem 0.45rem;
    margin: 0.1rem 0.15rem 0.1rem 0;
}
.muted {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    color: #6b6b78;
}
.chat-header {
    font-family: 'Space Mono', monospace;
    font-size: 1.3rem;
    font-weight: 700;
    color: #f59e0b;
    letter-spacing: -0.02em;
    padding-bottom: 1rem;
    border-bottom: 1px solid #1e1e24;
    margin-bottom: 1.5rem;
}
.chat-subheader {
    font-size: 0.75rem;
    color: #6b6b78;
    font-family: 'Space Mono', monospace;
    margin-top: 0.25rem;
    font-weight: 400;
}
[data-testid="stChatMessage"] {
    background-color: #111114 !important;
    border: 1px solid #1e1e24 !important;
    border-radius: 10px !important;
    padding: 1rem !important;
    margin-bottom: 0.75rem !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: #16161c !important;
    border-color: #2a2a38 !important;
}
[data-testid="stChatMessage"] .stButton button {
    background: transparent;
    color: #6b6b78;
    border: 1px solid #2a2a32;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 0.15rem 0.7rem;
}
[data-testid="stChatMessage"] .stButton button:hover {
    color: #f59e0b; border-color: #f59e0b;
}
.welcome {
    text-align: center;
    margin-top: 4rem;
    font-family: 'Space Mono', monospace;
}
.welcome .big { font-size: 1.6rem; color: #f59e0b; font-weight: 700; }
.welcome .small { font-size: 0.85rem; color: #6b6b78; margin-top: 0.6rem; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []          # [{role, content}]
if "editing" not in st.session_state:
    st.session_state.editing = None         # index of assistant msg being edited
if "started" not in st.session_state:
    st.session_state.started = False
if "active_persona" not in st.session_state:
    st.session_state.active_persona = get_active()
if "confirm_clear" not in st.session_state:
    st.session_state.confirm_clear = False

active = st.session_state.active_persona


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 PersonaTwin")
    st.markdown("<div class='chat-subheader'>switch · edit · train your twin</div>",
                unsafe_allow_html=True)

    # 1. Persona selector ─────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Persona</div>", unsafe_allow_html=True)
    personas = list_personas()
    selected = st.selectbox(
        "Active persona",
        options=personas,
        index=personas.index(active) if active in personas else 0,
        label_visibility="collapsed",
        key="persona_select",
    )
    if selected != st.session_state.active_persona:
        set_active(selected)
        st.session_state.active_persona = selected
        st.session_state.messages = []
        st.session_state.started = False
        st.session_state.editing = None
        try:
            reload()
        except Exception:
            pass
        st.rerun()

    with st.expander("+ New persona"):
        new_name = st.text_input("Name", key="new_name")
        new_prompt = st.text_area("How they speak (optional)", height=90, key="new_prompt")
        if st.button("Create", key="create_btn"):
            if new_name.strip():
                create(new_name.strip(), new_prompt.strip() or None)
                set_active(new_name.strip())
                st.session_state.active_persona = new_name.strip()
                st.session_state.messages = []
                st.session_state.started = False
                st.session_state.editing = None
                try:
                    reload()
                except Exception:
                    pass
                st.rerun()
            else:
                st.warning("Enter a name first")

    with st.expander("Delete this persona"):
        if st.button("Delete", key="delete_btn"):
            if len(list_personas()) <= 1:
                st.error("Can't delete the last persona")
            else:
                delete(active)
                st.session_state.active_persona = get_active()
                st.session_state.messages = []
                st.session_state.started = False
                st.session_state.editing = None
                try:
                    reload()
                except Exception:
                    pass
                st.rerun()

    paths = get_paths(active)

    # 2. Persona prompt editor ────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Persona Prompt</div>", unsafe_allow_html=True)
    current_prompt = load_prompt(active)
    edited_prompt = st.text_area(
        "Prompt", value=current_prompt, height=130,
        key="prompt_editor", label_visibility="collapsed",
    )
    if st.button("Save Prompt", key="save_prompt_btn"):
        save_prompt(active, edited_prompt)
        try:
            reload()
        except Exception:
            pass
        st.success("Prompt saved ✓")
        st.rerun()

    # 3. Profile (read-only) ──────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Profile</div>", unsafe_allow_html=True)
    profile = load_profile(active)
    ident = profile.get("identity", {})
    work = profile.get("work", {})
    context = profile.get("context", {})

    name = ident.get("name", "") or active
    role = work.get("role", "")
    company = work.get("company", "")
    role_line = " @ ".join([x for x in [role, company] if x]) or "—"
    st.markdown(f"<div class='muted'><b style='color:#e8e6e0'>{name}</b><br>{role_line}</div>",
                unsafe_allow_html=True)

    skills = work.get("skills", [])
    if skills:
        st.markdown("<div class='muted' style='margin-top:0.5rem'>Skills</div>", unsafe_allow_html=True)
        st.markdown("".join(f"<span class='tag'>{s}</span>" for s in skills[:14]),
                    unsafe_allow_html=True)

    projects = context.get("current_projects", [])
    if projects:
        st.markdown("<div class='muted' style='margin-top:0.5rem'>Projects</div>", unsafe_allow_html=True)
        st.markdown("".join(f"<span class='tag'>{p}</span>" for p in projects),
                    unsafe_allow_html=True)

    # 4. Import profile.json ──────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Import Profile JSON</div>", unsafe_allow_html=True)
    uploaded_json = st.file_uploader("profile.json", type=["json"],
                                     key="profile_upload", label_visibility="collapsed")
    if uploaded_json is not None:
        file_id = f"{uploaded_json.name}:{uploaded_json.size}"
        if st.session_state.get("last_json_id") != file_id:
            try:
                data = json.loads(uploaded_json.read().decode("utf-8"))
                base = load_profile(active)

                def merge(base, override):
                    for k, v in override.items():
                        if k not in base:
                            base[k] = v
                        elif isinstance(base[k], list) and isinstance(v, list):
                            base[k] = list(dict.fromkeys(base[k] + v))
                        elif isinstance(base[k], dict) and isinstance(v, dict):
                            merge(base[k], v)
                        elif v not in (None, "", [], {}):
                            base[k] = v
                    return base

                save_profile(active, merge(base, data))
                st.session_state.last_json_id = file_id
                st.success("Profile imported ✓")
                st.rerun()
            except Exception as e:
                st.error(f"Bad JSON: {str(e)[:60]}")

    # 5. Voice data (.txt) ────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Voice Data (.txt)</div>", unsafe_allow_html=True)
    txt_file = st.file_uploader("posts.txt", type=["txt"],
                                key="txt_upload", label_visibility="collapsed")
    if txt_file is not None and st.button("Process file", key="process_txt"):
        text = txt_file.read().decode("utf-8", errors="replace")
        posts = parse_txt(text)
        added = save_posts(posts, paths["posts"])
        if added > 0:
            all_posts = load_posts(paths["posts"])
            save_style(extract(all_posts), paths["style"])
            st.success(f"✓ {added} new posts added")
        else:
            st.info("No new posts found (already ingested)")
        st.rerun()

    # 6. Style stats ──────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Style</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='muted'>{get_summary(load_style(paths['style']))}</div>",
                unsafe_allow_html=True)

    # 7. Memory controls ──────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>Memory</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Clear Chat", key="clear_chat"):
            st.session_state.messages = []
            st.session_state.started = False
            st.session_state.editing = None
            try:
                reload()
            except Exception:
                pass
            st.rerun()
    with c2:
        if st.button("Clear Memory", key="clear_mem"):
            clear_memory(active)
            st.session_state.messages = []
            st.session_state.started = False
            st.session_state.editing = None
            try:
                reload()
            except Exception:
                pass
            st.success("Memory cleared")
            st.rerun()


# ── Main panel — chat ────────────────────────────────────────────────────────
st.markdown(
    f"<div class='chat-header'>{name}"
    f"<div class='chat-subheader'>digital twin — knows you, remembers you, talks like you</div>"
    f"</div>",
    unsafe_allow_html=True,
)

# Welcome screen before the first message.
if not st.session_state.started and not st.session_state.messages:
    st.markdown(
        f"<div class='welcome'>"
        f"<div class='big'>Talk to {name}</div>"
        f"<div class='small'>Ask anything. Edit any reply to teach the right voice.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

# Render past messages, with an edit button on each assistant message.
for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            if st.session_state.editing == i:
                edited = st.text_area("Edit response", value=msg["content"],
                                      height=150, key=f"edit_{i}")
                c1, c2, _ = st.columns([1, 1, 5])
                with c1:
                    if st.button("Save", key=f"save_{i}"):
                        question = ""
                        for j in range(i - 1, -1, -1):
                            if st.session_state.messages[j]["role"] == "user":
                                question = st.session_state.messages[j]["content"]
                                break
                        save_preference(question, msg["content"], edited)
                        st.session_state.messages[i]["content"] = edited
                        st.session_state.editing = None
                        st.rerun()
                with c2:
                    if st.button("Cancel", key=f"cancel_{i}"):
                        st.session_state.editing = None
                        st.rerun()
            else:
                st.markdown(msg["content"])
                if st.button("✏ edit", key=f"edit_btn_{i}"):
                    st.session_state.editing = i
                    st.rerun()

# Chat input.
if user_input := st.chat_input(f"Talk to {name}..."):
    st.session_state.started = True
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.spinner("Thinking..."):
        reply = chat(user_input)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
