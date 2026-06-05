"""
Agent with a LangChain tool-calling AgentExecutor and exactly 2 tools.

Everything that can be pre-computed (profile, style, preferences, memory) is
injected into the system prompt, so the LLM only reaches for a tool when it
genuinely needs a runtime lookup (project links or the current time). Tight
docstrings with explicit "do NOT call this for" sections keep the model from
firing tools on simple questions — that was the old loop bug.
"""
import os, json
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

import memory as mem
import style as sty
import ingestion as ing
from persona_manager import (
    get_active, get_paths, load_profile,
    load_prompt, load_prefs, save_prefs
)

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────
LLM = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    streaming=False
)

# ── Tools — exactly 2 ────────────────────────────────────────────────────────
LINKS_CACHE: dict = {}   # loaded once per persona switch


def _load_links() -> dict:
    """Load links.json for active persona if it exists."""
    global LINKS_CACHE
    if LINKS_CACHE:
        return LINKS_CACHE
    paths      = get_paths(get_active())
    links_file = paths["dir"] / "links.json"
    if links_file.exists():
        try:
            LINKS_CACHE = json.loads(links_file.read_text("utf-8"))
        except Exception:
            LINKS_CACHE = {}
    return LINKS_CACHE


@tool
def get_project_links(project_name: str) -> str:
    """
    Returns the GitHub URL and LinkedIn post URL for one of
    the persona's projects.

    ONLY call this when the user explicitly asks for a link,
    URL, GitHub repo, or demo video for a specific project.

    Do NOT call this for general questions about projects,
    skills, or experience — answer those from your own knowledge.

    Examples of when to call:
      "can I see the GitHub for your PPE project?"
      "show me the link to your F1 livery repo"
      "do you have a demo video?"

    Examples of when NOT to call:
      "tell me about your PPE project"
      "what projects have you worked on?"
      "what tools did you use?"

    Pass the project name as given by the user.
    """
    links    = _load_links()
    projects = links.get("projects", {})

    if not projects:
        return (
            "No project links configured yet. "
            "Add a links.json file to the persona folder."
        )

    # fuzzy match
    name_clean  = project_name.lower().replace(" ", "_").replace("-", "_")
    matched_key = None
    for key in projects:
        if key in name_clean or name_clean in key:
            matched_key = key
            break

    if not matched_key:
        available = ", ".join(projects.keys())
        return (
            f"No link found for '{project_name}'. "
            f"Available projects: {available}"
        )

    p     = projects[matched_key]
    lines = [f"**{p.get('name', matched_key)}**"]

    if p.get("github"):
        lines.append(f"GitHub: {p['github']}")
    if p.get("linkedin_post"):
        lines.append(f"LinkedIn post + demo: {p['linkedin_post']}")
    else:
        lines.append("LinkedIn post: not posted yet")

    return "\n".join(lines)


@tool
def get_current_time() -> str:
    """
    Returns the current date and time.

    ONLY call this when the user explicitly asks what time
    or date it is right now.

    Do NOT call this for any other reason.
    """
    return datetime.now().strftime(
        "Date: %A, %B %d %Y | Time: %I:%M %p"
    )


TOOLS = [get_project_links, get_current_time]


# ── System prompt builder ────────────────────────────────────────────────────
def _build_system(persona_name: str, user_message: str) -> str:
    """
    Build full system prompt for this turn.
    All context injected here so agent doesn't need
    to call tools for basic questions.
    """
    paths   = get_paths(persona_name)
    prompt  = load_prompt(persona_name)
    profile = load_profile(persona_name)

    # ── Profile block ──────────────────────────────────────
    ident    = profile.get("identity", {})
    work     = profile.get("work", {})
    personal = profile.get("personal", {})
    context  = profile.get("context", {})

    profile_lines = []
    if ident.get("name"):
        profile_lines.append(f"Name: {ident['name']}")
    if ident.get("age"):
        profile_lines.append(f"Age: {ident['age']}")
    if ident.get("location"):
        profile_lines.append(f"Location: {ident['location']}")
    if work.get("role") and work.get("company"):
        profile_lines.append(
            f"Role: {work['role']} at {work['company']}"
        )
    elif work.get("role"):
        profile_lines.append(f"Role: {work['role']}")
    if work.get("skills"):
        profile_lines.append(
            f"Skills: {', '.join(work['skills'])}"
        )
    if work.get("stack"):
        profile_lines.append(
            f"Stack: {', '.join(work['stack'])}"
        )
    if context.get("current_projects"):
        profile_lines.append(
            f"Current projects: "
            f"{', '.join(context['current_projects'])}"
        )
    if personal.get("goals"):
        profile_lines.append(
            f"Goals: {', '.join(personal['goals'])}"
        )
    if context.get("notes"):
        profile_lines.append(f"Notes: {context['notes']}")

    profile_block = (
        "\n\n[Your profile — answer questions about yourself from this]\n"
        + "\n".join(profile_lines)
    ) if profile_lines else ""

    # ── Style block ────────────────────────────────────────
    style_profile = sty.load_style(paths["style"])
    posts         = ing.load_posts(paths["posts"])
    style_block   = sty.build_block(style_profile, posts)

    # ── Preference block ───────────────────────────────────
    prefs      = load_prefs(persona_name)
    pref_block = ""
    if prefs:
        recent     = prefs[-3:]
        pref_lines = [
            "\n\n[Style corrections — respond like this, not formally]"
        ]
        for p in recent:
            q  = p.get("question", "")[:60]
            pr = p.get("preferred", "")[:120]
            pref_lines.append(f'Q: "{q}" → respond like: "{pr}"')
        pref_block = "\n".join(pref_lines)

    # ── Memory block ───────────────────────────────────────
    relevant  = mem.search(user_message, persona_name, k=3)
    mem_block = ""
    if relevant:
        mem_block = (
            "\n\n[Relevant past context — "
            "use if helpful, ignore if not relevant]\n"
            + "\n".join(f"- {r}" for r in relevant)
        )

    # ── Tool guidance ──────────────────────────────────────
    tool_guidance = """

[Tool usage rules — follow strictly]
You have 2 tools: get_project_links and get_current_time.
Only call a tool when the user EXPLICITLY asks for:
  - A link, URL, GitHub repo, or demo → get_project_links
  - The current time or date → get_current_time

For ALL other questions — answer directly from your profile
and knowledge above. Do not call tools for:
  - General questions about your projects or skills
  - Questions about your background or experience
  - Follow-up questions or clarifications
  - Anything you can answer from the profile above
"""

    return (
        prompt
        + profile_block
        + style_block
        + pref_block
        + mem_block
        + tool_guidance
        + "\n\nNever say you are an AI. "
          "Respond in first person as yourself only. "
          "When a tool returns links or URLs, paste those exact URLs into "
          "your reply — don't just say you shared them."
    )


# ── Prompt template ──────────────────────────────────────────────────────────
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

# ── Agent + executor ─────────────────────────────────────────────────────────
_agent    = create_tool_calling_agent(LLM, TOOLS, PROMPT)
_executor = AgentExecutor(
    agent=_agent,
    tools=TOOLS,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=3,
    max_execution_time=25
)

# ── Chat history ─────────────────────────────────────────────────────────────
_history: list = []   # HumanMessage + AIMessage, capped at 8


# ── chat() ───────────────────────────────────────────────────────────────────
def chat(user_message: str) -> str:
    global _history

    persona = get_active()
    system  = _build_system(persona, user_message)

    try:
        result = _executor.invoke({
            "input":         user_message,
            "system_prompt": system,
            "chat_history":  _history[-8:],
        })
        reply = result.get("output", "")

        # detect broken output
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("empty or non-string output")
        if reply.strip().startswith("{") and "tool" in reply:
            raise ValueError("raw tool call leaked to output")

    except Exception as e:
        print(f"  [agent] fallback triggered: {e}")
        try:
            # direct LLM call — no tools, no loop
            fb = LLM.invoke([
                SystemMessage(content=load_prompt(persona)),
                HumanMessage(content=user_message)
            ])
            reply = fb.content
        except Exception as e2:
            reply = (
                "sorry, ran into an issue — "
                f"try again ({str(e2)[:40]})"
            )

    # update history (capped)
    _history.append(HumanMessage(content=user_message))
    _history.append(AIMessage(content=reply))
    if len(_history) > 8:
        _history = _history[-8:]

    # store in FAISS
    try:
        mem.add(f"User: {user_message}", persona)
        mem.add(f"Agent: {reply}", persona)
    except Exception:
        pass

    return reply


# ── Helpers ──────────────────────────────────────────────────────────────────
def reload():
    """Reset history and links cache on persona switch."""
    global _history, LINKS_CACHE
    _history    = []
    LINKS_CACHE = {}


def save_preference(question: str, original: str, preferred: str):
    persona = get_active()
    prefs   = load_prefs(persona)
    prefs.append({
        "question":  question,
        "original":  original,
        "preferred": preferred,
        "saved_at":  datetime.now().isoformat()
    })
    save_prefs(persona, prefs)
