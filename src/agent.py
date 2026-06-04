from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

"""_Langchain imports________________________________________________________________________
"""
from langchain_core.tools     import tool
from langchain_groq           import ChatGroq
from langchain_core.prompts   import PromptTemplate
from langchain_core.messages  import HumanMessage, AIMessage, SystemMessage
from langchain_classic.agents import AgentExecutor, create_react_agent

"""_Project Imports__________________________________________________________________________
"""
from twin import set_field, twin_as_text
from utils.vector_memory import add_to_memory, retrieve_relevant
from style.prompt_builder import build_style_block
from persona_manager import (
    get_active_persona, get_persona_paths,
    clear_persona_memory, migrate_legacy_data,
)

load_dotenv()


def _log_turn(user_message: str, reply: str):
    """
    Persist a turn as embeddings so past conversations stay semantically
    searchable. Replaces the old plain-text chat log. Failures are swallowed
    so logging can never crash a chat turn.
    """
    try:
        add_to_memory(f"User: {user_message}")
        add_to_memory(f"Agent: {reply}")
    except Exception:
        pass


"""_Persona________________________________________________________________________________
"""
# Move any pre-persona data into personas/Momin on first run, then load the
# active persona's system prompt. Runs before PERSONA is read so the prompt
# reflects the correct persona from the very first import.
migrate_legacy_data()


def _load_persona_text() -> str:
    try:
        return get_persona_paths()["prompt"].read_text(encoding="utf-8").strip()
    except Exception:
        return "You are an AI digital twin. Respond in first person, helpful and direct."


PERSONA = _load_persona_text()

"""_Loading LLM____________________________________________________________________________
"""
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    streaming=False,
)

"""_Tools__________________________________________________________________________________
"""
@tool
def get_current_time() -> str:
    """Get the current date and time. Use when the user asks what time or date it is"""
    return datetime.now().strftime("Date: %A, %B %d %Y | Time: %I:%M %p")


@tool
def get_twin_field(dotted_key: str) -> str:
    """
    Look up a specific field from the user's twin profile.
    Use when the user asks what you know about them.
    Examples of valid keys: 'identity.name', 'work.company', 'personal.pets'
    """
    from twin import get_field
    return get_field(dotted_key)


@tool
def update_twin_field(update: str) -> str:
    """
    Update a field in the user's twin profile when they share new info about themselves.
    Use when the user mentions their name, job, company, skills, interests, pets, or goals.
    Format: dotted.key=value  (single string, equals sign separates key and value)
    Examples:
        identity.name=Momin
        work.company=Webevis
        work.skills=Computer Vision
    """
    if "=" not in update:
        return "Invalid format. Use: dotted.key=value"
    dotted_key, value = update.split("=", 1)
    return set_field(dotted_key.strip().strip("'\""), value.strip().strip("'\""))

@tool
def get_all_twin_data() -> str:
    """
    Return the user's complete profile — all fields at once.
    Use when the user asks for all their details, everything you know about them, or a full summary.
    """
    return twin_as_text()

@tool
def search_memory(query: str) -> str:
    """
    Search Past conversation history for context relevant to the current question.
    Use when the user refrences something from earlier that isn't in the recent chat
    """
    results = retrieve_relevant(query, k=3)

    if not results:
        return "No relevant past context found"
    return "\n".join(f"-{r}" for r in results)


TOOLS = [
    get_current_time,
    get_all_twin_data,
    get_twin_field,
    update_twin_field,
    search_memory
]

"""_Chat History__________________________________________________________________________
"""
chat_history = []

"""_Prompt__________________________________________________________________________________
"""
_REACT_TEMPLATE = """{persona}{twin_context}

You have access to the following tools:
{tools}

STRICT FORMAT RULES — follow exactly:
- "Action:" must contain ONLY the tool name, nothing else. No parentheses, no arguments.
  CORRECT:   Action: search_memory
  INCORRECT: Action: search_memory(query="hello")
- "Action Input:" must contain ONLY the raw value. No parameter names, no equals signs.
  CORRECT:   Action Input: hello
  INCORRECT: Action Input: query="hello"
- If the [User Twin Profile] above already contains the answer, go DIRECTLY to Final Answer — do NOT call get_twin_field or get_all_twin_data.
- If the user's message is a follow-up (e.g. "in bullet points", "summarize that"), check
  "Previous conversation" first before calling any tool.
- Only call search_memory when the user references something that is NOT in "Previous conversation".
- Never output a tool name or raw JSON as your Final Answer. The Final Answer must be plain natural language.

Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Previous conversation:
{chat_history}

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

# `persona` is supplied at invoke time (not partialled) so reload_agent() can
# swap personas without rebuilding the agent/executor.
prompt = PromptTemplate.from_template(_REACT_TEMPLATE)

def _format_history(history: list) -> str:
    if not history:
        return "None"
    return "\n".join(
        f"Human: {m.content}" if isinstance(m, HumanMessage) else f"Assistant: {m.content}"
        for m in history
    )

"""_Agent__________________________________________________________________________________
"""
agent = create_react_agent(llm, TOOLS, prompt)

# AgentExecutor is the loop that runs the agent, executes any tool call, feeds the
# result back, and repeats until a Final Answer (or a limit) is reached.
#   max_iterations    — hard cap on Thought/Action cycles (prevents infinite loops)
#   max_execution_time— wall-clock cap in seconds (prevents hangs)
#   handle_parsing_errors — feed malformed output back to the model instead of crashing
agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=3,
    max_execution_time=30,
)


"""_Fallback helpers________________________________________________________________________
"""
# Phrases AgentExecutor emits when it gives up (hit max_iterations / time limit).
_STOP_MARKERS = ("Agent stopped", "stopped due to")


def _direct_answer(user_message: str) -> str:
    """
    No-tool fallback. Used when the agent loop raises, times out, or leaks raw
    tool-call output. Answers in-character using the persona + twin profile only.
    """
    messages = [
        SystemMessage(content=PERSONA + twin_as_text()),
        HumanMessage(content=user_message),
    ]
    resp = llm.invoke(messages)
    return resp.content if isinstance(resp.content, str) else str(resp.content)


def _looks_broken(reply: str) -> bool:
    """True if the agent output is empty, a stop sentinel, or leaked JSON/tool output."""
    if not reply or not reply.strip():
        return True
    stripped = reply.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return True
    return any(marker in reply for marker in _STOP_MARKERS)


def reload_agent():
    """
    Re-read the active persona's prompt and clear in-session history.
    Call after switching/creating a persona or editing its prompt. The agent and
    executor don't need rebuilding because `persona` is passed at invoke time.
    """
    global PERSONA, chat_history
    PERSONA = _load_persona_text()
    chat_history = []
    print(f"  [agent] reloaded for persona: {get_active_persona()}")


"""________________________________________________________________________________________
"""
def chat(user_message: str) -> str:
    """Single entry point called by app.py or the CLI."""

    global chat_history
    normalized_message = user_message.strip().lower()
    _greetings = {"hi", "hello", "hey", "yo", "hullo", "hiya", "howdy"}
    words = normalized_message.split()
    first_word = words[0] if words else ""
    if first_word in _greetings and len(words) <= 5:
        reply = "Hello! How can I help you?"
        chat_history.append(HumanMessage(content=user_message))
        chat_history.append(AIMessage(content=reply))
        _log_turn(user_message, reply)
        return reply

    # Build twin context for the prompt.
    twin_context = twin_as_text() + build_style_block()

    # Retrieve semantically relevant past messages and prepend them as context.
    relevant = retrieve_relevant(user_message, k=3)
    if relevant:
        context_block = "\n".join(f"- {r}" for r in relevant)
        enriched_input = (
            f"[relevant past context]\n{context_block}"
            f"\n\nUser: {user_message}"
        )
    else:
        enriched_input = user_message

    # Run the agent; on any failure, timeout, or leaked output, fall back to a
    # plain no-tool LLM answer so the user never sees raw JSON or a stack trace.
    try:
        result = agent_executor.invoke({
            "input":        enriched_input,
            "persona":      PERSONA,
            "twin_context": twin_context,
            "chat_history": _format_history(chat_history),
        })
        reply = result.get("output", "")
        if not isinstance(reply, str):
            reply = str(reply)
        if _looks_broken(reply):
            reply = _direct_answer(user_message)
    except Exception:
        reply = _direct_answer(user_message)

    # Update history with Message objects.
    chat_history.append(HumanMessage(content=user_message))
    chat_history.append(AIMessage(content=reply))

    # Persist the turn as embeddings for long-term semantic recall.
    _log_turn(user_message, reply)

    return reply



if __name__ == "__main__":
    while True:
        msg = input("You: ").strip()
        if msg == "quit":
            break
        if msg == "clear":
            chat_history.clear()
            clear_persona_memory()
            print("Memory cleared (chat history + vector store).")
            continue
        if not msg:
            continue
        print(f"\nAgent: {chat(msg)}\n")
