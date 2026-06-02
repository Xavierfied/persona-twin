"""
The PersonaTwin ReAct agent: prompt, executors, and the chat() entry point.

Three executors are built up front — one per memory mode — so switching backend
at call time (chat(..., mode=...)) is a dict lookup, not a rebuild.
"""
from langchain_groq           import ChatGroq
from langchain_core.prompts   import PromptTemplate
from langchain_core.messages  import HumanMessage, AIMessage, SystemMessage
from langchain_classic.agents import AgentExecutor, create_react_agent

from personatwin import config
from personatwin.profile import twin_as_text
from personatwin.memory.vector import add_to_memory, retrieve_relevant, clear_vector_memory
from personatwin.tools import TOOLS, TOOLS_FAISS, TOOLS_GRAPH

"""_Knowledge graph init____________________________________________________________________
Boot-time: build the graph if it's empty, skip if already populated.
Wrapped in try/except so a dead Neo4j instance doesn't prevent the agent from starting —
it just means query_knowledge_graph will return an unavailability message at runtime.
"""
try:
    from personatwin.memory.graph import build_graph, graph_is_populated
    if not graph_is_populated():
        print("  [graph] building knowledge graph...")
        build_graph()
    else:
        print("  [graph] knowledge graph already populated.")
except Exception as _graph_err:
    print(f"  [graph] Neo4j unavailable at startup ({_graph_err}); skipping graph init.")

"""_Persona________________________________________________________________________________
"""
PERSONA = config.PERSONA_FILE.read_text(encoding="utf-8").strip()

"""_Loading LLM____________________________________________________________________________
"""
llm = ChatGroq(
    model=config.LLM_MODEL,
    temperature=config.LLM_TEMPERATURE_CHAT,
    streaming=False,
)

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
- "Action Input:" is a single raw string — do NOT wrap it in Python-style kwargs.
  CORRECT:   Action Input: hello
  INCORRECT: Action Input: query="hello"
  EXCEPTION: tools whose description shows a "key=value; key=value" payload
  (update_twin_field, add_or_update_project, add_skill, set_education) — use that exact format.
- Never output a tool name or raw JSON as your Final Answer. The Final Answer must be plain natural language.
- Never call the same tool twice in one chain. If you already have the tool's output, use it.

ROUTING RULES — use exactly one tool, the right one, on the first try:
1. Questions about PROJECTS, SKILLS, WORK HISTORY, EDUCATION, TOOLS USED, COMPANIES, RELATIONSHIPS:
   → call query_knowledge_graph DIRECTLY. Do NOT call get_all_twin_data or search_memory first.
2. Questions about NAME, AGE, LOCATION, ROLE, COMPANY, PERSONAL INTERESTS:
   → the [User Twin Profile] is already shown above — answer DIRECTLY from it, no tool.
   → For "who are you" / "tell me about yourself" / "introduce yourself": give a 2-3 sentence
     first-person intro (name, role + company, main focus, location) — never a bare one-liner.
3. Follow-up reformatting ("in bullet points", "summarize that", "shorter"):
   → use "Previous conversation" only. Do NOT call any tool.
4. Questions about past conversations the user references specifically:
   → call search_memory ONLY if the answer is NOT in "Previous conversation".
5. Never call get_all_twin_data when looking for project lists — the profile does not store projects.
6. SOURCE OF TRUTH: the [User Twin Profile] and knowledge-graph results are authoritative.
   If anything in "earlier conversation" / "[relevant past context]" conflicts with them,
   trust the profile/graph — past chat may be stale.
7. RECORDING NEW FACTS — pick the right store:
   - personal quick-facts (name, age, location, role, company, interests, goals, pets)
     → update_twin_field
   - a project (new or changed), or a skill, or education
     → add_or_update_project / add_skill / set_education (these write to the graph)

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

prompt = PromptTemplate.from_template(_REACT_TEMPLATE).partial(persona=PERSONA)


def _format_history(history: list) -> str:
    if not history:
        return "None"
    return "\n".join(
        f"Human: {m.content}" if isinstance(m, HumanMessage) else f"Assistant: {m.content}"
        for m in history
    )

"""_Agents / Executors______________________________________________________________________
One executor per memory mode. AgentExecutor is the loop that runs the agent, executes any
tool call, feeds the result back, and repeats until a Final Answer (or a limit) is reached.
  max_iterations    — hard cap on Thought/Action cycles (prevents infinite loops)
  max_execution_time— wall-clock cap in seconds (prevents hangs)
  handle_parsing_errors — feed malformed output back to the model instead of crashing
"""
_EXEC_KWARGS = dict(verbose=True, handle_parsing_errors=True, max_iterations=3, max_execution_time=30)

agent_executor = AgentExecutor(agent=create_react_agent(llm, TOOLS,       prompt), tools=TOOLS,       **_EXEC_KWARGS)
_exec_faiss    = AgentExecutor(agent=create_react_agent(llm, TOOLS_FAISS, prompt), tools=TOOLS_FAISS, **_EXEC_KWARGS)
_exec_graph    = AgentExecutor(agent=create_react_agent(llm, TOOLS_GRAPH, prompt), tools=TOOLS_GRAPH, **_EXEC_KWARGS)

_EXECUTORS = {"all": agent_executor, "faiss": _exec_faiss, "graph": _exec_graph}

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


"""_Entry points____________________________________________________________________________
"""
def chat(user_message: str, mode: str = config.DEFAULT_MODE) -> str:
    """Single entry point called by app.py or main.py. mode: 'all' | 'faiss' | 'graph'."""

    global chat_history
    normalized_message = user_message.strip().lower()
    _greetings = {"hi", "hello", "hey", "yo", "hullo", "hiya", "howdy"}
    words = normalized_message.split()
    first_word = words[0] if words else ""
    if first_word in _greetings and len(words) <= 5:
        reply = "Hello! How can I help you?"
        chat_history.append(HumanMessage(content=user_message))
        chat_history.append(AIMessage(content=reply))
        add_to_memory(f"User: {user_message}")
        add_to_memory(f"Assistant: {reply}")
        return reply

    # Build twin context for the prompt.
    twin_context = twin_as_text()

    # Retrieve semantically relevant past messages and append to the input.
    relevant = retrieve_relevant(user_message, k=3)
    enriched_input = user_message
    if relevant:
        context_block = "\n".join(f"- {r}" for r in relevant)
        enriched_input += (
            "\n\n[earlier conversation — may be OUTDATED; the User Twin Profile and "
            "knowledge graph above are authoritative if they disagree]\n" + context_block
        )

    # Run the agent; on any failure, timeout, or leaked output, fall back to a
    # plain no-tool LLM answer so the user never sees raw JSON or a stack trace.
    try:
        result = _EXECUTORS.get(mode, agent_executor).invoke({
            "input":        enriched_input,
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

    # Store into FAISS for long-term recall.
    add_to_memory(f"User: {user_message}")
    add_to_memory(f"Assistant: {reply}")

    return reply


def repl(mode: str = config.DEFAULT_MODE) -> None:
    """Interactive terminal chat loop. 'quit' exits; 'clear' wipes chat + vector memory."""
    print(f"PersonaTwin REPL — mode='{mode}'. Type 'quit' to exit, 'clear' to reset memory.\n")
    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if msg == "quit":
            break
        if msg == "clear":
            chat_history.clear()
            clear_vector_memory()
            print("Memory cleared (chat history + vector store).")
            continue
        if not msg:
            continue
        print(f"\nAgent: {chat(msg, mode=mode)}\n")
