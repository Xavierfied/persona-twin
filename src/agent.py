import math
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

"""_Langchain imports________________________________________________________________________
"""
from langchain_core.tools     import tool
from langchain_groq           import ChatGroq
from langchain_core.prompts   import PromptTemplate
from langchain_core.messages  import HumanMessage, AIMessage
from langchain_classic.agents import AgentExecutor, create_react_agent
# from langchain_classic.memory import ConversationBufferMemory # Deprecated for this version

"""_Project Imports__________________________________________________________________________
"""
from twin import load_twin, set_field, twin_as_text
from utils.vector_memory import add_to_memory, retrieve_relevant

load_dotenv()


"""_Persona________________________________________________________________________________
"""
BASE_DIR = Path(__file__).resolve().parent.parent
with (BASE_DIR / "memories" / "personainfo.txt").open("r", encoding="utf-8") as f:
    PERSONA = f.read()

"""_Loading LLM____________________________________________________________________________
"""
llm = ChatGroq(
    model = "meta-llama/llama-4-scout-17b-16e-instruct",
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
        return "Np relevant past context found"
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
- If the user's message is a follow-up (e.g. "in bullet points", "summarize that"), check
  "Previous conversation" first before calling any tool.
- Only call search_memory when the user references something that is NOT in "Previous conversation".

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

"""_Agent__________________________________________________________________________________
"""
agent = create_react_agent(llm, TOOLS, prompt)

# AgentExecutor is the loop that:
#   1. Runs the agent
#   2. If tool_call → executes tool → feeds result back → runs agent again
#   3. If no tool_call → returns final answer
# verbose=True prints the reasoning steps in terminal (useful for learning)

agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5
)


"""________________________________________________________________________________________
"""
def chat(user_message: str)-> str:
    """Single Entry point called by app.py or CLI"""
    
    global chat_history
    normalized_message = user_message.strip().lower()
    if normalized_message in {"hi", "hello", "hey", "yo", "hullo"}:
        reply = "Hello. How can I help you?"
        chat_history.append(HumanMessage(content=user_message))
        chat_history.append(AIMessage(content=reply))
        add_to_memory(f"User: {user_message}")
        add_to_memory(f"Assistant: {reply}")
        return reply

    # Making twin context
    twin_context = twin_as_text()

    # Retrive Semantically relevant past msgs and adds to input
    relevant = retrieve_relevant(user_message, k=3)
    enriched_input = user_message

    if relevant:
        context_block = "\n".join(f"- {r}" for r in relevant)
        enriched_input += f"\n\n[relevant past context]\n{context_block}"

    result = agent_executor.invoke({
        "input":        enriched_input,
        "twin_context": twin_context,
        "chat_history": _format_history(chat_history),
    })

    # update history with Message objects
    chat_history.append(HumanMessage(content=user_message))
    chat_history.append(AIMessage(content=result["output"]))

    # store into FAISS for long-term recall
    add_to_memory(f"User: {user_message}")
    add_to_memory(f"Assistant: {result['output']}")
    
    return result["output"]



if __name__ == "__main__":
    while True:
        msg = input("You: ").strip()
        if msg == "quit":
            break
        print(f"\nAgent: {chat(msg)}\n")