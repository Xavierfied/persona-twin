# PersonaTwin

An AI agent that acts as your digital twin. You talk to it, it responds in your voice, remembers what you tell it, and knows your projects, skills, and background.

---

## How it works

There are two memory systems running side by side:

**FAISS (vector store)** — remembers conversation. Every message you exchange gets embedded and stored. When you ask something, it pulls back the most relevant past exchanges and feeds them into the prompt as context. This is what lets the twin "remember" things you said earlier.

**Neo4j (knowledge graph)** — stores structured facts about you. Your projects, skills, education, and where you work are stored as nodes and relationships. When you ask "which projects use YOLOv8?" it runs a Cypher query against the graph rather than guessing from conversation history.

The agent (LangChain ReAct + Groq LLaMA) decides which tool to use per question. Simple identity questions answer straight from your injected profile. Relationship questions hit the graph. Memory recall hits FAISS. You can also update both stores from chat — profile fields update the JSON, and saying "I built a new project called X with skill Y" writes directly to the graph.

---

## Project structure

```
PersonaTwin/
├── app.py                  Streamlit web UI
├── main.py                 CLI with argparse
├── personatwin/
│   ├── config.py           all settings in one place (paths, model, Neo4j creds)
│   ├── agent.py            the ReAct agent + chat loop
│   ├── tools.py            every tool the agent can call
│   ├── profile.py          read/write the twin profile JSON
│   └── memory/
│       ├── vector.py       FAISS — stores and retrieves conversation
│       ├── graph.py        Neo4j — structured facts + Cypher queries
│       └── preferences.py  logs edits you make to the twin's answers
├── data/
│   ├── memories/           twin_profile.json, persona text, FAISS index
│   └── history/            past conversation texts, preference log
└── tests/
    └── test_graph.py       quick smoke test for the knowledge graph
```

---

## Setup

**1. Install dependencies**

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

**2. Create a `.env` file in the project root**

```
GROQ_API_KEY=your_key_here
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

Get a Groq API key at [console.groq.com](https://console.groq.com). Neo4j Desktop runs locally — start your database before launching the app.

---

## Running

**Web UI**
```bash
streamlit run app.py
```

**Terminal**
```bash
python main.py                    # interactive chat
python main.py --mode graph       # graph only
python main.py --mode faiss       # FAISS only
python main.py --ask "your question"   # one-shot, prints answer and exits
python main.py --rebuild-graph    # wipe and rebuild Neo4j from scratch
python main.py --clear            # clear FAISS conversation memory
```

---

## Memory modes

| Mode | What's active | When to use |
|---|---|---|
| `all` | FAISS + graph | normal use |
| `faiss` | FAISS only | testing conversation recall |
| `graph` | graph only | testing structured queries |

The web UI has a toggle for this directly in the chat panel.

---

## Updating your twin from chat

| What you want to change | How to say it |
|---|---|
| Personal details (name, role, company, interests) | "my role is now X" / "I work at Y" |
| Add a project | "I built a project called X using LangChain and FAISS" |
| Add a skill | "I picked up Rust" / "I used Whisper in the BPO project" |
| Update education | "I'm in my 7th semester now" |

Profile fields write to `twin_profile.json`. Projects, skills, and education write directly to the Neo4j graph. Role and company sync to both automatically.
