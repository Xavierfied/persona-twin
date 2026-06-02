# PersonaTwin

A digital-twin persona agent. It chats in your voice, remembers conversations
in a FAISS vector store, and answers structured questions about your work,
projects, and skills from a Neo4j knowledge graph.

## Project layout

```
PersonaTwin/
├── app.py                  Streamlit web UI
├── main.py                 command-line interface (argparse)
├── pyproject.toml
├── requirements.txt
├── personatwin/            the package
│   ├── config.py           all paths, env vars, model name, modes
│   ├── agent.py            ReAct agent, executors, chat() / repl()
│   ├── tools.py            @tool definitions + TOOLS / TOOLS_FAISS / TOOLS_GRAPH
│   ├── profile.py          twin profile (load/save/get/set/render)
│   └── memory/
│       ├── vector.py       FAISS semantic recall
│       ├── graph.py        Neo4j knowledge graph + Cypher QA
│       └── preferences.py  user-correction log → fed back into memory
├── data/
│   ├── memories/           persona text, twin profile JSON, FAISS index
│   └── history/            conversation texts, preference log
└── tests/
    └── test_graph.py       knowledge-graph smoke test
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` in the project root:

```
GROQ_API_KEY=your_key_here
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

## Run

Web UI:

```powershell
streamlit run app.py
```

Command line:

```powershell
python main.py                      # interactive chat (FAISS + graph)
python main.py --mode graph         # knowledge-graph retrieval only
python main.py --mode faiss         # FAISS retrieval only
python main.py --rebuild-graph      # wipe + rebuild Neo4j, then chat
python main.py --clear              # clear FAISS vector memory, then chat
python main.py --ask "which projects use YOLOv8?"   # single-shot, then exit
```

## Memory modes

| Mode    | FAISS recall | Knowledge graph | Use for                                   |
|---------|:------------:|:---------------:|-------------------------------------------|
| `all`   | ✓            | ✓               | normal use (default)                      |
| `faiss` | ✓            | —               | testing semantic recall in isolation      |
| `graph` | —            | ✓               | testing structured graph queries in isolation |

The web UI exposes the same switch in the sidebar (**Memory Backend**).

## Test the knowledge graph

```powershell
python tests/test_graph.py
```
