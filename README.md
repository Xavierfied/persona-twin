# PersonaTwin

A multi-persona digital twin chatbot. Each persona is an AI that talks in first
person, knows a structured profile about its owner, remembers past conversations
via semantic search, and can be trained to match a real writing voice from your
own social/chat exports. Built with Streamlit, LangChain (ReAct agent), Groq LLMs,
and a local FAISS vector store.

---

## Features

- **Multiple isolated personas.** Each persona lives in its own folder with its own
  profile, system prompt, memory, ingested posts, style profile, and feedback. No
  data leaks between personas. Switch, create, and delete from the sidebar.
- **Structured twin profile.** Identity, work, personal, and context fields are
  injected into the prompt and are also editable by the agent at runtime via tools.
- **Long-term semantic memory.** Every chat turn is embedded and stored in a
  per-persona FAISS index. Relevant past messages are retrieved and prepended to
  each new question.
- **Voice/style cloning.** Drop a Twitter archive, LinkedIn export, WhatsApp chat,
  or plain text. The app extracts writing-style metrics and real example posts, then
  injects them into the prompt so replies match your actual voice.
- **Feedback loop.** Edit any reply in the UI; the correction is logged and the
  preferred wording is fed back into memory.
- **Resilient agent.** The ReAct loop is capped (max 3 iterations / 30s) and falls
  back to a plain no-tool LLM answer on timeout, error, or malformed output, so the
  user never sees raw tool JSON or a stack trace.

---

## Requirements

- Python 3.10+ (uses `list[str]` / `str | None` syntax)
- A [Groq](https://console.groq.com/) API key (the LLM is `llama-3.3-70b-versatile`)
- ~100 MB for the `all-MiniLM-L6-v2` sentence-transformer model (downloaded on first run)

---

## Setup

```bash
# 1. clone, then create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. add your API key
#    create a file named .env in the project root containing:
#    GROQ_API_KEY=your_key_here
```

`.env` is git-ignored. It is loaded by `load_dotenv()` in `src/agent.py`.

---

## Running

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (default `http://localhost:8501`).

A CLI mode is also available for quick testing without the UI:

```bash
python -m src.agent
# type messages; "clear" wipes memory, "quit" exits
```

---

## Using the app

The sidebar is the control panel; the main panel is the chat.

- **Persona** — select the active persona from the dropdown, or expand
  *+ New persona* to create one (name + optional prompt). Switching or creating a
  persona clears the chat and reloads the agent automatically.
- **Persona Prompt** — edit the system prompt (how this persona speaks/behaves) and
  save. Takes effect on the next turn.
- **Profile** — edit identity, work, personal, and context fields. Lists are
  comma-separated; pets use `dog: Pixel, cat: Whiskers` form. Saved to the persona's
  `profile.json`.
- **Voice Data** — upload an export to build the style profile (see below). Shows a
  per-source post count once data is ingested.
- **Memory** — *Clear Chat* resets the current session, *Clear Memory* wipes the
  FAISS vector store, and *Clear ALL data* (two-click confirm) wipes memory, posts,
  and style for the persona while keeping its profile and prompt.
- **Delete this persona** — permanently removes the persona and all its data;
  blocked if it is the last remaining persona.

In the chat, every assistant reply has an **✏ edit** button. Editing and saving logs
the correction and teaches the preferred answer to long-term memory.

### Supported voice-data formats

| Input | Detected by | Parser |
|-------|-------------|--------|
| Twitter archive (`.zip`) | contains `tweets` | `parse_twitter_archive` |
| Twitter `tweets.js`/`.json` | `.js` / `.json` | `parse_twitter_json` |
| LinkedIn export (`.zip`) | contains `shares`/`posts` | `parse_linkedin_export` |
| LinkedIn `.csv` | `.csv` | `parse_linkedin_csv` |
| WhatsApp chat (`.txt`) | first line starts `d/m/y` | `parse_whatsapp_export` |
| Plain notes (`.txt`) | any other `.txt` | `parse_text_file` |

Ingestion deduplicates by post text, so re-uploading the same export adds nothing new.

---

## How it works

A chat turn (`src/agent.py → chat()`) does the following:

1. Short greetings short-circuit to a canned reply (avoids burning an LLM call).
2. The twin profile (`twin_as_text()`) and style block (`build_style_block()`) are
   built and injected into the prompt.
3. The top-3 semantically relevant past messages are retrieved from FAISS and
   prepended to the user's input.
4. The ReAct `AgentExecutor` runs with five tools (current time, read/update/dump
   twin profile, search memory). It is capped at 3 iterations / 30 s.
5. If the loop errors, times out, or returns empty/JSON/sentinel output, a no-tool
   fallback answers directly from the persona + profile.
6. The turn is appended to in-session history and embedded into FAISS for recall.

Persona switching does **not** rebuild the agent. The `persona` string is passed at
invoke time, so `reload_agent()` just re-reads the active prompt and clears
in-session history — cheap and instant.

### Memory model

- Embeddings: `all-MiniLM-L6-v2`, 384-dim, L2-normalized.
- Index: `faiss.IndexFlatIP` (inner product on normalized vectors = cosine similarity).
- Legacy L2 indexes are auto-migrated to IP on load.
- Each persona stores `vector_memory.index` (FAISS) + `vector_texts.json` (the paired
  raw texts, since FAISS stores vectors only).

---

## Project layout

```
app.py                 Streamlit UI (sidebar controls + chat panel)
twin.py                Structured profile load/save + dotted-key get/set + prompt text
persona_manager.py     Per-persona folders, active-persona tracking, create/delete/clear
src/agent.py           LLM, ReAct agent, tools, chat() entry point, fallbacks
utils/
  vector_memory.py     FAISS embed / add / retrieve / clear (per persona)
  preferences.py       Feedback store + feeds corrections back into memory
ingestion/
  pipeline.py          File-type detection + dispatch, save/load/stats
  twitter.py linkedin.py text.py models.py   Per-source parsers
style/
  extractor.py         Writing-style metrics from ingested posts
  prompt_builder.py    Builds the style block injected into the prompt
personas/<Name>/       profile.json, personainfo.txt, ingested_posts.json,
                       style_profile.json, preferences.json, vector_memory.index,
                       vector_texts.json
personas/active.txt    Name of the currently active persona
tests/                 test_ingestion.py, test_style.py
```

On first run, any pre-persona data under `memories/` and `history/` is migrated once
into `personas/Momin/` (see `migrate_legacy_data`). Originals are left untouched.

---

## Tests

```bash
pytest tests/
```

Covers the ingestion parsers and the style extractor.

---

## Notes

- Data files (`*.json`, `*.index`) and `.env` are git-ignored; personas live locally
  and are not committed.
- The LLM model and the agent's iteration/time caps are set in `src/agent.py`.
- The ingestion/style modules are optional — if their import fails, the app still runs
  and the Voice Data section shows "Ingestion module not available".
