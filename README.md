# PersonaTwin

PersonaTwin is a digital-twin chat application. Each "persona" is an AI that
answers in the first person as a specific person — it knows a structured profile
about that person, writes in their voice (learned from their own text), remembers
past conversations, and can be corrected by editing its replies. You can keep
several personas side by side and switch between them.

It is built with Streamlit (UI), Groq-hosted LLaMA (the LLM), LangChain (a small
tool-calling agent), and a local FAISS vector store (memory). All data lives on
disk in plain JSON and text files — there is no database and no cloud storage.

---

## Features

1. **Chat as a specific person.** Replies are in first person and in character.
2. **Profile import.** Upload a `profile.json` to fill identity, skills, projects,
   and goals. Uploaded fields are merged into the active persona.
3. **Voice cloning.** Upload a `.txt` of posts/notes. The app extracts writing-style
   metrics and real example lines and injects them into the prompt so replies match
   the voice.
4. **Editable replies.** Edit any answer in the chat; the correction is saved as a
   preference and steers future responses.
5. **Multiple personas.** Create, switch, and delete personas from the sidebar. Each
   persona is fully isolated in its own folder.
6. **Memory controls.** Clear the current chat, or wipe the persona's long-term
   vector memory.
7. **Sidebar overview.** Shows the persona name, role, skills, current projects, and
   how many posts have been analyzed for style.

---

## Requirements

- Python 3.10 or newer (the code uses `list[str]` type syntax).
- A Groq API key — free from https://console.groq.com/. The model used is
  `llama-3.3-70b-versatile`.
- About 100 MB of disk for the `all-MiniLM-L6-v2` sentence-transformer model, which
  downloads automatically on first run.

---

## Setup

```bash
# 1. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. add your API key
#    create a file named .env in the project root containing:
#    GROQ_API_KEY=your_key_here
```

`.env` is git-ignored and is loaded by `load_dotenv()` at the top of `agent.py`.

---

## Running

```bash
streamlit run app.py
```

Open the URL Streamlit prints (default `http://localhost:8501`). `app.py` is the
only file you run; everything else is imported by it.

---

## Using the app

The left sidebar is the control panel; the main panel is the chat. Sidebar sections,
top to bottom:

- **Persona** — pick the active persona from the dropdown. Expand *+ New persona* to
  create one (name plus an optional "how they speak" prompt). Expand *Delete this
  persona* to remove the current one (blocked if it is the last remaining persona).
  Switching, creating, or deleting clears the chat and resets the agent.
- **Persona Prompt** — edit the system prompt that defines how this persona
  speaks/behaves, then *Save Prompt*. Takes effect on the next message.
- **Profile** — read-only display of name, role @ company, skills (as tags), and
  current projects for the active persona.
- **Import Profile JSON** — upload a `profile.json` to merge into the active persona
  (see the format below). Lists are unioned; non-empty scalar fields overwrite.
- **Voice Data (.txt)** — choose a `.txt` file, then click *Process file*. The file
  is split into posts, deduplicated against what is already stored, saved, and the
  style profile is recomputed. Processing only happens on the button click.
- **Style** — one-line summary, e.g. "5 posts analyzed".
- **Memory** — *Clear Chat* resets the current session; *Clear Memory* deletes the
  persona's FAISS index and stored texts.

In the chat, every assistant reply has an **edit** button. Editing and saving records
the correction to the persona's `preferences.json`; the most recent corrections are
injected into the prompt so the persona answers more like your edits over time.

---

## How it works

A single chat turn (`agent.py → chat()`) runs as follows:

1. **Build the system prompt** (`_build_system`). All context that can be known ahead
   of time is assembled into one prompt: the persona prompt, the structured profile,
   the writing-style block plus real example posts, the last three preference
   corrections, and the top-3 semantically relevant memories retrieved from FAISS.
2. **Run the agent.** A LangChain `AgentExecutor` (tool-calling agent) is invoked with
   that system prompt, the recent chat history, and the user message. The executor is
   capped at 3 iterations and 25 seconds.
3. **Tools (exactly two).** The agent only calls a tool when the user explicitly asks
   for something that needs a runtime lookup:
   - `get_project_links(project_name)` — returns the GitHub and LinkedIn URLs for a
     project, read from the persona's `links.json`.
   - `get_current_time()` — returns the current date and time.
   Everything else (questions about projects, skills, background, follow-ups) is
   answered directly from the injected prompt, with no tool call. This is enforced by
   tight tool docstrings and an explicit "do not call tools for…" section in the
   prompt — that is what prevents the agent from looping on simple questions.
4. **Fallback.** If the agent errors, times out, or returns empty/garbled output, the
   turn falls back to a plain single LLM call with no tools, so the user never sees a
   stack trace or raw tool JSON.
5. **Persist.** The turn is appended to in-session history (capped at 8 messages) and
   embedded into the persona's FAISS index for future recall.

The active persona is read fresh on every turn, so switching personas takes effect
immediately. `reload()` clears the in-session history and the links cache.

### Memory model

- Embeddings: `all-MiniLM-L6-v2`, 384 dimensions.
- Index: `faiss.IndexFlatL2` (L2 distance). A retrieved memory is kept only if its
  distance to the query is below 1.5, so unrelated text is filtered out.
- FAISS stores vectors only, so each persona also keeps `memory_texts.json` — the raw
  texts paired with the vectors by position. Both files are created on the first chat
  message and deleted together by *Clear Memory*.

---

## Data files and formats

Everything for one persona lives in `personas/<Name>/`. Files are created as needed;
you can also edit them by hand.

**`profile.json`** — structured identity. This is also the shape expected by the
*Import Profile JSON* uploader:

```json
{
  "identity": { "name": "Momin", "age": "20", "location": "LHR-PAK" },
  "work":     { "role": "SWE L2", "company": "Google",
                "skills": ["Computer Vision", "Python"], "stack": [] },
  "personal": { "interests": ["Gym"], "goals": [] },
  "context":  { "current_projects": ["BPO QA Agent"], "notes": "" }
}
```

**`prompt.txt`** — free-text system prompt describing who the persona is and how they
speak. Editable from the sidebar.

**Voice data (`.txt` upload)** — plain text split on blank lines; each paragraph of at
least three words becomes one post. Posts are deduplicated by exact text and stored in
`posts.json`. Re-uploading the same file adds nothing new.

**`style.json`** — auto-generated from `posts.json`: average message length, emoji and
lowercase ratios, top words, informal markers, and human-readable descriptors. Used to
build the style block in the prompt.

**`links.json`** — optional; powers the `get_project_links` tool. If absent, the tool
politely reports that no links are configured.

```json
{
  "projects": {
    "ppe": {
      "name": "PPE Detector (YOLOv8)",
      "github": "https://github.com/your-handle/ppe-detector",
      "linkedin_post": "https://www.linkedin.com/posts/your-handle/ppe-detector"
    }
  }
}
```

The tool fuzzy-matches the project name the user typed against the keys
(`"ppe"`, etc.), so "show me the PPE repo" finds the `ppe` entry.

**`preferences.json`** — a list of `{question, original, preferred, saved_at}` records
written when you edit a reply. The most recent three are injected into the prompt.

**`personas/.active`** — a one-line file holding the name of the active persona.

---

## Project layout

```
app.py                Streamlit UI — the only file you run
agent.py              LLM, the 2 tools, AgentExecutor, chat() entry point, fallback
persona_manager.py    create / switch / delete personas; resolves all file paths
memory.py             FAISS add / search / clear / exists, per persona
ingestion.py          parse a .txt into deduplicated posts
style.py              extract style metrics and build the prompt block
requirements.txt      pinned dependencies
.env                  GROQ_API_KEY (git-ignored)
.streamlit/config.toml  Streamlit server config
personas/
  .active             name of the active persona
  <Name>/
    profile.json      identity, work, personal, context
    prompt.txt        how this persona speaks
    posts.json        ingested text posts
    style.json        extracted style metrics
    links.json        optional project links for the get_project_links tool
    preferences.json  saved reply edits
    memory.index      FAISS index        (created on first chat)
    memory_texts.json paired raw texts   (created on first chat)
```

---

## Configuration

- **Model / temperature** — set at the top of `agent.py` (`ChatGroq(...)`).
- **Agent limits** — `max_iterations` and `max_execution_time` on the `AgentExecutor`
  in `agent.py`.
- **Memory cutoff** — the `dist < 1.5` threshold and `k` in `memory.py`.
- **Streamlit server** — `.streamlit/config.toml`.

---

## Troubleshooting

- **"GROQ_API_KEY" / auth errors** — make sure `.env` exists in the project root and
  contains a valid key. It is loaded when `agent.py` is imported.
- **First run is slow** — the sentence-transformer model is downloading (~100 MB).
  This only happens once.
- **"No new posts found" on upload** — those exact paragraphs are already in
  `posts.json`; ingestion deduplicates by exact text.
- **A persona reply ignores recent profile/style edits** — edits apply on the next
  message; send another turn. *Save Prompt* / *Save Profile* take effect immediately
  on the following turn.
- **Data is git-ignored** — `*.json`, `*.index`, and `.env` are excluded by
  `.gitignore`, so personas live locally and are not committed.
