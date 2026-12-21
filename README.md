# Memory in LLMs with LangGraph

Hands-on Jupyter notebooks that show how to give an LLM chatbot **memory** using [LangGraph](https://langchain-ai.github.io/langgraph/), covering:

- **Short-term memory (STM):** remembering the current conversation (a *thread*)
- **Long-term memory (LTM):** remembering facts about a *user* across conversations

Each notebook is small and focused on one idea. Run them in the order below. Every notebook builds on the previous one.

All chat examples use NVIDIA-hosted models (via `langchain-nvidia-ai-endpoints`), and the persistent examples use PostgreSQL running in Docker.

---

## Table of contents

- [Why memory?](#why-memory)
- [Short-term vs long-term memory](#short-term-vs-long-term-memory)
- [Notebooks](#notebooks)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running the notebooks](#running-the-notebooks)
- [Key concepts](#key-concepts)
- [Troubleshooting](#troubleshooting)

---

## Why memory?

An LLM is **stateless**: every call only knows what is in that call's prompt. Without memory:

```
You: Hi! My name is Davender.
AI:  Nice to meet you, Davender!
You: What is my name?
AI:  I'm sorry, I don't know your name.
```

Memory means storing the right information and putting it back into the prompt at the right time. These notebooks show the main ways to do that.

## Short-term vs long-term memory

| | Short-term memory (STM) | Long-term memory (LTM) |
|---|---|---|
| **Scope** | One conversation (`thread_id`) | One user, across all conversations (`user_id`) |
| **What's stored** | The message history | Extracted facts ("Name: Davender", "Prefers Python") |
| **LangGraph feature** | **Checkpointer** (`InMemorySaver`, `PostgresSaver`) | **Store** (`InMemoryStore`, `PostgresStore`) |
| **Main problem** | History grows until it overflows the context window | Deciding *what* to remember and avoiding duplicates |
| **Techniques here** | Trimming, deletion, summarization | Namespaces, semantic search, LLM-driven extraction and deduplication |

---

## Notebooks

### Short-term memory

| # | Notebook | What it shows |
|---|---|---|
| 1 | [`stm_in_memory_saver.ipynb`](stm_in_memory_saver.ipynb) | A graph **without** memory forgets your name. Add an `InMemorySaver` checkpointer and the same graph remembers it within a thread, while a different `thread_id` starts fresh. Inspect saved state with `graph.get_state()`. |
| 2 | [`stm_with_persistence.ipynb`](stm_with_persistence.ipynb) | Swap `InMemorySaver` for **`PostgresSaver`** so conversations survive a kernel restart. The last cell reads a thread back from Postgres after a restart. |
| 3 | [`stm_trimming.ipynb`](stm_trimming.ipynb) | Keep the prompt under a token budget with `trim_messages(strategy="last")`. The full history stays saved, but only the most recent messages are sent to the model (so old facts like your name can drop out). |
| 4 | [`stm_deletion.ipynb`](stm_deletion.ipynb) | Permanently remove old messages from the saved state with `RemoveMessage`. A `cleanup` node deletes the earliest 6 messages once there are more than 10. |
| 5 | [`stm_summarization.ipynb`](stm_summarization.ipynb) | Instead of losing old messages, **summarize** them. A custom `ChatState` adds a `summary` field; once there are more than 6 messages a `summarize` node extends the summary and deletes all but the last 2 messages. The summary is passed to the model as a system message. |

### Long-term memory

| # | Notebook | What it shows |
|---|---|---|
| 6 | [`ltm_basics.ipynb`](ltm_basics.ipynb) | The LangGraph **Store** API: `put`, `get`, `search`, and namespaces such as `("user", "u1")`. Then **semantic search** over memories using embeddings (e.g. "what is the user currently learning?" finds "User is learning machine learning"). |
| 7 | [`ltm_implementation.ipynb`](ltm_implementation.ipynb) | A memory-aware chatbot, built in four steps:<br>1. **Reading** pre-seeded memories to personalize answers<br>2. **Writing** new memories, with an LLM using structured output (`MemoryDecision`) to decide what's worth storing<br>3. **Deduplicating**: the LLM sees existing memories and marks each candidate `is_new`<br>4. **Merged workflow**: `START → remember → chat → END` |
| 8 | [`ltm_postgres.ipynb`](ltm_postgres.ipynb) | The merged workflow on **`PostgresStore`**, so user memories persist across restarts. Restart the kernel and run the last cell to see them still there. |

---

## Project structure

```
Memory_in_llms/
├── README.md
├── requirements.txt          # Python dependencies
├── docker-compose.yml        # PostgreSQL 16 for the persistent examples
├── .env                      # Your API key (not committed)
├── .gitignore
│
├── stm_in_memory_saver.ipynb
├── stm_with_persistence.ipynb
├── stm_trimming.ipynb
├── stm_deletion.ipynb
├── stm_summarization.ipynb
│
├── ltm_basics.ipynb
├── ltm_implementation.ipynb
└── ltm_postgres.ipynb
```

---

## Setup

### Prerequisites

- **Python 3.10+**
- **An NVIDIA API key**: create one free at [build.nvidia.com](https://build.nvidia.com)
- **Docker Desktop**: only needed for `stm_with_persistence` and `ltm_postgres`. You don't need to install PostgreSQL yourself.
- **Jupyter** or **VS Code** with the Jupyter extension

### 1. Clone the repository

```bash
git clone https://github.com/Davender-1565/Memory_in_LLMs.git
cd Memory_in_LLMs
```

### 2. Create and activate a virtual environment

```bash
python -m venv memory_env
```

```powershell
# Windows (PowerShell)
.\memory_env\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source memory_env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

| Package | Used for |
|---|---|
| `langgraph`, `langchain` | Graphs, state, checkpointers, stores, message utilities |
| `langchain-nvidia-ai-endpoints` | `ChatNVIDIA` (chat) and `NVIDIAEmbeddings` |
| `langchain-huggingface`, `sentence-transformers` | Local fallback embedding model in `ltm_basics` |
| `langgraph-checkpoint-postgres` | `PostgresSaver` and `PostgresStore` |
| `psycopg[binary,pool]` | PostgreSQL driver. **`[binary]` is required on Windows.** |
| `dotenv` | Loads `.env` |
| `ipykernel` | Runs the notebooks with this environment |

> In zsh (macOS), quote the brackets: `pip install "psycopg[binary,pool]"`.

### 4. Add your API key

Create a file named `.env` in the project folder:

```env
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxx
```

`.env` is in `.gitignore`. Never commit it.

### 5. Start PostgreSQL (persistent notebooks only)

```bash
docker compose up -d
```

This starts PostgreSQL 16 in a container, using the settings in [`docker-compose.yml`](docker-compose.yml):

| Setting | Value |
|---|---|
| Host port | `5442` (forwarded to `5432` inside the container) |
| User / password | `postgres` / `postgres` |
| Database | `postgres` |

The notebooks connect with:

```python
DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"
```

Useful commands:

```bash
docker ps                 # check it's running
docker compose down       # stop it (data is kept)
docker compose down -v    # stop it and delete all stored data
```

### 6. Select the kernel

Open a notebook and choose the `memory_env` interpreter as the kernel.

---

## Running the notebooks

- Run cells **top to bottom**. Later cells depend on earlier ones.
- `checkpointer.setup()` / `store.setup()` create the database tables. They only need to run once per database, but running them again is harmless.
- After installing new packages, **restart the kernel**.

### Changing the model

The notebooks use `nvidia/nemotron-3.5-lightning-30b-a3b`:

```python
model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0,
    api_key=os.getenv("NVIDIA_API_KEY"),
)
```

NVIDIA regularly retires models and sometimes marks them temporarily unavailable. To see which models your key can use:

```python
from langchain_nvidia_ai_endpoints import ChatNVIDIA
[m.id for m in ChatNVIDIA.get_available_models()]
```

Not every listed model actually responds, so test one with a quick `model.invoke("hi")`.

The graphs themselves work with any LangChain chat model. To use another provider, replace `ChatNVIDIA(...)` with, for example, `ChatOpenAI(...)` or `ChatAnthropic(...)`.

### Embeddings (`ltm_basics`)

Semantic search tries `NVIDIAEmbeddings` (`nvidia/nemotron-3.5-embed-1b`) first. If that fails, it **falls back to a free local model** (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions). The vector size (`dims`) is measured at runtime, so the store is always configured to match whichever model loaded.

---

## Key concepts

### Checkpointer = per-thread conversation state

```python
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "thread-1"}}
graph.invoke({"messages": [...]}, config)   # history for thread-1 is saved and reloaded
```

### Store = per-user long-term facts

```python
store.put(("user", "u1", "details"), "some-id", {"data": "Prefers concise answers"})
store.search(("user", "u1", "details"))                         # list memories
store.search(ns, query="what is the user learning", limit=1)    # semantic search (needs an index)
```

Nodes receive the store and config as arguments:

```python
def chat_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ...
graph = builder.compile(store=store)
```

### Reducers: why `messages` is added to but other fields are overwritten

`MessagesState.messages` uses the `add_messages` reducer, so new messages are **added** to the history (and `RemoveMessage` deletes them). A plain field such as `summary: str` has no reducer, so any value you pass **overwrites** the saved one. That's why `stm_summarization` does **not** pass `"summary"` on each turn and reads it with `state.get("summary", "")`.

### Choosing an STM strategy

| Strategy | Saved history | What the model sees | Trade-off |
|---|---|---|---|
| Trimming | Unchanged | Last N tokens | Simple; old facts are invisible to the model |
| Deletion | Shrinks | Remaining messages | Saves storage; old facts are gone for good |
| Summarization | Shrinks + summary | Summary + recent messages | Keeps the gist; costs an extra LLM call |

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `DEGRADED function cannot be invoked` (400) | The NVIDIA model is temporarily down | Switch to another model or retry later |
| `[410] Gone` / `reached its end of life` | The NVIDIA model has been retired | Switch to a current model (see [Changing the model](#changing-the-model)) |
| `ImportError: no pq wrapper available` | `psycopg` installed without its binary | `pip install "psycopg[binary,pool]"`, then restart the kernel |
| `connection refused` on `localhost:5442` | Postgres container isn't running | `docker compose up -d` and check `docker ps` |
| `yaml: mapping values are not allowed` | YAML typo in `docker-compose.yml` | Use `image: postgres:16` (no space) and `- "5442:5432"` under `ports` |
| `zsh: no matches found: psycopg[binary,pool]` | zsh treats `[...]` as a pattern | Quote it: `"psycopg[binary,pool]"` |
| `KeyError: 'summary'` | Reading a field that hasn't been set yet | Use `state.get("summary", "")` |
| Changes to a notebook don't appear in VS Code | The editor is showing an unsaved copy | **File: Revert File** or close and reopen the tab |

---

## References

- [LangGraph: Memory overview](https://langchain-ai.github.io/langgraph/concepts/memory/)
- [LangGraph: Persistence (checkpointers and stores)](https://langchain-ai.github.io/langgraph/concepts/persistence/)
- [LangChain NVIDIA AI Endpoints](https://python.langchain.com/docs/integrations/chat/nvidia_ai_endpoints/)
- [NVIDIA API Catalog](https://build.nvidia.com)
