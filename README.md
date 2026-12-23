# Study agent

[LangGraph](https://langchain-ai.github.io/langgraph/) agent that turns a textbook chapter into a summary, quizzes you on it, and works out which topics you're weak on. Each new quiz targets those topics.

![Strengths by topic](docs/strengths.png)

*Screenshot made with the scripted test model, not real model output.*

## What it does

- **Summarises** a PDF or pasted chapter by topic. Long chapters are split up and read in parallel.
- **Quizzes** you with multiple-choice and written questions. A review step checks every question against the chapter and sends bad ones back to be rewritten.
- **Tracks** strong and weak topics, with recent answers counting more.
- **Reteaches** a weak topic using the answers you got wrong.

## How it works

There are two graphs. The first reads a chapter:

```mermaid
graph LR
  A([start]) --> split
  split -->|long: one reader per part| read_part --> outline
  split -->|short| outline
  outline --> Z([end])
```

The second runs a quiz:

```mermaid
graph LR
  A([start]) --> plan --> write --> review
  review -->|rejected| write
  review -->|passed| ask
  ask -->|answer| grade
  ask -->|stop| finish
  grade -->|more questions| ask
  grade -->|last one| finish --> Z([end])
```

| LangGraph feature | Where | Why |
|---|---|---|
| `Send` fan-out and a reducer | `ingest.py` | Reads the parts of a long chapter in parallel, then merges the notes |
| Conditional loop | `quiz.py`, `review` → `write` | Rewrites rejected questions, for up to 3 rounds |
| `interrupt` and `Command(resume=...)` | `quiz.py`, `ask` | Pauses the graph until the student answers |
| SQLite checkpointer | `api.py` | A quiz survives a page reload or a server restart |

### Design choices

- **The model only does what needs a model.** Topic planning, multiple-choice marking and strength scores are plain Python, so they are free, instant and testable.
- **The browser never gets the correct answer early.** It is sent only after the question is graded.
- **A replayed step can't count twice.** Answers are keyed on quiz and question number.
- **Replies are typed.** Each model call must match a Pydantic schema, and the code still checks counts and options.

## Run it

You need Python 3.11 or later and a [Claude API key](https://platform.claude.com). API use is billed to your account.

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then add your key to .env
python -m study_agent
```

Open http://127.0.0.1:8000 and choose **Use a sample chapter** to try it.

## Test it

The tests use a scripted model, so they need no API key.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Layout

```
study_agent/
  ingest.py    graph 1: chapter to summary
  quiz.py      graph 2: the adaptive quiz
  mastery.py   strength scores and topic planning
  coach.py     re-explains a weak topic
  llm.py       the only file that calls the model
  schemas.py   shapes the model must reply in
  store.py     SQLite storage
  api.py       FastAPI routes
  static/      the web page
tests/
```

## Limits

- It has no login and listens only on your own machine. Add authentication before you deploy it.
- Scanned PDFs don't work, because they contain no text.
- Chapters are capped at 120,000 characters.
