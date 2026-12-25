# Study agent

A [LangGraph](https://langchain-ai.github.io/langgraph/) agent that teaches you a whole book. It takes you through one topic at a time, asks multiple-choice questions as you go, grades you at the end of each chapter, and moves on once you score at least 80% on every topic. You can skip ahead whenever you want.

![Chapter quiz result](docs/strengths.png)

*Screenshot made with the scripted test model, not real model output.*

## How a chapter goes

1. **Learn:** a summary of the chapter, then the key points and terms of the first topic.
2. **Practise:** three questions on that topic. Then the next topic, and so on.
3. **Chapter quiz:** three questions on every topic, with a grade.
4. **Second look:** if any topic is under 80%, the agent re-explains your lowest one using the answers you got wrong, then asks five new questions. It repeats until every topic is at 80%.
5. **Next chapter.**

You can look back at any question you have answered, with your answer, the correct one and the explanation.

You can also jump to any chapter at any time, whatever your scores. Each chapter keeps its own learning level, which is the average of its topic scores, and going back picks up where you left off.

Upload a PDF, .txt or .md file. The agent reads the opening pages to find the contents list, takes the chapter names from it, and works out where each chapter starts. It leaves out the preface, introduction, about the author, index and so on. You can change its choices before you start.

## How it works

The course graph runs the whole book:

```mermaid
graph TD
  A([start]) --> open_chapter --> teach
  teach -->|3 questions| quiz[[quiz]]
  start_final -->|3 per topic| quiz
  reteach -->|5 questions| quiz
  quiz --> mark --> report
  report -->|more topics| teach
  report -->|topics done| start_final
  open_chapter -.->|coming back to it| start_final & explain
  report -->|a topic is under 80%| explain --> reteach
  report -->|all at 80%| close_chapter
  close_chapter -->|next chapter| open_chapter
  close_chapter -->|last one| Z([end])
```

`quiz` is a subgraph, used for practice, chapter quizzes and second looks:

```mermaid
graph LR
  A([start]) --> begin --> write --> review
  review -->|rejected| write
  review -->|passed| ask --> grade
  grade -->|more questions| ask
  grade -->|done| Z([end])
```

When you upload a book, this graph finds its chapters:

```mermaid
graph LR
  A([start]) --> read_contents
  A -->|short text| detect
  read_contents -->|list goes on| read_contents
  read_contents -->|found| locate --> Z([end])
  read_contents -->|no contents page| detect
  locate -->|too few found| detect
  detect --> name_sections --> Z
```

A last graph, in `ingest.py`, summarises each chapter when you reach it. Long chapters are split up and read in parallel.

| LangGraph feature | Where | Why |
|---|---|---|
| Subgraph | `course.py` uses `quiz.py` | One quiz engine for three kinds of quiz |
| `interrupt` and `Command(resume=...)` | `teach`, `ask`, `report`, `reteach` | Pauses until the student is ready or answers |
| Conditional loops | `report` → `explain`, `review` → `write`, `read_contents` | Repeats a topic until 80%; rewrites rejected questions; reads on through a long contents list |
| `Send` fan-out and a reducer | `ingest.py` | Reads the parts of a long chapter in parallel |
| `update_state(..., as_node=...)` | `jump` in `course.py` | Moves to another chapter, even in the middle of a question |
| SQLite checkpointer | `api.py` | You can close the app and carry on days later |

### Design choices

- **The model only does what needs a model.** Locating chapters, marking answers, scoring and the 80% rule are plain Python, so they are free, instant and testable.
- **The model reads the contents page, and code finds the chapters.** Printed page numbers rarely match PDF pages, so every title found in the book votes on the difference. A chapter whose title is only a picture is still found.
- **Resumes name their interrupt.** After a failed step, a bare `Command(resume=value)` can also be taken as the answer to the next question. Passing `{interrupt_id: value}` prevents that.
- **The browser never gets the correct answer early.** It is sent only after grading.
- **Chapters are summarised one at a time**, so you don't pay for chapters you never reach.

## Run it

You need Python 3.11 or later and an API key for [OpenAI](https://platform.openai.com) or [Claude](https://platform.claude.com). API use is billed to your account. If you set both keys, it uses OpenAI.

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then add your key to .env
python -m study_agent
```

Open http://127.0.0.1:8000 and choose **Try a short sample book**.

## Test it

The tests use a scripted model, so they need no API key.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Layout

```
study_agent/
  books.py     reads a file and cuts it into chapters
  contents.py  graph: finds the chapters from the contents page
  course.py    graph: the whole book, chapter by chapter
  quiz.py      graph: one quiz
  ingest.py    graph: chapter to summary
  mastery.py   scores, grades and the 80% rule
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
- A chapter over 120,000 characters is split into parts.
- Figures and images are ignored; only the text is read.
