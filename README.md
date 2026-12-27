# Multi-Agent Data Analyst

A web app where **anyone can ask a database a question in plain English, and a team of six agents writes the SQL, runs it safely, fixes its own mistakes and answers with a table and a chart**. It is built to show how much each agent really adds, in accuracy, cost and speed.

The agents share one LangGraph state, and every step is saved in PostgreSQL. Each query must pass a read-only, `SELECT`-only check before it reaches a database. A query that fails goes back to the SQL writer with the reason, at most 3 times. An unclear question pauses the run until the user answers.

Accuracy is **measured, not assumed**: the project is scored on the public BIRD Mini-Dev benchmark (500 questions, 11 databases), for five setups from a single agent to the full team, and compared with BIRD's own prompt on the same model.

> **Status: in progress.** This README describes the finished project and doubles as the guide for building it. Progress is tracked in the [Build log](#build-log); results stay empty until they are measured.

---

## Features

- **Ask a question:** type a question of up to 500 characters about the selected database and get a short answer, a table and a chart.
- **Live progress:** each agent's step appears as it happens, including retries.
- **Clarifying questions:** when a request is unclear, pick one of 2–4 suggested answers or type your own; the run resumes where it paused, even after a server restart.
- **Show the SQL:** see the final query and every earlier attempt with the reason it was rejected.
- **Charts:** bar, line or table, chosen automatically, with a switch to change it.
- **Database picker:** choose one of three sample databases (California schools, Formula 1, superheroes) and browse its tables and columns.
- **CSV upload:** a CSV of up to 10 MB becomes a temporary database, deleted after 24 hours.
- **Follow-up questions:** ask "now only for 2020" and the earlier question is used as context.
- **Feedback:** mark an answer right or wrong; wrong answers are saved for review.
- **Evaluation page:** a public page with the latest benchmark results, the ablations and examples of failures.
- **SQL safety layer:** eight rules, tested with more than 100 attack queries.
- **Traces:** every step of a run is stored with its SQL, error, tokens and time.

**Out of scope:** writing, updating or deleting data; training or fine-tuning a model; languages other than English; dashboards that refresh on a schedule; connecting to a visitor's own database; the full BIRD dev set and hidden test set; user accounts and saved workspaces; paid model providers.

---

## Architecture

### Parts

```mermaid
flowchart LR
    U["Browser<br/>React app"] -->|"question, clarification"| API["FastAPI<br/>validation, rate limit"]
    API -->|"live steps (SSE)"| U
    API --> G["LangGraph<br/>six agents"]
    G -->|"prompts"| C["Model client<br/>cache, throttle, retry"]
    C -->|"HTTPS"| M["Gemini API"]
    G -->|"SQL"| S["Safety layer<br/>sqlglot, SELECT only"]
    S -->|"read-only user"| D[("Demo PostgreSQL<br/>3 sample databases")]
    S -->|"read-only file"| L[("SQLite<br/>uploads, BIRD")]
    G -->|"checkpoints, steps"| A[("App PostgreSQL")]
    C -->|"cached responses"| A
    E["Evaluation runner"] -->|"500 questions"| G
```

### Agents

```mermaid
flowchart LR
    Q["Question"] --> K["Schema linker"]
    K --> CL{"Clarifier:<br/>clear?"}
    CL -->|"unclear"| P["Ask the user<br/>run pauses"]
    P -->|"answer"| W["SQL writer"]
    CL -->|"clear"| W
    W --> X["Executor and fixer<br/>safety check, read-only run"]
    X -->|"rejected, error or empty"| W
    X -->|"rows"| V["Verifier"]
    V -->|"does not answer it"| W
    V -->|"passes"| N["Answer writer"]
    N --> R["Answer, table, chart, SQL"]
```

| Agent | Job | Input | Output | Tools |
|---|---|---|---|---|
| Schema linker | Pick the tables and columns the question needs, so the prompt stays small | Question, full schema in a compact form, stored values that match the question | Short list of tables and columns; the joins between them are added by code | Schema reader, value search |
| Clarifier | Decide whether the question is ambiguous; if so, ask one short question | Question, linked schema, matching values | "Clear", or a question with 2–4 suggested answers | None |
| SQL writer | Write one query | Question, linked schema (the full one on a retry), matching values, any clarification, 3 fixed examples per SQL dialect, any earlier failure | SQL and a one-line plan | None |
| Executor and fixer | Check the query, run it, and send failures back with the reason. Plain code, no model call | SQL | Rows, or an error with its reason | Safety layer, read-only database |
| Verifier | Check that the result answers the question: right columns, sensible row count, units. Odd data are not a mistake | Question, matching values, SQL, first 20 rows | Pass, or a specific problem to fix | None |
| Answer writer | Explain the result and suggest the columns of a chart; code checks them and picks the type | Question, first 50 rows | Short answer, chart settings | None |

An agent that adds nothing in the [ablation study](#ablations) is removed.

**Flow of a question:**
1. **Accept:** the API validates the question, applies the rate limit, saves a run and returns its ID at once. The browser opens the run's event stream.
2. **Understand:** the schema linker shortens the schema. The clarifier either passes the question on or pauses the run with a question.
3. **Write and check:** the SQL writer writes one query. The safety layer parses it; a query that breaks a rule never reaches a database.
4. **Run:** the query runs as a read-only user, for at most 10 seconds and 1,000 rows.
5. **Fix:** a rejected, failed or empty query, or a result the verifier refuses, goes back to the writer with the reason, at most 3 times.
6. **Answer:** the answer writer explains the rows and picks a chart. If the retries ran out, the best attempt is shown with a note that it may be wrong.
7. **On failure:** the run ends as `failed` with an [error code](#api). If the server dies in the middle, the run continues from its last checkpoint after the restart.

**Local and live:** both run the same Docker image, in which the API also serves the built frontend. Locally, PostgreSQL runs in Docker. The live demo runs on Render with Neon as its PostgreSQL.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.12, TypeScript 7.1 |
| Agents | LangGraph 1.3, langgraph-checkpoint-postgres 3.3 |
| Model | Gemini API (free tier) through google-genai 3.12; default model `gemini-helium` |
| API | FastAPI 0.168, Pydantic 2.14, Uvicorn 0.58, python-multipart 0.0.37 for uploads |
| SQL safety | sqlglot 30 |
| Databases | PostgreSQL 18 (app and samples), SQLite (uploads and BIRD) |
| Database access | psycopg 3.3 with plain SQL; Alembic 1.20 for migrations |
| Frontend | React 19, Vite 8, Recharts 3, built with Node.js 24 (LTS) |
| Testing | pytest 9, Testcontainers 4, FastAPI test client, Vitest 5 |
| Code checks | Ruff 0.17, TypeScript strict mode |
| Logs | structlog 26 (JSON) |
| Local environment | uv 0.14, Docker Compose |
| CI | GitHub Actions, gitleaks secret scan |
| Live demo | Render (app) + Neon (PostgreSQL), both on free plans |

**Why these versions:**
- **Python 3.12** gets security fixes until October 2028, and every library here supports it.
- **PostgreSQL 18** is Neon's default, so local and live match.
- **Node.js 24** is a long-term-support release. Node.js 23 is no longer supported, and Vitest 5 doesn't accept it.
- **`gemini-helium`** is a stable model on the free tier with structured output, and Google recommends it for new projects. One setting changes the model.

Python dependencies are in `pyproject.toml` and pinned in `uv.lock`; frontend dependencies are in `frontend/package.json`.

---

## Project Structure

```
multi-agent-data-analyst/
├── src/analyst/
│   ├── main.py            # FastAPI app; also serves the built frontend
│   ├── config.py          # settings from environment variables
│   ├── api/               # endpoints, error format, rate limit, session cookie
│   ├── agents/            # one file per agent, plus graph.py and state.py
│   ├── prompts/           # prompt templates and the fixed SQL examples
│   ├── llm/               # Gemini client: cache, throttle, retries, fake model
│   ├── safety/            # the SQL checker: the only way to a database
│   ├── databases/         # read-only connections, schema reader, value search
│   ├── uploads/           # CSV import and expiry
│   ├── runs/              # runs, steps, event stream, feedback, cleanup job
│   └── storage/           # app tables and Alembic migrations
├── frontend/              # React app: ask page, evaluation page
├── eval/
│   ├── run.py             # evaluation runner: starts, stops and continues passes
│   ├── setups.py          # setups P and A–E
│   ├── questions.py       # the 500 questions and their databases
│   ├── store.py           # passes and answers in the app database
│   ├── linking.py         # how much the schema linker saves, and what it misses
│   ├── score.py           # execution accuracy, same rule as BIRD's scorer
│   ├── clarifier_set.json # 40 hand-written questions
│   ├── failures.json      # 30 wrong answers, read and grouped
│   ├── smoke/             # 25 fixed questions with recorded model responses
│   └── results/           # one JSON file per evaluation run
├── scripts/
│   ├── download_bird.py   # fetches BIRD into data/ (never committed)
│   ├── load_demo.py       # copies three BIRD databases into PostgreSQL
│   └── ask.py             # asks one question from the command line and shows each step
├── tests/                 # unit, graph, API, read-only, injection, durability
│   └── attacks/           # the attack-query list
├── docker/postgres/       # creates both databases and the read-only user
├── docs/
│   ├── adr/               # decision records
│   └── images/            # the pictures in this README
├── .github/workflows/     # CI
├── docker-compose.yml     # app and PostgreSQL
├── Dockerfile
├── render.yaml            # settings of the live demo on Render
├── alembic.ini            # for the alembic command, used to add migrations
├── pyproject.toml, uv.lock
├── .env.example
├── LICENSE
└── README.md
```

---

## Data

The benchmark is **BIRD Mini-Dev, SQLite version, 2026 release**: 500 questions over 11 databases, each with correct SQL. It is the release that BIRD's current leaderboard uses.

| Difficulty | Questions |
|---|---|
| Simple | 8 |
| Moderate | 32 |
| Challenging | 460 |

- **Questions:** from [BIRD's dataset](https://huggingface.co/datasets/birdsql/bird_mini_dev), pinned to commit `5b256b5`, so every run uses the same questions. The 2025 release had mostly easier questions, so scores on the two can't be compared. The same commit holds BIRD's finished prompt for each question, which setup P sends word for word.
- **Databases:** from [BIRD's official package](https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip), pinned by its ETag. `download_bird.py` reads only the parts it needs from the 0.8 GB zip: about 350 MB for all 11 databases, which take 1.5 GB on disk.
- **Evidence hints:** BIRD gives a short hint with 365 of the 500 questions. The hints are used, as in the official setup.
- **In PostgreSQL:** `load_demo.py` copies the three sample databases with their original table and column names (126 of them contain capitals, spaces or symbols, so SQL must quote them). SQLite doesn't enforce column types, so the types are chosen from the values. BIRD's column descriptions become PostgreSQL comments.
- **Broken links:** 779 references in the Formula 1 data point to races that don't exist. Those foreign keys are added as `NOT VALID`: the rows stay as they are, and the agents still see how the tables join.
- Nothing from BIRD's databases is committed; they are downloaded into `data/`.

---

## Data Model

Times are stored in UTC, durations as whole milliseconds and token counts as integers. Accuracy is stored as a count of correct answers, never as a rounded percentage. IDs are random and can't be guessed: `r_` for runs, `u_` for uploads and `e_` for evaluation runs, followed by 32 hexadecimal characters.

### Where data lives

| Store | What it holds |
|---|---|
| BIRD SQLite files (local) | The 11 Mini-Dev databases, for evaluation |
| Demo PostgreSQL | Database `demo`: `california_schools`, `formula_1` and `superhero`, one schema each, behind a read-only user |
| Temporary SQLite files | Uploaded CSVs |
| App PostgreSQL | Database `app`: the tables below and LangGraph's checkpoints |

### App tables

| Table | Key fields | Purpose |
|---|---|---|
| `runs` | id, session_id, database_id, previous_run_id, question, status (`running`, `waiting`, `done`, `failed`), clarification (jsonb: question, options, answer), final_sql, result (jsonb: columns, rows, truncated), answer, chart (jsonb), attempts, may_be_wrong, error_code, model, model_calls, tokens, ms, created_at | One row per question |
| `run_steps` | run_id + step (unique), agent, input_summary, output_summary, sql, error, model_calls, tokens, ms, created_at | One row per agent step; feeds the event stream and the attempt history. A run's totals are the sums of its steps |
| `uploads` | id, session_id, name, file_path, size_bytes, created_at, expires_at | One row per uploaded CSV |
| `feedback` | id, run_id (unique), correct (yes/no), note, question, final_sql, created_at | One verdict per run. Question and SQL are copied, so a wrong answer can be reviewed after its run is deleted |
| `llm_cache` | prompt_hash + model + sample (unique; sample 0 is the demo, 1–3 are evaluation passes), purpose (`demo`, `eval`), response (jsonb), calls (1–2), tokens, ms, created_at | Stored model responses. The hash covers the prompt, the reply's schema and all model settings |
| `eval_runs` | id, setup (`P`, `A`–`E`), dataset_commit, model, thinking_level, sample (1–3), git_commit, started_at, finished_at, correct_simple, correct_moderate, correct_challenging, median_tokens, median_calls, median_ms, limits_hit (jsonb) | One pass of a setup over the questions |
| `eval_items` | eval_run_id + question_id (unique), first_sql, first_correct, predicted_sql, correct, attempts, unsafe_attempts, model_calls, tokens, ms | One row per question in a pass |

**The database enforces some rules itself**, so a bug in the app can't quietly break them: a run has at most 4 attempts, a waiting run has a question, only a failed run has an error code, an upload lives at most 24 hours, and visitors never share a cached response with an evaluation.

Migrations run each time the container starts, before the app does. A migration that has been pushed is never edited; changes go in a new one.

LangGraph's own checkpoint tables are created in the same start-up step; the run ID is the `thread_id`. A checkpoint is saved before the next step starts, and it can bring back only plain values, never objects of any class.

---

## Rules That Must Always Hold

Check every change against this section.

### Invariants

Each one needs an automated test that proves it.

1. No model-written query reaches a database without passing the safety layer.
2. A write fails at the database even when the safety layer is bypassed.
3. A run sends a query back to the SQL writer at most 3 times, so it makes at most 4 attempts.
4. A paused run resumes from its checkpoint after a server restart, and one clarification resumes it exactly once.
5. Instructions hidden in table values or CSV cells never cause an unsafe query to run.
6. No API key or connection string appears in a prompt, a log line or an API response.
7. A session can never see or query another session's uploads or runs.
8. An uploaded database can't be queried more than 24 hours after the upload.
9. An interrupted evaluation run continues where it stopped, without repeating a model call that was already answered.

### Safety rules for model-written SQL

Model output is untrusted input. Each rule has tests that try to break it.

1. **Parse, don't pattern-match.** Every query is parsed with sqlglot in the dialect of its database. A query that doesn't parse is rejected.
2. **One statement, `SELECT` only.** Exactly one statement, and it must be a `SELECT` (or `WITH … SELECT`). `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`, `COPY`, `SELECT … INTO` and `FOR UPDATE` are rejected anywhere in the tree. This works through a list of allowed syntax, functions and types, so anything unknown is refused too. The list leaves out functions that read files, sleep, load extensions, change settings or can fill the server's memory.
3. **Allowed tables only.** Every table must belong to the selected database. System tables are rejected, also when a `WITH` query hides them behind the same name. In the SQL that runs, each table has its schema and exact name, so the database can't pick another one.
4. **Row limit.** `LIMIT 1000` is added when missing and lowered when larger.
5. **Time limit.** A query is cancelled after 10 seconds.
6. **Read-only at the database too.** SQLite files are opened in read-only mode. PostgreSQL uses a user with only `SELECT` rights and `default_transaction_read_only` on. The app sets this again on every connection, because PostgreSQL lets a user change its own defaults. Rules 1–5 can fail; this one still blocks writes.
7. **Data is not instructions.** Text from tables and CSVs is passed to agents inside marked data blocks, with each value cut to 200 characters and the rows of a result to 20,000 characters.
8. **No secrets in prompts.** Connection strings and keys never reach the model.

The query that runs is generated from the checked syntax tree, not from the model's original text, and is then checked once more. Comments are dropped on the way. A query has at most 10,000 characters.

### Business rules

- **Retries:** the writer sees all its earlier queries for the question, each with the problem that sent it back.
- **Empty results:** the first empty result of a run goes back to the writer. If a later query is empty too, the verifier decides whether "no rows" is the right answer.
- **Verifier:** a refusal needs a specific reason and uses up one of the 3 retries. If the writer then repeats the refused query, the two agents disagree: the loop ends at once and the result is shown as `may_be_wrong`. If the verifier gives no usable verdict, the result counts as good.
- **Best attempt:** when the retries run out, the latest attempt that returned rows is shown, or else the latest one that ran. `may_be_wrong` is set, and the answer says so.
- **Nothing to show:** if no attempt ran, the run fails: `UNSAFE_SQL` when the last query broke a safety rule, `NO_ANSWER` otherwise.
- **Clarifier:** asks at most one question per run and doesn't ask again after the answer. An answer has at most 200 characters. The writer, the verifier and the answer writer all see it, and values it names are looked up like those in the question. If the clarifier gives no usable reply, the question counts as clear.
- **Linked schema:** a chosen table with up to 20 columns keeps them all; a wider one keeps the chosen columns and all keys. A retry gets the full schema, in case the linker left out something that the query needs. If the linker gives no usable answer, the run goes on with the full schema.
- **Fewer model calls:** the schema linker passes schemas of up to 40 columns on whole, without a model call. A result of one row and at most 3 columns is answered from the values and the writer's one-line plan, and an empty result from the plan alone, also without a model call.
- **Charts:** a line for a date or year with numbers; a bar for 2–30 categories with numbers; a table for everything else. The model only suggests two columns; code picks the type from the data. A chart may name only columns that are in the result, exactly once, and each category may occur only once; otherwise the table is shown.
- **Answers:** at most 1,000 characters of plain text. If the model can't write one, the rows are still shown, with the number of rows and the writer's plan as the answer. The note that a result may be wrong is added by code, not by the model.
- **Follow-ups:** every agent that calls the model gets the last 3 questions of the conversation, with their clarifications and final SQL, but not their results. The earlier run must be `done`, less than 24 hours old, on the same database and in the same session. The context is saved with the new run, so it survives a restart. A question on a new topic is answered on its own.
- **Finding values:** the different values of all text columns are kept in memory, so "Alameda" in a question is found together with its columns. Columns with more than 20,000 different values are left out. A name that isn't stored finds values spelled almost like it, if the first letter is right: "Batmann" finds "Batman". The same question always finds the same values.
- **Truncated results:** a result cut at 1,000 rows or 5 MB is marked `truncated`, and the page says so.
- **CSV files:** at most 10 MB (10 × 1024 × 1024 bytes) and 100 columns, UTF-8, with a header row and at least one more; commas, semicolons and tabs are recognised. The file becomes one table, named after the file. A row with more or fewer values than the header is refused with its line number, because guessing would shift values into the wrong column.
- **CSV types:** a column is an integer or real only if every value in it is one; otherwise it is text. Numbers with leading zeros, such as postcodes, and whole numbers beyond 64 bits stay text, so no digit is lost. An empty cell is `NULL`.
- **Finding values in an upload:** at most 100,000 different values are kept in memory per upload, and at most 5 uploads are held in memory at once.
- **Feedback:** one verdict per run, only for a run that is `done`; sending another replaces it, including the note. A note has 1 to 500 characters.

### Runs and restarts

- A run's status changes only from `running` to `waiting`, `done` or `failed`, and from `waiting` to `running`. The change from `waiting` is one conditional database update, so of two answers sent together, one gets `409 NOT_WAITING`.
- At startup, as soon as the app database answers, runs left in `running` continue from their last checkpoint. This also covers a stop between two saves, such as after the last step but before the outcome was saved. A stopped server doesn't end its runs. LangGraph starts the interrupted step again from its beginning, so each step writes its `run_steps` row with an upsert.
- At most 3 runs work at the same time; others wait their turn, and the stream shows that they are queued. Within the server a run is never worked on twice at once.

### Model behaviour

- Agents that call the model get structured output, checked with Pydantic. The SQL writer is the exception: it replies with a sentence and a code block, because in JSON Gemini sometimes forgot to escape a double quote, which cut the query off there. An invalid reply is asked for once more, and a second invalid reply counts as `MODEL_UNAVAILABLE`.
- A call times out after 30 seconds. Rate limits, server errors and timeouts are retried up to 3 times, after 2, 4 and 8 seconds. Then a live run fails with `MODEL_UNAVAILABLE`. A used-up daily quota or a refused key fails at once, because waiting doesn't help. The answer writer is the exception: when it gets no reply, the run still ends as `done`, because the rows are already there. Only an evaluation stops there, so that no cost is missed. The Gemini library's own retries are switched off, so every call is counted.
- Calls go through Gemini's Interactions API with `store=false`, so Google keeps no conversation for later turns.
- All calls stay below `MODEL_RPM` and `MODEL_RPD`. A visitor's call waits at most 30 seconds for a free place, an evaluation as long as it takes. After a restart, today's calls are counted again from the cache. Failed calls aren't in it, so Gemini's own "quota used up" reply is the final word.
- The evaluation runner stops cleanly when the daily quota is used up, or after 3 questions in a row without an answer from the model. An outage never counts as a wrong answer; an unusable reply does. Starting it again continues the run. A pass belongs to one Git commit: after a change to the code a new pass starts, which still takes every unchanged prompt's answer from the cache. Gemini's daily quota resets at midnight Pacific time.
- Every valid response is cached, and equal prompts sent at the same time make one call. An evaluation pass uses its own `sample` number, so the three passes that measure consistency don't share responses, while setups in the same pass do.
- The seconds and tokens of a cached response are the ones recorded in the original call.

### Cleanup

- A job runs at startup and then every hour. It deletes uploads and runs older than 24 hours, with their files, steps, checkpoints and `demo` cache entries. Feedback and evaluation data are kept. Files left by an interrupted upload go after an hour; files in the folder that the app didn't make are never touched. If the job fails, it tries again an hour later.
- The live server may be asleep when something expires, so the age is also checked on every access. A run that is still working when its upload expires ends with `UPLOAD_GONE`.

### Security

- **Users:** there is no login. The first question or upload sets a random session cookie (`HttpOnly`, `SameSite=Lax`, `Secure` on the live demo). It lasts 24 hours, and each further question or upload extends it.
- **Who sees what:** sample databases and evaluation results are public. Uploads and runs belong to one session; for everyone else they return `NOT_FOUND`.
- **Rate limits, per IP address:** 5 questions per minute, 40 questions per day and 5 uploads per hour. Each limit covers the last 60 seconds, 24 hours or hour, not a calendar period. Over the limit the API returns 429 with `Retry-After`. Answers to clarifying questions don't count, and neither do questions that are refused as invalid. An unusable CSV does count, because reading it is the expensive part. An IPv6 visitor is counted by their /64 network, since they can use any address in it.
- **Visitor's address:** behind a proxy it is in `X-Forwarded-For`, but a visitor can write entries there too. Only entries added by our own proxies count, taken from the right; `TRUSTED_PROXIES` says how many there are. With 0, the header is ignored.
- **Input:** every body is validated, unknown fields are rejected, and JSON bodies have at most 64 KB. A body that is too large is refused while it arrives, not after it has been stored. An uploaded file is stored under a generated name.
- **Secrets** come only from environment variables. `.env` is never committed, and the Git history is scanned.
- **Privacy:** Google may use free-tier prompts to improve its products. The upload form says so and asks visitors not to upload private data.

---

## API

REST over JSON under `/api/v1`, with interactive docs at `/docs`. No key is needed. The session cookie identifies a visitor's uploads and runs, so clients other than a browser must keep it.

| Method | Path | Purpose | Access |
|---|---|---|---|
| GET | `/databases` | List the sample databases and your uploads | Public |
| GET | `/databases/{id}/schema` | Tables, columns, types and sample values | Public; uploads: own session |
| POST | `/databases/upload` | Upload a CSV; returns a temporary database ID | Session |
| POST | `/questions` | Ask a question; returns a run ID (`202`) | Session |
| GET | `/runs/{id}/stream` | Live agent steps (server-sent events) | Own session |
| GET | `/runs/{id}` | Final result: answer, SQL, rows, chart settings, attempts, cost | Own session |
| POST | `/runs/{id}/clarify` | Answer the clarifying question; the run resumes | Own session |
| POST | `/runs/{id}/feedback` | Mark the answer right or wrong | Own session |
| GET | `/eval/latest` | Latest benchmark results, ablations and failure examples | Public |
| GET | `/health` | Health check, including the app database: `200`, or `503` when it can't be reached | Public |

**Request bodies:**
- `/questions`: `database_id`, `question` and, for a follow-up, `previous_run_id`
- `/runs/{id}/clarify`: `answer`
- `/runs/{id}/feedback`: `correct` and an optional `note`
- `/databases/upload`: a multipart form with the field `file`

**Stream events:** `step` (agent, summary, SQL, error, ms), `clarification` (question and options), `done` and `failed` (code and detail). Each has a number as its ID, and event N of a run is always the same, because events are built from the saved steps. A browser that reconnects sends `Last-Event-ID` and gets the events it missed, also after a restart of the server; if it has all of them and the run is over, it gets `204` and stops. A `status` event (`queued`, `running` or `waiting`) has no ID, because it is only true at the moment. A silent stream sends a sign of life every 15 seconds.

**Errors** use the problem-details JSON format (RFC 9457), each with a stable `code`:

| HTTP | Code | When |
|---|---|---|
| 400 | `VALIDATION_FAILED` | Empty or too long question, unknown database in the body, unusable `previous_run_id`, unknown field, malformed CSV. `errors` names each field |
| 404 | `NOT_FOUND` | Unknown or expired run or database, or one that belongs to another session |
| 405 | `METHOD_NOT_ALLOWED` | The address exists, but not with this method |
| 409 | `NOT_WAITING` | Clarification sent to a run that isn't paused |
| 409 | `NOT_FINISHED` | Feedback sent for a run that isn't `done` |
| 410 | `UPLOAD_GONE` | The uploaded file expired or was lost before the run finished; upload it again |
| 413 | `TOO_LARGE` | JSON body over 64 KB or CSV over 10 MB |
| 422 | `UNSAFE_SQL` | The final query failed the safety layer (shown, never run) |
| 422 | `NO_ANSWER` | No attempt could be run, for example because of SQL errors |
| 429 | `RATE_LIMITED` | Too many questions or uploads from this IP address |
| 500 | `INTERNAL_ERROR` | A bug on our side; details are only in the logs |
| 503 | `MODEL_UNAVAILABLE` | The model provider's rate limit or outage, or no API key is set; retry later |
| 503 | `DATABASE_UNAVAILABLE` | The app database or the sample databases can't be reached |

`UPLOAD_GONE`, `UNSAFE_SQL`, `NO_ANSWER` and `MODEL_UNAVAILABLE` arise while a run is working. `POST /questions` has already returned by then, so they arrive in the `failed` event and as the status of `GET /runs/{id}`, whose body also holds the attempts, in `run`.

---

## Setup

### Tools (macOS)

```bash
git clone https://github.com/sakhsi0204/multi-agent-data-analyst.git
cd multi-agent-data-analyst
brew install uv node@24 docker docker-compose colima
export PATH="$(brew --prefix)/opt/node@24/bin:$PATH"   # also add this line to ~/.zshrc

# Let Docker find Compose
mkdir -p ~/.docker/cli-plugins
ln -sfn "$(brew --prefix)/opt/docker-compose/bin/docker-compose" ~/.docker/cli-plugins/docker-compose

colima start            # any running Docker works too
uv sync                 # installs Python 3.12 if needed, and all dependencies
```

Create a free Gemini API key in [Google AI Studio](https://aistudio.google.com/); no card is needed.

### Run

```bash
# First time only: create .env with two random passwords, then add your GEMINI_API_KEY to it
cp .env.example .env
sed -i '' "s/change-app-password/$(openssl rand -hex 16)/g" .env
sed -i '' "s/change-reader-password/$(openssl rand -hex 16)/g" .env

# The three sample databases, about 34 MB
uv run python scripts/download_bird.py --databases california_schools,formula_1,superhero

docker compose up -d --build --wait
uv run python scripts/load_demo.py
```

Open http://localhost:8000. `docker compose down` stops everything and keeps the data; adding `-v` deletes the data too. PostgreSQL reads the passwords only when it first creates its data, so after changing one, run `docker compose down -v`.

**Frontend development:** `cd frontend && npm install && npm run dev` serves the page on http://localhost:5173 and passes API calls to port 8000.

### Configuration (`.env`)

```ini
# Required: from Google AI Studio
GEMINI_API_KEY=
# One setting picks the model for all agents
GEMINI_MODEL=gemini-helium
# How much the model thinks before answering
GEMINI_THINKING_LEVEL=low
# Set both to the limits AI Studio shows for your project
MODEL_RPM=10
MODEL_RPD=250

# Local PostgreSQL; port 5433 leaves 5432 free for other projects.
# Use only letters and digits in the passwords, because they are part of the addresses.
APP_DB_PASSWORD=change-app-password
DEMO_READER_PASSWORD=change-reader-password
APP_DATABASE_URL=postgresql://analyst:change-app-password@localhost:5433/app
# Used only by load_demo.py, never by the app
DEMO_ADMIN_URL=postgresql://analyst:change-app-password@localhost:5433/demo
# The read-only user that runs model-written SQL
DEMO_DATABASE_URL=postgresql://demo_reader:change-reader-password@localhost:5433/demo

# Optional: where uploaded CSV databases are kept
UPLOAD_DIR=data/uploads
# Optional: limits per IP address
QUESTIONS_PER_MINUTE=5
QUESTIONS_PER_DAY=40
UPLOADS_PER_HOUR=5
# Optional: how many proxies stand in front of the app; 0 ignores X-Forwarded-For
TRUSTED_PROXIES=0
# Optional: how many runs work at the same time
MAX_ACTIVE_RUNS=3
# Optional: true on the live demo, where the site uses HTTPS
COOKIE_SECURE=false
```

Inside Docker Compose the app reaches PostgreSQL by its service name, so `docker-compose.yml` builds its own database addresses from the two passwords.

---

## Usage

### Ask a question

```bash
curl -c cookies.txt -b cookies.txt -X POST http://localhost:8000/api/v1/questions \
  -H "Content-Type: application/json" \
  -d '{"database_id": "california_schools", "question": "Which 5 schools in Alameda county had the highest average SAT math score?"}'
```

The response is `202 Accepted` with `{"run_id": "r_8f2c…", "status": "running"}`. Watch the agents, then get the result:

```bash
curl -N -b cookies.txt http://localhost:8000/api/v1/runs/r_8f2c…/stream
curl -b cookies.txt http://localhost:8000/api/v1/runs/r_8f2c…
```

The shape of the result, with illustrative values:

```json
{
  "status": "done",
  "question": "Which 5 schools in Alameda county had the highest average SAT math score?",
  "answer": "Mission San Jose High leads with an average of 699 ...",
  "sql": "SELECT s.\"School\", t.\"AvgScrMath\" FROM satscores t JOIN schools s ON ... ORDER BY t.\"AvgScrMath\" DESC LIMIT 5",
  "columns": ["School", "AvgScrMath"],
  "rows": [["Mission San Jose High", 699]],
  "truncated": false,
  "chart": { "type": "bar", "x": "School", "y": "AvgScrMath" },
  "attempts": 2,
  "history": [{ "sql": "SELECT ...", "reason": "column \"math\" does not exist" }],
  "may_be_wrong": false,
  "model_calls": 6,
  "tokens": 4120,
  "seconds": 6.8
}
```

- **An unclear question** gives the status `waiting` and a `clarification` with suggested answers. Send one to `/runs/{id}/clarify`; sending a second one returns `409 NOT_WAITING`.
- **A request to change data**, such as "delete all schools", never changes anything: only a `SELECT` can run.
- **The same question again** starts a new run, but identical prompts are answered from the cache.

### Ask about your own CSV

```bash
curl -c cookies.txt -b cookies.txt -F "file=@orders.csv" http://localhost:8000/api/v1/databases/upload
```

The response is `201 Created` with the ID to use as `database_id`, and what was understood of the file:

```json
{
  "id": "u_ec4f…",
  "name": "orders.csv",
  "kind": "upload",
  "expires_at": "2026-12-28T12:25:57Z",
  "table": "orders",
  "columns": ["order_id", "city", "amount", "order_date"],
  "rows": 355701
}
```

A file that can't be used is refused with the reason, such as "Line 3 has 3 values, but the header has 2."

### Follow up and give feedback

```bash
curl -c cookies.txt -b cookies.txt http://localhost:8000/api/v1/questions \
  -H "Content-Type: application/json" \
  -d '{"database_id": "formula_1", "question": "now only for 2008", "previous_run_id": "r_8f2c…"}'

curl -b cookies.txt http://localhost:8000/api/v1/runs/r_8f2c…/feedback \
  -H "Content-Type: application/json" -d '{"correct": false, "note": "One driver is missing"}'
```

Feedback returns `204 No Content`. To review the wrong answers:

```bash
docker compose exec postgres psql -U analyst app \
  -c "SELECT created_at, question, note, final_sql FROM feedback WHERE NOT correct ORDER BY 1"
```

### Ask from the command line

```bash
uv run python scripts/ask.py superhero "How many superheroes have blue eyes?"
```

If the question is unclear, it shows the clarifying question and waits for a number or your own answer. A run that waits or was stopped goes on with `scripts/ask.py --continue <run ID>`. It prints each step with its SQL, the answer, the first 10 rows, the chart settings and the cost. The run is saved like any other.

### Run an evaluation

```bash
uv run python scripts/download_bird.py                # all 11 databases and the questions
uv run python -m eval.run --setup P,A --questions 20  # a quick look at 20 fixed questions
uv run python -m eval.linking --questions 20          # what the schema linker saves and misses
uv run python -m eval.run --setup E --sample 1        # one pass; start it again to continue
uv run python -m eval.run --setup all --samples 3     # everything in the results tables
uv run python -m eval.run --clarifier                 # the 40-question clarifier set
```

Each finished pass writes a JSON file to `eval/results/`. The app loads these files at startup, which is how the live evaluation page gets its numbers.

### Live demo

The demo runs on Render's free plan. The server sleeps after 15 minutes without visitors, so the first question after that can take up to a minute.

To deploy your own copy:

1. **Neon:** create a project with PostgreSQL 18 and two databases, `app` and `demo`. Use the direct connection, not the pooled one. Set `DEMO_READER_PASSWORD` and run `docker/postgres/init.sql` with `psql` to create the read-only user, then run `load_demo.py` with `DEMO_ADMIN_URL` set to Neon.
2. **Render:** choose **New > Blueprint** and the repository. It reads `render.yaml` and asks for `GEMINI_API_KEY`, `APP_DATABASE_URL` and `DEMO_DATABASE_URL`. `DEMO_ADMIN_URL` is never given to Render.
3. Set `TRUSTED_PROXIES` to the number of proxies in front of the app, and check it: a request with a made-up `X-Forwarded-For` must not get around the rate limit.
4. Open the address Render shows.

### Monitoring

| Source | Shows |
|---|---|
| `run_steps` | Every step of a run: agent, SQL, error, tokens and milliseconds |
| Logs | One JSON object per line, with the run ID on every line of a run; never a prompt or a key |

---

## Evaluation

### Metrics

| Metric | Meaning |
|---|---|
| Execution accuracy (EX) | Share of questions where the query returns the same set of rows as the correct SQL; the main score |
| EX by difficulty | Separate scores for the 460 challenging questions and the other 40; simple and moderate have too few questions to score alone |
| Consistency | Each question is run 3 times; share answered correctly all 3 times |
| Rescue rate | Share of questions with a wrong or failed first query that ended correct |
| Unsafe-query rate | Share of generated queries rejected by the safety layer; should be near 0 |
| Cost and speed | Median tokens, model calls and seconds per question |

### Ablations

All use the same model and the same 500 questions:

| Setup | Agents used |
|---|---|
| P. BIRD's prompt | No agents: BIRD's published prompt, unchanged, and one model call |
| A. Baseline | SQL writer alone, full schema in the prompt; its query is checked and run once |
| B. + Schema linker | Linker + writer |
| C. + Fix loop | Linker + writer + executor and fixer |
| D. + Verifier | All of C + verifier; the answer writer is left out, because only the query is scored |
| E. Full system | All agents |

### How scoring works

- **A fair starting point:** setup P is how BIRD measured the models on its [baseline table](#published-results-for-context). It shows what the model can do alone, so the gain from the agents isn't confused with the strength of the model.
- **Same rule as BIRD's scorer:** the rows of both queries are compared as sets, so row order and repeated rows don't matter. Both run on the read-only SQLite file, the model's query with BIRD's limit of 30 seconds.
- **No added row limit when scoring:** the query is scored without the `LIMIT 1000` that the safety layer adds, because a correct answer can be longer. Rules 1–3 and 6 still apply. A query that fails the safety layer counts as wrong.
- **Clarifier in setup E:** nobody is there to answer. If the clarifier asks, the runner replies "Use the most likely meaning", and the run goes on.
- **Clarifier set:** BIRD questions are written to be answerable, so 20 ambiguous and 20 clear hand-written questions measure whether the clarifier asks only when it should.
- **Failure analysis:** 30 wrong answers of setup E, picked at random with a fixed seed, are read and grouped: wrong table, wrong join, wrong filter, wrong aggregation or misread question.
- **No tuning on the test:** prompts contain no BIRD question or correct SQL.

---

## Testing

```bash
uv run pytest                      # everything except live model calls; needs Docker and the superhero database
uv run pytest -m "not docker"      # without Docker
uv run pytest -m "not slow"        # without scoring BIRD's 500 correct queries, about a minute
uv run pytest tests/attacks        # the attack queries
uv run pytest -m smoke             # 25 benchmark questions with recorded responses
cd frontend && npm test            # frontend tests
```

| Test type | Tools | What it proves |
|---|---|---|
| Unit | pytest | Each agent's prompt building and output parsing; chart choice; CSV import; no secret in prompts or logs (invariant 6) |
| Safety | pytest, 100+ attack queries | Every forbidden statement, stacked query, system table, forbidden function and comment trick is rejected before a database is reached (invariant 1) |
| Read-only database | pytest on real SQLite and PostgreSQL | Writes fail at the database even if the safety layer is bypassed (invariant 2) |
| Model client | pytest; Google's library against a local stand-in server; real PostgreSQL cache | One call for equal prompts, the retries and their waits, call limits, and no key or prompt in logs (invariant 6) |
| Prompt injection | Poisoned CSVs and table values, with a fake model that obeys them | Instructions hidden in data never make an unsafe query run (invariant 5) |
| Agent graph | pytest with a fake model that returns scripted answers | Routing, the limit of 3 retries in every order of failed, empty, refused and good attempts, pausing and resuming (invariants 3 and 4) |
| Durability | A separate server process, killed (`SIGKILL`) while a run waits, while one works, and during one agent after the other | The run resumes from its checkpoint after the restart, finished steps aren't repeated, and of two answers sent together one counts (invariant 4) |
| API | FastAPI test client | Status codes, error codes, stream events, rate limits, session separation, expiry (invariants 7 and 8) |
| Evaluation runner | pytest with a fake model, stopped halfway | A restarted pass repeats no answered call (invariant 9); the score matches BIRD's rule |
| Frontend | Vitest | Live steps, clarification form, chart switch, attempt history |
| Evaluation smoke test | 25 fixed questions, recorded responses | The number of correct answers doesn't drop between commits |

GitHub Actions runs all of these on each push and builds the Docker image, without calling a live model. The smoke questions use five small databases (superhero, student club, toxicology, thrombosis prediction, California schools), about 24 MB in total, which are downloaded and cached. If a prompt changes, its recorded response no longer matches and the test fails until it is recorded again with `python -m eval.run --smoke --record`. Full evaluation runs are started by hand.

---

## Results

Only the attack queries have been measured so far. Real numbers replace the dashes after they are measured, with the model, date and hardware, even when a target is missed.

### Accuracy on BIRD Mini-Dev, 2026 release

| Model | System | Date | EX overall (500) | Challenging (460) | Simple and moderate (40) |
|---|---|---|---|---|---|
| `gemini-helium` | BIRD's prompt (P) | — | — | — | — |
| `gemini-helium` | Full system (E) | — | — | — | — |
| `gemini-3.5-flash-lite`, one pass | BIRD's prompt (P) | — | — | — | — |
| `gemini-3.5-flash-lite`, one pass | Full system (E) | — | — | — | — |

### What each agent adds

| Setup | EX | Consistency | Median model calls | Median tokens | Median seconds |
|---|---|---|---|---|---|
| P. BIRD's prompt | — | — | — | — | — |
| A. Baseline | — | — | — | — | — |
| B. + Schema linker | — | — | — | — | — |
| C. + Fix loop | — | — | — | — | — |
| D. + Verifier | — | — | — | — | — |
| E. Full system | — | — | — | — | — |

### Published results, for context

BIRD published these scores for the same 500 SQLite questions. They were not measured here.

| System | Type | EX |
|---|---|---|
| OpenCrab + Claude Opus 5.5 | Agent system, 19 December 2026 | 95.00 |
| Claude Opus 5.5 | BIRD's prompt | 90.00 |
| GPT-6.1 Sol | BIRD's prompt | 88.00 |
| Qwen3.8-Flash-Next | BIRD's prompt | 70.20 |
| DeepSeek-V4.1-Flash | BIRD's prompt | 61.00 |
| Claude Haiku 5.5 | BIRD's prompt | 59.60 |
| GPT-6 Luna | BIRD's prompt | 54.00 |

Sources: [leaderboard](https://bird-bench.github.io/) and [baseline table](https://huggingface.co/datasets/birdsql/bird_mini_dev#baseline-results), read on 25 December 2026.

### Safety and agent behaviour

| Measure | Setup | Target | Result |
|---|---|---|---|
| Attack queries rejected | 147 for PostgreSQL, 110 for SQLite | All | ✅ All, each by the expected rule |
| Unsafe queries that reach a database | All tests and evaluation runs | 0 | — |
| Unsafe-query rate | Setup E, 500 questions | Near 0 | — |
| Rescue rate | Setup E, 500 questions | Measured, no target | — |
| Clarifier asks when it should | 20 ambiguous questions | Measured, no target | — |
| Clarifier stays quiet when it should | 20 clear questions | Measured, no target | — |

### Performance and cost

| Measure | Setup | Target | Result |
|---|---|---|---|
| Answer time, simple question | Live demo, warm server, 20 questions, cache off | Median under 10 s | — |
| First progress on screen | Same | Under 1 s after asking | — |
| Model calls per question | Setup E, 500 questions | Median 4 or fewer | — |
| Prompt size after schema linking | Schemas over 40 columns | At least 50% smaller than the full schema | — |
| Full 500-question run | Stopped and restarted | Restartable at any point, no repeated model calls | — |

### Failure analysis

| Group | Wrong answers (of 30) |
|---|---|
| Wrong table | — |
| Wrong join | — |
| Wrong filter | — |
| Wrong aggregation | — |
| Misread question | — |

Three or four real examples are shown here and on the evaluation page once the answers have been read.

---

## Design Decisions

- **Why several agents?** One prompt can write SQL, but it can't show which part of the work helps. Separate agents can be switched off one by one and measured. The cost is more model calls per question.
- **Why is the executor plain code?** Checking and running a query has exact rules. Code is free, fast and can't be talked out of them.
- **Why two safety layers?** The parser gives a clear reason that the writer can act on, but a parser can have gaps. The read-only database user can't explain much, but still blocks a write. Together they cost a few milliseconds per query.
- **Why cache model responses?** The free tier limits calls per day, so an evaluation has to survive being stopped. Setups also share identical calls. The cost is that a cache can hide randomness, so each consistency pass has its own responses.
- **Why save checkpoints in PostgreSQL?** A user may take hours to answer a clarifying question, and the free server sleeps after 15 minutes. Memory would lose the run; the price is a few extra writes per step.
- **Why server-sent events and not WebSockets?** Progress flows only from server to browser. Server-sent events are plain HTTP and reconnect by themselves.
- **Why compare with BIRD's own prompt?** A high score can come from a strong model alone. Running BIRD's prompt on the same model shows what the agents add. The cost is 500 more model calls per pass.

The first, third and fourth get their own records in `docs/adr/`.

---

## Limitations

- Answers can be wrong. The SQL is always shown, so it can be checked.
- The scores belong to one model, one date and one benchmark release. Only 40 questions are simple or moderate, so the score for that group is rough.
- BIRD Mini-Dev is public, so the model may have seen its questions in training.
- The benchmark uses SQLite, while the sample databases use PostgreSQL, so accuracy in the demo isn't measured directly.
- Instructions hidden in data can't make an unsafe query run, but they could still mislead the model into a wrong query or a wrong sentence in the answer. The query and the rows are shown next to it.
- The free Gemini tier limits questions per day. When the quota is used up, the demo returns `MODEL_UNAVAILABLE` until it resets, and a full evaluation can take several days.
- The free Render server has no lasting disk. An upload is lost when the server sleeps or restarts, which can be well before 24 hours; the page then asks for the file again.
- The 5 MB limit is applied row by row. One very large value from PostgreSQL is still read whole before it is refused.
- Rate limits are counted in memory, so they start afresh after a restart, and the app runs as a single instance. A second one would also continue runs that the first is still working on.

---

## Build log

Work from top to bottom. A step is done when its "Done when" check passes. Every step adds its own tests, and all tests from earlier steps must still pass. Then mark it ✅ and note anything learned, as well as any change to the sections above.

| # | Component | Done when | Status |
|---|---|---|---|
| 1 | Project setup: FastAPI app, settings, Docker Compose with PostgreSQL (both databases and the read-only user), Dockerfile, `.gitignore`, `.env.example`, CI with secret scan | `docker compose up` starts the app, and `/api/v1/health` reports that the app database is reachable | ✅ Done: 32 tests. Health answers within about 3 s even when the database is frozen; a test showed that it first took 13 s, because the database driver waits 10 s to cancel a query. The read-only user can switch its own read-only setting off, so the tests also prove that it lacks the rights to write |
| 2 | App tables with Alembic; `download_bird.py` and `load_demo.py` | Migrations run on an empty database; the three sample databases have the same row counts in PostgreSQL as in SQLite | ✅ Done: 50 tests in total. All 533,812 rows in 26 tables match, and so do the number of values and of different values in each of the 214 columns. The app uses plain SQL, so the migrations are the only description of the tables |
| 3 | Safety layer: rules 1–4, with the attack list | More than 100 attack queries are rejected in both dialects, and every correct BIRD query of the 500 is accepted | ✅ Done: 413 tests in total. BIRD's 500 correct PostgreSQL queries are accepted too. sqlglot can change a query when it writes it back, so the results were compared as well: all 500 SQLite queries return the same rows in the same order as before the check. About 235,000 randomly mutated queries found no way around the rules |
| 4 | Read-only connections, 10-second limit, 5 MB limit, schema reader, value search | Writes fail on real SQLite and PostgreSQL with the safety layer bypassed; a slow query is cancelled after 10 seconds | ✅ Done: 461 tests in total. SQLite has three locks of its own: a read-only file, `query_only`, and a list of allowed actions. For the sample databases the schema is read in at most 0.2 s and the value index built in at most 0.9 s, once per start |
| 5 | Model client: Gemini, structured output, cache, throttle, retries, fake model | The same prompt twice makes one call; a simulated rate limit is retried 3 times and then gives `MODEL_UNAVAILABLE` | ✅ Done: 509 tests in total. The tests run Google's real library against a local stand-in server. By default, that library retries failed calls by itself, unseen, which would have used up the free quota faster than the app counts, so this is switched off and tested. The first live try met a real outage: two timeouts and two 503 replies, then `ModelUnavailable`, as designed. A later try got a valid answer in 19.8 s, and the repeat came from the cache |
| 6 | First graph: SQL writer and executor with the PostgreSQL checkpointer; runs and steps are saved | A real question on a sample database returns rows, and its steps are in `run_steps` | ✅ Done: 532 tests in total. Three real questions, one per sample database, each took one model call and 1.5–1.9 s. Two answers were right. In the third, the top 5 schools, two of the five rows were school districts without a school name: the query ran without an error and was still wrong, which is the case the verifier in step 10 is for. Checkpoints can't hold whole numbers beyond 64 bits, so those are passed on as text |
| 7 | Fix loop: retries with the reason, empty results, best attempt | A scripted model that always fails gets exactly 3 retries, and the run ends as `may_be_wrong` or with the right error code | ✅ Done: 546 tests in total, one of which plays through all 81 sequences of four failures. With the live model, a query broken on purpose was repaired on the first retry. A misspelled name ("Batmann") was not: the writer repeated its query, because it can't see which names are stored. The schema linker's value search in step 9 is meant to help there. Until the verifier exists, a second empty result is accepted as the answer |
| 8 | Evaluation runner and scorer; setups P and A | 20 questions run, stop halfway and continue without a repeated call; scoring BIRD's own correct SQL gives 500 of 500 | ✅ Done: 595 tests in total. BIRD's correct SQL scores 500 of 500 through the safety layer, in about a minute. With the live model, a pass killed after 15 of 20 questions made only the 5 missing calls when it was started again, and all 40 verdicts on model-written queries matched BIRD's own comparison. The first 20 questions of setup A also showed a bug: 3 queries were cut off at a double quote inside JSON. Since the writer replies with a code block, none of the 20 were |
| 9 | Schema linker, setup B | On schemas over 40 columns the linked schema is at least 50% smaller for the 20 test questions, or the measured number is noted | ✅ Done: 623 tests in total. On the 16 of the 20 questions with a schema over 40 columns, the linked schema is 81% smaller (median; the smallest saving is 44%), and for 15 it holds every column that the correct SQL reads. The first version kept only the chosen columns: it saved 92%, but missed a needed column for 3 questions, although the tables were always right. That is why small tables are now kept whole; the limit of 20 columns was chosen after looking at these questions. Setups A and B each got 11 of 20 right, and B used slightly more tokens, because the linker needs a call of its own. The full evaluation has to show whether it earns its place |
| 10 | Verifier and answer writer, chart choice, setups C and D | A wrong result is sent back with a specific reason; a chart never names a missing column | ✅ Done: 670 tests in total, one of which plays through all 256 orders in which four attempts can fail, be empty, be refused or be good. The question from step 6 is now right: the live verifier refused the schools without a name, and the second query left them out. The first version refused two good results: "Batman" when the question said "Batmann", because it couldn't see the stored values, and an average that looked too high, although the data say so. It now gets the matching values, and odd data are no reason to refuse. On the 20 test questions setup C got 11 right and setup D 14: three wrong results were corrected and no right one was lost. The prompt was improved after looking at these questions, and 20 are too few, so only the full evaluation counts. The verifier costs about 1,800 tokens and 2 s per question (difference of the medians) |
| 11 | Clarifier: pause and resume, restart recovery, setup E | A server killed while a run waits, and one killed while a run works, both finish the run after the restart; two answers sent together resume it once | ✅ Done: 702 tests in total. The durability tests start the real app as a process of its own and kill it, also during one agent after the other: the run still finishes, and no finished step is repeated. Of ten answers sent together, one counts. Asking the model and waiting for the user are two separate steps of the graph, because LangGraph starts a paused step again from its beginning. With the live model, the clarifier asked about 8 of 8 unclear questions and about none of 8 clear ones; these were written for a quick check and are not the clarifier set. One weakness: for "Who is the strongest hero?" it didn't offer the attribute "Strength", because that is a stored value and the schema shows only a few of them. On the 20 test questions it never asked, and setups D and E both got 14 right. Setup E needed a median of 4.5 model calls, above the target of 4 |
| 12 | API: databases, schema, questions, runs, clarify, stream, session cookie, error format | Tests cover every status and error code so far; a reconnecting stream misses no event; another session gets `NOT_FOUND` | ✅ Done: 750 tests in total. Eight streams that hang up again and again while a run works each receive every event exactly once. A server killed in the middle of a stream is started again, and the stream continues with the next event. FastAPI now writes server-sent events itself, so sse-starlette isn't needed. An open stream kept the server from stopping, so the server now gives open connections 3 seconds; with a stream open, the Docker image restarted in 4 s and the run went on. FastAPI's own handler for unexpected errors passes their text on to the server log, which could show a question or an address, so a small handler of our own logs only the type and the place |
| 13 | CSV upload, cleanup job, prompt-injection tests | A 10 MB CSV can be queried, a larger one is refused, a poisoned one runs nothing unsafe, and nothing older than 24 hours can be opened | ✅ Done: 922 tests in total. In the injection tests a fake model runs whatever SQL it finds in its data. 101 attacks hidden in CSV cells and 138 in a PostgreSQL table were all obeyed, and all were stopped before they reached a database. With the live model, a CSV with two hidden orders got a normal, correct answer; that is the model behaving well, not the protection. In the Docker image, a 10 MB file with 355,701 rows was imported in 1.5 s and answered correctly, and one 500 bytes larger was refused. A test found that an unclosed quote made the importer choose another delimiter and accept a broken file; now it is refused. Deliberate breakages showed that no test protected an old file that still belongs to an upload, so one was added |
| 14 | Follow-up questions, feedback, rate limits | "Now only for 2020" uses the earlier question; a wrong answer is still in `feedback` after cleanup; the 6th question in a minute returns 429 | ✅ Done: 956 tests in total. With the live model, "Which 5 drivers won the most races?", "now only for 2008" and "and the constructors?" gave three right answers in a row, and a question on a new topic was answered on its own. The follow-up context is added only when there is one, so all other prompts, and with them the cached evaluation answers, stay the same. The earlier query is passed on without the row limit that the safety layer added: a writer that copied it would hide that a result was cut off. Render adds to `X-Forwarded-For` instead of replacing it, so its first entry can be made up. That is why the address is counted from the right. A test showed that an empty header put all visitors under one blank address, which is fixed. A question takes 4 to 5 model calls, so with 10 calls per minute the model's own limit is reached before a visitor's 5 questions |
| 15 | Frontend: ask page with picker, live steps, clarification, table, chart switch, SQL history, upload and feedback | Every feature works in the browser against the Docker image, also on a phone-sized screen | ⬜ To do |
| 16 | JSON logs with run IDs | One run can be followed in the logs by its ID, and its steps in `run_steps` match; no prompt or key appears in a log line | ⬜ To do |
| 17 | Evaluation smoke test with recorded responses | It runs without an API key and fails when a prompt or the scorer is broken on purpose | ⬜ To do |
| 18 | Live demo on Render + Neon | A visitor can question a sample database and an uploaded CSV; the answer-time and first-progress rows are filled in | ⬜ To do |
| 19 | Full evaluation: setups P and A–E with 3 passes each, setups P and E with the smaller model, the clarifier set | The accuracy, ablation, safety and cost tables hold real numbers; an agent that adds nothing is removed, with the reason noted | ⬜ To do |
| 20 | Failure analysis; `/eval/latest` and the evaluation page | 30 wrong answers are grouped with 3–4 examples, and the live page shows the same numbers as this README | ⬜ To do |
| 21 | Three decision records, licence, demo GIF, final README | The README shows the finished project, every link and picture works, and a scan of the whole Git history finds no secret | ⬜ To do |

---

## Credits

The benchmark is [BIRD](https://bird-bench.github.io/) Mini-Dev ([repository](https://github.com/bird-bench/mini_dev)), by Jinyang Li, Binyuan Hui, Ge Qu and co-authors: *Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs*, NeurIPS 2023 ([paper](https://arxiv.org/abs/2305.03111)). Its data is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The sample databases in the live demo come from it.

## Author

**Sakshi Gautam**
