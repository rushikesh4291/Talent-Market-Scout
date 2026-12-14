# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Gemini**, and the **Adzuna Jobs API**. Given a hiring request, the agent clarifies ambiguity when needed, gathers and deduplicates live job postings (broadening up to 2 times if volume is thin), analyzes demand, compensation, and skills in batches, and produces an evidence-backed Market Brief in **JSON** and **Markdown**.

## Architecture

```text
START
  └─▶ intake (extracts role/location/currency + checks clarity)
        ├─[is_clear == False]─▶ clarify (interrupt() pause -> Command(resume=...)) ─┐
        └─[is_clear == True]───────────────────────────────────────────────────────▼
                                                                              plan_search
                                                                                   │
                                                                                   ▼
                                                                            fetch_postings ◀──┐
                                                                                   │          │
                                                       [postings < 15 & retries < 2]          │
                                                                   ├─YES──▶ broaden_search ───┘
                                                                   └─NO───▶ analyze_market
                                                                                   │
                                                                                   ▼
                                                                              write_brief
                                                                                   │
                                                                                   ▼
                                                                                  END
```

* **State & Checkpointing:** Typed `AgentState` (`TypedDict`) compiled with LangGraph's `InMemorySaver` checkpointer so `interrupt()` pauses preserve state and resume cleanly on the same `thread_id`.
* **Tool Calling:** The Adzuna Jobs API is exposed as a LangChain `@tool` (`search_adzuna_jobs`) bound via `llm.bind_tools(...)`, with retry/backoff for HTTP 429, 5xx, and timeouts.
* **Deterministic Math + Batched LLM Semantics:** Postings are chunked into batches of 25 (safely supporting 200+ postings) for LLM relevance filtering and skill extraction, followed by cross-batch alias merging. All exact counts, recency buckets, top employers, salary normalization, median/IQR (25th–75th percentile), and confidence tags are computed deterministically in Python so every number traces directly to fetched postings.

## Confidence Tag Thresholds

* **Demand & Skills:** `High` (≥ 30 relevant postings), `Medium` (10–29), `Low` (< 10).
* **Compensation:** `High` (≥ 15 employer-disclosed salaries), `Medium` (5–14), `Low` (< 5 or Adzuna-predicted fallback only).

## Setup & Run

1. **Clone and create a virtual environment**

```bash
git clone https://github.com/rushikesh4291/Talent-Market-Scout.git
cd Talent-Market-Scout
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

2. **Configure API keys**

Copy `.env.example` to `.env` and add your keys:

```env
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

3. **Run the agent**

```bash
python main.py
# Or pass a request directly:
python main.py --request "Data Analyst, Bangalore" --out-dir outputs
python main.py --request "Engineer, Texas" --out-dir outputs
```

4. **Run offline edge-case tests**

```bash
python tests/test_edge_cases.py
```

## Sample Runs

See `samples/` for both required runs (JSON + Markdown):

* **Clear request (no pause):** `samples/sample_1_clear_data_analyst_bangalore_brief.{json,md}`
* **Ambiguous request (HITL pause + resume):** `samples/sample_2_ambiguous_engineer_texas_brief.{json,md}`

## Known Limitations

* **Truncated descriptions on Adzuna free tier:** Adzuna returns ~500-character description snippets rather than full job descriptions, which under-counts skills that appear lower in a posting.
* **Low employer salary disclosure:** Many markets (especially India) have low pay transparency on public boards, causing compensation insights to fall back to `Low` confidence.
* **Static FX conversion & heuristic period detection:** When converting across currencies or annualizing hourly/LPA figures, the agent uses static indicative FX rates and threshold heuristics documented in Run Notes.
* **In-memory checkpointing:** `InMemorySaver` persists thread state only within a single process lifetime (suitable for CLI/demo; production would use Postgres/SQLite checkpointing).
