import argparse
import re
import uuid
from dotenv import load_dotenv
from langgraph.types import Command

from src.graph import build_graph
from src.utils import render_brief_markdown, save_run_outputs


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "run"


def run_cli():
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", "-r", type=str, help="Hiring request (optional; prompts if omitted).")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory to save JSON/MD briefs.")
    parser.add_argument("--slug", type=str, default=None, help="Filename prefix for saved outputs.")
    args = parser.parse_args()

    load_dotenv()
    app = build_graph()

    raw_request = (
        args.request
        or input("\nEnter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): ")
    ).strip()
    if not raw_request:
        print("Empty request. Exiting.")
        return

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "raw_request": raw_request,
        "role": None,
        "location": None,
        "country_code": "us",
        "seniority": None,
        "work_mode": "unspecified",
        "target_currency": "USD",
        "is_clear": False,
        "clarifying_questions": [],
        "clarification_answers": None,
        "search_plan": None,
        "fetch_retries": 0,
        "raw_postings": [],
        "metrics": None,
        "brief": None,
        "run_notes": [],
    }

    print(f"\n[Starting Talent Market Scout | thread_id={thread_id}]")
    result = app.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("\n--- AGENT PAUSED: Clarification Needed ---")
        for i, q in enumerate(payload.get("questions", []), 1):
            print(f"  {i}. {q}")
        user_reply = input("\nYour answers: ").strip()
        result = app.invoke(Command(resume=user_reply), config=config)

    print("\n" + "=" * 72)
    print(render_brief_markdown(result["brief"]))
    print("=" * 72)

    slug = args.slug or _slugify(raw_request)
    json_path, md_path = save_run_outputs(result, args.out_dir, slug)
    print(f"Saved JSON brief:     {json_path}")
    print(f"Saved Markdown brief: {md_path}")


if __name__ == "__main__":
    run_cli()
