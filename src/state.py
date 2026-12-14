from typing import Any, Optional, TypedDict


class AgentState(TypedDict):
    # Input & normalized hiring criteria
    raw_request: str
    role: Optional[str]
    location: Optional[str]
    country_code: str                  # 2-letter Adzuna code: "in", "us", "gb", etc.
    seniority: Optional[str]
    work_mode: Optional[str]           # remote / hybrid / onsite / unspecified
    target_currency: str               # "INR", "USD", "GBP", etc.

    # Step 2: Human-in-the-loop clarification
    is_clear: bool
    clarifying_questions: list[str]
    clarification_answers: Optional[str]

    # Step 3: Search & fetch loop (Module 2)
    search_plan: Optional[dict[str, Any]]
    fetch_retries: int
    raw_postings: list[dict[str, Any]]

    # Steps 4-5: Analysis & final brief (Module 3)
    metrics: Optional[dict[str, Any]]
    brief: Optional[dict[str, Any]]

    # End-to-end audit trail for Run Notes
    run_notes: list[str]
