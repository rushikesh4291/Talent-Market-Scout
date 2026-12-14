from typing import Literal, Optional
from pydantic import BaseModel, Field


class IntakeResult(BaseModel):
    role: Optional[str] = Field(
        default=None,
        description="Extracted job role/title, e.g., 'Data Analyst' or 'Engineer'.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Extracted city, state, or region, e.g., 'Bangalore' or 'Texas'.",
    )
    country_code: str = Field(
        default="us",
        description="2-letter lowercase Adzuna country code (e.g., 'in', 'us', 'gb', 'ca', 'au', 'de').",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Seniority level if stated (e.g., Junior, Mid, Senior, Lead), else None.",
    )
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = Field(
        default="unspecified",
        description="Work mode if stated, else 'unspecified'.",
    )
    target_currency: str = Field(
        default="USD",
        description="3-letter currency code matching the location or user request (e.g., 'INR', 'USD', 'GBP').",
    )
    is_clear: bool = Field(
        description=(
            "True ONLY if both the specific job function/role AND target geography are specific enough "
            "to search job boards meaningfully. False if role is too broad (e.g., 'Engineer', 'Manager', 'Developer'), "
            "missing, or location is missing or a very large region/state (e.g., 'Texas', 'India', 'Europe')."
        )
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 short, targeted questions if is_clear is False; empty list if is_clear is True.",
        max_length=3,
    )


class ClarifiedRequest(BaseModel):
    role: str = Field(description="Final specific job role to search.")
    location: str = Field(description="Final specific city, metro, or region to search.")
    country_code: str = Field(description="2-letter lowercase Adzuna country code (e.g., 'us', 'in', 'gb').")
    seniority: Optional[str] = Field(default=None, description="Seniority level if clarified, else None.")
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = Field(default="unspecified")
    target_currency: str = Field(description="3-letter currency code (e.g., 'USD', 'INR', 'GBP').")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Any defaults assumed because the user's answer was vague or incomplete.",
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="2 to 3 concise job title search queries (no boolean operators like OR/AND).",
        min_length=1,
        max_length=3,
    )
    location: str = Field(
        default="",
        description="City, metro, or region to pass to Adzuna `where`. Use empty string '' for nationwide search.",
    )
    country_code: str = Field(
        description="2-letter lowercase Adzuna country code (e.g., 'in', 'us', 'gb', 'ca', 'au')."
    )
    max_days_old: int = Field(
        default=30,
        ge=7,
        le=90,
        description="Recency window in days (e.g., 30 initially; widen to 60 or 90 on retries).",
    )
    target_postings: int = Field(
        default=50,
        ge=15,
        le=250,
        description="Target number of postings to gather.",
    )
    rationale: str = Field(
        description="One-line explanation of the search strategy or how it was broadened."
    )


class PostingExtraction(BaseModel):
    index: int = Field(description="0-based index of the posting inside this batch.")
    is_relevant: bool = Field(
        description="True if this posting genuinely matches the target role; False if off-target noise."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Concrete technical or domain skills explicitly requested (e.g., 'Python', 'SQL', 'PostgreSQL'). Max 10 per posting.",
    )


class BatchExtractionResult(BaseModel):
    items: list[PostingExtraction]


class SkillAlias(BaseModel):
    raw_skill: str = Field(description="Original skill string from the input list.")
    canonical_skill: str = Field(
        description="Standardized skill name merging spelling variants (e.g., 'Postgres' -> 'PostgreSQL')."
    )


class SkillMergeResult(BaseModel):
    aliases: list[SkillAlias] = Field(
        default_factory=list,
        description="Only include skills that should be renamed/merged into a canonical name.",
    )


class InsightItem(BaseModel):
    category: Literal["Demand & Volume", "Compensation", "Skills", "Market Risk"]
    finding: str = Field(description="Specific, evidence-backed finding grounded strictly in the metrics.")
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int = Field(
        ge=0,
        description="Exact number of postings supporting this specific finding (e.g., relevant count or salary-disclosed count).",
    )


class Recommendations(BaseModel):
    suggested_job_title: str = Field(description="Recommended job title to maximize qualified applicant flow.")
    salary_band: str = Field(
        description="Recommended annual salary range in the target currency, or an explicit caveat if pay data is insufficient."
    )
    top_skills_to_lead_with: list[str] = Field(
        description="Top 3 to 5 skills to highlight at the top of the job description."
    )


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One-line evidence-backed justification for the rating.")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: Optional[str] = None
    total_postings_fetched: int = 0
    relevant_postings_analyzed: int = 0
    retries_used: int = 0
    assumptions_and_notes: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    currency: str
    summary: str = Field(description="2 to 3 crisp sentences summarizing this talent market for a client.")
    insights: list[InsightItem] = Field(
        min_length=3,
        max_length=6,
        description="Key market findings across demand, compensation, and skills.",
    )
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
