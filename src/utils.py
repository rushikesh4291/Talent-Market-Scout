from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Optional


# Native currency for Adzuna country codes
COUNTRY_CURRENCY = {
    "us": "USD", "in": "INR", "gb": "GBP", "ca": "CAD", "au": "AUD",
    "sg": "SGD", "ch": "CHF", "nz": "NZD", "br": "BRL", "mx": "MXN",
    "pl": "PLN", "za": "ZAR",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "es": "EUR", "it": "EUR",
    "at": "EUR", "be": "EUR",
}

# Approximate indicative FX rates to USD (used only if user requests a non-local currency)
TO_USD = {
    "USD": 1.0, "INR": 0.0118, "GBP": 1.27, "EUR": 1.08, "CAD": 0.72,
    "AUD": 0.65, "SGD": 0.74, "CHF": 1.13, "NZD": 0.59, "BRL": 0.17,
    "MXN": 0.05, "PLN": 0.25, "ZAR": 0.055,
}

# Deterministic spelling/synonym normalization before + after LLM merge
COMMON_SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "mssql": "SQL Server", "ms sql": "SQL Server", "sql server": "SQL Server",
    "js": "JavaScript", "javascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "py": "Python", "python3": "Python", "python": "Python",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "ms power bi": "Power BI",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "dl": "Deep Learning", "deep learning": "Deep Learning",
    "genai": "Generative AI", "gen ai": "Generative AI", "generative ai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "ci cd": "CI/CD",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "sklearn": "Scikit-learn", "scikit learn": "Scikit-learn", "scikit-learn": "Scikit-learn",
    "sql": "SQL", "nosql": "NoSQL", "git": "Git", "docker": "Docker",
    "tableau": "Tableau", "spark": "Apache Spark", "pyspark": "PySpark",
    "etl": "ETL", "rest": "REST APIs", "rest api": "REST APIs", "rest apis": "REST APIs",
    "c++": "C++", "cpp": "C++", "c#": "C#", "csharp": "C#",
}


def _clean_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Deduplicate postings by Adzuna ID, base URL, and normalized (title, company, location).
    If a duplicate carries salary data that the first copy lacked, keep the copy with salary.
    """
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    key_to_idx: dict[tuple[str, str, str], int] = {}
    unique: list[dict[str, Any]] = []

    for p in postings:
        pid = str(p.get("id") or "").strip()
        base_url = (p.get("url") or "").split("?")[0].strip()
        comp_key = (
            _clean_key(p.get("title", "")),
            _clean_key(p.get("company", "")),
            _clean_key(p.get("location", "")),
        )

        if pid and pid in seen_ids:
            continue
        if base_url and base_url in seen_urls:
            continue

        if comp_key in key_to_idx:
            existing_idx = key_to_idx[comp_key]
            existing = unique[existing_idx]
            existing_has_pay = existing.get("salary_min") is not None or existing.get("salary_max") is not None
            new_has_pay = p.get("salary_min") is not None or p.get("salary_max") is not None
            if new_has_pay and not existing_has_pay:
                unique[existing_idx] = p
            continue

        if pid:
            seen_ids.add(pid)
        if base_url:
            seen_urls.add(base_url)
        key_to_idx[comp_key] = len(unique)
        unique.append(p)

    return unique


def canonicalize_skill(skill: str, extra_map: Optional[dict[str, str]] = None) -> str:
    cleaned = re.sub(r"\s+", " ", (skill or "").strip())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if extra_map and lower in extra_map:
        cleaned = extra_map[lower].strip()
        lower = cleaned.lower()
    if lower in COMMON_SKILL_ALIASES:
        return COMMON_SKILL_ALIASES[lower]
    return cleaned


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    low = int(k)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = k - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


def _convert_currency(amount: float, from_curr: str, to_curr: str) -> tuple[float, Optional[str]]:
    fc = from_curr.upper()
    tc = to_curr.upper()
    if fc == tc:
        return amount, None
    if fc in TO_USD and tc in TO_USD:
        converted = amount * (TO_USD[fc] / TO_USD[tc])
        note = f"Converted salaries from {fc} to {tc} using approximate indicative FX rates."
        return converted, note
    return amount, f"Could not convert {fc} to {tc}; salaries reported in native {fc}."


def normalize_annual_salary(
    posting: dict[str, Any],
    target_currency: str,
) -> tuple[Optional[float], list[str]]:
    """
    Return normalized annual midpoint salary in target_currency (or None if missing/invalid),
    plus any conversion/period assumptions made.
    """
    smin = posting.get("salary_min")
    smax = posting.get("salary_max")
    vals = [float(v) for v in (smin, smax) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None, []

    mid = sum(vals) / len(vals)
    cc = (posting.get("country_code") or "us").lower()
    native_curr = COUNTRY_CURRENCY.get(cc, "USD")
    assumptions: list[str] = []

    # Heuristic period normalization (hourly / daily / LPA -> annual)
    if native_curr == "INR":
        if mid < 100:
            mid *= 100_000
            assumptions.append("Interpreted INR values < 100 as Lakhs Per Annum (LPA) and converted to annual INR.")
        elif mid < 150_000:
            # Very small INR amounts likely monthly
            mid *= 12
            assumptions.append("Interpreted low INR pay figures (< 150k) as monthly and annualized (x12).")
    else:
        if mid < 250:
            mid *= 2080
            assumptions.append(f"Annualized hourly {native_curr} pay figures (< 250) assuming 2,080 hours/year.")
        elif mid < 1_500:
            mid *= 260
            assumptions.append(f"Annualized daily {native_curr} pay figures (< 1,500) assuming 260 workdays/year.")
        elif mid < 10_000:
            mid *= 12
            assumptions.append(f"Annualized monthly {native_curr} pay figures (< 10,000) assuming 12 months/year.")

    converted, fx_note = _convert_currency(mid, native_curr, target_currency)
    if fx_note:
        assumptions.append(fx_note)

    return round(converted, 0), assumptions


def _confidence_from_volume(n: int) -> str:
    if n >= 30:
        return "High"
    if n >= 10:
        return "Medium"
    return "Low"


def _confidence_from_salary_sample(n: int, predicted_only: bool) -> str:
    if predicted_only:
        return "Low"
    if n >= 15:
        return "High"
    if n >= 5:
        return "Medium"
    return "Low"


def compute_market_metrics(
    relevant_postings: list[dict[str, Any]],
    skills_per_posting: list[list[str]],
    target_currency: str,
    total_fetched: int,
    extra_skill_map: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Deterministically compute all demand, compensation, and skills metrics in Python."""
    n_rel = len(relevant_postings)
    now = datetime.now(timezone.utc)

    # 1. Demand & Volume: recency + top employers
    recency = {"last_7_days": 0, "days_8_to_14": 0, "days_15_to_30": 0, "over_30_days": 0, "unknown_date": 0}
    employers: Counter[str] = Counter()

    for p in relevant_postings:
        comp = (p.get("company") or "").strip()
        if comp and comp.lower() != "unknown":
            employers[comp] += 1

        created_raw = p.get("created") or ""
        try:
            dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            age_days = max(0, (now - dt).days)
            if age_days <= 7:
                recency["last_7_days"] += 1
            elif age_days <= 14:
                recency["days_8_to_14"] += 1
            elif age_days <= 30:
                recency["days_15_to_30"] += 1
            else:
                recency["over_30_days"] += 1
        except ValueError:
            recency["unknown_date"] += 1

    # 2. Compensation: separate employer-disclosed vs Adzuna-predicted
    disclosed_vals: list[float] = []
    predicted_vals: list[float] = []
    salary_assumptions: set[str] = set()

    for p in relevant_postings:
        annual_val, notes = normalize_annual_salary(p, target_currency)
        for note in notes:
            salary_assumptions.add(note)
        if annual_val is None:
            continue
        if p.get("salary_is_predicted"):
            predicted_vals.append(annual_val)
        else:
            disclosed_vals.append(annual_val)

    disclosed_count = len(disclosed_vals)
    disclosed_share_pct = round((disclosed_count / n_rel) * 100, 1) if n_rel > 0 else 0.0

    used_predicted_fallback = False
    active_salaries = disclosed_vals
    if disclosed_count < 3 and len(predicted_vals) >= 3:
        active_salaries = predicted_vals
        used_predicted_fallback = True
        salary_assumptions.add(
            f"Only {disclosed_count} posting(s) disclosed salary directly; "
            f"salary range uses {len(predicted_vals)} Adzuna-estimated figures (Low confidence)."
        )

    salary_stats: Optional[dict[str, Any]] = None
    if active_salaries:
        s_sorted = sorted(active_salaries)
        salary_stats = {
            "currency": target_currency.upper(),
            "period": "annual",
            "sample_size": len(s_sorted),
            "source": "adzuna_predicted_fallback" if used_predicted_fallback else "employer_disclosed",
            "p25": round(_percentile(s_sorted, 25)),
            "median": round(_percentile(s_sorted, 50)),
            "p75": round(_percentile(s_sorted, 75)),
            "min": round(s_sorted[0]),
            "max": round(s_sorted[-1]),
        }

    # 3. Skills: count each canonical skill at most ONCE per posting
    skill_counts: Counter[str] = Counter()
    for skill_list in skills_per_posting:
        unique_for_posting = {
            canonicalize_skill(s, extra_skill_map)
            for s in skill_list
            if canonicalize_skill(s, extra_skill_map)
        }
        for s in unique_for_posting:
            skill_counts[s] += 1

    top_skills = [
        {
            "skill": skill,
            "postings_count": cnt,
            "share_pct": round((cnt / n_rel) * 100, 1) if n_rel > 0 else 0.0,
        }
        for skill, cnt in skill_counts.most_common(12)
    ]

    return {
        "total_postings_fetched": total_fetched,
        "relevant_postings_count": n_rel,
        "filtered_out_irrelevant": max(0, total_fetched - n_rel),
        "recency_breakdown": recency,
        "top_employers": [{"company": c, "postings_count": cnt} for c, cnt in employers.most_common(8)],
        "compensation": {
            "currency": target_currency.upper(),
            "period": "annual",
            "disclosed_count": disclosed_count,
            "disclosed_share_pct": disclosed_share_pct,
            "predicted_only_count": len(predicted_vals),
            "stats": salary_stats,
            "assumptions": sorted(salary_assumptions),
        },
        "top_skills": top_skills,
        "confidence_guide": {
            "demand_and_skills": _confidence_from_volume(n_rel),
            "compensation": _confidence_from_salary_sample(
                len(active_salaries), predicted_only=used_predicted_fallback or disclosed_count == 0
            ),
            "thresholds_rule": (
                "Volume/Skills: High >= 30 relevant postings, Medium = 10-29, Low < 10. "
                "Compensation: High >= 15 employer-disclosed salaries, Medium = 5-14, Low < 5 or predicted-only."
            ),
        },
    }


def render_brief_markdown(brief: dict[str, Any]) -> str:
    """Render a validated MarketBrief dict into clean, client-ready Markdown."""
    outlook = brief["hiring_outlook"]
    recs = brief["recommendations"]
    rn = brief["run_notes"]

    lines = [
        f"# Talent Market Brief: {brief['role']} — {brief['location']}",
        "",
        f"**Hiring Outlook:** `{outlook['rating']}` — {outlook['reason']}",
        f"**Reporting Currency:** {brief['currency']} (Annualized)",
        "",
        "## Executive Summary",
        brief["summary"],
        "",
        "## Key Market Insights",
    ]

    for item in brief["insights"]:
        lines.append(
            f"- **[{item['category']} | Confidence: {item['confidence']} | n={item['postings_count']} postings]** "
            f"{item['finding']}"
        )

    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {recs['suggested_job_title']}",
        f"- **Recommended Salary Band:** {recs['salary_band']}",
        f"- **Top Skills to Lead With:** {', '.join(recs['top_skills_to_lead_with']) if recs['top_skills_to_lead_with'] else 'Insufficient skill data'}",
        "",
        "## Run Notes & Audit Trail",
        f"- **Postings Fetched (Deduplicated):** {rn['total_postings_fetched']}",
        f"- **Relevant Postings Analyzed:** {rn['relevant_postings_analyzed']}",
        f"- **Search Broadening Retries Used:** {rn['retries_used']}",
    ])

    if rn.get("questions_asked"):
        lines.append("- **Clarifying Questions Asked:**")
        for q in rn["questions_asked"]:
            lines.append(f"  - {q}")
        lines.append(f"- **User Answers:** {rn.get('answers_given') or '(none)'}")
    else:
        lines.append("- **Clarification Pause:** Skipped (request was clear).")

    if rn.get("assumptions_and_notes"):
        lines.append("- **Assumptions & Execution Log:**")
        for note in rn["assumptions_and_notes"]:
            lines.append(f"  - {note}")

    return "\n".join(lines) + "\n"


def save_run_outputs(result: dict[str, Any], out_dir: str, slug: str) -> tuple[Path, Path]:
    """Save brief JSON and Markdown into out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    brief = result["brief"]
    json_path = target_dir / f"{slug}_brief.json"
    md_path = target_dir / f"{slug}_brief.md"

    json_path.write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_brief_markdown(brief), encoding="utf-8")
    return json_path, md_path
