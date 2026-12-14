import os
import time
from typing import Any
import requests
from langchain_core.tools import tool

SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}


def _normalize_posting(item: dict[str, Any], country_code: str) -> dict[str, Any]:
    """Extract only the clean fields needed downstream for dedupe and analysis."""
    company = (item.get("company") or {}).get("display_name") or "Unknown"
    location = (item.get("location") or {}).get("display_name") or "Unknown"
    return {
        "id": str(item.get("id", "")),
        "title": (item.get("title") or "").strip(),
        "company": company.strip(),
        "location": location.strip(),
        "country_code": country_code,
        "created": item.get("created") or "",
        "description": (item.get("description") or "").strip(),
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": str(item.get("salary_is_predicted", "0")) == "1",
        "contract_type": item.get("contract_type") or "",
        "contract_time": item.get("contract_time") or "",
        "url": item.get("redirect_url") or "",
    }


@tool
def search_adzuna_jobs(
    what: str,
    country_code: str = "us",
    where: str = "",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """
    Search live job postings from the Adzuna Jobs API.

    Args:
        what: Job title or keyword query (e.g., 'Data Analyst'). Keep concise.
        country_code: 2-letter lowercase Adzuna country code (e.g., 'in', 'us', 'gb').
        where: City, metro, or state (e.g., 'Bangalore', 'Austin'). Leave empty '' for nationwide.
        max_days_old: Only return postings published within this many days (7 to 90).
        page: 1-indexed page number (1, 2, ...).
        results_per_page: Number of postings to return per page (max 50).
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return {"postings": [], "total_available": 0, "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env."}

    cc = country_code.lower().strip()
    if cc == "uk":
        cc = "gb"
    if cc not in SUPPORTED_COUNTRIES:
        return {
            "postings": [],
            "total_available": 0,
            "error": f"Country code '{cc}' is not supported by Adzuna.",
        }

    page = max(1, int(page))
    results_per_page = min(50, max(1, int(results_per_page)))
    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{page}"

    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what.strip(),
        "results_per_page": results_per_page,
        "max_days_old": max(1, int(max_days_old)),
    }
    if where and where.strip():
        params["where"] = where.strip()

    # Handle rate limits (429), 5xx errors, and network timeouts with backoff
    last_error = ""
    for attempt in range(3):
        try:
            resp = requests.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                raw_results = data.get("results", [])
                postings = [_normalize_posting(item, cc) for item in raw_results]
                return {
                    "postings": postings,
                    "total_available": int(data.get("count", len(postings))),
                    "error": None,
                }

            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code} from Adzuna"
                time.sleep(1.5 * (2 ** attempt))
                continue

            return {
                "postings": [],
                "total_available": 0,
                "error": f"Adzuna HTTP {resp.status_code}: {resp.text[:160]}",
            }
        except requests.Timeout:
            last_error = "Adzuna API request timed out"
            time.sleep(1.5 * (2 ** attempt))
        except requests.RequestException as exc:
            last_error = f"Adzuna request error: {exc}"
            time.sleep(1.0)

    return {"postings": [], "total_available": 0, "error": last_error}
