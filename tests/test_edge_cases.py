import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import compute_market_metrics, dedupe_postings, normalize_annual_salary


def test_dedupe_prefers_salary_copy():
    rows = [
        {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Austin", "url": "https://a/1", "salary_min": None, "salary_max": None},
        {"id": "2", "title": "Data Analyst!", "company": "ACME", "location": "Austin", "url": "https://a/2", "salary_min": 80000, "salary_max": 100000},
    ]
    out = dedupe_postings(rows)
    assert len(out) == 1
    assert out[0]["salary_min"] == 80000


def test_salary_hourly_vs_annual_and_missing():
    hourly, notes = normalize_annual_salary({"country_code": "us", "salary_min": 50, "salary_max": 60}, "USD")
    assert hourly == 55 * 2080
    assert any("hourly" in n.lower() for n in notes)

    missing, _ = normalize_annual_salary({"country_code": "us", "salary_min": None, "salary_max": None}, "USD")
    assert missing is None


def test_over_200_postings_and_skill_merge_once_per_posting():
    postings = [
        {
            "id": str(i),
            "title": "Data Analyst",
            "company": f"Company {i % 5}",
            "location": "Austin",
            "country_code": "us",
            "created": "2026-12-10T10:00:00Z",
            "salary_min": 70000 + (i % 10) * 5000 if i % 2 == 0 else None,
            "salary_max": 90000 + (i % 10) * 5000 if i % 2 == 0 else None,
            "salary_is_predicted": False,
        }
        for i in range(240)
    ]
    # Duplicate variants inside the SAME posting should only count ONCE per posting
    skills = [["Postgres", "PostgreSQL", "psql", "MS Excel", "Python"] for _ in range(240)]

    m = compute_market_metrics(postings, skills, "USD", total_fetched=240)
    assert m["relevant_postings_count"] == 240
    assert m["confidence_guide"]["demand_and_skills"] == "High"
    assert m["confidence_guide"]["compensation"] == "High"
    assert m["compensation"]["disclosed_share_pct"] == 50.0
    skill_map = {s["skill"]: s["postings_count"] for s in m["top_skills"]}
    assert skill_map["PostgreSQL"] == 240
    assert skill_map["Excel"] == 240


def test_zero_postings_no_crash():
    m = compute_market_metrics([], [], "INR", total_fetched=0)
    assert m["relevant_postings_count"] == 0
    assert m["compensation"]["stats"] is None
    assert m["confidence_guide"]["demand_and_skills"] == "Low"


if __name__ == "__main__":
    test_dedupe_prefers_salary_copy()
    test_salary_hourly_vs_annual_and_missing()
    test_over_200_postings_and_skill_merge_once_per_posting()
    test_zero_postings_no_crash()
    print("All edge-case tests passed!")
