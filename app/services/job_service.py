"""
app/services/job_service.py

In-memory job store for V2 multi-page analysis.
"""

import uuid
from typing import Dict, Any

_jobs: Dict[str, Dict[str, Any]] = {}

def create_job(url: str, max_pages: int = 15) -> str:
    job_id = f"job_v2_{uuid.uuid4().hex[:8]}"
    _jobs[job_id] = {
        "job_id": job_id,
        "base_url": url,
        "status": "pending",  # pending, crawling, analyzing, completed, failed
        "progress": {
            "pages_done": 0,
            "total_target": max_pages,
            "current_url": url,
            "message": "Initializing..."
        },
        "overall_metrics": {
            "mean_severity":     0.0,
            "severity_variance": 0.0,
            "website_risk":      0.0,
            "mean_usability":    0.0,
            "final_score":       0.0,
            "grade":             "N/A",
            "pages_analyzed":    0
        },
        "pages": [],
        "worst_performing_pages": [],
        "recommendations": [],
        "error": None
    }
    return job_id

def get_job(job_id: str) -> Dict[str, Any]:
    return _jobs.get(job_id)

def update_job(job_id: str, updates: Dict[str, Any]):
    """Update job at the top level."""
    if job_id in _jobs:
        _jobs[job_id].update(updates)

def update_job_progress(job_id: str, message: str, increment_done: bool = False):
    j = get_job(job_id)
    if j:
        j["progress"]["message"] = message
        if increment_done:
            j["progress"]["pages_done"] += 1

def add_job_page(job_id: str, page_data: dict):
    j = get_job(job_id)
    if j:
        j["pages"].append(page_data)
        j["overall_metrics"]["pages_analyzed"] = len(j["pages"])
