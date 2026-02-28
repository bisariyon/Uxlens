"""
app/services/crawler_service.py

V2 BFS Crawler for multi-page UX evaluation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import numpy as np
from playwright.sync_api import sync_playwright

from app.services.capture_service import (
    DOM_DIR,
    SCREENSHOTS_DIR,
    _capture_fullpage_sync,
    _extract_dom_sync,
    _setup_page_sync,
)
from app.services.inference_service import run_inference
from app.services.job_service import add_job_page, get_job, update_job, update_job_progress
from app.services.recommendation_service import _groq, _fallback_recommendations

logger = logging.getLogger(__name__)

_crawler_executor = ThreadPoolExecutor(max_workers=2)

def _normalize_url(url: str, base_url: str) -> str | None:
    try:
        joined = urljoin(base_url, url)
        # Remove fragments
        joined, _ = urldefrag(joined)
        # Ignore non-http
        if not joined.startswith(("http://", "https://")):
            return None
        
        o_base = urlparse(base_url)
        o_joined = urlparse(joined)
        
        # Must be same domain
        if o_base.netloc != o_joined.netloc:
            return None
        
        # Remove trailing slash unless it's just '/'
        if joined.endswith("/") and len(joined) > len(o_joined.scheme) + len(o_joined.netloc) + 4:
            joined = joined[:-1]
            
        return joined
    except Exception:
        return None

def _extract_links_sync(page) -> list[str]:
    try:
        return page.evaluate("""
            () => Array.from(document.querySelectorAll('a'))
                .map(a => a.href)
                .filter(h => h && h.trim() !== '')
        """)
    except Exception as e:
        logger.error(f"Error extracting links: {e}")
        return []

def _generate_site_recommendations(overall_metrics: dict, worst_pages: list) -> list[dict]:
    """Uses LLM to generate site-wide recommendations based on overall job metrics."""
    if _groq is None:
        return _fallback_recommendations({})
        
    prompt = f"""You are a senior UX/accessibility expert reviewing an automated V2 Multi-Page audit of a website.

Overall Site Metrics:
- Website Usability Score (XGBoost): {overall_metrics.get('website_usability', 0):.2f} (higher = better)
- Severity Index (CNN+XGBoost): {overall_metrics.get('website_severity', 0):.2f} (higher = more urgent)
- Consistency Penalty (Variance): {overall_metrics.get('consistency_penalty', 0):.2f}
- Final Score: {overall_metrics.get('final_score', 0):.2f} (Grade: {overall_metrics.get('grade', 'N/A')})
- Pages Analyzed: {overall_metrics.get('pages_analyzed', 0)}

Worst Performing Pages (Requires Attention):
"""
    for idx, p in enumerate(worst_pages[:3]):
        prompt += f"{idx+1}. {p['url']} (Severity: {p['metrics']['severity']:.2f}, Usability: {p['metrics']['usability_score']:.2f})\n"

    prompt += """
Based on these holistic site-wide metrics and the worst pages, return a JSON array of 4-6 actionable site-wide recommendations.
Each element must have these exact keys:
  "issue_type"   : category (e.g. "Site Navigation", "Consistency", "Accessibility")
  "priority"     : integer 1 (critical), 2 (important), or 3 (minor)
  "fix"          : concrete, actionable change for the developers/designers
  "explanation"  : why this matters for the overall user journey
Order by priority ascending. Only output the JSON array, nothing else!"""

    try:
        response = _groq.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a top UX expert. Output valid JSON array ONLY."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1024
        )
        import re
        text = response.choices[0].message.content.strip()
        text = re.sub(r"^```[a-z]*\n?", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n?```$", "", text, flags=re.MULTILINE)
        parsed = json.loads(text.strip())
        if isinstance(parsed, list):
            return parsed
        for val in parsed.values():
            if isinstance(val, list): return val
    except Exception as exc:
        logger.error(f"Global LLM failed: {exc}")
    
    return [
       {"issue_type": "Consistency", "priority": 1, "fix": "Ensure all pages share the same UI patterns.", "explanation": "Consistency reduces cognitive load."},
       {"issue_type": "Accessibility", "priority": 2, "fix": "Audit poor pages for missing aria-labels and alt text.", "explanation": "Critical for screen readers."}
    ]


def _run_crawler_job_sync(job_id: str, start_url: str, max_pages: int, max_depth: int):
    logger.info(f"Starting BFS crawl for job: {job_id} at {start_url}")
    update_job_progress(job_id, f"Initializing BFS crawl for {start_url}...")
    
    visited = set()
    # queue stores (url, depth)
    queue = deque([(start_url, 0)])
    
    analyzed_pages = []
    
    try:
        with sync_playwright() as p:
            # Memory saving for headless crawl
            browser = p.chromium.launch(
                headless=True,
                args=["--disable-dev-shm-usage", "--no-sandbox", "--disable-gpu"]
            )
            # Use one context to share cache and logic
            context = browser.new_context(viewport={"width": 1366, "height": 900})
            
            while queue and len(analyzed_pages) < max_pages:
                current_url, current_depth = queue.popleft()
                
                # Double-check visited due to concurrent or queued additions
                norm_current = _normalize_url(current_url, start_url)
                if not norm_current or norm_current in visited:
                    continue
                    
                visited.add(norm_current)
                update_job_progress(job_id, f"Crawling depth {current_depth}: {current_url}...")
                
                job = get_job(job_id)
                if not job or job.get("status") == "failed":
                    break # Abort signal
                
                page = context.new_page()
                try:
                    _setup_page_sync(page)
                    page.goto(current_url, wait_until="networkidle", timeout=30_000)
                    time.sleep(1.0) # Let SPA settle
                    
                    # 1. Capture links for BFS if we haven't hit max depth
                    if current_depth < max_depth:
                        links = _extract_links_sync(page)
                        for link in links:
                            nl = _normalize_url(link, start_url)
                            if nl and nl not in visited:
                                queue.append((nl, current_depth + 1))
                                
                    # 2. Extract DOM
                    dom = _extract_dom_sync(page)
                    session_id = f"v2_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:4]}"
                    img_filename = f"{session_id}.png"
                    dom_filename = f"{session_id}_dom.json"
                    img_path = str(SCREENSHOTS_DIR / img_filename)
                    dom_path = str(DOM_DIR / dom_filename)
                    
                    with open(dom_path, "w", encoding="utf-8") as f:
                        json.dump(dom, f, indent=2, ensure_ascii=False)
                        
                    # 3. Capture Screenshot
                    _capture_fullpage_sync(page, img_path)
                    
                    # 4. Run ML Inference for this page
                    update_job_progress(job_id, f"Running ML pipeline for {current_url}...")
                    metrics = run_inference(img_path, dom_path)
                    
                    # Save results
                    page_result = {
                        "url": current_url,
                        "depth": current_depth,
                        "metrics": metrics,
                        "assets": {
                            "screenshot_url": f"/static/screenshots/{img_filename}",
                            "dom_json_url": f"/static/doms/{dom_filename}"  # Needs static mount logic update if doms folder used, we can just use paths
                        }
                    }
                    analyzed_pages.append(page_result)
                    add_job_page(job_id, page_result)
                    update_job_progress(job_id, f"Analyzed {current_url}", increment_done=True)
                    
                except Exception as e:
                    logger.warning(f"Failed to analyze {current_url}: {e}")
                finally:
                    page.close()
            
            browser.close()
            
        # All pages analyzed -> Evaluate Website-Level Metrics
        update_job_progress(job_id, "Aggregating website metrics...")
        
        if not analyzed_pages:
            update_job(job_id, {"status": "failed", "error": "No pages successfully analyzed."})
            return
            
        usability_scores = [p["metrics"]["usability_score"] for p in analyzed_pages]
        severity_scores  = [p["metrics"]["severity"]       for p in analyzed_pages]

        # ── Severity-based aggregation (hybrid CNN + XGBoost) ───────────────
        # 1. Mean severity: average UX risk across all crawled pages
        mean_severity = float(np.mean(severity_scores))

        # 2. Severity variance: SAMPLE standard deviation (ddof=1, i.e. N−1 denominator).
        #    Using the Bessel-corrected estimator is statistically correct when working
        #    with a sample drawn from the broader population of all possible pages.
        #    A site that is wildly inconsistent in UX risk is penalised more than one
        #    that is uniformly mediocre — because unpredictability is itself a UX failure.
        severity_variance = (
            float(np.std(severity_scores, ddof=1)) if len(severity_scores) > 1 else 0.0
        )

        # 3. Composite website risk (weighted).
        #    Mean severity contributes fully (weight=1.0) as it is the primary signal.
        #    Variance penalty is weighted at 0.5 — inconsistency matters, but average
        #    risk should dominate. This prevents a single outlier page from unfairly
        #    collapsing the score of an otherwise good site.
        #    website_risk = μ_sev + 0.5 × σ_sev
        website_risk = mean_severity + 0.5 * severity_variance

        # 4. Normalised final score ∈ (0, 1] via monotone inversion.
        #    final_score = 1 / (1 + website_risk)
        #    → Approaches 1 for near-zero risk, approaches 0 for very high risk.
        final_score = float(1.0 / (1.0 + website_risk))

        # 5. Mean usability retained as an informational (non-grading) metric
        mean_usability = float(np.mean(usability_scores))

        # ── Grading thresholds ──────────────────────────────────────────────
        # Thresholds calibrated using the inverse risk curve f(r) = 1/(1+r)
        # under simulated severity distributions (μ±σ sweep across [0, 5]).
        #   final_score ≥ 0.75  → A  (website_risk ≤ 0.33 — low risk)
        #   final_score ≥ 0.55  → B  (website_risk ≤ 0.82 — moderate risk)
        #   final_score ≥ 0.35  → C  (website_risk ≤ 1.86 — elevated risk)
        #   final_score <  0.35 → D  (website_risk >  1.86 — critical risk)
        grade = "D"
        if   final_score >= 0.75: grade = "A"
        elif final_score >= 0.55: grade = "B"
        elif final_score >= 0.35: grade = "C"

        overall_metrics = {
            "mean_severity":     round(mean_severity,    4),
            "severity_variance": round(severity_variance, 4),
            "website_risk":      round(website_risk,     4),
            "mean_usability":    round(mean_usability,   4),
            "final_score":       round(final_score,      4),
            "grade":             grade,
            "pages_analyzed":    len(analyzed_pages),
        }
        
        # Sort to find worst pages (Highest severity)
        worst_pages = sorted(analyzed_pages, key=lambda x: x["metrics"]["severity"], reverse=True)
        
        update_job_progress(job_id, "Generating site-wide AI recommendations...")
        recommendations = _generate_site_recommendations(overall_metrics, worst_pages)
        
        update_job(job_id, {
            "status": "completed",
            "overall_metrics": overall_metrics,
            "worst_performing_pages": worst_pages[:5],
            "recommendations": recommendations
        })
        logger.info(f"Job {job_id} completed successfully.")

    except Exception as e:
        logger.exception(f"Crawler job {job_id} failed!")
        update_job(job_id, {"status": "failed", "error": str(e)})


async def start_v2_crawl_job(job_id: str, start_url: str, max_pages: int = 15, max_depth: int = 2):
    """Kicks off the sync crawler inside the thread pool executor."""
    loop = asyncio.get_event_loop()
    loop.run_in_executor(_crawler_executor, _run_crawler_job_sync, job_id, start_url, max_pages, max_depth)
