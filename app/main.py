"""
app/main.py — FastAPI entry-point for the ML UX Evaluation System.

Run with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Load .env before importing services
load_dotenv()

from app.services import inference_service
from app.services.capture_service import capture_single_url
from app.services.recommendation_service import generate_recommendations
from app.services.report_service import generate_markdown_report
from app.services.job_service import create_job, get_job
from app.services.crawler_service import start_v2_crawl_job

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(name)s │ %(message)s")
logger = logging.getLogger(__name__)

# ─── Lifespan: load models once at startup ───────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ML models …")
    try:
        inference_service.load_models()
        logger.info("✅ Models ready.")
    except Exception as exc:
        logger.error("⚠️  Model loading failed: %s", exc)
    yield  # server runs
    logger.info("Server shutting down.")

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="ML UX Evaluation System", version="1.0.0", lifespan=lifespan)

# ─── CORS — required for Chrome extension (chrome-extension:// origin) ───────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Static files (screenshots, CSS, JS, Captures)
app.mount("/static", StaticFiles(directory="app/static"), name="static")
app.mount("/data", StaticFiles(directory="data"), name="data")

# Jinja2 templates
templates = Jinja2Templates(directory="app/templates")


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/admin/retrain-xgb", response_class=HTMLResponse)
async def admin_retrain_xgb(request: Request):
    """
    Retrains the XGBoost model in-process and hot-reloads it.
    Visit http://localhost:8000/admin/retrain-xgb in the browser to trigger.

    WHY IN-PROCESS: On Windows, importing torch/xgboost in a subprocess
    spawned from a terminal causes a Fortran runtime crash (-1073741510).
    Running inside uvicorn's own process works because the DLLs are
    already loaded correctly by the lifespan event.
    """
    import json as _json
    from pathlib import Path as _Path
    import numpy as _np
    import pandas as _pd
    import xgboost as _xgb

    FEATURE_NAMES = [
        "interactive_count", "images_count", "imagesWithoutAlt",
        "linksWithoutText", "wordCount",
    ]
    META_CSV  = _Path("data/labelled/metadata.csv")
    MODEL_OUT = _Path("models/xgb_dom.json")

    log_lines = []
    def log(msg):
        logger.info(msg)
        log_lines.append(msg)

    try:
        meta = _pd.read_csv(META_CSV)
        log(f"✓ Loaded {len(meta)} rows from metadata.csv")

        def _extract(dom_path):
            try:
                data = _json.loads(_Path(dom_path).read_text(encoding="utf-8"))
                dom = data.get("dom", data)
                return [
                    float(dom.get("interactive_count", 0)),
                    float(dom.get("images_count", 0)),
                    float(dom.get("imagesWithoutAlt", 0)),
                    float(dom.get("accessibility", {}).get("linksWithoutText", 0)),
                    float(dom.get("textDensity", {}).get("wordCount", 0)),
                ]
            except Exception:
                return None

        X_raw, y_raw = [], []
        for _, row in meta.iterrows():
            f = _extract(str(row["dom_json"]))
            if f is None:
                continue
            interactive, images, imgs_no_alt, links_no_text, words = f
            # Clamp ratios to [0, 1] — guards against DOM anomalies where
            # linksWithoutText > interactive_count (data quality issue)
            alt_ratio  = max(0.0, min(1.0, (images - imgs_no_alt)        / max(images, 1)))
            link_ratio = max(0.0, min(1.0, (interactive - links_no_text) / max(interactive, 1)))
            content    = min(1.0, words / 500.0)
            label = max(0.05, 0.35 * alt_ratio + 0.35 * link_ratio + 0.30 * content)
            X_raw.append(f)
            y_raw.append(float(label))

        X = _np.array(X_raw, dtype=_np.float32)
        y = _np.array(y_raw, dtype=_np.float32)
        log(f"✓ {len(X)} samples | label std={y.std():.4f} | range [{y.min():.4f}, {y.max():.4f}]")

        if y.std() < 0.005:
            return HTMLResponse("<h2>❌ Labels have zero variance — check DOM JSON paths in metadata.csv</h2>", status_code=500)

        _np.random.seed(42)
        idx = _np.random.permutation(len(X))
        split = int(0.8 * len(X))
        tr_idx, val_idx = idx[:split], idx[split:]
        dtrain = _xgb.DMatrix(X[tr_idx], label=y[tr_idx], feature_names=FEATURE_NAMES)
        dval   = _xgb.DMatrix(X[val_idx], label=y[val_idx], feature_names=FEATURE_NAMES)

        params = {
            "objective": "reg:squarederror", "eval_metric": "rmse",
            "max_depth": 4, "learning_rate": 0.05,
            "subsample": 0.9, "colsample_bytree": 1.0,
            "min_child_weight": 2, "gamma": 0.05, "seed": 42,
        }
        bst = _xgb.train(params, dtrain, num_boost_round=300,
                         evals=[(dtrain, "train"), (dval, "val")],
                         verbose_eval=False)
        log("✓ Training complete")

        y_pred = bst.predict(dval)
        y_val  = y[val_idx]
        ss_res = float(_np.sum((y_val - y_pred) ** 2))
        ss_tot = float(_np.sum((y_val - y_val.mean()) ** 2))
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        log(f"  R²={r2:.4f}  pred_std={y_pred.std():.4f}  range=[{y_pred.min():.4f}, {y_pred.max():.4f}]")

        # Sanity: 4 very different pages
        test = _np.array([
            [5,  0,  0, 0,  50],
            [30, 10, 0, 0, 400],
            [20, 15,15, 5,  10],
            [80, 30, 5, 2, 800],
        ], dtype=_np.float32)
        preds = bst.predict(_xgb.DMatrix(test, feature_names=FEATURE_NAMES))
        log(f"  Sanity scores: {[round(float(p),4) for p in preds]}")

        bst.save_model(str(MODEL_OUT))
        log(f"✓ Model saved to {MODEL_OUT}")

        # Hot-reload into inference_service without restarting uvicorn
        import xgboost as _xgb2
        new_model = _xgb2.Booster()
        new_model.load_model(str(MODEL_OUT))
        inference_service._xgb_model = new_model
        log("✓ Hot-reloaded into inference_service — no restart needed!")

        pred_varied = len(set(round(float(p), 3) for p in preds)) > 1
        status_icon = "✅" if pred_varied else "❌"

        html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
        <title>XGBoost Retrain</title>
        <style>
          body {{ font-family: monospace; background:#0f172a; color:#e2e8f0; padding:40px; }}
          h1 {{ color:#10b981; }} pre {{ background:#1e293b; padding:20px; border-radius:8px; }}
          .ok {{ color:#10b981; }} .bad {{ color:#f43f5e; }}
        </style></head><body>
        <h1>XGBoost Retrain Complete</h1>
        <pre>{'<br>'.join(log_lines)}</pre>
        <p class="{'ok' if pred_varied else 'bad'}">{status_icon} Predictions {'vary — model is differentiating pages ✅' if pred_varied else 'are still constant ❌'}</p>
        <p><a href="/" style="color:#38bdf8;">← Back to Home</a> &nbsp;|&nbsp;
           <a href="/v2" style="color:#38bdf8;">V2 Dashboard →</a></p>
        </body></html>"""
        return HTMLResponse(html)

    except Exception as exc:
        logger.exception("Retrain failed")
        return HTMLResponse(f"<h2>❌ Error: {exc}</h2>", status_code=500)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(request: Request, url: str = Form(...)):
    """
    Full pipeline:
      1. Capture screenshot + DOM
      2. Run CNN + XGBoost inference
      3. Call Gemini for recommendations
      4. Generate Markdown report
      5. Render result page
    """
    # Normalise URL
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    error_msg = None
    capture_result = None
    metrics = {"prob_issue": 0.0, "usability_score": 0.0, "severity": 0.0}
    recommendations = []
    report_md = ""
    session_id = "unknown"
    page_title = ""
    dom_snippet = {}

    try:
        # ── 1. Capture ────────────────────────────────────────────────────────
        logger.info("Capturing URL: %s", url)
        capture_result = await capture_single_url(url)
        session_id = capture_result["session_id"]
        page_title = capture_result.get("page_title", "")

        # Load DOM for context
        with open(capture_result["dom_json_path"], "r", encoding="utf-8") as f:
            dom_snippet = json.load(f)

        # ── 2. Inference ──────────────────────────────────────────────────────
        logger.info("Running inference …")
        metrics = inference_service.run_inference(
            capture_result["image_path"],
            capture_result["dom_json_path"],
        )
        metrics["url"] = url

        # ── 3. Gemini recommendations ─────────────────────────────────────────
        logger.info("Calling Gemini …")
        recommendations = generate_recommendations(metrics, dom_snippet)

        # ── 4. Markdown report ────────────────────────────────────────────────
        report_path, report_md = generate_markdown_report(
            url=url,
            page_title=page_title,
            metrics=metrics,
            recommendations=recommendations,
            session_id=session_id,
        )
        logger.info("Report saved to %s", report_path)

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        error_msg = str(exc)

    # Severity classification
    severity_val = metrics.get("severity", 0)
    if severity_val > 2.0:
        severity_class = "high"
        severity_label = "HIGH"
    elif severity_val > 0.8:
        severity_class = "medium"
        severity_label = "MEDIUM"
    else:
        severity_class = "low"
        severity_label = "LOW"

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "url": url,
            "page_title": page_title,
            "session_id": session_id,
            "screenshot_url": capture_result["screenshot_url"] if capture_result else None,
            "metrics": metrics,
            "recommendations": recommendations,
            "severity_class": severity_class,
            "severity_label": severity_label,
            "report_md": report_md,
            "error": error_msg,
            "dom": dom_snippet,
        },
    )


@app.get("/report/{session_id}", response_class=Response)
async def download_report(session_id: str):
    """Download the Markdown report for a session."""
    report_path = Path("reports") / f"{session_id}_report.md"
    if not report_path.exists():
        return Response(content="Report not found.", status_code=404, media_type="text/plain")

    content = report_path.read_text(encoding="utf-8")
    return Response(
        content=content,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{session_id}_report.md"'},
    )


# ─── Chrome Extension API ─────────────────────────────────────────────────────

@app.post("/api/analyze")
async def api_analyze(payload: dict = Body(...)):
    """
    JSON endpoint for the Chrome extension.

    Accepts:
        screenshot_b64 : base64-encoded PNG/JPEG (with or without data URI prefix)
        dom_json       : DOM feature object extracted by the extension content script
        url            : the page URL (for display / LLM context only)
        page_title     : the page <title>

    Returns JSON with metrics, recommendations, severity, and screenshot_url.
    """
    url        = payload.get("url", "unknown")
    page_title = payload.get("page_title", "")
    dom_json   = payload.get("dom_json", {})
    raw_b64    = payload.get("screenshot_b64", "")

    # Strip data URI prefix if present (e.g. "data:image/jpeg;base64,")
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    session_id   = datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid.uuid4().hex[:6]
    img_filename = f"{session_id}.jpg"
    img_path     = str(Path("app/static/screenshots") / img_filename)
    dom_filename = f"{session_id}_dom.json"
    dom_path     = str(Path("data/captures") / dom_filename)

    # Ensure directories exist
    Path("app/static/screenshots").mkdir(parents=True, exist_ok=True)
    Path("data/captures").mkdir(parents=True, exist_ok=True)

    # Decode and save screenshot
    img_bytes = base64.b64decode(raw_b64)
    with open(img_path, "wb") as f:
        f.write(img_bytes)

    # Save DOM JSON
    with open(dom_path, "w", encoding="utf-8") as f:
        json.dump(dom_json, f, indent=2, ensure_ascii=False)

    # ── Inference ────────────────────────────────────────────────────────────
    metrics = {"prob_issue": 0.0, "usability_score": 0.0, "severity": 0.0}
    recommendations = []
    report_md = ""
    error_msg = None

    try:
        metrics = inference_service.run_inference(img_path, dom_path)
        metrics["url"] = url
    except Exception as exc:
        logger.exception("Inference failed: %s", exc)
        error_msg = str(exc)

    try:
        recommendations = generate_recommendations(metrics, dom_json)
    except Exception as exc:
        logger.exception("Recommendations failed: %s", exc)

    try:
        _, report_md = generate_markdown_report(
            url=url,
            page_title=page_title,
            metrics=metrics,
            recommendations=recommendations,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("Report generation failed: %s", exc)

    # Severity classification
    severity_val = metrics.get("severity", 0)
    if severity_val > 2.0:
        severity_class, severity_label = "high", "HIGH"
    elif severity_val > 0.8:
        severity_class, severity_label = "medium", "MEDIUM"
    else:
        severity_class, severity_label = "low", "LOW"

    return {
        "session_id":      session_id,
        "url":             url,
        "page_title":      page_title,
        "metrics":         metrics,
        "recommendations": recommendations,
        "severity_class":  severity_class,
        "severity_label":  severity_label,
        "screenshot_url":  f"/static/screenshots/{img_filename}",
        "report_md":       report_md,
        "error":           error_msg,
        "dom_json":        dom_json,   # returned so extension result page can show DOM stats
    }


# ─── V2 Endpoints (Multi-Page Crawl) ─────────────────────────────────────────

@app.get("/v2", response_class=HTMLResponse)
async def v2_home(request: Request):
    """Serve the multi-page crawler start UI."""
    return templates.TemplateResponse(request=request, name="v2_index.html")

@app.post("/api/v2/analyze")
async def start_v2_analysis(url: str = Form(...), max_pages: int = Form(10), max_depth: int = Form(2)):
    """Initialize a V2 crawl job and return the job_id."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    job_id = create_job(url, max_pages)
    await start_v2_crawl_job(job_id, url, max_pages, max_depth)
    return {"job_id": job_id, "status": "started"}

@app.get("/api/v2/status/{job_id}")
async def get_job_status(job_id: str):
    """Returns the current state of a V2 multi-page job."""
    job = get_job(job_id)
    if not job:
        return Response(content="Job not found", status_code=404)
    return job

@app.get("/v2/result/{job_id}", response_class=HTMLResponse)
async def v2_result(request: Request, job_id: str):
    """Serve the result dashboard if job is completed."""
    job = get_job(job_id)
    if not job:
        return Response("Job not found", status_code=404)
    return templates.TemplateResponse(request=request, name="v2_result.html", context={"request": request, "job": job})

@app.get("/v2/result/{job_id}/page/{page_index}", response_class=HTMLResponse)
async def v2_page_detail(request: Request, job_id: str, page_index: int):
    """Render a full detail page for a single crawled page."""
    import asyncio

    job = get_job(job_id)
    if not job or page_index >= len(job.get("pages", [])):
        return Response("Page not found", status_code=404)

    page = job["pages"][page_index]

    dom_url = page["assets"].get("dom_json_url", "")
    dom_filename = dom_url.split("/")[-1]
    dom_path = os.path.join("data", "captures", dom_filename)

    dom = {}
    if os.path.exists(dom_path):
        with open(dom_path, "r", encoding="utf-8") as f:
            dom = json.load(f)

    if "recommendations" not in page:
        page["recommendations"] = await asyncio.to_thread(
            generate_recommendations, page.get("metrics", {}), dom
        )

    metrics = page.get("metrics", {})
    severity_val = metrics.get("severity", 0)
    if severity_val > 2.0:
        severity_class, severity_label = "high", "HIGH"
    elif severity_val > 0.8:
        severity_class, severity_label = "medium", "MEDIUM"
    else:
        severity_class, severity_label = "low", "LOW"

    return templates.TemplateResponse(request=request, name="v2_page_detail.html", context={
        "request": request,
        "job_id": job_id,
        "page": page,
        "dom": dom,
        "recommendations": page.get("recommendations", []),
        "severity_class": severity_class,
        "severity_label": severity_label,
    })


@app.get("/api/v2/page_details/{job_id}/{page_index}")
async def v2_page_details(job_id: str, page_index: int):
    import asyncio
    
    job = get_job(job_id)
    if not job or page_index >= len(job.get("pages", [])):
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Not found")
        
    page = job["pages"][page_index]
    
    dom_url = page["assets"].get("dom_json_url", "")
    dom_filename = dom_url.split("/")[-1]
    dom_path = os.path.join("data", "captures", dom_filename)
    
    dom = {}
    if os.path.exists(dom_path):
        with open(dom_path, "r", encoding="utf-8") as f:
            dom = json.load(f)
            
    if "recommendations" not in page:
        page["recommendations"] = await asyncio.to_thread(generate_recommendations, page.get("metrics", {}), dom)
        
    return {
        "metrics": page.get("metrics", {}),
        "dom": dom,
        "recommendations": page.get("recommendations", [])
    }

