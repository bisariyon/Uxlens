/**
 * popup.js — UXLens Popup Logic
 */

// ─── DOM refs ─────────────────────────────────────────────────────────────────
const backendInput  = document.getElementById("backendUrl");
const analyzeBtn    = document.getElementById("analyzeBtn");
const loadingState  = document.getElementById("loadingState");
const resultState   = document.getElementById("resultState");
const errorState    = document.getElementById("errorState");
const errorMsg      = document.getElementById("errorMsg");
const retryBtn      = document.getElementById("retryBtn");
const viewReportBtn = document.getElementById("viewReportBtn");
const statusDot     = document.getElementById("statusDot");
const statusText    = document.getElementById("statusText");
const step1Sub      = document.getElementById("step1Sub");

const DEFAULT_BACKEND = "https://shakya2301-uxlens.hf.space";

const STEPS = ["step1", "step2", "step3", "step4"];

// ─── Advanced toggle ──────────────────────────────────────────────────────────
document.getElementById("advancedToggle").addEventListener("click", () => {
  document.getElementById("advancedPanel").classList.toggle("open");
  document.getElementById("chevron").classList.toggle("open");
});

// ─── Persist backend URL ──────────────────────────────────────────────────────
// If user previously saved a custom URL, restore it; otherwise leave empty
chrome.storage.local.get("backendUrl", ({ backendUrl }) => {
  if (backendUrl) backendInput.value = backendUrl;
  checkBackendHealth(getBackendUrl());
});

backendInput.addEventListener("change", () => {
  const val = backendInput.value.trim();
  if (val) {
    chrome.storage.local.set({ backendUrl: val });
  } else {
    chrome.storage.local.remove("backendUrl");
  }
  checkBackendHealth(getBackendUrl());
});

// Helper: return the effective backend URL (input value or default)
function getBackendUrl() {
  const val = backendInput.value.trim().replace(/\/$/, "");
  return val || DEFAULT_BACKEND;
}

// ─── Health check ─────────────────────────────────────────────────────────────
async function checkBackendHealth(url) {
  try {
    const r = await fetch(url + "/docs", { method: "HEAD", signal: AbortSignal.timeout(3000) });
    setStatus(r.ok || r.status === 404, url); // FastAPI /docs may 200 or 404 but server is up
  } catch {
    setStatus(false, url);
  }
}

function setStatus(online, url) {
  statusDot.className = "dot" + (online ? "" : " offline");
  statusText.textContent = online ? "Backend online" : "Backend offline";
}

// ─── Step helpers ─────────────────────────────────────────────────────────────
function resetSteps() {
  STEPS.forEach((id) => {
    const el = document.getElementById(id);
    el.classList.remove("active", "done");
  });
}

function activateStep(n) {
  // n is 1-indexed
  STEPS.forEach((id, i) => {
    const el = document.getElementById(id);
    if (i + 1 < n) { el.classList.remove("active"); el.classList.add("done"); el.querySelector(".step-icon").textContent = "✓"; }
    else if (i + 1 === n) { el.classList.add("active"); el.classList.remove("done"); }
    else { el.classList.remove("active", "done"); }
  });
}

// ─── Poll progress from storage while loading ─────────────────────────────────
let progressPoller = null;

function startProgressPolling() {
  progressPoller = setInterval(async () => {
    const { uxlensProgress } = await chrome.storage.session.get("uxlensProgress");
    if (uxlensProgress && uxlensProgress.step) {
      activateStep(uxlensProgress.step);
      if (uxlensProgress.label) step1Sub.textContent = uxlensProgress.label;
    }
  }, 400);
}

function stopProgressPolling() {
  if (progressPoller) { clearInterval(progressPoller); progressPoller = null; }
}

// ─── UI state switchers ───────────────────────────────────────────────────────
function showLoading() {
  loadingState.style.display  = "block";
  resultState.style.display   = "none";
  errorState.style.display    = "none";
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span class="spinner"></span> Analyzing…';
  resetSteps();
  activateStep(1);
  startProgressPolling();
}

function showResult(result) {
  stopProgressPolling();
  loadingState.style.display = "none";
  resultState.style.display  = "block";
  errorState.style.display   = "none";
  analyzeBtn.disabled = false;
  analyzeBtn.innerHTML = '<svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg> Analyze This Page';

  // Severity badge
  const badge = document.getElementById("severityBadge");
  const sc = result.severity_class || "low";
  badge.className = `severity-badge ${sc}`;
  const icons = { high: "🔴", medium: "🟡", low: "🟢" };
  badge.textContent = `${icons[sc] || "●"} ${result.severity_label || sc.toUpperCase()} SEVERITY`;

  // Page info
  const pi = document.getElementById("pageInfo");
  pi.textContent = result.page_title ? `${result.page_title} — ${result.url}` : result.url;
  pi.title = result.url;

  // Metrics
  const m = result.metrics || {};
  document.getElementById("mProb").textContent     = m.prob_issue     != null ? (m.prob_issue * 100).toFixed(1) + "%" : "—";
  document.getElementById("mScore").textContent    = m.usability_score != null ? m.usability_score.toFixed(3) : "—";
  document.getElementById("mSeverity").textContent = m.severity        != null ? m.severity.toFixed(2) : "—";
}

function showError(msg) {
  stopProgressPolling();
  loadingState.style.display = "none";
  resultState.style.display  = "none";
  errorState.style.display   = "block";
  analyzeBtn.disabled = false;
  analyzeBtn.innerHTML = '<svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg> Analyze This Page';
  errorMsg.textContent = msg;
}

// ─── Restore last result on popup open ───────────────────────────────────────
chrome.storage.session.get(["uxlensResult", "uxlensProgress"]).then(({ uxlensResult, uxlensProgress }) => {
  if (uxlensProgress && uxlensProgress.step) {
    // Analysis still in progress (popup was closed and reopened)
    showLoading();
    activateStep(uxlensProgress.step);
  } else if (uxlensResult) {
    showResult(uxlensResult);
  }
});

// ─── Analyze button ───────────────────────────────────────────────────────────
analyzeBtn.addEventListener("click", async () => {
  const backendUrl = getBackendUrl();
  await chrome.storage.session.remove(["uxlensResult", "uxlensProgress"]);

  showLoading();

  chrome.runtime.sendMessage({ action: "startCapture", backendUrl }, (response) => {
    if (chrome.runtime.lastError) {
      showError("Extension error: " + chrome.runtime.lastError.message);
      return;
    }
    if (response && response.success) {
      showResult(response.result);
    } else {
      showError(response?.error || "Analysis failed. Is the backend running?");
    }
  });
});

// ─── Retry button ─────────────────────────────────────────────────────────────
retryBtn.addEventListener("click", () => {
  errorState.style.display = "none";
  analyzeBtn.click();
});

// ─── View Full Report button ──────────────────────────────────────────────────
viewReportBtn.addEventListener("click", async () => {
  // Open result.html as a new tab; it reads uxlensResult from session storage
  const url = chrome.runtime.getURL("result.html");
  await chrome.tabs.create({ url });
});
