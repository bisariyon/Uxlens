/**
 * result.js — UXLens Result Page
 * Reads the analysis result from chrome.storage.session and renders it.
 */

const loadOverlay   = document.getElementById("loadOverlay");
const errorOverlay  = document.getElementById("errorOverlay");
const errorOverlayMsg = document.getElementById("errorOverlayMsg");
const mainContent   = document.getElementById("mainContent");

// ─── Severity config ──────────────────────────────────────────────────────────
const SEV_CONFIG = {
  high:   { icon: "🔴", label: "HIGH SEVERITY", sub: "Critical usability issues detected — immediate action recommended.", color: "high" },
  medium: { icon: "🟡", label: "MEDIUM SEVERITY", sub: "Notable usability concerns — prioritise these improvements.",     color: "medium" },
  low:    { icon: "🟢", label: "LOW SEVERITY", sub: "Page appears generally usable — minor improvements suggested.",      color: "low" },
};

// ─── Main render ──────────────────────────────────────────────────────────────
async function renderResult() {
  const { uxlensResult } = await chrome.storage.session.get("uxlensResult");

  if (!uxlensResult) {
    loadOverlay.style.display = "none";
    errorOverlay.style.display = "flex";
    return;
  }

  const r = uxlensResult;
  const m = r.metrics || {};
  const sc = r.severity_class || "low";
  const cfg = SEV_CONFIG[sc] || SEV_CONFIG.low;
  const backendUrl = r._backendUrl || "http://localhost:8000";

  document.title = `UXLens — ${r.page_title || r.url || "Report"}`;

  // ── Top bar URL ──
  document.getElementById("topbarUrl").textContent = r.page_title
    ? `${r.page_title} · ${r.url}`
    : r.url || "Unknown page";

  // ── Severity banner ──
  const banner = document.getElementById("severityBanner");
  banner.className = `severity-banner ${cfg.color}`;
  document.getElementById("sevIcon").textContent = cfg.icon;
  const sevTitle = document.getElementById("sevTitle");
  sevTitle.textContent = cfg.label;
  sevTitle.className = cfg.color;
  document.getElementById("sevSub").textContent = r.url
    ? `${cfg.sub} · ${r.url}`
    : cfg.sub;

  // ── Metrics ──
  const probVal   = m.prob_issue     ?? 0;
  const scoreVal  = m.usability_score ?? 0;
  const sevVal    = m.severity        ?? 0;

  document.getElementById("mProb").textContent     = (probVal * 100).toFixed(1) + "%";
  document.getElementById("mScore").textContent    = scoreVal.toFixed(3);
  document.getElementById("mSeverity").textContent = sevVal.toFixed(2);

  // Animate bars (defer to allow paint)
  requestAnimationFrame(() => {
    setTimeout(() => {
      document.getElementById("barProb").style.width  = (probVal * 100).toFixed(1) + "%";
      document.getElementById("barScore").style.width = (scoreVal * 100).toFixed(1) + "%";
      // Severity is not 0-1; cap bar at 5.0 = 100%
      document.getElementById("barSev").style.width   = Math.min(sevVal / 5, 1) * 100 + "%";
    }, 80);
  });

  // ── Screenshot ──
  const imgEl = document.getElementById("screenshotImg");
  const noScreenshot = document.getElementById("noScreenshot");
  if (r.screenshot_url) {
    imgEl.src = `${backendUrl}${r.screenshot_url}`;
    imgEl.style.display = "block";
    noScreenshot.style.display = "none";
    imgEl.onerror = () => { imgEl.style.display = "none"; noScreenshot.style.display = "flex"; };
  }

  // ── Recommendations ──
  const recsList = document.getElementById("recsList");
  const recs = r.recommendations || [];
  if (recs.length === 0) {
    recsList.innerHTML = "<div style='padding:18px;color:var(--muted);font-size:13px'>No recommendations generated.</div>";
  } else {
    recsList.innerHTML = recs.map((rec) => {
      const p = rec.priority || 3;
      return `
        <div class="rec-item">
          <div class="priority-badge priority-${p}">${p}</div>
          <div class="rec-content">
            <div class="rec-type">${esc(rec.issue_type || "")}</div>
            <div class="rec-fix">${esc(rec.fix || "")}</div>
            <div class="rec-why">${esc(rec.explanation || "")}</div>
          </div>
        </div>`;
    }).join("");
  }

  // ── DOM stats ──
  const dom = r.dom_json || {};
  const domStats = [
    { val: dom.interactive_count                              ?? "—", lbl: "Interactive" },
    { val: dom.images_count                                   ?? "—", lbl: "Images" },
    { val: dom.imagesWithoutAlt                               ?? "—", lbl: "No Alt Text" },
    { val: (dom.accessibility  || {}).linksWithoutText        ?? "—", lbl: "Empty Links" },
    { val: (dom.textDensity    || {}).wordCount               ?? "—", lbl: "Word Count" },
    { val: (dom.layout         || {}).totalElements           ?? "—", lbl: "DOM Elements" },
  ];
  document.getElementById("domGrid").innerHTML = domStats.map(
    (s) => `<div class="dom-stat"><div class="dom-stat-val">${s.val}</div><div class="dom-stat-lbl">${s.lbl}</div></div>`
  ).join("");

  // ── Show content ──
  loadOverlay.style.display = "none";
  mainContent.style.display = "block";
}

// ─── Download report ──────────────────────────────────────────────────────────
document.getElementById("downloadBtn").addEventListener("click", async () => {
  const { uxlensResult } = await chrome.storage.session.get("uxlensResult");
  if (!uxlensResult || !uxlensResult.report_md) {
    alert("No report available to download.");
    return;
  }
  const blob = new Blob([uxlensResult.report_md], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `uxlens_${uxlensResult.session_id || "report"}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
});

// ─── Helper ───────────────────────────────────────────────────────────────────
function esc(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ─── Boot ─────────────────────────────────────────────────────────────────────
renderResult().catch((err) => {
  loadOverlay.style.display = "none";
  errorOverlay.style.display = "flex";
  errorOverlayMsg.textContent = "Failed to load result: " + err.message;
});
