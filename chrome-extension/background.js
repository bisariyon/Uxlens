/**
 * background.js — UXLens Service Worker (Manifest V3)
 *
 * Handles the full capture pipeline:
 *   1. Get page dimensions from active tab
 *   2. Scroll-and-capture tiles via chrome.tabs.captureVisibleTab()
 *   3. Stitch tiles with OffscreenCanvas → single full-page JPEG
 *   4. Extract DOM JSON via chrome.scripting.executeScript()
 *   5. POST { screenshot_b64, dom_json, url, page_title } to FastAPI backend
 *   6. Store result in chrome.storage.session → notify popup
 */

const MAX_HEIGHT = 8000; // px — kept for reference, no longer used in capture loop

// ─── Utilities ───────────────────────────────────────────────────────────────

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 8192;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode.apply(null, chunk);
  }
  return btoa(binary);
}


// ─── DOM Extraction (injected into the active tab) ───────────────────────────
// This function is serialised and executed inside the target page.
// It mirrors the logic in capture_service.py _extract_dom_sync().

function extractDomInPage() {
  try {
    function compactText(s, n = 120) {
      return s ? s.trim().replace(/\s+/g, " ").slice(0, n) : null;
    }

    const headings = Array.from(document.querySelectorAll("h1,h2,h3,h4"))
      .slice(0, 30)
      .map((h) => {
        const s = window.getComputedStyle(h);
        return { tag: h.tagName, text: compactText(h.textContent, 120), fontSize: s.fontSize };
      });

    const interactiveSels = ["a", "button", "input", "textarea", "select", "label"];
    const perSel = Math.max(1, Math.ceil(80 / interactiveSels.length));
    const interactive = [];
    interactiveSels.forEach((sel) => {
      Array.from(document.querySelectorAll(sel))
        .slice(0, perSel)
        .forEach((el) => {
          try {
            const r = el.getBoundingClientRect();
            const style = window.getComputedStyle(el);
            interactive.push({
              tag: el.tagName,
              id: el.id || null,
              text: compactText(el.textContent, 80),
              visible: r.width > 0 && r.height > 0 && style.display !== "none",
              x: Math.round(r.x), y: Math.round(r.y),
              width: Math.round(r.width), height: Math.round(r.height),
              aria: {
                label: el.getAttribute("aria-label") || null,
                hidden: el.getAttribute("aria-hidden") || null,
              },
            });
          } catch (_) {}
        });
    });

    const forms = Array.from(document.querySelectorAll("form"))
      .slice(0, 20)
      .map((f) => ({
        action: f.getAttribute("action") || null,
        method: (f.getAttribute("method") || "get").toLowerCase(),
        input_count: f.querySelectorAll("input,textarea,select").length,
      }));

    const imgs = Array.from(document.querySelectorAll("img")).slice(0, 200);
    const imagesWithoutAlt = imgs.filter((i) => !i.getAttribute("alt")).length;

    const totalElements = document.querySelectorAll("*").length;
    const flexContainers = document.querySelectorAll('[style*="display: flex"],[class*="flex"]').length;
    const gridContainers = document.querySelectorAll('[style*="display: grid"],[class*="grid"]').length;

    const links = Array.from(document.querySelectorAll("a"));
    const linksWithoutText = links.filter(
      (a) => !(a.textContent && a.textContent.trim()) && !a.getAttribute("aria-label")
    ).length;

    const bodyText = document.body.innerText || "";
    const wordCount = bodyText.split(/\s+/).filter(Boolean).length;

    const domStruct = Array.from(
      document.querySelectorAll("main,header,nav,footer,section,article,h1,h2,h3")
    )
      .slice(0, 80)
      .map((e) => e.tagName + (e.id || "") + Array.from(e.classList).slice(0, 3).join(""))
      .join("");
    const domHash = btoa(unescape(encodeURIComponent(domStruct))).slice(0, 32);

    return {
      timestamp: new Date().toISOString(),
      url: location.href,
      title: document.title,
      viewport: { width: window.innerWidth, height: window.innerHeight },
      headings,
      interactive_count: interactive.length,
      interactive: interactive.slice(0, 80),
      forms,
      images_count: imgs.length,
      imagesWithoutAlt,
      layout: { totalElements, flexContainers, gridContainers },
      accessibility: { linksWithoutText },
      textDensity: { totalTextLength: bodyText.length, wordCount },
      domStructureHash: domHash,
    };
  } catch (e) {
    return {
      error: "dom extraction failed: " + (e && e.message),
      timestamp: new Date().toISOString(),
      domStructureHash: "error",
    };
  }
}

// ─── Progress helper ─────────────────────────────────────────────────────────

async function setProgress(step, label) {
  await chrome.storage.session.set({
    uxlensProgress: { step, label, timestamp: Date.now() },
  });
}

// ─── Main capture pipeline ───────────────────────────────────────────────────

async function captureAndAnalyze(backendUrl) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const tabId = tab.id;
  const windowId = tab.windowId;

  // ── 1. Page dimensions ────────────────────────────────────────────────────
  await setProgress(1, "Reading page dimensions…");

  const [{ result: dims }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => ({
      scrollHeight: document.documentElement.scrollHeight,
      viewportHeight: window.innerHeight,
      viewportWidth: window.innerWidth,
      url: location.href,
      title: document.title,
    }),
  });

  const totalHeight = Math.min(dims.scrollHeight, MAX_HEIGHT);

  // Scroll to top before starting
  await chrome.scripting.executeScript({
    target: { tabId },
    func: () => window.scrollTo(0, 0),
  });
  await sleep(400);

  // ── 2. Scroll to top, wait for paint, take ONE screenshot ─────────────────
  // Single captureVisibleTab call — no loop, no quota errors.
  await setProgress(1, "Capturing screenshot…");

  await chrome.scripting.executeScript({
    target: { tabId },
    func: () => window.scrollTo(0, 0),
  });
  await sleep(600); // let page settle after scroll

  const screenshotDataUrl = await chrome.tabs.captureVisibleTab(
    windowId,
    { format: "jpeg", quality: 90 }
  );

  // Convert data URL → base64 string (strip the prefix)
  const screenshotB64 = screenshotDataUrl;  // backend strips the prefix itself

  // ── 3. Extract DOM JSON ───────────────────────────────────────────────────
  await setProgress(2, "Extracting DOM structure…");
  const [{ result: domJson }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: extractDomInPage,
  });

  // ── 5. POST to backend ────────────────────────────────────────────────────
  await setProgress(3, "Running ML analysis…");

  const response = await fetch(`${backendUrl}/api/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      screenshot_b64: screenshotB64,
      dom_json: domJson,
      url: dims.url,
      page_title: dims.title,
    }),
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(`Backend returned ${response.status}: ${errText.slice(0, 200)}`);
  }

  await setProgress(4, "Generating recommendations…");
  const result = await response.json();

  // Attach the backend base URL so result page can build full screenshot URL
  result._backendUrl = backendUrl;
  return result;
}

// ─── Message listener ─────────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.action !== "startCapture") return false;

  captureAndAnalyze(msg.backendUrl)
    .then((result) => {
      chrome.storage.session.set({ uxlensResult: result, uxlensProgress: null });
      sendResponse({ success: true, result });
    })
    .catch((err) => {
      chrome.storage.session.set({ uxlensProgress: null });
      sendResponse({ success: false, error: err.message });
    });

  return true; // keep message channel open for async response
});
