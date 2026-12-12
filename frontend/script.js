// --- Config ---------------------------------------------------------

const STORAGE_KEY_TICKETS = "agentproof_ticket_queue";
const STORAGE_KEY_API = "agentproof_api_base";

function readStoredSetting(currentKey, legacyKey) {
  return localStorage.getItem(currentKey) ?? localStorage.getItem(legacyKey);
}

const apiBaseInput = document.getElementById("apiBase");
apiBaseInput.value = readStoredSetting(STORAGE_KEY_API, "ssd_api_base") || apiBaseInput.value;
apiBaseInput.addEventListener("change", () => {
  localStorage.setItem(STORAGE_KEY_API, apiBaseInput.value.trim());
  checkHealth();
});

function apiBase() {
  return apiBaseInput.value.trim().replace(/\/+$/, "");
}

// A small fixed palette; categories are mapped to it deterministically
// so any label the model returns still gets a consistent, distinct color.
const BADGE_PALETTE = [
  { bg: "rgba(232,163,61,0.15)", fg: "#B9791E" },   // amber
  { bg: "rgba(74,111,165,0.15)", fg: "#4A6FA5" },   // blue
  { bg: "rgba(193,68,60,0.15)",  fg: "#C1443C" },   // red
  { bg: "rgba(76,154,106,0.15)", fg: "#4C9A6A" },   // green
  { bg: "rgba(122,107,168,0.15)",fg: "#7A6BA8" },   // violet
  { bg: "rgba(91,100,114,0.15)", fg: "#5B6472" },   // slate
];

function colorForCategory(label) {
  let hash = 0;
  for (let i = 0; i < label.length; i++) hash = (hash * 31 + label.charCodeAt(i)) >>> 0;
  return BADGE_PALETTE[hash % BADGE_PALETTE.length];
}

// --- Health check -----------------------------------------------------

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

async function checkHealth() {
  statusDot.className = "status-dot";
  statusText.textContent = "Checking backend…";
  try {
    const res = await fetch(`${apiBase()}/health`, { method: "GET" });
    if (!res.ok) throw new Error("not ok");
    statusDot.className = "status-dot ok";
    statusText.textContent = "Backend connected";
  } catch (err) {
    statusDot.className = "status-dot down";
    statusText.textContent = "Backend unreachable";
  }
}

checkHealth();
setInterval(checkHealth, 15000);

// --- Ticket queue state ------------------------------------------------

let tickets = JSON.parse(readStoredSetting(STORAGE_KEY_TICKETS, "ssd_ticket_queue") || "[]");

const queueEl = document.getElementById("queue");
const emptyState = document.getElementById("emptyState");
const queueCount = document.getElementById("queueCount");
const stubTemplate = document.getElementById("stubTemplate");
const clearBtn = document.getElementById("clearBtn");

function saveTickets() {
  localStorage.setItem(STORAGE_KEY_TICKETS, JSON.stringify(tickets));
}

function renderQueue() {
  queueEl.querySelectorAll(".stub").forEach((el) => el.remove());
  emptyState.hidden = tickets.length > 0;
  queueCount.textContent = `${tickets.length} ticket${tickets.length === 1 ? "" : "s"}`;

  tickets.forEach((t) => {
    const node = stubTemplate.content.cloneNode(true);
    node.querySelector(".stub-id").textContent = `#${t.id}`;
    node.querySelector(".stub-time").textContent = t.time;
    node.querySelector(".stub-text").textContent = t.text;

    const badge = node.querySelector(".stub-badge");
    badge.textContent = t.category;
    const c = colorForCategory(t.category);
    badge.style.background = c.bg;
    badge.style.color = c.fg;

    node.querySelector(".stub-conf").textContent =
      t.confidence != null ? `${Math.round(t.confidence * 100)}% confidence` : "";

    queueEl.appendChild(node);
  });
}

clearBtn.addEventListener("click", () => {
  tickets = [];
  saveTickets();
  renderQueue();
});

renderQueue();

// --- Submit form --------------------------------------------------------

const form = document.getElementById("ticketForm");
const textarea = document.getElementById("ticketText");
const charCount = document.getElementById("charCount");
const submitBtn = document.getElementById("submitBtn");
const submitLabel = document.getElementById("submitLabel");
const resultEl = document.getElementById("result");
const stampLabel = document.getElementById("stampLabel");
const confidenceWrap = document.getElementById("confidenceWrap");
const confidenceFill = document.getElementById("confidenceFill");
const confidenceLabel = document.getElementById("confidenceLabel");
const errorMsg = document.getElementById("errorMsg");

textarea.addEventListener("input", () => {
  charCount.textContent = `${textarea.value.length} / 1000`;
});

let nextId = tickets.length ? Math.max(...tickets.map((t) => t.id)) + 1 : 1001;

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = textarea.value.trim();
  if (!text) return;

  errorMsg.hidden = true;
  resultEl.hidden = true;
  submitBtn.disabled = true;
  submitLabel.textContent = "Stamping…";

  try {
    const res = await fetch(`${apiBase()}/tickets`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Server responded ${res.status}: ${body}`);
    }

    const data = await res.json();
    const category = data.predicted_category || data.category || "unknown";
    // Optional: support either a single confidence float or a probabilities map.
    let confidence = typeof data.confidence === "number" ? data.confidence : null;
    if (confidence == null && data.probabilities && typeof data.probabilities === "object") {
      confidence = Math.max(...Object.values(data.probabilities));
    }

    // Show the stamp
    stampLabel.textContent = category;
    resultEl.hidden = false;
    // restart the stamp animation
    const stamp = document.getElementById("stamp");
    stamp.style.animation = "none";
    void stamp.offsetWidth;
    stamp.style.animation = "";

    if (confidence != null) {
      confidenceWrap.hidden = false;
      confidenceFill.style.width = `${Math.round(confidence * 100)}%`;
      confidenceLabel.textContent = `${Math.round(confidence * 100)}% confidence`;
    } else {
      confidenceWrap.hidden = true;
    }

    // Add to queue
    tickets.unshift({
      id: nextId++,
      text,
      category,
      confidence,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    saveTickets();
    renderQueue();

    textarea.value = "";
    charCount.textContent = "0 / 1000";
  } catch (err) {
    errorMsg.hidden = false;
    errorMsg.textContent = `Could not classify ticket — ${err.message}. Check that the API base URL is correct and the FastAPI server is running with CORS enabled.`;
  } finally {
    submitBtn.disabled = false;
    submitLabel.textContent = "Classify ticket";
  }
});
