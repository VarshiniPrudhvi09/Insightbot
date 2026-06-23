const API_BASE = "http://localhost:8000";

// Redirect to login if not authenticated
if (!sessionStorage.getItem("insightbot_user")) {
  window.location.href = "/login";
}

const form        = document.getElementById("searchForm");
const queryInput  = document.getElementById("queryInput");
const sendBtn     = document.getElementById("sendBtn");
const messages    = document.getElementById("messages");
const welcome     = document.getElementById("welcome");
const newChatBtn  = document.getElementById("newChatBtn");
const historyList = document.getElementById("historyList");
const logsPanel      = document.getElementById("logsPanel");
const logsContent    = document.getElementById("logsContent");
const logsToggleBtn  = document.getElementById("logsToggleBtn");
const logsCloseBtn   = document.getElementById("logsCloseBtn");

let isLoading = false;
let isFirstMessage = true;
let conversationHistory = [];  // stores {role, content} pairs for context

// ── Logs panel toggle ─────────────────────────────────────
function fitLogsContent() {
  const panelRect  = logsPanel.getBoundingClientRect();
  const headerRect = logsPanel.querySelector(".logs-panel-header").getBoundingClientRect();
  logsContent.style.height = (panelRect.height - headerRect.height) + "px";
}

logsToggleBtn.addEventListener("click", () => {
  logsPanel.classList.toggle("open");
  logsToggleBtn.classList.toggle("active");
  if (logsPanel.classList.contains("open")) {
    requestAnimationFrame(fitLogsContent);
  }
});

logsCloseBtn.addEventListener("click", () => {
  logsPanel.classList.remove("open");
  logsToggleBtn.classList.remove("active");
});

window.addEventListener("resize", () => {
  if (logsPanel.classList.contains("open")) fitLogsContent();
});


// Enable/disable send button based on input
queryInput.addEventListener("input", () => {
  sendBtn.disabled = queryInput.value.trim() === "" || isLoading;
});

// Submit on Enter key (Shift+Enter for newline)
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) form.dispatchEvent(new Event("submit"));
  }
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (!query || isLoading) return;

  hideWelcome();
  appendUserMessage(query);
  queryInput.value = "";
  sendBtn.disabled = true;

  const typingEl = appendTypingIndicator();
  isLoading = true;

  try {
    const response = await fetch(`${API_BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, history: conversationHistory }),
    });

    typingEl.remove();

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Server error: ${response.status}`);
    }

    const data = await response.json();

    if (data.source === "Clarify") {
      appendClarifyMessage(query, data.answer, data.logs || []);
    } else {
      appendAgentMessage(data.answer, data.citations || [], data.evaluation || null, data.source || "Web Search");
      appendLogGroup(query, data.logs || []);
    }

    // Save this turn to conversation history for follow-up context
    conversationHistory.push({ role: "user",      content: query });
    conversationHistory.push({ role: "assistant", content: data.answer });

    // Only add the first query of a conversation to the sidebar
    if (isFirstMessage) {
      addToSidebar(query);
      isFirstMessage = false;
    }

  } catch (error) {
    typingEl.remove();
    appendErrorMessage(error.message);
  } finally {
    isLoading = false;
    sendBtn.disabled = queryInput.value.trim() === "";
    scrollToBottom();
  }
});

newChatBtn.addEventListener("click", () => {
  messages.innerHTML = "";
  messages.appendChild(welcome);
  welcome.style.display = "flex";
  isFirstMessage = true;
  conversationHistory = [];  // clear history for new conversation

  // Remove active state from all sidebar items
  document.querySelectorAll(".history-item").forEach(el => el.classList.remove("active"));
});


// ── DOM helpers ──────────────────────────────────────────────

function hideWelcome() {
  welcome.style.display = "none";
}

function appendUserMessage(text) {
  const row = document.createElement("div");
  row.className = "message-row user-row";
  row.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
  messages.appendChild(row);
  scrollToBottom();
}

function appendAgentMessage(text, citations = [], evaluation = null, source = "Web Search") {
  // Build citations HTML if any sources were returned
  let citationsHtml = "";
  if (citations.length > 0) {
    const links = citations.map(c => {
      const isKb = c.url.includes("/api/documents/");
      const icon = isKb ? "📄 " : "";
      const cls  = isKb ? "citation-link kb-doc" : "citation-link";
      return `<a class="${cls}" href="${escapeHtml(c.url)}" target="_blank" rel="noopener"><span class="citation-dot"></span>${icon}${escapeHtml(c.title)}</a>`;
    }).join("");

    citationsHtml = `
      <div class="citations">
        <div class="citations-label">Sources</div>
        ${links}
      </div>
    `;
  }

  // Build evaluation HTML if scores were returned
  let evaluationHtml = "";
  if (evaluation && Object.keys(evaluation).length > 0) {
    const feedback = evaluation.feedback ? `<div class="eval-feedback">💬 ${escapeHtml(evaluation.feedback)}</div>` : "";

    // Search evaluation scores
    const searchScores = [
      { label: "Accuracy",     value: evaluation.accuracy },
      { label: "Relevance",    value: evaluation.relevance },
      { label: "Completeness", value: evaluation.completeness },
      { label: "Faithfulness", value: evaluation.faithfulness },
    ].filter(s => s.value != null);

    // Chat evaluation scores
    const chatScores = [
      { label: "Tone",         value: evaluation.tone },
      { label: "Helpfulness",  value: evaluation.helpfulness },
      { label: "Clarity",      value: evaluation.clarity },
    ].filter(s => s.value != null);

    const scores = searchScores.length > 0 ? searchScores : chatScores;

    if (scores.length > 0) {
      const bars = scores.map(s => `
        <div class="eval-row">
          <span class="eval-name">${s.label}</span>
          <div class="eval-bar-bg"><div class="eval-bar-fill" style="width:${(s.value / 5) * 100}%"></div></div>
          <span class="eval-score">${s.value}/5</span>
        </div>`).join("");

      evaluationHtml = `
        <div class="evaluation">
          <div class="evaluation-label">Evaluation</div>
          ${bars}
          ${feedback}
        </div>`;
    }
  }

  // Build source badge
  const sourceMap = {
    "Knowledge Base":      { cls: "kb",     icon: "📚", label: "Knowledge Base" },
    "Conversation Memory": { cls: "memory", icon: "🧠", label: "Conversation Memory" },
    "Web Search":          { cls: "web",    icon: "🌐", label: "Web Search" },
    "Direct":              { cls: "direct", icon: "💬", label: "Direct Response" },
  };
  const s = sourceMap[source] || sourceMap["Web Search"];
  const sourceBadgeHtml = `<div class="source-badge ${s.cls}">${s.icon} ${s.label}</div>`;

  const row = document.createElement("div");
  row.className = "message-row agent-row";
  row.innerHTML = `
    <div class="agent-header">
      <div class="agent-avatar">🔍</div>
      <span class="agent-name">InsightBot</span>
    </div>
    <div class="agent-bubble">
      <div class="agent-answer">${renderMarkdown(text)}</div>
      ${sourceBadgeHtml}
      ${citationsHtml}
      ${evaluationHtml}
    </div>
  `;
  messages.appendChild(row);
  scrollToBottom();
}

function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row agent-row typing-row";
  row.innerHTML = `
    <div class="agent-header">
      <div class="agent-avatar">🔍</div>
      <span class="agent-name">InsightBot</span>
    </div>
    <div class="typing-bubble">
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
    </div>
  `;
  messages.appendChild(row);
  scrollToBottom();
  return row;
}

function appendErrorMessage(msg) {
  const row = document.createElement("div");
  row.className = "message-row agent-row";
  row.innerHTML = `
    <div class="agent-header">
      <div class="agent-avatar">🔍</div>
      <span class="agent-name">InsightBot</span>
    </div>
    <div class="error-bubble">⚠️ ${escapeHtml(msg)}</div>
  `;
  messages.appendChild(row);
}

function addToSidebar(firstQuery) {
  // Remove active from all existing items
  document.querySelectorAll(".history-item").forEach(el => el.classList.remove("active"));

  const li = document.createElement("li");
  li.className = "history-item active";
  // Truncate to ~30 chars for the sidebar label
  const label = firstQuery.length > 32 ? firstQuery.slice(0, 30) + "…" : firstQuery;
  li.textContent = label;
  li.title = firstQuery;
  historyList.prepend(li);
}

function scrollToBottom() {
  messages.scrollTop = messages.scrollHeight;
}

function appendLogGroup(query, logs) {
  // Remove empty state message on first log
  const empty = logsContent.querySelector(".logs-empty");
  if (empty) empty.remove();

  const group = document.createElement("div");
  group.className = "log-group";

  // Title shows the query that triggered these logs
  const title = document.createElement("div");
  title.className = "log-group-title";
  title.textContent = `❓ ${query}`;
  group.appendChild(title);

  // Render each log entry
  logs.forEach(log => {
    const entry = document.createElement("div");
    entry.className = "log-entry";

    const icon = getLogIcon(log.type);
    const cls  = getLogClass(log.type);

    entry.innerHTML = `<span class="log-icon">${icon}</span><span class="log-text ${cls}">${escapeHtml(log.message)}</span>`;
    group.appendChild(entry);
  });

  // Newest logs at the top
  logsContent.prepend(group);
}

function getLogIcon(type) {
  const icons = {
    classify  : "🔀",
    search    : "🌐",
    llm       : "🤖",
    evaluate  : "📊",
    success   : "✅",
    error     : "❌",
    warning   : "⚠️",
    info      : "ℹ️",
  };
  return icons[type] || "ℹ️";
}

function getLogClass(type) {
  if (type === "success")  return "success";
  if (type === "error")    return "error";
  if (type === "warning")  return "warning";
  if (type === "classify" || type === "llm") return "highlight";
  return "";
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(str) {
  const escaped = escapeHtml(str);
  const lines = escaped.split("\n");
  let html = "";
  let inUl = false;
  let inOl = false;

  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    line = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    line = line.replace(/\*(.+?)\*/g, "<em>$1</em>");

    if (/^#{1,3} (.+)$/.test(line)) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
      html += "<strong>" + line.replace(/^#{1,3} /, "") + "</strong><br>";
    } else if (/^- (.+)$/.test(line)) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += "<li>" + line.replace(/^- /, "") + "</li>";
    } else if (/^\d+\. (.+)$/.test(line)) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += "<li>" + line.replace(/^\d+\. /, "") + "</li>";
    } else if (line.trim() === "") {
      // Don't close lists if the next non-empty line continues the same list
      const nextLine = lines.slice(i + 1).find(l => l.trim() !== "") || "";
      const nextIsUl = /^- /.test(nextLine);
      const nextIsOl = /^\d+\. /.test(nextLine);
      if (inUl && !nextIsUl) { html += "</ul>"; inUl = false; }
      if (inOl && !nextIsOl) { html += "</ol>"; inOl = false; }
    } else {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
      html += line + "<br>";
    }
  }

  if (inUl) html += "</ul>";
  if (inOl) html += "</ol>";
  return html;
}

function appendClarifyMessage(originalQuery, botMessage, logs) {
  const row = document.createElement("div");
  row.className = "message-row agent-row";

  const bubble = document.createElement("div");
  bubble.className = "agent-bubble";

  const answer = document.createElement("div");
  answer.className = "agent-answer";
  answer.textContent = "I'm not sure where to look for this. Would you like me to search the Knowledge Base (internal documents) or the Web?";

  const actions = document.createElement("div");
  actions.className = "clarify-actions";

  const kbBtn = document.createElement("button");
  kbBtn.className = "clarify-btn kb";
  kbBtn.textContent = "📚 Search Knowledge Base";

  const webBtn = document.createElement("button");
  webBtn.className = "clarify-btn web";
  webBtn.textContent = "🌐 Search the Web";

  // Use closure — no inline onclick, no escaping issues
  kbBtn.addEventListener("click", () => sendWithRoute(originalQuery, "KB", kbBtn, webBtn));
  webBtn.addEventListener("click", () => sendWithRoute(originalQuery, "WEB", webBtn, kbBtn));

  actions.appendChild(kbBtn);
  actions.appendChild(webBtn);
  bubble.appendChild(answer);
  bubble.appendChild(actions);

  row.innerHTML = `
    <div class="agent-header">
      <div class="agent-avatar">🔍</div>
      <span class="agent-name">InsightBot</span>
    </div>
  `;
  row.appendChild(bubble);

  messages.appendChild(row);
  appendLogGroup(originalQuery, logs);
  scrollToBottom();
}

async function sendWithRoute(query, route, clickedBtn, otherBtn) {
  // Disable both buttons so user can't click twice
  clickedBtn.disabled = true;
  otherBtn.disabled = true;
  otherBtn.style.opacity = "0.4";
  clickedBtn.textContent = route === "KB" ? "📚 Searching Knowledge Base..." : "🌐 Searching the Web...";

  const typingEl = appendTypingIndicator();
  isLoading = true;

  try {
    const response = await fetch(`${API_BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, history: conversationHistory, force_route: route }),
    });

    typingEl.remove();

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Server error: ${response.status}`);
    }

    const data = await response.json();
    appendAgentMessage(data.answer, data.citations || [], data.evaluation || null, data.source || "Web Search");
    appendLogGroup(query, data.logs || []);

    conversationHistory.push({ role: "user",      content: query });
    conversationHistory.push({ role: "assistant", content: data.answer });

  } catch (error) {
    typingEl.remove();
    appendErrorMessage(error.message);
  } finally {
    isLoading = false;
    sendBtn.disabled = queryInput.value.trim() === "";
    scrollToBottom();
  }
}

// Fill query from suggestion chips
function fillQuery(btn) {
  queryInput.value = btn.textContent;
  sendBtn.disabled = false;
  queryInput.focus();
}

