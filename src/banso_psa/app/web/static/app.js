import { renderMarkdown } from "./markdown.js";
import { renderSteps } from "./steps.js";

const form = document.querySelector("form");
const input = document.querySelector("textarea");
const send = form.querySelector("button");
const messages = document.querySelector("#messages");
const nav = document.querySelector("nav");
const create = document.querySelector("#create");
const deleteButton = document.querySelector("#delete");
const notice = document.querySelector("#notice");
const intro = document.querySelector("#intro");

let sessions = [];
let activeId = null;
let loading = true;
let revision = 0;
const drafts = new Map();
const pending = new Set();
const stopping = new Set();

async function api(path, options) {
  const response = await fetch(path, options);
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed. Please try again.");
  }
  return data;
}

function renderSidebar() {
  nav.replaceChildren();
  for (const session of sessions) {
    const id = session.session_id;
    const button = document.createElement("button");
    const title = session.title || "New chat · " + id.slice(0, 5);
    button.textContent = (pending.has(id) ? "◌ " : "") + title;
    button.title = title + " · " + id.slice(0, 8);
    button.setAttribute("aria-current", id === activeId);
    button.onclick = () => selectSession(id);
    nav.append(button);
  }
}

function controls({ busy = false, interruptible = false } = {}) {
  const stoppingNow = stopping.has(activeId);
  send.type = interruptible ? "button" : "submit";
  send.textContent = stoppingNow ? "Stopping…" : interruptible ? "Stop ■" : "Send ↑";
  send.onclick = interruptible ? () => interruptSession(activeId) : null;
  send.title = interruptible ? "Stopping keeps your chat history and resets the Python sandbox." : "";
  input.disabled = loading;
  create.disabled = loading;
  send.disabled = loading || stoppingNow || (busy && !interruptible);
  deleteButton.disabled = !activeId || loading || stoppingNow || busy;
}

function addMessage(message) {
  const { role, content } = message;
  const item = document.createElement("article");
  item.dataset.role = role;
  if (role !== "user") item.dataset.author = "Banso";
  if (role === "assistant") {
    if (message.steps?.length) item.append(renderSteps(message));
    const answer = document.createElement("div");
    renderMarkdown(answer, content);
    item.append(answer);
  } else item.textContent = content;
  messages.append(item);
}

async function selectSession(id) {
  // Ignore late responses if the user has already switched conversations.
  const version = ++revision;
  // null is the local draft, before the first message creates a session.
  if (input.value) drafts.set(activeId, input.value);
  else drafts.delete(activeId);
  activeId = id;
  sessionStorage.setItem("activeId", id || "");
  input.value = drafts.get(id) || "";
  notice.textContent = "";
  messages.replaceChildren();
  intro.hidden = Boolean(id);
  renderSidebar();
  controls({ busy: true });
  try {
    const data = id ? await api(`/sessions/${id}`) : { messages: [] };
    if (version !== revision) return;
    intro.hidden = data.messages.length > 0 || data.busy;
    for (const message of data.messages) {
      addMessage(message);
    }
    const busy = data.busy || pending.has(id);
    if (busy) addMessage({ role: "status", content: "Working…" });
    messages.scrollTop = messages.scrollHeight;
    controls({ busy, interruptible: data.interruptible });
    if (busy && (!pending.has(id) || !data.interruptible)) {
      setTimeout(() => { if (version === revision) selectSession(id); }, 1500);
    }
  } catch (error) {
    if (version === revision) notice.textContent = error.message + " Please refresh the page.";
  }
}

async function refreshActive(id, errorText) {
  if (id !== activeId) return;
  await selectSession(id);
  if (errorText && id === activeId) notice.textContent = errorText;
}

async function interruptSession(id) {
  stopping.add(id);
  controls({ busy: true, interruptible: true });
  let errorText = "";
  try {
    const result = await api(`/sessions/${id}/interrupt`, { method: "POST" });
    if (result.accepted && pending.has(id)) return;
  } catch (error) {
    errorText = error.message;
  } finally {
    stopping.delete(id);
  }
  await refreshActive(id, errorText);
}

async function newSession() {
  const session = await api("/sessions", { method: "POST" });
  sessions.unshift(session);
  input.value = "";
  return session.session_id;
}

async function updateSessions(action) {
  loading = true;
  controls();
  nav.inert = true;
  try {
    const id = await action();
    loading = false;
    await selectSession(id);
  } catch (error) {
    loading = false;
    controls();
    notice.textContent = error.message;
  } finally {
    nav.inert = false;
  }
}

create.onclick = () => {
  selectSession(null);
  input.focus();
};
deleteButton.onclick = () => {
  const id = activeId;
  if (!confirm("Permanently delete this chat?\nAll messages in this chat will be deleted. This cannot be undone.")) return;
  updateSessions(async () => {
    await api(`/sessions/${id}?confirm=true`, { method: "DELETE" });
    sessions = sessions.filter(item => item.session_id !== id);
    input.value = "";
    return sessions[0]?.session_id || null;
  });
};

input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  const content = input.value.trim();
  if (!content || send.disabled || send.type !== "submit") return;
  if (!activeId) {
    await updateSessions(newSession);
    if (!activeId) return;
  }
  const id = activeId;
  const session = sessions.find(item => item.session_id === id);
  if (!session.title) session.title = content.slice(0, 32);
  pending.add(id);
  input.value = "";
  notice.textContent = "";
  intro.hidden = true;
  addMessage({ role: "user", content });
  addMessage({ role: "status", content: "Working…" });
  messages.scrollTop = messages.scrollHeight;
  controls({ busy: true, interruptible: true });
  renderSidebar();

  let errorText = "";
  try {
    await api(`/sessions/${id}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content })
    });
  } catch (error) {
    errorText = error.message;
  } finally {
    pending.delete(id);
    renderSidebar();
    await refreshActive(id, errorText);
  }
});

updateSessions(async () => {
  sessions = (await api("/sessions?details=true")).reverse();
  const saved = sessionStorage.getItem("activeId");
  if (saved === "") return null;
  return sessions.find(item => item.session_id === saved)?.session_id || sessions[0]?.session_id || null;
});
