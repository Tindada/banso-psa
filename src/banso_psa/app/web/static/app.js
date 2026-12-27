import { initSettings } from "./settings.js?v=3";
import { renderMarkdown } from "./markdown.js?v=2";
import { retry, subscribe, watch } from "./events.js?v=2";
import { liveSteps, renderSteps } from "./steps.js?v=7";

const form = document.querySelector("#composer");
const input = document.querySelector("textarea");
const send = form.querySelector("button");
const messages = document.querySelector("#messages");
const nav = document.querySelector("nav");
const create = document.querySelector("#create");
const sidebar = document.querySelector("#sidebar");
const mobile = matchMedia("(max-width: 720px)");
const actions = document.querySelector("#actions");
const deleteButton = document.querySelector("#delete");
const notice = document.querySelector("#notice");
const intro = document.querySelector("#intro");

let sessions = [];
let active = null;
let loading = true;
let live = null;
let newDraft = "";

async function api(path, options) {
  const response = await fetch(path, options);
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "Request failed. Please try again.");
    error.status = response.status;
    throw error;
  }
  return data;
}

const settings = initSettings(api);
document.querySelector("#open-settings").onclick = () => {
  if (mobile.matches) sidebar.close();
  settings.open();
};

function resetSidebar() {
  sidebar.close();
  if (!mobile.matches) sidebar.open = true;
}

document.querySelector("#open").onclick = () => mobile.matches ? sidebar.showModal() : sidebar.show();
document.querySelector("#close").onclick = () => sidebar.close();
sidebar.onclick = event => {
  if (event.target === sidebar) sidebar.close();
};
mobile.onchange = resetSidebar;
resetSidebar();

function renderSidebar() {
  actions.hidePopover();
  nav.replaceChildren();
  for (const session of sessions) {
    const id = session.session_id;
    const button = document.createElement("button");
    const title = session.title || "New chat · " + id.slice(0, 5);
    const state = session.activity?.state;
    button.textContent = title;
    button.title = title + " · " + id.slice(0, 8);
    if (state) {
      button.dataset.state = state;
      button.title += " · " + state;
      button.setAttribute("aria-label", title + ", " + state);
    }
    button.setAttribute("aria-current", session === active);
    button.onclick = () => selectSession(session);
    const more = document.createElement("button");
    more.textContent = "•••";
    more.setAttribute("aria-label", "Actions for " + title);
    more.popoverTargetElement = actions;
    more.onclick = () => {
      const rect = more.getBoundingClientRect();
      actions.style.right = innerWidth - rect.right + "px";
      actions.style.top = Math.min(rect.bottom, innerHeight - 64) + "px";
      deleteButton.disabled = session === active
        ? session.cursor == null || session.posting || session.state !== "idle"
        : state === "running";
      deleteButton.onclick = () => deleteSession(session);
    };
    const row = document.createElement("div");
    row.append(button, more);
    nav.append(row);
  }
}

// Sidebar activity survives reloads. Only the server can confirm whether a run is still busy.
function mark(session, state, cursor) {
  const changed = (session.activity?.state ?? null) !== state;
  if (!changed && session.activity?.cursor === cursor) return;
  session.activity = state ? { state, cursor } : null;
  const saved = sessions.filter(s => s.activity).map(s => [s.session_id, s.activity]);
  sessionStorage.setItem("activity", JSON.stringify(saved));
  if (changed) renderSidebar();
}

function setRunState(session, state) {
  session.state = state;
  if (session !== active) return;
  if (state === "stopping" || session.stop) live?.stop();
  controls();
}

function controls() {
  input.disabled = loading;
  create.disabled = loading;
  const pending = loading || active?.posting || (active && active.cursor == null);
  const state = active?.stop ? "stopping" : active?.state ?? "idle";
  const interruptible = state === "running" && !pending;
  const stopping = state === "stopping";
  const label = stopping ? "Stopping…" : interruptible ? "Stop" : "Send";
  send.type = interruptible || stopping ? "button" : "submit";
  send.setAttribute("aria-label", label);
  send.onclick = interruptible ? () => interruptSession(active) : null;
  send.title = interruptible ? "Stop and reset the Python sandbox" : label;
  send.disabled = pending || (state !== "idle" && !interruptible);
}

function addMessage(message) {
  const { role, content } = message;
  const item = document.createElement("article");
  item.dataset.role = role;
  if (role !== "user") {
    const author = document.createElement("div");
    author.className = "author";
    author.textContent = "Banso";
    item.append(author);
  }
  if (role === "assistant" && content != null) {
    item.append(renderSteps(message), renderMarkdown(content));
  } else if (content) item.append(content);
  messages.append(item);
  return item;
}

function disposeLive() {
  live?.dispose();
  live = null;
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
}
input.oninput = resizeInput;
window.addEventListener("resize", resizeInput);
sidebar.ontoggle = resizeInput;

function showSession(session) {
  if (mobile.matches) sidebar.close();
  if (active) active.draft = input.value;
  else newDraft = input.value;
  active = session;
  disposeLive();
  sessionStorage.setItem("activeId", session?.session_id || "");
  input.value = session ? session.draft || "" : newDraft;
  resizeInput();
  notice.textContent = "";
  messages.replaceChildren();
  intro.hidden = Boolean(session);
  renderSidebar();
  controls();
}

function selectSession(session) {
  showSession(session);
  if (session && !session.posting) sync(session);
}

function settle(session, status) {
  watch(session);
  session.stop = null;
  if (session === active) disposeLive();
  setRunState(session, "idle");
  const unread = session !== active && status && status !== "interrupted";
  const badge = status === "completed" ? "completed" : "failed";
  mark(session, unread ? badge : null);
}

function beginSync(session) {
  // Only a successful snapshot restores the cursor and enables chat actions.
  session.cursor = null;
  if (session === active) controls();
}

function reconnect(session, delay) {
  if (session === active) notice.textContent = "Connection lost. Reconnecting…";
  beginSync(session);
  retry(session, sync, delay);
}

async function sync(session, delay = 1000) {
  const current = watch(session);
  const wasRunning = session.activity?.state === "running";
  beginSync(session);
  let data;
  try {
    data = await api(`/sessions/${session.session_id}`);
  } catch (error) {
    if (session.watch !== current) return;
    if (wasRunning && (!error.status || error.status >= 502)) return reconnect(session, delay);
    if (session !== active && wasRunning) mark(session, "failed");
    if (session === active) {
      live?.fail("Sync failed");
      disposeLive();
      notice.textContent = error.message;
    }
    return;
  }
  if (session.watch !== current) return;
  const idle = data.state === "idle";
  if (session !== active && idle && !wasRunning) return;
  // A finished run advances history. A restart drops an unfinished run instead.
  const lost = idle && wasRunning && data.cursor <= session.activity.cursor;
  if (session === active) {
    session.cursor = data.cursor;
    renderSnapshot(data, lost);
  }
  if (idle) return settle(session, data.error || lost ? "failed" : data.last_run?.status);
  setRunState(session, data.state);
  listen(session, data.cursor, data.active_run?.run_id, delay);
}

function renderSnapshot({ messages: history, active_run, state, error }, lost) {
  notice.textContent = error || (lost ? "The previous task ended without a saved answer." : "");
  intro.hidden = history.length > 0 || state !== "idle";
  disposeLive();
  messages.replaceChildren();
  history.forEach(addMessage);
  if (active_run) live = liveSteps(addMessage({ role: "assistant" }), active_run);
  messages.scrollTop = messages.scrollHeight;
}

function listen(session, cursor, runId, delay = 1000) {
  let status;
  if (runId || session.posting) mark(session, "running", cursor);
  subscribe(session, cursor, (type, event) => {
    const visible = session === active;
    if (type === "reset") return sync(session);
    if (type === "run_started") {
      if ((runId && runId !== event.run_id) || (visible && !live)) return sync(session);
      runId = event.run_id;
      if (visible) live.start(event.started_at);
      return;
    }
    if (type === "session_error") {
      if (visible) {
        notice.textContent = event.message;
        live?.fail();
      }
      return settle(session, "failed");
    }
    if (type === "session_state") {
      if (event.state === "idle") {
        if (!status) return sync(session);
        if (visible) session.cursor = event.cursor;
        return settle(session, status);
      }
      setRunState(session, event.state);
      return;
    }
    if (event.run_id !== runId) return sync(session);
    if (status) return;
    const follow = visible && messages.scrollHeight - messages.scrollTop - messages.clientHeight < 64;
    if (type === "step" && visible) live.append(event);
    if (type === "run_finished") {
      status = event.status;
      if (visible) live.finish(event);
      setRunState(session, "busy");
    }
    if (follow) messages.scrollTop = messages.scrollHeight;
  }, () => reconnect(session, delay));
}

async function interruptSession(session) {
  // A new subscription to the same run must not hide a failed Stop request.
  const request = api(`/sessions/${session.session_id}/interrupt`, { method: "POST" });
  session.stop = request;
  live?.stop();
  controls();
  let failure;
  try {
    if ((await request).accepted) return;
  } catch (error) {
    failure = error.message;
  }
  if (session.stop !== request) return;
  session.stop = null;
  await sync(session);
  if (failure && session === active) notice.textContent = failure;
}

async function newSession() {
  const session = await api("/sessions", { method: "POST" });
  session.cursor = 0;
  sessions.unshift(session);
  input.value = "";
  showSession(session);
}

async function updateSessions(action) {
  loading = true;
  controls();
  nav.inert = true;
  try {
    await action();
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    loading = false;
    controls();
    nav.inert = false;
  }
}

create.onclick = () => {
  showSession(null);
  input.focus();
};
function deleteSession(session) {
  actions.hidePopover();
  const title = session.title || "New chat";
  if (!confirm(`Permanently delete “${title}”?\nAll messages in this chat will be deleted. This cannot be undone.`)) return;
  updateSessions(async () => {
    await api(`/sessions/${session.session_id}?confirm=true`, { method: "DELETE" });
    watch(session);
    sessions = sessions.filter(item => item !== session);
    mark(session, null);
    if (session === active) selectSession(sessions[0] || null);
    else renderSidebar();
  });
}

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
  if (!settings.configured) {
    settings.open();
    return;
  }
  if (!active) {
    await updateSessions(newSession);
    if (!active) return;
  }
  const session = active;
  session.posting = true;
  mark(session, "running");
  input.value = "";
  resizeInput();
  notice.textContent = "";
  intro.hidden = true;
  addMessage({ role: "user", content });
  live = liveSteps(addMessage({ role: "assistant" }));
  messages.scrollTop = messages.scrollHeight;
  controls();

  try {
    const { cursor, title } = await api(`/sessions/${session.session_id}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content })
    });
    if (title) {
      session.title = title;
      renderSidebar();
    }
    // Another tab may have advanced the history since we last rendered it.
    if (session === active && (!live || session.cursor !== cursor)) {
      mark(session, "running", cursor);
      return sync(session);
    }
    setRunState(session, "running");
    listen(session, cursor);
  } catch (error) {
    await sync(session);
    if (session === active) notice.textContent = error.message;
  } finally {
    session.posting = false;
    if (session === active) controls();
  }
});

updateSessions(async () => {
  sessions = await api("/sessions");
  const saved = sessionStorage.getItem("activeId");
  const selected = saved === "" ? null : sessions.find(s => s.session_id === saved) || sessions[0] || null;
  const activity = new Map(JSON.parse(sessionStorage.getItem("activity") || "[]"));
  for (const session of sessions) {
    session.activity = activity.get(session.session_id);
    if (session.activity?.state === "running" && session !== selected) sync(session);
  }
  selectSession(selected);
});
