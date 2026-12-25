import { renderMarkdown } from "./markdown.js";
import { retry, subscribe, watch } from "./events.js?v=2";
import { liveSteps, renderSteps } from "./steps.js?v=5";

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

function renderSidebar() {
  nav.replaceChildren();
  for (const session of sessions) {
    const id = session.session_id;
    const button = document.createElement("button");
    const title = session.title || "New chat · " + id.slice(0, 5);
    const state = session.state;
    button.textContent = title;
    button.title = title + " · " + id.slice(0, 8);
    if (state) {
      button.dataset.state = state;
      button.title += " · " + state;
      button.setAttribute("aria-label", title + ", " + state);
    }
    button.setAttribute("aria-current", session === active);
    button.onclick = () => selectSession(session);
    nav.append(button);
  }
}

function mark(session, state, cursor) {
  const changed = (session.state ?? null) !== state;
  if (!changed && session.cursor === cursor) return;
  session.state = state;
  session.cursor = cursor;
  const saved = sessions.filter(s => s.state).map(s => [s.session_id, { state: s.state, cursor: s.cursor }]);
  sessionStorage.setItem("activity", JSON.stringify(saved));
  if (changed) renderSidebar();
}

function setRunState(session, { busy, interruptible = false }) {
  session.busy = busy;
  session.interruptible = interruptible;
  if (session === active) controls();
}

function controls() {
  const busy = active?.posting || active?.busy;
  const interruptible = active?.interruptible && !active.posting;
  const stoppingNow = Boolean(active?.stop);
  send.type = interruptible ? "button" : "submit";
  send.textContent = stoppingNow ? "Stopping…" : interruptible ? "Stop ■" : "Send ↑";
  send.onclick = interruptible ? () => interruptSession(active) : null;
  send.title = interruptible ? "Stopping keeps your chat history and resets the Python sandbox." : "";
  input.disabled = loading;
  create.disabled = loading;
  send.disabled = loading || stoppingNow || (busy && !interruptible);
  deleteButton.disabled = !active || loading || stoppingNow || busy;
}

function addMessage(message) {
  const { role, content } = message;
  const item = document.createElement("article");
  item.dataset.role = role;
  if (role !== "user") item.dataset.author = "Banso";
  if (role === "assistant" && content != null) {
    item.append(renderSteps(message));
    const answer = document.createElement("div");
    renderMarkdown(answer, content);
    item.append(answer);
  } else item.textContent = content ?? "";
  messages.append(item);
  return item;
}

function showSession(session) {
  if (active) active.draft = input.value;
  else newDraft = input.value;
  active = session;
  live?.dispose();
  live = null;
  sessionStorage.setItem("activeId", session?.session_id || "");
  input.value = session ? session.draft || "" : newDraft;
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
  if (session === active) live = null;
  setRunState(session, { busy: false });
  const unread = session !== active && status && status !== "interrupted";
  const badge = status === "completed" ? "completed" : "failed";
  mark(session, unread ? badge : null);
}

function reconnect(session, delay) {
  if (session === active) notice.textContent = "Connection lost. Reconnecting…";
  setRunState(session, { busy: true });
  retry(session, sync, delay);
}

async function sync(session, delay = 1000) {
  const current = watch(session);
  setRunState(session, { busy: true });
  let data;
  try {
    data = await api(`/sessions/${session.session_id}`);
  } catch (error) {
    if (session.watch !== current) return;
    if ((!error.status || error.status >= 502) && session.state === "running") {
      return reconnect(session, delay);
    }
    if (session === active) {
      live?.fail();
      notice.textContent = error.message;
    }
    if (session.state === "running") mark(session, "failed");
    return;
  }
  if (session.watch !== current) return;
  const run = data.active_run;
  if (session !== active && !data.busy && session.state !== "running") return;
  // A finished run advances history. A restart drops an unfinished run instead.
  const lost = !data.busy && session.state === "running" && data.cursor <= session.cursor;
  if (session === active) {
    notice.textContent = data.error || (lost ? "The previous task ended without a saved answer." : "");
    intro.hidden = data.messages.length > 0 || data.busy;
    live?.dispose();
    messages.replaceChildren();
    data.messages.forEach(addMessage);
    live = run ? liveSteps(addMessage({ role: "assistant" }), run) : null;
    if (session.stop) live?.stop();
    messages.scrollTop = messages.scrollHeight;
  }
  if (!data.busy) return settle(session, data.error || lost ? "failed" : data.last_run?.status);
  setRunState(session, data);
  listen(session, data.cursor, run?.run_id, delay);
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
      if (!event.busy) return status ? settle(session, status) : sync(session);
      setRunState(session, event);
      return;
    }
    if (event.run_id !== runId) return sync(session);
    if (status) return;
    const follow = visible && messages.scrollHeight - messages.scrollTop - messages.clientHeight < 64;
    if (type === "step" && visible) live.append(event);
    if (type === "run_finished") {
      status = event.status;
      if (visible) live.finish(event);
      setRunState(session, { busy: true });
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
deleteButton.onclick = () => {
  const session = active;
  if (!confirm("Permanently delete this chat?\nAll messages in this chat will be deleted. This cannot be undone.")) return;
  updateSessions(async () => {
    await api(`/sessions/${session.session_id}?confirm=true`, { method: "DELETE" });
    watch(session);
    sessions = sessions.filter(item => item !== session);
    mark(session, null);
    input.value = "";
    selectSession(sessions[0] || null);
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
  if (!active) {
    await updateSessions(newSession);
    if (!active) return;
  }
  const session = active;
  if (!session.title) session.title = content.slice(0, 32);
  session.posting = true;
  mark(session, "running");
  input.value = "";
  notice.textContent = "";
  intro.hidden = true;
  addMessage({ role: "user", content });
  live = liveSteps(addMessage({ role: "assistant" }));
  messages.scrollTop = messages.scrollHeight;
  controls();

  try {
    const { cursor } = await api(`/sessions/${session.session_id}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content })
    });
    if (session === active && !live) return sync(session);
    setRunState(session, { busy: true, interruptible: true });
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
  sessions = (await api("/sessions?details=true")).reverse();
  const saved = sessionStorage.getItem("activeId");
  const selected = saved === "" ? null : sessions.find(s => s.session_id === saved) || sessions[0] || null;
  const activity = new Map(JSON.parse(sessionStorage.getItem("activity") || "[]"));
  for (const session of sessions) {
    const info = activity.get(session.session_id);
    if (!info) continue;
    session.state = info.state;
    session.cursor = info.cursor;
    if (session.state === "running" && session !== selected) sync(session);
  }
  selectSession(selected);
});
