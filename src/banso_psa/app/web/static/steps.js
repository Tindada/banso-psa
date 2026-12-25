import { renderMarkdown } from "./markdown.js";

function element(tag, text) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  return node;
}

function disclosure(label) {
  const details = element("details");
  details.append(element("summary", label));
  return details;
}

function elapsed(seconds) {
  return Math.max(0, Math.floor(seconds)) + "s";
}

function summaryText(call) {
  const { query, url } = call.args;
  if (query) return query;
  if (url) return URL.canParse(url) ? new URL(url).hostname : "";
  if (call.result_length != null) {
    if (call.name === "read_pdf") return call.result_length + " pages";
    if (call.name === "read_excel") return call.result_length + " sheets";
  }
  return "";
}

function sdkDetails(call) {
  const details = disclosure(call.name);
  details.className = "sdk-call";
  const summary = details.firstElementChild;
  summary.append(element("span", summaryText(call)), element("time", elapsed(call.duration_ms / 1000)));
  if (!call.ok) {
    summary.classList.add("failed");
    summary.append(element("strong", "Failed"));
  }
  const fields = element("dl");
  const add = (key, value) => fields.append(element("dt", key), element("dd", value));
  for (const [key, value] of Object.entries(call.args)) {
    add(key, value?.bytes != null ? value.bytes + " bytes" : value);
  }
  add("Status", call.ok ? "Success" : "Failed");
  if (call.error) add("Error", call.error);
  if (call.result_type) add("Result type", call.result_type);
  if (call.result_length != null) add("Length", call.result_length);
  details.append(fields);
  return details;
}

function textDetails(label, text) {
  const details = disclosure(label);
  details.append(element("pre", text));
  return details;
}

function toolName(tool) {
  return tool.name === "exec" ? "Python" : tool.name;
}

function stepView(step) {
  const names = step.tools.flatMap(tool => [toolName(tool), ...tool.sdk_calls.map(call => call.name)]);
  const details = disclosure("Step " + step.step);
  details.className = "step";
  const summary = details.firstElementChild;
  summary.append(element("span", "· " + [...new Set(names)].join(" · ")));
  if (step.tools.some(tool => !tool.ok)) summary.className = "failed";
  details.addEventListener("toggle", () => details.append(stepBody(step)), { once: true });
  return details;
}

function stepBody(step) {
  const section = element("section");
  section.append(element("time", "Step duration · " + elapsed(step.latency_ms / 1000)));
  if (step.content) {
    const explanation = element("div");
    renderMarkdown(explanation, step.content);
    section.append(explanation);
  }
  for (const tool of step.tools) {
    const status = tool.ok == null ? "Incomplete" : tool.ok ? "Success" : "Failed";
    const title = element("strong", toolName(tool) + " · " + status);
    if (!tool.ok) title.className = "failed";
    section.append(title);
    for (const call of tool.sdk_calls) section.append(sdkDetails(call));
    if (tool.code) section.append(textDetails("Code", tool.code));
    if (tool.output != null) section.append(textDetails("Output", tool.output || "No output"));
  }
  return section;
}

function stepLabel(count, seconds) {
  return count + (count === 1 ? " step · " : " steps · ") + elapsed(seconds);
}

function stepContainer(label) {
  const details = disclosure(label);
  details.className = "steps";
  return details;
}

export function renderSteps({ steps = [], duration_s }) {
  if (!steps.length) return element("time", elapsed(duration_s));
  const details = stepContainer(stepLabel(steps.length, duration_s));
  details.addEventListener("toggle", () => {
    for (const step of steps) details.append(stepView(step));
  }, { once: true });
  return details;
}

// Append in place so opening Code or Output survives later steps.
export function liveSteps(article, { steps = [], started_at } = {}) {
  const details = stepContainer("");
  details.open = true;
  const status = element("span");
  const action = element("span", "Working");
  action.className = "working";
  const progress = document.createTextNode("");
  status.append(action, progress);
  status.setAttribute("aria-live", "off");
  article.append(status);
  let last = 0;
  let count = 0;
  let started, timer;
  const dispose = () => clearInterval(timer);

  function start(timestamp) {
    dispose();
    started = Date.parse(timestamp) || Date.now();
    update();
    timer = setInterval(update, 1000);
  }

  function update() {
    const seconds = (Date.now() - started) / 1000;
    progress.data = " · " + (count ? stepLabel(count, seconds) : elapsed(seconds));
  }
  function append(step) {
    if (step.step <= last) return;
    last = step.step;
    if (!count) {
      status.replaceWith(details);
      details.firstElementChild.append(status);
    }
    count++;
    details.append(stepView(step));
    update();
  }
  start(started_at);
  steps.forEach(append);
  return {
    append, start, dispose,
    finish(result) {
      dispose();
      if (count) {
        details.open = false;
        status.textContent = stepLabel(count, result.duration_s);
      } else status.replaceWith(renderSteps(result));
      const answer = element("div");
      renderMarkdown(answer, result.final_answer);
      article.append(answer);
    },
    fail() {
      dispose();
      if (count) action.replaceWith("Failed");
      else status.remove();
    },
    stop() {
      action.className = "";
      action.textContent = "Stopping";
    },
  };
}
