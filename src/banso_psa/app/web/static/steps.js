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

function elapsed(ms) {
  return ms < 1000 ? ms + " ms" : (ms / 1000).toFixed(1) + "s";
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
  summary.append(element("span", summaryText(call)), element("time", elapsed(call.duration_ms)));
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

function stepView(step) {
  const section = element("section");
  const heading = element("div", "Step " + step.step);
  heading.className = "step-heading";
  heading.append(element("time", elapsed(step.latency_ms)));
  section.append(heading);
  if (step.content) {
    const explanation = element("div");
    renderMarkdown(explanation, step.content);
    section.append(explanation);
  }
  for (const tool of step.tools) {
    const name = tool.name === "exec" ? "Python" : tool.name;
    const status = tool.ok == null ? "Incomplete" : tool.ok ? "Success" : "Failed";
    const title = element("strong", name + " · " + status);
    if (!tool.ok) title.className = "failed";
    section.append(title);
    for (const call of tool.sdk_calls) section.append(sdkDetails(call));
    if (tool.code) section.append(textDetails("Code", tool.code));
    if (tool.output != null) section.append(textDetails("Output", tool.output || "No output"));
  }
  return section;
}

function stepLabel(count, seconds) {
  const label = count + (count === 1 ? " step" : " steps");
  return seconds == null ? label : label + " · " + seconds.toFixed(1) + "s";
}

function stepContainer(label) {
  const details = disclosure(label);
  details.className = "steps";
  return details;
}

export function renderSteps({ steps, duration_s }) {
  const details = stepContainer(stepLabel(steps.length, duration_s));
  details.addEventListener("toggle", () => {
    for (const step of steps) details.append(stepView(step));
  }, { once: true });
  return details;
}

// Append in place so opening Code or Output survives later steps.
export function liveSteps(article, steps = []) {
  const details = stepContainer("");
  details.open = true;
  details.hidden = true;
  const status = element("div", "Working…");
  article.append(details, status);
  let last = 0;
  let count = 0;
  function append(step) {
    if (step.step <= last) return;
    last = step.step;
    details.hidden = false;
    details.append(stepView(step));
    details.firstElementChild.textContent = stepLabel(++count);
  }
  steps.forEach(append);
  return {
    append,
    finish(result) {
      details.open = false;
      details.firstElementChild.textContent = stepLabel(count, result.duration_s);
      renderMarkdown(status, result.final_answer);
    },
    fail() {
      status.remove();
    },
    stop() {
      status.textContent = "Stopping…";
    },
  };
}
