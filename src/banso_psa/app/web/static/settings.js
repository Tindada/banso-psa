const dialog = document.querySelector("#settings");
const form = dialog.querySelector("form");
const fields = form.querySelector("fieldset");
const model = form.querySelector("#model");
const effort = form.querySelector("#reasoning-effort");
const base = form.querySelector("#api-base");
const key = form.querySelector("#api-key");
const search = form.querySelector("#search-key");
const reuse = form.querySelector("#reuse");
const option = form.querySelector("#reuse-option");
const save = form.querySelector("[type=submit]");
const status = form.querySelector("#settings-status");
const setup = document.querySelector("#setup");

export function initSettings(api) {
  let saved = null;
  let pending = null;
  let saving = false;

  function showState(data) {
    saved = data;
    setup.hidden = Boolean(data?.configured);
    setup.querySelector("span").textContent = data
      ? "Set up your API keys to start chatting."
      : "Could not load settings.";
  }

  function load() {
    pending ??= api("/settings").finally(() => { pending = null; });
    return pending;
  }

  function updateFields() {
    const name = model.value.trim();
    const endpoint = base.value.trim() || null;
    const prefix = name.slice(0, name.indexOf("/") + 1);
    const sameProvider = name === saved.model || (prefix.length > 1 && saved.model?.startsWith(prefix));
    const changed = saved.configured && (!sameProvider || endpoint !== saved.api_base);
    key.required = !saved.has_api_key || changed;
    key.placeholder = key.required ? "Enter model API key" : "••••••••";
    form.querySelector("#key-hint").textContent = changed
      ? "Enter a key for the new provider or endpoint."
      : saved.has_api_key ? "Leave blank to keep the saved key." : "";

    const eligible = name.startsWith("deepseek/") && !endpoint;
    if (eligible && option.hidden) reuse.checked = !saved.has_deepseek_api_key && !search.value;
    option.hidden = !eligible;
    search.disabled = eligible && reuse.checked;
    search.required = !search.disabled && !saved.has_deepseek_api_key;
    search.placeholder = search.disabled ? "Using model key" : search.required ? "Enter DeepSeek API key" : "••••••••";
    form.querySelector("#search-hint").textContent = search.disabled
      ? "Future changes to the model key won’t update the search key."
      : search.required ? "Required for web search and fetch." : "Leave blank to keep the saved search key.";
  }

  async function open() {
    if (dialog.open) return;
    form.reset();
    option.hidden = true;
    fields.disabled = save.disabled = true;
    status.textContent = "";
    save.textContent = "Loading…";
    dialog.showModal();
    try {
      const data = await load();
      if (!dialog.open) return;
      showState(data);
      model.value = data.model ?? "deepseek/deepseek-flash";
      effort.value = data.reasoning_effort ?? "";
      base.value = data.api_base || "";
      updateFields();
      fields.disabled = save.disabled = false;
    } catch (error) {
      status.textContent = error.message;
    } finally {
      save.textContent = "Save";
    }
  }

  fields.oninput = event => {
    if (event.target === model || event.target === base) effort.value = "";
    updateFields();
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (save.disabled) return;
    const update = {
      model: model.value.trim(),
      api_base: base.value.trim() || null,
      reasoning_effort: effort.value || null
    };
    if ((key.required && !key.value.trim()) || (search.required && !search.value.trim())) {
      status.textContent = "Enter the required API keys.";
      return;
    }
    if (key.value.trim()) update.api_key = key.value.trim();
    if (search.disabled) update.deepseek_api_key = null;
    else if (search.value.trim()) update.deepseek_api_key = search.value.trim();

    saving = true;
    fields.disabled = save.disabled = true;
    save.textContent = "Saving…";
    status.textContent = "";
    try {
      const data = await api("/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(update)
      });
      showState(data);
      dialog.close();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      saving = false;
      fields.disabled = save.disabled = false;
      save.textContent = "Save";
    }
  };

  for (const button of form.querySelectorAll("[type=button]")) {
    button.onclick = () => { if (!saving) dialog.close(); };
  }
  dialog.oncancel = event => { if (saving) event.preventDefault(); };
  dialog.onclose = () => form.reset();
  setup.querySelector("button").onclick = open;
  load().then(showState, () => showState(null));
  return { open, get configured() { return saved?.configured; } };
}
