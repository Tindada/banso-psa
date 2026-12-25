import MarkdownIt from "./vendor/markdown-it.min.js";
import katex from "./vendor/katex/katex.mjs";

const md = new MarkdownIt({ html: false, linkify: true }).disable("image");

// Fence multiline equations before lines beginning with "+" or "-" become lists.
md.block.ruler.before("fence", "math", (state, start, end, silent) => {
  const line = i => state.src.slice(state.bMarks[i] + state.tShift[i], state.eMarks[i]);
  if (line(start).trimEnd() !== "$$") return false;
  for (let i = start + 1; i < end; i++) {
    if (line(i).trimEnd() !== "$$") continue;
    if (silent) return true;
    const token = state.push("math", "div", 0);
    token.markup = "$$";
    token.content = state.getLines(start + 1, i, state.blkIndent, false);
    token.map = [start, i + 1];
    state.line = i + 1;
    return true;
  }
  return false;
}, { alt: ["paragraph"] });

// Read TeX before Markdown can interpret its escapes, underscores or asterisks.
md.inline.ruler.before("escape", "math", (state, silent) => {
  const { src, pos, posMax } = state;
  if (src[pos] !== "$") return false;
  const marker = src.startsWith("$$", pos) ? "$$" : "$";
  const start = pos + marker.length;
  if (marker === "$" && /\s/.test(src[start])) return false;

  for (let end = start; end < posMax; end++) {
    if (src[end] === "\\") {
      end++;
      continue;
    }
    if (marker === "$" && src[end] === "\n") return false;
    if (src[end] !== "$") continue;
    // Avoid treating prices such as "$10 to $20" as math.
    if (marker === "$" && (/\s/.test(src[end - 1]) || /\d/.test(src[end + 1]))) return false;
    if (!src.startsWith(marker, end) || end + marker.length > posMax) return false;
    const content = src.slice(start, end);
    if (!content.trim()) return false;
    if (!silent) {
      const token = state.push("math", "span", 0);
      token.markup = marker;
      token.content = content;
    }
    state.pos = end + marker.length;
    return true;
  }
  return false;
});

md.renderer.rules.math = (tokens, index) => {
  const { markup, content } = tokens[index];
  try {
    return katex.renderToString(content, {
      displayMode: markup === "$$",
      trust: false,
      maxSize: 20,
    });
  } catch {
    return md.utils.escapeHtml(markup + content + markup);
  }
};

export function renderMarkdown(text) {
  const element = document.createElement("div");
  element.className = "markdown";
  element.innerHTML = md.render(text);
  for (const link of element.querySelectorAll("a[href]")) {
    if (link.origin !== location.origin) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
  }
  return element;
}
