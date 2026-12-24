import MarkdownIt from "./vendor/markdown-it.min.js";

const md = new MarkdownIt({ html: false, linkify: true }).disable("image");

export function renderMarkdown(element, text) {
  element.classList.add("markdown");
  element.innerHTML = md.render(text);
  for (const link of element.querySelectorAll("a[href]")) {
    if (link.origin !== location.origin) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
  }
}
