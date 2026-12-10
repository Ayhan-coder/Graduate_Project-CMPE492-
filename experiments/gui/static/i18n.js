/* Translate app chrome in place so lesson, player, and form state survive a switch. */
const uiLanguageKey = "eduterm-language";
const uiAttributeNames = ["title", "aria-label", "placeholder", "alt", "data-prompt"];
const uiStaticBindings = [];
const uiDynamicBindings = new WeakMap();
let uiLocale = "tr";

function uiText(source, values = {}) {
  source = String(source ?? "");
  const catalog = uiMessages[uiLocale];
  const message = Object.hasOwn(catalog, source) ? catalog[source] : source;
  return message.replace(/\{(\w+)\}/g, (token, name) =>
    Object.hasOwn(values, name) ? String(values[name]) : token,
  );
}

function setUiText(element, source, values) {
  setUiBinding(element, "textContent", source, values);
}

function setUiFallback(element, content, fallback, values) {
  if (!element) return;
  if (!content) {
    setUiText(element, fallback, values);
    return;
  }
  uiDynamicBindings.get(element)?.delete("textContent");
  element.textContent = content;
}

function setUiBinding(element, property, source, values) {
  if (!element) return;
  const bindings = uiDynamicBindings.get(element) ?? new Map();
  const rendered = uiText(source, values);
  bindings.set(property, { source, values, rendered });
  uiDynamicBindings.set(element, bindings);
  element.dataset.uiDynamic = "";
  element[property] = rendered;
}

function bindUiMarkup(root) {
  const isMessage = (source) => Object.hasOwn(uiMessages.tr, source) || Object.hasOwn(uiMessages.en, source);
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (node.nodeType === Node.ELEMENT_NODE && node.matches("script, style, svg, code, [data-lesson-content]")) {
        return NodeFilter.FILTER_REJECT;
      }
      return NodeFilter.FILTER_ACCEPT;
    },
  });
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const target = node;
    if (target.nodeType === Node.TEXT_NODE) {
      const original = target.data;
      const source = original.trim().replace(/\s+/g, " ");
      if (!isMessage(source)) continue;
      uiStaticBindings.push({
        target,
        apply() {
          const leading = original.match(/^\s*/)[0];
          const trailing = original.match(/\s*$/)[0];
          target.data = leading + uiText(source) + trailing;
        },
      });
    } else {
      for (const name of uiAttributeNames) {
        const source = target.getAttribute(name);
        if (!source || !isMessage(source)) continue;
        uiStaticBindings.push({
          target,
          apply() {
            target.setAttribute(name, uiText(source));
          },
        });
      }
    }
  }
}

function applyUiLocale(locale) {
  uiLocale = locale === "en" ? "en" : "tr";
  document.documentElement.lang = uiLocale;
  document.title = uiText("EduTerm AI — Speech-to-Terminology Studio");
  const toggle = document.getElementById("btnToggleLanguage");
  toggle.setAttribute("aria-pressed", String(uiLocale === "en"));
  toggle.title = uiLocale === "tr" ? "İngilizceye geç" : "Switch to Turkish";
  refreshUiMarkup(document.body);
}

function refreshUiMarkup(root) {
  for (const binding of uiStaticBindings) {
    if (root.contains(binding.target)) binding.apply();
  }
  for (const label of root.querySelectorAll("[data-ui-copy]")) {
    label.textContent = uiText(label.dataset.uiCopy, JSON.parse(label.dataset.uiValues || "{}"));
  }
  for (const element of root.querySelectorAll("[data-ui-dynamic]")) {
    for (const [property, binding] of uiDynamicBindings.get(element) ?? []) {
      if (element[property] !== binding.rendered) continue;
      binding.rendered = uiText(binding.source, binding.values);
      element[property] = binding.rendered;
    }
  }
}

(function setupUiLocale() {
  const toggle = document.getElementById("btnToggleLanguage");
  let saved;
  try {
    saved = localStorage.getItem(uiLanguageKey);
  } catch (_) {}

  bindUiMarkup(document.body);
  applyUiLocale(saved);
  toggle.addEventListener("click", () => {
    applyUiLocale(uiLocale === "tr" ? "en" : "tr");
    try {
      localStorage.setItem(uiLanguageKey, uiLocale);
    } catch (_) {}
  });
})();
