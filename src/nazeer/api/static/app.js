const $ = (id) => document.getElementById(id);
const names = {};
const REFUSALS = {
  no_evidence: "No judgment matched, so there is no answer.",
  weak_evidence: "The judgments found are not close enough to the question to answer from.",
  not_answered: "The judgments found are related but do not answer the question.",
  unsupported: "An answer was drafted, but its quotes could not be found in the judgments, so it is not shown.",
};

// Text is only ever added as text nodes, so judgments and answers cannot inject markup.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function meta(s) {
  const date = new Date(s.decided_on + "T00:00:00Z");
  const when = date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  return [s.id, s.court, when, names[s.jurisdiction] ?? s.jurisdiction].join(" · ");
}

// Marks the quote in its passage, ignoring differences in spacing and case.
function passage(text, quote) {
  const box = el("p", { className: "passage" });
  const pattern = quote && quote.trim().split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
  const found = pattern && new RegExp(pattern, "i").exec(text);
  if (!found) box.append(text);
  else box.append(text.slice(0, found.index), el("mark", { textContent: found[0] }), text.slice(found.index + found[0].length));
  return box;
}

function showHits(hits) {
  $("results").replaceChildren(
    ...hits.map((h) =>
      el("article", {}, el("h3", { textContent: h.title }), el("p", { className: "meta", textContent: meta(h) }), passage(h.passage)),
    ),
  );
}

function showAnswer(a) {
  if (!a.answered) {
    $("answer").replaceChildren(el("div", { className: "refusal" }, el("h2", { textContent: "No answer" }), el("p", { textContent: REFUSALS[a.refusal] })));
    return;
  }
  const claims = a.claims.map((c) =>
    el("li", {},
      ...(c.text === c.quote ? [] : [el("p", { textContent: c.text })]),
      el("blockquote", { textContent: `“${c.quote}”` }),
      el("details", {}, el("summary", { textContent: `${c.source.title}, ${c.source.id}` }), el("p", { className: "meta", textContent: meta(c.source) }), passage(c.source.passage, c.quote)),
    ),
  );
  const quotesOnly = a.claims.every((c) => c.text === c.quote);
  const intro = quotesOnly
    ? [el("h2", { textContent: "Closest quotes" }), el("p", { className: "meta", textContent: "Word for word from the judgment. A quote may be a fact, an argument or a lower court's view, so read the passage." })]
    : [el("h2", { textContent: "Answer" }), el("p", { className: "meta", textContent: "Written by a language model. Each quote was found word for word in its judgment, but check that it supports the sentence above it." })];
  $("answer").replaceChildren(el("div", { className: "claims" }, ...intro, el("ol", {}, ...claims)));
}

async function call(url, options) {
  const response = await fetch(url, options);
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
}

let turn = 0;
$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const mine = ++turn;
  const wantsAnswer = event.submitter?.value === "answer";
  const q = $("q").value.trim();
  const jurisdiction = $("jurisdiction").value;
  if (q.length < 3) {
    $("status").textContent = "Enter at least three characters.";
    return;
  }
  const buttons = document.querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  $("answer").replaceChildren();
  $("results").replaceChildren();
  $("status").textContent = wantsAnswer ? "Reading judgments…" : "Searching…";
  try {
    const params = new URLSearchParams({ q, mode: $("mode").value });
    if (jurisdiction) params.set("jurisdiction", jurisdiction);
    const found = await call(`/search?${params}`);
    if (mine !== turn) return;
    showHits(found.hits);
    $("notice").textContent = found.notice;
    if (wantsAnswer) {
      showAnswer(await call("/answers", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q, jurisdiction: jurisdiction || null }) }));
    }
    $("status").textContent = found.hits.length === 1 ? "1 judgment" : `${found.hits.length} judgments`;
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
});

try {
  Object.assign(names, await call("/jurisdictions"));
  for (const [value, textContent] of Object.entries(names)) $("jurisdiction").append(el("option", { value, textContent }));
} catch {
  $("status").textContent = "Could not load jurisdictions.";
}
