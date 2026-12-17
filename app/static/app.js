// Codeforces Difficulty Predictor: form handling and result rendering.
"use strict";

const MIN = 800;
const MAX = 3500;

// Codeforces ranks: [lowest rating, name, CSS colour variable]
const RANKS = [
  [800, "Newbie", "--newbie"],
  [1200, "Pupil", "--pupil"],
  [1400, "Specialist", "--specialist"],
  [1600, "Expert", "--expert"],
  [1900, "Candidate Master", "--cm"],
  [2100, "Master", "--master"],
  [2300, "International Master", "--master"],
  [2400, "Grandmaster", "--gm"],
  [2600, "International Grandmaster", "--gm"],
  [3000, "Legendary Grandmaster", "--gm"],
];
const LETTERS = ["?", "A", "B", "C", "D", "E", "F", "G", "H"];
// [API value, label, colour]: roughly from the hardest round to the easiest
const DIVISIONS = [
  ["", "Don't know", null],
  ["div1", "Div. 1", "--gm"],
  ["div1+2", "Div. 1 + 2", "--master"],
  ["div2", "Div. 2", "--expert"],
  ["educational", "Educational", "--expert"],
  ["div3", "Div. 3", "--specialist"],
  ["div4", "Div. 4", "--pupil"],
  ["icpc", "ICPC-style", "--cm"],
];
const LETTER_COLORS = ["--newbie", "--pupil", "--specialist", "--expert", "--cm", "--master", "--gm", "--gm"];

const EXAMPLE = {
  title: "Balanced Segments",
  division: "div2",
  tags: ["dp", "data structures"],
  index: "D",
  time_limit_s: 2,
  memory_mb: 256,
  interactive: false,
  legend:
    "You are given an array $a$ of $n$ integers, each equal to $1$ or $-1$, and an integer $k$. " +
    "A segment $[l, r]$ is called balanced if the sum of its elements is $0$ and it contains at most $k$ " +
    "positions $i$ with $a_i = a_{i+1}$. You may choose at most one element and flip its sign. " +
    "Find the maximum possible number of balanced segments after the operation.",
  input_spec:
    "The first line contains a single integer $t$ ($1 \\le t \\le 10^4$) — the number of test cases. " +
    "The first line of each test case contains two integers $n$ and $k$ ($1 \\le n \\le 2 \\cdot 10^5$, " +
    "$0 \\le k \\le n$). The second line contains $n$ integers $a_1, \\ldots, a_n$ ($a_i \\in \\{-1, 1\\}$). " +
    "It is guaranteed that the sum of $n$ over all test cases does not exceed $2 \\cdot 10^5$.",
  output_spec:
    "For each test case, print the maximum number of balanced segments modulo $998\\,244\\,353$.",
  note: "In the first test case, flipping the third element gives four balanced segments.",
};

// Codeforces tags, the most common first; the rest appear behind "Show all tags".
const COMMON_TAGS = [
  "greedy", "math", "implementation", "dp", "constructive algorithms", "data structures",
  "brute force", "binary search", "sortings", "graphs", "dfs and similar", "trees",
  "number theory", "combinatorics", "strings", "bitmasks",
];
const OTHER_TAGS = [
  "two pointers", "dsu", "geometry", "divide and conquer", "games", "interactive",
  "shortest paths", "probabilities", "hashing", "flows", "matrices", "fft", "graph matchings",
  "string suffix structures", "ternary search", "meet-in-the-middle", "2-sat",
  "expression parsing", "chinese remainder theorem", "schedules", "communication",
];
const MAX_TAGS = 10;

const $ = (sel) => document.querySelector(sel);
const form = $("#form");
const submitBtn = $("#submit");
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/* ---------- build the letter chips and the rank bands ---------- */
LETTERS.forEach((letter, i) => {
  const label = document.createElement("label");
  label.className = "chip" + (letter === "?" ? " unknown" : "");
  if (i > 0) label.style.setProperty("--chip", `var(${LETTER_COLORS[i - 1]})`);
  label.innerHTML =
    `<input type="radio" name="index" value="${letter === "?" ? "" : letter}" ${i === 0 ? "checked" : ""}` +
    ` aria-label="${letter === "?" ? "Unknown letter" : "Letter " + letter}">` +
    `<span>${letter === "?" ? "Don't know" : letter}</span>`;
  $("#letters").appendChild(label);
});

DIVISIONS.forEach(([value, label, color], i) => {
  const el = document.createElement("label");
  el.className = "chip" + (value ? "" : " unknown") + " wide";
  if (color) el.style.setProperty("--chip", `var(${color})`);
  el.innerHTML =
    `<input type="radio" name="division" value="${value}" ${i === 0 ? "checked" : ""}` +
    ` aria-label="${label}"><span>${label}</span>`;
  $("#divisions").appendChild(el);
});

[...COMMON_TAGS, ...OTHER_TAGS].forEach((tag) => {
  const el = document.createElement("label");
  el.className = "tag";
  el.hidden = OTHER_TAGS.includes(tag);
  el.innerHTML = `<input type="checkbox" name="tags" value="${tag}"><span>${tag}</span>`;
  $("#tags").appendChild(el);
});

function updateTags() {
  const boxes = [...form.querySelectorAll('input[name="tags"]')];
  const chosen = boxes.filter((b) => b.checked).length;
  $("#tag-count").textContent = chosen ? `${chosen} selected` : "";
  boxes.forEach((b) => { b.disabled = !b.checked && chosen >= MAX_TAGS; });
}
$("#tags").addEventListener("change", updateTags);

$("#more-tags").addEventListener("click", (e) => {
  const open = e.currentTarget.getAttribute("aria-expanded") !== "true";
  document.querySelectorAll(".tag").forEach((el) => {
    const tag = el.querySelector("input");
    if (OTHER_TAGS.includes(tag.value)) el.hidden = !open && !tag.checked;
  });
  e.currentTarget.setAttribute("aria-expanded", String(open));
  e.currentTarget.textContent = open ? "Show fewer tags" : "Show all tags";
});

const bands = $("#bands");
RANKS.forEach(([from, , color], i) => {
  const to = i + 1 < RANKS.length ? RANKS[i + 1][0] : MAX;
  const band = document.createElement("span");
  band.style.width = `${((to - from) / (MAX - MIN)) * 100}%`;
  band.style.background = `var(${color})`;
  bands.appendChild(band);
});

[800, 1200, 1600, 2000, 2400, 2800, 3500].forEach((value) => {
  const tick = document.createElement("span");
  tick.textContent = value;
  tick.style.left = `${((value - MIN) / (MAX - MIN)) * 100}%`;
  $("#ticks").appendChild(tick);
});

/* ---------- small UI behaviours ---------- */
const interactive = form.elements.interactive;
interactive.addEventListener("change", () => {
  $(".toggle-text").textContent = interactive.checked ? "Yes" : "No";
});

document.querySelectorAll(".counter[data-for]").forEach((counter) => {
  const field = form.elements[counter.dataset.for];
  const update = () => {
    const words = field.value.trim() ? field.value.trim().split(/\s+/).length : 0;
    counter.textContent = words ? `${words} words` : "";
  };
  field.addEventListener("input", update);
  update();
});

form.addEventListener("input", (e) => {
  const field = e.target.closest(".field");
  if (field && field.classList.contains("invalid")) clearError(field);
});

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") form.requestSubmit();
});

$("#example").addEventListener("click", () => {
  for (const [name, value] of Object.entries(EXAMPLE)) {
    const el = form.elements[name];
    if (name === "tags") {
      for (const box of form.querySelectorAll('input[name="tags"]')) box.checked = value.includes(box.value);
      updateTags();
    } else if (name === "index" || name === "division") {
      form.querySelector(`input[name="${name}"][value="${value}"]`).checked = true;
    } else if (el.type === "checkbox") {
      el.checked = value;
      el.dispatchEvent(new Event("change"));
    } else {
      el.value = value;
      el.dispatchEvent(new Event("input"));
    }
  }
  form.querySelector("details.more").open = true;
  document.querySelectorAll(".field.invalid").forEach(clearError);
});

/* ---------- validation ---------- */
function setError(field, message) {
  field.classList.add("invalid");
  let msg = field.querySelector(".error-msg");
  if (!msg) {
    msg = document.createElement("span");
    msg.className = "error-msg";
    field.appendChild(msg);
  }
  msg.textContent = message;
}

function clearError(field) {
  field.classList.remove("invalid");
  field.querySelector(".error-msg")?.remove();
}

function validateLocally() {
  let firstBad = null;
  for (const el of form.querySelectorAll("input[required], textarea[required]")) {
    const field = el.closest(".field");
    let message = "";
    if (!el.value.trim()) message = "Required.";
    else if (el.minLength > 0 && el.value.trim().length < el.minLength)
      message = `Please write at least ${el.minLength} characters.`;
    else if (el.type === "number" && !el.checkValidity())
      message = `Must be between ${el.min} and ${el.max}.`;
    if (message) {
      setError(field, message);
      firstBad ??= el;
    }
  }
  firstBad?.focus();
  return !firstBad;
}

/* ---------- submit ---------- */
let lastPayload = {};

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!validateLocally()) return;

  const data = new FormData(form);
  const payload = {
    title: data.get("title").trim(),
    index: data.get("index") || null,
    division: data.get("division") || null,
    tags: data.getAll("tags"),
    time_limit_s: Number(data.get("time_limit_s")),
    memory_mb: Number(data.get("memory_mb")),
    interactive: interactive.checked,
    legend: data.get("legend").trim(),
    input_spec: data.get("input_spec").trim(),
    output_spec: data.get("output_spec").trim(),
    note: data.get("note").trim(),
  };
  lastPayload = payload;

  submitBtn.disabled = true;
  submitBtn.classList.add("loading");
  try {
    const res = await fetch("/predict/form", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => ({}));
    if (res.ok) {
      showResult(body);
    } else if (res.status === 422 && Array.isArray(body.detail)) {
      showFieldErrors(body.detail);
    } else {
      showError(body.detail || `The server answered ${res.status}.`);
    }
  } catch {
    showError("Could not reach the server. Is it running?");
  } finally {
    submitBtn.disabled = false;
    submitBtn.classList.remove("loading");
  }
});

function showFieldErrors(details) {
  let shown = false;
  for (const d of details) {
    const name = d.loc?.[d.loc.length - 1];
    const el = form.elements[name];
    const field = el?.closest?.(".field") || el?.[0]?.closest(".field");
    if (field) {
      setError(field, d.msg);
      shown = true;
    }
  }
  if (!shown) showError(details.map((d) => d.msg).join(" "));
}

function showState(id) {
  for (const s of ["empty", "result", "error"]) $(`#state-${s}`).hidden = s !== id;
}

function showError(message) {
  $("#error-text").textContent = message;
  showState("error");
  document.documentElement.style.removeProperty("--rank");
}

/* ---------- result ---------- */
const rankOf = (rating) => [...RANKS].reverse().find(([from]) => rating >= from) || RANKS[0];
const pct = (rating) => ((Math.min(Math.max(rating, MIN), MAX) - MIN) / (MAX - MIN)) * 100;
const SUPERSCRIPT = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };

function formatConstraint(log10) {
  if (!log10) return "—";
  const exp = Math.floor(log10 + 1e-9);
  const mult = Math.round(10 ** (log10 - exp));
  const power = "10" + String(exp).split("").map((c) => SUPERSCRIPT[c]).join("");
  return mult > 1 ? `${mult}·${power}` : power;
}

function divisionLabel(value) {
  const found = DIVISIONS.find(([v]) => v && v === value);
  return found ? found[1] : "unknown";
}

function renderSignals(s, payload) {
  const yes = (v) => (v ? `<b class="yes">yes</b>` : "<b>no</b>");
  const items = [
    ["Round", `<b>${divisionLabel(payload.division)}</b>`],
    ["Problem letter", payload.index ? `<b>${payload.index}</b>` : "<b>unknown</b>"],
    ["Solution tags", payload.tags?.length ? `<b>${payload.tags.length}</b>` : "<b>none</b>"],
    ["Largest bound", `<b>${formatConstraint(s.max_constraint_log10)}</b>`],
    ["Time limit", `<b>${s.time_limit_s} s</b>`],
    ["Memory limit", `<b>${Math.round(2 ** s.log_memory_mb)} MB</b>`],
    ["Statement", `<b>${Math.round(Math.exp(s.log_body_words) - 1)} words</b>`],
    ["Formulas", `<b>${Math.round(Math.exp(s.log_formulas) - 1)}</b>`],
    ["Answer modulo", yes(s.has_modulo)],
    ["Multiple tests", yes(s.multi_test)],
    ["Interactive", yes(s.interactive)],
    ["Easy / Hard version", yes(s.is_version)],
  ];
  $("#signals").innerHTML = items.map(([k, v]) => `<li><span>${k}</span>${v}</li>`).join("");
}

function countUp(el, target) {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const start = MIN;
  const t0 = performance.now();
  const duration = reduce ? 0 : 900;
  const frame = (now) => {
    const t = duration ? Math.min((now - t0) / duration, 1) : 1;
    const eased = 1 - (1 - t) ** 3;
    el.textContent = Math.round(start + (target - start) * eased);
    if (t < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function usageNote(r, payload) {
  const used = [r.used_division && "round", r.used_letter && "letter", r.used_tags && "tags"]
    .filter(Boolean);
  let note = used.length ? `uses the statement + ${used.join(" + ")}` : "uses the statement only";
  if (payload.tags?.length && !r.used_tags)
    note += " (tags skipped: the model without them is more accurate here)";
  else if (!r.used_letter)
    note += " · choose the round and the letter for a much sharper estimate";
  return note;
}

function showResult(r, payload = lastPayload) {
  const [, name, color] = rankOf(r.rating);
  document.documentElement.style.setProperty("--rank", cssVar(color));

  $("#tier").textContent = `${name} level`;
  countUp($("#rating"), r.rating);
  $("#low").textContent = r.low;
  $("#high").textContent = r.high;
  $("#range-sub").textContent =
    `80% range · it contained the true rating for ${Math.round(r.coverage * 100)}% of problems from unseen contests`;

  showState("result");
  const span = $("#span");
  span.style.left = `${pct(r.low)}%`;
  span.style.width = `${Math.max(pct(r.high) - pct(r.low), 1.2)}%`;
  $("#marker").style.left = `${pct(r.raw)}%`;

  renderSignals(r.signals, lastPayload);
  $("#model-line").textContent =
    `Model: ${r.model} · average error on unseen contests ±${Math.round(r.expected_error)} · ` +
    usageNote(r, payload);

  if (matchMedia("(max-width: 900px)").matches) $("#result").scrollIntoView({ behavior: "smooth" });
}
