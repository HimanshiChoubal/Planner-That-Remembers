/* The Planner That Remembers: front-end. No framework. All text is inserted with textContent
   (never innerHTML), so user-provided and remembered text cannot inject markup. */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const body = document.body;

  const h = (tag, props = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === false || v == null) continue;
      if (k === "class") e.className = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return e;
  };
  const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); return el; };

  async function api(path, { method = "GET", body: payload } = {}) {
    const res = await fetch(path, {
      method, credentials: "same-origin",
      headers: payload ? { "Content-Type": "application/json" } : {},
      body: payload ? JSON.stringify(payload) : undefined,
    });
    if (res.status === 401 && body.dataset.page === "app") { location.href = "/login"; return null; }
    const data = res.status === 204 ? null : await res.json().catch(() => null);
    if (!res.ok) {
      const d = data && data.detail;
      const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : res.statusText;
      throw new Error(msg || "Request failed");
    }
    return data;
  }

  function toast(message, kind = "") {
    const t = h("div", { class: `toast ${kind}`, role: "status" }, message);
    $("#toasts").append(t);
    setTimeout(() => t.remove(), 4500);
  }
  const guard = (fn) => async (...args) => { try { return await fn(...args); } catch (e) { toast(e.message, "error"); } };

  /* ------------------------------------------------------------------ login page */
  function initLogin() {
    const err = $("#auth-error");
    const fail = (m) => { err.textContent = m; err.classList.remove("hidden"); };
    $$("[data-tab]").forEach((b) => b.addEventListener("click", () => {
      $$("[data-tab]").forEach((x) => x.classList.toggle("active", x === b));
      $("#form-signin").classList.toggle("hidden", b.dataset.tab !== "signin");
      $("#form-register").classList.toggle("hidden", b.dataset.tab !== "register");
      const demo = $("#form-demo"); if (demo) demo.classList.toggle("hidden", b.dataset.tab !== "demo");
      err.classList.add("hidden");
    }));
    const go = async (path, payload) => {
      try { await api(path, { method: "POST", body: payload }); location.href = "/app"; } catch (e) { fail(e.message); }
    };
    $("#form-signin").addEventListener("submit", (e) => { e.preventDefault(); go("/auth/login", { email: $("#si-email").value, password: $("#si-password").value }); });
    $("#form-register").addEventListener("submit", (e) => {
      e.preventDefault();
      go("/auth/register", { display_name: $("#rg-name").value, email: $("#rg-email").value, password: $("#rg-password").value, region: $("#rg-region").value });
    });
    $$("[data-persona]").forEach((b) => b.addEventListener("click", () => go("/auth/guest", { persona_id: b.dataset.persona })));
  }

  /* ------------------------------------------------------------------------ app */
  const cfg = { currency: body.dataset.currency, locale: body.dataset.locale };
  const money = (v, digits = 0) => new Intl.NumberFormat(cfg.locale, { style: "currency", currency: cfg.currency, maximumFractionDigits: digits, minimumFractionDigits: digits }).format(v);
  const minor = (m) => money((m || 0) / 100, 2);
  const state = { sessionId: null, charts: [], hadAssets: false, hadDebts: false };

  const PRIORITY = (p) => (p <= 2 ? ["Do first", "risk"] : p === 3 ? ["Soon", "watch"] : ["Later", "info"]);
  const isMoney = (o) => o && typeof o === "object" && "minor" in o && "display" in o;
  const labelize = (k) => k.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());

  function showView(name) {
    $$(".page").forEach((p) => p.classList.toggle("hidden", p.id !== `view-${name}`));
    $$("[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    const loaders = { overview: loadOverview, chat: loadChat, whatif: loadWhatIf, memory: loadMemory, history: loadHistory, profile: loadProfile };
    guard(loaders[name])();
    if (name === "whatif") setTimeout(() => state.charts.forEach((c) => c.resize()), 50);
  }

  /* Why? drawer */
  const drawer = $("#drawer"), scrim = $("#scrim");
  const closeDrawer = () => { drawer.classList.remove("open"); scrim.classList.remove("open"); drawer.setAttribute("aria-hidden", "true"); };
  const openDrawer = () => { drawer.classList.add("open"); scrim.classList.add("open"); drawer.setAttribute("aria-hidden", "false"); $("#drawer-close").focus(); };
  const describeMemory = (m) => {
    const c = m.content || {};
    switch (m.kind) {
      case "goal": return `${c.name}: target ${c.target ? minor(c.target.minor) : "?"}${c.deadline ? ` by ${c.deadline}` : ""}`;
      case "risk_profile": return `Risk tolerance ${c.tolerance}${c.max_equity_share != null ? `, equity cap ${Math.round(c.max_equity_share * 100)}%` : ""}`;
      case "constraint": return c.description + (c.max_value != null ? ` (limit ${c.max_value})` : "");
      case "finding": return c.statement;
      case "income_pattern": return `Income is ${c.kind} (variability ${Number(c.monthly_cv || 0).toFixed(2)})`;
      case "life_event": return c.description;
      case "dependent": return `Dependent: ${c.relation}`;
      case "decision": case "rejected_decision": return c.summary;
      default: return JSON.stringify(c);
    }
  };
  const memoryCard = (m) => h("div", { class: "card stack" },
    h("div", { class: "row wrap" }, h("span", { class: "chip accent" }, labelize(m.kind)), h("span", { class: "chip" }, `learned by ${m.agent}`), h("span", { class: `chip ${m.visibility === "shared" ? "good" : ""}` }, m.visibility)),
    h("p", {}, describeMemory(m)));

  const openWhy = guard(async (traceId) => {
    const body_ = clear($("#drawer-body")); body_.append(h("div", { class: "skeleton" })); openDrawer();
    const w = await api(`/api/why/${traceId}`);
    clear(body_).append(
      h("div", { class: "stack" }, h("span", { class: "chip accent" }, `${w.agent} agent`), h("h3", {}, w.recommendation), h("p", { class: "quote" }, w.reasoning)),
      h("div", { class: "stack" }, h("h3", {}, "Memories used"),
        w.memories.length ? w.memories.map(memoryCard) : h("p", { class: "muted" }, "This used your profile data directly; no stored memories.")),
      h("div", { class: "stack" }, h("h3", {}, "Rules cited"),
        w.knowledge.length ? w.knowledge.map((k) => h("div", { class: "card stack" }, h("strong", {}, k.title), h("p", { class: "muted" }, k.text), h("span", { class: "mono faint" }, k.id))) : h("p", { class: "muted" }, "No knowledge-base rules cited.")),
      h("div", { class: "stack" }, h("h3", {}, "Numbers behind it"),
        h("div", { class: "kv" }, Object.entries(w.outputs || {}).flatMap(([k, v]) => [h("dt", {}, labelize(k)), h("dd", {}, v == null ? "-" : String(v))]))),
      h("p", { class: "faint mono" }, `trace ${w.trace_id} · tokens in ${w.tokens.in}, out ${w.tokens.out}`));
  });
  $("#drawer-close").addEventListener("click", closeDrawer);
  scrim.addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

  /* Overview */
  function recCard(r) {
    const [label, tone] = PRIORITY(r.priority);
    return h("article", { class: "rec" },
      h("div", { class: "row wrap spread" }, h("div", { class: "row wrap" }, h("span", { class: `chip ${tone}` }, label), h("span", { class: "chip" }, r.agent)),
        h("button", { class: "btn small", type: "button", onclick: () => openWhy(r.trace_id) }, "Why?")),
      h("h3", {}, r.title), h("p", {}, r.summary));
  }
  function sectionBlock(agent, data) {
    const rows = [];
    const walk = (prefix, v) => {
      if (isMoney(v)) rows.push([prefix, v.display]);
      else if (Array.isArray(v)) v.forEach((x, i) => (typeof x === "object" && x !== null ? walk(`${prefix} ${i + 1}`, x) : rows.push([`${prefix} ${i + 1}`, String(x)])));
      else if (v && typeof v === "object") Object.entries(v).forEach(([k, x]) => walk(prefix ? `${prefix} / ${labelize(k)}` : labelize(k), x));
      else if (v !== null && v !== undefined && v !== "") rows.push([prefix, String(v)]);
    };
    walk("", data);
    return h("details", { class: "section" }, h("summary", {}, labelize(agent)),
      h("dl", { class: "kv" }, rows.slice(0, 40).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])));
  }
  async function loadOverview() {
    const metrics = clear($("#metrics")), recs = clear($("#recs")), sections = clear($("#sections")), qs = clear($("#questions"));
    metrics.append(...[1, 2, 3, 4].map(() => h("div", { class: "skeleton" })));
    let latest = null;
    try { latest = await api("/api/plan"); } catch (e) { if (!/No plan/.test(e.message)) throw e; }
    clear(metrics);
    if (!latest) {
      $("#plan-meta").textContent = "No plan yet";
      recs.append(h("div", { class: "empty" }, h("strong", {}, "Let's build your first plan"), h("p", {}, "Add your details in Profile, then ask for a full plan."),
        h("div", { class: "row" }, h("button", { class: "btn", type: "button", "data-goto": "profile", onclick: () => showView("profile") }, "Set up profile"),
          h("button", { class: "btn primary", type: "button", onclick: () => showView("chat") }, "Ask for a plan"))));
      $("#questions-card").classList.add("hidden");
      return;
    }
    const plan = latest.plan;
    $("#plan-meta").textContent = `Version ${latest.version} · ${latest.note || "Plan"} · as of ${plan.as_of}`;
    (plan.headline || []).forEach((m) => metrics.append(h("div", { class: "card metric" }, h("span", { class: "muted" }, m.label),
      h("span", { class: "value" }, m.display), h("span", { class: `chip ${m.status}` }, h("span", { class: `dot ${m.status}` }), m.status))));
    plan.recommendations.forEach((r) => recs.append(recCard(r)));
    Object.entries(plan.sections).forEach(([a, d]) => sections.append(sectionBlock(a, d)));
    const open = plan.open_questions || [];
    $("#questions-card").classList.toggle("hidden", open.length === 0);
    [...new Set(open.map((q) => q.question))].slice(0, 6).forEach((q) => qs.append(h("p", {}, q)));
  }

  /* Chat */
  const PROMPTS = ["Give me a full plan", "How should I handle my debt?", "How much should I keep as an emergency fund?", "Am I on track for retirement?", "Which tax regime is better for me?"];
  function addBubble(role, text, extras = []) {
    const b = h("div", { class: `bubble ${role}` }, text);
    if (extras.length) b.append(h("div", { class: "meta" }, extras));
    $("#messages").append(b); b.scrollIntoView({ block: "end" }); return b;
  }
  async function loadChat() {
    const sel = clear($("#session-select"));
    sel.append(h("option", { value: "" }, "New session"));
    (await api("/api/sessions")).forEach((s) => sel.append(h("option", { value: s.session_id }, `${s.title || "Chat"} (${s.messages})`)));
    sel.value = state.sessionId || "";
    clear($("#prompts")).append(...PROMPTS.map((p) => h("button", { type: "button", onclick: () => sendChat(p) }, p)));
    if (state.sessionId) await showSession(state.sessionId);
    else { clear($("#messages")); addBubble("system", "Hi! Ask me anything about your finances, or tell me about a life event. I remember what you tell me across sessions."); }
  }
  async function showSession(id) {
    state.sessionId = id || null; clear($("#messages"));
    if (!id) return;
    (await api(`/api/sessions/${id}/messages`)).forEach((m) => addBubble(m.role === "user" ? "user" : "system", m.content));
  }
  async function sendChat(text, lifeEvent) {
    const send = $("#chat-send"); send.disabled = true;
    addBubble("user", text);
    const pending = addBubble("system", "Thinking...");
    try {
      const r = await api("/api/chat", { method: "POST", body: { text, session_id: state.sessionId, life_event: lifeEvent || null } });
      state.sessionId = r.session_id; pending.remove();
      const extras = [];
      if (r.version) extras.push(h("span", { class: "chip accent" }, `Plan v${r.version}`));
      r.conflicts.forEach((c) => extras.push(h("span", { class: `chip ${c.severity === "block" ? "risk" : "watch"}` }, c.kind.replace(/_/g, " "))));
      if (r.diff && r.diff.changes.length) extras.push(h("span", { class: "chip info" }, `${r.diff.changes.length} changes`));
      const b = addBubble("system", r.reply, extras);
      if (r.version) toast(`Plan updated to version ${r.version}`, "ok");
      if (lifeEvent) { $("#event-form").classList.add("hidden"); }
    } catch (e) { pending.remove(); addBubble("system", `Sorry, something went wrong: ${e.message}`); } finally { send.disabled = false; }
  }
  $("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); const i = $("#chat-input"), t = i.value.trim(); if (t) { i.value = ""; sendChat(t); } });
  $("#session-select").addEventListener("change", (e) => guard(showSession)(e.target.value));
  $("#new-session").addEventListener("click", () => { state.sessionId = null; guard(loadChat)(); });
  $("#toggle-event").addEventListener("click", () => $("#event-form").classList.toggle("hidden"));
  $("#event-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const num = (id) => { const v = $(id).value; return v === "" ? null : v; };
    const type = $("#ev-type").value;
    sendChat(`Life event: ${type.replace(/_/g, " ")}`, { event: type, description: $("#ev-desc").value, monthly_income_delta: num("#ev-income"), monthly_expense_delta: num("#ev-expense"), one_off_amount: num("#ev-oneoff") });
  });

  /* What-if */
  async function loadWhatIf() {
    const picks = clear($("#scenario-picks"));
    (await api("/api/whatif/scenarios")).forEach((s, i) => picks.append(h("label", { class: "row" }, h("input", { type: "checkbox", value: s.id, checked: i === 0, class: "scn" }), s.label)));
  }
  function fanChart(el, scenario, baseline) {
    const months = scenario.trajectory.p50.map((_, i) => i);
    const chart = echarts.init(el, null, { renderer: "canvas" }); state.charts.push(chart);
    const axis = { axisLabel: { color: "#9696ad" }, axisLine: { lineStyle: { color: "#30303f" } }, splitLine: { lineStyle: { color: "#1c1c28" } } };
    chart.setOption({
      backgroundColor: "transparent", animation: false, grid: { left: 70, right: 20, top: 30, bottom: 40 }, legend: { textStyle: { color: "#9696ad" }, top: 0 },
      tooltip: { trigger: "axis", valueFormatter: (v) => money(v) },
      xAxis: { type: "category", data: months, name: "Month", nameTextStyle: { color: "#9696ad" }, ...axis },
      yAxis: { type: "value", axisLabel: { color: "#9696ad", formatter: (v) => money(v) }, splitLine: axis.splitLine },
      series: [
        { name: "10th pct", type: "line", data: scenario.trajectory.p10, lineStyle: { opacity: 0 }, stack: "band", symbol: "none", tooltip: { show: false } },
        { name: "Likely range", type: "line", data: scenario.trajectory.p90.map((v, i) => v - scenario.trajectory.p10[i]), lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(117,102,255,.22)" }, stack: "band", symbol: "none", tooltip: { show: false } },
        { name: "With event (median)", type: "line", data: scenario.trajectory.p50, symbol: "none", lineStyle: { color: "#9d92ff", width: 2.5 } },
        { name: "No event (median)", type: "line", data: baseline.trajectory.p50, symbol: "none", lineStyle: { color: "#3ddc97", width: 2, type: "dashed" } },
      ],
    });
  }
  $("#run-whatif").addEventListener("click", guard(async () => {
    const ids = $$(".scn:checked").map((c) => c.value);
    if (!ids.length) { toast("Pick at least one scenario", "error"); return; }
    const out = clear($("#whatif-results")); out.append(h("div", { class: "skeleton" }));
    const btn = $("#run-whatif"); btn.disabled = true;
    try {
      const r = await api("/api/whatif", { method: "POST", body: { scenarios: ids, episodes: 20 } });
      clear(out); state.charts.forEach((c) => c.dispose()); state.charts = [];
      for (const [sid, sc] of Object.entries(r.scenarios)) {
        if (sid === "baseline") continue;
        const wf = sc.strategies.waterfall, base = r.scenarios.baseline.strategies.waterfall;
        const chartEl = h("div", { class: "chart" });
        const rows = Object.entries(sc.strategies).map(([name, s]) => h("tr", {}, h("td", {}, labelize(name)), h("td", {}, money(s.final_net_worth.p50)),
          h("td", {}, `${money(s.final_net_worth.p10)} to ${money(s.final_net_worth.p90)}`), h("td", {}, `${s.impact_vs_baseline.net_worth_p50 >= 0 ? "+" : ""}${money(s.impact_vs_baseline.net_worth_p50)}`),
          h("td", {}, `${s.min_runway_months.toFixed(1)} mo`), h("td", {}, s.credit_months.toFixed(1)), h("td", {}, `${Math.round(s.goals_funded * 100)}%`)));
        out.append(h("div", { class: "card stack" }, h("h2", {}, sc.label),
          h("p", { class: "muted" }, `Median net worth after ${r.horizon_months} months changes by ${money(wf.impact_vs_baseline.net_worth_p50)} and lowest emergency runway moves ${wf.impact_vs_baseline.min_runway_months.toFixed(1)} months under the priority rules.`),
          chartEl,
          h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Strategy", "Median net worth", "10th to 90th percentile", "vs no event", "Lowest runway", "Months on credit", "Goals funded"].map((t) => h("th", {}, t)))), h("tbody", {}, rows)))));
        fanChart(chartEl, wf, base);
      }
      out.append(h("p", { class: "faint" }, r.note));
    } finally { btn.disabled = false; }
  }));
  window.addEventListener("resize", () => state.charts.forEach((c) => c.resize()));

  /* Memory */
  async function loadMemory() {
    const m = await api("/api/memories");
    const fill = (id, items, empty) => { const el = clear($(id)); items.length ? el.append(...items.map(memoryCard)) : el.append(h("div", { class: "empty" }, empty)); };
    fill("#mem-shared", m.shared, "Nothing shared yet. Chat with me or add goals in Profile.");
    fill("#mem-private", m.private, "No private notes. Agents share what they learn so every agent benefits.");
  }

  /* History */
  async function loadHistory() {
    const versions = await api("/api/plan/versions");
    const list = clear($("#history-list"));
    if (!versions.length) { list.append(h("div", { class: "empty" }, "No plan versions yet. Ask for a plan in Chat.")); return; }
    versions.slice().reverse().forEach((v) => list.append(h("div", { class: "card row spread" }, h("div", {}, h("strong", {}, `Version ${v.version}`), h("p", { class: "muted" }, v.note || "Plan update")), h("span", { class: "mono faint" }, v.created_at.slice(0, 16).replace("T", " ")))));
    for (const id of ["#diff-old", "#diff-new"]) { const s = clear($(id)); versions.forEach((v) => s.append(h("option", { value: v.version }, `Version ${v.version}`))); }
    $("#diff-old").value = versions.length > 1 ? versions[versions.length - 2].version : versions[0].version; $("#diff-new").value = versions[versions.length - 1].version;
  }
  $("#run-diff").addEventListener("click", guard(async () => {
    const d = await api(`/api/plan/diff?old=${$("#diff-old").value}&new=${$("#diff-new").value}`);
    const out = clear($("#diff-result"));
    if (!d.changes.length && !d.recommendations.length) { out.append(h("div", { class: "empty" }, "No differences between these versions.")); return; }
    out.append(h("h2", {}, `Changes from v${d.from} to v${d.to}`));
    d.recommendations.forEach((r) => out.append(h("div", { class: "card stack" }, h("div", { class: "row wrap spread" }, h("div", { class: "row wrap" }, h("span", { class: `chip ${r.kind === "removed" ? "risk" : r.kind === "added" ? "good" : "watch"}` }, r.kind), h("span", { class: "chip" }, r.agent)),
      r.trace_id ? h("button", { class: "btn small", type: "button", onclick: () => openWhy(r.trace_id) }, "Why?") : null), h("strong", {}, r.title), r.after ? h("p", { class: "muted" }, r.after) : null)));
    if (d.changes.length) out.append(h("div", { class: "card table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Where", "Before", "After"].map((t) => h("th", {}, t)))),
      h("tbody", {}, d.changes.slice(0, 80).map((c) => h("tr", {}, h("td", { class: "mono" }, c.path), h("td", {}, c.before ?? "-"), h("td", {}, c.after ?? "-")))))));
  }));

  /* Profile */
  const rowInputs = (cols) => cols.map(([id, label, type, extra]) => h("div", { class: "field" }, h("label", {}, label), h("input", { "data-f": id, type: type || "text", step: type === "number" ? "any" : null, ...(extra || {}) })));
  function addRow(container, cols, values = {}) {
    const r = h("div", { class: "rows-edit" }, ...rowInputs(cols), h("button", { class: "btn small", type: "button", onclick: () => r.remove() }, "Remove"));
    Object.entries(values).forEach(([k, v]) => { const i = $(`[data-f="${k}"]`, r); if (i && v != null) i.value = v; });
    container.append(r); return r;
  }
  const ASSET_COLS = [["name", "Name"], ["kind", "Type (cash, savings, investments, retirement, property, vehicle, other)"], ["value", "Value", "number"]];
  const DEBT_COLS = [["name", "Name"], ["balance", "Balance", "number"], ["apr", "Interest rate (0.2199 = 21.99%)", "number"], ["min_payment", "Minimum payment", "number"]];
  const val = (id) => { const v = $(id).value; return v === "" ? null : v; };
  async function loadProfile() {
    const p = await api("/api/profile");
    const mj = (v) => (v == null ? "" : (v / 100).toFixed(2));
    $("#pf-age").value = p.age ?? ""; $("#pf-retire").value = p.retirement_age ?? ""; $("#pf-dependents").value = p.dependents ?? 0;
    $("#pf-income").value = mj(p.monthly_gross_income); $("#pf-expenses").value = mj(p.monthly_expenses); $("#pf-essential").value = mj(p.monthly_essential_expenses);
    $("#pf-retcontrib").value = mj(p.monthly_retirement_contribution);
    const regimes = p.region === "in" ? ["new", "old"] : ["standard"];
    const sel = clear($("#pf-regime")); regimes.forEach((r) => sel.append(h("option", { value: r }, r))); sel.value = p.tax_regime || regimes[0];
    $("#pf-insurance").value = p.insurance_covered == null ? "" : String(p.insurance_covered);
    state.hadAssets = p.assets != null; state.hadDebts = p.debts != null; $("#no-debts").checked = Array.isArray(p.debts) && p.debts.length === 0;
    const ar = clear($("#asset-rows")), dr = clear($("#debt-rows"));
    (p.assets || []).forEach((a) => addRow(ar, ASSET_COLS, { name: a.name, kind: a.kind, value: mj(a.value) }));
    (p.debts || []).forEach((d) => addRow(dr, DEBT_COLS, { name: d.name, balance: mj(d.balance), apr: d.apr, min_payment: mj(d.min_payment) }));
  }
  const collect = (container, cols) => $$(".rows-edit", container).map((r) => Object.fromEntries(cols.map(([id]) => [id, $(`[data-f="${id}"]`, r).value])));
  $("#add-asset").addEventListener("click", () => addRow($("#asset-rows"), ASSET_COLS, { kind: "savings" }));
  $("#add-debt").addEventListener("click", () => addRow($("#debt-rows"), DEBT_COLS));
  $("#profile-form").addEventListener("submit", guard(async (e) => {
    e.preventDefault();
    const ins = $("#pf-insurance").value;
    const assetRows = collect($("#asset-rows"), ASSET_COLS).filter((a) => a.name && a.value !== "").map((a) => ({ name: a.name, kind: a.kind || "other", value: a.value }));
    const debtRows = collect($("#debt-rows"), DEBT_COLS).filter((d) => d.name && d.balance !== "").map((d) => ({ name: d.name, balance: d.balance, apr: d.apr || "0", min_payment: d.min_payment || "0" }));
    await api("/api/profile", { method: "PUT", body: {
      age: val("#pf-age") && Number(val("#pf-age")), retirement_age: val("#pf-retire") && Number(val("#pf-retire")), dependents: Number($("#pf-dependents").value || 0),
      monthly_gross_income: val("#pf-income"), monthly_expenses: val("#pf-expenses"), monthly_essential_expenses: val("#pf-essential"), monthly_retirement_contribution: val("#pf-retcontrib"),
      tax_regime: $("#pf-regime").value, insurance_covered: ins === "" ? null : ins === "true",
      assets: assetRows.length || state.hadAssets ? assetRows : undefined,
      debts: $("#no-debts").checked ? [] : debtRows.length || state.hadDebts ? debtRows : undefined,
    } });
    toast("Profile saved", "ok");
  }));
  const post = (path, payload, msg) => guard(async () => { await api(path, { method: "POST", body: payload }); toast(msg, "ok"); })();
  $("#risk-form").addEventListener("submit", (e) => { e.preventDefault(); post("/api/memories", { kind: "risk_profile", tolerance: $("#rk-tol").value, max_equity_share: val("#rk-cap") && Number(val("#rk-cap")) }, "Risk comfort saved"); });
  $("#goal-form").addEventListener("submit", (e) => { e.preventDefault(); post("/api/memories", { kind: "goal", name: $("#gl-name").value, target: $("#gl-target").value, saved: val("#gl-saved"), deadline: $("#gl-deadline").value }, "Goal added"); e.target.reset(); });
  $("#constraint-form").addEventListener("submit", (e) => { e.preventDefault(); post("/api/memories", { kind: "constraint", description: $("#cn-desc").value, subject: "investing", hard: true, max_value: val("#cn-max") && Number(val("#cn-max")) }, "Rule added"); e.target.reset(); });

  function initApp() {
    $$("[data-view]").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
    $$("[data-goto]").forEach((b) => b.addEventListener("click", () => showView(b.dataset.goto)));
    $("#refresh-plan").addEventListener("click", () => guard(loadOverview)());
    $("#logout").addEventListener("click", async () => { await api("/auth/logout", { method: "POST" }); location.href = "/login"; });
    showView("overview");
  }

  if (body.dataset.page === "login") initLogin();
  else if (body.dataset.page === "app") initApp();
})();
