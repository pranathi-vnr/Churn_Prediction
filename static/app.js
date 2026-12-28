"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
const pct = (x, digits = 1) => (100 * x).toFixed(digits) + "%";
let page = 1;
let requestId = 0;

function monthName(ym) {
  const [y, m] = ym.split("-").map(Number);
  return new Date(y, m - 1, 1).toLocaleString("en-US", { month: "long", year: "numeric" });
}

async function getJSON(url) {
  const response = await fetch(url);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function showError(error) {
  $("error").textContent = error.message;
  $("error").hidden = false;
}

function query() {
  return new URLSearchParams({
    period: $("period").value, scope: $("scope").value,
    risk: $("risk").value, q: $("search").value.trim(),
  });
}

function drawReasons(items) {
  const chart = $("reasonChart");
  chart.replaceChildren();
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "bar";
    const label = document.createElement("span");
    label.textContent = item.reason;
    const track = document.createElement("div");
    const fill = document.createElement("i");
    fill.style.width = pct(item.share);
    track.append(fill);
    const value = document.createElement("b");
    value.textContent = pct(item.share, 0);
    value.title = `${fmt(item.customers)} customers`;
    row.append(label, track, value);
    chart.append(row);
  }
}

async function loadSummary() {
  const period = $("period").value;
  const data = await getJSON(`/api/summary?period=${period}`);
  if (period !== $("period").value) return;   // the month was changed meanwhile
  const r = data.report, m = r.metrics, lift = r.lift;
  const test = monthName(r.test_month);

  $("monthNote").textContent = period === "test"
    ? `Previous month: ${test}. You can see who actually cancelled.`
    : `Upcoming month: ${monthName(r.forecast_month)}. It is not yet known who will cancel.`;
  $("total").textContent = fmt(data.total_customers);
  $("high").textContent = fmt(data.risk_counts.High);
  $("contact").textContent = fmt(data.contact_first);
  $("chartNote").textContent =
    `Share of the ${fmt(data.contact_first)} customers to contact first. ` +
    "A customer can have more than one reason.";
  drawReasons(data.reason_summary);

  // Model Insights always describes the previous (tested) month.
  $("testedOn").textContent =
    `Measured on ${test}, a month the model did not learn from. ` +
    `${fmt(r.test_churners)} customers (${pct(r.test_churn_rate)}) cancelled.`;
  $("precision").textContent = pct(m.precision);
  $("recall").textContent = pct(m.recall);
  $("f1").textContent = m.f1.toFixed(3);
  $("auc").textContent = m.roc_auc.toFixed(3);
  const max = Math.max(lift.top_churners, lift.random_average, 1);
  $("barModel").style.width = pct(lift.top_churners / max);
  $("barRandom").style.width = pct(lift.random_average / max);
  $("valModel").textContent = lift.top_churners;
  $("valRandom").textContent = lift.random_average.toFixed(1);
  $("liftText").textContent =
    `Lift: ${lift.lift.toFixed(2)}× (target 3×, ${lift.lift >= 3 ? "met" : "not met"}). ` +
    `The top 500 included ${pct(lift.share_of_churners_reached)} of all cancellations.`;
  $("samplingNote").textContent =
    `“Random 500” is the average of ${fmt(lift.random_draws)} random samples ` +
    `(90% fell between ${lift.random_p05.toFixed(0)} and ${lift.random_p95.toFixed(0)}). ` +
    `For comparison, a simple “most skipped weeks” rule reaches ${r.rule_lift.toFixed(2)}×.`;
  $("thresholdNote").textContent =
    `High risk: ${pct(r.high_risk_cutoff, 0)} or more. Medium risk: ${pct(r.medium_risk_cutoff, 0)} or more. ` +
    `Low risk: below that. Precision, recall and F1-score count a customer as flagged at ` +
    `${pct(r.threshold)} or more, a level chosen using ${monthName(r.validation_month)}.`;
}

function cell(row, text, label) {
  const td = row.insertCell();
  td.textContent = text;
  if (label) td.dataset.label = label;   // shown beside the value on phones
  return td;
}

async function loadTable() {
  const id = ++requestId;
  const params = query();
  $("download").href = `/api/customers.csv?${params}`;
  params.set("page", page);
  const data = await getJSON(`/api/customers?${params}`);
  if (id !== requestId) return;          // a newer request has replaced this one
  const showOutcome = params.get("period") === "test";
  $("outcomeHead").hidden = !showOutcome;
  const body = $("rows");
  body.replaceChildren();
  for (const item of data.rows) {
    const row = body.insertRow();
    cell(row, item.rank, "Priority");
    cell(row, item.customer_id, "Customer ID");
    const badge = document.createElement("span");
    badge.className = `badge ${item.risk_level}`;
    badge.textContent = `${item.risk_level} · ${pct(item.probability, 0)}`;
    cell(row, "", "Cancellation risk").append(badge);
    cell(row, item.reasons.split("; ").join("\n"), "Why they might leave");
    cell(row, item.action.split("; ").join("\n"), "Suggested action");
    if (showOutcome) cell(row, item.churned ? "Yes" : "No", "Subscription cancelled?");
  }
  if (!data.rows.length) {
    const td = cell(body.insertRow(), "No customers match these filters.");
    td.colSpan = showOutcome ? 6 : 5;
  }
  const pages = Math.max(Math.ceil(data.total / data.page_size), 1);
  $("count").textContent = `${fmt(data.total)} customers · page ${page} of ${fmt(pages)}`;
  $("prev").disabled = page <= 1;
  $("next").disabled = page >= pages;
}

const refreshTable = () => { page = 1; loadTable().catch(showError); };
$("period").addEventListener("change", () => { loadSummary().catch(showError); refreshTable(); });
$("risk").addEventListener("change", refreshTable);
$("scope").addEventListener("change", refreshTable);
let timer;
$("search").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(refreshTable, 250); });
$("prev").addEventListener("click", () => { page -= 1; loadTable().catch(showError); });
$("next").addEventListener("click", () => { page += 1; loadTable().catch(showError); });

loadSummary().catch(showError);
loadTable().catch(showError);
