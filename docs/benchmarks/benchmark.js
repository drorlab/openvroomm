"use strict";

const filters = document.querySelector("#benchmark-filters");
const gpu = document.querySelector("#gpu");
const table = document.querySelector("#benchmark-table");
const speedupHeading = document.querySelector("#speedup-heading");
const title = document.querySelector("#results-title");
const context = document.querySelector("#benchmark-context");
const status = document.querySelector("#benchmark-status");
const formatRate = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const formatAtoms = new Intl.NumberFormat("en-US");

const engines = {
  openmm: "Stock OpenMM",
  openmm861: "Stock OpenMM 8.6.1",
  strict: "OpenVrooMM · Strict (exact)",
  fixed: "OpenVrooMM · Default (fixed interval)",
  amber24: "Amber24",
  amber26: "Amber26",
  gromacs: "GROMACS",
};

function createBar(engine, rate, scale) {
  const line = document.createElement("div");
  line.className = "bar-line";

  const track = document.createElement("div");
  track.className = "bar-track";
  track.setAttribute("aria-hidden", "true");
  const bar = document.createElement("span");
  bar.className = "bar " + engine;
  bar.style.setProperty("--rate", (scale > 0 ? rate / scale * 100 : 0) + "%");
  track.append(bar);

  const value = document.createElement("span");
  value.className = "bar-value";
  value.textContent = formatRate.format(rate);
  line.append(track, value);
  return line;
}

function renderComparison(systems, condition) {
  const groups = systems.map(({ label, atoms, approximateAtoms }) => {
    const rates = condition.rates[label] || {};
    const measured = Object.keys(engines).filter(engine => Number.isFinite(rates[engine]));
    return { label, atoms, approximateAtoms, rates, measured };
  }).filter(group => group.measured.length);

  const scale = Math.max(...groups.flatMap(({ rates, measured }) => measured.map(engine => rates[engine])));
  const baselineLabel = ["stock OpenMM", condition.stockOpenMMVersion].filter(Boolean).join(" ");
  speedupHeading.textContent = "Speedup vs. " + baselineLabel;
  context.textContent = [condition.gpu, condition.cutoff.toFixed(1) + " nm cutoff",
    condition.note].filter(Boolean).join(" · ");
  status.textContent = title.textContent + ". " + context.textContent + ". Speedup relative to " + baselineLabel + ".";

  for (const body of Array.from(table.tBodies)) body.remove();
  for (const { label, atoms, approximateAtoms, rates, measured } of groups) {
    const stockThroughput = rates.openmm;
    const body = table.createTBody();
    const system = document.createElement("th");
    system.scope = "rowgroup";
    system.colSpan = 3;
    system.className = "system-heading";
    system.textContent = label;
    const atomCount = document.createElement("span");
    atomCount.className = "atom-count";
    atomCount.textContent = (approximateAtoms ? "≈" : "") + formatAtoms.format(atoms) + " atoms";
    system.append(" ", atomCount);
    body.insertRow().append(system);

    for (const engine of measured) {
      const row = body.insertRow();
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = engine === "openmm" && condition.stockOpenMMVersion
        ? engines.openmm + " " + condition.stockOpenMMVersion
        : engines[engine];
      row.append(name);
      row.insertCell().append(createBar(engine, rates[engine], scale));
      const speedup = row.insertCell();
      speedup.className = "speedup-cell";
      speedup.textContent = stockThroughput > 0 ? (rates[engine] / stockThroughput).toFixed(2) + "×" : "—";
    }
  }
}

async function initializeComparison() {
  try {
    const response = await fetch("results.json");
    if (!response.ok) throw new Error("Benchmark data unavailable");
    const { systems, conditions } = await response.json();
    const byGpu = new Map(conditions.filter(item => item.mode === "single" && item.cutoff === 0.9)
      .map(item => [item.gpu, item]));
    if (!byGpu.size) throw new Error("No single-simulation results at 0.9 nm");
    gpu.replaceChildren(...Array.from(byGpu.keys(), name => new Option(name, name)));
    gpu.disabled = byGpu.size < 2;

    const update = () => renderComparison(systems, byGpu.get(gpu.value));
    gpu.addEventListener("change", update);
    update();
    filters.hidden = false;
    document.querySelector("#benchmark-results").hidden = false;
  } catch {
    context.textContent = "The comparison could not load. The full dataset is available on the methodology page.";
    status.textContent = context.textContent;
  }
}

initializeComparison();
