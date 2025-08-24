// static/app.js
function addRow() {
  const container = document.getElementById("inputs");
  const div = document.createElement("div");
  div.className = "row";
  div.innerHTML = `
    <input class="ticker" placeholder="Ticker (e.g., HDFCBANK.NS)" />
    <input class="weight" placeholder="Weight (e.g., 0.18)" type="number" step="0.01" />
    <button class="btn remove" onclick="removeRow(this)">✕</button>
  `;
  container.appendChild(div);
}

function removeRow(btn) {
  const row = btn.closest(".row");
  if (row) row.remove();
}

function setStatus(msg, isError=false) {
  const s = document.getElementById("status");
  s.textContent = msg;
  s.style.color = isError ? "crimson" : "";
}

async function runAnalysis() {
  setStatus("Validating inputs...");
  const rows = document.querySelectorAll("#inputs .row");
  let portfolio = [];
  rows.forEach(r => {
    const ticker = r.querySelector(".ticker").value.trim();
    const wStr = r.querySelector(".weight").value;
    const w = parseFloat(wStr);
    if (ticker && !isNaN(w) && w > 0) {
      portfolio.push({ ticker: ticker.toUpperCase(), weight: w });
    }
  });
  if (portfolio.length === 0) {
    setStatus("Add at least one valid ticker with positive weight.", true);
    return;
  }
  const npaths = document.getElementById("npaths").value;

  setStatus("Running analysis — fetching prices and simulating (this may take a few seconds)...");

  try {
    const res = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ portfolio: portfolio, n_paths: parseInt(npaths) })
    });
    const data = await res.json();
    if (!data.success) {
      setStatus("Error: " + (data.error || "unknown"), true);
      return;
    }

    const r = data.result;
    // Show metrics
    const metricsDiv = document.getElementById("metrics");
    metricsDiv.innerHTML = "";
    const keysToShow = ["terminal_mean","terminal_std","VaR_5%","CVaR_5%","realized_terminal","realized_max_drawdown"];
    for (const k of Object.keys(r.metrics)) {
      // show core ones
    }
    // Build a clean metrics view
    const mhtml = `
      <div class="card-small"><strong>Terminal mean</strong><div>${r.metrics.terminal_mean.toFixed(4)}</div></div>
      <div class="card-small"><strong>Terminal std</strong><div>${r.metrics.terminal_std.toFixed(4)}</div></div>
      <div class="card-small"><strong>VaR 5%</strong><div>${r.metrics["VaR_5%"].toFixed(4)}</div></div>
      <div class="card-small"><strong>CVaR 5%</strong><div>${r.metrics["CVaR_5%"].toFixed(4)}</div></div>
      <div class="card-small"><strong>Realized terminal</strong><div>${r.metrics.realized_terminal.toFixed(4)}</div></div>
      <div class="card-small"><strong>Realized max drawdown</strong><div>${r.metrics.realized_max_drawdown.toFixed(4)}</div></div>
    `;
    metricsDiv.innerHTML = mhtml;

    // Show plots
    document.getElementById("plot-hist").src = "data:image/png;base64," + r.plots.histogram;
    document.getElementById("plot-bands").src = "data:image/png;base64," + r.plots.bands;
    document.getElementById("plot-draw").src = "data:image/png;base64," + r.plots.drawdown;
    document.getElementById("plot-corr").src = "data:image/png;base64," + r.plots.correlation;

    document.getElementById("results").classList.remove("hidden");
    setStatus("Analysis complete. Run ID: " + r.run_id);
  } catch (err) {
    setStatus("Error during analysis: " + err.message, true);
  }
}

// Add keyboard-friendly initial row
document.addEventListener("DOMContentLoaded", function(){
  // one initial row exists in HTML, nothing to do; but we ensure focus
  const firstTicker = document.querySelector(".ticker");
  if (firstTicker) firstTicker.focus();
});
