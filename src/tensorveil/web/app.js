const $ = (id) => document.getElementById(id);
const chartContext = $("trainingChart").getContext("2d");
const chart = new Chart(chartContext, {
  type: "line",
  data: {
    labels: [],
    datasets: [
      { label: "Parameter 1", data: [], borderColor: "#68e6f3", backgroundColor: "#68e6f322", tension: .35, pointRadius: 0, borderWidth: 2 },
      { label: "Parameter 2", data: [], borderColor: "#9b8cff", tension: .35, pointRadius: 0, borderWidth: 2 },
      { label: "Parameter 3", data: [], borderColor: "#61dcae", tension: .35, pointRadius: 0, borderWidth: 2 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { display: false }, tooltip: { mode: "index", intersect: false } },
    scales: {
      x: { grid: { color: "#202d403f" }, ticks: { color: "#8292aa", font: { family: "DM Mono", size: 9 } } },
      y: { grid: { color: "#202d40" }, ticks: { color: "#8292aa", font: { family: "DM Mono", size: 9 } } }
    }
  }
});

function render(data) {
  $("roundValue").innerHTML = String(data.round).padStart(2, "0") + " <small>/ 20</small>";
  $("engineStatus").textContent = data.status.toUpperCase();
  const history = data.history || [];
  chart.data.labels = history.map(point => point.round);
  chart.data.datasets.forEach((dataset, index) => {
    dataset.data = history.map(point => point.weights[index]);
  });
  chart.update();
  const progress = Math.round((data.round / data.total_rounds) * 100);
  $("progressText").textContent = progress + "%";
  $("progressBar").style.width = progress + "%";
}

async function refresh() {
  try {
    const response = await fetch("/api/metrics");
    if (response.ok) render(await response.json());
  } catch (error) {
    $("runNote").textContent = "Could not reach the local API.";
  }
}

$("runButton").addEventListener("click", async () => {
  const button = $("runButton");
  button.disabled = true;
  button.innerHTML = "<span>…</span> Training in progress";
  $("runNote").textContent = "Running local federated-learning simulation…";
  try {
    const response = await fetch("/api/train", { method: "POST" });
    if (!response.ok) throw new Error("Training request failed");
    const data = await response.json();
    render(data);
    $("runNote").textContent = "Training completed successfully. Model weights updated.";
  } catch (error) {
    $("runNote").textContent = error.message + ". Check the server terminal.";
  } finally {
    button.disabled = false;
    button.innerHTML = "<span>▶</span> Run training again";
  }
});

refresh();
