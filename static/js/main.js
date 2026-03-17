/**
 * main.js — PlacementAI frontend logic
 * Handles: algorithm toggle, slider updates, prediction API call, result render
 */

document.addEventListener("DOMContentLoaded", () => {

  // ── Algorithm toggle ───────────────────────────────────────────────
  const algoTabs    = document.querySelectorAll(".algo-tab");
  const algoHidden  = document.getElementById("algorithm");

  algoTabs.forEach(tab => {
    tab.addEventListener("click", () => {
      algoTabs.forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      algoHidden.value = tab.dataset.algo;
    });
  });

  // ── Slider live updates ────────────────────────────────────────────
  const sliders = [
    { id: "cgpa",     out: "cgpa-val"     },
    { id: "aptitude", out: "aptitude-val" },
    { id: "comm",     out: "comm-val"     },
    { id: "prog",     out: "prog-val"     },
    { id: "projects", out: "projects-val" },
  ];

  sliders.forEach(({ id, out }) => {
    const el  = document.getElementById(id);
    const val = document.getElementById(out);
    if (!el || !val) return;
    el.addEventListener("input", () => { val.textContent = el.value; });
  });

  // ── Prediction ─────────────────────────────────────────────────────
  const predictBtn  = document.getElementById("predict-btn");
  const btnText     = document.getElementById("btn-text");
  const btnSpinner  = document.getElementById("btn-spinner");

  if (!predictBtn) return;

  predictBtn.addEventListener("click", async () => {
    const payload = {
      cgpa:             parseFloat(document.getElementById("cgpa").value),
      aptitude_score:   parseInt(document.getElementById("aptitude").value),
      communication:    parseInt(document.getElementById("comm").value),
      programming_skill:parseInt(document.getElementById("prog").value),
      projects:         parseInt(document.getElementById("projects").value),
      internships:      parseInt(document.getElementById("internship-sel").value),
      algorithm:        document.getElementById("algorithm").value,
    };

    // Loading state
    predictBtn.disabled = true;
    btnText.textContent = "Analysing...";
    btnSpinner.classList.remove("hidden");

    try {
      const res  = await fetch("/predict", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(payload)
      });
      const data = await res.json();

      if (data.error) { showError(data.error); return; }
      renderResult(data, payload);
      renderFactorBars(payload, data.probability);

    } catch (err) {
      showError("Network error. Is the Flask server running?");
    } finally {
      predictBtn.disabled = false;
      btnText.textContent = "Predict Eligibility";
      btnSpinner.classList.add("hidden");
    }
  });

  // ── Render result ──────────────────────────────────────────────────
  function renderResult(data, input) {
    const placeholder = document.getElementById("result-placeholder");
    const card        = document.getElementById("result-card");

    if (placeholder) placeholder.classList.add("hidden");
    card.classList.remove("hidden");

    const verdictKey = data.verdict === "Eligible" ? "eligible"
                     : data.verdict === "Not Eligible" ? "ineligible"
                     : "borderline";

    const emoji = { eligible: "🎓", borderline: "📊", ineligible: "📌" }[verdictKey];

    const algoLabel = input.algorithm === "logistic"
      ? "Logistic Regression" : "Decision Tree Classifier";

    const strengthsHTML   = data.strengths.map(s   => `<li>${s}</li>`).join("");
    const improvementsHTML = data.improvements.length
      ? data.improvements.map(i => `<li>${i}</li>`).join("")
      : "<li>Keep maintaining your strong profile!</li>";

    card.innerHTML = `
      <div class="result-top">
        <div class="verdict-emoji">${emoji}</div>
        <div class="verdict-right">
          <span class="verdict-chip ${verdictKey}">${data.verdict}</span><br>
          <span class="confidence-label">${algoLabel} · ${data.confidence} confidence</span>
        </div>
        <div class="prob-display">
          <div class="prob-number ${verdictKey}">${Math.round(data.probability)}%</div>
          <div class="prob-label">placement probability</div>
        </div>
      </div>

      <div class="prob-bar-bg">
        <div class="prob-bar-fill ${verdictKey}" id="prob-fill" style="width:0%"></div>
      </div>

      <p class="result-summary">
        ${getSummary(data, input)}
      </p>

      <div class="sw-grid">
        <div class="sw-box strengths">
          <div class="sw-box-title">Strengths</div>
          <ul>${strengthsHTML}</ul>
        </div>
        <div class="sw-box weaknesses">
          <div class="sw-box-title">Areas to Improve</div>
          <ul>${improvementsHTML}</ul>
        </div>
      </div>
    `;

    // Animate probability bar
    requestAnimationFrame(() => {
      setTimeout(() => {
        const fill = document.getElementById("prob-fill");
        if (fill) fill.style.width = `${data.probability}%`;
      }, 80);
    });
  }

  // ── Generate natural language summary ─────────────────────────────
  function getSummary(data, input) {
    const prob = data.probability;
    const cgpa = input.cgpa;
    const algoName = input.algorithm === "logistic"
      ? "Logistic Regression" : "Decision Tree";

    if (prob >= 75) {
      return `Based on the <strong>${algoName}</strong> model, your profile shows strong placement potential with a ${prob.toFixed(1)}% probability. A CGPA of ${cgpa} and your skill set position you well for campus recruitment. Keep preparing for technical interviews and aptitude tests.`;
    } else if (prob >= 45) {
      return `The <strong>${algoName}</strong> model predicts a borderline result with ${prob.toFixed(1)}% placement probability. You have a reasonable academic foundation but there is room to strengthen specific areas before placements begin. Focus on the improvement areas highlighted below.`;
    } else {
      return `According to the <strong>${algoName}</strong> model, your current profile predicts ${prob.toFixed(1)}% placement probability. This indicates significant gaps that need to be addressed. Concentrate on improving the highlighted areas over the next semester for better placement outcomes.`;
    }
  }

  // ── Factor bars ────────────────────────────────────────────────────
  function renderFactorBars(input, overallProb) {
    const container = document.getElementById("factor-bars");
    if (!container) return;

    const factors = [
      { name: "CGPA",               pct: ((input.cgpa - 4) / 6) * 100,      color: "#185FA5" },
      { name: "Aptitude Score",      pct: input.aptitude_score,               color: "#3B6D11" },
      { name: "Communication",       pct: (input.communication / 10) * 100,   color: "#854F0B" },
      { name: "Programming Skills",  pct: (input.programming_skill / 10)*100, color: "#533ab7" },
      { name: "Projects",            pct: Math.min((input.projects/10)*100,100), color: "#0F6E56" },
      { name: "Internships",         pct: (input.internships / 2) * 100,      color: "#993C1D" },
    ];

    const colorForPct = (pct) =>
      pct >= 70 ? "#639922" : pct >= 40 ? "#EF9F27" : "#E24B4A";

    container.innerHTML = factors.map(f => {
      const color  = colorForPct(f.pct);
      return `
        <div class="factor-row">
          <div class="factor-name">${f.name}</div>
          <div class="factor-bar-bg">
            <div class="factor-bar-fill" data-width="${f.pct.toFixed(0)}"
                 style="width:0%; background:${color};">
            </div>
          </div>
          <div class="factor-pct">${f.pct.toFixed(0)}%</div>
        </div>
      `;
    }).join("");

    // Animate bars
    requestAnimationFrame(() => {
      setTimeout(() => {
        container.querySelectorAll(".factor-bar-fill").forEach(bar => {
          bar.style.width = bar.dataset.width + "%";
        });
      }, 100);
    });
  }

  // ── Error display ──────────────────────────────────────────────────
  function showError(msg) {
    const card = document.getElementById("result-card");
    const placeholder = document.getElementById("result-placeholder");
    if (placeholder) placeholder.classList.add("hidden");
    card.classList.remove("hidden");
    card.innerHTML = `
      <div style="text-align:center; padding:2rem;">
        <div style="font-size:2rem; margin-bottom:1rem;">⚠️</div>
        <p style="color:#A32D2D; font-weight:500;">${msg}</p>
      </div>
    `;
  }

});
