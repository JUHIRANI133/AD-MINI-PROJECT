/* app.js  —  Placement Predictor Frontend */

document.getElementById('year').textContent = new Date().getFullYear();

// ── Slider sync ──────────────────────────────────────────────────────────────
const SLIDERS = [
  { id:'cgpa',          valId:'cgpa-val',          hintId:'cgpa-hint',
    hints:['⚠ Very low CGPA','Low CGPA','Average','Good','Very good','Excellent'] },
  { id:'aptitude',      valId:'aptitude-val',       hintId:'aptitude-hint',
    hints:['Needs a lot of work','Below average','Average','Good','Strong','Excellent'] },
  { id:'communication', valId:'communication-val',  hintId:'communication-hint',
    hints:['Poor','Weak','Average','Good','Strong','Excellent'] },
  { id:'programming',   valId:'programming-val',    hintId:'programming-hint',
    hints:['Beginner','Basic','Intermediate','Good','Strong','Expert'] },
  { id:'projects',      valId:'projects-val',        hintId:'projects-hint',
    hints:['None','Very few','Few','Average','Good','Excellent'] },
];

function getHintIndex(id, val) {
  const v = parseFloat(val);
  if (id === 'cgpa')     return v<5?0:v<6?1:v<7?2:v<8?3:v<9?4:5;
  if (id === 'aptitude') return v<40?0:v<55?1:v<70?2:v<80?3:v<90?4:5;
  if (id === 'projects') return v===0?0:v<=1?1:v<=3?2:v<=6?3:v<=10?4:5;
  return v<=2?0:v<=4?1:v<=6?2:v<=7?3:v<=8?4:5;
}

SLIDERS.forEach(({ id, valId, hintId, hints }) => {
  const slider = document.getElementById(id);
  const out    = document.getElementById(valId);
  const hint   = document.getElementById(hintId);
  const update = () => {
    out.textContent = slider.value;
    const idx = getHintIndex(id, slider.value);
    hint.textContent = hints[idx];
    hint.style.color = idx <= 1 ? '#f87171' : idx <= 2 ? '#fbbf24' : '#34d399';
  };
  slider.addEventListener('input', update);
  update();
});

// ── Algorithm toggle ──────────────────────────────────────────────────────────
let selectedAlgo = 'logistic';
document.querySelectorAll('.toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedAlgo = btn.dataset.algo;
  });
});

// ── Predict ───────────────────────────────────────────────────────────────────
const TIPS = {
  'Eligible':    '🎓 Great profile! Focus on interview prep, aptitude practice, and keeping your CGPA strong.',
  'Borderline':  '⚡ You\'re on the edge. Boost weak areas — more projects, internships, or improve communication skills.',
  'Not Eligible':'📌 Keep working on core areas. Aim for CGPA ≥ 7.5, aptitude ≥ 65, and build at least 2–3 projects.',
};

document.getElementById('predict-btn').addEventListener('click', async () => {
  const btn     = document.getElementById('predict-btn');
  const btnText = document.getElementById('btn-text');
  const loader  = document.getElementById('btn-loader');

  const payload = {
    algorithm:      selectedAlgo,
    cgpa:           document.getElementById('cgpa').value,
    aptitude_score: document.getElementById('aptitude').value,
    communication:  document.getElementById('communication').value,
    programming:    document.getElementById('programming').value,
    projects:       document.getElementById('projects').value,
    internships:    document.getElementById('internships').value,
  };

  btn.disabled = true;
  btnText.textContent = 'Analyzing…';
  loader.classList.remove('hidden');

  try {
    const res  = await fetch('/api/predict', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload) });
    const data = await res.json();

    document.getElementById('result-placeholder').classList.add('hidden');
    document.getElementById('result-content').classList.remove('hidden');

    const key  = data.verdict.toLowerCase().replace(' ','');
    const cls  = data.verdict === 'Eligible' ? 'eligible' : data.verdict === 'Not Eligible' ? 'ineligible' : 'borderline';
    const chip = document.getElementById('verdict-chip');
    chip.textContent = data.verdict;
    chip.className   = `verdict-chip ${cls}`;

    const probNum  = document.getElementById('prob-num');
    probNum.textContent = data.probability + '%';
    probNum.style.color = cls === 'eligible' ? 'var(--green)' : cls === 'ineligible' ? 'var(--red)' : 'var(--amber)';

    const fill = document.getElementById('prob-fill');
    fill.className = `prob-fill ${cls}`;
    fill.style.width = '0%';
    setTimeout(() => fill.style.width = data.probability + '%', 50);

    document.getElementById('algo-used').textContent = `Algorithm: ${data.algorithm}`;

    const list = document.getElementById('contribs-list');
    list.innerHTML = data.contributions.map(c => `
      <div class="contrib-row">
        <span class="contrib-name">${c.feature}</span>
        <div class="contrib-track"><div class="contrib-bar" style="width:${c.normalized*100}%"></div></div>
        <span class="contrib-pct">${Math.round(c.normalized*100)}%</span>
      </div>`).join('');

    document.getElementById('verdict-tips').textContent = TIPS[data.verdict] || '';

  } catch(e) {
    alert('Prediction failed. Make sure the Flask server is running.');
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Predict Eligibility';
    loader.classList.add('hidden');
  }
});

// ── Load metrics ──────────────────────────────────────────────────────────────
async function loadMetrics() {
  try {
    const res  = await fetch('/api/metrics');
    const meta = await res.json();

    const lrM = meta.logistic_metrics;
    const dtM = meta.decision_tree_metrics;

    document.getElementById('metrics-grid').innerHTML = [
      { label:'LR Accuracy',  val: lrM.accuracy+'%',  sub:'Logistic Regression', cls:'green' },
      { label:'DT Accuracy',  val: dtM.accuracy+'%',  sub:'Decision Tree',        cls:'amber' },
      { label:'LR ROC-AUC',   val: lrM.roc_auc+'%',   sub:'Area under curve',     cls:'blue' },
      { label:'LR F1 Score',  val: lrM.f1_score+'%',  sub:'Harmonic mean P&R',    cls:'green' },
      { label:'CV Mean (LR)', val: lrM.cv_mean+'%',   sub:'5-fold cross-val',     cls:'blue' },
      { label:'Dataset Size', val: meta.dataset_size, sub:`${meta.placement_rate}% placed`, cls:'amber' },
    ].map(m => `
      <div class="metric-card">
        <div class="m-label">${m.label}</div>
        <div class="m-val ${m.cls}">${m.val}</div>
        <div class="m-sub">${m.sub}</div>
      </div>`).join('');

    const metrics = ['accuracy','precision','recall','f1_score','roc_auc','cv_mean'];
    const labels  = ['Accuracy','Precision','Recall','F1 Score','ROC-AUC','CV Mean (5-fold)'];
    document.getElementById('compare-tbody').innerHTML = metrics.map((k, i) => {
      const lr = lrM[k], dt = dtM[k];
      const lrB = lr >= dt ? 'better' : '';
      const dtB = dt >= lr ? 'better' : '';
      return `<tr>
        <td>${labels[i]}</td>
        <td class="${lrB}">${lr}%</td>
        <td class="${dtB}">${dt}%</td>
      </tr>`;
    }).join('');

    const fi = meta.feature_importance;
    const feats = Object.keys(fi);
    const maxLR = Math.max(...feats.map(f => fi[f].lr));
    const maxDT = Math.max(...feats.map(f => fi[f].dt));
    const FEAT_LABELS = { cgpa:'CGPA', aptitude_score:'Aptitude', communication:'Communication', programming:'Programming', projects:'Projects', internships:'Internships' };

    document.getElementById('fi-bars').innerHTML = `
      <div class="fi-legend">
        <span><span class="dot-lr"></span>Logistic Regression</span>
        <span><span class="dot-dt"></span>Decision Tree</span>
      </div>` +
      feats.map(f => `
        <div class="fi-row">
          <span class="fi-name">${FEAT_LABELS[f]||f}</span>
          <div class="fi-track"><div class="fi-bar-lr" style="width:${fi[f].lr/maxLR*100}%"></div></div>
          <div class="fi-track"><div class="fi-bar-dt" style="width:${fi[f].dt/maxDT*100}%"></div></div>
          <span class="fi-pct">${fi[f].lr}%</span>
        </div>`).join('');
  } catch(e) { console.warn('Could not load metrics', e); }
}

loadMetrics();

// ── Batch prediction ──────────────────────────────────────────────────────────
document.getElementById('batch-btn').addEventListener('click', async () => {
  const raw   = document.getElementById('batch-input').value.trim();
  const lines = raw.split('\n').filter(Boolean);
  if (lines.length < 2) { alert('Please enter at least one data row after the header.'); return; }

  const header = lines[0].split(',').map(s => s.trim());
  const records = lines.slice(1).map(line => {
    const parts = line.split(',').map(s => s.trim());
    const obj = {};
    header.forEach((h, i) => obj[h] = isNaN(parts[i]) ? parts[i] : parseFloat(parts[i]));
    return obj;
  });

  const btn = document.getElementById('batch-btn');
  btn.disabled = true;
  btn.textContent = 'Running…';

  try {
    const res   = await fetch('/api/batch', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(records) });
    const data  = await res.json();
    const cls   = v => v.verdict === 'Eligible' ? 'eligible' : v.verdict === 'Not Eligible' ? 'ineligible' : 'borderline';
    document.getElementById('batch-results').innerHTML = data.map(r => `
      <div class="batch-row">
        <span class="batch-name">${r.name}</span>
        <span class="batch-prob" style="color:${cls(r)==='eligible'?'var(--green)':cls(r)==='ineligible'?'var(--red)':'var(--amber)'}">${r.probability}%</span>
        <span class="batch-verdict ${cls(r)}">${r.verdict}</span>
      </div>`).join('');
  } catch(e) { alert('Batch prediction failed.'); }
  finally { btn.disabled = false; btn.textContent = 'Run Batch Prediction'; }
});
