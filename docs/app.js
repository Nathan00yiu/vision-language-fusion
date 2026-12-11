(() => {
  const MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
  ];

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Render MVTec pills
  const pillWrap = document.getElementById("mvtecPills");
  MVTEC_CATEGORIES.forEach((cat) => {
    const el = document.createElement("span");
    el.className = "pill";
    el.textContent = cat;
    pillWrap.appendChild(el);
  });

  // Alpha slider display
  const alphaRange = document.getElementById("alphaRange");
  const alphaVal = document.getElementById("alphaVal");
  alphaRange.addEventListener("input", () => {
    alphaVal.textContent = Number(alphaRange.value).toFixed(2);
  });

  // Image preview & built-in sample generator
  const imageInput = document.getElementById("imageInput");
  const imagePreview = document.getElementById("imagePreview");
  const sampleCanvas = document.getElementById("sampleCanvas");
  const sCtx = sampleCanvas.getContext("2d");
  let activeImageSource = "canvas";

  function drawSample(kind) {
    activeImageSource = "canvas";
    imagePreview.hidden = true;
    sampleCanvas.hidden = false;
    sCtx.clearRect(0, 0, 224, 224);

    if (kind === "defect") {
      sCtx.fillStyle = "#cbd5e1";
      sCtx.fillRect(0, 0, 224, 224);
      sCtx.strokeStyle = "#dc2626";
      sCtx.lineWidth = 5;
      sCtx.beginPath();
      sCtx.moveTo(35, 50);
      sCtx.lineTo(185, 175);
      sCtx.stroke();
    } else if (kind === "good") {
      const grad = sCtx.createLinearGradient(0, 0, 224, 224);
      grad.addColorStop(0, "#d1fae5");
      grad.addColorStop(1, "#6ee7b7");
      sCtx.fillStyle = grad;
      sCtx.fillRect(0, 0, 224, 224);
    } else {
      sCtx.fillStyle = "#1e293b";
      sCtx.fillRect(0, 0, 224, 224);
      sCtx.strokeStyle = "#f8fafc";
      sCtx.lineWidth = 6;
      sCtx.beginPath();
      sCtx.arc(112, 112, 62, 0, Math.PI * 2);
      sCtx.stroke();
      sCtx.beginPath();
      sCtx.moveTo(112, 112);
      sCtx.lineTo(112, 72);
      sCtx.moveTo(112, 112);
      sCtx.lineTo(145, 112);
      sCtx.stroke();
    }
  }

  drawSample("defect");

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const kind = chip.dataset.sample;
      drawSample(kind);
      if (kind === "watch") {
        document.getElementById("labelsInput").value =
          "watch, airplane, camera, chair, dolphin, laptop";
      } else {
        document.getElementById("labelsInput").value =
          "normal good part, surface scratch defect, crack defect, contamination";
      }
    });
  });

  imageInput.addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      imagePreview.src = reader.result;
      imagePreview.hidden = false;
      sampleCanvas.hidden = true;
      activeImageSource = "img";
    };
    reader.readAsDataURL(file);
  });

  function extractCanvasStats() {
    const tmp = document.createElement("canvas");
    tmp.width = 64;
    tmp.height = 64;
    const ctx = tmp.getContext("2d");
    if (activeImageSource === "img" && imagePreview.complete) {
      ctx.drawImage(imagePreview, 0, 0, 64, 64);
    } else {
      ctx.drawImage(sampleCanvas, 0, 0, 64, 64);
    }
    const { data } = ctx.getImageData(0, 0, 64, 64);
    let rSum = 0, gSum = 0, bSum = 0, edgeSum = 0;
    for (let i = 0; i < data.length; i += 4) {
      rSum += data[i];
      gSum += data[i + 1];
      bSum += data[i + 2];
      if (i >= 4) {
        edgeSum += Math.abs(data[i] - data[i - 4]);
      }
    }
    const n = data.length / 4;
    return {
      rMean: rSum / n / 255,
      gMean: gSum / n / 255,
      bMean: bSum / n / 255,
      edgeDensity: edgeSum / n / 255,
    };
  }

  function softmax(logits) {
    const maxL = Math.max(...logits);
    const exps = logits.map((v) => Math.exp(v - maxL));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / sum);
  }

  document.getElementById("classifyBtn").addEventListener("click", () => {
    const rawLabels = document.getElementById("labelsInput").value;
    const labels = rawLabels
      .split(/[\n,]/)
      .map((s) => s.trim())
      .filter(Boolean);
    const statusBox = document.getElementById("classifyStatus");
    const probBars = document.getElementById("probBars");

    if (!labels.length) {
      statusBox.innerHTML = "Please enter at least one candidate label.";
      probBars.innerHTML = "";
      return;
    }

    const alpha = Number(alphaRange.value);
    const stats = extractCanvasStats();
    const logits = labels.map((lbl) => {
      const lower = lbl.toLowerCase();
      let clipScore = 0.2;
      if (lower.includes("good") || lower.includes("normal")) {
        clipScore = 2.5 * stats.gMean - 1.8 * stats.edgeDensity;
      } else if (lower.includes("scratch") || lower.includes("crack") || lower.includes("defect")) {
        clipScore = 2.8 * stats.rMean + 3.2 * stats.edgeDensity;
      } else if (lower.includes("watch") || lower.includes("object")) {
        clipScore = 1.6 * stats.edgeDensity + (1 - Math.abs(stats.rMean - stats.bMean));
      } else {
        clipScore = 0.5 * (stats.rMean + stats.gMean + stats.bMean);
      }
      const ldaPrior = stats.edgeDensity > 0.04 ? 0.6 : -0.3;
      return alpha * (clipScore * 3.0) + (1 - alpha) * ldaPrior;
    });

    const probs = softmax(logits);
    const ranked = labels
      .map((label, i) => ({ label, prob: probs[i] }))
      .sort((a, b) => b.prob - a.prob);

    statusBox.innerHTML =
      `<strong>Predicted Class:</strong> <code>${ranked[0].label}</code> ` +
      `(<strong>${(ranked[0].prob * 100).toFixed(1)}%</strong>) · ` +
      `Fusion alpha=<code>${alpha.toFixed(2)}</code>`;

    probBars.innerHTML = ranked
      .map(
        (item) => `
        <div class="prob-item">
          <div class="prob-header">
            <span>${item.label}</span>
            <span>${(item.prob * 100).toFixed(1)}%</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${(item.prob * 100).toFixed(1)}%"></div>
          </div>
        </div>`
      )
      .join("");
  });

  // Tab 2: Client-side LDA & Variable Relationship Analysis
  const sampleCount = document.getElementById("sampleCount");
  const sampleCountVal = document.getElementById("sampleCountVal");
  sampleCount.addEventListener("input", () => {
    sampleCountVal.textContent = sampleCount.value;
  });

  function generateSyntheticData(n) {
    const classes = ["Normal_Surface", "Scratch_Defect", "Contamination"];
    const names = ["edge_density", "texture_contrast", "spectral_entropy", "local_variance"];
    const perClass = Math.max(4, Math.floor(n / classes.length));
    const centers = [
      [0.1, 0.2, 0.3, 0.2],
      [2.1, 1.7, -0.8, 1.5],
      [-1.4, -1.0, 2.0, -1.2],
    ];
    let seed = 42;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    const gauss = () => (rand() + rand() + rand() - 1.5) * 0.85;

    const rows = [];
    const labels = [];
    classes.forEach((cls, cIdx) => {
      for (let i = 0; i < perClass; i++) {
        const pt = centers[cIdx].map((c) => c + gauss());
        pt[1] = 0.72 * pt[0] + 0.28 * pt[1];
        rows.push(pt);
        labels.push(cls);
      }
    });
    return { rows, labels, names };
  }

  function parseCsvText(text) {
    const lines = text.trim().split(/\r?\n/).filter(Boolean);
    const headers = lines[0].split(",").map((h) => h.trim());
    const names = headers.slice(0, -1);
    const rows = [];
    const labels = [];
    for (let i = 1; i < lines.length; i++) {
      const parts = lines[i].split(",").map((p) => p.trim());
      if (parts.length !== headers.length) continue;
      const nums = parts.slice(0, -1).map(Number);
      if (nums.some(Number.isNaN)) continue;
      rows.push(nums);
      labels.push(parts[parts.length - 1]);
    }
    return { rows, labels, names };
  }

  function pearson(a, b) {
    const n = a.length;
    const ma = a.reduce((s, v) => s + v, 0) / n;
    const mb = b.reduce((s, v) => s + v, 0) / n;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < n; i++) {
      const xa = a[i] - ma;
      const xb = b[i] - mb;
      num += xa * xb;
      da += xa * xa;
      db += xb * xb;
    }
    return num / Math.max(Math.sqrt(da * db), 1e-8);
  }

  function runLda(dataset) {
    const { rows, labels, names } = dataset;
    const n = rows.length;
    const d = names.length;
    const classes = [...new Set(labels)];

    // Nearest-centroid discriminant projection & Fisher ratio
    const globalMean = Array(d).fill(0);
    rows.forEach((r) => r.forEach((v, j) => (globalMean[j] += v / n)));

    const classMeans = {};
    classes.forEach((c) => {
      const pts = rows.filter((_, i) => labels[i] === c);
      const mean = Array(d).fill(0);
      pts.forEach((r) => r.forEach((v, j) => (mean[j] += v / pts.length)));
      classMeans[c] = { mean, count: pts.length };
    });

    // Per-feature Fisher ratio (between / within)
    const featureScores = names.map((name, j) => {
      let between = 0;
      let within = 0;
      classes.forEach((c) => {
        const { mean, count } = classMeans[c];
        between += count * (mean[j] - globalMean[j]) ** 2;
      });
      rows.forEach((r, i) => {
        const m = classMeans[labels[i]].mean[j];
        within += (r[j] - m) ** 2;
      });
      return { name, score: between / Math.max(within, 1e-8) };
    });

    const sortedFeatures = [...featureScores].sort((a, b) => b.score - a.score);
    const f1 = names.indexOf(sortedFeatures[0].name);
    const f2 = names.indexOf((sortedFeatures[1] || sortedFeatures[0]).name);

    // Nearest-centroid accuracy
    let correct = 0;
    rows.forEach((r, i) => {
      let bestC = classes[0];
      let bestDist = Infinity;
      classes.forEach((c) => {
        const m = classMeans[c].mean;
        const dist = r.reduce((s, v, j) => s + (v - m[j]) ** 2, 0);
        if (dist < bestDist) {
          bestDist = dist;
          bestC = c;
        }
      });
      if (bestC === labels[i]) correct++;
    });

    const totalFisher = featureScores.reduce((s, f) => s + f.score, 0) / d;

    // Pairwise correlations
    const corrs = [];
    for (let i = 0; i < d; i++) {
      for (let j = i + 1; j < d; j++) {
        const colA = rows.map((r) => r[i]);
        const colB = rows.map((r) => r[j]);
        corrs.push({ a: names[i], b: names[j], r: pearson(colA, colB) });
      }
    }
    corrs.sort((x, y) => Math.abs(y.r) - Math.abs(x.r));

    document.getElementById("ldaMetrics").innerHTML = `
      <div class="metric-card"><span>Samples</span><strong>${n}</strong></div>
      <div class="metric-card"><span>Classes</span><strong>${classes.length}</strong></div>
      <div class="metric-card"><span>Classification Accuracy</span><strong>${((correct / n) * 100).toFixed(1)}%</strong></div>
      <div class="metric-card"><span>Fisher Separability</span><strong>${totalFisher.toFixed(2)}</strong></div>
    `;

    // Render scatter plot on canvas
    const canvas = document.getElementById("ldaPlot");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const xs = rows.map((r) => r[f1]);
    const ys = rows.map((r) => r[f2]);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const pad = 34;
    const palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"];

    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(pad, pad, canvas.width - 2 * pad, canvas.height - 2 * pad);

    rows.forEach((r, idx) => {
      const cIdx = classes.indexOf(labels[idx]);
      const px = pad + ((r[f1] - minX) / Math.max(maxX - minX, 1e-6)) * (canvas.width - 2 * pad);
      const py = canvas.height - pad - ((r[f2] - minY) / Math.max(maxY - minY, 1e-6)) * (canvas.height - 2 * pad);
      ctx.fillStyle = palette[cIdx % palette.length];
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });

    document.querySelector("#corrTable tbody").innerHTML = corrs
      .slice(0, 6)
      .map((c) => `<tr><td>${c.a}</td><td>${c.b}</td><td>${c.r.toFixed(4)}</td></tr>`)
      .join("");

    document.querySelector("#loadingTable tbody").innerHTML = sortedFeatures
      .slice(0, 6)
      .map((f) => `<tr><td>${f.name}</td><td>${f.score.toFixed(3)}</td></tr>`)
      .join("");
  }

  document.getElementById("runLdaBtn").addEventListener("click", () => {
    const csvFile = document.getElementById("csvInput").files[0];
    if (csvFile) {
      const reader = new FileReader();
      reader.onload = () => runLda(parseCsvText(reader.result));
      reader.readAsText(csvFile);
    } else {
      runLda(generateSyntheticData(Number(sampleCount.value)));
    }
  });

  // Initial LDA render
  runLda(generateSyntheticData(180));
})();
