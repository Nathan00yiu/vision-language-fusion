(() => {
  let selectedImageFile = null;
  let apiPrefix = "/gradio_api";

  const backendUrlInput = document.getElementById("backend-url");
  const connectBtn = document.getElementById("connect-btn");
  const statusBadge = document.getElementById("status-badge");

  const dropzone = document.getElementById("dropzone");
  const imageInput = document.getElementById("image-input");
  const imagePreview = document.getElementById("image-preview");
  const dropzonePlaceholder = document.getElementById("dropzone-placeholder");

  const classesInput = document.getElementById("classes-input");
  const promptInput = document.getElementById("prompt-input");
  const modeSelect = document.getElementById("mode-select");
  const classifyBtn = document.getElementById("classify-btn");
  const topPredictionEl = document.getElementById("top-prediction");
  const scoresContainer = document.getElementById("scores-container");
  const ldaDetailsEl = document.getElementById("lda-details");

  const csvInput = document.getElementById("csv-input");
  const ldaBtn = document.getElementById("lda-btn");
  const ldaPlotEl = document.getElementById("lda-plot");
  const ldaPlotPlaceholder = document.getElementById("lda-plot-placeholder");
  const ldaSummaryEl = document.getElementById("lda-summary");

  const benchBtn = document.getElementById("bench-btn");
  const benchJsonEl = document.getElementById("bench-json");

  // Tab switching
  document.querySelectorAll(".tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));

      tabBtn.classList.add("active");
      tabBtn.setAttribute("aria-selected", "true");
      document.getElementById(tabBtn.dataset.tab).classList.add("active");
    });
  });

  function getBaseUrl() {
    return backendUrlInput.value.trim().replace(/\/+$/, "");
  }

  function setStatus(text, kind) {
    statusBadge.textContent = text;
    statusBadge.className = `badge badge-${kind}`;
  }

  async function detectBackend() {
    const baseUrl = getBaseUrl();
    if (!baseUrl) {
      throw new Error("Please enter a backend URL (e.g. http://localhost:7860).");
    }
    setStatus("Connecting...", "offline");

    // Gradio 5/6 serves config at /gradio_api/info or /config
    for (const prefix of ["/gradio_api", ""]) {
      try {
        const res = await fetch(`${baseUrl}${prefix}/info`);
        if (res.ok) {
          apiPrefix = prefix;
          setStatus("Connected", "online");
          return true;
        }
      } catch (_) {
        // try next prefix
      }
    }
    throw new Error(
      `Could not reach Gradio backend at ${baseUrl}. Make sure \`python app.py\` is running.`
    );
  }

  async function uploadFileToGradio(file) {
    const baseUrl = getBaseUrl();
    const formData = new FormData();
    formData.append("files", file);

    const res = await fetch(`${baseUrl}${apiPrefix}/upload`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(`Upload failed (${res.status})`);
    }
    const paths = await res.json();
    const serverPath = paths[0];
    return {
      path: serverPath,
      url: `${baseUrl}${apiPrefix}/file=${serverPath}`,
      orig_name: file.name,
      meta: { _type: "gradio.FileData" },
    };
  }

  async function callGradioEndpoint(endpointName, dataArray) {
    const baseUrl = getBaseUrl();
    const postRes = await fetch(`${baseUrl}${apiPrefix}/call/${endpointName}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data: dataArray }),
    });
    if (!postRes.ok) {
      const txt = await postRes.text();
      throw new Error(`API call failed (${postRes.status}): ${txt}`);
    }
    const { event_id } = await postRes.json();

    const streamRes = await fetch(`${baseUrl}${apiPrefix}/call/${endpointName}/${event_id}`);
    if (!streamRes.ok) {
      throw new Error(`Result stream failed (${streamRes.status})`);
    }
    const text = await streamRes.text();
    const lines = text.split(/\r?\n/);
    let lastEvent = "";
    let lastData = null;

    for (const line of lines) {
      if (line.startsWith("event:")) {
        lastEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const payload = line.slice(5).trim();
        if (lastEvent === "complete") {
          lastData = JSON.parse(payload);
        } else if (lastEvent === "error") {
          throw new Error(payload || "Backend returned an error.");
        }
      }
    }

    if (lastData === null) {
      throw new Error("No completion data received from Gradio backend.");
    }
    return lastData;
  }

  connectBtn.addEventListener("click", async () => {
    try {
      await detectBackend();
    } catch (err) {
      setStatus("Connection Failed", "error");
      alert(err.message);
    }
  });

  // Image upload / drag-and-drop
  function handleImageFile(file) {
    if (!file) return;
    selectedImageFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      imagePreview.src = e.target.result;
      imagePreview.hidden = false;
      dropzonePlaceholder.hidden = true;
    };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener("click", () => imageInput.click());
  imageInput.addEventListener("change", (e) => handleImageFile(e.target.files[0]));
  dropzone.addEventListener("dragover", (e) => e.preventDefault());
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    handleImageFile(e.dataTransfer.files[0]);
  });

  function renderScores(labelOutput) {
    scoresContainer.innerHTML = "";
    let entries = [];
    if (labelOutput && Array.isArray(labelOutput.confidences)) {
      entries = labelOutput.confidences.map((c) => [c.label, c.confidence]);
    } else if (labelOutput && typeof labelOutput === "object") {
      entries = Object.entries(labelOutput);
    }

    if (entries.length === 0) {
      scoresContainer.innerHTML = `<p class="muted">No confidence scores returned.</p>`;
      return;
    }

    entries
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .forEach(([name, score]) => {
        const pct = Math.max(0, Math.min(100, Number(score) * 100));
        const row = document.createElement("div");
        row.className = "score-row";
        row.innerHTML = `
          <span>${name}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span>${pct.toFixed(1)}%</span>
        `;
        scoresContainer.appendChild(row);
      });
  }

  classifyBtn.addEventListener("click", async () => {
    if (!selectedImageFile) {
      alert("Please upload an image first.");
      return;
    }
    classifyBtn.disabled = true;
    classifyBtn.textContent = "Classifying...";
    try {
      await detectBackend();
      const uploadedImage = await uploadFileToGradio(selectedImageFile);
      const data = await callGradioEndpoint("classify", [
        uploadedImage,
        classesInput.value,
        promptInput.value,
        modeSelect.value,
      ]);
      const [topPred, scores, ldaInfo] = data;
      topPredictionEl.textContent = topPred ?? "—";
      renderScores(scores);
      ldaDetailsEl.textContent = JSON.stringify(ldaInfo ?? {}, null, 2);
    } catch (err) {
      setStatus("Error", "error");
      ldaDetailsEl.textContent = JSON.stringify({ error: err.message }, null, 2);
    } finally {
      classifyBtn.disabled = false;
      classifyBtn.textContent = "Run Classification";
    }
  });

  ldaBtn.addEventListener("click", async () => {
    ldaBtn.disabled = true;
    ldaBtn.textContent = "Running LDA...";
    try {
      await detectBackend();
      const csvFile = csvInput.files[0] ? await uploadFileToGradio(csvInput.files[0]) : null;
      const data = await callGradioEndpoint("analyze_lda", [csvFile]);
      const [plotOut, summary] = data;
      const baseUrl = getBaseUrl();
      if (plotOut && plotOut.url) {
        ldaPlotEl.src = plotOut.url.startsWith("http")
          ? plotOut.url
          : `${baseUrl}${plotOut.url}`;
        ldaPlotEl.hidden = false;
        ldaPlotPlaceholder.hidden = true;
      } else if (plotOut && plotOut.path) {
        ldaPlotEl.src = `${baseUrl}${apiPrefix}/file=${plotOut.path}`;
        ldaPlotEl.hidden = false;
        ldaPlotPlaceholder.hidden = true;
      }
      ldaSummaryEl.textContent = JSON.stringify(summary ?? {}, null, 2);
    } catch (err) {
      setStatus("Error", "error");
      ldaSummaryEl.textContent = JSON.stringify({ error: err.message }, null, 2);
    } finally {
      ldaBtn.disabled = false;
      ldaBtn.textContent = "Run LDA Pattern Analysis";
    }
  });

  benchBtn.addEventListener("click", async () => {
    benchBtn.disabled = true;
    benchBtn.textContent = "Loading...";
    try {
      await detectBackend();
      const data = await callGradioEndpoint("benchmark_summary", []);
      benchJsonEl.textContent = JSON.stringify(data[0] ?? {}, null, 2);
    } catch (err) {
      setStatus("Error", "error");
      benchJsonEl.textContent = JSON.stringify({ error: err.message }, null, 2);
    } finally {
      benchBtn.disabled = false;
      benchBtn.textContent = "Load Benchmark Report";
    }
  });
})();
