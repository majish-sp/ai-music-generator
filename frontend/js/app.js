/**
 * AI Music Generator Studio Controller
 */
(() => {
  const state = {
    status: null,
    selectedGenre: "classical",
    selectedMood: "uplifting",
    activeTrack: null,
    pollers: {},
    activeTrainJobId: null,
  };

  const audio = new window.StudioAudioEngine();
  let pianoRoll = null;

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(Number(sec || 0)));
    const mins = String(Math.floor(s / 60)).padStart(2, "0");
    const rem = String(s % 60).padStart(2, "0");
    return `${mins}:${rem}`;
  }

  function showToast(message, type = "info") {
    const container = $("toast-container");
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 4800);
  }

  function showStudioError(message) {
    $("studio-error-text").textContent = message;
    $("studio-error-banner").classList.remove("hidden");
  }

  function clearStudioError() {
    $("studio-error-banner").classList.add("hidden");
    $("studio-error-text").textContent = "";
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  // Tab navigation
  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isMatch = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-selected", String(isMatch));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "studio" && pianoRoll) {
      pianoRoll.resize();
    }
  }

  // Load studio status
  async function refreshStatus() {
    try {
      const data = await apiFetch("/api/status");
      state.status = data;
      renderHeaderStatus();
      renderGenreSelector();
      renderMoodSelector();
      renderInstrumentSelect();
      renderDatasetCards();
      renderTrainedModels();
      resumeActiveJobs(data.active_jobs || {});
    } catch (err) {
      showToast(`Failed loading studio status: ${err.message}`, "error");
    }
  }

  function renderHeaderStatus() {
    const models = state.status?.models || {};
    const trainedGenres = Object.values(models).filter((m) => m.trained).map((m) => m.genre);
    const badge = $("header-model-badge");
    const text = $("header-model-text");

    if (trainedGenres.length > 0) {
      badge.className = "status-badge status-ok";
      text.textContent = `LSTM Ready (${trainedGenres.join(", ")})`;
    } else {
      badge.className = "status-badge status-warn";
      text.textContent = "No Trained Model Yet";
    }

    const totalMidi = state.status?.dataset?.total_files || 0;
    $("header-midi-count").textContent = `${totalMidi} MIDI File${totalMidi === 1 ? "" : "s"}`;
  }

  function isGenreUsable(genre) {
    const models = state.status?.models || {};
    return Boolean(models[genre]?.trained || models.all?.trained);
  }

  function renderGenreSelector() {
    const container = $("genre-selector");
    const genres = state.status?.genres || ["classical", "jazz", "ambient", "electronic", "lofi", "all"];
    const models = state.status?.models || {};
    container.innerHTML = "";

    genres.forEach((genre) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `genre-chip ${state.selectedGenre === genre ? "active" : ""}`;
      const trained = Boolean(models[genre]?.trained);
      const label = genre === "all" ? "All Genres" : genre.charAt(0).toUpperCase() + genre.slice(1);
      btn.innerHTML = `<span>${label}</span><span class="chip-dot ${trained ? "ready" : ""}" title="${trained ? "Trained" : "Not trained"}"></span>`;
      btn.addEventListener("click", () => {
        state.selectedGenre = genre;
        renderGenreSelector();
      });
      container.appendChild(btn);
    });

    const usable = isGenreUsable(state.selectedGenre);
    $("untrained-alert").classList.toggle("hidden", usable);
    if (models[state.selectedGenre]?.trained) {
      $("genre-model-hint").textContent = "Dedicated model ready";
    } else if (models.all?.trained) {
      $("genre-model-hint").textContent = "Uses unified 'all' model";
    } else {
      $("genre-model-hint").textContent = "Training required";
    }
  }

  function renderMoodSelector() {
    const container = $("mood-selector");
    const moods = state.status?.moods || {};
    if (container.children.length === 0) {
      Object.entries(moods).forEach(([key, info]) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `mood-card ${state.selectedMood === key ? "active" : ""}`;
        btn.dataset.mood = key;
        btn.innerHTML = `<strong>${info.label}</strong><span>${info.default_bpm} BPM</span>`;
        btn.addEventListener("click", () => {
          state.selectedMood = key;
          $("bpm-slider").value = String(info.default_bpm);
          $("bpm-value").textContent = `${info.default_bpm} BPM`;
          document.querySelectorAll(".mood-card").forEach((el) => {
            el.classList.toggle("active", el.dataset.mood === key);
          });
        });
        container.appendChild(btn);
      });
    }
  }

  function renderInstrumentSelect() {
    const select = $("instrument-select");
    const instruments = state.status?.instruments || {};
    if (select.options.length > 0) return;

    Object.entries(instruments).forEach(([key, info]) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = info.label;
      select.appendChild(opt);
    });
  }

  function renderDatasetCards() {
    const container = $("dataset-genre-cards");
    const byGenre = state.status?.dataset?.by_genre || {};
    const trainSelect = $("train-genre-select");
    container.innerHTML = "";

    const prevTrainVal = trainSelect.value || "all";
    trainSelect.innerHTML = `<option value="all">All Genres (${state.status?.dataset?.total_files || 0} MIDIs)</option>`;

    Object.entries(byGenre).forEach(([genre, count]) => {
      const card = document.createElement("div");
      card.className = "stat-card";
      card.innerHTML = `<span>${genre}</span><strong>${count}</strong>`;
      container.appendChild(card);

      const opt = document.createElement("option");
      opt.value = genre;
      opt.textContent = `${genre.charAt(0).toUpperCase() + genre.slice(1)} (${count} MIDIs)`;
      trainSelect.appendChild(opt);
    });
    trainSelect.value = prevTrainVal;
  }

  function renderTrainedModels() {
    const container = $("trained-models-list");
    const models = state.status?.models || {};
    const trainedList = Object.values(models).filter((m) => m.trained);
    container.innerHTML = "";

    if (!trainedList.length) {
      container.innerHTML = `<p class="muted-text">No trained models yet. Load the MIDI corpus and click "Preprocess & Train LSTM Model" above.</p>`;
      return;
    }

    trainedList.forEach((m) => {
      const meta = m.meta || {};
      const row = document.createElement("div");
      row.className = "model-row";
      row.innerHTML = `
        <div>
          <strong>${m.genre.toUpperCase()}</strong>
          <div class="muted-text">Vocab ${meta.vocab_size || "-"} · ${meta.num_sequences || "-"} seqs · ${meta.epochs_completed || "-"} epochs</div>
        </div>
        <div class="mono-value accent-text">
          loss ${meta.best_loss ?? "-"} · acc ${meta.best_accuracy ?? "-"}
        </div>
      `;
      container.appendChild(row);
    });
  }

  // Track loading & preview
  function loadTrackIntoStudio(track) {
    clearStudioError();
    state.activeTrack = track;
    audio.loadTrack(track);
    pianoRoll.setTrack(track);

    $("canvas-empty-state").classList.add("hidden");
    $("active-track-title").textContent = track.title;
    $("active-track-subtitle").textContent = `${track.instrument_label} · Generated with ${track.model_used} LSTM`;

    const wavBtn = $("download-wav-btn");
    wavBtn.href = track.wav_download_url || `/api/tracks/${track.track_id}/download-wav`;
    wavBtn.setAttribute("download", track.wav_filename || `${track.track_id}.wav`);
    wavBtn.classList.remove("disabled");
    wavBtn.setAttribute("aria-disabled", "false");

    const dlBtn = $("download-midi-btn");
    dlBtn.href = track.download_url;
    dlBtn.setAttribute("download", track.midi_filename);
    dlBtn.classList.remove("disabled");
    dlBtn.setAttribute("aria-disabled", "false");

    $("rewind-btn").disabled = false;
    $("play-pause-btn").disabled = false;
    $("play-pause-btn").textContent = "▶";
    $("stop-btn").disabled = false;
    $("loop-btn").disabled = false;
    $("audio-meter").classList.remove("playing");
    $("seek-slider").disabled = false;
    $("seek-slider").max = String(track.duration_sec || 1);
    $("seek-slider").value = "0";
    $("time-current").textContent = "00:00";
    $("time-total").textContent = formatTime(track.duration_sec);

    $("track-specs").classList.remove("hidden");
    $("spec-model").textContent = `${track.model_used} LSTM`;
    $("spec-mood").textContent = track.mood_label;
    $("spec-bpm").textContent = `${track.bpm} BPM`;
    $("spec-notes").textContent = `${track.note_count} notes`;
    $("spec-seed").textContent = track.seed_source || "corpus";
  }

  async function refreshLibrary() {
    try {
      const data = await apiFetch("/api/tracks");
      const tracks = data.tracks || [];
      $("library-count-badge").textContent = String(tracks.length);
      $("load-latest-btn").classList.toggle("hidden", tracks.length === 0 || Boolean(state.activeTrack));

      const container = $("library-list");
      container.innerHTML = "";
      if (!tracks.length) {
        container.innerHTML = `<p class="muted-text">No compositions generated yet. Head to the Studio tab to generate your first AI track.</p>`;
        return;
      }

      tracks.forEach((t) => {
        const wavUrl = t.wav_download_url || `/api/tracks/${t.track_id}/download-wav`;
        const wavName = t.wav_filename || `${t.track_id}.wav`;
        const card = document.createElement("div");
        card.className = "track-card";
        card.innerHTML = `
          <div>
            <strong>${t.title}</strong>
            <div class="muted-text">${t.instrument_label}</div>
          </div>
          <div class="track-card-meta">
            <span>${t.bpm} BPM</span>
            <span>·</span>
            <span>${t.note_count} notes</span>
            <span>·</span>
            <span>${t.duration_sec}s</span>
          </div>
          <div class="track-card-actions">
            <button class="btn btn-primary btn-sm load-track-btn">Open in Studio</button>
            <a class="btn btn-accent btn-sm" href="${wavUrl}" download="${wavName}">WAV</a>
            <a class="btn btn-secondary btn-sm" href="${t.download_url}" download="${t.midi_filename}">MIDI</a>
            <button class="btn btn-danger btn-sm delete-track-btn">Delete</button>
          </div>
        `;
        card.querySelector(".load-track-btn").addEventListener("click", async () => {
          try {
            const full = await apiFetch(`/api/tracks/${t.track_id}`);
            loadTrackIntoStudio(full);
            switchTab("studio");
          } catch (err) {
            showToast(err.message, "error");
          }
        });
        card.querySelector(".delete-track-btn").addEventListener("click", async () => {
          try {
            await apiFetch(`/api/tracks/${t.track_id}`, { method: "DELETE" });
            showToast("Track deleted.", "info");
            refreshLibrary();
          } catch (err) {
            showToast(err.message, "error");
          }
        });
        container.appendChild(card);
      });
    } catch (err) {
      showToast(`Failed loading library: ${err.message}`, "error");
    }
  }

  // Job Polling
  function pollJob(jobId, onUpdate, onDone) {
    if (state.pollers[jobId]) return;

    const timer = setInterval(async () => {
      try {
        const job = await apiFetch(`/api/jobs/${jobId}`);
        onUpdate(job);
        if (job.status !== "running") {
          clearInterval(timer);
          delete state.pollers[jobId];
          onDone(job);
        }
      } catch (err) {
        clearInterval(timer);
        delete state.pollers[jobId];
        showToast(err.message, "error");
      }
    }, 550);

    state.pollers[jobId] = timer;
  }

  function resumeActiveJobs(activeJobs) {
    Object.values(activeJobs).forEach((job) => {
      if (job.type === "train" && !state.pollers[job.job_id]) {
        attachTrainPoller(job.job_id);
      } else if (job.type === "corpus" && !state.pollers[job.job_id]) {
        attachCorpusPoller(job.job_id);
      } else if (job.type === "generate" && !state.pollers[job.job_id]) {
        attachGeneratePoller(job.job_id);
      }
    });
  }

  function updateStagePills(stage) {
    const pLoad = $("stage-pill-load");
    const pGen = $("stage-pill-gen");
    const pExp = $("stage-pill-export");
    [pLoad, pGen, pExp].forEach((el) => el.classList.remove("active", "done"));

    if (stage === "loading_model" || stage === "initializing") {
      pLoad.classList.add("active");
    } else if (stage === "generating") {
      pLoad.classList.add("done");
      pGen.classList.add("active");
    } else if (stage === "exporting") {
      pLoad.classList.add("done");
      pGen.classList.add("done");
      pExp.classList.add("active");
    } else if (stage === "completed") {
      pLoad.classList.add("done");
      pGen.classList.add("done");
      pExp.classList.add("done");
    }
  }

  function attachGeneratePoller(jobId) {
    clearStudioError();
    const card = $("generation-progress-card");
    const btn = $("generate-btn");
    card.classList.remove("hidden");
    btn.disabled = true;
    $("generate-btn-label").textContent = "Generating...";
    updateStagePills("initializing");

    pollJob(
      jobId,
      (job) => {
        const pct = Math.round(job.percent || 0);
        $("gen-percent").textContent = `${pct}%`;
        $("gen-progress-fill").style.width = `${pct}%`;
        $("gen-stage-msg").textContent = job.message || "Generating...";
        updateStagePills(job.stage);
      },
      (job) => {
        btn.disabled = false;
        $("generate-btn-label").textContent = "Generate Music";
        setTimeout(() => card.classList.add("hidden"), 700);

        if (job.status === "completed" && job.result) {
          loadTrackIntoStudio(job.result);
          refreshLibrary();
          showToast("New AI composition generated!", "success");
        } else {
          const msg = job.error || job.message || "Generation failed.";
          showStudioError(msg);
          showToast(msg, "error");
        }
      }
    );
  }

  function attachCorpusPoller(jobId) {
    const box = $("corpus-progress-box");
    const btn = $("prepare-corpus-btn");
    box.classList.remove("hidden");
    btn.disabled = true;

    pollJob(
      jobId,
      (job) => {
        const pct = Math.round(job.percent || 0);
        $("corpus-progress-pct").textContent = `${pct}%`;
        $("corpus-progress-fill").style.width = `${pct}%`;
        $("corpus-progress-msg").textContent = job.message || "Exporting corpus...";
      },
      async (job) => {
        btn.disabled = false;
        if (job.status === "completed") {
          const res = job.result || {};
          showToast(
            `Corpus ready: ${res.exported || 0} exported, ${res.skipped || 0} existing.`,
            "success"
          );
          await refreshStatus();
        } else {
          showToast(job.error || "Corpus preparation failed.", "error");
        }
      }
    );
  }

  function drawTrainingChart(history) {
    const canvas = $("training-chart");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = (canvas.width = canvas.clientWidth || 440);
    const h = (canvas.height = 150);
    ctx.clearRect(0, 0, w, h);

    if (!Array.isArray(history) || history.length < 1) return;

    const losses = history.map((r) => r.loss);
    const accs = history.map((r) => r.accuracy);
    const maxLoss = Math.max(...losses, 1);

    const drawSeries = (vals, maxVal, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = vals.length === 1 ? w / 2 : (i / (vals.length - 1)) * (w - 20) + 10;
        const y = h - 14 - (v / maxVal) * (h - 28);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    drawSeries(losses, maxLoss, "#38bdf8");
    drawSeries(accs, 1.0, "#a855f7");
  }

  function attachTrainPoller(jobId) {
    state.activeTrainJobId = jobId;
    const box = $("train-progress-box");
    const startBtn = $("start-train-btn");
    const cancelBtn = $("cancel-train-btn");
    box.classList.remove("hidden");
    startBtn.disabled = true;
    cancelBtn.classList.remove("hidden");

    pollJob(
      jobId,
      (job) => {
        const pct = Math.round(job.percent || 0);
        $("train-progress-pct").textContent = `${pct}%`;
        $("train-progress-fill").style.width = `${pct}%`;
        $("train-progress-msg").textContent = job.message || "Training LSTM...";
        $("metric-loss").textContent = job.loss !== undefined ? job.loss : "-";
        $("metric-acc").textContent = job.accuracy !== undefined ? job.accuracy : "-";
        $("metric-eta").textContent =
          job.eta_seconds !== undefined && job.eta_seconds !== null
            ? `${job.eta_seconds}s`
            : "-";
        if (Array.isArray(job.history)) {
          drawTrainingChart(job.history);
        }
      },
      async (job) => {
        state.activeTrainJobId = null;
        startBtn.disabled = false;
        cancelBtn.classList.add("hidden");
        if (job.status === "completed") {
          showToast("LSTM model training complete!", "success");
          await refreshStatus();
        } else if (job.status === "cancelled") {
          showToast("Training cancelled.", "info");
          await refreshStatus();
        } else {
          showToast(job.error || "Training failed.", "error");
        }
      }
    );
  }

  // Event Bindings
  function initListeners() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("goto-training-btn").addEventListener("click", () => switchTab("training"));

    $("temp-slider").addEventListener("input", (e) => {
      $("temp-value").textContent = Number(e.target.value).toFixed(2);
    });
    $("length-slider").addEventListener("input", (e) => {
      $("length-value").textContent = e.target.value;
    });
    $("bpm-slider").addEventListener("input", (e) => {
      $("bpm-value").textContent = `${e.target.value} BPM`;
    });

    $("dismiss-error-btn").addEventListener("click", clearStudioError);

    $("load-latest-btn").addEventListener("click", async () => {
      try {
        const data = await apiFetch("/api/tracks");
        const tracks = data.tracks || [];
        if (tracks.length > 0) {
          const full = await apiFetch(`/api/tracks/${tracks[0].track_id}`);
          loadTrackIntoStudio(full);
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("instrument-select").addEventListener("change", (e) => {
      const wave = state.status?.instruments?.[e.target.value]?.synth_wave;
      if (wave) audio.setWaveform(wave);
      audio.setInstrument(e.target.value);
    });

    $("generate-btn").addEventListener("click", async () => {
      clearStudioError();
      try {
        const res = await apiFetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            genre: state.selectedGenre,
            mood: state.selectedMood,
            instrument: $("instrument-select").value,
            length: Number($("length-slider").value),
            temperature: Number($("temp-slider").value),
            bpm: Number($("bpm-slider").value),
          }),
        });
        attachGeneratePoller(res.job_id);
      } catch (err) {
        showStudioError(err.message);
        showToast(err.message, "error");
      }
    });

    $("rewind-btn").addEventListener("click", () => {
      audio.seek(0);
    });

    $("play-pause-btn").addEventListener("click", () => {
      if (audio.isPlaying) {
        audio.pause();
        $("play-pause-btn").textContent = "▶";
        $("audio-meter").classList.remove("playing");
      } else {
        audio.play();
        $("play-pause-btn").textContent = "❚❚";
        $("audio-meter").classList.add("playing");
      }
    });

    $("stop-btn").addEventListener("click", () => {
      audio.stop();
      $("play-pause-btn").textContent = "▶";
      $("audio-meter").classList.remove("playing");
    });

    $("loop-btn").addEventListener("click", () => {
      const nextLoop = !audio.loop;
      audio.setLoop(nextLoop);
      $("loop-btn").classList.toggle("active-loop", nextLoop);
    });

    $("seek-slider").addEventListener("input", (e) => {
      audio.seek(Number(e.target.value));
    });

    $("volume-slider").addEventListener("input", (e) => {
      audio.setVolume(e.target.value);
    });

    $("prepare-corpus-btn").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/dataset/prepare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        attachCorpusPoller(res.job_id);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("upload-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const input = $("midi-file-input");
      if (!input.files.length) {
        showToast("Select one or more .mid/.midi files first.", "error");
        return;
      }
      const fd = new FormData();
      fd.append("genre", $("upload-genre-select").value);
      for (const file of input.files) {
        fd.append("files", file);
      }
      try {
        const res = await apiFetch("/api/dataset/upload", { method: "POST", body: fd });
        showToast(`Uploaded ${res.saved.length} MIDI file(s) to ${res.genre}.`, "success");
        input.value = "";
        await refreshStatus();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("start-train-btn").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            genre: $("train-genre-select").value,
            epochs: Number($("train-epochs-input").value),
            batch_size: Number($("train-batch-input").value),
            sequence_length: Number($("train-seq-input").value),
            force_preprocess: true,
          }),
        });
        attachTrainPoller(res.job_id);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("cancel-train-btn").addEventListener("click", async () => {
      if (!state.activeTrainJobId) return;
      try {
        await apiFetch(`/api/jobs/${state.activeTrainJobId}/cancel`, { method: "POST" });
        showToast("Cancellation requested...", "info");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("refresh-library-btn").addEventListener("click", refreshLibrary);
  }

  // Initialize
  window.addEventListener("DOMContentLoaded", async () => {
    pianoRoll = new window.PianoRollCanvas($("piano-roll-canvas"), (sec) => {
      audio.seek(sec);
    });

    audio.onTimeUpdate = (current, total) => {
      $("time-current").textContent = formatTime(current);
      $("time-total").textContent = formatTime(total);
      $("seek-slider").value = String(current);
      pianoRoll.setPlayhead(current);

      const bars = $("audio-meter").children;
      const voices = audio.getActiveVoiceCount();
      for (let i = 0; i < bars.length; i++) {
        const h = audio.isPlaying
          ? 5 + Math.min(18, Math.round((voices * 3.5 + ((i * 7 + current * 18) % 10))))
          : 5;
        bars[i].style.height = `${h}px`;
      }
    };

    audio.onEnded = () => {
      $("play-pause-btn").textContent = "▶";
      $("audio-meter").classList.remove("playing");
    };

    initListeners();
    await refreshStatus();
    await refreshLibrary();
  });
})();
