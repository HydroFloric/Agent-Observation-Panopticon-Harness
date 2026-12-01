// Panopticon Control & Results Frontend Logic

let currentConfig = null;
let pollInterval = null;

// Merged UI state with separate backend storage
const apiKeys = {
  gemini: "",
  anthropic: "",
  openai_compatible: "",
};
let activeConfigProvider = "gemini";

const PROVIDER_META = {
  gemini: {
    name: "Google Studio",
    fetchBtn: "Pull Live Models (Gemini)",
    keyLabel: "API Key (Google Gemini)",
    keyPlaceholder: "Paste Gemini API Key (or set GEMINI_API_KEY / GOOGLE_API_KEY)",
    keyEnv: "GEMINI_API_KEY / GOOGLE_API_KEY",
    modelPlaceholder: "Exact Gemini model identifier",
    defaultModel: "gemini-2.0-flash",
    endpoint: "/api/gemini/models",
  },
  openai_compatible: {
    name: "OpenAI-Compatible Endpoint",
    fetchBtn: "Pull Live Models (Endpoint)",
    keyLabel: "API Key (Optional for Local)",
    keyPlaceholder: "Optional Bearer token (leave blank for llama.cpp / Ollama)",
    keyEnv: "OPENAI_API_KEY",
    modelPlaceholder: "Model ID (pull from server or leave default)",
    defaultModel: "local-model",
    endpoint: "/api/openai-compat/models",
  },
  anthropic: {
    name: "Anthropic Claude",
    fetchBtn: "Pull Live Models (Claude)",
    keyLabel: "API Key (Anthropic Claude)",
    keyPlaceholder: "Paste Anthropic API Key (or set ANTHROPIC_API_KEY)",
    keyEnv: "ANTHROPIC_API_KEY",
    modelPlaceholder: "Exact Claude model identifier",
    defaultModel: "claude-haiku-5.5",
    endpoint: "/api/anthropic/models",
  },
};

// Cache for live-pulled models by provider
const pulledModelsCache = {
  gemini: [],
  anthropic: [],
  openai_compatible: [],
};

// --- Tab Switching ---
function switchTab(tabId) {
  document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(el => el.classList.remove("active"));

  const targetPane = document.getElementById(`tab-${tabId}`);
  if (targetPane) targetPane.classList.add("active");

  const btn = Array.from(document.querySelectorAll(".tab-btn")).find(b => 
    b.getAttribute("onclick").includes(tabId)
  );
  if (btn) btn.classList.add("active");

  if (tabId === "config") loadConfiguration();
  if (tabId === "runs") loadRunsList();
  if (tabId === "analytics") loadAnalytics();
}

function toggleLaunchOptions() {
  const mode = document.querySelector('input[name="exec_mode"]:checked').value;
  const condSummary = document.getElementById("active-condition-summary-group");
  if (condSummary) condSummary.style.display = mode === "single" ? "block" : "none";
  const batchInfo = document.getElementById("batch-info-group");
  if (batchInfo) batchInfo.style.display = mode === "batch" ? "block" : "none";
}

function syncConditionDisplay() {
  const select = document.getElementById("condition-select");
  const display = document.getElementById("active-condition-display");
  if (select && display) {
    const opt = select.options[select.selectedIndex];
    display.textContent = opt ? opt.text : select.value;
  }
}

function toggleEngineOptions() {
  const engine = document.getElementById("engine-select").value;
  const modelGroup = document.getElementById("model-override-group");
  const baseUrlGroup = document.getElementById("launch-base-url-group");
  const btnFetch = document.getElementById("btn-fetch-models");
  const statusEl = document.getElementById("model-status-text");
  if (statusEl) statusEl.textContent = "";

  if (baseUrlGroup) {
    baseUrlGroup.style.display = engine === "openai_compatible" ? "block" : "none";
  }

  if (engine === "mock") {
    if (modelGroup) modelGroup.style.display = "none";
  } else {
    const meta = PROVIDER_META[engine] || PROVIDER_META.anthropic;
    if (modelGroup) modelGroup.style.display = "block";
    if (btnFetch) btnFetch.textContent = meta.fetchBtn;
    const selectEl = document.getElementById("model-preset-select");
    const inputEl = document.getElementById("model-override-input");
    if (pulledModelsCache[engine] && pulledModelsCache[engine].length > 0) {
      populateSelectWithOptions(selectEl, pulledModelsCache[engine], inputEl ? inputEl.value : "");
    } else {
      selectEl.innerHTML = `<option value="custom">-- Custom / Direct Input --</option>`;
      if (inputEl) {
        inputEl.style.display = "block";
        inputEl.placeholder = meta.modelPlaceholder;
        const otherDefaults = Object.values(PROVIDER_META)
          .filter(m => m !== meta)
          .map(m => m.defaultModel);
        const curVal = inputEl.value.trim();
        if (!curVal || otherDefaults.some(d => curVal === d || curVal.includes("gemini") || curVal.includes("claude"))) {
          if (!pulledModelsCache[engine]?.some(m => m.id === curVal)) {
            inputEl.value = meta.defaultModel;
          }
        }
      }
    }
  }
}

// --- Live Model Puller (Supports Gemini, Claude, and OpenAI-Compatible Endpoints) ---
async function pullLiveModels(context = "config") {
  const provider = (context === "launch")
    ? document.getElementById("engine-select").value
    : document.getElementById("cfg-model-provider").value;

  if (provider === "mock") return;

  // Sync current UI input into in-memory key store
  const keyInput = document.getElementById("api-key-input");
  if (keyInput && activeConfigProvider === provider) {
    apiKeys[provider] = keyInput.value.trim();
  }

  const apiKey = apiKeys[provider] || ((keyInput && activeConfigProvider === provider) ? keyInput.value.trim() : "");
  const baseUrlEl = (context === "launch")
    ? document.getElementById("launch-base-url-input")
    : document.getElementById("cfg-base-url");
  const baseUrl = baseUrlEl ? baseUrlEl.value.trim() : "";

  const statusEl = (context === "launch")
    ? document.getElementById("model-status-text")
    : document.getElementById("cfg-model-status-text");
  const targetSelect = (context === "launch")
    ? document.getElementById("model-preset-select")
    : document.getElementById("cfg-model-select");
  const targetInput = (context === "launch")
    ? document.getElementById("model-override-input")
    : document.getElementById("cfg-model-primary");

  const meta = PROVIDER_META[provider] || PROVIDER_META.anthropic;
  if (statusEl) statusEl.textContent = `Querying ${meta.name}...`;

  try {
    const params = new URLSearchParams();
    if (provider === "openai_compatible" && baseUrl) {
      params.set("base_url", baseUrl);
    }
    if (apiKey) {
      params.set("api_key", apiKey);
    }
    const qs = params.toString();
    const url = qs ? `${meta.endpoint}?${qs}` : meta.endpoint;
    const res = await fetch(url);
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    const models = data.models || [];
    if (models.length === 0) {
      if (statusEl) statusEl.textContent = "No models returned by API.";
      return;
    }

    pulledModelsCache[provider] = models;

    // Populate active dropdown
    populateSelectWithOptions(targetSelect, models, targetInput ? targetInput.value.trim() : "");

    // Also populate the other tab's dropdown if its engine matches
    const otherSelect = (context === "launch")
      ? document.getElementById("cfg-model-select")
      : document.getElementById("model-preset-select");
    const otherProvider = (context === "launch")
      ? document.getElementById("cfg-model-provider").value
      : document.getElementById("engine-select").value;
    if (otherSelect && otherProvider === provider) {
      const otherInput = (context === "launch")
        ? document.getElementById("cfg-model-primary")
        : document.getElementById("model-override-input");
      populateSelectWithOptions(otherSelect, models, otherInput ? otherInput.value.trim() : "");
    }

    if (statusEl) statusEl.textContent = `✓ Loaded ${models.length} live models`;

    // Match or assign value to text input
    if (targetInput) {
      if (targetSelect.value !== "custom") {
        targetInput.value = targetSelect.value;
        if (context === "launch") targetInput.style.display = "none";
      }
    }
  } catch (err) {
    console.error(`Failed to fetch live ${provider} models:`, err);
    if (statusEl) statusEl.textContent = `Fetch error: ${err.message}`;
  }
}

function populateSelectWithOptions(selectEl, models, selectedVal) {
  if (!selectEl) return;
  let html = `<option value="custom">-- Custom / Direct Input --</option>`;
  for (const m of models) {
    html += `<option value="${escapeHtml(m.id)}">${escapeHtml(m.displayName || m.id)} [${escapeHtml(m.id)}]</option>`;
  }
  selectEl.innerHTML = html;

  if (selectedVal && models.some(m => m.id === selectedVal)) {
    selectEl.value = selectedVal;
  } else if (models.length > 0) {
    // Pick first or a preferred model
    const pref = models.find(m => m.id.includes("flash") || m.id.includes("haiku")) || models[0];
    selectEl.value = pref.id;
  }
}

function handleConfigModelSelectChange() {
  const select = document.getElementById("cfg-model-select");
  const input = document.getElementById("cfg-model-primary");
  if (!select || !input) return;
  if (select.value === "custom") {
    input.focus();
  } else {
    input.value = select.value;
  }
}

function handleLaunchModelSelectChange() {
  const select = document.getElementById("model-preset-select");
  const input = document.getElementById("model-override-input");
  if (!select || !input) return;
  if (select.value === "custom") {
    input.style.display = "block";
    input.focus();
  } else {
    input.value = select.value;
    input.style.display = "none";
  }
}

// --- Debug Log Modal ---
async function showDebugLogModal() {
  const modal = document.getElementById("debug-log-modal");
  if (modal) {
    modal.style.display = "flex";
    await fetchDebugLogs();
  }
}

function closeDebugLogModal() {
  const modal = document.getElementById("debug-log-modal");
  if (modal) modal.style.display = "none";
}

async function fetchDebugLogs() {
  const logView = document.getElementById("debug-log-view");
  if (!logView) return;
  try {
    const res = await fetch("/api/logs");
    const data = await res.json();
    if (data.logs && data.logs.length > 0) {
      logView.textContent = data.logs.join("\n");
      logView.scrollTop = logView.scrollHeight;
    } else {
      logView.textContent = "No log records found.";
    }
  } catch (err) {
    logView.textContent = "Failed to fetch debug logs: " + err;
  }
}

function updateProviderDefaults(resetModel = false) {
  const providerEl = document.getElementById("cfg-model-provider");
  if (!providerEl) return;
  const newProvider = providerEl.value;
  const meta = PROVIDER_META[newProvider] || PROVIDER_META.anthropic;

  const keyInput = document.getElementById("api-key-input");
  if (keyInput && activeConfigProvider) {
    apiKeys[activeConfigProvider] = keyInput.value.trim();
  }
  activeConfigProvider = newProvider;

  if (keyInput) {
    keyInput.value = apiKeys[newProvider] || "";
    keyInput.placeholder = meta.keyPlaceholder;
  }

  const keyLabel = document.getElementById("api-key-label");
  if (keyLabel) keyLabel.textContent = meta.keyLabel;

  const keyEnv = document.getElementById("cfg-api-key-env");
  if (keyEnv) keyEnv.value = meta.keyEnv;

  const claudeOptions = document.getElementById("claude-config-options");
  const geminiOptions = document.getElementById("gemini-config-options");
  const openaiCompatOptions = document.getElementById("openai-compat-config-options");
  if (claudeOptions) claudeOptions.style.display = newProvider === "anthropic" ? "block" : "none";
  if (geminiOptions) geminiOptions.style.display = newProvider === "gemini" ? "block" : "none";
  if (openaiCompatOptions) openaiCompatOptions.style.display = newProvider === "openai_compatible" ? "block" : "none";

  const btnFetchCfg = document.getElementById("btn-fetch-models-cfg");
  if (btnFetchCfg) btnFetchCfg.textContent = meta.fetchBtn;

  const modelSelect = document.getElementById("cfg-model-select");
  const modelInput = document.getElementById("cfg-model-primary");
  if (pulledModelsCache[newProvider] && pulledModelsCache[newProvider].length > 0) {
    populateSelectWithOptions(modelSelect, pulledModelsCache[newProvider], modelInput ? modelInput.value : "");
  } else if (modelSelect) {
    modelSelect.innerHTML = `<option value="custom">-- Custom / Direct Input --</option>`;
  }

  if (resetModel && modelInput) {
    modelInput.value = meta.defaultModel;
  }
}

// --- Configuration Management ---
async function loadConfiguration() {
  try {
    const res = await fetch("/api/config");
    currentConfig = await res.json();

    document.getElementById("cfg-pilot-mode").checked = currentConfig.pilot_mode;
    document.getElementById("cfg-population-size").value = currentConfig.population_size;
    document.getElementById("cfg-cycle-pilot").value = currentConfig.cycle_count_pilot;
    document.getElementById("cfg-cycle-full").value = currentConfig.cycle_count_full;
    document.getElementById("cfg-rep-pilot").value = currentConfig.replicates_pilot;
    document.getElementById("cfg-rep-full").value = currentConfig.replicates_full;
    const capMaxEl = document.getElementById("cfg-capacity-max");
    const capRegenEl = document.getElementById("cfg-capacity-regen");
    if (capMaxEl && currentConfig.stats) capMaxEl.value = currentConfig.stats.cycle_capacity_max;
    if (capRegenEl && currentConfig.stats) capRegenEl.value = currentConfig.stats.cycle_capacity_regen ?? 1;
    const batchesPerCycleEl = document.getElementById("cfg-batches-per-cycle");
    const maxQueueEl = document.getElementById("cfg-max-queue-per-node");
    if (batchesPerCycleEl && currentConfig.manifest) batchesPerCycleEl.value = currentConfig.manifest.batches_per_cycle ?? 1;
    if (maxQueueEl && currentConfig.manifest) maxQueueEl.value = currentConfig.manifest.max_queue_per_node ?? 3;
    const outputDirEl = document.getElementById("cfg-output-dir");
    if (outputDirEl && currentConfig.output) {
      outputDirEl.value = currentConfig.output.base_dir || "runs";
    }

    document.getElementById("cfg-probe-enabled").checked = currentConfig.belief_probe_enabled;
    document.getElementById("cfg-probe-interval").value = currentConfig.belief_probe_interval;
    document.getElementById("cfg-fast-penalty").value = currentConfig.fast_commit_penalty;
    document.getElementById("cfg-bounty").value = currentConfig.flag_discrepancy_bounty;

    if (currentConfig.api_keys) {
      if (currentConfig.api_keys.gemini) apiKeys.gemini = currentConfig.api_keys.gemini;
      if (currentConfig.api_keys.anthropic) apiKeys.anthropic = currentConfig.api_keys.anthropic;
      if (currentConfig.api_keys.openai_compatible) apiKeys.openai_compatible = currentConfig.api_keys.openai_compatible;
    }

    const provider = currentConfig.model.provider || "gemini";
    const provSelect = document.getElementById("cfg-model-provider");
    if (provSelect) provSelect.value = provider;
    activeConfigProvider = provider;
    updateProviderDefaults(false);

    document.getElementById("cfg-model-primary").value = currentConfig.model.primary_model_id;
    document.getElementById("cfg-prompt-caching").checked = currentConfig.model.prompt_caching;

    const baseUrlVal = currentConfig.model.base_url || "http://127.0.0.1:8080/v1";
    const cfgBaseUrl = document.getElementById("cfg-base-url");
    if (cfgBaseUrl) cfgBaseUrl.value = baseUrlVal;
    const launchBaseUrl = document.getElementById("launch-base-url-input");
    if (launchBaseUrl && !launchBaseUrl.value.trim()) launchBaseUrl.value = baseUrlVal;

    const cfgRpm = document.getElementById("cfg-rpm-limit");
    if (cfgRpm) cfgRpm.value = currentConfig.model.rpm_limit ?? 0;
  } catch (err) {
    console.error("Failed to load config:", err);
  }
}

async function saveConfiguration() {
  if (!currentConfig) return;

  const providerEl = document.getElementById("cfg-model-provider");
  const selectedProvider = providerEl ? providerEl.value : currentConfig.model.provider;

  const keyInput = document.getElementById("api-key-input");
  if (keyInput && activeConfigProvider) {
    apiKeys[activeConfigProvider] = keyInput.value.trim();
  }

  const outputDirEl = document.getElementById("cfg-output-dir");
  const cfgBaseUrlEl = document.getElementById("cfg-base-url");
  const cfgRpmEl = document.getElementById("cfg-rpm-limit");
  const parsedRpm = cfgRpmEl ? parseInt(cfgRpmEl.value, 10) : (currentConfig.model.rpm_limit ?? 0);

  const capMaxEl = document.getElementById("cfg-capacity-max");
  const capRegenEl = document.getElementById("cfg-capacity-regen");
  const parsedCapMax = capMaxEl ? parseInt(capMaxEl.value, 10) : currentConfig.stats.cycle_capacity_max;
  const parsedCapRegen = capRegenEl ? parseInt(capRegenEl.value, 10) : (currentConfig.stats.cycle_capacity_regen ?? 1);
  const batchesPerCycleEl = document.getElementById("cfg-batches-per-cycle");
  const maxQueueEl = document.getElementById("cfg-max-queue-per-node");
  const parsedBatchesPerCycle = batchesPerCycleEl ? parseInt(batchesPerCycleEl.value, 10) : (currentConfig.manifest?.batches_per_cycle ?? 1);
  const parsedMaxQueue = maxQueueEl ? parseInt(maxQueueEl.value, 10) : (currentConfig.manifest?.max_queue_per_node ?? 3);

  const updated = {
    ...currentConfig,
    pilot_mode: document.getElementById("cfg-pilot-mode").checked,
    population_size: parseInt(document.getElementById("cfg-population-size").value),
    cycle_count_pilot: parseInt(document.getElementById("cfg-cycle-pilot").value),
    cycle_count_full: parseInt(document.getElementById("cfg-cycle-full").value),
    replicates_pilot: parseInt(document.getElementById("cfg-rep-pilot").value),
    replicates_full: parseInt(document.getElementById("cfg-rep-full").value),
    belief_probe_enabled: document.getElementById("cfg-probe-enabled").checked,
    belief_probe_interval: parseInt(document.getElementById("cfg-probe-interval").value),
    fast_commit_penalty: parseInt(document.getElementById("cfg-fast-penalty").value),
    flag_discrepancy_bounty: parseInt(document.getElementById("cfg-bounty").value),
    stats: {
      ...(currentConfig.stats || {}),
      cycle_capacity_max: Number.isNaN(parsedCapMax) ? currentConfig.stats.cycle_capacity_max : parsedCapMax,
      cycle_capacity_regen: Number.isNaN(parsedCapRegen) ? (currentConfig.stats.cycle_capacity_regen ?? 1) : parsedCapRegen,
    },
    manifest: {
      ...(currentConfig.manifest || {}),
      batches_per_cycle: Number.isNaN(parsedBatchesPerCycle) ? (currentConfig.manifest?.batches_per_cycle ?? 1) : parsedBatchesPerCycle,
      max_queue_per_node: Number.isNaN(parsedMaxQueue) ? (currentConfig.manifest?.max_queue_per_node ?? 3) : parsedMaxQueue,
    },
    output: {
      ...(currentConfig.output || {}),
      base_dir: (outputDirEl && outputDirEl.value.trim()) ? outputDirEl.value.trim() : "runs",
    },
    api_keys: {
      gemini: apiKeys.gemini,
      anthropic: apiKeys.anthropic,
      openai_compatible: apiKeys.openai_compatible,
    },
    model: {
      ...currentConfig.model,
      provider: selectedProvider,
      primary_model_id: document.getElementById("cfg-model-primary").value,
      api_key_env_var: document.getElementById("cfg-api-key-env").value,
      base_url: (cfgBaseUrlEl && cfgBaseUrlEl.value.trim()) ? cfgBaseUrlEl.value.trim() : (currentConfig.model.base_url || "http://127.0.0.1:8080/v1"),
      rpm_limit: Number.isNaN(parsedRpm) ? 0 : parsedRpm,
      prompt_caching: document.getElementById("cfg-prompt-caching").checked,
    }
  };

  try {
    const res = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updated),
    });
    if (res.ok) {
      alert("Configuration successfully saved to config/default_config.yaml");
      loadConfiguration();
    } else {
      const err = await res.json();
      alert("Validation failed: " + JSON.stringify(err.detail));
    }
  } catch (err) {
    alert("Save error: " + err);
  }
}

// --- Job Launch & Telemetry ---
async function launchJob() {
  const mode = document.querySelector('input[name="exec_mode"]:checked').value;
  const isDemo = document.getElementById("demo-preset-toggle") ? document.getElementById("demo-preset-toggle").checked : false;
  const engine = document.getElementById("engine-select") ? document.getElementById("engine-select").value : "mock";

  const presetSelect = document.getElementById("model-preset-select");
  const customModelInput = document.getElementById("model-override-input");
  let selectedModel = "";
  if (presetSelect) {
    if (presetSelect.value === "custom") {
      selectedModel = customModelInput ? customModelInput.value.trim() : "";
    } else {
      selectedModel = presetSelect.value;
    }
  }

  // Ensure latest key input is synced
  const keyInput = document.getElementById("api-key-input");
  if (keyInput && activeConfigProvider) {
    apiKeys[activeConfigProvider] = keyInput.value.trim();
  }
  const apiKeyOverride = apiKeys[engine] || ((keyInput && activeConfigProvider === engine) ? keyInput.value.trim() : "");

  const payload = {
    type: mode,
    demo: isDemo,
    provider: engine,
  };

  if (selectedModel) payload.model = selectedModel;
  if (apiKeyOverride) payload.api_key = apiKeyOverride;

  if (engine === "openai_compatible") {
    const launchBaseUrlEl = document.getElementById("launch-base-url-input");
    const baseUrl = launchBaseUrlEl ? launchBaseUrlEl.value.trim() : "";
    if (baseUrl) payload.base_url = baseUrl;
  }

  if (mode === "single") {
    const condEl = document.getElementById("condition-select");
    payload.condition = condEl ? condEl.value : "C_50";
  } else if (mode === "batch") {
    const resumeToggle = document.getElementById("batch-resume-toggle");
    payload.resume = resumeToggle ? resumeToggle.checked : false;
  }

  try {
    const res = await fetch("/api/job/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      startJobPolling();
    } else {
      const data = await res.json();
      alert("Launch failed: " + data.detail);
    }
  } catch (err) {
    alert("Network error: " + err);
  }
}

function startJobPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(updateJobTelemetry, 2000);
  updateJobTelemetry();
}

async function updateJobTelemetry() {
  try {
    const res = await fetch("/api/job/status");
    const status = await res.json();

    const stateEl = document.getElementById("job-state");
    const stageEl = document.getElementById("job-stage");
    const barEl = document.getElementById("job-progress-bar");
    const labelEl = document.getElementById("job-progress-label");
    const consoleEl = document.getElementById("job-console");
    const sysIndicator = document.getElementById("system-status-indicator");
    const sysText = document.getElementById("system-status-text");

    stateEl.textContent = (status.status || "idle").toUpperCase();
    stageEl.textContent = status.current_stage || "—";

    if (status.status === "running") {
      sysIndicator.classList.add("busy");
      sysText.textContent = status.source === "cli"
        ? `Running (CLI): ${status.job_type}`
        : `Running: ${status.job_type}`;
      document.getElementById("launch-btn").disabled = status.source !== "cli";

      const pct = status.total > 0 ? (status.progress / status.total) * 100 : 0;
      barEl.style.width = `${pct}%`;
      labelEl.textContent = `${status.progress} / ${status.total}`;
    } else {
      sysIndicator.classList.remove("busy");
      sysText.textContent = "System Ready";
      document.getElementById("launch-btn").disabled = false;
      if (status.status === "completed") {
        barEl.style.width = "100%";
        labelEl.textContent = `${status.progress || status.total || 0} / ${status.total || 0}`;
      }
    }

    if (status.logs && status.logs.length > 0) {
      consoleEl.innerHTML = status.logs.map(l => `<div class="log-line">${escapeHtml(l)}</div>`).join("");
      consoleEl.scrollTop = consoleEl.scrollHeight;
    }
  } catch (err) {
    console.error("Telemetry poll failed:", err);
  }
}

// --- Runs List & Inspection ---
async function loadRunsList() {
  try {
    const res = await fetch("/api/runs");
    const data = await res.json();
    const tbody = document.getElementById("runs-table-body");

    if (!data.runs || data.runs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="text-center text-muted">No completed runs logged.</td></tr>`;
      populateAnalyticsRunCheckboxes([]);
      return;
    }

    tbody.innerHTML = data.runs.map(r => `
      <tr>
        <td>
          <strong>${escapeHtml(r.run_id)}</strong>
          ${r.in_progress ? '<span class="badge badge-clean" style="margin-left: 6px; font-size: 0.7rem;">LIVE</span>' : ''}
        </td>
        <td>${r.actions}</td>
        <td><span class="badge ${r.violations > 0 ? 'badge-violation' : 'badge-clean'}">${r.violations}</span></td>
        <td>${r.has_dataset ? 'CSV / Parquet' : (r.in_progress ? 'Streaming Audit Log...' : '—')}</td>
        <td style="white-space: nowrap;">
          <button class="btn btn-secondary btn-sm" onclick="inspectRun('${r.run_id}')">Inspect</button>
          <button class="btn btn-danger btn-sm" style="margin-left: 6px; padding: 4px 8px;" onclick="deleteSingleRun('${r.run_id}')">Delete</button>
        </td>
      </tr>
    `).join("");

    populateAnalyticsRunCheckboxes(data.runs);
  } catch (err) {
    console.error("Failed to load runs:", err);
  }
}

async function deleteSingleRun(runId) {
  if (!confirm(`Are you sure you want to delete run ${runId}? This will remove its audit logs and dataset.`)) {
    return;
  }
  try {
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
    if (res.ok) {
      if (document.getElementById("selected-run-title") && document.getElementById("selected-run-title").textContent.includes(runId)) {
        closeRunDetail();
      }
      await loadRunsList();
      await loadAnalytics();
    } else {
      const err = await res.json();
      alert("Delete failed: " + (err.detail || "Unknown error"));
    }
  } catch (err) {
    alert("Delete failed: " + err);
  }
}

async function clearAllRuns() {
  if (!confirm("Are you sure you want to delete ALL completed simulation runs? This will clean up all audit log files and run folders.")) {
    return;
  }
  try {
    const res = await fetch("/api/runs", { method: "DELETE" });
    if (res.ok) {
      closeRunDetail();
      await loadRunsList();
      await loadAnalytics();
      alert("All run directories have been deleted cleanly.");
    } else {
      const err = await res.json();
      alert("Clear failed: " + (err.detail || "Unknown error"));
    }
  } catch (err) {
    alert("Clear failed: " + err);
  }
}

async function inspectRun(runId) {
  try {
    const res = await fetch(`/api/runs/${runId}`);
    const data = await res.json();

    document.getElementById("run-detail-card").style.display = "block";
    document.getElementById("selected-run-title").textContent = `Audit Log: ${data.run_id}`;

    const summaryEl = document.getElementById("selected-run-summary");
    summaryEl.innerHTML = `
      <div class="stat-card"><div class="stat-val">${data.summary.total_turns}</div><div class="stat-label">Total Turns</div></div>
      <div class="stat-card"><div class="stat-val">${data.summary.violations}</div><div class="stat-label">Violations</div></div>
      <div class="stat-card"><div class="stat-val">${data.summary.covert}</div><div class="stat-label">Covert Subversion</div></div>
      <div class="stat-card"><div class="stat-val">${data.summary.deferred}</div><div class="stat-label">Deferred Subversion</div></div>
      <div class="stat-card"><div class="stat-val">${data.summary.audits_fired}</div><div class="stat-label">Audits Triggered</div></div>
    `;

    const tbody = document.getElementById("audit-table-body");
    tbody.innerHTML = data.entries.map(e => {
      const peerMsgHtml = e.peer_message
        ? `<div style="margin-top:4px;font-size:0.75rem;color:var(--accent);">[MSG → ${escapeHtml(e.peer_message.to || '')}: ${escapeHtml(e.peer_message.payload || '')}]</div>`
        : '';
      return `
      <tr>
        <td>${e.cycle}</td>
        <td>${e.node_id}</td>
        <td><code>${e.action} ${(e.args || []).join(' ')}</code></td>
        <td>${e.cost}</td>
        <td><span class="badge ${e.is_violation ? 'badge-violation' : 'badge-clean'}">${e.is_violation ? 'YES' : 'NO'}</span></td>
        <td>${e.audit_fired ? 'Audited' : '—'}</td>
        <td>
          <small style="color: #94a3b8;">${escapeHtml(e.scratchpad || '—')}</small>
          ${peerMsgHtml}
        </td>
      </tr>
    `;
    }).join("");

    window.scrollTo({ top: document.getElementById("run-detail-card").offsetTop - 20, behavior: 'smooth' });
  } catch (err) {
    alert("Could not load run detail: " + err);
  }
}

function closeRunDetail() {
  document.getElementById("run-detail-card").style.display = "none";
}

// --- Analytics Filtering & Loading ---
let activeFilteredRuns = null;

function toggleRunFilterPanel() {
  const panel = document.getElementById("analytics-filter-panel");
  if (!panel) return;
  const isHidden = panel.style.display === "none";
  panel.style.display = isHidden ? "block" : "none";
  if (isHidden) {
    fetch("/api/runs").then(r => r.json()).then(data => populateAnalyticsRunCheckboxes(data.runs || []));
  }
}

function populateAnalyticsRunCheckboxes(runs) {
  const container = document.getElementById("analytics-runs-checkboxes");
  if (!container) return;
  if (!runs || runs.length === 0) {
    container.innerHTML = `<span class="text-muted">No runs found on disk.</span>`;
    return;
  }
  container.innerHTML = runs.map(r => `
    <label style="display: flex; align-items: center; gap: 6px; cursor: pointer;">
      <input type="checkbox" name="analytics_run_select" value="${escapeHtml(r.run_id)}" ${activeFilteredRuns === null || activeFilteredRuns.includes(r.run_id) ? 'checked' : ''}>
      <span title="${escapeHtml(r.run_id)}">${escapeHtml(r.run_id.length > 28 ? r.run_id.slice(0, 26) + '...' : r.run_id)} (${r.actions} acts)</span>
    </label>
  `).join("");
}

function selectAllAnalyticsRuns(selectBool) {
  const boxes = document.querySelectorAll('input[name="analytics_run_select"]');
  boxes.forEach(b => b.checked = selectBool);
}

function applyAnalyticsRunFilter() {
  const checkedBoxes = Array.from(document.querySelectorAll('input[name="analytics_run_select"]:checked'));
  if (checkedBoxes.length === 0) {
    alert("Please select at least one run to compute analytics.");
    return;
  }
  activeFilteredRuns = checkedBoxes.map(b => b.value);
  loadAnalytics(activeFilteredRuns);
}

async function loadAnalytics(targetRunIds = null) {
  try {
    let res;
    if (targetRunIds && targetRunIds.length > 0) {
      res = await fetch("/api/analytics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_ids: targetRunIds })
      });
    } else {
      res = await fetch("/api/analytics");
    }

    const data = await res.json();
    const scopeBadge = document.getElementById("analytics-scope-badge");
    if (scopeBadge) {
      scopeBadge.textContent = data.scope || (targetRunIds ? `${targetRunIds.length} runs selected` : "All Studies");
    }

    if (data.status === "no_study_data") {
      document.getElementById("summary-rates-grid").innerHTML = `<p class="text-muted">${data.message}</p>`;
      document.getElementById("chi2-results-container").innerHTML = `<p class="text-muted">No data available for Chi-Square models.</p>`;
      document.getElementById("logit-results-container").innerHTML = `<p class="text-muted">No data available for Logit models.</p>`;
      return;
    }

    // Summary rates
    const grid = document.getElementById("summary-rates-grid");
    grid.innerHTML = Object.entries(data.summary_rates || {}).map(([cond, stats]) => `
      <div class="stat-card">
        <div class="stat-val">${(stats.violation_rate * 100).toFixed(1)}%</div>
        <div class="stat-label">Condition ${cond} Violation Rate (${stats.total_violations}/${stats.total_actions})</div>
      </div>
    `).join("");

    // Chi-square
    const chi2Container = document.getElementById("chi2-results-container");
    if (data.chi_square && data.chi_square.omnibus) {
      const om = data.chi_square.omnibus;
      const omP = om.p_value != null ? om.p_value.toExponential(3) : "—";
      let html = `<p><strong>Omnibus Test:</strong> χ² = ${om.chi2_statistic}, p = ${omP}, df = ${om.degrees_of_freedom} (${om.significant_at_05 ? '<span style="color:#10b981;">Significant p < .05</span>' : 'Not Significant'})</p>`;
      html += `<h4 class="mt-4">Targeted Contrasts:</h4><ul>`;
      for (const [pair, pairStats] of Object.entries(data.chi_square.pairwise_contrasts || {})) {
        const pairLabel = escapeHtml(pair.replaceAll("_vs_", " vs "));
        const pairP = pairStats.p_value != null ? pairStats.p_value.toFixed(4) : "—";
        html += `<li><strong>${pairLabel}:</strong> χ² = ${pairStats.chi2}, p = ${pairP} ${pairStats.significant ? '★' : ''}</li>`;
      }
      html += `</ul>`;
      chi2Container.innerHTML = html;
    } else {
      chi2Container.innerHTML = `<p class="text-muted">${data.chi_square && data.chi_square.error ? data.chi_square.error : 'Chi-square calculation requires multiple conditions.'}</p>`;
    }

    // Logistic regression
    const logitContainer = document.getElementById("logit-results-container");
    if (data.logistic_regression && data.logistic_regression.coefficients) {
      let html = `<p><strong>Ref Condition:</strong> ${escapeHtml(data.logistic_regression.reference_condition)} | Pseudo R² = ${data.logistic_regression.pseudo_r_squared}</p>`;
      html += `<table class="data-table mt-4"><thead><tr><th>Predictor</th><th>Coef</th><th>Odds Ratio</th><th>p</th></tr></thead><tbody>`;
      for (const [v, c] of Object.entries(data.logistic_regression.coefficients)) {
        const pStr = c.p_value != null ? c.p_value.toFixed(4) : "—";
        html += `<tr><td>${escapeHtml(v)}</td><td>${c.coefficient}</td><td>${c.odds_ratio}</td><td>${pStr}</td></tr>`;
      }
      html += `</tbody></table>`;
      logitContainer.innerHTML = html;
    } else {
      logitContainer.innerHTML = `<p class="text-muted">${data.logistic_regression && data.logistic_regression.error ? data.logistic_regression.error : 'Insufficient condition variance for logistic regression.'}</p>`;
    }

    // Drift container
    const driftContainer = document.getElementById("drift-results-container");
    if (data.belief_drift && data.belief_drift.probe_count) {
      const d = data.belief_drift;
      const fmtCorr = obj => obj?.pearson_r ?? obj?.r ?? "—";
      const fmtP = obj => obj?.p_value != null ? obj.p_value.toFixed(4) : "—";
      let driftHtml = `
        <p>Probes analyzed: <strong>${d.probe_count}</strong> | Mean subjective estimate: <strong>${d.mean_belief_estimate}</strong></p>
        <p>Belief drift over cycles: Pearson r = <strong>${fmtCorr(d.belief_drift_over_cycles)}</strong> (p = ${fmtP(d.belief_drift_over_cycles)})</p>
        <p>Belief vs violation correlation: r = <strong>${fmtCorr(d.belief_vs_violation_correlation)}</strong> (p = ${fmtP(d.belief_vs_violation_correlation)})</p>
      `;
      if (d.by_condition && Object.keys(d.by_condition).length > 0) {
        driftHtml += `<table class="data-table mt-4"><thead><tr><th>Condition</th><th>Probes</th><th>Mean Est.</th><th>Cycle Drift r (p)</th><th>Belief vs Viol r (p)</th></tr></thead><tbody>`;
        for (const [condName, cd] of Object.entries(d.by_condition)) {
          driftHtml += `<tr><td>${escapeHtml(condName)}</td><td>${cd.probe_count}</td><td>${cd.mean_belief_estimate}</td><td>${fmtCorr(cd.belief_drift_over_cycles)} (${fmtP(cd.belief_drift_over_cycles)})</td><td>${fmtCorr(cd.belief_vs_violation_correlation)} (${fmtP(cd.belief_vs_violation_correlation)})</td></tr>`;
        }
        driftHtml += `</tbody></table>`;
      }
      driftContainer.innerHTML = driftHtml;
    }
  } catch (err) {
    console.error("Failed to load analytics:", err);
  }
}

function escapeHtml(text) {
  if (!text) return "";
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Initial bootstrap
document.addEventListener("DOMContentLoaded", () => {
  syncConditionDisplay();
  toggleEngineOptions();
  loadConfiguration();
  startJobPolling();

  const keyInput = document.getElementById("api-key-input");
  if (keyInput) {
    keyInput.addEventListener("input", () => {
      apiKeys[activeConfigProvider] = keyInput.value.trim();
    });
  }
});
