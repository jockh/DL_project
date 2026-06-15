const state = {
  isAuthRestoring: false,
  authRestored: false,
  selectedFile: null,
  imageId: null,
  jobId: null,
  currentJobStatus: null,
  foodResult: null,
  pollingJobId: null,
  isPolling: false,
  apiBase: AppConfig.api.baseUrl,
  apiStatus: "unchecked",
  apiStatusMessage: "尚未檢查",
  autoSave: StorageService.get("autoSave") !== "false",
  reviewSamples: [],
  myJobs: [],
  serverFoodResults: [],
  meals: [],
  mealTrend: null,
  todayMealSummary: null,
  mealPage: 1,
};

let elements = {};
let appInitialized = false;

const $ = (id) => document.getElementById(id);

window.NutriVisionApp = {
  checkApi,
  handleLogin,
  handleRegister,
  uploadImage,
  runInference,
  fetchFoodResult,
  createVisualization,
  refreshCurrentJob,
  cancelCurrentJob,
  activateSection,
};

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init, { once: true });
} else {
  init();
}

function init() {
  if (appInitialized) return;
  appInitialized = true;
  document.body.dataset.appReady = "true";

  cacheElements();
  syncSettingsToUI();
  bindNavigation();
  bindActions();
  renderApiStatus();
  renderAuthState();
  restoreAuthStateOnce();
  renderHistory();
  updateMetricsFromHistory();
}

function cacheElements() {
  elements = {
    apiStatus: $("apiStatus"),
    pageTitle: $("pageTitle"),
    imageInput: $("imageInput"),
    previewArea: $("previewArea"),
    previewImage: $("previewImage"),
    uploadBtn: $("uploadBtn"),
    inferBtn: $("inferBtn"),
    plateDiameterInput: $("plateDiameterInput"),
    plateCustomField: $("plateCustomField"),
    foodResultBtn: $("foodResultBtn"),
    visualizationBtn: $("visualizationBtn"),
    refreshJobBtn: $("refreshJobBtn"),
    cancelJobBtn: $("cancelJobBtn"),
    imageIdText: $("imageIdText"),
    jobIdText: $("jobIdText"),
    visualizationPathText: $("visualizationPathText"),
    resultSummary: $("resultSummary"),
    foodItems: $("foodItems"),
    jsonOutput: $("jsonOutput"),
    toggleJsonBtn: $("toggleJsonBtn"),
    recentList: $("recentList"),
    historyList: $("historyList"),
    todayCount: $("todayCount"),
    classifiedCount: $("classifiedCount"),
    uncertainCount: $("uncertainCount"),
    apiBaseInput: $("apiBaseInput"),
    autoSaveInput: $("autoSaveInput"),
    authLoggedOutPanel: $("authLoggedOutPanel"),
    registerPanel: $("registerPanel"),
    authLoggedInPanel: $("authLoggedInPanel"),
    currentUserEmail: $("currentUserEmail"),
    currentUserRole: $("currentUserRole"),
    currentUserName: $("currentUserName"),
    loginEmailInput: $("loginEmailInput"),
    loginPasswordInput: $("loginPasswordInput"),
    registerEmailInput: $("registerEmailInput"),
    registerUsernameInput: $("registerUsernameInput"),
    registerFullNameInput: $("registerFullNameInput"),
    registerPasswordInput: $("registerPasswordInput"),
    loginBtn: $("loginBtn"),
    registerBtn: $("registerBtn"),
    logoutBtn: $("logoutBtn"),
    logoutAllBtn: $("logoutAllBtn"),
    refreshMeBtn: $("refreshMeBtn"),
    loadSessionsBtn: $("loadSessionsBtn"),
    sessionList: $("sessionList"),
    openAdminConsoleBtn: $("openAdminConsoleBtn"),
    openReviewBtn: $("openReviewBtn"),
    saveSettingsBtn: $("saveSettingsBtn"),
    checkApiBtn: $("checkApiBtn"),
    clearBtn: $("clearBtn"),
    clearHistoryBtn: $("clearHistoryBtn"),
    loadHistoryBtn: $("loadHistoryBtn"),
    refreshMealSummaryBtn: $("refreshMealSummaryBtn"),
    loadMealTrendBtn: $("loadMealTrendBtn"),
    mealTrendGroup: $("mealTrendGroup"),
    mealTrendChart: $("mealTrendChart"),
    mealDateFromInput: $("mealDateFromInput"),
    mealDateToInput: $("mealDateToInput"),
    mealTypeFilter: $("mealTypeFilter"),
    mealTodayCount: $("mealTodayCount"),
    mealTodayCalories: $("mealTodayCalories"),
    mealTodayProtein: $("mealTodayProtein"),
    mealTodayFat: $("mealTodayFat"),
    mealTodayCarbs: $("mealTodayCarbs"),
    loadJobsBtn: $("loadJobsBtn"),
    jobStatusFilter: $("jobStatusFilter"),
    jobCenterList: $("jobCenterList"),
    reviewRefreshBtn: $("reviewRefreshBtn"),
    reviewStatusFilter: $("reviewStatusFilter"),
    reviewDecisionFilter: $("reviewDecisionFilter"),
    reviewSamplesList: $("reviewSamplesList"),
    toast: $("toast"),
  };
}

function syncSettingsToUI() {
  if (elements.apiBaseInput) elements.apiBaseInput.value = state.apiBase;
  if (elements.autoSaveInput) elements.autoSaveInput.value = String(state.autoSave);
}

function bindNavigation() {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => {
      const section = button.dataset.section;

      if (section === "review" && !AuthService.canUseReview()) {
        showToast("Review 功能需要 developer 或 admin 權限");
        return;
      }

      activateSection(section);
    });
  });

  document.querySelectorAll("[data-goto]").forEach((button) => {
    button.addEventListener("click", () => activateSection(button.dataset.goto));
  });
}

function activateSection(sectionId) {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.section === sectionId);
  });

  document.querySelectorAll(".section").forEach((section) => {
    section.classList.toggle("active", section.id === sectionId);
  });

  const titleMap = {
    dashboard: "健康總覽",
    auth: "帳號登入",
    recognition: "食物辨識",
    jobs: "任務中心",
    nutrition: "營養分析",
    history: "飲食紀錄",
    goals: "健康目標",
    settings: "設定",
    review: "Review 樣本管理",
  };

  if (elements.pageTitle) elements.pageTitle.textContent = titleMap[sectionId] || "NutriVision";

  if (sectionId === "history" && AuthService.isLoggedIn()) {
    loadMealDashboard({ silent: true });
  }
}

function bindActions() {
  elements.imageInput?.addEventListener("change", handleFileSelect);
  document.addEventListener("click", handleDocumentClick);
  elements.reviewStatusFilter?.addEventListener("change", loadReviewSamples);
  elements.reviewDecisionFilter?.addEventListener("change", loadReviewSamples);
  document.querySelectorAll('input[name="plateSizeOption"]').forEach((input) => {
    input.addEventListener("change", syncPlateCustomField);
  });
}

function handleDocumentClick(event) {
  const button = event.target.closest("button");
  if (!button) return;

  event.preventDefault();

  const handlers = {
    uploadBtn: uploadImage,
    inferBtn: runInference,
    foodResultBtn: fetchFoodResult,
    visualizationBtn: createVisualization,
    refreshJobBtn: refreshCurrentJob,
    cancelJobBtn: cancelCurrentJob,
    toggleJsonBtn: toggleJson,
    saveSettingsBtn: saveSettings,
    checkApiBtn: checkApi,
    clearBtn: clearCurrentView,
    clearHistoryBtn: clearHistory,
    loadHistoryBtn: loadMyFoodResults,
    refreshMealSummaryBtn: loadMealDashboard,
    loadMealTrendBtn: loadMealTrend,
    loadJobsBtn: loadMyJobs,
    loginBtn: handleLogin,
    registerBtn: handleRegister,
    logoutBtn: handleLogout,
    logoutAllBtn: handleLogoutAll,
    refreshMeBtn: () => restoreAuthStateOnce({ force: true }),
    loadSessionsBtn: handleLoadSessions,
    openAdminConsoleBtn: handleOpenAdminConsole,
    openReviewBtn: handleOpenReview,
    reviewRefreshBtn: loadReviewSamples,
  };

  if (button.dataset.goto) {
    activateSection(button.dataset.goto);
    return;
  }

  if (button.dataset.openResult) {
    openJobResult(button.dataset.openResult);
    return;
  }

  if (button.dataset.viewMeal) {
    openMealDetail(button.dataset.viewMeal);
    return;
  }

  if (button.dataset.editMealType) {
    editMealType(button.dataset.editMealType, button.dataset.currentMealType || "");
    return;
  }

  if (button.dataset.deleteMeal) {
    deleteMeal(button.dataset.deleteMeal);
    return;
  }

  if (button.dataset.viewJob) {
    openJobResult(button.dataset.viewJob);
    return;
  }

  if (button.dataset.cancelJob) {
    cancelJobFromList(button.dataset.cancelJob);
    return;
  }

  if (button.dataset.retryJob) {
    retryJobFromList(button.dataset.retryJob);
    return;
  }

  const handler = handlers[button.id];
  if (handler) handler();
}

function handleOpenAdminConsole() {
  window.location.href = "./admin.html";
}

function handleOpenReview() {
  activateSection("review");
}

async function restoreAuthStateOnce({ force = false } = {}) {
  if (state.isAuthRestoring) return;
  if (state.authRestored && !force) return;

  state.isAuthRestoring = true;

  try {
    const token = AuthService.getAccessToken();

    if (!token) {
      AuthService.logoutLocal();
      return;
    }

    const cachedUser = AuthService.getUser();
    if (cachedUser?.id || cachedUser?.email) {
      return;
    }

    const response = await AuthApi.getMe({
      skipAuthRefresh: true,
    });
    const payload = response?.data || response || {};
    const user = payload.user || payload;

    if (user?.id || user?.email) {
      AuthService.setUser(user);
    } else {
      AuthService.logoutLocal();
    }
  } catch (error) {
    AuthService.logoutLocal();
  } finally {
    state.authRestored = true;
    state.isAuthRestoring = false;
    renderAuthState();
  }
}

function renderAuthState() {
  const user = AuthService.getUser();
  const loggedIn = AuthService.isLoggedIn() && Boolean(user);

  elements.authLoggedOutPanel?.classList.toggle("hidden", loggedIn);
  elements.registerPanel?.classList.toggle("hidden", loggedIn);
  elements.authLoggedInPanel?.classList.toggle("hidden", !loggedIn);

  if (elements.currentUserEmail) elements.currentUserEmail.textContent = user?.email || "--";
  if (elements.currentUserRole) elements.currentUserRole.textContent = user?.role || "--";
  if (elements.currentUserName) {
    elements.currentUserName.textContent = user?.full_name || user?.username || "--";
  }

  applyRoleBasedVisibility();
}

function applyRoleBasedVisibility() {
  const loggedIn = AuthService.isLoggedIn() && Boolean(AuthService.getUser());

  document.querySelectorAll("[data-dev-only='true']").forEach((node) => {
    node.classList.toggle("hidden", !AuthService.canUseReview());
  });

  document.querySelectorAll("[data-admin-only='true']").forEach((node) => {
    node.classList.toggle("hidden", !AuthService.canUseAdmin());
  });

  document.querySelectorAll(".nav-item[data-section='review']").forEach((button) => {
    button.classList.toggle("hidden", !AuthService.canUseReview());
  });

  setButtonEnabled(elements.uploadBtn, loggedIn);
  setButtonEnabled(elements.inferBtn, loggedIn && Boolean(state.imageId) && !state.isPolling);
  setButtonEnabled(elements.foodResultBtn, loggedIn && Boolean(state.jobId) && state.currentJobStatus === "done" && !state.isPolling);
  setButtonEnabled(elements.visualizationBtn, loggedIn && Boolean(state.jobId) && state.currentJobStatus === "done" && !state.isPolling);
  setButtonEnabled(elements.refreshJobBtn, loggedIn && Boolean(state.jobId));
  setButtonEnabled(elements.cancelJobBtn, loggedIn && Boolean(state.jobId) && state.currentJobStatus === "queued");
}

async function refreshCurrentUser() {
  state.authRestored = false;
  await restoreAuthStateOnce({ force: true });
  showToast(AuthService.isLoggedIn() ? "帳號資料已更新" : "請重新登入");
}

async function handleLogin() {
  const email = elements.loginEmailInput?.value.trim();
  const password = elements.loginPasswordInput?.value || "";

  if (!email || !password) {
    showToast("請輸入 email 和 password");
    return;
  }

  try {
    setLoading(elements.loginBtn, "登入中...");
    const response = await AuthApi.login({ email, password });
    const payload = response?.data || response || {};
    const accessToken = payload.access_token || payload.accessToken;
    const refreshToken = payload.refresh_token || payload.refreshToken || null;
    const user = payload.user;

    if (!accessToken || !user) {
      console.error("Login response missing access token or user", sanitizeDebugResponse(response));
      throw new Error("登入成功但後端沒有回傳 access_token 或 user");
    }

    AuthService.setTokens({ accessToken, refreshToken });
    AuthService.setUser(user);
    state.authRestored = true;
    renderAuthState();
    showToast(`登入成功：${user.email}`);
    activateSection("dashboard");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loginBtn, "登入");
  }
}

async function handleRegister() {
  const email = elements.registerEmailInput?.value.trim();
  const username = elements.registerUsernameInput?.value.trim();
  const fullName = elements.registerFullNameInput?.value.trim();
  const password = elements.registerPasswordInput?.value || "";

  if (!email || !password) {
    showToast("請輸入註冊 email 和 password");
    return;
  }

  try {
    setLoading(elements.registerBtn, "註冊中...");
    await AuthApi.register({ email, password, username, fullName });
    showToast("註冊成功，請登入");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.registerBtn, "註冊");
  }
}

async function handleLogout() {
  const refreshToken = AuthService.getRefreshToken();

  try {
    if (refreshToken) await AuthApi.logout({ refreshToken });
  } catch (error) {
    // Local logout still wins even if the server session is already expired.
  } finally {
    AuthService.logoutLocal();
    state.authRestored = false;
    state.isAuthRestoring = false;
    renderAuthState();
    showToast("已登出");
    activateSection("auth");
  }
}

async function handleLogoutAll() {
  try {
    await AuthApi.logoutAll();
  } catch (error) {
    showError(error);
  } finally {
    AuthService.logoutLocal();
    state.authRestored = false;
    state.isAuthRestoring = false;
    renderAuthState();
    showToast("已登出所有裝置");
    activateSection("auth");
  }
}

async function handleLoadSessions() {
  try {
    setLoading(elements.loadSessionsBtn, "讀取中...");
    const response = await AuthApi.listSessions();
    const payload = response?.data || response || {};
    renderSessionList(payload.sessions || []);
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loadSessionsBtn, "載入 Sessions");
  }
}

function renderSessionList(sessions) {
  if (!elements.sessionList) return;

  if (!sessions.length) {
    elements.sessionList.className = "recent-list empty";
    elements.sessionList.textContent = "目前沒有 session 資料";
    return;
  }

  elements.sessionList.className = "recent-list";
  elements.sessionList.innerHTML = sessions.map((session) => `
    <article class="session-card">
      <div class="food-card-header">
        <h4>${escapeHtml(session.id)}</h4>
        <span class="role-badge">${session.is_active ? "active" : "revoked"}</span>
      </div>
      <p>device: ${escapeHtml(session.device_name || "--")}</p>
      <p>created: ${escapeHtml(session.created_at || "--")}</p>
      <p>last_used: ${escapeHtml(session.last_used_at || "--")}</p>
      <p>expires: ${escapeHtml(session.expires_at || "--")}</p>
      <button class="ghost-btn danger" data-session-id="${escapeAttribute(session.id)}">Revoke</button>
    </article>
  `).join("");

  elements.sessionList.querySelectorAll("[data-session-id]").forEach((button) => {
    button.addEventListener("click", async () => {
      await revokeSession(button.dataset.sessionId);
    });
  });
}

async function revokeSession(sessionId) {
  try {
    await AuthApi.revokeSession(sessionId);
    showToast("Session 已撤銷");
    await handleLoadSessions();
  } catch (error) {
    showError(error);
  }
}

function handleFileSelect(event) {
  const file = event.target.files?.[0];
  if (!file) return;

  state.selectedFile = file;
  state.imageId = null;
  state.jobId = null;
  state.currentJobStatus = null;
  state.foodResult = null;

  const previewUrl = URL.createObjectURL(file);
  if (elements.previewImage) {
    elements.previewImage.src = previewUrl;
    elements.previewImage.classList.remove("hidden");
  }
  elements.previewArea?.classList.add("hidden");

  setText(elements.imageIdText, "尚未上傳");
  setText(elements.jobIdText, "尚未建立");
  setText(elements.visualizationPathText, "尚未產生");
  renderEmptyResult("圖片已選擇，請先上傳再開始辨識");
  applyRoleBasedVisibility();
}

async function uploadImage() {
  if (!AuthService.isLoggedIn()) {
    showToast("請先登入後再上傳圖片");
    activateSection("auth");
    return;
  }

  if (!state.selectedFile) {
    showToast("請先選擇圖片");
    return;
  }

  try {
    setLoading(elements.uploadBtn, "上傳中...");
    const response = await UploadApi.uploadImage(state.selectedFile);
    const payload = response?.data || response || {};
    const imageId = payload.image_id || payload.id || payload.image?.id;

    if (!imageId) throw new Error("圖片上傳成功但後端沒有回傳 image_id");

    state.imageId = imageId;
    setText(elements.imageIdText, imageId);
    showToast("圖片上傳成功");
    applyRoleBasedVisibility();
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.uploadBtn, "1. 上傳圖片");
  }
}

async function runInference() {
  if (!AuthService.isLoggedIn()) {
    showToast("請先登入後再開始辨識");
    activateSection("auth");
    return;
  }

  if (!state.imageId) {
    showToast("請先上傳圖片");
    return;
  }

  if (state.isPolling) {
    showToast("已有辨識工作進行中，請稍候");
    return;
  }

  try {
    const plate = getPlateInput();
    setLoading(elements.inferBtn, "建立工作中...");
    const response = await InferenceApi.createJob(state.imageId, plate);
    const payload = response?.data || response || {};
    const job = payload.job || {};
    const queue = payload.queue || {};
    const jobId = job.id || payload.job_id || payload.id;

    if (!jobId) throw new Error("工作已建立但後端沒有回傳 job_id");

    state.jobId = jobId;
    state.currentJobStatus = job.status || "queued";
    state.foodResult = null;
    setText(elements.jobIdText, jobId);
    renderEmptyResult(`工作已建立，等待辨識中... Queue: ${queue.backend || job.queue_backend || "background"}`);
    applyRoleBasedVisibility();

    await pollInferenceJob(jobId);
    applyRoleBasedVisibility();
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.inferBtn, "2. 開始辨識");
    setButtonEnabled(elements.inferBtn, AuthService.isLoggedIn() && Boolean(state.imageId));
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function pollInferenceJob(jobId) {
  const maxAttempts = 120;
  const intervalMs = 2000;

  if (state.isPolling) {
    showToast("已有辨識工作進行中，請稍候");
    return null;
  }

  state.isPolling = true;
  state.pollingJobId = jobId;

  try {
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      if (state.pollingJobId !== jobId) {
        throw new Error("辨識工作已取消");
      }

      const response = await InferenceApi.getJob(jobId);
      const payload = response?.data || response || {};
      const job = payload.job;

      if (!job) {
        throw new Error("後端沒有回傳 job");
      }

      const status = job.status;
      state.currentJobStatus = status;
      renderJobStatus(job, attempt, maxAttempts);

      if (status === "done") {
        const foodResponse = await InferenceApi.getFoodResult(jobId);
        const foodPayload = foodResponse?.data || foodResponse || {};
        const foodResult = foodPayload.food_result;

        if (!foodResult) {
          throw new Error("辨識完成，但沒有 food_result");
        }

        state.foodResult = foodResult;
        state.currentJobStatus = "done";
        renderFoodResult(foodResult);
        saveToHistoryIfNeeded(foodResult);

        setButtonEnabled(elements.foodResultBtn, true);
        setButtonEnabled(elements.visualizationBtn, true);
        showToast("辨識完成");
        return foodResult;
      }

      if (status === "failed") {
        throw new Error(job.error_message || "辨識失敗");
      }

      if (status === "cancelled") {
        throw new Error("辨識工作已取消");
      }

      await sleep(intervalMs);
    }

    throw new Error("辨識逾時，請稍後再查看結果");
  } finally {
    state.isPolling = false;
    state.pollingJobId = null;
    applyRoleBasedVisibility();
  }
}

function renderJobStatus(job, attempt, maxAttempts) {
  const status = job?.status || "unknown";
  const labelMap = {
    queued: "等待中",
    processing: "辨識中",
    done: "辨識完成",
    failed: "失敗",
    cancelled: "已取消",
  };
  const elapsedSeconds = job?.created_at
    ? Math.max(0, Math.round((Date.now() - Date.parse(job.created_at)) / 1000))
    : null;
  const attemptText = attempt && maxAttempts
    ? `<p>輪詢次數：${attempt} / ${maxAttempts}</p>`
    : "";
  const errorText = status === "failed" && job.error_message
    ? `<p class="error-text">失敗原因：${escapeHtml(job.error_message)}</p>`
    : "";

  if (elements.resultSummary) {
    elements.resultSummary.innerHTML = `
      <strong>辨識工作狀態</strong>
      <p>狀態：${escapeHtml(labelMap[status] || status)}</p>
      <p>Job ID：${escapeHtml(job.id || "")}</p>
      <p>等待秒數：${elapsedSeconds ?? "--"}</p>
      ${attemptText}
      ${errorText}
    `;
  }

  applyRoleBasedVisibility();
}

async function refreshCurrentJob() {
  if (!state.jobId) {
    showToast("目前沒有可查詢的工作");
    return;
  }

  try {
    setLoading(elements.refreshJobBtn, "查詢中...");
    const response = await InferenceApi.getJob(state.jobId);
    const payload = response?.data || response || {};
    const job = payload.job;

    if (!job) throw new Error("後端沒有回傳 job");

    state.currentJobStatus = job.status;
    renderJobStatus(job);

    if (job.status === "done") {
      await fetchFoodResult();
    } else if (job.status === "failed") {
      showToast(job.error_message || "辨識失敗");
    } else if (job.status === "cancelled") {
      showToast("工作已取消");
    } else {
      showToast("工作仍在處理中");
    }
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.refreshJobBtn, "重新查詢工作");
  }
}

async function cancelCurrentJob() {
  if (!state.jobId) {
    showToast("目前沒有可取消的工作");
    return;
  }

  try {
    setLoading(elements.cancelJobBtn, "取消中...");
    const response = await InferenceApi.cancelJob(state.jobId);
    const payload = response?.data || response || {};
    const job = payload.job;

    state.currentJobStatus = job?.status || "cancelled";
    state.isPolling = false;
    state.pollingJobId = null;

    if (job) renderJobStatus(job);
    showToast("工作已取消");
    await loadMyJobs({ silent: true });
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.cancelJobBtn, "取消工作");
  }
}

async function fetchFoodResult() {
  if (!state.jobId) {
    showToast("請先完成辨識");
    return;
  }

  try {
    setLoading(elements.foodResultBtn, "讀取中...");
    const response = await InferenceApi.getFoodResult(state.jobId);
    const payload = response?.data || response || {};
    const foodResult = payload.food_result || payload;

    if (!foodResult || !foodResult.items) throw new Error("找不到 food_result");

    state.foodResult = foodResult;
    renderFoodResult(foodResult);
    saveToHistoryIfNeeded(foodResult);
    showToast("已讀取食物結果");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.foodResultBtn, "查看食物結果");
  }
}

async function createVisualization() {
  if (!state.jobId) {
    showToast("請先完成辨識");
    return;
  }

  try {
    setLoading(elements.visualizationBtn, "產生中...");
    const response = await InferenceApi.createVisualization(state.jobId);
    const payload = response?.data || response || {};
    const visualization = payload.visualization || payload;
    const path = visualization.visualization_path || visualization.path || "尚未取得路徑";
    setText(elements.visualizationPathText, path);
    showToast("Debug 視覺化已產生");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.visualizationBtn, "產生 Debug 圖");
  }
}

function renderFoodResult(foodResult) {
  const summary = foodResult.summary || {};
  const items = foodResult.items || [];
  const plate = summary.plate_input || {};
  const volumeStatus = summary.volume_estimation?.status || summary.parallel_analysis?.volume_status || "--";
  const nutrition = foodResult.nutrition || summary.nutrition || null;
  const nutritionStorage = foodResult.nutrition_storage || summary.nutrition_storage || null;

  if (elements.resultSummary) {
    elements.resultSummary.innerHTML = `
      <strong>辨識結果</strong>
      <p>共 ${summary.num_items ?? items.length} 項，已分類 ${summary.num_classified ?? 0} 項，Unknown ${summary.num_unknown ?? 0} 項，Uncertain ${summary.num_controversial ?? 0} 項</p>
      <p>餐盤：${escapeHtml(plate.size_option || "medium")} / ${formatNumber(plate.diameter_cm || 24)} cm ｜ 體積估算：${escapeHtml(volumeStatus)}</p>
      ${renderNutritionStorageStatus(nutritionStorage)}
      ${renderNutritionSummary(nutrition)}
    `;
  }

  if (elements.foodItems) {
    elements.foodItems.innerHTML = items.length ? items.map(renderFoodCard).join("") : '<div class="empty">目前沒有可顯示的食物項目</div>';
  }

  if (elements.jsonOutput) {
    elements.jsonOutput.textContent = JSON.stringify(foodResult, null, 2);
  }

  updateMetricsFromFoodResult(foodResult);
}

function renderNutritionStorageStatus(storage) {
  if (!storage) return "";
  if (storage.status === "succeeded") {
    return `<p>營養紀錄：已保存${storage.meal_id ? `（${escapeHtml(storage.meal_id)}）` : ""}</p>`;
  }
  if (storage.status === "failed") {
    const code = storage.error?.code || "nutrition_storage_failed";
    return `<p class="error-text">營養紀錄保存失敗：${escapeHtml(code)}</p>`;
  }
  if (storage.status === "skipped") {
    return `<p>營養紀錄：未保存（${escapeHtml(storage.reason || "skipped")}）</p>`;
  }
  return `<p>營養紀錄：${escapeHtml(storage.status || "--")}</p>`;
}

function renderNutritionSummary(nutrition) {
  if (!nutrition) {
    return `<div class="nutrition-summary status-pending"><strong>營養分析</strong><p>尚未取得營養分析資料。</p></div>`;
  }

  const status = nutrition.status || "unknown";
  if (status !== "succeeded") {
    const messageMap = {
      disabled: "營養估算未啟用。",
      unavailable: "營養估算設定尚未完成。",
      failed: "營養估算失敗，請稍後再試。",
      timeout: "營養估算逾時，請稍後再試。",
    };
    const errorCode = nutrition.error?.code ? `（${nutrition.error.code}）` : "";
    return `
      <div class="nutrition-summary status-${escapeAttribute(status)}">
        <strong>營養分析</strong>
        <p>${escapeHtml(messageMap[status] || "營養分析目前不可用。")}${escapeHtml(errorCode)}</p>
      </div>
    `;
  }

  const totals = nutrition.totals || {};
  const advice = nutrition.meal_advice || {};
  return `
    <div class="nutrition-summary status-succeeded">
      <strong>營養摘要</strong>
      <div class="food-detail-grid nutrition-grid">
        <span>重量 ${formatNumber(totals.estimated_weight_g)} g</span>
        <span>熱量 ${formatNumber(totals.calories_kcal)} kcal</span>
        <span>範圍 ${formatNumber(totals.calories_min_kcal)}-${formatNumber(totals.calories_max_kcal)} kcal</span>
        <span>蛋白質 ${formatNumber(totals.protein_g)} g</span>
        <span>脂肪 ${formatNumber(totals.fat_g)} g</span>
        <span>碳水 ${formatNumber(totals.carbohydrate_g)} g</span>
      </div>
      ${advice.meal_summary ? `<p>${escapeHtml(advice.meal_summary)}</p>` : ""}
      ${advice.nutritional_summary ? `<p>${escapeHtml(advice.nutritional_summary)}</p>` : ""}
      ${renderAdviceList("優點", advice.positive_aspects)}
      ${renderAdviceList("注意", advice.main_concerns)}
      ${renderAdviceList("建議", advice.recommendations)}
      ${advice.disclaimer ? `<p class="muted">${escapeHtml(advice.disclaimer)}</p>` : ""}
    </div>
  `;
}

function renderAdviceList(label, values) {
  if (!Array.isArray(values) || !values.length) return "";
  return `<p>${escapeHtml(label)}：${values.map(escapeHtml).join("、")}</p>`;
}

function renderFoodCard(item) {
  const status = item.decision_status || "unknown";
  const displayName = item.display_name || item.food_name || "Unknown";
  const confidence = formatNumber(item.confidence);
  const crop = item.crop || {};
  const segmentation = item.segmentation || {};
  const area = item.area || {};
  const depth = item.depth || {};
  const volume = item.volume || {};
  const nutrition = item.nutrition || {};
  const volumeStatus = volume.status || item.volume_status || "unavailable";
  const volumeError = volume.error?.code || item.volume_error_code || "";
  const hasNutrition = Object.keys(nutrition).length > 0;

  return `
    <article class="food-card">
      <div class="food-card-header">
        <h4>${escapeHtml(displayName)}</h4>
        <span class="badge ${escapeAttribute(status)}">${escapeHtml(status)}</span>
      </div>
      <p>confidence: ${confidence}</p>
      <p>CLIP: ${escapeHtml(item.clip_prediction || "--")}</p>
      <div class="food-detail-grid">
        <span>Crop ${formatNumber(crop.crop_area_percent)}%</span>
        <span>Mask ${formatNumber(segmentation.food_mask_percent)}%</span>
        <span>面積 ${formatNumber(area.estimated_area_cm2)} cm²</span>
        <span>高度 ${formatNumber(depth.height_mean_cm)} cm</span>
        <span>體積 ${formatNumber(volume.estimated_volume_cm3)} cm³</span>
        <span>信心 ${formatPercent(volume.confidence)}</span>
      </div>
      ${volumeStatus === "succeeded" ? "" : `<p>體積狀態：${escapeHtml(volumeStatus)}${volumeError ? ` / ${escapeHtml(volumeError)}` : ""}</p>`}
      ${hasNutrition ? `
        <div class="nutrition-item">
          <strong>${escapeHtml(nutrition.display_name_zh || displayName)}</strong>
          <div class="food-detail-grid nutrition-grid">
            <span>重量 ${formatNumber(nutrition.estimated_weight_g)} g</span>
            <span>熱量 ${formatNumber(nutrition.calories_kcal)} kcal</span>
            <span>範圍 ${formatNumber(nutrition.calories_min_kcal)}-${formatNumber(nutrition.calories_max_kcal)} kcal</span>
            <span>蛋白質 ${formatNumber(nutrition.protein_g)} g</span>
            <span>脂肪 ${formatNumber(nutrition.fat_g)} g</span>
            <span>碳水 ${formatNumber(nutrition.carbohydrate_g)} g</span>
          </div>
          <p>營養信心：${formatPercent(nutrition.nutrition_confidence)}</p>
          ${Array.isArray(nutrition.assumptions) && nutrition.assumptions.length ? `<p>假設：${nutrition.assumptions.map(escapeHtml).join("、")}</p>` : ""}
        </div>
      ` : ""}
    </article>
  `;
}

function getPlateInput() {
  const checked = document.querySelector('input[name="plateSizeOption"]:checked');
  const sizeOption = checked?.value || "medium";
  const presets = { small: 18, medium: 24, large: 28 };
  if (sizeOption !== "custom") {
    return {
      size_option: sizeOption,
      diameter_cm: presets[sizeOption] || 24,
      source: "user",
    };
  }
  const diameter = Number(elements.plateDiameterInput?.value);
  if (!Number.isFinite(diameter) || diameter < 10 || diameter > 50) {
    throw new Error("請輸入 10 到 50 cm 之間的餐盤直徑");
  }
  return {
    size_option: "custom",
    diameter_cm: diameter,
    source: "user",
  };
}

function syncPlateCustomField() {
  const checked = document.querySelector('input[name="plateSizeOption"]:checked');
  const isCustom = checked?.value === "custom";
  elements.plateCustomField?.classList.toggle("hidden", !isCustom);
}

function renderEmptyResult(message) {
  if (elements.resultSummary) elements.resultSummary.innerHTML = `<p>${escapeHtml(message)}</p>`;
  if (elements.foodItems) elements.foodItems.innerHTML = "";
  if (elements.jsonOutput) elements.jsonOutput.textContent = "";
}

function renderApiStatus() {
  if (!elements.apiStatus) return;

  elements.apiStatus.textContent = state.apiStatusMessage;
  elements.apiStatus.classList.remove(
    "status-unchecked",
    "status-checking",
    "status-ok",
    "status-error",
    "status-pending"
  );

  const semanticClass = `status-${state.apiStatus}`;
  const statusClass = {
    unchecked: "status-pending",
    checking: "status-pending",
    ok: "status-ok",
    error: "status-error",
  }[state.apiStatus] || "status-pending";

  elements.apiStatus.classList.add(semanticClass);
  elements.apiStatus.classList.add(statusClass);
}

function toggleJson() {
  if (!elements.jsonOutput || !elements.toggleJsonBtn) return;

  const hidden = elements.jsonOutput.classList.toggle("hidden");
  elements.toggleJsonBtn.textContent = hidden ? "顯示 JSON" : "隱藏 JSON";
}

async function checkApi() {
  try {
    setLoading(elements.checkApiBtn, "檢查中...");

    state.apiStatus = "checking";
    state.apiStatusMessage = "檢查中...";
    renderApiStatus();

    await ApiClient.get("/health", {
      skipAuthRefresh: true,
    });

    state.apiStatus = "ok";
    state.apiStatusMessage = "API 已連線";
    renderApiStatus();

    showToast("API 連線成功");
  } catch (error) {
    state.apiStatus = "error";
    state.apiStatusMessage = "API 連線失敗";
    renderApiStatus();

    showError(error);
  } finally {
    resetButton(elements.checkApiBtn, "檢查 API");
  }
}

function saveSettings() {
  const apiBase = elements.apiBaseInput?.value.trim() || "http://127.0.0.1:8000";
  const autoSave = elements.autoSaveInput?.value !== "false";
  state.apiBase = apiBase;
  state.autoSave = autoSave;
  ApiClient.setBaseUrl(apiBase);
  StorageService.set("autoSave", String(autoSave));
  showToast("設定已儲存");
}

async function loadReviewSamples() {
  if (!AuthService.canUseReview()) {
    showToast("Review 功能需要 developer 或 admin 權限");
    return;
  }

  try {
    setLoading(elements.reviewRefreshBtn, "讀取中...");
    const response = await ReviewApi.listSamples({
      status: elements.reviewStatusFilter?.value || null,
      decisionStatus: elements.reviewDecisionFilter?.value || null,
      limit: 100,
    });
    const payload = response?.data || response || {};
    state.reviewSamples = payload.samples || [];
    renderReviewSamples(state.reviewSamples);
    showToast("Review samples 已載入");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.reviewRefreshBtn, "重新載入樣本");
  }
}

function renderReviewSamples(samples) {
  if (!elements.reviewSamplesList) return;

  if (!samples.length) {
    elements.reviewSamplesList.className = "recent-list empty";
    elements.reviewSamplesList.textContent = "目前沒有 review samples";
    return;
  }

  elements.reviewSamplesList.className = "recent-list";
  elements.reviewSamplesList.innerHTML = samples.map((sample) => {
    const sampleId = sample.sample_id || sample.id || "";
    const name = sample.clip_prediction || sample.food_name || "unknown";
    return `
      <article class="food-card">
        <div class="food-card-header">
          <h4>${escapeHtml(name)}</h4>
          <span class="badge ${escapeAttribute(sample.decision_status || "unknown")}">${escapeHtml(sample.review_status || "pending")}</span>
        </div>
        <p>sample_id: ${escapeHtml(sampleId)}</p>
        <p>manual_label: ${escapeHtml(sample.manual_label || "未標註")}</p>
        <div class="button-row">
          <button class="ghost-btn" data-review-label="${escapeAttribute(sampleId)}">標註</button>
          <button class="ghost-btn danger" data-review-ignore="${escapeAttribute(sampleId)}">忽略</button>
        </div>
      </article>
    `;
  }).join("");

  elements.reviewSamplesList.querySelectorAll("[data-review-label]").forEach((button) => {
    button.addEventListener("click", () => promptReviewLabel(button.dataset.reviewLabel));
  });
  elements.reviewSamplesList.querySelectorAll("[data-review-ignore]").forEach((button) => {
    button.addEventListener("click", () => ignoreReviewSample(button.dataset.reviewIgnore));
  });
}

async function promptReviewLabel(sampleId) {
  const label = window.prompt("請輸入人工標籤，例如 rice / braised_pork_rice");
  if (!label) return;

  try {
    await ReviewApi.updateLabel(sampleId, {
      manualLabel: label,
      reviewStatus: "labeled",
      note: "Labeled from frontend review UI",
    });
    showToast("標籤已更新");
    await loadReviewSamples();
  } catch (error) {
    showError(error);
  }
}

async function ignoreReviewSample(sampleId) {
  if (!window.confirm("確定要將這筆樣本標記為 ignored 嗎？")) return;

  try {
    await ReviewApi.updateLabel(sampleId, {
      manualLabel: "ignored",
      reviewStatus: "ignored",
      note: "Ignored from frontend review UI",
    });
    showToast("樣本已忽略");
    await loadReviewSamples();
  } catch (error) {
    showError(error);
  }
}

async function loadMyFoodResults() {
  if (!AuthService.isLoggedIn()) {
    showToast("請先登入後再載入紀錄");
    activateSection("auth");
    return;
  }

  try {
    setLoading(elements.loadHistoryBtn, "載入中...");
    const response = await MealApi.listMeals({
      dateFrom: elements.mealDateFromInput?.value || null,
      dateTo: elements.mealDateToInput?.value || null,
      mealType: elements.mealTypeFilter?.value || null,
      page: state.mealPage,
      pageSize: 20,
      sortOrder: "desc",
    });
    const payload = response?.data || response || {};
    state.meals = payload.items || [];
    renderMealHistory(payload);
    showToast("已載入營養紀錄");
    await loadMealTrend({ silent: true });
    await loadTodayMealSummary({ silent: true });
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loadHistoryBtn, "載入營養紀錄");
  }
}

function renderMealHistory(payload) {
  if (!elements.historyList) return;

  const meals = payload?.items || [];
  if (!meals.length) {
    elements.historyList.className = "recent-list empty";
    elements.historyList.textContent = "尚無營養紀錄";
    return;
  }

  elements.historyList.className = "recent-list";
  const pagination = payload.pagination || {};
  const rows = meals.map((meal) => {
    const names = (meal.food_names || []).join("、") || "未命名餐點";
    return `
      <article class="food-card meal-row">
        <div class="food-card-header">
          <h4>${escapeHtml(meal.meal_date)} ${escapeHtml(meal.meal_label)}</h4>
          <span class="badge classified">${escapeHtml(meal.meal_type_display || "未分類")}</span>
        </div>
        <p>${escapeHtml(names)} ｜ ${meal.food_count || 0} 項</p>
        <p>熱量 ${formatNumber(meal.total_calories_kcal)} kcal（${formatNumber(meal.calories_min_kcal)}-${formatNumber(meal.calories_max_kcal)}）</p>
        <p>重量 ${formatNumber(meal.total_weight_g)}g</p>
        <p>蛋白質 ${formatNumber(meal.total_protein_g)}g、脂肪 ${formatNumber(meal.total_fat_g)}g、碳水 ${formatNumber(meal.total_carbohydrate_g)}g</p>
        <p>均衡程度：${escapeHtml(meal.balance_level_display || "--")}</p>
        <div class="button-row">
          <button type="button" class="ghost-btn" data-view-meal="${escapeAttribute(meal.meal_id)}">查看詳情</button>
          <button type="button" class="ghost-btn" data-edit-meal-type="${escapeAttribute(meal.meal_id)}" data-current-meal-type="${escapeAttribute(meal.meal_type || "")}">修改餐別</button>
          <button type="button" class="ghost-btn danger" data-delete-meal="${escapeAttribute(meal.meal_id)}">刪除</button>
        </div>
      </article>
    `;
  }).join("");

  elements.historyList.innerHTML = `
    <div class="meal-table-summary">第 ${pagination.page || 1} 頁，共 ${pagination.total_items || meals.length} 筆</div>
    ${rows}
  `;
}

async function loadMealDashboard({ silent = false } = {}) {
  await Promise.all([
    loadTodayMealSummary({ silent: true }),
    loadMealTrend({ silent: true }),
    loadMyFoodResults(),
  ]);
  if (!silent) showToast("飲食紀錄已更新");
}

async function loadTodayMealSummary({ silent = false } = {}) {
  if (!AuthService.isLoggedIn()) return;
  try {
    const response = await MealApi.todaySummary();
    const payload = response?.data || response || {};
    state.todayMealSummary = payload;
    if (elements.mealTodayCount) elements.mealTodayCount.textContent = payload.meal_count ?? 0;
    if (elements.mealTodayCalories) elements.mealTodayCalories.textContent = formatNumber(payload.total_calories_kcal);
    if (elements.mealTodayProtein) elements.mealTodayProtein.textContent = formatNumber(payload.total_protein_g);
    if (elements.mealTodayFat) elements.mealTodayFat.textContent = formatNumber(payload.total_fat_g);
    if (elements.mealTodayCarbs) elements.mealTodayCarbs.textContent = formatNumber(payload.total_carbohydrate_g);
  } catch (error) {
    if (!silent) showError(error);
  }
}

async function loadMealTrend({ silent = false } = {}) {
  if (!AuthService.isLoggedIn()) return;
  try {
    setLoading(elements.loadMealTrendBtn, "更新中...");
    const response = await MealApi.calorieTrend({
      dateFrom: elements.mealDateFromInput?.value || null,
      dateTo: elements.mealDateToInput?.value || null,
      groupBy: elements.mealTrendGroup?.value || "meal",
    });
    const payload = response?.data || response || {};
    state.mealTrend = payload;
    renderMealTrend(payload);
  } catch (error) {
    if (!silent) showError(error);
    if (elements.mealTrendChart) {
      elements.mealTrendChart.className = "trend-chart empty";
      elements.mealTrendChart.textContent = "趨勢資料載入失敗";
    }
  } finally {
    resetButton(elements.loadMealTrendBtn, "更新趨勢");
  }
}

function renderMealTrend(trend) {
  if (!elements.mealTrendChart) return;
  const points = trend?.points || [];
  if (!points.length) {
    elements.mealTrendChart.className = "trend-chart empty";
    elements.mealTrendChart.textContent = "尚無營養紀錄";
    return;
  }
  const values = points.map((point) => point.calories_kcal ?? point.total_calories_kcal ?? 0);
  const max = Math.max(...values, 1);
  elements.mealTrendChart.className = "trend-chart";
  elements.mealTrendChart.innerHTML = points.map((point, index) => {
    const kcal = values[index];
    const height = Math.max(8, Math.round((kcal / max) * 120));
    return `
      <div class="trend-bar" title="${escapeAttribute(point.label || "")}: ${formatNumber(kcal)} kcal">
        <div class="trend-bar-fill" style="height:${height}px"></div>
        <span>${escapeHtml(point.label || "")}</span>
        <strong>${formatNumber(kcal)}</strong>
      </div>
    `;
  }).join("");
}

async function openMealDetail(mealId) {
  try {
    const response = await MealApi.getMeal(mealId);
    const meal = response?.data || response || {};
    window.alert(formatMealDetailText(meal));
  } catch (error) {
    showError(error);
  }
}

function formatMealDetailText(meal) {
  const totals = meal.totals || {};
  const advice = meal.meal_advice || {};
  const itemLines = (meal.items || []).map((item) => {
    return `- ${item.display_name || item.food_name}: ${formatNumber(item.calories_kcal)} kcal, ${formatNumber(item.estimated_weight_g)}g`;
  }).join("\n");
  return [
    `${meal.meal_date} ${meal.meal_label} ${meal.meal_type_display || ""}`,
    `重量：${formatNumber(totals.estimated_weight_g)} g`,
    `熱量：${formatNumber(totals.calories_kcal)} kcal`,
    `蛋白質/脂肪/碳水：${formatNumber(totals.protein_g)}g / ${formatNumber(totals.fat_g)}g / ${formatNumber(totals.carbohydrate_g)}g`,
    "",
    itemLines || "沒有食物項目",
    "",
    advice.meal_summary || "",
    advice.nutritional_summary || "",
    `優點：${(advice.positive_aspects || []).join("、") || "--"}`,
    `主要問題：${(advice.main_concerns || []).join("、") || "--"}`,
    `建議：${(advice.recommendations || []).join("、") || "--"}`,
    advice.disclaimer || "",
  ].join("\n");
}

async function editMealType(mealId, currentMealType) {
  const nextType = window.prompt("請輸入餐別：breakfast / lunch / dinner / snack / other，留空代表未分類", currentMealType || "");
  if (nextType === null) return;
  const normalized = nextType.trim() || null;
  try {
    await MealApi.updateMeal(mealId, { meal_type: normalized });
    showToast("餐別已更新");
    await loadMyFoodResults();
    await loadTodayMealSummary({ silent: true });
  } catch (error) {
    showError(error);
  }
}

async function deleteMeal(mealId) {
  if (!window.confirm("確定刪除這筆營養紀錄嗎？圖片、任務與原始辨識結果不會被刪除。")) return;
  try {
    await MealApi.deleteMeal(mealId);
    showToast("紀錄已刪除");
    await loadMealDashboard({ silent: true });
  } catch (error) {
    showError(error);
  }
}

async function loadMyJobs({ silent = false } = {}) {
  if (!AuthService.isLoggedIn()) {
    showToast("請先登入後再載入任務");
    activateSection("auth");
    return;
  }

  try {
    setLoading(elements.loadJobsBtn, "載入中...");
    const response = await InferenceApi.listMyJobs({
      status: elements.jobStatusFilter?.value || null,
      limit: 50,
    });
    const payload = response?.data || response || {};
    state.myJobs = payload.jobs || [];
    renderJobCenter(state.myJobs);
    if (!silent) showToast("已載入辨識任務");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loadJobsBtn, "重新整理任務");
  }
}

function renderJobCenter(jobs) {
  if (!elements.jobCenterList) return;

  if (!jobs.length) {
    elements.jobCenterList.className = "recent-list empty";
    elements.jobCenterList.textContent = "目前沒有辨識任務";
    return;
  }

  const labelMap = {
    queued: "等待中",
    processing: "辨識中",
    done: "辨識完成",
    failed: "辨識失敗",
    cancelled: "已取消",
  };

  elements.jobCenterList.className = "recent-list";
  elements.jobCenterList.innerHTML = jobs.map((job) => {
    const canCancel = job.status === "queued";
    return `
      <article class="food-card job-card">
        <div class="food-card-header">
          <h4>${escapeHtml(labelMap[job.status] || job.status || "unknown")}</h4>
          <span class="badge ${escapeAttribute(job.status || "unknown")}">${escapeHtml(job.status || "unknown")}</span>
        </div>
        <p>job_id: ${escapeHtml(job.id || "--")}</p>
        <p>image_id: ${escapeHtml(job.image_id || "--")}</p>
        <p>created_at: ${escapeHtml(job.created_at || "--")}</p>
        <p>started_at: ${escapeHtml(job.started_at || "--")}</p>
        <p>finished_at: ${escapeHtml(job.finished_at || "--")}</p>
        <p>queue_backend: ${escapeHtml(job.queue_backend || "--")}</p>
        <p>duration_ms: ${escapeHtml(job.inference_duration_ms ?? "--")}</p>
        ${job.error_message ? `<p class="error-text">error: ${escapeHtml(job.error_message)}</p>` : ""}
        <div class="button-row">
          <button type="button" class="ghost-btn" data-view-job="${escapeAttribute(job.id || "")}">查看結果</button>
          <button type="button" class="ghost-btn danger ${canCancel ? "" : "hidden"}" data-cancel-job="${escapeAttribute(job.id || "")}">取消</button>
          <button type="button" class="ghost-btn ${(job.status === "failed" || job.status === "cancelled") ? "" : "hidden"}" data-retry-job="${escapeAttribute(job.id || "")}">Retry</button>
        </div>
      </article>
    `;
  }).join("");
}

async function openJobResult(jobId) {
  try {
    const response = await InferenceApi.getJob(jobId);
    const payload = response?.data || response || {};
    const job = payload.job;

    if (!job) throw new Error("後端沒有回傳 job");

    state.jobId = job.id;
    state.imageId = job.image_id || state.imageId;
    state.currentJobStatus = job.status;
    setText(elements.jobIdText, job.id);
    renderJobStatus(job);
    activateSection("recognition");

    if (job.status === "done") {
      await fetchFoodResult();
    } else if (job.status === "failed") {
      showToast(job.error_message || "辨識失敗");
    } else if (job.status === "cancelled") {
      showToast("工作已取消");
    } else {
      showToast("工作仍在處理中");
    }
  } catch (error) {
    showError(error);
  }
}

async function cancelJobFromList(jobId) {
  try {
    await InferenceApi.cancelJob(jobId);
    showToast("工作已取消");
    await loadMyJobs({ silent: true });
  } catch (error) {
    showError(error);
  }
}

async function retryJobFromList(jobId) {
  try {
    const response = await InferenceApi.retryJob(jobId);
    const payload = response?.data || response || {};
    const newJob = payload.new_job;

    showToast("已建立重試任務");
    if (newJob?.id) {
      state.jobId = newJob.id;
      state.imageId = newJob.image_id || state.imageId;
      state.currentJobStatus = newJob.status;
      setText(elements.jobIdText, newJob.id);
      activateSection("recognition");
      await pollInferenceJob(newJob.id);
    }
    await loadMyJobs({ silent: true });
  } catch (error) {
    showError(error);
  }
}

function saveToHistoryIfNeeded(foodResult) {
  if (!state.autoSave || !foodResult) return;

  const history = getHistory();
  if (history.some((entry) => entry.job_id === foodResult.job_id)) return;

  history.unshift({
    job_id: foodResult.job_id || state.jobId,
    image_id: foodResult.image_id || state.imageId,
    created_at: foodResult.created_at || new Date().toISOString(),
    summary: foodResult.summary,
    items: foodResult.items,
  });

  StorageService.setJson("foodHistory", history.slice(0, 30));
  renderHistory();
  updateMetricsFromHistory();
}

function renderHistory() {
  const history = getHistory();

  if (!history.length) {
    renderEmptyHistory();
    return;
  }

  const html = history.map((entry) => {
    const names = (entry.items || [])
      .slice(0, 3)
      .map((item) => item.display_name || item.food_name || "Unknown")
      .join("、");

    return `
      <article class="food-card">
        <div class="food-card-header">
          <h4>${escapeHtml(names || "Meal result")}</h4>
          <span class="badge classified">${entry.summary?.num_items || 0} items</span>
        </div>
        <p>job_id: ${escapeHtml(entry.job_id || "--")}</p>
        <p>${escapeHtml(entry.created_at || "")}</p>
      </article>
    `;
  }).join("");

  if (elements.historyList) {
    elements.historyList.className = "recent-list";
    elements.historyList.innerHTML = html;
  }
  if (elements.recentList) {
    elements.recentList.className = "recent-list";
    elements.recentList.innerHTML = html;
  }
}

function renderEmptyHistory() {
  if (elements.historyList) {
    elements.historyList.className = "recent-list empty";
    elements.historyList.textContent = "目前沒有飲食紀錄";
  }
  if (elements.recentList) {
    elements.recentList.className = "recent-list empty";
    elements.recentList.textContent = "目前沒有紀錄，請先完成一次食物辨識";
  }
}

function getHistory() {
  return StorageService.getJson("foodHistory", []);
}

function clearHistory() {
  StorageService.remove("foodHistory");
  renderHistory();
  updateMetricsFromHistory();
  showToast("飲食紀錄已清除");
}

function updateMetricsFromFoodResult(foodResult) {
  const summary = foodResult.summary || {};
  if (elements.todayCount) elements.todayCount.textContent = "1";
  if (elements.classifiedCount) elements.classifiedCount.textContent = summary.num_classified ?? 0;
  if (elements.uncertainCount) {
    elements.uncertainCount.textContent = (summary.num_unknown ?? 0) + (summary.num_controversial ?? 0);
  }
}

function updateMetricsFromHistory() {
  const history = getHistory();
  const today = new Date().toISOString().slice(0, 10);
  const todayEntries = history.filter((entry) => String(entry.created_at || "").startsWith(today));
  const classified = todayEntries.reduce((sum, entry) => sum + (entry.summary?.num_classified || 0), 0);
  const uncertain = todayEntries.reduce((sum, entry) => sum + (entry.summary?.num_unknown || 0) + (entry.summary?.num_controversial || 0), 0);

  if (elements.todayCount) elements.todayCount.textContent = todayEntries.length;
  if (elements.classifiedCount) elements.classifiedCount.textContent = classified;
  if (elements.uncertainCount) elements.uncertainCount.textContent = uncertain;
}

function clearCurrentView() {
  state.selectedFile = null;
  state.imageId = null;
  state.jobId = null;
  state.currentJobStatus = null;
  state.foodResult = null;

  if (elements.imageInput) elements.imageInput.value = "";
  if (elements.previewImage) {
    elements.previewImage.src = "";
    elements.previewImage.classList.add("hidden");
  }
  elements.previewArea?.classList.remove("hidden");
  setText(elements.imageIdText, "尚未上傳");
  setText(elements.jobIdText, "尚未建立");
  setText(elements.visualizationPathText, "尚未產生");
  renderEmptyResult("畫面已重設");
  applyRoleBasedVisibility();
  showToast("畫面已重設");
}

function setButtonEnabled(button, enabled) {
  if (!button) return;
  button.disabled = !enabled;
  button.classList.toggle("disabled", !enabled);
}

function setLoading(button, text) {
  if (!button) return;
  button.dataset.originalText = button.textContent;
  button.textContent = text;
  button.disabled = true;
  button.classList.add("disabled");
}

function resetButton(button, fallbackText) {
  if (!button) return;
  button.textContent = button.dataset.originalText || fallbackText;
  button.disabled = false;
  button.classList.remove("disabled");
  applyRoleBasedVisibility();
}

function setText(node, text) {
  if (node) node.textContent = text;
}

function showToast(message) {
  if (!elements.toast) return;

  elements.toast.textContent = message;
  elements.toast.classList.remove("hidden");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => elements.toast.classList.add("hidden"), 2800);
}

function showError(error) {
  console.error(error);

  const errorType =
    error?.detail?.error_type ||
    error?.data?.detail?.error_type;

  if (error?.status === 429 || errorType === "TooManyActiveJobs" || errorType === "TooManyRequests") {
    showToast("目前辨識工作太多，請稍後再試。");
    return;
  }

  if (error?.status === 503 || errorType === "QueueUnavailable") {
    showToast("任務佇列暫時無法使用，請稍後再試。");
    return;
  }

  const message =
    error?.detail?.message ||
    error?.data?.detail?.message ||
    error?.data?.detail ||
    error?.data?.message ||
    error?.message ||
    "發生錯誤";

  showToast(typeof message === "string" ? message : "發生錯誤");
}

function sanitizeDebugResponse(response) {
  const clone = JSON.parse(JSON.stringify(response || {}));
  if (clone?.data?.access_token) clone.data.access_token = "[redacted]";
  if (clone?.data?.refresh_token) clone.data.refresh_token = "[redacted]";
  if (clone?.access_token) clone.access_token = "[redacted]";
  if (clone?.refresh_token) clone.refresh_token = "[redacted]";
  return clone;
}

function formatNumber(value) {
  if (typeof value !== "number") return "--";
  return Number(value).toFixed(3);
}

function formatPercent(value) {
  if (typeof value !== "number") return "--";
  return `${Math.round(value * 100)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttribute(value) {
  return escapeHtml(value).replaceAll("`", "&#096;");
}
