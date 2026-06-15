const $ = (id) => document.getElementById(id);

let adminInitialized = false;
let elements = {};

document.addEventListener("DOMContentLoaded", initAdminConsole);

function initAdminConsole() {
  if (adminInitialized) return;
  adminInitialized = true;

  cacheElements();
  bindAdminActions();
  renderConsoleFromLocalUser();
}

function cacheElements() {
  elements = {
    currentUserText: $("currentUserText"),
    accessDenied: $("accessDenied"),
    developerTools: $("developerTools"),
    userManagement: $("userManagement"),
    auditLogs: $("auditLogs"),
    sessionManagement: $("sessionManagement"),
    workerStatus: $("workerStatus"),
    systemMaintenance: $("systemMaintenance"),
    usersTable: $("usersTable"),
    auditTable: $("auditTable"),
    sessionsTable: $("sessionsTable"),
    workerStatusTable: $("workerStatusTable"),
    tempCleanupResult: $("tempCleanupResult"),
    refreshBtn: $("refreshBtn"),
    adminLogoutBtn: $("adminLogoutBtn"),
    loadUsersBtn: $("loadUsersBtn"),
    loadAuditBtn: $("loadAuditBtn"),
    logoutAllBtn: $("logoutAllBtn"),
    loadWorkerStatusBtn: $("loadWorkerStatusBtn"),
    runTempCleanupBtn: $("runTempCleanupBtn"),
    userRoleFilter: $("userRoleFilter"),
    userActiveFilter: $("userActiveFilter"),
    auditActionFilter: $("auditActionFilter"),
    auditTargetTypeFilter: $("auditTargetTypeFilter"),
    tempCleanupMaxAgeHours: $("tempCleanupMaxAgeHours"),
    tempCleanupDryRun: $("tempCleanupDryRun"),
    toast: $("toast"),
  };
}

function bindAdminActions() {
  bindClick(elements.refreshBtn, refreshConsoleUser);
  bindClick(elements.adminLogoutBtn, logoutCurrentSession);
  bindClick(elements.loadUsersBtn, loadUsers);
  bindClick(elements.loadAuditBtn, loadAuditLogs);
  bindClick(elements.logoutAllBtn, logoutAllSessions);
  bindClick(elements.loadWorkerStatusBtn, loadWorkerStatus);
  bindClick(elements.runTempCleanupBtn, runTempCleanup);
  elements.userRoleFilter?.addEventListener("change", loadUsers);
  elements.userActiveFilter?.addEventListener("change", loadUsers);
  elements.auditActionFilter?.addEventListener("change", loadAuditLogs);
  elements.auditTargetTypeFilter?.addEventListener("change", loadAuditLogs);
}

function bindClick(button, handler) {
  button?.addEventListener("click", (event) => {
    event.preventDefault();
    handler();
  });
}

function renderConsoleFromLocalUser() {
  const user = AuthService.getUser();
  const loggedIn = AuthService.isLoggedIn() && Boolean(user);

  if (!loggedIn) {
    renderAccessDenied("Not authenticated");
    return;
  }

  renderConsoleForUser(user);
}

function renderConsoleForUser(user) {
  const role = user?.role || "user";
  const isAdmin = role === "admin";
  const isDeveloper = role === "developer";

  if (elements.currentUserText) {
    elements.currentUserText.textContent = `${user.email || "--"} / ${role}`;
  }

  toggle(elements.accessDenied, !isAdmin && !isDeveloper);
  toggle(elements.developerTools, isDeveloper && !isAdmin);
  toggle(elements.userManagement, isAdmin);
  toggle(elements.auditLogs, isAdmin);
  toggle(elements.workerStatus, isAdmin);
  toggle(elements.systemMaintenance, isAdmin);
  toggle(elements.sessionManagement, isAdmin || isDeveloper);

  if (!isAdmin && !isDeveloper && elements.currentUserText) {
    elements.currentUserText.textContent = `${user.email || "--"} / ${role} - access denied`;
  }
}

function renderAccessDenied(message) {
  if (elements.currentUserText) elements.currentUserText.textContent = message;
  toggle(elements.accessDenied, true);
  toggle(elements.developerTools, false);
  toggle(elements.userManagement, false);
  toggle(elements.auditLogs, false);
  toggle(elements.workerStatus, false);
  toggle(elements.systemMaintenance, false);
  toggle(elements.sessionManagement, false);
}

async function refreshConsoleUser() {
  try {
    setLoading(elements.refreshBtn, "Checking...");
    const me = await AuthApi.getMe({ skipAuthRefresh: true });
    const user = me?.data?.user || me?.user;

    if (!user) throw new Error("Unable to load current user.");

    AuthService.setUser(user);
    renderConsoleForUser(user);
    showToast("Account refreshed.");
  } catch (error) {
    AuthService.logoutLocal();
    renderAccessDenied("Not authenticated");
    showError(error);
  } finally {
    resetButton(elements.refreshBtn, "Refresh");
  }
}

async function loadUsers() {
  if (!AuthService.canUseAdmin()) {
    showToast("Admin role required.");
    return;
  }

  try {
    setLoading(elements.loadUsersBtn, "Loading...");
    const activeFilter = elements.userActiveFilter?.value || "";
    const response = await AdminApi.listUsers({
      role: elements.userRoleFilter?.value || null,
      isActive: activeFilter === "" ? null : activeFilter === "true",
      limit: 100,
    });
    const users = response?.data?.users || [];

    if (!users.length) {
      elements.usersTable.className = "recent-list empty";
      elements.usersTable.textContent = "No users found.";
      return;
    }

    elements.usersTable.className = "recent-list";
    elements.usersTable.innerHTML = `
      <div class="admin-table">
        <table>
          <thead>
            <tr>
              <th>Email</th>
              <th>Username</th>
              <th>Full Name</th>
              <th>Role</th>
              <th>Active</th>
              <th>Created</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${users.map(renderUserRow).join("")}</tbody>
        </table>
      </div>
    `;
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loadUsersBtn, "Load Users");
  }
}

function renderUserRow(user) {
  return `
    <tr>
      <td>${escapeHtml(user.email)}</td>
      <td>${escapeHtml(user.username || "--")}</td>
      <td>${escapeHtml(user.full_name || "--")}</td>
      <td>${escapeHtml(user.role)}</td>
      <td>${user.is_active ? "active" : "disabled"}</td>
      <td>${escapeHtml(user.created_at || "--")}</td>
      <td>
        <div class="button-row">
          <select id="role-${escapeAttribute(user.id)}">
            ${["user", "developer", "admin"].map((role) => `
              <option value="${role}" ${role === user.role ? "selected" : ""}>${role}</option>
            `).join("")}
          </select>
          <input id="reason-${escapeAttribute(user.id)}" type="text" placeholder="Reason" />
          <button class="primary-btn" onclick="updateRole('${escapeAttribute(user.id)}')">Update</button>
          <button class="ghost-btn danger" onclick="toggleActive('${escapeAttribute(user.id)}', ${user.is_active ? "false" : "true"})">
            ${user.is_active ? "Disable" : "Enable"}
          </button>
        </div>
      </td>
    </tr>
  `;
}

async function updateRole(userId) {
  try {
    const role = $(`role-${userId}`)?.value;
    const reason = $(`reason-${userId}`)?.value || "Updated from admin console";
    const response = await AdminApi.updateUserRole(userId, { role, reason });
    const requiresRelogin = response?.data?.requires_relogin;
    showToast(requiresRelogin ? "Role updated. The user must login again." : "Role unchanged.");
    await loadUsers();
  } catch (error) {
    showError(error);
  }
}

async function toggleActive(userId, isActive) {
  try {
    await AdminApi.updateUserActiveStatus(userId, {
      isActive,
      reason: "Updated from admin console",
    });
    showToast("Active status updated.");
    await loadUsers();
  } catch (error) {
    showError(error);
  }
}

async function loadAuditLogs() {
  if (!AuthService.canUseAdmin()) {
    showToast("Admin role required.");
    return;
  }

  try {
    setLoading(elements.loadAuditBtn, "Loading...");
    const response = await AdminApi.listAuditLogs({
      action: elements.auditActionFilter?.value.trim() || null,
      targetType: elements.auditTargetTypeFilter?.value.trim() || null,
      limit: 50,
    });
    const logs = response?.data?.logs || [];

    if (!logs.length) {
      elements.auditTable.className = "recent-list empty";
      elements.auditTable.textContent = "No audit logs found.";
      return;
    }

    elements.auditTable.className = "recent-list";
    elements.auditTable.innerHTML = `
      <div class="admin-table">
        <table>
          <thead>
            <tr>
              <th>Action</th>
              <th>Actor</th>
              <th>Role</th>
              <th>Target</th>
              <th>Metadata</th>
              <th>Created</th>
            </tr>
          </thead>
          <tbody>
            ${logs.map((log) => `
              <tr>
                <td>${escapeHtml(log.action)}</td>
                <td>${escapeHtml(log.actor_email || "--")}</td>
                <td>${escapeHtml(log.actor_role || "--")}</td>
                <td>${escapeHtml(log.target_type || "--")} / ${escapeHtml(log.target_id || "--")}</td>
                <td>${escapeHtml(JSON.stringify(log.metadata || {}))}</td>
                <td>${escapeHtml(log.created_at || "")}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loadAuditBtn, "Load Audit Logs");
  }
}

async function loadWorkerStatus() {
  if (!AuthService.canUseAdmin()) {
    showToast("Admin role required.");
    return;
  }

  try {
    setLoading(elements.loadWorkerStatusBtn, "Loading...");
    const response = await AdminApi.getWorkerStatus();
    const queue = response?.data?.queue || {};

    elements.workerStatusTable.className = "recent-list";
    elements.workerStatusTable.innerHTML = `
      <article class="food-card">
        <p>Queue Backend: ${escapeHtml(queue.backend || "--")}</p>
        <p>Redis Connected: ${queue.redis_connected ? "true" : "false"}</p>
        <p>Queue Name: ${escapeHtml(queue.queue_name || "--")}</p>
        <p>Queued Jobs: ${escapeHtml(queue.queued_jobs ?? 0)}</p>
        <p>Failed Jobs: ${escapeHtml(queue.failed_jobs ?? 0)}</p>
        ${queue.error ? `<p class="error-text">${escapeHtml(queue.error)}</p>` : ""}
      </article>
    `;
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.loadWorkerStatusBtn, "Load Worker Status");
  }
}

async function runTempCleanup() {
  if (!AuthService.canUseAdmin()) {
    showToast("Admin role required.");
    return;
  }

  const maxAgeHours = Math.max(0, Number(elements.tempCleanupMaxAgeHours?.value || 24));
  const dryRun = Boolean(elements.tempCleanupDryRun?.checked);

  try {
    setLoading(elements.runTempCleanupBtn, "Running...");
    const response = await AdminApi.cleanupTemp({ maxAgeHours, dryRun });
    renderTempCleanupResult(response?.data || {});
    showToast(dryRun ? "Temp cleanup dry run completed." : "Temp cleanup completed.");
  } catch (error) {
    showError(error);
  } finally {
    resetButton(elements.runTempCleanupBtn, "Run Temp Cleanup");
  }
}

function renderTempCleanupResult(result) {
  const groups = [
    ["Candidates", result.candidates || []],
    ["Deleted Dirs", result.deleted_dirs || []],
    ["Skipped", result.skipped || []],
    ["Errors", result.errors || []],
  ];

  elements.tempCleanupResult.className = "recent-list";
  elements.tempCleanupResult.innerHTML = `
    <article class="food-card">
      <div class="food-card-header">
        <h4>${result.dry_run ? "Dry Run" : "Cleanup"}</h4>
        <span class="badge ${result.errors?.length ? "controversial" : "classified"}">
          ${result.errors?.length ? "errors" : "ok"}
        </span>
      </div>
      <p>Max Age Hours: ${escapeHtml(result.max_age_hours ?? "--")}</p>
    </article>
    ${groups.map(([title, items]) => renderCleanupGroup(title, items)).join("")}
  `;
}

function renderCleanupGroup(title, items) {
  const rows = items.length
    ? items.map((item) => `<li><code>${escapeHtml(formatCleanupItem(item))}</code></li>`).join("")
    : `<li class="empty">None</li>`;

  return `
    <article class="food-card">
      <h4>${escapeHtml(title)}</h4>
      <ul class="cleanup-list">${rows}</ul>
    </article>
  `;
}

function formatCleanupItem(item) {
  if (typeof item === "string") return item;
  return JSON.stringify(item);
}

async function loadSessions() {
  try {
    const response = await AuthApi.listSessions();
    const sessions = response?.data?.sessions || [];

    if (!sessions.length) {
      elements.sessionsTable.className = "recent-list empty";
      elements.sessionsTable.textContent = "No sessions found.";
      return;
    }

    elements.sessionsTable.className = "recent-list";
    elements.sessionsTable.innerHTML = sessions.map((session) => `
      <article class="food-card">
        <div class="food-card-header">
          <h4>${escapeHtml(session.id)}</h4>
          <span class="badge ${session.is_active ? "classified" : "unknown"}">
            ${session.is_active ? "active" : "revoked"}
          </span>
        </div>
        <p>user_agent: ${escapeHtml(session.user_agent || "--")}</p>
        <p>created: ${escapeHtml(session.created_at || "--")}</p>
        <p>expires: ${escapeHtml(session.expires_at || "--")}</p>
        <button class="ghost-btn danger" onclick="revokeSession('${escapeAttribute(session.id)}')">Revoke Session</button>
      </article>
    `).join("");
  } catch (error) {
    showError(error);
  }
}

async function revokeSession(sessionId) {
  try {
    await AuthApi.revokeSession(sessionId);
    showToast("Session revoked.");
    await loadSessions();
  } catch (error) {
    showError(error);
  }
}

async function logoutAllSessions() {
  try {
    await AuthApi.logoutAll();
    showToast("All sessions logged out.");
  } catch (error) {
    showError(error);
  } finally {
    AuthService.logoutLocal();
    renderAccessDenied("Not authenticated");
  }
}

async function logoutCurrentSession() {
  const refreshToken = AuthService.getRefreshToken();

  try {
    if (refreshToken) {
      await AuthApi.logout({ refreshToken });
    }
  } catch (error) {
    showError(error);
  } finally {
    AuthService.logoutLocal();
    renderAccessDenied("Not authenticated");
    showToast("Logged out.");
  }
}

function toggle(node, visible) {
  node?.classList.toggle("hidden", !visible);
}

function setLoading(button, text) {
  if (!button) return;
  button.dataset.originalText = button.textContent;
  button.textContent = text;
  button.disabled = true;
}

function resetButton(button, fallbackText) {
  if (!button) return;
  button.textContent = button.dataset.originalText || fallbackText;
  button.disabled = false;
}

function showToast(message) {
  if (!elements.toast) return;
  elements.toast.textContent = message;
  elements.toast.classList.remove("hidden");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => elements.toast.classList.add("hidden"), 2600);
}

function showError(error) {
  showToast(error?.detail?.message || error?.data?.detail?.message || error?.data?.detail || error?.message || "Request failed");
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

window.updateRole = updateRole;
window.toggleActive = toggleActive;
window.revokeSession = revokeSession;
