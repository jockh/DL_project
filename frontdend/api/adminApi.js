const AdminApi = {
  async listUsers({ role, isActive, limit } = {}) {
    const params = new URLSearchParams();

    if (role) params.set("role", role);
    if (isActive !== undefined && isActive !== null && isActive !== "") {
      params.set("is_active", String(isActive));
    }
    if (limit) params.set("limit", String(limit));

    const query = params.toString();
    return ApiClient.get(`/api/admin/users${query ? `?${query}` : ""}`);
  },

  async getUser(userId) {
    return ApiClient.get(`/api/admin/users/${encodeURIComponent(userId)}`);
  },

  async updateUserRole(userId, { role, reason }) {
    return ApiClient.patch(`/api/admin/users/${encodeURIComponent(userId)}/role`, {
      role,
      reason: reason || null,
    });
  },

  async updateUserActiveStatus(userId, { isActive, reason }) {
    return ApiClient.patch(`/api/admin/users/${encodeURIComponent(userId)}/active`, {
      is_active: isActive,
      reason: reason || null,
    });
  },

  async listAuditLogs({ action, actorUserId, targetType, targetId, limit } = {}) {
    const params = new URLSearchParams();

    if (action) params.set("action", action);
    if (actorUserId) params.set("actor_user_id", actorUserId);
    if (targetType) params.set("target_type", targetType);
    if (targetId) params.set("target_id", targetId);
    if (limit) params.set("limit", String(limit));

    const query = params.toString();
    return ApiClient.get(`/api/admin/audit-logs${query ? `?${query}` : ""}`);
  },

  async getWorkerStatus() {
    return ApiClient.get("/api/admin/system/worker-status");
  },

  async cleanupTemp({ maxAgeHours = 24, dryRun = true } = {}) {
    return ApiClient.post("/api/admin/system/cleanup/temp", {
      max_age_hours: maxAgeHours,
      dry_run: dryRun,
    });
  },
};

window.AdminApi = AdminApi;
