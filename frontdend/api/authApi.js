const AuthApi = {
  register({ email, password, username, fullName }) {
    return ApiClient.post("/api/auth/register", {
      email,
      password,
      username,
      full_name: fullName,
    }, {
      skipAuth: true,
      skipAuthRefresh: true,
    });
  },

  login({ email, password }) {
    return ApiClient.post("/api/auth/login", {
      email,
      password,
    }, {
      skipAuth: true,
      skipAuthRefresh: true,
    });
  },

  refresh({ refreshToken }) {
    return ApiClient.post("/api/auth/refresh", {
      refresh_token: refreshToken,
    }, {
      skipAuth: true,
      skipAuthRefresh: true,
    });
  },

  getMe(options = {}) {
    return ApiClient.get("/api/auth/me", options);
  },

  logout({ refreshToken } = {}) {
    return ApiClient.post("/api/auth/logout", {
      refresh_token: refreshToken,
    });
  },

  logoutAll() {
    return ApiClient.post("/api/auth/logout-all", {});
  },

  listSessions() {
    return ApiClient.get("/api/auth/sessions");
  },

  revokeSession(sessionId) {
    return ApiClient.delete(`/api/auth/sessions/${encodeURIComponent(sessionId)}`);
  },
};

window.AuthApi = AuthApi;
