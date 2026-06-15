const AuthService = {
  getAccessToken() {
    return StorageService.get(AppConfig.auth.accessTokenKey);
  },

  getRefreshToken() {
    return StorageService.get(AppConfig.auth.refreshTokenKey);
  },

  setTokens({ accessToken, refreshToken }) {
    if (accessToken) {
      StorageService.set(AppConfig.auth.accessTokenKey, accessToken);
    }

    if (refreshToken) {
      StorageService.set(AppConfig.auth.refreshTokenKey, refreshToken);
    }
  },

  clearTokens() {
    StorageService.remove(AppConfig.auth.accessTokenKey);
    StorageService.remove(AppConfig.auth.refreshTokenKey);
  },

  setUser(user) {
    if (user) {
      StorageService.setJson(AppConfig.auth.userKey, user);
    }
  },

  getUser() {
    return StorageService.getJson(AppConfig.auth.userKey, null);
  },

  clearUser() {
    StorageService.remove(AppConfig.auth.userKey);
  },

  isLoggedIn() {
    return Boolean(this.getAccessToken());
  },

  getRole() {
    return this.getUser()?.role || null;
  },

  isUser() {
    return this.getRole() === "user";
  },

  isDeveloper() {
    const role = this.getRole();
    return role === "developer" || role === "admin";
  },

  isAdmin() {
    return this.getRole() === "admin";
  },

  canUseReview() {
    return this.isDeveloper();
  },

  canUseAdmin() {
    return this.isAdmin();
  },

  logoutLocal() {
    this.clearTokens();
    this.clearUser();
  },
};

window.AuthService = AuthService;
