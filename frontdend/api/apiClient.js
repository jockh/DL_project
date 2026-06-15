let refreshPromise = null;

class ApiError extends Error {
  constructor(message, { status = 0, detail = null, data = null } = {}) {
    super(message || "API request failed");
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.data = data;
  }
}

const ApiClient = {
  baseUrl: AppConfig.api.baseUrl,

  getBaseUrl() {
    return this.baseUrl;
  },

  setBaseUrl(baseUrl) {
    const normalized = String(baseUrl || "").trim().replace(/\/+$/, "");
    this.baseUrl = normalized || AppConfig.api.baseUrl;
    StorageService.set("apiBase", this.baseUrl);
  },

  async request(path, options = {}) {
    const response = await this._send(path, options);

    if (response.status === 401 && this._shouldRefresh(path, options)) {
      try {
        if (!refreshPromise) {
          refreshPromise = this._refreshAccessToken();
        }

        await refreshPromise;
        const retryResponse = await this._send(path, { ...options, retried: true });

        if (!retryResponse.ok) {
          throw await this._buildError(retryResponse);
        }

        return await this._readResponse(retryResponse);
      } catch (error) {
        AuthService.logoutLocal();
        throw new ApiError("登入已過期，請重新登入", {
          status: 401,
          detail: error?.detail || error?.message || null,
          data: error?.data || null,
        });
      } finally {
        refreshPromise = null;
      }
    }

    if (!response.ok) {
      throw await this._buildError(response);
    }

    return await this._readResponse(response);
  },

  get(path, options = {}) {
    return this.request(path, { ...options, method: "GET" });
  },

  post(path, body, options = {}) {
    return this.request(path, { ...options, method: "POST", body });
  },

  patch(path, body, options = {}) {
    return this.request(path, { ...options, method: "PATCH", body });
  },

  delete(path, options = {}) {
    return this.request(path, { ...options, method: "DELETE" });
  },

  async _send(path, options = {}) {
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs || AppConfig.api.timeoutMs;
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const url = this._buildUrl(path);
      const headers = new Headers(options.headers || {});
      const token = AuthService.getAccessToken();
      const body = this._buildBody(options.body, headers);

      if (!options.skipAuth && token && !headers.has("Authorization")) {
        headers.set("Authorization", `Bearer ${token}`);
      }

      return await fetch(url, {
        method: options.method || "GET",
        headers,
        body,
        signal: controller.signal,
      });
    } catch (error) {
      if (error?.name === "AbortError") {
        throw new ApiError("API 請求逾時", { status: 0, detail: error });
      }

      if (error instanceof ApiError) {
        throw error;
      }

      throw new ApiError(error?.message || "無法連線到 API", {
        status: 0,
        detail: error,
      });
    } finally {
      clearTimeout(timeoutId);
    }
  },

  _buildUrl(path) {
    if (/^https?:\/\//i.test(path)) return path;
    return `${this.baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
  },

  _buildBody(body, headers) {
    if (body == null) return undefined;

    if (body instanceof FormData) {
      return body;
    }

    if (typeof body === "string") {
      if (!headers.has("Content-Type")) {
        headers.set("Content-Type", "text/plain;charset=UTF-8");
      }
      return body;
    }

    if (!headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    return JSON.stringify(body);
  },

  _shouldRefresh(path, options) {
    if (options.skipAuthRefresh || options.retried) return false;
    if (!AuthService.getRefreshToken()) return false;

    const authPaths = [
      "/api/auth/login",
      "/api/auth/register",
      "/api/auth/refresh",
    ];

    return !authPaths.some((authPath) => path.startsWith(authPath));
  },

  async _refreshAccessToken() {
    const refreshToken = AuthService.getRefreshToken();

    if (!refreshToken) {
      throw new ApiError("缺少 refresh token", { status: 401 });
    }

    const response = await fetch(this._buildUrl("/api/auth/refresh"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ refresh_token: refreshToken }),
    });

    if (!response.ok) {
      throw await this._buildError(response);
    }

    const result = await this._readResponse(response);
    const payload = result?.data || result || {};
    const accessToken = payload.access_token || payload.accessToken;
    const newRefreshToken = payload.refresh_token || payload.refreshToken;

    if (!accessToken) {
      throw new ApiError("Refresh response missing access token", {
        status: response.status,
        data: result,
      });
    }

    AuthService.setTokens({
      accessToken,
      refreshToken: newRefreshToken,
    });

    if (payload.user) {
      AuthService.setUser(payload.user);
    }

    return payload;
  },

  async _readResponse(response) {
    const text = await response.text();

    if (!text) return null;

    try {
      return JSON.parse(text);
    } catch (error) {
      return text;
    }
  },

  async _buildError(response) {
    const data = await this._readResponse(response);
    const detail = data?.detail ?? data?.error ?? data?.message ?? null;
    const message =
      detail?.message ||
      (typeof detail === "string" ? detail : null) ||
      data?.message ||
      response.statusText ||
      "API request failed";

    return new ApiError(message, {
      status: response.status,
      detail,
      data,
    });
  },
};

window.ApiClient = ApiClient;
window.ApiError = ApiError;

