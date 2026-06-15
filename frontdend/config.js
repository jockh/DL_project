const AppConfig = {
  appName: "NutriVision Health",

  api: {
    baseUrl: localStorage.getItem("apiBase") || "http://127.0.0.1:8000",
    timeoutMs: 30000,
  },

  auth: {
    accessTokenKey: "nutrivision_access_token",
    refreshTokenKey: "nutrivision_refresh_token",
    userKey: "nutrivision_user",
  },

  features: {
    enableAuth: true,
    enableReview: true,
    enableVisualization: true,
    enableNutrition: false,
  },
};

window.AppConfig = AppConfig;
