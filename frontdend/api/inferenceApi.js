const InferenceApi = {
  async createJob(imageId, plate = null) {
    const payload = {
      image_id: imageId,
    };
    if (plate) payload.plate = plate;
    return ApiClient.post("/api/inference/jobs", payload, {
      timeoutMs: 120000,
    });
  },

  async getJob(jobId) {
    return ApiClient.get(`/api/inference/jobs/${encodeURIComponent(jobId)}`);
  },

  async listMyJobs({ status = null, limit = 50, offset = 0 } = {}) {
    const params = new URLSearchParams();
    if (status) params.set("status", status);
    params.set("limit", String(limit));
    params.set("offset", String(offset));
    return ApiClient.get(`/api/inference/me/jobs?${params.toString()}`);
  },

  async listMyFoodResults({ limit = 50, offset = 0 } = {}) {
    const params = new URLSearchParams();
    params.set("limit", String(limit));
    params.set("offset", String(offset));
    return ApiClient.get(`/api/inference/me/food-results?${params.toString()}`);
  },

  async getFoodResult(jobId) {
    return ApiClient.get(`/api/inference/jobs/${encodeURIComponent(jobId)}/food-result`);
  },

  async cancelJob(jobId) {
    return ApiClient.post(`/api/inference/jobs/${encodeURIComponent(jobId)}/cancel`, {});
  },

  async retryJob(jobId) {
    return ApiClient.post(`/api/inference/jobs/${encodeURIComponent(jobId)}/retry`, {});
  },

  async createVisualization(jobId) {
    return ApiClient.get(`/api/inference/jobs/${encodeURIComponent(jobId)}/visualization`, {
      timeoutMs: 120000,
    });
  },
};

window.InferenceApi = InferenceApi;
