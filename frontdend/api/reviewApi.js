const ReviewApi = {
  async listSamples({ status = null, decisionStatus = null, limit = 100 } = {}) {
    const params = new URLSearchParams();

    if (status) params.set("status", status);
    if (decisionStatus) params.set("decision_status", decisionStatus);
    if (limit) params.set("limit", String(limit));

    const query = params.toString();

    return await ApiClient.get(`/api/review/samples${query ? `?${query}` : ""}`);
  },

  async getSample(sampleId) {
    return await ApiClient.get(`/api/review/samples/${encodeURIComponent(sampleId)}`);
  },

  async updateLabel(sampleId, { manualLabel, reviewStatus = "labeled", note = null }) {
    return await ApiClient.patch(
      `/api/review/samples/${encodeURIComponent(sampleId)}/label`,
      {
        manual_label: manualLabel,
        review_status: reviewStatus,
        note,
      }
    );
  },
};

window.ReviewApi = ReviewApi;