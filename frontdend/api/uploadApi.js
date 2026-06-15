const UploadApi = {
  async uploadImage(file) {
    const formData = new FormData();
    formData.append("file", file);

    return await ApiClient.post("/api/uploads/image", formData, {
      timeoutMs: 60000,
    });
  },
};

window.UploadApi = UploadApi;