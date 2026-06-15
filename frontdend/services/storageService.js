const StorageService = {
  get(key) {
    try {
      return localStorage.getItem(key);
    } catch (error) {
      return null;
    }
  },

  set(key, value) {
    try {
      localStorage.setItem(key, String(value));
    } catch (error) {
      // Ignore storage failures so the UI can keep running.
    }
  },

  remove(key) {
    try {
      localStorage.removeItem(key);
    } catch (error) {
      // Ignore storage failures so logout/local cleanup never breaks the UI.
    }
  },

  getJson(key, fallback = null) {
    const raw = this.get(key);

    if (!raw) return fallback;

    try {
      return JSON.parse(raw);
    } catch (error) {
      return fallback;
    }
  },

  setJson(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch (error) {
      // Ignore storage failures so API flows do not crash after a response.
    }
  },
};

window.StorageService = StorageService;
