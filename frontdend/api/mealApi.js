const MealApi = {
  listMeals({
    dateFrom = null,
    dateTo = null,
    mealType = null,
    page = 1,
    pageSize = 20,
    sortOrder = "desc",
  } = {}) {
    const params = new URLSearchParams();
    if (dateFrom) params.set("date_from", dateFrom);
    if (dateTo) params.set("date_to", dateTo);
    if (mealType) params.set("meal_type", mealType);
    params.set("page", String(page));
    params.set("page_size", String(pageSize));
    params.set("sort_order", sortOrder);
    return ApiClient.get(`/api/meals?${params.toString()}`);
  },

  getMeal(mealId) {
    return ApiClient.get(`/api/meals/${encodeURIComponent(mealId)}`);
  },

  updateMeal(mealId, body) {
    return ApiClient.patch(`/api/meals/${encodeURIComponent(mealId)}`, body);
  },

  deleteMeal(mealId) {
    return ApiClient.delete(`/api/meals/${encodeURIComponent(mealId)}`);
  },

  calorieTrend({ dateFrom = null, dateTo = null, groupBy = "meal" } = {}) {
    const params = new URLSearchParams();
    if (dateFrom) params.set("date_from", dateFrom);
    if (dateTo) params.set("date_to", dateTo);
    params.set("group_by", groupBy);
    return ApiClient.get(`/api/meals/calorie-trend?${params.toString()}`);
  },

  todaySummary() {
    return ApiClient.get("/api/meals/today-summary");
  },
};

window.MealApi = MealApi;
