# DL_project
## 後端啟動方式

本系統後端使用 FastAPI 建立。啟動前請先確認已安裝 Python 與專案所需套件，並進入後端專案資料夾。

```powershell
cd backend
```

建立並啟用虛擬環境：

```powershell
python -m venv .venv
.venv\Scripts\activate
```

安裝相依套件：

```powershell
pip install -r requirements.txt
```

完成後，使用以下指令啟動 FastAPI 後端：

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

後端啟動成功後，可於瀏覽器開啟：

```text
http://127.0.0.1:8000/docs
```

查看 FastAPI 提供的 API 測試與管理介面。

亦可透過以下網址確認後端服務是否正常：

```text
http://127.0.0.1:8000/health
```

---

## OpenAI 營養分析設定

本系統可串接 OpenAI API，依據食物辨識結果、面積與體積等資訊，估算食物重量、熱量、蛋白質、脂肪、碳水化合物及整餐營養建議。

請先在後端專案根目錄建立或修改 `.env` 檔案：

```env
OPENAI_API_KEY=
OPENAI_NUTRITION_ENABLED=False
```

將 `OPENAI_API_KEY` 填入個人的 OpenAI API Key，並將營養分析功能改為啟用：

```env
OPENAI_API_KEY=你的_OpenAI_API_Key
OPENAI_NUTRITION_ENABLED=True
```

例如：

```env
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
OPENAI_NUTRITION_ENABLED=True
```

設定完成後，需重新啟動後端，新的環境變數才會生效：

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

若設定為：

```env
OPENAI_NUTRITION_ENABLED=False
```

系統仍可執行食物辨識、面積與體積估算，但不會呼叫 OpenAI API，因此不會產生重量、熱量、三大營養素與飲食建議。

若啟用營養分析但未填入有效的 API Key，營養分析功能將無法正常執行。

---

## OpenAI API 測試

啟用 OpenAI 營養分析後，可先執行以下測試：

```powershell
python scripts/check_openai_network.py
```

接著執行真實營養分析測試：

```powershell
python scripts/test_openai_nutrition.py --live
```

若測試成功，應顯示：

```text
status=succeeded
verified=true
```

這表示 OpenAI API Key、額度、網路連線與營養分析功能皆可正常使用。

---

## 注意事項

請勿將 `.env` 檔案、OpenAI API Key、使用者密碼或其他敏感資訊上傳至 GitHub。建議在 `.gitignore` 中加入：

```gitignore
.env
*.db
data/uploads/
data/temp/
```

可另外提供 `.env.example` 作為設定範例：

```env
OPENAI_API_KEY=
OPENAI_NUTRITION_ENABLED=False
```

使用者下載專案後，可複製此檔案並重新命名為 `.env`，再填入自己的 API Key。
