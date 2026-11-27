# 參考提交

把 NumPy 參考版包成提交格式，示範資料夾結構，也是排行榜的基準時間。它不參加排名。

- **語言與套件**：Python 3.13 以上、NumPy 2.5.5。`build.sh` 用 `uv` 把它們裝在這個資料夾的 `.venv`。
- **優化思路**：沒有。`main.py` 直接引用專案根目錄的 [`causal_pc.py`](../../causal_pc.py)。**你的提交要自己實作核心訓練，不能這樣引用參考程式。**
- **小測資與完整訓練用同一份程式碼**：`check.sh` 和 `run.sh` 都呼叫 `main.py` 裡同一個 `CausalPC`。

在專案根目錄評測它：

```powershell
uv run --offline python judge.py submissions/reference
```
