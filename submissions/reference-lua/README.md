# Lua 參考提交

用純 Lua 重寫的因果 PC-SNN，示範純文字輸入輸出和非 Python 語言的提交格式。跟 [NumPy 參考版](../reference/) 一樣不參加排名。

- **語言與套件**：Lua，由 LuaJIT 執行。`build.sh` 在這個資料夾裡從原始碼建置 LuaJIT（v2.1 分支，固定在 commit `3bfb8fa`），需要 `git`、`make` 和 C 編譯器。
- **輸入輸出**：讀 `inputs.txt`、`check.txt`，寫同格式的純文字檔，不處理 `.npz`。
- **優化思路**：沒有特別優化，照 [`causal_pc.py`](../../causal_pc.py) 的公式逐元素寫迴圈，主要靠 LuaJIT 的 JIT。唯一的捷徑是脈衝只有 0 或 1，所以 `spikes @ weight` 只加有放電那幾列。程式只用到 Lua 5.1 的語法，也能用一般的 `lua` 執行，但會慢很多。
- **小測資與完整訓練用同一份程式碼**：`check.sh` 和 `run.sh` 都呼叫 `main.lua` 裡同一組 `if_step`、`eligibility_update`、`train_batch` 和 `spike_counts`。

在專案根目錄評測它：

```powershell
uv run --offline python judge.py submissions/reference-lua
```
