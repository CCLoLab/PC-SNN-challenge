# 因果 PC-SNN 實作挑戰

用一個會放脈衝的 predictive coding 網路（因果 PC-SNN）辨識手寫數字，學習只靠局部規則，不用反向傳播。

- **12/3 團輔速度賽**：[題目與提交規格](docs/contest.md)。
- **第一次接觸這個架構？** 先讀圖解教學：[中文](docs/tutorial.zh.md) · [English](docs/tutorial.en.md)。從梯度、反向傳播一路講到脈衝、surrogate 斜率和 eligibility。`docs/` 裡有離線用的 HTML，重新產生的指令寫在 [`docs/html.yaml`](docs/html.yaml) 開頭。
- **完整公式**：[數學筆記](docs/causal_pc_math.md)。

## 開發環境

用 uv 管理依賴與虛擬環境，Python 需要 3.13 以上。直接依賴是 NumPy、Matplotlib 和 scikit-learn，確切版本記在 `uv.lock`；新增依賴請用 `uv add <package>`。

```powershell
uv sync
uv run python contest.py run artifacts/contest/inputs.npz artifacts/contest/reference_result.npz  # 競賽參考版，100 輪
uv run python causal_pc.py --help        # 同一個模型，可換 epoch、回饋強度和回饋模式
uv run python -m unittest discover -v    # 全部測試
uv run python make_figures.py            # 重畫教學圖，約三分鐘
```

## 檔案

每個檔案開頭都寫了它做什麼、用哪些公式。

| 檔案 | 用途 |
| --- | --- |
| `causal_pc.py` | 競賽參考實作：因果 PC-SNN 的模型與訓練 |
| `contest.py` | 產生競賽輸入 `inputs.npz`、`check.npz`，並照固定順序跑參考版 |
| `judge.py` | 評測一個提交資料夾：建置、對小測資、計時跑 `run.sh`、驗收 |
| `test_judge.py` | 檢查 `judge.py` 的比對、驗收和整個評測流程 |
| `submissions/reference/` | 參考提交：NumPy 參考版包成提交格式，示範資料夾結構 |
| `submissions/reference-lua/` | 第二份參考提交：純 Lua 重寫、由 LuaJIT 執行，示範讀寫純文字檔 |
| `site/` | 比賽當晚的結果頁：Orin 評測，筆電在區網顯示，見 [site/README.md](site/README.md) |
| `data.py` | digits 資料與固定的訓練／驗證／測試切分 |
| `test_causal_pc.py` | 拿數學筆記的獨立重寫版檢查參考實作和 `check.npz` |
| `mlp.py`、`train_mlp.py` | 教學第 1 節：手寫反向傳播的 MLP |
| `pc.py`、`train_pc.py` | 教學第 2 節：不放脈衝的連續 PC |
| `surrogate_pc.py`、`if_neuron.py`、`spike_trace.py` | 整窗鬆弛的 surrogate PC，因果版之前的對照 |
| `make_figures.py` | 產生 `docs/figures/` 的教學圖 |

較早的 IF／trace、STDP 和前饋 IF 實驗在[實驗封存](archive/early_spiking/README.md)，含當時的指令與紀錄。
