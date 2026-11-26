# MLP 與 Predictive Coding 實作挑戰

本專案用普通 MLP 和連續型 Predictive Coding（PC）介紹學習流程，並實作可逐步處理脈衝的因果 PC-SNN。

**12/3 團輔速度賽請看[題目與提交規格](docs/contest.md)**。比賽使用因果 PC-SNN、共用轉置回饋，並以同一份資料、初始參數和批次順序驗收。下方是教學對照與研究紀錄。

**第一次接觸這個架構？** 先讀圖解教學：[中文](docs/tutorial.zh.md) · [English](docs/tutorial.en.md)。從梯度、反向傳播一路講到脈衝、surrogate 斜率和 eligibility。圖由 `uv run --offline python make_figures.py` 產生（約三分鐘）。想離線用瀏覽器看，`docs/` 裡有用 pandoc 轉好的 HTML，重新產生的指令寫在 [`docs/html.yaml`](docs/html.yaml) 開頭。

## 開發環境

使用 uv 管理依賴與虛擬環境，專案 Python 版本需求為 3.13 以上。

```powershell
uv sync
uv run python <script.py>
```

目前直接依賴為 NumPy、Matplotlib 與 scikit-learn，確切解析版本記錄於 `uv.lock`。新增依賴請使用 `uv add <package>`。

## 實作順序

1. 普通 MLP 示範：前向計算、loss、手寫 BP 與權重更新。
2. 連續 PC 參考版：前向初始化、邊界固定、隱藏狀態迭代與局部權重更新；與 MLP 對照。
3. 評測工具：正確性、學習曲線、必要的更新量比較及冷／暖啟動計時。
4. 規格定稿後開放優化與提交。

## 普通 MLP 示範（已實作）

MLP 示範和速度賽使用同一份 sklearn `digits` 資料。教學對照跑 150 epochs；因果 PC-SNN 速度賽固定跑 100 epochs，再檢查最終準確率。

- 資料：1,797 張 8×8 灰階數字圖，像素除以 16 正規化至 0–1。
- 切分：固定 seed、分層抽樣，訓練 1,077 筆、驗證 360 筆、測試 360 筆，約為 60/20/20。
- 目前結構：`64 → 32 → 10`，隱藏層 ReLU，輸出層為線性輸出（最初示範為 tanh，之後已改成 ReLU）。
- 目標：10 維 one-hot；loss 為每筆 `0.5 * sum((prediction - target)^2)` 的 batch 平均。這裡沒有 softmax，也不將輸出當成機率；分類取輸出的 argmax。
- 初始化：Xavier uniform、bias 為零，使用 float64。
- 訓練：自行實作 BP 與 mini-batch SGD；預設 150 epochs、batch size 64、learning rate 0.1。
- 選模：依驗證 loss 保存最佳權重，完成後才對測試集評估一次。請勿依測試分數調參。

```powershell
uv run python train_mlp.py
uv run python train_mlp.py --hidden 64 32 --epochs 100 --output artifacts/mlp_deeper
uv run python -m unittest -v test_mlp
```

程式分工：

- `data.py`：共用資料載入、one-hot 編碼與固定切分。
- `mlp.py`：前向計算、平方誤差、手寫 BP、SGD 與權重存取。
- `train_mlp.py`：訓練、驗證選模、最終測試與輸出。
- `test_mlp.py`：用中央有限差分檢查小型雙隱藏層模型的所有權重及 bias 梯度，另驗證資料切分互斥且可重現。

BP 的計算方式（每列為一筆樣本，B 為 batch 大小）：

```text
a[0] = input
z[l] = a[l-1] @ W[l] + b[l]
a[l] = maximum(0, z[l])       # ReLU 隱藏層
output = z[L]                 # 線性輸出層
delta[L] = (output - target) / B
grad_W[l] = a[l-1].T @ delta[l]
grad_b[l] = sum(delta[l], axis=0)
delta[l-1] = (delta[l] @ W[l].T) * (a[l-1] > 0)
W[l] -= learning_rate * grad_W[l]
b[l] -= learning_rate * grad_b[l]
```

最後一條 delta 遞推僅套用於隱藏層。所有梯度先以同一組權重算完，再進行參數更新。

預設輸出至 `artifacts/mlp/`（已加入 `.gitignore`）：

- `history.csv`：包含第 0 epoch 的訓練／驗證 loss、準確率及累計時間。
- `learning_curve.png`：訓練與驗證曲線。
- `initial_weights.npz`、`weights.npz`：初始與最佳驗證 loss 的權重，供後續對照。
- `split_indices.npz`：原始資料集的切分索引。
- `metrics.json`：設定、最佳 epoch、最終測試結果與訓練迴圈時間。

`training_seconds` 包含訓練迴圈及訓練／驗證評估，但不包含資料載入、模型初始化、最終測試及輸出檔案。這是示範用時間，**不是正式競賽的冷啟動計時器**。

原始 tanh 設定的一次實測：測試準確率 96.67%（348/360），最佳 epoch 為 150。此數字是單次固定切分的結果，不代表跨種子統計。


## 連續 PC 參考版（已實作）

`pc.py` 沿用目前 ReLU MLP 的初始化、前向計算、權重儲存與 SGD 更新；自行實作 PC 狀態推論與局部參數梯度，學習過程不呼叫 BP 或 autograd。`train_pc.py` 沿用同一份資料切分、one-hot 目標與前向評估方式。

```powershell
uv run python train_pc.py
uv run python train_pc.py --inference-steps 50 --dt 0.05 --output artifacts/pc_steps50
uv run python -m unittest -v test_pc test_mlp
```

### 本參考版的明確定義

此處實作的是一個指定的、硬夾住輸入與目標的連續 PC 模型，不代表所有 PC 變體，也不保證權重更新與 BP 相等。

令 `s[0]` 為輸入、`s[L]` 為 one-hot 目標，隱藏狀態為 `s[1] ... s[L-1]`。每列是一筆樣本：

```text
z[l] = s[l-1] @ W[l] + b[l]
mu[l] = f[l](z[l])
e[l] = s[l] - mu[l]
E = mean_batch(0.5 * sum_layers(sum_units(e[l]**2)))
m[l] = e[l] * f'[l](z[l])
```

隱藏層的 `f` 是 ReLU，輸出層是 identity；ReLU 在零點採導數 0。隱藏狀態是自由實數變數：預測值經過 ReLU，但推論中的狀態本身不另外截斷至非負。

每個訓練 batch 依序執行：

1. **前向初始化**：用當下權重算出各層激活，作為初始狀態。
2. **固定邊界**：輸入保持不變，輸出狀態改成訓練目標。這只發生在訓練。
3. **隱藏狀態推論**：權重不動，同步更新所有隱藏層。
4. **局部權重更新**：推論步數跑完後固定狀態，算各層參數梯度，再更新一次權重。

狀態更新（逐樣本能量的梯度，步長不隨 batch 大小縮放）：

```text
g_state[l] = e[l] - m[l+1] @ W[l+1].T
s[l] -= dt * g_state[l]                    # 僅隱藏層
```

所有 `g_state` 必須先從同一時刻的狀態算好，再一起更新；不是更新一層後立即拿新值更新下一層。

參數更新（B 為 batch 大小，先計算完所有梯度再更新權重）：

```text
grad_W[l] = -s[l-1].T @ m[l] / B
grad_b[l] = -mean_batch(m[l])
W[l] -= learning_rate * grad_W[l]
b[l] -= learning_rate * grad_b[l]
```

這裡計算的是固定推論狀態時的能量偏導，不對推論迴圈反向微分。對非線性預測，局部更新包含 `f'`，不能一律省略成單純的 `e * s` 外積。

### 預設設定與觀察方式

- 與 BP 對照相同：seed 42、`64 → 32 → 10`、ReLU、Xavier uniform、float64、batch size 64、150 epochs、權重學習率 0.1。
- PC 推論使用固定 30 步、`dt=0.1`；固定步數不代表已達平衡，也沒有對任意網路保證穩定。出現發散時應檢查步長與動態。
- 驗證選模與最終測試一律使用不夾住答案的前向預測。
- `train_loss` / `val_loss` 是前向任務的平方誤差；`mean_pc_energy` 是訓練時推論結束的能量，兩者不同，不應混為同一個 loss。
- 同步保存初始權重、最佳驗證權重、切分索引、學習曲線、歷程與設定，預設輸出至 `artifacts/pc/`。
- `inference_energy.csv` 記錄初始模型在第一批訓練資料上，每個推論步的能量，用於檢查鬆弛過程；不是整段訓練的收斂證明。
- 此版為方便閱讀，每一步重新計算誤差並記錄能量，尚未針對速度優化。訓練時間不等於正式競賽的冷啟動成績。

在相同初始權重、切分和預設超參數下的一次實測：

| 方法 | 最佳驗證 loss 的 epoch | 測試準確率 | 結果目錄 |
| --- | --- | --- | --- |
| ReLU MLP / 手寫 BP | 150 | 96.94%（349/360） | `artifacts/mlp_relu/` |
| ReLU 連續 PC | 150 | 93.89%（338/360） | `artifacts/pc/` |

這是單一種子與設定的功能驗證，不是調參後的最佳成績，也不證明兩種方法等價。正式評測規則仍須另行定稿。

### PC 正確性檢查

`test_pc.py` 檢查：

- 雙隱藏層的狀態能量梯度對照有限差分。
- 固定狀態時，每個權重與 bias 的局部能量梯度對照有限差分。
- 推論過程固定輸入、目標和權重，且在指定測試條件下能量下降。
- PC 學習不呼叫 MLP 的 BP 函式。
- 無隱藏層的線性平方誤差特例，與 BP 梯度相同。

有限差分檢查避開 ReLU 不可微的折點；通過導數檢查不代表任意步長都會收斂。

## 整窗鬆弛的 Surrogate PC 對照

`surrogate_pc.py` 使用硬閾值 IF 和多次放電，推論按輸出脈衝總數分類。訓練以固定的目標脈衝序列夾住輸出狀態，鬆弛連續的隱藏活動，並用 surrogate 斜率將 trace 誤差沿膜電位和重置動態傳回。團輔速度賽的因果版本使用 `causal_pc.py`，每步累積 eligibility 並回饋至下一步。

```powershell
uv run --offline python surrogate_pc.py --epochs 60 --lr 1.0
uv run --offline python -m unittest discover -v
```

上述設定使用 digits 和 seed 42，60 個 epoch 得到 **92.50% 驗證準確率**，加上 `--test` 可重跑最終的 **93.33% 測試準確率（336/360）**。相同設定以 `--seed 43` 得到 90.28% 驗證準確率。調參以驗證集為準。

較早的 IF／trace、STDP 和前饋 IF 對照已移入[實驗封存](archive/early_spiking/README.md)，含舊指令與實驗紀錄。
