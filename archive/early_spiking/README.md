# 早期脈衝實驗

這裡保留 IF 誤差編碼、混合式 Spiking PC、前饋 IF 權重轉換、原生 IF／trace、STDP 原型和文獻筆記。下方標為「目前」的段落是當時的紀錄。主線請看[專案 README](../../README.md)。

下方指令都從專案根目錄執行。舊實驗共用根目錄的模型與資料模組，執行前先在目前的 PowerShell 設好搜尋路徑：

```powershell
$env:PYTHONPATH = "$PWD;$(Join-Path $PWD 'archive/early_spiking')"
uv run --offline python -m unittest discover -s archive/early_spiking -v
```

訓練輸出和舊 checkpoint 仍在根目錄的 `artifacts/`，歷史紀錄中的路徑以專案根目錄為基準。

## Spiking 起步：IF 誤差編碼（已實作，尚未接入 PC）

先獨立驗證 IF 神經元，不改動已驗證的連續 PC。`if_neuron.py` 使用整個 NumPy array 表示一群神經元，支援 `(batch, units)` 形狀，沒有逐神經元的 Python 迴圈。

```powershell
uv run python archive/early_spiking/demo_if.py
uv run python -m unittest -v test_if_neuron test_pc test_mlp test_signed_error_if
```

### IF 定義

```text
voltage += dt * current
spike = voltage >= threshold
voltage -= threshold * spike
```

- 沒有 leak、沒有不應期；電容與輸入增益吸收到尺度中，時間目前為模擬單位。
- 採 subtractive / soft reset，保留超過閾值的餘量，不直接把電位設零。
- 每個神經元每一步最多發一個 spike。若 `dt * current` 太大，未送出的電荷會積壓，不能把解碼脈衝當作即時等值輸入；須選擇合適的 dt 與閾值。
- 這是時間步進的 NumPy 模擬，不代表已經實作事件驅動加速。

### 正負誤差

目前選用兩群 IF，分別接收 `maximum(error, 0)` 與 `maximum(-error, 0)`。脈衝本身都是非負事件，解碼時正群減負群：

```text
instantaneous_decoded_error = threshold / dt * (positive_spike - negative_spike)
time_averaged_error = threshold * (positive_count - negative_count) / duration
```

瞬時解碼是稀疏脈衝，不會每一步都等於連續誤差。零初始電位時，輸入誤差的時間積分等於已輸出的有號脈衝電荷，加上正負兩群的剩餘電位差。有限時間、閾值量化及浮點數臨界比較，都可能使平均解碼與輸入略有差異；未發放的部分保留在電位中。

兩群各自保留電位，所以誤差換號時尚未發放的正、負電荷不會立刻互相抵消。這是本原型選擇的編碼規則，不是唯一的 spiking PC 形式。

此步只完成誤差編碼，**不是完整 spiking PC、不是 eligibility trace，也沒有實作 STDP**。後續須明定脈衝或濾波後誤差如何驅動表徵狀態與局部權重更新，再與連續 PC 對照；目前 `train_pc.py` 仍使用連續誤差。

## IF 誤差接入 PC（最初的計數版紀錄）

本節記錄首次接入時的計數讀出設計；目前已改成下節的指數 trace，舊成績留作對照。`spiking_pc.py` 將 IF 誤差接入連續 PC。上一節的 IF 單獨示範仍可執行；`train_pc.py` 不帶 `--spiking` 時，仍執行原來的連續 PC。

```powershell
uv run python archive/early_spiking/train_pc_spiking.py --spiking
uv run python -m unittest -v test_spiking_pc test_if_neuron test_pc test_mlp test_signed_error_if
```

### 哪些部分已脈衝化

- 每層的誤差由正、負兩群 IF 編碼；每個 batch 重新將電位設零。
- 隱藏表徵狀態保持連續，輸入與目標仍硬固定。
- 狀態更新只使用 `threshold / dt * (positive_spike - negative_spike)`，不把未發放的膜電位或原始連續誤差補回訊號。
- 回傳訊號仍乘上當下的 ReLU 導數與轉置權重；這版仍使用權重對稱。
- 所有層先用同一時刻的狀態產生脈衝，再同步更新隱藏狀態。
- 能量紀錄仍計算連續殘差，只供觀察；脈衝更新不保證每一步能量下降。

### 權重學習的讀出階段

為避免把不同狀態下的誤差混在一起，本原型採明確的第二階段：

1. 推論結束後固定所有表徵狀態及權重。
2. 建立電位為零的 IF 誤差單元，在固定殘差下運行 `readout_steps` 步。
3. 以 `threshold * (positive_count - negative_count) / (readout_steps * dt)` 估計局部誤差。
4. 乘上局部激活導數，用這個讀出誤差計算外積，再更新一次權重。

這是有限時間的量化近似，並非連續能量的精確偏導。沒有 spike 時不更新權重。尚未加入 eligibility trace、STDP、獨立的回饋權重或脈衝表徵神經元，也不對時間步做 BP/BPTT。

### 設定與診斷

預設 `inference_steps=300`、`dt=0.01`、`threshold=0.02`、`readout_steps=100`。狀態推論的總模擬時間為 3，與連續版的 30 步 × 0.1 相同，但積分與脈衝近似不同，不能視為相同算法軌跡。讀出階段另外增加 1 單位模擬時間。

```powershell
uv run python archive/early_spiking/train_pc_spiking.py --spiking --threshold 0.03 --readout-steps 200 --output artifacts/spiking_pc_trial
```

- 較小閾值提高解析度，但也會提高所需放電率；每步一個 spike 的上限不能忽略。
- `max_pending_thresholds` 是放電後最大剩餘電位除以閾值；大於等於 1 表示有尚未能發出的完整脈衝積壓。小於 1 的剩餘電位是正常量化餘量。
- 預設輸出到 `artifacts/spiking_pc/`，不覆蓋連續 PC 的結果。
- `inference_spikes.csv` 記錄初始模型第一批訓練資料的逐步正負放電數與積壓。
- `metrics.json` 另記錄訓練全程最大的推論／讀出積壓。
- 驗證和測試仍使用連續的前向預測、不固定答案；所以這是**IF 誤差驅動學習的混合原型，不是端到端的脈衝分類器**。
- 此版本每步仍做密集矩陣運算及診斷紀錄，不宣稱事件驅動、省電或更快。

新增測試檢查單步脈衝對狀態的作用、無放電時沒有狀態／權重更新、跨 batch 重置、固定邊界與權重，以及固定狀態讀出的量化誤差。

### 首次 IF-PC 接入實測

同一 seed、資料切分、初始權重、150 epochs：

| 方法 | 測試準確率 |
| --- | --- |
| ReLU BP 對照 | 96.94%（349/360） |
| 連續 PC | 93.89%（338/360） |
| IF 誤差混合 PC | 93.06%（335/360） |

IF 混合版此次訓練迴圈約 146.94 秒；未做效能優化，不是冷啟動競賽成績。初始訓練 batch 的連續能量由約 2.3613 降至 0.8740，這不代表逐步單調或一般收斂保證。

診斷發現：全程推論最大剩餘電位約 3.48 個閾值，確實出現單步放電上限造成的積壓；固定狀態讀出階段最大值小於 1，未觀察到積壓。此結果保留作為第一個原型基準，尚未依測試分數調參。後續應利用訓練／驗證資料檢查 dt、閾值與推論時間的影響，再做新的最終測試。


## 目前版本：以指數 trace 取代放電計數

權重讀出現在使用 `spike_trace.py` 的 `ErrorTrace`，不再以整段放電數除以時間。隱藏狀態更新仍使用原來的瞬時 IF 誤差脈衝。

```powershell
uv run python archive/early_spiking/train_pc_spiking.py --spiking
uv run python archive/early_spiking/train_pc_spiking.py --spiking --trace-tau 0.2 --output artifacts/spiking_pc_trace_tau02
uv run python -m unittest -v test_spike_trace test_spiking_pc test_if_neuron test_pc test_mlp test_signed_error_if
```

設定 `decay = exp(-dt / tau)`，每一步執行：

```text
pulse_error = threshold / dt * (positive_spike - negative_spike)
trace = decay * trace + (1 - decay) * pulse_error
```

這等同 `trace += alpha * (pulse_error - trace)`，其中程式用 `alpha = -expm1(-dt/tau)` 避免極小步長時的相減精度損失。

- trace 是有正負號的**濾波後誤差**，每筆樣本、每個誤差單元各一個值。
- 近期脈衝的權重較高；沒有脈衝時指數衰減。
- 固定狀態的讀出階段仍保留；每次讀出開始，IF 電位與 trace 都從零開始。
- 使用讀出結束時的 trace，而非 trace 的時間平均，再乘局部激活導數與突觸前狀態的外積更新權重。
- 預設 `--trace-tau 0.1`，與 `dt` 同為模擬時間單位；`tau` 越大平滑越強，但反應越慢。
- 不做零起始偏差校正。讀出時間不足幾個 tau 時，trace 尚有起始暫態；即使讀出很久，脈衝時序也可能使最後值有週期性起伏，不能直接沿用計數平均的量化誤差界。
- 這不是每個突觸各自的 eligibility trace，也不宣稱 STDP。
- 原始連續誤差只驅動 IF，不直接補回讀出的權重學習訊號。
- 預設輸出改為 `artifacts/spiking_pc_trace/`，保存舊 `artifacts/spiking_pc/` 的計數版結果。

測試除了保留無放電不更新等檢查，也驗證正負脈衝的衰減、常值輸入的起始暫態、近期脈衝權重更大，以及權重更新確實採用指數 trace 而非放電數平均。

同一 seed、切分、初始權重與 150 epochs 的首次 trace 實測：最低驗證 loss 出現在 epoch 149，測試準確率 93.89%（338/360）；舊計數版為 93.06%（335/360）。這是單次對照，尚未跨種子驗證，不能據此斷言 trace 普遍優於計數平均。trace 版訓練迴圈約 155.96 秒，結果保存在 `artifacts/spiking_pc_trace/`。

## 真正的前饋 IF 推論（已實作）

`feedforward_snn.py` 新增 `FeedforwardSNN`，只接收凍結的權重、bias 和輸入；不使用 PC 誤差單元、目標標籤、梯度或權重更新。訓練方法不屬於推論路徑：同樣形狀與約定的權重，可來自不同訓練算法。

這一步是將現有 ReLU／線性 MLP 權重部署到 IF 推論模型的轉換實驗，**不是已完成全脈衝網路的原生 PC 訓練**。目前的訓練器仍採連續表徵與 IF 誤差的混合模型。

```powershell
# 預設先評估驗證集
uv run python archive/early_spiking/evaluate_snn.py
# 使用固定設定作最終測試
uv run python archive/early_spiking/evaluate_snn.py --split test
# 新設定應先看驗證集，另存結果
uv run python archive/early_spiking/evaluate_snn.py --steps 500 --output artifacts/feedforward_snn_steps500
```

### 推論架構

1. **輸入 IF 編碼器**：像素作為常值輸入電流，依 `voltage += dt * pixel` 累積，產生確定性的脈衝串，非 Poisson 抽樣。
2. **隱藏 IF 層**：只接前一層的 spike，沒有 lateral 或 recurrent synapse。
3. **輸出 IF 層**：每個類別分成正、負兩群，以保留原模型線性輸出的正負分數。10 個類別對應 20 個輸出 IF 單元。
4. **讀出**：正群放電數減負群放電數，乘上 `threshold / duration` 得到各類別分數，再取 argmax。

所有層共用一個閾值，delta 突觸直接注入電位跳變：

```text
charge = threshold * previous_spikes @ weight
charge += dt * bias
voltage += charge
spike = voltage >= threshold
voltage -= threshold * spike
```

`previous_spikes` 是 0/1 事件；每個事件的表徵尺度是 `threshold`。突觸項**不再額外乘 dt**，bias 則是持續的常值電流。沒有突觸衰減 kernel 或 synaptic trace。`IFNeuron.step_charge()` 專門處理此類瞬時跳變。

- 隱藏 IF 有正負權重輸入，可受抑制而具有負電位，但只向外發非負 spike；不設定負電位下限。
- 輸出將當步總 charge 拆成正、負兩個非負輸入，各自累積；兩群相減讀出，不是負值 spike。
- 採零突觸延遲的前饋排程：同一個模擬時間步，輸入 spike 可依層順序傳至輸出。這是模擬約定，不是物理傳輸延遲模型。
- 每次 `run()` 都重新將電位設零，不在不同樣本／batch 之間保留狀態。
- 無 leak、不應期或 recurrent synapse；每個單元每步最多發一個 spike，保留 soft-reset 餘量。
- 使用計數讀出是推論的分類解碼方式，不影響訓練器已改用 error trace 的設定。
- 預設 1,000 步、dt 0.01、閾值 0.05，總模擬時間 10 是任意模擬單位，不是推論必須花 10 秒的宣稱。

### 評估與限制

`evaluate_snn.py` 讀取 checkpoint 的 `metrics.json`，要求明示 ReLU，並核對儲存的資料切分。只把輸入提供給 SNN；標籤僅在模擬外計算準確率。若用新訓練器輸出權重，須同時保存相容的架構、激活、資料 seed 與切分資訊。

輸出至 `artifacts/feedforward_snn/`：

- `val_metrics.json` / `test_metrics.json`：連續與 IF 準確率、預測一致率、分數差異、靜默／同分樣本數、電位積壓及模擬程式執行時間。
- `*_spikes.npz`：輸入、隱藏層與正負輸出的放電計數。
- `*_predictions.npz`：標籤、兩種分數與 IF 預測，供後續視覺化。

此模擬仍每步執行密集矩陣乘法，沒有事件驅動稀疏加速。短讀出、放電時間分布、抑制歷史及每步放電上限，都可能使 IF 分數與連續前向不同。

使用現有 IF-error-trace PC checkpoint、未依測試集調整設定的一次實測：

| 資料 | 連續前向準確率 | IF 前向準確率 | 兩種預測一致率 |
| --- | --- | --- | --- |
| 驗證集 360 筆 | 95.56% | 95.56% | 100% |
| 測試集 360 筆 | 93.89%（338/360） | 93.61%（337/360） | 99.72%（359/360） |

測試集沒有全靜默或最高分同分樣本；有短暫放電積壓，隱藏層最大剩餘電位約 1.89 個閾值、輸出正群約 2.70 個閾值。因此不能宣稱轉換完全精確或無飽和；結果僅代表此設定的有限時間觀察。

`test_feedforward_snn.py` 驗證 delta charge 尺度、正負輸出、隱藏層傳遞、跨次重置、bias 電流、凍結權重及積壓診斷。全套共 26 項測試通過。

## 實驗：原生 IF／trace 表徵的 PC-inspired 訓練

`all_spiking_pc.py` 新增小型原型，讓輸入、表徵與誤差的活動都由 IF 脈衝及其 trace 產生；不再使用可自由執行 `state -= dt * gradient` 的連續隱藏狀態。它從隨機 Xavier 權重開始，不載入既有 MLP 或混合 PC 的訓練權重。

```powershell
uv run python archive/early_spiking/train_all_spiking.py
uv run python -m unittest discover -s archive/early_spiking -v
```

### 此原型如何運作

- 輸入像素與訓練目標分別驅動 IF 編碼器；其餘網路只使用解碼脈衝的指數 activity trace。
- 隱藏與輸出表徵採正負雙通道 IF，允許訓練推論過程的有號活動；預測的隱藏激活仍定義為 ReLU，輸出為線性。
- 預測來自突觸前 activity trace 的加權和，誤差單元由表徵 trace 與預測的差驅動。
- IF 誤差脈衝再經指數 error trace；回饋仍使用轉置權重及局部 ReLU 導數門控。
- 訓練目標只經過 IF 表徵的 trace 參與誤差計算，不直接用原始 one-hot 值覆蓋隱藏／輸出活動。
- 訓練中，隱藏表徵 IF 的輸入電流定義為 `own_activity_trace - own_error_trace + feedback`。電流決定放電，再由脈衝更新 activity trace。
- 這個電流定義受到 rate-limit 下的 PC 鬆弛形式啟發，**不是已證明的 PC 能量梯度流**；trace 延遲、IF 閾值及飽和可能改變動態。
- 每筆呈現期間固定權重；burn-in 後平均局部 `pre_activity_trace * gated_error_trace` 外積，呈現結束才更新一次參數。
- 沒有 BP、BPTT、autograd 或對 IF 閾值做 surrogate-gradient 反傳；仍有代數 ReLU 預測與導數門控，不宣稱完全由生物神經元電路實現。

訓練時存在誤差回饋及自 activity trace 驅動，因此不是無 recurrent／feedback 的訓練圖。**純前饋**的承諾只適用於無標籤部署推論。

### 推論與模型界線

`simulate(x, target=None)` 時完全不建立誤差單元，也不執行回饋。各層依前一層的 activity trace 產生預測電流，再由 IF 放電。輸出以有號放電數讀出；驗證及主要測試準確率一律使用此原生 IF 路徑。

此模型使用 **trace-based synaptic current**，不是先前的純 delta 突觸動態。訓練腳本另外將同一組權重交給 `FeedforwardSNN` 測量 delta 部署的結果，兩者分開報告；不能把它們視為相同瞬時動態。

Spiking PC 研究也有利用 spike trace 表示突觸輸入與活動的設計，例如 [Lee 等人（2024）：Predictive coding with spiking neurons and feedforward gist signaling](https://pmc.ncbi.nlm.nih.gov/articles/PMC11045951/)。本專案只是借鑑這種表示方式，**沒有復現該論文的模型、神經元、學習律或實驗**。

### 預設實驗與輸出

- 結構 `64 → 32 → 10`，seed 42，float64、batch size 64、學習率 0.05。
- 訓練 40 epochs，每次呈現 200 步，前 100 步不累計權重更新。
- dt 0.01、閾值 0.02、activity tau 0.1、error tau 0.05，均為模擬單位。
- 每個 epoch 使用原生 IF 驗證 400 步，以驗證 loss 選最佳 checkpoint；最後才做測試。
- 訓練誤差能量是診斷量，不等同無標籤分類 loss，不能用夾住目標時的輸出宣稱訓練準確率。
- 輸出到 `artifacts/all_spiking_pc/`：初始及最佳權重、切分索引、`history.csv`、`metrics.json`。
- 保留放電數與最大電位積壓診斷；尚未保證穩定、無飽和、STDP 或生物局部性，也沒有事件驅動加速。

新增測試檢查原生訓練／推論不呼叫連續 MLP 的前向或 BP、無誤差放電時不學習、推論不產生誤差脈衝且可重置，以及 burn-in 的邊界條件。

### 首次原生 IF／trace 訓練結果

預設設定、隨機初始化、40 epochs，依原生 IF 驗證 loss 選到 epoch 40：

| 評估路徑 | 驗證準確率 | 測試準確率 |
| --- | --- | --- |
| 原生 IF + trace 電流 | 84.72% | 85.28%（307/360） |
| 同權重的 delta 前饋 IF 部署 | 未用於選模 | 84.44%（304/360） |

隱藏層與輸出層權重均有更新；不是凍結隨機特徵後只訓練輸出。訓練迴圈約 42.69 秒。最大剩餘電位約 1.47 個閾值，存在單步放電上限造成的積壓，尚未消除。

全套 30 項測試通過。這是單一設定的可行性實驗，不是對 PC 等價性、穩定性或一般效能的證明。與先前 150-epoch 混合版的結果不構成等訓練預算的比較；本次未依測試集調整設定。

## STDP 基礎模組（尚未接入分類網路）

`stdp.py` 的 `PairSTDP` 直接接收二值 pre/post spike；沒有 ReLU、激活導數或 BP。

```text
pre_trace *= exp(-dt / tau_pre)
post_trace *= exp(-dt / tau_post)
delta_eligibility = A_plus * pre_trace * post_spike
                  - A_minus * pre_spike * post_trace
eligibility = exp(-dt / tau_eligibility) * eligibility + delta_eligibility
pre_trace += pre_spike
post_trace += post_spike
```

乘積是逐突觸外積。pre/post trace 的形狀分別為 `(batch, pre_units)`、`(batch, post_units)`；eligibility 形狀為 `(batch, pre_units, post_units)`，與先前每個誤差神經元一個值的 error trace 不同。

本規則選擇：pre 先、post 後形成正增量；post 先、pre 後形成負增量；間隔越大，配對效果越小。當步先衰減過去 trace 並計算配對，再加入當步 spike，因此同一時間格的兩個新事件不互相配對。這是此實作的明確時序約定。

`modulated_update(modulator, learning_rate)` 回傳 `learning_rate * mean_batch(eligibility * modulator)`，可接每個 postsynaptic 單元的局部誤差調制，但不自行修改權重。若每步採樣並積分更新，呼叫端還需定義 dt 與學習率的尺度，不能無條件重複套用而宣稱時間步無關。

這是可測試的三因素學習律基礎，尚未選定或驗證如何把 PC 誤差接成調制項，也尚未取代 `AllSpikingPC` 的 ReLU 與 trace 外積規則。既有分類成績不能拿來當作 STDP 訓練的成績。純 pair-STDP 沒有指定分類目標；誤差調制的 STDP 也不因此自動等價於 PC 梯度。

新增 6 項測試驗證先後順序的 LTP／LTD、時間間隔、同格配對約定、延遲調制與逐突觸 eligibility。全套 36 項測試通過。

## 目前實驗：IF-only + 誤差調制 pair-STDP

`stdp_pc.py` 將 `PairSTDP` 接回網路，原本含 ReLU 的 `AllSpikingPC` 保留作為不同算法的對照。新版本不呼叫 ReLU、ReLU 導數、連續 MLP forward 或 BP；非線性來自單向放電的 IF 神經元。

```powershell
uv run python archive/early_spiking/train_all_spiking.py --stdp
uv run python -m unittest discover -s archive/early_spiking -v
```

### 神經動態

- 表徵神經元只發非負 spike。負電流可降低電位，但不會被改編成負值表徵 spike。
- 目標透過 IF 放電形成輸出 trace；輸入亦由 IF 編碼。推論時不供應目標。
- 層間預測是 `pre_activity_trace @ weight + bias` 的線性電流，不再套代數 ReLU。
- 誤差比較表徵 trace 與線性預測電流，經正／負 IF 與 error trace 傳遞。
- 隱藏層訓練電流仍為 `own_activity_trace - own_error_trace + feedback`；feedback 使用下一層 error trace 與轉置權重，沒有導數門控。
- 這是明確指定的啟發式 IF 動態，並非證明過的 PC 梯度流。表徵在抑制電流下可能不放電，所以也不能假設它與先前有號表徵的動態相同。

### 三因素可塑性

每一層的 pre/post 放電依實際時序更新 `PairSTDP`。突觸 eligibility 由配對累積並衰減，而非直接用 pre activity trace 取代：

```text
E_ij <- decayed eligibility + pair_STDP(pre_spike_i, post_spike_j)
proposed_delta_W_ij = learning_rate * mean_batch(E_ij * local_error_trace_j)
```

在 burn-in 後逐步取樣此 proposed update，對呈現時間的取樣點取平均，呈現結束後才更新一次權重。這是平均更新量的學習率約定，不是連續時間積分；改 dt、呈現長度或配對時間常數可能改變學習強度，沒有時間步不變保證。

- 調制項為 `representation_trace - linear_prediction` 所編碼的局部 error trace，符號依此約定。
- 正 eligibility 搭配負調制仍會導致權重下降；不是固定「pre 先就永遠增強」。
- bias 視為額外一個每步都發 spike 的虛擬 pre 單元，亦走相同 eligibility 與調制規則；這是工程約定，不宣稱生物實現。
- 預設 A_plus=A_minus=1、tau_pre=tau_post=0.02、tau_eligibility=0.1；可用 CLI 指定。
- 目標夾住時，非目標類別可能沒有 post spike；這些突觸的 eligibility 因而可能為零，局部誤差不保證能對每條連結產生修正。沒有額外補入 BP 或 pre×error 的旁路。
- 這是**誤差調制 STDP**，不是純無監督 STDP，也不代表已證明對 PC 目標正確作梯度下降。

### Eligibility 記憶體

每層持有 `(batch, pre_units + 1, post_units)` 的 float64 eligibility，`+1` 是 bias 單元。`metrics.json` 的 `max_eligibility_bytes` 記錄這些長駐 eligibility 陣列合計大小，**不包含**配對外積、調制乘積等暫存陣列與其他神經狀態，因此不是峰值記憶體。

之後可探索分塊、較小 dtype 或縮減 batch；目前先保留逐突觸、逐樣本的參考形式以檢查時序行為，未宣稱已做記憶體優化。

### 相容性

- 新結果預設保存至 `artifacts/stdp_pc/`，不覆蓋舊原型。
- 驗證與主測試均使用 IF-only 模型的無標籤前饋推論。
- 另外列出的 delta IF 部署分數仍是另一個推論動態；不能和 native trace-current 結果混稱。
- metadata 的 activation 標為 `if_only`；要求 ReLU checkpoint 的舊轉換工具不應直接套用它。
- 新測試確認無 ReLU/BP、eligibility 為零不學習、調制輸出為零不學習、表徵不發負 spike，以及推論不配置 eligibility、不修改權重。

### 首次無 ReLU、pair-STDP 接入結果：未成功學會分類

預設設定跑滿 40 epochs，依驗證 loss 選到 epoch 26：驗證準確率 7.22%，原生 IF 測試準確率 6.11%（22/360），同權重 delta IF 測試 6.67%（24/360）。結果保存在 `artifacts/stdp_pc/`。沒有沿用舊版成績，也沒有依測試集調參。

這輪只能確認程式確實執行指定的局部規則，不能宣稱學習規則有效。全套 41 項測試通過不代表分類成功。

針對單筆 one-hot 目標做額外檢查，非目標輸出類別的權重整欄及 bias 更新確實為零：硬夾住目標使該類別沒有 post spike，而 eligibility 為零就無法由誤差調制產生更新。這是已確認的結構性限制，但不是對全部失敗原因的完整歸因；平衡 pair 窗口、IF 動態、誤差符號及調制的配合仍需另行研究。

長駐 eligibility 合計 1,233,920 bytes，約 1.18 MiB（不含暫存及神經狀態）；訓練約 248.72 秒。最大電位積壓約 2.14 個閾值。後續應先釐清教學訊號與 post 活動如何形成有效可塑性，例如研究弱夾制／自由輸出，而不是將這組失敗結果誤解成 STDP 一般不適用。

## 獨立教師與自行放電的輸出（nudged 模式）

為處理硬夾制使非目標輸出沒有 eligibility 的限制，`STDPPC` 新增 `teacher_mode="nudged"`。舊 `hard` 模式保留，不覆蓋其負結果。

```powershell
# 先用驗證集檢查趨勢，不執行測試集
uv run python archive/early_spiking/train_all_spiking.py --stdp --epochs 10 --validation-only --output artifacts/stdp_pc_nudged_pilot
# 重現原本的硬夾制設計時需明確指定
uv run python archive/early_spiking/train_all_spiking.py --stdp --teacher-mode hard --output artifacts/stdp_pc_hard_repeat
```

CLI 的 `--stdp` 目前預設 nudged 模式，`--teacher-gain 0.5`。模型類別的預設仍是 hard，以保留既有呼叫的行為；正式實驗須看 metrics 中的 teacher_mode 設定。

### 改動的規則

- 教師 one-hot 只驅動一個獨立的 IF population，產生 teacher trace。
- 輸出神經元不再由教師直接代替放電，而是由自己的線性預測電流及有限強度的教師 nudging 驅動。
- 輸出誤差改為 `teacher_trace - actual_output_trace`，經正負 IF 與 error trace 形成調制。
- 輸出輸入電流為 `predicted_current + teacher_gain * output_error_trace`。
- STDP 的 post event 取實際輸出神經元的 spike，非教師 spike；錯誤類別因此仍有機會形成 eligibility，接受負誤差調制。
- 隱藏層維持原本的局部差值與誤差回饋動態。尚未證明此組合是某個一致 PC 能量的梯度，也不保證所有 spike 時序都會給出正確更新方向。
- 無標籤推論不建立教師、不使用 teacher_gain，仍為純前饋 IF + trace 電流。
- `--validation-only` 使兩種測試集評估都略過，metrics 的測試結果為 null，另存選模後的驗證結果。

控制小實驗（輸入 0.5、兩個輸出、目標 `[1,0]`）確認：舊 hard 模式的非目標輸出更新為零；nudged 模式下非目標輸出有放電、調制為負，權重更新也確實使其下降，同時提高目標輸出權重。這只是特定測試條件的因果檢查，不代表已學會整個資料集。

### 教師分離的初步結果與 eligibility 符號對照

保持原本雙向 pair-STDP（A_plus=A_minus=1），nudged 模式先跑 10 epochs、只評估驗證集：最低驗證 loss 在 epoch 10，準確率 6.94%；結果存於 `artifacts/stdp_pc_nudged_pilot/`，測試欄位為 null。教師分離解除無法更新的限制，但這輪仍未學成功。

再檢查第一批 64 筆訓練資料、原始隨機權重：在 burn-in 後被取樣、eligibility 非零且調制絕對值大於 0.02 的突觸項中，約 55% 的 eligibility 為負（此統計包括 bias、跨時間取樣，不是獨立突觸的永久比例）。因此負誤差可能乘上負 eligibility 而增加權重；不能假設「有負誤差就必然抑制錯誤輸出」。

為檢查這點，增加一個**因果 eligibility 三因素規則**的受控實驗：使用 `--a-minus 0`，保留 pre-before-post 的正 eligibility，再讓局部誤差符號決定增強／減弱。這不是完整雙向 pair-STDP，也不代表證明 eligibility 應一律非負。

```powershell
uv run python archive/early_spiking/train_all_spiking.py --stdp --a-minus 0 --epochs 10 --validation-only --output artifacts/stdp_pc_causal_pilot
```

這一比較保持資料、初始化、教師增益、其他時間常數與訓練預算相同，未依測試集調整。

### 因果 eligibility 的 10-epoch 驗證對照

同一批資料、初始化、其他參數與 10 epochs：

| 學習規則 | 最佳驗證準確率（依最低驗證 loss 選模） |
| --- | --- |
| nudged 教師 + 雙向 pair-STDP，A_minus=1 | 6.94% |
| nudged 教師 + 因果 eligibility，A_minus=0 | 73.06% |

因果版本第 5 epoch 為 61.39%，第 10 epoch 為 73.06%。結果存於 `artifacts/stdp_pc_causal_pilot/`，這兩次 pilot 都未評估測試集。

這是針對此設定的受控觀察，支持繼續檢查 eligibility 符號與調制的配合，不證明雙向 STDP 一般無效，也不代表 A_minus=0 普遍最優。因果版本的 eligibility 非負，權重的 LTP／LTD 由局部誤差調制符號決定；反因果事件不再單獨產生負 eligibility，所以不能稱為完整的雙向 pair-STDP。

後續固定同一設定跑 40 epochs，保存至 `artifacts/stdp_pc_causal/`，仍採 `--validation-only`；沒有為追逐測試分數而調參。

```powershell
uv run python archive/early_spiking/train_all_spiking.py --stdp --a-minus 0 --validation-only --output artifacts/stdp_pc_causal
```

### 因果三因素版本：40 epochs 結果與剩餘限制

固定同一設定完成 40 epochs，最低原生 IF 驗證 loss 出現在 epoch 40，驗證準確率 **90.83%（327/360）**，loss 約 0.16936。初始權重與 10-epoch pilot 完全一致，兩層權重和 bias 均有更新。測試集未評估，`native_if_test` 與 `delta_if_test_accuracy` 均為 null；不能把 90.83% 稱為測試成績。

結果與權重存於 `artifacts/stdp_pc_causal/`，訓練約 260.42 秒。設定為 nudged 教師、teacher gain 0.5、A_plus=1、A_minus=0，其餘參數沿用 pilot。

**重要限制**：最大剩餘電位積壓約 62.29 個閾值，表示訓練中曾遇到相當明顯的單步放電速率上限；這不是正常的不足一個閾值的量化餘量。尚未定位是哪一層、何時及多少單元積壓，不能因驗證準確率提高就認為動態已經穩定。下一步應量化積壓分布、輸入電流與時間尺度，再用訓練／驗證資料檢查修正，暫不碰最終測試。

公開 `STDPPC.predict()` 已明確走原生 IF 推論；`forward()` 與 `loss_and_gradients()` 不允許意外落回繼承的 ReLU MLP／BP。全套 44 項測試通過。

目前可重現有進展的候選設定需明確指定 `--a-minus 0`，不能省略成仍採雙向 pair-STDP 預設值的 `--stdp`：

```powershell
uv run python archive/early_spiking/train_all_spiking.py --stdp --teacher-mode nudged --a-minus 0 --validation-only --output artifacts/stdp_pc_causal
```

## 文獻核對與路線修正（2026-11-26）

以上 IF／STDP 分支是本專案自行拼接的探索模型，**不是已發表 spiking PC 方法的忠實重現**。不能用這些分支的困難、準確率或單元測試，推論既有 spiking PC 是否容易實作或是否有效。現在暫停繼續調整這套自訂配方，先建立文獻基準。

已核對的原始來源：

1. [PC-SNN：Predictive Coding-based Local Hebbian Plasticity Learning in Spiking Neural Networks](https://arxiv.org/html/2211.15386v3)。分類支線採無 leak IF、加權脈衝累積及首次放電時間編碼，直接符合原本 IF／瞬時突觸的部分需求。但訓練會推論 firing-time 變數，使用明確的時序敏感度近似與因果遮罩；不是本專案的 rate／pair-STDP 規則，也不是「完全不用任何局部導數」。目前未確認其對應版本的作者程式碼。
2. [Spiking Neural Predictive Coding for Continually Learning from Data Streams](https://arxiv.org/html/1908.08655v3)。採 LIF、spike trace 與誤差回饋；式 (7) 的 ST-LRA 更新使用局部誤差乘 spike。原文另將 STDP 列為可結合的選項，並未要求先建立本專案這種 pair-STDP eligibility。其誤差表示、回饋及輸出模型仍須逐式核對，不能只因名稱 spiking 就宣稱全部變數或訊號都是二值。
3. [Predictive coding with spiking neurons and feedforward gist signaling（2024）](https://pmc.ncbi.nlm.nih.gov/articles/PMC11045951/)。採 AdEx 神經元、正負誤差群與 gist 通路，主要示範無監督生成／影像重建，與我們的監督式 IF MLP 不同。
4. [Difference Predictive Coding，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/aa31dc84098add7dd2ffdd20646f2043-Paper-Conference.pdf)。使用差分三值事件傳輸，但附錄 7.2 明確保留 ReLU 導數遮罩；不符合這次「不借 ReLU 導數」的要求，不能只因稱為 spike-native 就直接選用。

作者相關軟體已確認有 [NACLab/ngc-learn](https://github.com/NACLab/ngc-learn) 與 [ngc-museum](https://github.com/NACLab/ngc-museum)，但尚未確認其中哪一個特定版本／目錄能直接重現上述指定論文；不能將框架連結當成已驗證的復現程式。

下一個基準應先逐式重現一篇：若優先保留無 leak IF 與加權瞬時脈衝，先對照 PC-SNN 的分類支線；若優先保留連續時間的 spike trace 與局部事件學習，則對照 SpNCN。先固定神經元、編碼、誤差定義、教師條件與論文學習律，再討論替換成 STDP 或修改神經元；不把不同論文的元件當成已證明可任意交換。
