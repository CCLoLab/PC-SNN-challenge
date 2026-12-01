# FlyLUT

以 **C++17** 與 **CUDA Runtime（FP32）** 實作的因果式脈衝預測編碼網路（Causal PC-SNN），採純文字格式（`.txt`）讀寫輸入與輸出陣列。

---

## 環境與建置

| 項目 | 說明 |
| :--- | :--- |
| **語言與標準** | C++17（`g++` 編譯主程式與文字 I/O）＋ CUDA C++17（`nvcc` 編譯單一 GPU 編譯單元） |
| **外部相依套件** | 無（僅使用 C++ 標準函式庫與系統 CUDA Runtime） |
| **輸入／輸出格式** | 純文字 `.txt`（`check.sh` 與 `run.sh` 自動將 `.npz` 參數路徑轉為同名 `.txt`） |
| **`aarch64` 目標架構** | 針對評測機 Jetson Orin Nano Super（CUDA 12.6 / `g++` 11.4）固定編譯原生 `-arch=sm_87` |
| **`x86_64` 目標架構** | 自動偵測當前 GPU 架構；若 `nvcc` 較舊則自動退回支援的 `compute_*` PTX（可用 `CXX`、`NVCC`、`CUDA_ARCH` 覆寫） |

於專案根目錄執行官方評測腳本：

```sh
uv run --offline python judge.py submissions/FlyLUT
```

或在 `submissions/FlyLUT/` 目錄下手動建置與驗證：

```sh
bash build.sh
bash check.sh ../../artifacts/contest/check.npz /tmp/check_out.npz
bash run.sh ../../artifacts/contest/inputs.npz /tmp/result.npz
```

---

## 執行管線總覽

```text
[Host: std::async 讀檔與解析]  ∥  [GPU: init_cuda_device() 初始化]
                              │
                              ▼
             encode_inputs_kernel（即時模擬 32 步 IF）
       產出 64-bit step masks（前向查表）與 32-bit unit masks（反向歸約）
                              │
                              ▼
          CUDA Graph 擷取單輪（17 批）並連續重播 100 輪：
            ├─ build_weight_lut_kernel  : 每批針對當前權重建 4-bit 子集和表
            ├─ forward_reverse_kernel   : 單 warp 32 步前向查表 + 原地反向遞推 r_t
            ├─ gradient_sgd_kernel      : 依脈衝遮罩跳過零脈衝，固定順序歸約並更新權重
            └─ advance_offset_kernel    : 推進 epoch_order 位移至下一輪
                              │
                              ▼
       build_weight_lut_kernel + free_inference_kernel
             單次啟動完成 360 筆驗證樣本自由推論與 argmax
```

---

## 核心優化思路

### 1. 每批動態 4-bit 權重子集和查表（Method of Four Russians）
- 同一 batch 內所有樣本共用同一組前向權重，且神經元脈衝僅為 `0` 或 `1`。
- 每個 batch 開頭由 `build_weight_lut_kernel` 將每 4 個突觸前單元切為一組（不足 4 個補 0），在暫存器內以 11 次加法建出 16 種組合的子集和表（`lut0_` 32 KiB、`lut1_` 5 KiB），供整批樣本透過 L1/L2 快取共用。
- 前向與推論透過 `add_lut4` 搭配 `__ffs` **僅掃描非零 4-bit 分塊**，同時達成子集和合併與稀疏跳過；整個 warp 共用同一組遮罩，無分支發散。

### 2. 反向局部梯度等價遞推
在單一 batch 權重固定下，針對前向產生的 surrogate 斜率 $g_t$ 與誤差 $e_t$，逐步累積的局部梯度 $-\sum_{t=0}^{31} e_t \lambda_t$ 可於 32 步結束後由後往前（$t = 31 \to 0$，$z_{32} = r_{32} = 0$）等價改寫為：

$$z_t = e_t + (1 - \alpha) z_{t+1}, \qquad r_t = \alpha g_t z_t + (1 - g_t) r_{t+1}$$

對突觸前脈衝序列 $a_t \in \{0, 1\}$，局部梯度即簡化為 $-\sum_{t=0}^{31} a_t r_t$（bias 項對應 $a_t \equiv 1$），免除逐突觸逐步維護 eligibility 狀態。

### 3. 前向放電與反向時間遞推融合
- `forward_reverse_kernel` 以**單一 warp 負責一筆樣本**，在暫存器與 warp shuffle 內完成 32 步隱藏層／輸出層放電與回饋計算。
- 32 步的斜率與誤差暫存於 `__shared__` 記憶體（每 block 10.5 KiB），前向迴圈結束後立即原地倒序算出 $r_t$ 寫出，消除額外的反向與轉置 kernel。

### 4. 32-bit 脈衝遮罩稀疏梯度歸約與原地 SGD
- 輸入層與隱藏層每筆樣本在 32 步內的放電紀錄皆壓縮為單一 `uint32_t` 位元遮罩。
- `gradient_sgd_kernel` 為每個突觸前單元配置一個 8-warp block，利用 `__ffs` 僅走訪實際放電的時間步，並以固定樹狀順序歸約後原地執行 SGD 更新。

### 5. CUDA Graph 單輪擷取與 100 輪重播
- 訓練階段將完整 1 輪（17 批建表、前向反向、梯度更新與 `advance_offset_kernel`）擷取為單一 CUDA Graph 並重播 100 次。
- 大幅消除主機端 5,100+ 次 kernel 啟動開銷，且更新順序與逐批執行逐位元一致。

### 6. 冷啟動重疊與低開銷 I/O
- **啟動重疊**：主程式透過 `std::async` 讓大型文字檔讀取解析與 `init_cuda_device()` 背景平行執行，並於腳本預設啟用 `CUDA_MODULE_LOADING=LAZY`。
- **快速文字轉換**：`io.cpp` 先切出單一 token 區間再呼叫 `std::from_chars`（避開 `g++ 11.4` 在長字串緩衝區的額外配置路徑），輸出則以單一預配緩衝區搭配 `std::to_chars` 寫出。
- **單一記憶體池**：所有裝置端緩衝區集中於單一 256-byte 對齊的 `DeviceArena` 一次配置完成。

---

## 競賽規則一致性

- **小測資與正式訓練共用核心程式碼**：`check` 的 `3→2→2` 小網路與 `run` 的 `64→32→10` 完整訓練／推論，皆透過同一套 `Engine` 介面（`upload_parameters`、`encode_training_inputs`、`train_epochs`、`predict`、`download_parameters`）驅動相同的 GPU kernels；四步因果探針則依規則允許之例外由 `eligibility_probe.cuh` 逐步計算。
- **無建置期或跨次預計算**：不在編譯期預建像素脈衝表，每次執行讀入資料後才於 GPU 即時對任意浮點輸入模擬 32 步 `if_step(v, 0.5 * x)`；權重 4-bit LUT 亦於每批更新後動態重算。
- **批次更新與推論平手規則**：嚴格依 `epoch_order` 執行 100 輪 × 17 批共 1,700 次更新（前 16 批 64 筆、末批 53 筆，梯度除以 `n * 32` 後以 `lr = 1.0` 更新）；自由推論取 32 步總放電數最高類別，平手或全靜默皆取最小類別索引。

---

## 原始碼結構

| 檔案 | 職責說明 |
| :--- | :--- |
| `build.sh` / `check.sh` / `run.sh` | 平行編譯腳本與競賽評測入口（`.npz` 轉 `.txt` 路徑並設定執行環境） |
| `src/main.cpp` | `check`／`run` 流程控制，重疊非同步讀檔與 CUDA 裝置初始化 |
| `src/io.hpp`, `src/io.cpp` | 純文字陣列格式解析（`std::from_chars`）與序列化輸出（`std::to_chars`） |
| `src/engine.hpp`, `src/engine.cu` | 256-byte 對齊 `DeviceArena`、CUDA Graph 擷取重播與統一執行介面 |
| `src/neuron.cuh` | 非漏電軟重置 `if_step` 與替代梯度斜率 `surrogate_slope` |
| `src/encode.cuh` | `encode_inputs_kernel`：即時模擬 32 步輸入放電並打包位元遮罩 |
| `src/lut4.cuh` | `build_weight_lut_group` 與 `add_lut4`：4-bit 權重子集和建表與稀疏查表 |
| `src/forward.cuh` | `forward_reverse_kernel`：單 warp 前向放電與 shared memory 反向時間遞推 |
| `src/gradient.cuh` | `gradient_sgd_kernel`：32-bit 脈衝遮罩稀疏梯度歸約與原地權重更新 |
| `src/predict.cuh` | `free_inference_kernel`：單 warp 32 步自由推論與暫存器 shuffle `argmax` |
| `src/eligibility_probe.cuh` | 四步因果 eligibility 探針（對應 `check` 前四項欄位） |
