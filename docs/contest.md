# 團輔速度賽：把因果 PC-SNN 跑快

給你一個會用脈衝辨識手寫數字的網路。你的任務是**從指定的初始權重開始，用同一套學習規則訓練 100 輪，並讓整段程式跑得更快**。正確性及格才進速度榜，準確率超過門檻不加分。

- 提交截止與揭榜：2026 年 12 月 3 日（四）18:00，生二 B1 交誼廳。
- 普通 MLP 和連續 PC 是教學對照。競賽的參考程式是 [causal_pc.py](../causal_pc.py)，[數學筆記](causal_pc_math.md) 詳列 IF、誤差、eligibility 和回饋更新。第一次接觸的話，先讀[圖解教學](tutorial.zh.md)（[English](tutorial.en.md)）。

## 拿到什麼

固定訓練檔 [inputs.npz](../artifacts/contest/inputs.npz) 存了下面的陣列。參考程式使用 float64。下標從 0 開始，像素順序是 8×8 影像逐列展平。權重的第一維是突觸前單元，第二維是突觸後單元。

| 鍵 | 形狀 | 用途 |
| --- | --- | --- |
| `x_train`、`y_train` | `(1077,64)`、`(1077,)` | 已除以 16 的像素、整數標籤 0–9 |
| `x_val`、`y_val` | `(360,64)`、`(360,)` | 公開驗證資料，只用於評估 |
| `epoch_order` | `(100,1077)` | 每個 epoch 的訓練索引 |
| `weight_0`、`bias_0` | `(64,32)`、`(32,)` | 輸入到隱藏層的初始參數 |
| `weight_1`、`bias_1` | `(32,10)`、`(10,)` | 隱藏到輸出層的初始參數 |

每列 `epoch_order` 從頭切成 64 筆一批；最後一批有 53 筆。每輪 17 次權重更新，共 1,700 次。索引指向 `x_train` 和 `y_train` 的列。直接載入參數和順序，不用在不同框架裡重建亂數。

### 純文字版

不想處理 `.npz` 的語言（例如 C）可以改讀同名的純文字檔 [inputs.txt](../artifacts/contest/inputs.txt) 和 [check.txt](../artifacts/contest/check.txt)，數值與 `.npz` 逐位元相同。每個陣列先一行標頭「名稱 維度…」（純量只有名稱），接著是數值，每行一列；數值之間用空白或換行分隔都可以。浮點數用能精確讀回同一個 double 的最短寫法，整數照寫。`inputs.txt` 的順序是 `x_train`、`y_train`、`x_val`、`y_val`、`epoch_order`、`weight_0`、`weight_1`、`bias_0`、`bias_1`。

```text
x_train 1077 64
0.0 0.0625 0.4375 0.8125 1.0 0.6875 0.0 0.0 0.0 0.6875 1.0 …
…
y_train 1077
6 7 1 …
```

C 可以這樣讀一個陣列，再用同樣的格式寫輸出：

```c
char header[256];
fscanf(f, " %255[^\n]", header);              // 標頭，例如 "x_train 1077 64"
for (long i = 0; i < 1077 * 64; i++)
    fscanf(f, "%lf", &x_train[i]);            // 整數陣列用 "%ld"

fprintf(out, "weight_0 64 32\n");
for (long i = 0; i < 64 * 32; i++)
    fprintf(out, "%.17g%c", w0[i], i % 32 == 31 ? '\n' : ' ');
```

## 哪些行為要一致

每筆輸入跑 **32 步**，時間索引為 0–31。每批起始時重置膜電位、誤差 trace、eligibility 和回饋。一批內共用同一組權重，跑完整批才用學習率 **1.0** 做一次 SGD。

1. **前向放電。** 輸入 IF 每步加入 `0.5 * x` 電荷。所有 IF 的閾值都是 1、無漏電，每步最多一顆 spike。重置前電位達到或超過閾值就放電，扣掉 1 後保留剩餘電荷。訓練時，隱藏預測和隱藏表徵有各自的膜電位；表徵多接一項回饋。輸出讀隱藏表徵的 spike。
2. **教師與誤差。** 正確類別在索引 `3, 7, …, 31` 的步送一顆教師 spike。其他類別和其他時間都為零。隱藏誤差是「表徵 − 預測」，輸出誤差是「教師 − 輸出 spike」；兩者都用 `alpha = 1 - exp(-1/2)` 做低通。
3. **下一步的隱藏回饋。** 用本步的輸出誤差乘以輸出 IF 的 surrogate 斜率，再乘**當前前向權重的轉置**。回饋電荷是 `clip(8 * message - 0.25 * hidden_error, -0.5, 0.5)`，從下一步加入隱藏表徵。第一步回饋為零。
4. **Eligibility 和權重更新。** Surrogate 使用重置前電位 `u`：`g = 0.5 / (1 + abs(u - 1) / 0.5)^2`。每條突觸都累積膜電位與預測 trace 的敏感度，包含重置的影響。對每一層，權重梯度是該層 `-error * eligibility` 的總和，再除以（該批實際樣本數 × 32）；bias 等同突觸前輸入固定為 1。詳細遞推式見[數學筆記第 3、4 節](causal_pc_math.md#eligibility)。
5. **自由推論。** 驗證時關掉教師與回饋，只跑一條前饋 IF 鏈。輸出最大的 32 步總放電數所對應的類別，平手時取最小類別編號，包含全靜默的情況。

## 可以怎麼加速

可用 AI 寫程式、查資料和討論，提交者須能講清楚自己的實作。語言、套件、CPU/GPU、執行緒、JIT、自訂 kernel 和記憶體排法都開放。可以合併計算、重用同一次執行內算出的值，以及調整浮點精度，但須通過驗收。

用參考公式自行實作核心訓練。autograd、拿 BP 當更新、預訓練權重、跳過指定的訓練步驟、把答案或輸入相關的預計算跨次存好，都不列入比賽。可用任意框架的數值運算功能。

算出同一個梯度的等價做法都可以，即使不是因果的：例如一批的 32 步前向跑完之後，再倒過來整理梯度，不逐步維護每條突觸的 eligibility。這跟「拿 BP 當更新」不同，梯度仍是參考公式的局部梯度，只是換個順序算。這類做法要先存下整段時間的活動，所以只適用於這個比賽，不能搬到需要即時學習的神經形態晶片上。

## 驗收與排行榜

- **小測資先對答案。** `check.npz` 附有一組逐步 IF 與 eligibility 的中間結果，以及小網路做完一個 batch 的 PC energy、更新後參數和自由放電數。浮點值容差 `atol=1e-5, rtol=1e-4`，整數放電結果須完全一致；float32 實作已實測可以通過。**小測資必須呼叫跟完整訓練同一份程式碼**，不要另外寫一份只用來應付驗收的版本。唯一的例外是四步 eligibility 案例：如果你的完整訓練不逐步算 eligibility，這個案例可以另寫一段逐步的程式；小網路案例仍須走完整訓練的程式碼。
- **完整任務看學習成效。** 公開驗證門檻為 **90.00%（324/360）**，以及有限值的已訓練參數。以第 100 輪完成後的權重驗收：主辦用你交的權重，以參考程式的自由推論自己算準確率，你輸出的 `predictions` 只做格式檢查。即使中途已達 90%，也必須跑完全部 100 輪；提交的結果須來自最後一次更新。小測資和更新規則也必須符合，單靠準確率過門檻不算通過。 NumPy 參考版跑完 100 輪，在評測用的 Orin 上為 **93.89%（338/360）**，在 x86 桌機上為 93.06%（335/360）。同一套規則只要浮點運算順序不同，100 輪後就會分岔：換機器或函式庫就可能差幾題，我們用另一份獨立實作得到 342/360，改用 float32 得到 337/360，都屬正常。
- **排行榜只排冷啟動時間。** 評測機是實驗室的 Jetson Orin Nano，連跑三次取中位數，每次上限 30 分鐘。由評測程式從外部量整條 `run.sh` 的牆鐘時間：程序啟動、必要編譯/JIT、初始化、讀檔、裝置搬移、預計算、訓練、驗證推論、裝置同步和寫出結果都算在內。輸入檔 `.npz` 約 1.6 MB、`.txt` 約 0.9 MB，用哪一種都行，讀寫時間都算在內；計時的指令裡請勿畫圖。不另設暖機榜。

評測用的程式是 [judge.py](../judge.py)。提交前請在專案根目錄用它跑一次自己的資料夾：

```powershell
uv run --offline python judge.py submissions/<你的名字>
```

它照下方「評測機與流程」的步驟建置、對小測資、計時跑一次 `run.sh` 並驗收，列出每個不合格的項目；全部通過時印出 `PASS` 和耗時。主辦在 Orin 上加 `--runs 3` 正式計時。

在 Windows 上，`judge.py` 一律用 Git for Windows 附的 Git Bash 執行腳本，即使 PowerShell 先找到的 `bash` 是 WSL 的也一樣，所以你的腳本要能在 Git Bash 裡跑。裝了 Git 就有 Git Bash，不用另外安裝。用 WSL 開發的人，請在 WSL 裡面跑 `judge.py`。

### 小測資欄位

[check.npz](../artifacts/contest/check.npz) 的兩組案例各自從零狀態開始。

| 案例 | 讀取欄位 | 要比對的答案 |
| --- | --- | --- |
| 四步 IF 與 eligibility | `charge`、`pre`、`error`，皆為 `(4,2)`，第一維是時間 | `spikes` 和 `voltage` 為 `(4,2)`，分別是當步放電與重置後電位；`eligibility` 為 `(4,3,2)`；`gradient_sum` 為 `(3,2)` |
| 三筆樣本的一次 SGD | `small_x`、`small_y`、加上 `weight_0`、`bias_0`、`weight_1`、`bias_1`，是獨立的 3→2→2 初始網路 | `small_energy` 是訓練該批時回報的能量；`updated_*` 是更新後的各參數；`small_counts` 是用更新後參數對這三筆做自由推論的放電數，形狀 `(3,2)` |

四步案例中，`charge` 直接餵給 IF，`pre` 和 `error` 直接餵給 eligibility 遞推。Eligibility 的第 3 個輸入是 bias；`gradient_sum` 是四步的 `-error * eligibility` 加總，尚未做平均。小網路案例則照競賽完整跑 32 步，梯度除以 3×32 後，才用學習率 1.0 更新一次。

## 怎麼交

對這個 repo 開 pull request，新增一個資料夾 `submissions/<你的名字>/`。不用 GitHub 的人，把同樣結構的資料夾壓成 zip 寄到 <chen_fu_yeh@lolab-nthu.org>，由主辦代為放進來。提交即表示同意以本 repo 的 [MIT 授權](../LICENSE) 公開你的程式碼。格式範例是 [submissions/reference/](../submissions/reference/)：NumPy 參考版包成提交格式，也是排行榜的基準時間。想用純文字檔、從原始碼建置的話，可以參考 [submissions/reference-lua/](../submissions/reference-lua/)：用純 Lua 重寫，`build.sh` 從原始碼建置 LuaJIT。兩份參考提交都不參加排名。

```text
submissions/<你的名字>/
├── README.md   # 必填：語言、套件與版本、優化思路（揭榜時講得出來就好）
├── build.sh    # 選填：在這個資料夾內從原始碼建置，例如 uv sync、make、cargo build --release
├── check.sh    # 必填：bash check.sh <check.npz> <check_out.npz>
└── run.sh      # 必填：bash run.sh <inputs.npz> <result.npz>
```

- **`run.sh`** 讀 `inputs.npz`，寫出 `result.npz`，包含 `weight_0`、`bias_0`、`weight_1`、`bias_1` 和 `predictions`。前四個是訓練 100 輪的最終參數，`predictions` 是按 `x_val` 原順序排列的整數類別，形狀 `(360,)`。
- **`check.sh`** 讀 `check.npz`，寫出同名欄位的答案：四步案例的 `spikes`、`voltage`、`eligibility`、`gradient_sum`，以及小網路案例的 `small_energy`、`updated_weight_0`、`updated_bias_0`、`updated_weight_1`、`updated_bias_1`、`small_counts`。
- **純文字輸出**：兩支腳本收到的路徑都以 `.npz` 結尾。要用純文字，就把副檔名換成 `.txt` 來讀（bash 寫成 `"${1%.npz}.txt"`），輸出也照上面「純文字版」的格式寫到 `"${2%.npz}.txt"`。兩種輸出只能擇一。`predictions`、`spikes`、`small_counts` 要寫成整數。
- **建置規則**：不收預先編譯好的二進位檔，一律由 `build.sh` 在評測機上從原始碼建置。依賴只能裝在自己的資料夾裡（例如局部 `.venv`、cargo 的 target），不能用 `sudo`，也不能寫系統目錄。`build.sh` 不可讀 `inputs.npz` 或 `inputs.txt`，也不可把任何預計算存起來給之後的執行用。

### 評測機與流程

評測機是實驗室的 **Jetson Orin Nano Super 開發套件**（aarch64、6 核 CPU、約 7.4 GiB 記憶體由 CPU 與 GPU 共用），用非 root 帳號執行，評測前以 `nvpmodel` 設為 15W 模式，再用 `jetson_clocks` 鎖定時脈（CPU 1.4976 GHz、GPU 612 MHz）。需要其他系統套件的人，請在 12 月 1 日（二）18:00 前向主辦提出。

| 項目 | 版本 |
| --- | --- |
| 系統 | JetPack 6.2.3（L4T R36.5.2）、Ubuntu 22.04.5、核心 5.15.199-tegra |
| CUDA Toolkit（`nvcc`） | 12.6.68 |
| 系統 Python | 3.10.12；專案需要 3.13 以上，請用 `uv` 取得 |
| `uv` | 0.13.10 |
| `gcc`／`g++` | 11.4.0 |
| `clang` | 14.0.0 |
| `cmake` | 3.22.1 |
| `rustc`／`cargo` | 1.95.0 |

NumPy 參考版在上述評測設定下（`uv` 0.13.10、Python 3.15.2、NumPy 2.5.5）冷啟動三次為 182.0、180.6、178.4 秒，中位數約 3 分鐘，驗證準確率三次皆為 93.89%（338/360）。在 Orin 上重新產生的 `inputs.npz` 和 `check.npz` 與 repo 裡的版本逐位元相同。

`judge.py` 在你的資料夾裡以一般的 `bash`（不是登入 shell，不讀 `~/.profile` 等啟動檔）依序執行各腳本。`PATH` 前面會加上 `~/.local/bin`（`uv`）、`~/.cargo/bin` 和 `/usr/local/cuda/bin`（`nvcc`）；其他環境變數請在腳本裡自己設定。

1. **建置**（不計時、可連網）：有 `build.sh` 就執行一次，上限 30 分鐘。
2. **小測資**（不計時）：執行 `check.sh`，照上面的容差比對。沒通過就不進排行榜。
3. **計時**：執行 `run.sh` 三次，每次上限 30 分鐘，取牆鐘時間的中位數，精確到毫秒。
4. **驗收**：三次輸出都要有正確形狀與有限值，且參考程式以你的權重做自由推論的準確率達門檻。

想看參考版的速度和結果，可在專案根目錄跑（Orin 上約 3 分鐘）：

```powershell
uv run --offline python contest.py run artifacts/contest/inputs.npz artifacts/contest/reference_result.npz
```
