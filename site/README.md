# 結果頁

比賽當晚的結果網頁。Orin 評測，筆電在同一個區網裡顯示結果，不需要後端，也不需要外部主機。

## 當晚流程

1. **Orin（評測機）**：在 repo 根目錄，每份提交跑一次

   ```bash
   uv run --offline python judge.py submissions/<名字> --runs 3
   ```

   `judge.py` 會把結果寫進 `artifacts/judge/<名字>/judge.json`（通過、失敗都會寫），再自動執行 `site/collect.py`，更新 `site/results.json`。

2. **筆電**：在 repo 根目錄跑

   ```bash
   python3 site/serve.py --orin LabOrinWiFi
   ```

   它每 30 秒用 `scp` 從 Orin 拿一次 `results.json`，用筆電既有的 SSH 金鑰和 `~/.ssh/config`；拿不到就保留上一份。網頁開在 8000 埠，啟動時會印出區網網址，投影機和同一個 Wi-Fi 的手機都能開。Orin 上的 repo 不在 `~/PC-SNN-challenge` 的話，用 `--repo` 指定。

網頁每 30 秒重新讀一次結果，所以評完一份，最多約一分鐘就會出現。Orin 本身不提供網頁，評測時它上面不會多跑任何東西。

## 時間花在哪裡

評測只量總時間。各階段的時間要另外跑 `site/profile.py`，每份提交跑一次，不影響計時：

```bash
python3 site/profile.py submissions/<名字>           # C、Rust 等 CPU 程式，用 samply
python3 site/profile.py submissions/<名字> --nsys    # CUDA 程式，用 Nsight Systems
python3 site/collect.py                              # 把結果併進 results.json
```

- **CPU 程式**：複製一份、加上除錯資訊重新建置（最佳化旗標照提交者的），用 samply 錄一次執行，再用 `llvm-symbolizer`（沒有就用 `addr2line`）把每個樣本對到函式和行號，內聯的程式碼也算得出來。需要 samply，以及 `sudo sysctl kernel.perf_event_paranoid=1`（重開機會還原）。數字是所有執行緒加總的 CPU 時間。
- **CUDA 程式**：用 `nsys` 記一次執行，得到每個 kernel 的 GPU 時間，以及第一次 launch kernel 之前所有 CUDA 呼叫的時間（建立 context、配置記憶體、載入 module）。後者在牆鐘時間圖裡畫成灰色的「GPU 啟動」。JetPack 已附 `nsys`，不需要改核心設定。
- **wgpu 程式**（主辦的 GPU 版）：不用另外分析。評測時設 `PCSNN_GPU_INFO=1`，`judge.py` 會從計時那幾次的輸出讀出 GPU 啟動時間，例如 `PCSNN_DEVICE=gpu PCSNN_GPU_INFO=1 uv run --offline python judge.py <資料夾> --runs 3 --name organizer-rust-gpu`。
- **規則**：哪個函式、哪幾行或哪個 kernel 算哪個階段，寫在 `stage-map.json`；沒寫到的算「其他」，其他函式庫和作業系統核心算「系統與函式庫」。`profile.py` 會印出前 15 個熱點和它們被分到的階段，照著補規則即可。原始碼的行號改了，規則也要跟著改。
- 結果存在 `stages.json`（不進 git），`collect.py` 會把它附到同名的結果上。

## 檔案

- **`entries.json`**（手動維護）：每份提交的顯示名稱、語言、平行方式、用了哪些招和一句說明，名稱要跟 `submissions/` 底下的資料夾相同；`kind` 是 `reference`（參考版）或 `organizer`（主辦的版本）的不排名。這個檔也定義招式清單和「時間花在哪裡」的階段。加速倍數以 `baseline` 那份提交在評測機上的中位數為準，它還沒評測時用 `baseline_seconds`。
- **`stage-map.json`**（手動維護）：`profile.py` 把函式、行號和 kernel 分到各階段的規則。
- **`stages.json`**：`profile.py` 寫的各階段時間，不進 git。沒有資料的提交就不出現在「時間花在哪裡」那張圖裡。
- **`results.json`**：由 `collect.py` 產生，不進 git。
- **`index.html`、`style.css`、`app.js`**：網頁本身，不需建置，也不載入任何外部資源。網址加 `#intro` 直接打開「PC-SNN 是什麼」分頁，例如投影時先介紹再看成績。
- **`intro.js`**：「PC-SNN 是什麼」分頁的示範：IF 神經元、數字變成脈衝、一條突觸怎麼學。
- **`pcsnn.js`、`model.json`**：在瀏覽器裡跑的網路（`causal_pc.py` 一個樣本的訓練步驟，逐步照搬）和比賽的初始權重，外加驗證集裡的十張數字。`test_site.py` 用 Node 檢查它跟 Python 參考版的梯度一致。
- **`collect.py`、`serve.py`、`profile.py`**：只用 Python 標準函式庫，Orin 和筆電的系統 Python 都能跑。

## 在本機預覽

```bash
python3 judge.py submissions/reference-lua   # 先產生一筆結果
python3 site/serve.py                        # 不加 --orin：直接顯示 site/ 裡的結果
```

再開 <http://localhost:8000/>。
