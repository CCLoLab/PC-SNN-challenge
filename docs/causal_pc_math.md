---
title: "因果版 PC-SNN 的數學"
lang: zh-Hant
---

這份筆記對照 [causal_pc.py](../causal_pc.py) 的單向時間掃描版本。若要拆掉 **weight transport**，要改的是[輸出誤差回到隱藏層的那一行](#weight-transport)。前向 IF、局部目標函數和兩層的 eligibility 都有各自的公式。

<a id="neurons"></a>

## 1. 神經元與前向訊號

時間 $`t=0,\ldots,T-1`$ 以離散步計算。$`v_t`$ 是上一步重置後留下的膜電位，$`q_t`$ 是這一步加進去的電荷，$`u_t`$ 是重置前的電位。每顆 IF 神經元都做：

```math
u_t = v_t + q_t,\qquad
s_t = \mathbf{1}[u_t \geq \theta],\qquad
v_{t+1} = u_t - \theta s_t.
```

$`\theta=1`$，初始電位為零。膜電位不漏電，每步最多放一顆 spike。重置是扣掉一個閾值，因此超出的電荷會留下。$`q_t`$ 已經是電荷，這裡沒有再乘時間步長。

每筆樣本寫成一個橫排（row vector），權重矩陣放在右側。$`W_1`$ 是輸入到隱藏層的權重，形狀為 $`64\times32`$；$`W_2`$ 是隱藏到輸出的權重，形狀為 $`32\times10`$。訓練時有以下訊號：

| 訊號 | 電荷或活動 | 角色 |
|:--|:--|:--|
| 輸入 spike $`a_t`$ | 持續把 $`0.5x`$ 送入輸入 IF | 較亮的像素更常放電 |
| 隱藏預測 $`\hat h_t`$ | $`q_t^h=a_t W_1+b_1`$ | 預測輸入會引起的隱藏放電 |
| 隱藏表徵 $`h_t`$ | $`q_t^h+f_t`$ | 用另一組 IF 容納回饋，實際把 spike 送往輸出 |
| 輸出預測 $`\hat y_t`$ | $`q_t^y=h_t W_2+b_2`$ | 由當下的隱藏放電預測輸出 |
| 教師活動 $`y_t`$ | $`t\bmod4=3`$ 時送 one-hot，其餘時間全零 | 固定正確類別的目標序列 |

兩組隱藏 IF 各有自己的膜電位。初始回饋 $`f_0=0`$。驗證時只跑自由前向的 IF 鏈，拿各輸出單元在 $`T=32`$ 步內的放電總數做分類。

<a id="objective"></a>

## 2. 預測誤差與目標函數

$`\alpha=1-\exp(-1/2)`$ 是目前實作的低通係數。先做活動差，再濾成誤差 trace：

```math
\begin{aligned}
e_t^h &=(1-\alpha)e_{t-1}^h+\alpha(h_t-\hat h_t),
\\ e_t^y &=(1-\alpha)e_{t-1}^y+\alpha(y_t-\hat y_t).
\end{aligned}
```

兩條 trace 都從零開始。因為濾波是線性的，先做差再濾，等於先分別濾波再做差。batch 大小為 $`N`$，程式回報的 PC energy 為：

```math
E = \frac{1}{2NT}\sum_{n=1}^{N}\sum_{t=0}^{T-1}
\bigl(\|e_{n,t}^h\|_2^2+\|e_{n,t}^y\|_2^2\bigr).
```

每層只用自己的誤差算權重更新。加總後的 $`E`$ 僅供記錄及數值檢查。權重更新把當次產生的表徵、回饋和教師序列視為給定，取各層預測項的局部偏導。若要對整個閉環系統取總導數，還會有「權重改變 → 回饋和表徵跟著變 → 其他誤差改變」的項。此處的局部偏導只涵蓋表中的預測路徑。

<a id="eligibility"></a>

## 3. Surrogate 斜率與 eligibility

前向放電由硬閾值決定。計算偏導時，用重置前的膜電位 $`u_{j,t}`$ 算閾值附近的近似斜率：

```math
g_{j,t}=\frac{0.5}{(1+|u_{j,t}-\theta|/0.5)^2},
\qquad
\frac{\partial s_{j,t}}{\partial u_{j,t}}\approx g_{j,t}.
```

### 先固定其他東西，只動一條權重

想像把突觸 $`i\to j`$ 的權重從 $`w_{ij}`$ 增加一點點 $`\delta w`$，其他權重、bias 和這次的突觸前活動序列都固定。我們追蹤這個改動對**第 $`j`$ 顆預測神經元**的影響。記號 $`\partial v_{j,t}/\partial w_{ij}`$ 可以讀成「權重每增加一點，這一步開始時的膜電位會跟著變多少」。以下涉及放電的式子都沿用上面的 surrogate 斜率。

**第一步：加電荷。** 把第 $`i`$ 條突觸的貢獻單獨寫出來。$`q^{\mathrm{other}}_{j,t}`$ 包含其他突觸和 bias。

```math
\begin{aligned}
u_{j,t} &= v_{j,t}+a_{i,t}w_{ij}+q^{\mathrm{other}}_{j,t},
\\ d_{ij,t}
&\equiv \frac{\partial u_{j,t}}{\partial w_{ij}}
 = \underbrace{\frac{\partial v_{j,t}}{\partial w_{ij}}}_{p_{ij,t}}
   + a_{i,t}.
\end{aligned}
```

例如這步 $`a_{i,t}=1`$，權重加 $`0.01`$，當步電荷也加 $`0.01`$。如果這步沒收到 spike，$`a_{i,t}=0`$，當步電荷照舊，但舊電位仍可能帶著這條權重先前造成的影響 $`p_{ij,t}`$。初始膜電位固定為零，所以 $`p_{ij,0}=0`$。

**第二步：把電位的變化換成放電傾向。** 鏈式法則在這裡就是兩個變化率相乘：

```math
k_{ij,t}
\;\approx\;
\underbrace{g_{j,t}}_{\text{電位每變一點，放電傾向變多少}}
\underbrace{d_{ij,t}}_{\text{權重每變一點，電位變多少}}.
```

前向輸出依然是 0 或 1。$`k`$ 是學習時用的敏感度，數值可以是小數。

**第三步：微分重置。** 放電會扣掉 $`\theta s_{j,t}`$。因此剛才對電位的影響 $`d`$，要扣掉 surrogate 估計的「因為放電而扣掉更多電壓」的影響：

```math
p_{ij,t+1}
\approx d_{ij,t}-\theta k_{ij,t}
=(1-\theta g_{j,t})d_{ij,t}.
```

這個 $`p_{ij,t+1}`$ 會帶到下一步。所以這步沒有突觸前 spike 時，也可能算出非零的放電敏感度。

**第四步：跟著輸出 trace 濾波。** 令 $`z_{j,t}`$ 為**預測 spike** 的低通 trace。它保留一部分上一時刻的值，再加入當步放電。兩邊逐項對權重微分：

```math
\begin{aligned}
z_{j,t} &=(1-\alpha)z_{j,t-1}+\alpha s_{j,t},
\\ \lambda_{ij,t}
&\equiv\frac{\partial z_{j,t}}{\partial w_{ij}}
\approx (1-\alpha)\lambda_{ij,t-1}+\alpha k_{ij,t}.
\end{aligned}
```

$`\lambda_{ij,t}`$ 就是本實作的 eligibility。每條突觸、每筆樣本各存一份，從零開始。bias 可當成一條輸入恆為 1 的連線。第一層用隱藏**預測** IF 的電位算 $`g`$，第二層用輸出 IF 的電位算 $`g`$。

### 用兩個時間步算一次

取 $`\theta=1`$、$`w_{ij}=0.5`$。第 0 步只有這條突觸送來 spike，重置前電位為 $`0.5`$，所以沒放電。第 1 步由**其他**突觸再送來 $`0.5`$ 的電荷，電位抵達 1 並放電。表中的 $`g`$ 用本程式的函數直接計算。

| 時間步 | 本突觸活動 $`a`$ | 重置前電位 $`u`$ | 斜率 $`g`$ | 加電荷後的敏感度 $`d=p+a`$ | 放電敏感度 $`k=gd`$ | 留給下一步的 $`p=d-k`$ |
|:--|--:|--:|--:|--:|--:|--:|
| 0 | 1 | 0.5 | 0.125 | 1 | 0.125 | 0.875 |
| 1 | 0 | 1.0 | 0.5 | 0.875 | 0.4375 | 0.4375 |

第 1 步這條突觸很安靜，但它在第 0 步送的電荷還影響這次放電。用程式的 $`\alpha\approx0.3935`$，eligibility 從 $`\lambda_0\approx0.0492`$ 增為 $`\lambda_1\approx0.2020`$。這就是晚一拍才出現的誤差，仍然能更新較早有貢獻的突觸的原因。

<a id="weight-update"></a>

## 4. 局部權重梯度與下降

對隱藏層，誤差是「實際表徵減去預測」。對輸出層，誤差是「教師減去預測」。給定這次的表徵和教師活動，$`\partial e_{j,t}/\partial w_{ij}\approx-\lambda_{ij,t}`$。單步的平方誤差是 $`e^2/2`$，它對 $`e`$ 的導數是 $`e`$。乘上誤差對權重的導數 $`-\lambda`$，就得到了每步的權重梯度 $`-e\lambda`$。因此兩層都用同一條公式：

```math
\begin{aligned}
G_{ij} &=-\frac{1}{NT}\sum_{n,t}e_{j,n,t}\lambda_{ij,n,t},
\\ w_{ij} &\leftarrow w_{ij}-\eta G_{ij}.
\end{aligned}
```

例如某個輸出放得不夠，$`e \gt 0`$；若該突觸的 $`\lambda \gt 0`$，局部更新就會加大權重。$`\lambda`$ 已包含 IF 重置和 trace 的時間效應。固定活動與相同的 surrogate 斜率時，這個往前累積的局部梯度與倒序掃描同一層的結果一致。實驗中權重在一個 batch 的 $`T`$ 步內固定，結束後才用 SGD 套用累積值。

<a id="weight-transport"></a>

## 5. 隱藏膜電位回饋與 weight transport

連續 PC 的隱藏狀態下降，有「減自己的預測誤差」和「沿輸出預測的敏感度修正」兩項。這版借用那個方向，但採用**當步**的 surrogate 斜率做近似，把修正加在**下一步**的隱藏表徵電荷：

```math
m_t^y=e_t^y\odot g_t^y,\qquad
\boxed{
 f_{t+1}=\operatorname{clip}_{[-0.5,\,0.5]}
 \left(\gamma\,m_t^y W_2^\top-0.25\,e_t^h\right).
}
```

$`f_{t+1}`$ 是一筆**電荷**，只用在一個地方：下一步隱藏表徵 IF 的輸入。對照第 1 節，兩組隱藏 IF 在 $`t+1`$ 步收到的電荷是

```math
\underbrace{q^h_{t+1}=a_{t+1}W_1+b_1}_{\text{隱藏預測 }\hat h_{t+1}},\qquad
\underbrace{q^h_{t+1}+f_{t+1}}_{\text{隱藏表徵 }h_{t+1}},\qquad f_0=0 .
```

所以兩組隱藏 IF 唯一的差別就是 $`f`$：沒有回饋時（$`\gamma=0`$），兩者每一步都收到一樣的電荷，放電完全相同，隱藏誤差 $`e^h`$ 恆為零，第一層也就不會更新（見[第 6 節](#verification)的 $`\gamma=0`$ 對照）。$`-0.25\,e^h_t`$ 這一項把表徵往預測拉回一點，避免回饋把表徵推得太遠。

$`\gamma`$ 是 `--feedback-gain`。這裡的 $`m_t^y`$ 直接乘當步的 $`g_t^y`$，沒有對隱藏活動做整窗鬆弛。eligibility 的時間遞推用在**權重更新**，沒有拿來算這條回饋。回饋用帶符號的連續電荷，程式不會回頭改已送出的 spike。

### 讀取轉置權重仍然算局部嗎？

**算，這條式子在連線層級是局部的。** 把矩陣乘法攤開，隱藏單元 $`i`$ 從輸出層收到的訊號是：

```math
(m_t^yW_2^\top)_i
= \sum_{j:\,i\to j} \underbrace{e^y_{j,t}g^y_{j,t}}_{j\text{ 傳來的訊號}}
  \underbrace{(W_2)_{ij}}_{i\to j\text{ 的前向權重}} .
```

每一項只需要一個相鄰輸出單元的訊號和這對單元之間的權重，然後由隱藏單元 $`i`$ 加總。網路是全連接的，所以這裡加總十個輸出單元，但運算的依賴仍在相鄰兩層。

乘同一個權重也有數學理由。當步的前向電荷是 $`q^y_{j,t}=\sum_i h_{i,t}(W_2)_{ij}+(b_2)_j`$，因此把 $`h_{i,t}`$ 當成可微的電荷輸入時，$`\partial q^y_{j,t}/\partial h_{i,t}=(W_2)_{ij}`$。用同一係數把下游訊號加回去，正好對應這段前向映射的敏感度。整條回饋仍是當步近似，因為程式另外用了 surrogate 斜率、當下的 trace 誤差和一步延遲。

**Weight transport 問的是這個係數怎麼取得。** 在 NumPy，用 `W2.T` 就能讓正反兩個方向讀同一份數值。若硬體也讓兩個方向共用同一份參數，這個做法很自然。若把它畫成兩條各自有可塑性的定向突觸，就得解釋反向突觸如何取得前向突觸現在的權重，並在它每次學習後繼續跟上。這是**參數取得與同步的假設**。用獨立的 $`B`$ 是一個可以拿來測的放寬條件，同時也會改變隱藏單元收到的修正方向。

**要拆的是 $`W_2^\top`$。** 目前每條反向連線都即時讀取對應的前向權重。可以改用獨立的 $`B\in\mathbb{R}^{10\times32}`$：

```math
q_t^y=h_t W_2+b_2,\qquad
f_{t+1}=\operatorname{clip}_{[-0.5,\,0.5]}
\left(\gamma\,m_t^y B-0.25\,e_t^h\right).
```

| 程式位置 | 在 $`B`$ 對照中怎麼處理 |
|:--|:--|
| `message = (output_error * output_slope) @ back` | `back` 來自 `feedback_weights()`，可選用當前轉置或固定的 $`B`$ |
| `output.step(hidden_spikes @ w1 + b1)` | 照舊用 $`W_2`$ 產生前向預測 |
| `eligibility[0/1].update(...)` | 保留同樣的 eligibility 和局部偏導公式 |
| 膜電位重置、teacher clamp、batch SGD | 用同樣設定做配對比較 |

若 $`B`$ 固定初始化且之後不跟著 $`W_2`$ 更新，反向路徑就只讀自己的參數。這樣移除的是**精確對稱**；輸出誤差仍會經反向連線送回隱藏層。$`B`$ 改變後，隱藏表徵和誤差也會改變，所以第一層實際學到的權重會不同。可先讓 $`B`$ 在每次更新後仍等於 $`W_2^\top`$，確認重構行為，再拿固定 $`B`$ 做對照，並留意兩路回饋電荷的幅度及裁切比例。

<a id="verification"></a>

## 6. 目前驗證到哪裡

本節數字是 2026-11-27 簡化 `causal_pc.py` 後重跑的。規則沒變，但浮點運算的順序變了，脈衝網路的軌跡會因此分岔，所以和簡化前的數字略有出入。簡化前的版本保留在 git 的第一個 commit。

開關對照中，seed 42 跑 30 epochs，$`\gamma=8`$ 時為 89.17%，$`\gamma=0`$ 時為 72.22%，後者第一層權重完全沒動。共用權重版跑到 60 epochs 為 92.22% 驗證準確率。

固定 $`B`$ 的新對照使用相同資料切分、回饋增益 8、學習率 1.0。每個 seed 內共用相同前向初始權重和批次順序。30 epochs 後的驗證準確率如下。

| 回饋模式 | Seed 42 | Seed 43 |
|:--|--:|--:|
| tied，每次用當前 $`W_2^\top`$ | 89.17% | 90.56% |
| frozen，複製初始 $`W_2^\top`$ 後固定 | 89.44% | 89.17% |
| random，固定的隨機方向，逐隱藏單元對齊初始權重範數 | 86.94% | 78.61% |

凍結轉置與共用權重在第一個 batch 的梯度完全相同，後續凍結的 $`B`$ 保持初始值。這兩個 seed 的結果顯示，保持初始方向就能接近共用權重版。固定隨機方向也能學，但在 30 epochs 時落後。對齊的是初始權重範數，實際回饋電荷和裁切比例仍可能不同。這輪只使用驗證集。

重跑範例：

```powershell
uv run --offline python causal_pc.py --epochs 30 --feedback-gain 8 --feedback-mode frozen
uv run --offline python causal_pc.py --epochs 30 --feedback-gain 8 --feedback-mode random --seed 43
```

[Markdown 原檔](causal_pc_math.md)

