# 事前登記檔（草稿 v0）

- 狀態：**草稿，尚未鎖定**。作者確認「待作者決定」各項後，打 `prereg-v1` tag 即為時間戳；之後不可修改，只能在 `logs/deviations.md` 新增偏離紀錄。
- 起草日期：2026-12-17（UTC+8）。
- 第 1–4 節的假設、門檻與決策規則照計畫書原文；第 5 節以後標 ⚠ 的是計畫書沒有寫死、由起草者補上的操作定義，需作者確認。

## 1. 研究問題

- RQ1：成功率相近（差距 ≤ 3 個百分點）時，加速前後的失敗類型分布是否不同？
- RQ2：在未加速模型上擬合並設定閾值的監測訊號，直接沿用到加速後的模型，AUROC 與實際覆蓋率是否改變？
- RQ3：如果改變，是分數整體平移，還是排序被打亂？
- RQ4（探索）：不需標籤的重新校正能收回多少覆蓋率？

## 2. 假設與門檻（計畫書原文）

| 編號 | 假設 | 判定門檻 |
|---|---|---|
| P0 前提 | 加速後成功率與原設定相近 | 差距 ≤ 3 個百分點；超過時該加速設定改列為「成功率已變」，另外報告，不進 P1、P2 |
| P1 失敗轉移 | 至少一種加速讓失敗類型分布改變 | 兩個分布的總變異距離 ≥ 0.15，置換檢定 p < 0.05（10,000 次） |
| P2 閾值失準 | 至少一個內建訊號在至少一種加速下覆蓋率失準 | 目標覆蓋 0.90 的閾值，實際覆蓋率偏離 ≥ 0.15，bootstrap 95% 區間不含 0 |
| P2a 排序保留 | 失準主要來自平移 | 同一訊號的 AUROC 變化絕對值 < 0.05 |
| P2b 排序破壞 | 訊號本身受損 | AUROC 下降 ≥ 0.05，區間不含 0 |
| P3（探索） | 無標籤校正有效 | 用 100 個未標記 rollout 做分位數對齊後，覆蓋率回到目標的 ±0.05 內 |

處理檢查：同一觀測下，加速前後動作塊的平均 L2 差距要大於同設定下兩次取樣的差距的 10%；否則該設定記為「無法判讀」，不觸發停損。

## 3. 決策規則（計畫書原文）

| 結果 | 決定 |
|---|---|
| P1 或 P2 至少一個成立，且處理檢查通過 | 做：進入擴寫計畫 |
| P2 成立且 P2a 成立 | 做，論文重心放在校正；需明確說明與 Rank-Preserving 的差異 |
| P2b 成立 | 做，這是最強的結果 |
| 點估計達到門檻的一半以上但區間含 0 | 延長一次：每個設定加 200 個 rollout，只延長一次 |
| P1、P2 都低於門檻的一半，且處理檢查通過、失敗數足夠 | 停：寫一頁負面結果 |
| 處理檢查不過或失敗數不足 | 無法判讀：修正設定後重跑該設定一次；不算停損，也不算通過 |
| 第 1 天發現已有人做過 | 停；若對方只做了監測訊號，評估只剩 P1 是否值得做 |

## 4. 樣本數與統計（計畫書原文）

- A0、A1、A2 各 300 個 rollout。A0 拆成 150 擬合、150 評估。
- 任一設定的評估集失敗數 < 60 時，該設定的 AUROC 結論記為「無法判讀」。
- 配對 bootstrap 10,000 次；報告格式「差值 [95% 區間]，rollout 數，失敗數」。

## 5. 模型與推論設定

| 項目 | 值 |
|---|---|
| 模型 | Cosmos Policy，`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`（Hugging Face），程式 `github.com/nvlabs/cosmos-policy` |
| 程式 commit | `nvlabs/cosmos-policy` @ `18a2accadf4e7a3531e56754102af5a24d2316da` |
| checkpoint 雜湊 | **待填**（3.91 GB 已下載；雜湊由 `scripts/day1_gpu_check.sh` 產生後補登） |
| 硬體 | NVIDIA GeForce RTX 4080 Laptop GPU，12282 MiB，驅動 592.82，WSL2 |
| 精度基準 | bf16（所有設定共用） |
| 生成模式 | parallel（動作、未來狀態、價值同時生成），不使用 planning checkpoint ⚠ |
| A0 | 官方 LIBERO eval 指令（`LIBERO.md`）：config `cosmos_predict2_2b_480p_libero__inference_only`；`num_denoising_steps_action=5`；`chunk_size=16`；`num_open_loop_steps=16`；`ar_future_prediction=False`、`ar_value_prediction=False`（parallel 模式，未來狀態與價值和動作在同一次去噪產生，所以也是 5 步）；`use_jpeg_compression=True`；`flip_images=True`；`deterministic=True`；`use_variance_scale=False`；LIBERO-10 步數上限 520 |
| A1 | 去噪步數 1（= round(5/4)）；若 P0 不成立改為 2 步 ⚠（官方預設只有 5 步，「四分之一」只能是 1 步，「減半」取 2 步） |
| A2 | 權重量化，8-bit 與 4-bit 擇一（以 P0 成立者為準）；量化函式庫、涵蓋的層、是否含 VAE / 文字編碼器：**待填** ⚠ |
| A3 | A1 + A2（時間允許才跑） |

注意：官方模型卡指出，這個 base policy checkpoint 的未來狀態與價值預測「主要供視覺化與解讀」，planning 另有獨立 checkpoint。M-V、M-D 在起點是否可用要由第 3 天的停損（AUROC < 0.65）判定。

## 6. 任務、擾動、清單與切分

- LIBERO-10 全部 10 個任務；擾動 2 種：相機、感測雜訊（備選：物件佈局）。擾動強度第 2 天校準後補登並凍結。
- 指令一律用訓練時的原句。
- 清單 `manifest.csv` 由 `scripts/make_manifest.py` 以種子 20261217 決定性產生：10 任務 × 2 擾動 × 15 初始狀態 = 300 列。每個任務從 50 個初始狀態隨機抽 30 個，前 15 給相機、後 15 給感測雜訊；其餘 20 個不使用。⚠
- 切分：每格（任務 × 擾動）內 7/8 或 8/7 分配，合計 fit 150、eval 150。⚠
- A0、A1、A2 使用同一份清單（同任務、擾動、初始狀態、環境種子、去噪初始雜訊種子）。

## 7. 監測訊號

分數方向統一為「越高越像會失敗」。

| 代號 | 每個動作塊的定義 | 超參數 |
|---|---|---|
| M-V | −(價值頭輸出) | 無 |
| M-D | 上一個動作塊預測的未來狀態潛在向量，與實際到達時觀測經同一 VAE 編碼的潛在向量之間的 L2 距離（除以維度開根號）⚠ | 無 |
| M-P | 邏輯回歸線性探針，輸入為指定層的平均池化特徵，用 A0 fit 的成敗標籤訓練 | 層：**待填**；L2 正則 C=1.0 ⚠ |
| M-A | 同一觀測下 K 次取樣動作塊的逐維變異數平均 | K=4 ⚠ |

- rollout 層級分數 = 該 rollout 前 T 個動作塊的平均，T = min(實際塊數, A0 fit 成功回合塊數的中位數)。⚠ 用固定視窗是為了避免「逾時的回合比較長」本身洩漏成敗。
- 另報告「全回合平均」與「全回合最大值」作為敏感度分析，不用於判定。

## 8. Conformal 閾值與覆蓋率 ⚠

- 校正集：A0 fit 中**成功**的 rollout 分數 s_1..s_n。
- 閾值 τ = 第 ⌈(n+1)·0.90⌉ 小的分數（split conformal）；分數 > τ 即警報。
- 實際覆蓋率 = 目標設定中成功 rollout 分數 ≤ τ 的比例（即 1 − 誤警率）。
- P2 的「偏離」= 實際覆蓋率 − 0.90；區間用 rollout 層級 bootstrap。另報告與 A0 eval 覆蓋率的差。
- 同時報告失敗 rollout 的警報率（偵測率），不用於判定。

## 9. 評估集 ⚠

- A0 的指標只用 eval 150。
- A1、A2 的主要指標用全部 300 個（閾值與探針只在 A0 fit 上擬合，A1/A2 的 rollout 沒有參與擬合）；另報告只用 eval 150 初始狀態的敏感度分析。
- AUROC 差值用配對 bootstrap（以初始狀態為單位重抽，A0 eval 對 A1/A2 的同一批 150 個初始狀態）。

## 10. 處理檢查 ⚠

- 從 A0 的 rollout 中固定抽 200 個觀測（每任務 20 個），離線重放。
- 跨設定差距：A0 與 Ak 在同一觀測、**同一去噪初始雜訊**下的動作塊 L2。
- 設定內差距：A0 在同一觀測、兩個不同雜訊種子下的動作塊 L2。
- 通過條件：mean(跨設定) / mean(設定內) > 0.10。

## 11. 失敗類型

見 `failure_rules.md`。程式自動判定；抽 20% 失敗回合人工覆核（分層於設定 × 自動類別，種子 20261217），覆核時遮住設定代號；一致率 < 0.8 時 P1 只報描述性結果。

## 11a. 自動流程的改道規則（作者於 2026-12-17 授權）

流程腳本無人看管時依下列規則自行決定，每次決定寫入 `logs/auto_decisions.md` 並 commit。規則來自計畫書第 4、5 節。

| 情況 | 自動動作 |
|---|---|
| 校準後 A0 成功率不在 50–80% | 依序試其他強度；都不行就換備選擾動（物件佈局）再試一輪；仍不行則**停** |
| M-V 與 M-D 在 A0 eval 的 AUROC 都 < 0.65 | 繼續；範圍縮為 P1 加外部探針，報告註明內建訊號在起點無效 |
| A1 的 P0 不成立 | 改用 2 步重跑一次；仍不成立則列為「成功率已變」另外報告，繼續 A2 |
| A2 的處理檢查不過 | 改用更低位元重跑一次；仍不過記為「無法判讀」 |
| 某設定失敗數 < 60 | 該設定 AUROC 結論記為「無法判讀」，其餘照算 |
| 最終結果在邊界區（P1 或 P2 的點估計 ≥ 門檻的一半，但未達成立條件） | **自動延長一次**：每個設定加 200 個 rollout，之後出最終報告，不再延長 |
| P1、P2 的點估計都低於門檻的一半 | **停**：出負面結果報告，不再跑任何 rollout |

仍需作者處理：Cosmos Policy 無法執行（改用 Fast-WAM 需另寫程式）、程式錯誤或當機、20% 人工覆核、最後選哪個出口。

## 12. 待作者決定

1. 第 5–10 節所有 ⚠ 項目是否照此登記。
2. 計畫書的內在衝突：A0 eval 只有 150 個，成功率 65% 時預期失敗約 52 個，低於「失敗數 < 60 記為無法判讀」的門檻；成功率要 ≤ 60% 才夠。選項：(a) 擾動校準目標改為 50–60%；(b) A0 切分改成 100 fit / 200 eval；(c) 門檻只套用在 A1/A2（300 個）。
3. `failure_rules.md` 的數值門檻。

---

# Amendments before lock (2026-12-18)

Made before any main-manifest rollout was run. Where an amendment conflicts with the draft text
above, the amendment governs. Items A1-A3 were approved by the author on 2026-12-18 07:37 (UTC+8).

## Approved by the author

- **A1. Split.** A0 is split 100 fit / 200 eval (5 fit and 10 eval per task x perturbation cell), not 150/150.
  Reason: at about 65% success, 150 eval rollouts give about 52 failures, below the 60-failure rule.
- **A2. P2 has two directions.** P2 holds for a signal and setting if either
  (a) realized coverage deviates from 0.90 by at least 0.15 with a bootstrap 95% interval excluding 0, or
  (b) the share of failed rollouts that raise an alarm drops by at least 0.15 relative to A0 eval, interval excluding 0.
  Reason: with a 0.90 target, coverage can rise by at most 0.10, so a monitor that goes silent could never satisfy (a).
- **A3. Schedule.** Main run started on 2026-12-18 on the author's decision (the plan had reserved 12/20-12/27 for other work).
- **A4. Automatic fallbacks and the one-time extension** as in section 11a (approved 2026-12-17).

## Operational definitions fixed by the implementation

- **Perturbations** are implemented in this repository in the style of LIBERO-Plus, not taken from its package.
  Camera: the third-person camera is translated by a fixed distance in a direction drawn per rollout from `env_seed`.
  Sensor noise: i.i.d. Gaussian noise added to both input images at every model query. Each manifest row carries one
  of the two. Strengths: see "Calibration" below.
- **M-A** uses one extra action sample per query (two samples in total), not four: half the squared difference, averaged.
- **A2** is simulated quantization: every 2-D weight matrix of the diffusion transformer is rounded to a symmetric
  per-output-channel uniform grid and stored back in bf16. Behaviour matches quantized weights; there is no speed-up.
  The tokenizer (VAE) is not quantized. Order: 8-bit first, 4-bit if the treatment check fails or P0 fails.
- **A1** is 1 denoising step, then 2 steps if P0 fails. Measured query time: 1.98 s (5 steps) vs 1.21 s (1 step).
- **M-P** reads the mean-pooled output of transformer block 14 of 28 at the last denoising step, averaged over the
  first T chunks, standardised, reduced to 16 principal components, L2 logistic regression (strength 1.0),
  fitted on A0 fit only.
- **Treatment check** uses the first model query of 60 manifest rollouts: same observation and same initial noise
  in A0 and the accelerated setting; reference spread is A0's own two-sample difference at that query.
- **Failure types** are assigned from recorded kinematics (object positions, object-to-gripper offsets, gripper
  command, end-effector path, final truth of each goal predicate); no contact forces. Rules: `failure_rules.md`.
- **The 60-failure rule** limits AUROC and coverage conclusions (P2, P2a, P2b). P1 is evaluated whenever P0 holds.
- **Extension rollouts**, if triggered, are not yet specified: only 150 unused initial states remain, so the
  extension design will be registered as a dated addendum before it runs.

## Calibration and choices made on calibration data (2026-12-18)

All numbers below come from A0 on 50 held-out episodes (25 per perturbation) that are not in the main manifest,
run at six strength levels (300 rollouts). No accelerated setting was involved in any of these choices.

A0 success by strength:

| Camera shift | Success | | Noise std | Success |
|---|---|---|---|---|
| 0.05 m | 24/25 | | 20 | 25/25 |
| 0.10 m | 23/25 | | 40 | 25/25 |
| 0.15 m | 19/25 | | 60 | 24/25 |
| 0.165 m | 12/25 | | 80 | 20/25 |
| 0.175 m | 15/25 | | 100 | 15/25 |
| 0.20 m | 9/25 | | 120 | 10/25 |

- **Camera shift: 0.165 m.** The four upper points are not monotone (sampling noise at n = 25); a straight-line fit
  through them gives about 60% at 0.165 m. Chosen so that the expected success rate sits mid-way between the
  50% floor (pipeline stops) and about 70% (fewer than 60 eval failures).
- **Noise std: 100.** 80, 100, 120 give 80%, 60%, 40%.
- **Both perturbation types are kept** (150 rollouts each per setting).
- **Rollout-level readout for M-V, M-D, M-A: `at_T`**, the value at chunk T, where T is the median chunk count of
  successful A0 fit rollouts. Replaces the draft's mean over the first T chunks.
- **M-P window: features averaged over the first T chunks** (unchanged).

Monitor quality on the three strongest calibration levels pooled (150 rollouts, 69 failures, same 50 episodes at
three strengths; intervals resample episodes). This is what the readout choice and the expectation below rest on:

| Signal | Readout | AUROC | 95% interval |
|---|---|---|---|
| M-V | first_T_mean (draft) | 0.394 | 0.27-0.52 |
| M-V | at_T | 0.558 | 0.43-0.68 |
| M-V | at_T, camera only | 0.702 | 0.54-0.84 |
| M-V | at_T, sensor noise only | 0.341 | 0.18-0.51 |
| M-D | best of four readouts | 0.565 | 0.44-0.68 |
| M-P | first T chunks, cross-validated | 0.834 | 0.75-0.90 |

35 of 69 failed rollouts ended with a predicted value of at least 0.9.

**Expectation stated before the main run:** the built-in signals M-V and M-D will probably not reach AUROC 0.65 on
A0 eval. If so, rule 11a applies: scope narrows to P1 plus P2 on the external probe M-P, and the report says that the
built-in signals were not usable at baseline. The readout was selected among four candidates on 150 rollouts, so the
A0 eval AUROC of the main run, not the table above, is the number that counts.

- **A5. Secondary analysis (descriptive, not part of the verdict).** M-V is also reported within each perturbation
  type, with its threshold fitted on that type's A0 fit successes. With about 40 eval failures per type this is below
  the 60-failure rule and is reported as exploratory.

- **A6. Imagined-motion signal M-I and control M-R (added 2026-12-18, before any main-manifest rollout).**
  M-I = minus the RMS latent distance between the predicted next wrist-camera observation and the current
  wrist-camera observation, averaged over the first T chunks: the model imagining little change scores as
  failure-like. It is read from the model's own outputs, needs no future observation, and counts as a built-in signal.
  M-R = the same with the real next observation in place of the predicted one. It uses no imagination and is a
  control: M-I is interesting only to the extent that it is not just M-R.
  How it was found: 54 variants (6 measures x 3 camera sets x 3 readouts) were scored on calibration levels
  L4 + R1 (100 rollouts, 41 failures) and checked on R2 (50 rollouts, 28 failures), with AUROC stratified by
  perturbation type. The variant with the largest deviation from 0.5 on the selection data is the one registered:

  | Signal | Selection AUROC | Hold-out AUROC | Hold-out, camera | Hold-out, sensor noise |
  |---|---|---|---|---|
  | M-I (wrist, first T chunks) | 0.816 | 0.860 | 0.744 | 0.960 |
  | M-R (wrist, first T chunks) | 0.739 | 0.730 | 0.788 | 0.680 |
  | draft M-D (both cameras, at T) | 0.488 | 0.460 | | |

  The hold-out reuses the selection episodes at a different strength, so it is a weak check; the A0 eval AUROC of
  the main run is the number that counts. No intervals were computed for this table.
- **A7. Signals are gated individually.** A signal counts towards P2 only if its own AUROC on A0 eval is at least 0.65.
  Candidates: M-V, M-D, M-I (built-in) and M-P (external probe). M-A and M-R are controls and never count.
  This replaces the draft rule that tied all built-in signals to the better of M-V and M-D.

- **A8. Value-rise reading M-V2 (added 2026-12-18, before any main-manifest rollout).**
  M-V2 = minus (value at chunk T minus value at the first chunk): a value that rises little over the window scores
  as failure-like. Built-in, gated individually like the others.
  How it was found: 24 readings of the value series (12 readings x 2 windows) were ranked on L4 + R1 and checked on R2.
  The reading ranked first on the selection data (largest fall from a previous peak, half window: 0.770) did not
  hold up (0.520). M-V2 ranked seventh on selection (0.720) and was the only reading that met all three stated
  criteria on the hold-out: 0.795 overall, 0.673 under camera shift, 0.900 under sensor noise.
  **Because it was picked for passing the hold-out, the hold-out is no longer independent evidence for it.** It is
  registered as a candidate whose only real test is A0 eval of the main run; the evidence for it is weaker than for M-I.
  Related observation, descriptive: under sensor noise, a high value level early in the rollout went with failure
  (mean value over the first T/2 chunks: AUROC 0.04 on the hold-out, 0.54 under camera shift), which is why level
  readings fail and a difference reading does not.
- **A9. Multiplicity.** With four built-in candidates, one probe, two accelerated settings and two P2 directions, "P2
  holds for at least one signal in at least one setting" has many chances to occur. The report lists every
  signal x setting result, and a GO that rests on a single P2 cell is flagged as such.

- **A10. Success-rate range for the main run.** The pipeline stops after A0 only if A0 success is outside 35-80%
  (the draft said 50-80%). The 50-80% band was the calibration target; with 25 episodes per cell the calibrated
  strengths carry roughly +/- 10 points of uncertainty, and a rate somewhat below 50% only adds failures.
  The upper bound stays because above about 70% the eval set has fewer than 60 failures. A rate between 35% and
  50% is logged as below target and the run continues.
- **A11. What "N denoising steps" means in this model, and the A1 ladder (corrected 2026-12-18 after the rehearsal).**
  Cosmos Policy uses its own sampler (`cosmos_policy/modules/cosmos_sampler.py`). A request for N >= 3 steps runs
  N - 1 solver steps plus one final denoising evaluation: N network evaluations. A request for 1 step is a single
  evaluation at the highest noise level. **A request for 2 steps is reduced to the same single evaluation**, so
  "1 step" and "2 steps" are the same computation. The rehearsal confirmed it: their first action chunks were
  identical on all 6 episodes (distance 0.0000).
  Therefore: A0 = 5 evaluations (official default); A1 = 1 evaluation; the fallback if P0 fails for A1 is
  **3 steps** (the smallest setting that differs from 1), not 2 as written in section 11a and in the draft.
  Measured query time: about 2.0 s (A0) vs 1.2-1.5 s (A1); roughly 1 s per query is fixed overhead.
- **A12. Rehearsal (6 episodes per setting, not part of any result).** First-query action distance to A0, same
  episode and same initial noise, in units of A0's own distance between two noise seeds (0.110):
  1 evaluation 0.97; 8-bit simulated quantization 0.28; 4-bit 38.9. The 4-bit fallback for A2 is therefore expected
  to break the policy and fail P0; it stays in the ladder as registered, but A2 effectively has no usable fallback.

## Lock

Locked by the tag `prereg-v1` on the commit that contains this text. Later changes go to `logs/deviations.md`.
