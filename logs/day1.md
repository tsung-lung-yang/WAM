# 第 1 天回報（2026-12-17，進行中）

## 1. 今天完成的項目

- [x] 建立 repo 骨架，計畫書轉成 `docs/plan.md`
- [x] 登記檔草稿 `prereg/PREREGISTRATION.md`（假設、門檻、決策規則為原文；操作定義標 ⚠ 待確認）
- [x] 失敗判定規則草稿 `prereg/failure_rules.md` 與實作
- [x] rollout 清單與切分 `prereg/manifest.csv`（300 列，fit 150 / eval 150）
- [x] 與模型無關的分析程式與單元測試（合成資料上能分辨「平移」與「排序破壞」）
- [x] 四篇必讀論文檢查，紀錄在 `docs/literature_day1.md`（三篇讀到全文或大部分內文，Rank-Preserving 只有摘要）
- [ ] 在 12 GB GPU 上安裝 Cosmos Policy 並跑通一個 LIBERO 回合 —— 這個工作環境沒有 GPU，需在作者的機器上執行 `scripts/day1_gpu_check.sh`
- [ ] 登記檔鎖定（打 `prereg-v1` tag）—— 等作者確認

## 2. 關鍵數字

尚無實驗數字。

## 3. 停損狀態

**「已有人做過同一比較」：未觸發。** 詳見 `docs/literature_day1.md`；下表為最初的摘要層級紀錄。

| 論文 | 摘要層級結論 | 來源 |
|---|---|---|
| Rank-Preserving, Threshold-Breaking | NeurIPS 2026 workshop（RoboPAD）poster，非主會議。只有 SmolVLA、只有量化（模擬 4-bit，另有 8-bit 一項發現）；監測器是內部特徵上的外部探針加 conformal 閾值。AUC 0.766→0.765，覆蓋率 0.77→0.41。沒有 WAM，沒有失敗類型。 | https://neurips.cc/virtual/2026/162893 |
| Diagnose Before You Distill | 四個 WAM 減步數後只量成功率；在 LingBot-VA 與 Fast-WAM 上找出三種失敗「機制」並提出免訓練修正。沒有監測訊號、覆蓋率，也沒有加速前後的失敗類型頻率比較。 | https://arxiv.org/abs/2612.17052 |
| Beyond Task Success | 比較 7 個不同的 policy（VLA 與 WAM），不是同一模型加速前後。 | https://arxiv.org/abs/2606.01095 |
| RoboWorM | 已找到 arXiv 版本。對象是影像世界模型（非 policy）的 9 種加速，量畫質與物理一致性；沒有閉環成功率、監測訊號或失敗類型。 | https://arxiv.org/abs/2610.33807 |

對計畫書的更正：Rank-Preserving 是 workshop poster，計畫書第 2 節與 Sources 寫成「NeurIPS 2026」，引用時要改。

**「Cosmos Policy 跑不動或沒有可用 checkpoint」：未判定。**
已確認 `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` 公開，輸出動作、未來狀態與價值。
但模型卡註明 base policy checkpoint 的未來狀態與價值預測主要供視覺化與解讀，planning 另有獨立 checkpoint——
M-V、M-D 在起點可能偏弱，由第 3 天停損（AUROC < 0.65）判定。授權為 NVIDIA 非商用授權。

## 4. 偏離紀錄

無（登記檔尚未鎖定）。

## 5. 明天的計畫與需要作者決定的事

見 `prereg/PREREGISTRATION.md` 第 12 節。另外：

- GitHub 帳號尚未連結，所有 commit 目前只在本地。
- 第 2–5 天的 GPU 時段。
