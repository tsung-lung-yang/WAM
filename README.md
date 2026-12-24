# WAM — 加速藏住了什麼？(WAM 快速先驗)

**Status 2026-12-25: runs are paused. How to continue: [RESUME.md](RESUME.md).**

內部專案，不對外公開。完整計畫見 `docs/plan.md`。

一週、一張 12 GB 顯示卡、只做推論：同一個 WAM checkpoint 加速後，成功率看似不變時，
(1) 失敗類型分布是否改變、(2) 內建監測訊號沿用原閾值是否還準。

## 目錄

| 路徑 | 內容 |
|---|---|
| `docs/plan.md` | 計畫書原文（由 .docx 轉出） |
| `prereg/` | 事前登記：假設與門檻、決策規則、推論設定、監測訊號、失敗判定規則、rollout 清單與切分 |
| `wamaudit/` | 與模型無關的分析程式（輸入 rollout 紀錄，輸出指標） |
| `scripts/` | 產生 rollout 清單、跑分析、GPU 機器上的第 1 天檢查 |
| `tests/` | 分析程式的單元測試（合成資料） |
| `logs/` | 每日回報與偏離紀錄 |

## 規則

- 先登記、後實驗。`prereg/` 在作者確認並打上 `prereg-v1` tag 之後不可修改，只能在 `logs/deviations.md` 新增偏離紀錄。
- 每一步一個 commit；每次執行把 commit 與設定檔雜湊值寫進 rollout 紀錄。
- 「無法判讀」與「沒有效應」分開記錄；負面結果照實報告。

## 快速使用

```bash
pip install numpy pytest
python -m pytest tests -q
python scripts/make_manifest.py          # 重新產生 prereg/manifest.csv（決定性）
python scripts/analyze.py <rollouts.jsonl> # 產出 P0/P1/P2/P3 報表
```
