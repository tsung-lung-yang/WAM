# 偏離紀錄

登記檔鎖定（`prereg-v1`）之後，任何偏離都在這裡新增一筆，不修改 `prereg/`。

| 日期 | 偏離內容 | 原因 | 對結論的影響 |
|---|---|---|---|
| 2026-12-18 12:10 | Added a descriptive, perturbation-stratified AUROC next to the registered pooled AUROC (interim snapshot now, final report later). No decision rule changed. | After 44 A0 rollouts, task 0 was 0/15 under sensor noise and 8/15 under camera shift. When failure rates differ this much between perturbation types, a pooled AUROC can be high because a signal separates the two types of perturbation, not because it separates success from failure. The registered gate was written on pooled AUROC before this was seen. | None on the verdict rule. Readers get both numbers; a signal that passes the pooled gate but not the stratified one will be flagged in the write-up. |
