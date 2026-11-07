# 測試集與上傳格式（AIdea Data／Upload 分頁整理）

來源：AIdea 競賽頁 Data 分頁與 Upload 分頁的「Upload format description」，2026-11-04 讀取。
共通：檔案都是 CSV（UTF-8、有標頭、逗號分隔）。棋力分 10 級，由弱到強：D, C, B, A, 1D, 2D, 3D, 4D, 5D, 6D。

## 時程
- 測試集下載與上傳：2026-11-04 11:00 ～ 2026-11-24 23:59:59（逾時不收）
- 每天最多上傳 5 次，**以最後一次上傳計分**；Public 分數相同時，較早上傳者排名在前
- Private Leaderboard 公布：2026-11-25 16:00
- 報告繳交：2026-11-26 11:00 ～ 2026-12-06 23:59:59

## 下載檔案（Stage 2 dataset）
| 競賽 | 檔名 | MD5 |
|---|---|---|
| 一：玩家辨識 | `aicup2026_player_identification_tests_20261030.zip` | `c782599dfbbe8ca62563e616ebd177f0` |
| 二：棋力預測 | `aicup2026_rank_prediction_tests_20261030.zip` | `355c0b40be6af0413859991ebbcf31f3` |

- 頁面上**沒有標示檔案大小**。
- 點下載連結會先跳出「Register topic and confidentiality」保密協定視窗（勾選框加「sign-up topic」按鈕）。2026-11-05 使用者同意後，兩題都已下載，MD5 相符，解壓在 `data/test/task1/tests/`、`data/test/task2/tests/`。
- 公開題目檔的 SGF 只有 `HD[0]`／`HD[1]`（task1：4223／777 盤，task2：3845／1155 盤），沒有 HD>=2。
- 保密協定重點：資料不能散佈給未註冊者或公開張貼，只能用在本競賽；不再參賽或主辦方要求時要銷毀。準據法為中華民國法律。
- 下載後預定放在：`data/test/task1/`、`data/test/task2/`（已被 `.gitignore` 的 `data/` 涵蓋）。

## 競賽一：玩家辨識（Task 1）

### 候選池
- `player_identification_candidates_public.csv`、`player_identification_candidates_private.csv`：分別對應 Public／Private 測試集，正解一定在對應的候選池裡
- 每個候選池有 400 位玩家，每人 100 局，共 40,000 局，**全部是候選者執黑的棋譜**
- 欄位：`game_id`, `player_id`, `sgf_content`, `color`（固定為 B）

### 測試題
- `player_identification_test_public.csv`、`player_identification_test_private.csv`（同時釋出）
- 各 400 題；查詢局數為 5、10、15、20 的題目各 100 題
- 同一題的多局棋合併在同一列，**只用目標玩家執黑的棋譜**
- 欄位：`question_id`, `num_games`, `sgf_1`～`sgf_20`（用不到的欄位留空）, `color_1`～`color_20`（固定為 B）
- 目標：從對應候選池的 400 人裡，依信心由高到低輸出 Top-5 的 player_id

### 計分
- 正解在 Top-5 的第 r 名得 e^{-(r-1)} 分：1.000 / 0.368 / 0.135 / 0.050 / 0.018；不在 Top-5 得 0 分
- 總分為 400 題的平均

### 上傳格式：`submission_player.csv`
- Public 與 Private 合併成一個檔案，共 800 列（一題一列），不能缺題、不能重複、不能有未知的 question_id
- 欄位：`question_id`, `top_1`, `top_2`, `top_3`, `top_4`, `top_5`
- `question_id` 帶 `pub_`／`priv_` 前綴，要原樣照抄
- player_id 也帶 `pub_`／`priv_` 前綴，必須與 question_id 的前綴一致，而且要出自對應的候選池檔案
- 同一題的 5 個 ID 不能重複，也不能少於 5 個
- 範例：
  ```
  question_id,top_1,top_2,top_3,top_4,top_5
  pub_q_0001,pub_p_0203,pub_p_0042,pub_p_0311,pub_p_0128,pub_p_0007
  priv_q_0001,priv_p_0399,priv_p_0001,priv_p_0256,priv_p_0064,priv_p_0032
  ```

## 競賽二：棋力預測（Task 2）

### 測試題
- `rank_prediction_test_public.csv`、`rank_prediction_test_private.csv`（同時釋出）
- 各 400 題；查詢局數為 5、10、15、20 的題目各 100 題
- 同一題的多局棋合併在同一列，**同一題的棋譜執子顏色都相同（全黑或全白）**，顏色會隨題目提供（與競賽一不同，可能是白）
- 欄位：`question_id`, `num_games`, `sgf_1`～`sgf_20`（用不到的欄位留空）, `color_1`～`color_20`
- 目標：預測該玩家的棋力等級（10 級之一）

### 計分
- 完全猜中得 1 分；差 ±1 級（但沒猜中）得 1/e ≈ 0.368 分；其他 0 分
- 總分為平均分數

### 上傳格式：`submission_rank.csv`
- Public 與 Private 合併成一個檔案，共 800 列（一題一列），不能缺題、不能重複、不能有未知的 question_id
- 欄位：`question_id`, `pred_rank`
- `question_id` 帶 `pub_`／`priv_` 前綴，要原樣照抄
- `pred_rank` 只能是 `D / C / B / A / 1D / 2D / 3D / 4D / 5D / 6D`，**區分大小寫，只能用大寫**
- 範例：
  ```
  question_id,pred_rank
  pub_q_0001,3D
  pub_q_0002,A
  priv_q_0001,1D
  priv_q_0002,D
  ```

## 實作備註
- 兩個競賽的 question_id 格式相同（`pub_q_0001`），寫輸出時記得分開兩個檔案
- 訓練集已在 2026-11-02 更新為含讓子資訊 HD[n] 的 v1.1（GitHub AILAB-NDHU/aicup2026-go-dataset）；確認測試集的 SGF 是否也帶 HD
