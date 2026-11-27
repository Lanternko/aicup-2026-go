# AI CUP 2026 秋季賽－圍棋棋力與風格預測競賽

AI CUP 2026 秋季賽兩個圍棋競賽的程式碼，單人參賽。

| 競賽 | 任務 | 隊伍 | Public 分數 | Public 名次 |
|------|------|------|-------------|-------------|
| 競賽一 | 從一組棋譜辨識是哪一位玩家下的 | TEAM_12427 | 0.8966100 | 10 / 136 |
| 競賽二 | 從一組棋譜預測玩家的段位（十級） | TEAM_12426 | 0.8189516 | 6 / 173 |

這份說明分成四部分：環境安裝、資料放哪裡、兩題的做法與重現順序、每個資料夾放什麼。

> 競賽資料與模型權重依規定不放在這個儲存庫。完整重現需要兩台 RTX 5090 連續跑數天，
> 中間產物（棋步向量、模型輸出）約數百 GB。下面每一步都寫出指令與輸入輸出，可以分段執行。

---

## 1. 環境安裝

開發環境：Ubuntu 26.04，Intel Core Ultra 7 265K、60 GB 記憶體、RTX 5090（32 GB）兩台。

用了兩個 Python 虛擬環境。神經網路在 GPU 環境跑，樹模型（HGB，scikit-learn 的梯度提升樹）在 CPU 環境跑。
分開的原因是 PyTorch 與 scikit-learn 同時載入時會搶執行緒，速度掉很多。

```bash
# GPU 環境（Python 3.12）
python3.12 -m venv ~/venvs/gtzan
~/venvs/gtzan/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
~/venvs/gtzan/bin/pip install -r requirements-gpu.txt

# CPU 環境（Python 3.14）
python3.14 -m venv ~/venvs/aicup-t1
~/venvs/aicup-t1/bin/pip install -r requirements-cpu.txt
```

另外需要兩樣外部資源：

| 資源 | 用途 | 取得方式 |
|------|------|----------|
| KataGo 人類棋風模型 `b18c384nbt-humanv0.ckpt` 與 KataGo 的 `python/` 目錄 | 兩題的主幹網路 | [KataGo](https://github.com/lightvector/KataGo) 官方釋出；`.ckpt` 放 `../kgft/`，原始碼的 `python/` 放 `../kgft/kg/python` |
| 野狐棋譜資料集 [featurecat/go-dataset](https://github.com/featurecat/go-dataset)（GPL-3.0） | 競賽一的額外訓練玩家 | 下載後用 `task1/foxacct.py` 處理（需要 `py7zr`） |

---

## 2. 資料放哪裡

把 AIdea 下載的檔案解壓到 `data/`（整個資料夾不進 git）：

```
data/
  train/training/train_*.csv       # 訓練棋譜（官方 training 壓縮檔解開）
  test/task1/tests/                # 競賽一測試題與 sample_submission
  test/task1/v2/                   # 競賽一後來新增的測試題格式
  test/task2/tests/                # 競賽二測試題與 sample_submission
```

程式會自己建立其餘的子資料夾：

| 資料夾 | 內容 |
|--------|------|
| `data/features/` | 每盤棋的統計特徵 |
| `data/seq/` | 打包好的棋步序列（給神經網路） |
| `data/set/` | 競賽二每一題的特徵包 |
| `data/task2_probs/` | 競賽二各模型對每一題的十級機率 |
| `data/results/` | 驗證分數與中間結果 |
| `data/submissions/` | 上傳檔 |
| `runs/` | 訓練好的模型與輸出的向量 |

---

## 3. 做法與重現順序

### 執行方式的兩個慣例

- **CPU 步驟**從儲存庫根目錄用模組方式跑：`python -m task1.verify2 …`
- **GPU 步驟**在工作站上是把 `task1/`、`task2/` 的 `.py` 攤平放在同一個工作目錄，直接 `python kgid.py train …`。
  `scripts/` 的批次檔都照這個慣例寫，裡面的 `cd ~/side_projects/…` 與資料路徑要改成自己的位置。

每個 `.py` 檔開頭的說明文字都寫了用法、輸入與輸出。

### 共用前處理（`common/`）

| 步驟 | 指令 | 輸入 → 輸出 |
|------|------|-------------|
| 棋譜解析 | `common/sgf.py`（被其他模組呼叫） | SGF 字串 → 棋步；順便修正讓子棋缺讓子石、黑白顛倒的問題 |
| 統計特徵 | `python -m common.build_features <csv> <out_dir>` | 棋譜 CSV → `<名稱>.parquet`、`<名稱>_heat.npz` |
| 棋步序列 | `python -m common.moveseq <csv> <out_dir>` | 棋譜 CSV → `<名稱>_seq.npz` |

### 競賽一：玩家辨識

想法：把每盤棋變成一個「棋風向量」，再訓練一個比對器判斷「這兩組棋是不是同一個人下的」，最後規定一位候選玩家最多只配給一題。

| # | 步驟 | 指令或批次檔 | 輸入 → 輸出 |
|---|------|--------------|-------------|
| 1 | 整理測試題 | `python -m task1.prep_test2` | 測試題 → `data/features/task1/{candidates2,queries2}_*` |
| 2 | 打包棋步 | `python -m task1.seqdata2` | 訓練棋譜＋測試題 → `data/seq/task1v2_seq.npz` |
| 3 | 每一手的段位機率 | `kgft.py score --score_k 0` → `python kgcompact.py <part> <run> kgseq_*.npz` | 棋步 → 每一手在十個段位下的機率 |
| 4 | 自訓棋風向量 | `python embed3.py --data task1v2_seq.npz --kg kgseq_*.npz --out runs/v3bdev`（另有不同亂數種子與只看自己棋步的版本） | → `runs/v3b*/emb.npz` |
| 5 | KataGo 主幹的玩家辨識 | `scripts/kgid1_run.sh`（`kgid.py train / embed / dump`） | KataGo 人類棋風模型微調 → 每個盤面的 384 維向量 |
| 6 | 加入野狐帳號當額外玩家 | `task1/foxacct.py`（`scan / hash / select / merge / prefill`）、`scripts/kfox44k_run.sh`、`scripts/kgid_foxpol_run.sh` | 野狐棋譜 → 44,371 個額外玩家類別；用八種對稱做雜湊去除重複棋譜 |
| 7 | 整盤彙整模型 | `scripts/seqagg_v2_run.sh`、`seqagg_v2_final_run.sh`、`seqagg_gru_run.sh`（`seqagg.py train / embed`） | 第 5 步的盤面向量 → 每盤一個棋風向量 `runs/seqagg_*/emb.npz` |
| 8 | 定式特徵 | `task1/joseki.py`（比對器加 `--jos`） | 開局常下的角部下法統計 |
| 9 | 樹模型比對器 | `scripts/t1_cpu_final_run.sh`、`scripts/t1_25_mega_div_run.sh`（`python -m task1.verify2 predict2 …`） | 棋風向量＋統計特徵 → 70 個 HGB 模型的配對分數 `data/results/task1v2_S_*.npz` |
| 10 | 最終混合 | `python t1_27_all_gpu.py` | 第 9 步的分數＋GPU 上的 20 個 MLP、20 個 XGBoost → `data/submissions/t1_27_mega3fam_cvopt_p2o2o.csv` |

最終檔的配方：HGB 40%＋MLP 25%＋XGBoost 35%，接著對「至少有 2 盤棋的題目」做一對一配對
（Sinkhorn 演算法，溫度 0.5；程式在 `task1/onetoone.py`）。

驗證方式：把訓練玩家切出一批完全不參與訓練的人，照正式題目的格式出模擬題（`task1/eval2.py`、`task1/evalkit.py`）。

### 競賽二：段位預測

想法：一題是同一位玩家的多盤棋。先算每盤棋的特徵，再用一個「集合模型」把整題的棋一起看，輸出十個段位的機率。

| # | 步驟 | 指令或批次檔 | 輸入 → 輸出 |
|---|------|--------------|-------------|
| 1 | 整理測試題 | `python -m task2.prep_test` | 測試題 → `data/features/task2/` |
| 2 | 打包棋步 | `python -m task2.seqdata` | → `data/seq/task2_seq.npz` |
| 3 | 段位條件的落子模型 | `scripts/kfb_chain.sh`、`scripts/kflB_chain.sh`（`kgft.py train / score`） | KataGo 人類棋風模型接 20 個輸出頭，兩折交叉訓練 → `runs/kf*/moves_{own,opp}.npz`（每一手在各段位下的機率） |
| 4 | 每盤的落子特徵 | `polfeat.py dump <moves.npz> <feat.npz>`、`polfeat_v2.py` | 第 3 步 → 每盤棋的特徵（像不像各段位、失誤手比例等） |
| 5 | 勝率與目數特徵 | `scripts/winlead_run.sh`（`winlead_extract.py extract / merge`） | 每盤取 8 個時間點的勝率、領先目數 |
| 6 | 對手辨識 | `scripts/oppid_g_run.sh`、`scripts/seqoid_v2_run.sh`、`scripts/seqoid_og_v2_run.sh`（`oppid.py`、`seqoid.py`） | 認出題目裡的對手是訓練資料中的誰 → 對手向量 |
| 7 | 對手特徵 | `oppfeat_ens_v2.py --runs … --keep … --csls_alpha 0.30 --rematch_th 0.48` | 第 6 步 → 「對手大概幾段」的特徵 |
| 8 | 打包每題特徵 | `task2/setdata.py` | 第 4、5、7 步 → `data/set/set_*.npz` |
| 9 | 集合模型 | `scripts/e162_ens6_v3_run.sh`、`e162_fp_ogf_v3_run.sh`、`e164_v4_polv2_noH_run.sh`、`e165_fp_ogf_v4_run.sh`（`setmodel.py --stream split …`） | → 每個模型一份 `pred.npz`；總共 958 個模型 |
| 10 | 同組平均 | `python -m task2.setens <runs>/pred.npz --name <名稱>` | → `data/task2_probs/<名稱>_ens.npz` |
| 11 | 最終混合 | `python -m task2.build_t2_33 --preset balanced --write` | 第 10 步 → `data/submissions/t2_33_v3v4_3trunk_norev.csv` |

最終檔的配方：六組模型的機率加權平均（權重 0.30／0.22／0.14／0.18／0.06／0.10，寫在 `task2/build_t2_33.py` 的 `balanced`），
再做溫度校正與段位分布校正（`task2/emprior.py`），最後選「期望得分最高」的段位，因為差一級也有部分分數。

驗證方式：切出一批不參與訓練的玩家出 4,000 題模擬題（`task2/evalkit.py`），混合權重用依玩家分組的五折交叉驗證決定。

---

## 4. 資料夾

```
common/      共用：SGF 解析、統計特徵、棋步序列
task1/       競賽一的所有模組
task2/       競賽二的所有模組
scripts/     在工作站上實際執行的批次檔（訓練、輸出向量、產生上傳檔）
notebooks/   資料探索
t1_27_all_gpu.py、t1_cv_hgb_helper.py、t1_mlp_verifier.py、t1_xgb_verifier.py
             競賽一最終混合用的程式（從根目錄執行）
requirements-gpu.txt、requirements-cpu.txt
```

`task1/`、`task2/` 裡也保留了沒有進最終版的嘗試（例如 `task2/revsearch_*.py`、`task1/localpat.py`），方便對照。

## 外部資源與授權

- [KataGo](https://github.com/lightvector/KataGo) 的人類棋風模型 `b18c384nbt-humanv0`：兩題的主幹網路。
- [featurecat/go-dataset](https://github.com/featurecat/go-dataset)（GPL-3.0）：野狐棋譜，只用在競賽一，當成額外的玩家類別來訓練棋風向量。
- 開發過程使用 AI 程式助理協助撰寫與除錯。

## 備註

- 競賽資料依規定不得公開散布，`data/` 已加入 `.gitignore`。
- 個人聯絡資料不放在此 repo。
