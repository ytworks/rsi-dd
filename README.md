# rsi-dd

## 8 GPU で MedChem を学習する

停止済みの本線から比較する場合は、[改修の検証手順](docs/medchem-v2.md)を参照。以下の本学習コマンドは比較実験と別に実行する。

**既定では手動で停止するまで学習を続ける。** Linux x86_64、Python 3.11 以上、Docker Compose、RTX PRO 6000 Blackwell 96 GB × 8 を用意し、リポジトリ直下で実行する。

```bash
make medchem-8gpu
make medchem-progress
```

初回はデータと重みを準備し、監視プロセスをバックグラウンドで起動する。GPU 7 は推論サーバーの準備と並行して訓練用の実測データ16件で最初の重み更新を行う。以後は検証済みの自己生成例も混ぜ、G1 は128件・8更新で完了する。独立評価や戦略比較の完了を待たず、最新の重みと AdamW の状態から G2 に進む。

| 操作 | コマンド |
|---|---|
| 起動時に世代数を指定する場合 | `make medchem-8gpu GENS=3`。進行中の世代を含めて3世代 |
| 進捗と精度 | `make medchem-progress`。集計 JSON は `make medchem-report` |
| 停止と再開 | `make medchem-stop` で更新を保存して停止。`make medchem-resume` で当初の目標を引き継ぐ |
| 評価のみ | 停止中に `make medchem-assess` で残りを採点。未見データを使う最終評価の申請は `make medchem-final GEN=N` |
| 事前準備・任意の検証 | `make medchem-prepare`、CPU テストは `make medchem-check`、M0から新方式だけを8 GPUで検証するには [`make medchem-verify`](docs/medchem-migration-v4.md#8-gpu-の動作確認) |

**評価は ChEMBL 37 から構築する独自の MedChem-Local-v3。** 4技能を8形式で測る。構造図と記録の対応、局所的な構造差、測定条件の不一致、複数指標による選択、物性・薬物動態の計算を含む。設計根拠は[医薬化学の文献マップ](docs/medchem-review.md)、[測定の解釈](docs/medchem-evidence.md)、[物性と薬物動態](docs/medchem-physchem.md)にまとめた。

[20単元のカリキュラム](docs/medchem-curriculum.md)で、生成担当は16問中8問を全形式、4問を重点練習、4問を自己出題に充てる。学習担当は初回に8形式を2例ずつ学ぶ。以降も1更新16例のうち各形式1例を確保し、余裕があれば応用1例を加える。構造の転記・部分図復元・照合を分けて練習する。検証済みの自己解答・修正・出題・復習は通常合計最大6例。思考8枠の比較では最大8例。届いていない分は訓練用の参照解で補い、更新を続ける。

公式 MedChemBench との点数比較はできない。[8 GPU 実機検証](docs/medchem-hardware-20261220.md) と[長文の試験](docs/medchem-budget-20261220.md)は画像付き学習・配信・文脈長の検証結果であり、世代間の精度向上を示すものではない。詳細は [MedChem 運用手順](docs/MEDCHEM.md) と [汎用 RSI の改訂計画](docs/RSI_CONTINUOUS_PLAN.md) を参照。

## 汎用 RSI システム

オープンウェイトの LLM「Inkling 2 Mini」を、外部のモデルや API を使わずに自分自身で改善させるローカルシステム（Python パッケージ `rsi`）。
モデルが問題を作り、同じモデルが計算量を増やして解き、機械的な検証を通った解だけを選んで LoRA アダプタを学習し、独立した評価を通った候補だけを次の出発点にする。
この一巡を「世代」と呼ぶ。世代を重ねてモデルを良くするループ（Level 1）と、世代の回し方（戦略）を小実験で入れ替えるループ（Level 2）の2段でできている。
主系統（Track A）は Inkling 2 Mini、副系統（Track B）はループ回数可変の研究用チェックポイント `thinkingmachines/TML-d24-varloop-research`。
設計は [docs/PLAN.md](docs/PLAN.md)、実機で測った事実と計画からの変更は [docs/compat.md](docs/compat.md) にある。

> **実モデルで端から端まで通したのは、SFT で学習する極小の世代0を1回だけ**（候補は想定どおり棄却）。GRPO、オンポリシー蒸留のラウンド、メタ試行、系譜ループ、評価の隔離の通し、Track B の世代ループ、自己編集などは、代役のモデルやサーバーを使うテストでしか動かしていない。使う前に [docs/STATUS.md](docs/STATUS.md) を読むこと。

## 改善ループ

```
Level 1：モデルが良くなる（1世代 = 下の一巡。scripts/run_generation.sh）

  ANALYZE → PROPOSE → STUDENT → TEACH → VERIFY → SELECT → TRAIN → BUILD → EVAL → PROMOTE → META
     ↑                                                                                       │
     └──────────────── 次の世代（scripts/run_lineage.sh が繰り返す） ←──────────────────────┘

  ANALYZE  前世代の記録から弱点を集計する       SELECT   学習に使う例を選ぶ
  PROPOSE  モデルが問題を作る                   TRAIN    LoRA アダプタを学習する
  STUDENT  標準の推論設定で解く                 BUILD    アダプタを配信用に変換し、レプリカに載せる
  TEACH    多サンプル・自己修正で解き直す       EVAL     新しく生成した評価問題で親と比べる
  VERIFY   解を再検証し、検証器自体も検査する   PROMOTE  改善を確認できたかの判定（学習は判定にかかわらず候補から次世代へ）

Level 2：改善の仕方が良くなる（META。既定では無効）

  現世代のモデルが「戦略」の変更案を出す
    → 現行戦略・変更案・ランダムな案を同じ小予算で試す（世代予算の 10% 以内）
    → 現行戦略を統計的に上回った案だけを次世代の戦略にする
```

- **戦略**：問題の配分、教師の段、選別の重み、損失、学習率など、世代の回し方を決める設定一式（`configs/strategy/default.yaml`）。メタ制御が変えてよい項目はホワイトリストで決まっている。
- **世代の表現**：ベース重みは変えない。各世代は attention だけを対象にした LoRA アダプタ1つ（r=16 で約35MB）で、昇格したアダプタが次の世代の学習の初期値になる。

## 前提

| 項目 | 必要なもの | 根拠 |
|---|---|---|
| GPU | 96GB 級の NVIDIA GPU 4枚。既定の割り当ては推論レプリカ3つ（GPU 0〜2）と学習1枚（GPU 3）で、`.env` の `INFER_GPUS` / `TRAIN_GPU` の1か所で決める（[OPERATIONS.md §1](docs/OPERATIONS.md#1-gpu-の割り当てとレプリカ)）。実機で動かした構成は RTX PRO 6000 Blackwell Server Edition × 8（推論 0〜3、学習 7）、ドライバ 595.112.07 | `.env.example`、`scripts/runs/layout.sh`、compat.md |
| ドライバ | ホストとコンテナの両方で `nvidia-smi` が通ること（`make gpu-check`） | `scripts/gpu_check.sh` |
| Docker | Docker、Docker Compose（`docker compose` サブコマンド）、NVIDIA コンテナランタイム。確認した版は Docker 29.6.1 / Compose v5.3.1 | compat.md |
| データ置き場 | NVMe 上のディレクトリ（既定 `/mnt/nvme/rsi-dd`。`.env` の `RSI_DATA_ROOT`）。重み・アダプタ・記録はすべてここ。計画は 2TB を想定 | `.env.example`、PLAN §6.2 |
| イメージ | 推論は digest 固定の vLLM nightly（`.env` の `VLLM_IMAGE`）。開発用 `rsi-dev:local` と学習用 `rsi-train:local` は `make build` で作る | `docker/` |
| ネットワーク | 重みの取得時と、学習の初回（Unsloth が追加カーネルを、未取得なら学習用の重み `unsloth/Inkling-2-Mini` もハブから取る） | compat.md、`rsi/train/_runtime.py` |

**4枚の既定構成（推論 0〜2＋学習 3）は GPU 上ではまだ動かしていない。** 確認したのは `make -n`、`docker compose config`、偽の `docker` を使った `--dry-run` だけ（[STATUS.md](docs/STATUS.md) の「4枚構成」）。レプリカと学習は別の GPU なので、メモリの取り合いは起きない設計（vLLM 1つが約91GB、学習のピークが約60GB で、同じ GPU には同時に載らない）。

## クイックスタート（何もない状態から最初の小さな1世代まで）

リポジトリのルートで実行する。

```bash
# 0. 設定。.env が無いと make とスクリプトは .env.example を使う
cp .env.example .env

# 1. データ置き場を自分の権限で作っておく（無いと Docker が root 所有で作る）
mkdir -p /mnt/nvme/rsi-dd/{hf,cache/vllm,ckpt}

# 2. ホストとコンテナから GPU が見えるか
make gpu-check

# 3. 開発用・学習用イメージをビルド
make build

# 4. GPU 不要のテスト（並列。約2分）
make test

# 5. 配信用の重み（19.5GB ＋ 0.64GB）をデータ置き場に取得
make fetch-model

# 6. GPU の割り当てを確かめ、推論レプリカを起動（既定は GPU 0〜2、ポート 8000〜8002。127.0.0.1 のみ）
make layout                                     # 推論 vllm0〜2 が GPU 0〜2、学習が GPU 3
make serve
make logs                                       # 起動の様子。Ctrl-C で抜ける
make health                                     # 各レプリカの /health（全部 ok になるまで待つ）

# 7. 最初の小さな1世代（全ステージの配管確認。run 名 shake1）。学習は GPU 3、評価までレプリカ3つ
make shake

# 8. 結果（系譜、各ステージの完了、昇格／棄却の理由）
docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm dev \
  python -m rsi.cli --config /data/pipeline/shake1/config/base.yaml --data-root /data/pipeline/shake1 status --gen 0
```

| # | 中身 | 所要時間（実測は compat.md） |
|---|---|---|
| 3 | `rsi-dev:local`（テスト・サンドボックス・学習以外の全ステージ）と `rsi-train:local`（Unsloth、transformers 5.25.1 固定）を作る | — |
| 5 | `thinkingmachines/Inkling-2-Mini` を `<データ置き場>/hf` に置く。学習は別リポジトリ `unsloth/Inkling-2-Mini` を読み、未取得なら最初の学習時に取得される（先に取るなら `RSI_MODEL=unsloth/Inkling-2-Mini make fetch-model`） | — |
| 6 | `INFER_GPUS` の GPU 1枚に vLLM を1つ。アダプタを起動中に載せ替えられる設定で起動するので、以後サーバーの再起動は要らない | 1レプリカ約7分半（重みのロードは8.5秒、残りは初回の自動調整とグラフ構築） |
| 7 | 世代0を、提案16回・生徒4サンプル・gate 各領域6問・SFT という極小サイズで ANALYZE から META まで通す。配管の確認であり、モデルの質については何も分からない。候補は棄却されるのが普通。予算は `configs/base.yaml` の値に十分収まる | 8枚の機械（レプリカ4つ）で全体約15分（TEACH 449秒、TRAIN 122秒、EVAL 124秒）。レプリカ3つでは推論の段が最大で約4/3倍（未計測） |

ステップ7は `scripts/runs/shake.sh` → `scripts/runs/generation.sh` → `scripts/run_generation.sh` の順に呼び、割り当てどおりの `--urls`（レプリカ3つ）と `--train-gpu 3` を渡す。ホストからコンテナを切り替える：dev で ANALYZE〜SELECT → train（GPU 3）で TRAIN → dev で BUILD〜META。
8枚の機械で従来どおり（推論 0〜3、学習 7）にするには `.env` を `INFER_GPUS=0,1,2,3`、`TRAIN_GPU=7` にする。正式な実験（`formal: true`：E2、E3、E4、E6、E7、E8、E9、アブレーション）は評価専用のレプリカを要するので、4枚では `INFER_GPUS=0,1`、`EVAL_GPUS=2`、`TRAIN_GPU=3` にする（OPERATIONS.md §1.1）。4枚すべてで推論し、TRAIN の間だけ GPU 3 のレプリカを止める時分割の構成もある（`INFER_GPUS=0,1,2,3`、`TRAIN_GPU=3`。得失は OPERATIONS.md §1）。

本番の大きさで回すとき（詳細は [docs/OPERATIONS.md](docs/OPERATIONS.md)）：

```bash
make generation GEN=0 RUN=main                 # 1世代（scripts/runs/generation.sh）
make lineage RUN=main GENS=6                    # 世代を続けて回す（scripts/run_lineage.sh）
make stop                                       # レプリカを止める（世代を回していないときに）

# scripts/run_*.sh を直接使うときは、先に割り当てをシェルに読み込む（RSI_TRAIN_GPU と RSI_REPLICA_URLS）
eval "$(scripts/runs/layout.sh env)"
scripts/run_generation.sh --gen 0 --run main
```

`scripts/run_*.sh` は `.env` を読まず、`RSI_TRAIN_GPU` が無いと学習 GPU を 0（レプリカの GPU）にする。直接呼ぶときは上の `eval` を忘れないこと。
既定の大きさ（提案4000回、gate 各領域6000問 × seed 3）で1世代を回すと、EVAL だけで GPU 3枚の壁時計 約27〜86時間かかる見込み（[OPERATIONS.md §10](docs/OPERATIONS.md#10-予算)。実測のスループットからの計算で、実行はしていない）。EVAL 以外の予算は仮置きで、まだ実測に基づいて見直していない。

## 結果とチェックポイントの場所

`<データ置き場>` は `.env` の `RSI_DATA_ROOT`（既定 `/mnt/nvme/rsi-dd`）。コンテナの中では `/data`。`<run>` は `--run` で付けた名前。

| 場所 | 中身 |
|---|---|
| `<データ置き場>/pipeline/<run>/config/` | その run の設定（`base.yaml`、`strategy.yaml`）。`run_generation.sh` が引数から毎回作り直す |
| `<データ置き場>/pipeline/<run>/orchestrator/gen_NNNN/` | `manifest.json`（世代開始時に固定した親・戦略・コード版）、`run_log.jsonl`（実行ログ）、`budget.jsonl`（予算の消費） |
| `<データ置き場>/pipeline/<run>/records/gen_NNNN/*.jsonl` | 問題・解答・検証結果・経験・チェックポイント・系譜イベント（追記のみ） |
| `<データ置き場>/pipeline/<run>/artifacts/` | 各ステージの出力（内容ハッシュで参照） |
| `<データ置き場>/pipeline/<run>/work/gen_NNNN/` | ステージの作業ディレクトリ（再開用の途中結果） |
| `<データ置き場>/ckpt/pipeline/<run>/adapters/<ハッシュ16桁>/` | チェックポイント本体。`peft/`（学習した形）、`vllm/`（配信用に名前を変換した形）、`train_record.json`（学習の設定と経過） |
| `<データ置き場>/hf/` | モデルの重み（Hugging Face キャッシュ） |
| `<データ置き場>/bench/` | ベンチマークのデータ（自分で登録したものは `bench/user/<名前>/`） |
| `<データ置き場>/evalbox/` | 評価の隔離を使うときの保護領域（別 uid 所有） |

## テスト

| コマンド | 内容 |
|---|---|
| `make test` | GPU 不要のテスト一式を dev コンテナで並列実行（pytest-xdist、16 ワーカー、ファイル単位で分配）。サンドボックスの後始末を全プロセスで確かめる red-team の2モジュールは最後に単独で走る。約2分 |
| `make test-serial` | 同じテストを1プロセスで順に実行（約9分） |
| `make test TEST_WORKERS=8 PYTEST_ARGS="tests/unit/test_promote.py -k veto"` | 並列数と pytest への追加引数 |

2026-12-05 時点で 2,111 件（収集数）。実モデルや GPU を使うテストは含まれない。

## ベンチマーク

同梱の公開ベンチマーク（LiveCodeBench、HumanEval+ など）は使わなくてよい。取得しなければ何もしない。
自分のベンチマークは、コードを変えずに登録し（`scripts/add_benchmark.py`）、設定キー `benchmarks` に書くと、能力分析（ANALYZE）、出題のヒント（PROPOSE）、昇格判定（EVAL / PROMOTE）、節目の sealed 報告に使われる。問題そのものは学習データにならない。手順は [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## ドキュメント

| 文書 | 内容 |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 1世代のステージ、記録、世代の表現、教師、問題の型、選別、学習目的、評価と昇格規則、隔離、メタ制御、Track B、自己編集 |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | 起動・停止、世代と系譜、再開、ロールバック、各機能の有効化、設定リファレンス、予算、実験、トラブルシューティング |
| [docs/STATUS.md](docs/STATUS.md) | 機能ごとの検証状況、実モデルでこれから動かす順序、既知の制限 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | 自分のベンチマークを追加して使う方法 |
| [docs/PLAN.md](docs/PLAN.md) | 承認済みの設計 |
| [docs/compat.md](docs/compat.md) | 実機での計測結果と、計画からの変更点 |
