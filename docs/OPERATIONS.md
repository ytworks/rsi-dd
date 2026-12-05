# 運用手順

日々の操作と設定の一覧。仕組みは [ARCHITECTURE.md](ARCHITECTURE.md)、実モデルでの確認状況は [STATUS.md](STATUS.md)、用語は [ARCHITECTURE.md §1](ARCHITECTURE.md#1-用語)。

コマンドはリポジトリのルートで実行する。以下の省略形を使う（`.env` が無ければ `.env.example` に読み替える）。

```bash
# dev コンテナで1コマンド
DEV="docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm dev"
# ある run に対する rsi コマンド（<run> は --run で付けた名前）
RSI="$DEV python -m rsi.cli --config /data/pipeline/<run>/config/base.yaml --data-root /data/pipeline/<run>"
```

`/data` はコンテナから見たデータ置き場（ホストでは `.env` の `RSI_DATA_ROOT`、既定 `/mnt/nvme/rsi-dd`）。

## 1. レプリカの起動と停止

| 操作 | コマンド | 補足 |
|---|---|---|
| 4レプリカを起動 | `make serve` | GPU 0〜3、ポート 8000〜8003。1つ約7分半（並行して起動） |
| 1レプリカだけ | `make serve-one` | GPU 0、ポート 8000 |
| ログ | `make logs` | Ctrl-C で抜ける |
| 起動の確認 | `curl -sf http://127.0.0.1:8000/health && echo ok` | ポートごと |
| 載っているモデル | `curl -s http://127.0.0.1:8000/v1/models` | ベースと、ロード済みの `rsi-<ハッシュ>` |
| 停止 | `make stop` | serve・train・dev の各プロファイルを `docker compose down`。世代を回していないときに使う。Track B のレプリカは止まらない |
| GPU の確認 | `make gpu-check` | ホストとコンテナの両方で `nvidia-smi` |

- レプリカは世代をまたいで動かしたままでよい。アダプタは各ステージが必要に応じて載せ替える。
- レプリカ1組を同時に使ってよい run は1つ（2つだと互いのアダプタを外す）。
- 学習 GPU はレプリカと別の番号にする。`run_generation.sh` の `--train-gpu` の既定は 0 で、GPU 0 のレプリカと重なる。

## 2. 1世代を回す

```bash
scripts/run_generation.sh --gen 0 --run main --train-gpu 7
```

ホストから次の順に実行する。どの段階も完了済みの部分は飛ばす。

1. dev コンテナ：ANALYZE〜SELECT（経験が足りず PROPOSE に戻る場合もここ）
2. train コンテナ：TRAIN（オンポリシーの損失では dev と往復する。自動）
3. dev コンテナ：BUILD〜META

`eval.isolation.enabled` の run では、3 の前に評価ボックスが EVAL と PROMOTE を済ませる（§7.7）。

主な引数（全部は `scripts/run_generation.sh --help`）：

| 引数 | 意味 | 既定 |
|---|---|---|
| `--gen N` | 世代番号（必須） | `$RSI_GEN` |
| `--run NAME` | run の名前。データは `<データ置き場>/pipeline/NAME` | `main` |
| `--urls URLS` | レプリカの URL（カンマ区切り） | 設定の `replicas.urls` |
| `--train-gpu N` | 学習に使う GPU 番号 | 0 |
| `--config PATH` | 元にする設定ファイル（リポジトリからの相対） | `configs/base.yaml` |
| `--until STATE` | そのステージの後で止める | 最後まで |
| `--dry-run` | コマンドを表示するだけ（派生設定は書かれ、世代の状態も読まれる） | — |
| `--n-proposals N` | `strategy.curriculum.n_tasks`（提案回数） | 戦略の値 |
| `--n-attempts N` | `strategy.student.n_attempts`（生徒のサンプル数） | 同上 |
| `--min-experiences N` | `strategy.select.min_experiences`（学習に必要な経験の下限） | 同上 |
| `--b-max-tokens N` | `strategy.teacher.b_max_tokens`（教師の1問あたりトークン上限） | 同上 |
| `--max-tokens N` | `inference.standard.max_tokens`（標準推論の出力上限） | 設定の値 |
| `--gate-items N` | `gate.items_per_domain` | 設定の値 |
| `--set KEY=VALUE` | その他の上書き。何度でも | — |

`--set` のキーはドット区切りで、`strategy.` で始まるものは戦略ファイルへ、それ以外は基本設定へ入る。値は YAML として読む。

```bash
--set strategy.train.params.loss=opsd
--set 'strategy.train.params={epochs: 2, batch_size: 1, grad_accum: 4, max_seq_len: 8192, rank: 16}'
--set gate.seeds_per_item=1
```

反映した設定は毎回 `<データ置き場>/pipeline/<run>/config/` に作り直される。**同じ世代には毎回同じ引数を与えること**（変えるとドリフトで止まる。§5）。

終了コード：

| コード | 意味 |
|---|---|
| 0 | 昇格・棄却で終わった、または `--until` で止まった |
| 2 | 人が見る必要がある（ステージ失敗、予算切れ、候補なし） |
| 3 | META が戦略の試行を計画した。`scripts/run_meta_trials.sh` の後に同じコマンドをもう一度 |
| 1 | エラー |
| 64 | 引数の誤り |

サーバーを再起動して候補を載せる代替経路（`--restart-servers`、`--serve-gpus`、`--port-base`、`--keep-servers`）は、動的ロードが使えない vLLM のためのもの。通常は使わない。Track A 専用。

環境変数（ホストで設定すると、指定したときだけコンテナに渡る）：

| 変数 | 意味 | 既定 |
|---|---|---|
| `RSI_CODE_VERSION` | コード版として記録する文字列（指定しないと git のコミット） | — |
| `RSI_MAX_LORAS` | パイプラインがレプリカ1つに同時に載せるアダプタ数 | 2 |
| `RSI_MAX_CONCURRENCY` | モデル1つあたりの同時要求数（全レプリカ合計） | 256 |
| `RSI_VERIFY_CONCURRENCY` | サンドボックスの同時実行数 | 16 |
| `RSI_MAX_HOPS` | 1ステージがコンテナを往復できる回数（スクリプト自身が読む） | 64 |
| `RSI_TRACKB_CONFIG` | Track B の設定を持つファイル（run の設定に `track_b` 節が無いとき） | — |
| `RSI_TRACKB_TEACHER_URLS` | Track B の教師パス数のレプリカ（設定を置き換える） | — |

小さく試す既製スクリプト：

| スクリプト | 内容 |
|---|---|
| `scripts/runs/shake.sh [NAME] [追加引数]` | 極小の世代0を最後まで（提案16、生徒4サンプル、経験下限2、出力上限6000、gate 各領域6問、SFT 1エポック）。学習 GPU は `TRAIN_GPU`（既定 7）。`RSI_CODE_VERSION` と `RSI_MAX_LORAS=4` を自分で設定する |
| `scripts/runs/g0a.sh [追加引数]` | 小さめの世代0（提案300、生徒8サンプル、経験下限30、出力上限16000、gate 各領域200問） |
| `scripts/smoke_pipeline.sh` | PROPOSE〜SELECT だけ。レプリカは `SMOKE_URL`（既定 `http://localhost:8021/v1`）。`SMOKE_ADAPTER` を与えると学習を省いて BUILD〜META も通す |

## 3. 系譜を回す

```bash
scripts/run_lineage.sh --run main --gens 6 --train-gpu 7
```

スクリプトは状態を持たない。毎回 run に次に何が要るかを聞き（`rsi next`）、それを実行する。

| `rsi next` の答え | スクリプトの動作 |
|---|---|
| `run G` | `scripts/run_generation.sh --gen G`（開始または続き） |
| `meta-trials G` | `scripts/run_meta_trials.sh --gen G`、その後に世代 G をもう一度 |
| `stopped G` | 4世代連続の棄却。系譜を終える（終了コード 4） |
| `attention G` | ステージ失敗、予算切れ、または候補なしの世代が `lineage.max_no_candidate`（2）回続いた。止まる（終了コード 2） |

| 引数 | 意味 |
|---|---|
| `--run NAME` | run の名前（既定 `main`） |
| `--gens N` | 世代 0〜N−1 が終わったら止まる（必須） |
| `--retry` | attention の世代を1回だけ再実行する（原因を直した後） |
| `--no-sealed` | sealed 評価を行わない |
| `--dry-run` | ループ全体のコマンドを表示するだけ（何も読まず、何も起動しない） |
| `--urls`、`--train-gpu` | `run_generation.sh` と同じ。META の試行にも使う |
| それ以外 | そのまま `run_generation.sh` に渡る（`--config`、`--set`、`--n-proposals` など）。毎回同じものを与える |

終了コード：0（指定の世代数が終わった）、2（要対応）、4（系譜の停止）、1（エラー）。

## 4. 状態を見る

| 知りたいこと | コマンド |
|---|---|
| 系譜、現行チェックポイント、世代ごとのステージ完了・消費・判定理由 | `$RSI status`（`--gen N` で1世代、`--json` で機械可読） |
| 次に何が要るか | `$RSI next` |
| 1世代の集計（提案の妥当率と却下理由、p_S の分布、教師の段ごとの解決数、選別数、ステージごとの時間とトークン） | `$DEV python -m rsi.pipeline.report --config /data/pipeline/<run>/config/base.yaml --data-root /data/pipeline/<run> --gen N` |
| 実行の経過 | `<データ置き場>/pipeline/<run>/orchestrator/gen_NNNN/run_log.jsonl` |
| 学習の詳細 | `<データ置き場>/ckpt/pipeline/<run>/adapters/<ハッシュ16桁>/train_record.json` |
| 完了済みステージを再計算して保存結果と比べる | `$RSI replay --gen N --state STATE`（記録には書かない） |

## 5. 中断からの再開

**同じコマンドをもう一度実行する。** これが基本。

- 完了したステージは飛ばされ、途中だったステージは最初からやり直す。モデルへの要求は保存済みの結果を使うので、再送されるのは未完了分だけ。TRAIN のサブステップ、EVAL のチャンク、TEACH の問題ごとの結果も個別に保存されている。
- 同じ世代を別のプロセスが実行中なら `generation N is being run by another process` で止まる。

再開時に起きうること：

| 表示 | 原因 | 対処 |
|---|---|---|
| `generation N was started with different inputs: code version … -> …` | 世代の途中でリポジトリのコミットが進んだ | 長い実行は最初から `RSI_CODE_VERSION=<固定ラベル>` を付ける（`shake.sh`・`g0a.sh` はそうしている）。起きた後なら、`manifest.json` の `code_version` の値を `RSI_CODE_VERSION` に指定して同じコマンドを実行 |
| `… track / base model / inference / gate / promotion settings changed` | 世代の途中で結果に影響する設定を変えた（`roles`、`track_b`、`benchmarks` 系、`diagnostic`、`tool_use` も含む） | 引数を元に戻す |
| `… strategy file changed` | 世代の途中で戦略を変えた | 引数を元に戻す。変えるのはその世代を終えてから |
| `… not started: generation budget exceeded …` | 予算切れ | 予算を上げて再実行（§10）。予算の変更はドリフトにならない |
| `X is not allowed in this container` | ステージを担当外のコンテナで実行した | `rsi run` を直接呼ばず `scripts/run_generation.sh` を使う |
| 終了コード 75 | ステージが別のコンテナでの続きを要求した | `run_generation.sh` 経由なら自動で処理される |

`rsi run` には `--allow-drift`（完了済みステージをそのまま残して続行）があるが、`run_generation.sh` からは渡せない（`scripts/eval_isolation.sh run` は渡せる）。
系譜ループが attention で止まったら、`$RSI status --gen N` で理由を見て原因を直し、`scripts/run_lineage.sh … --retry` で再開する。

## 6. ロールバック

現行チェックポイントを取り下げ、1つ前に昇格したもの（最初の昇格の後ならベースモデル）に戻す。

```bash
$RSI rollback --reason "世代3の候補に問題が見つかった"
$RSI status                                       # current が戻ったことを確認
scripts/run_lineage.sh --run <run> --gens <N> …   # 同じコマンドで続行
```

- 理由は必須。戻り先が無いと失敗する。
- 記録は消えない。系譜に `rolled_back` イベントが追記され、次の世代は戻した先を親にする。

## 7. 任意機能の有効化

キーは `--set` で与えるか、設定ファイルに書く。検証状況は [STATUS.md](STATUS.md)。

### 7.1 一覧

| 機能 | キー | 既定 |
|---|---|---|
| メタ試行（Level 2） | `strategy.meta.enabled` | `false` |
| 勾配アライメント選別 | `strategy.select.params.gradient_mode` | `none` |
| 損失 | `strategy.train.params.loss` | `sft` |
| OPSD の発散 | `strategy.train.params.opsd.divergence`（`reverse_kl` / `jsd`）、`…opsd.jsd_beta` | `reverse_kl`、0.5 |
| 学習例の目標 | `strategy.select.params.target`（`shortest` / `any`） | `shortest` |
| ツール呼び出しを経た解を学習に使う | `strategy.select.params.include_tool_traces` | `true`（すべての損失） |
| 問題の型の配分 | `strategy.curriculum.params.families` | `{azr: 1}` |
| `tool_use` のツール呼び出し上限 | `tool_use.max_tool_calls` | `null`（標準推論の値、0 なら 16） |
| 教師の探索段（L4） | `strategy.teacher.params.max_level` | `3` |
| 提案者の学習 | `strategy.train.params.train_proposer` | `false` |
| 教師ロジットのキャッシュ | `strategy.train.params.teacher_cache` | `false` |
| 診断用セット（ANALYZE） | `diagnostic.enabled` | `false` |
| 自分のベンチマーク | `benchmarks`、`benchmark_plugins`、`benchmark_eval` | なし |
| 評価の隔離 | `eval.isolation.enabled` | `false` |
| 公開ベンチの拒否権 | `eval.public_veto.enabled` | `false` |
| sealed の節目 | `lineage.sealed_generations` | `[]` |
| 役割の入れ替え（Level 2 測定用） | `roles.student` / `roles.teacher` / `roles.proposer` | `null`（親） |
| Track B | `--config configs/track_b.yaml` | — |

### 7.2 メタ試行

```bash
scripts/run_lineage.sh --run main --gens 6 --train-gpu 7 --set strategy.meta.enabled=true
```

系譜ループが「試行の計画（世代が終了コード 3 で止まる）→ `scripts/run_meta_trials.sh` → 決定」を自動でつなぐ。手で回す場合：

```bash
scripts/run_generation.sh --gen 2 --run main --train-gpu 7 --set strategy.meta.enabled=true   # 終了コード 3
scripts/run_meta_trials.sh --run main --gen 2 --train-gpu 7
scripts/run_generation.sh --gen 2 --run main --train-gpu 7 --set strategy.meta.enabled=true   # META が決定
```

- 試行は `main.meta-g0002-<試行ID>` という別の run として、本体と同じレプリカで1つずつ実行される。
- 予算切れ・経験不足・発散で終わった試行は失敗として候補から落ちる。サーバー停止などで `failed` になった試行はスクリプトを止める（直して再実行するか `--accept-failed`）。
- 状況：`$DEV python -m rsi.pipeline.meta --config /data/pipeline/<run>/config/base.yaml --data-root /data/pipeline/<run> state --gen N`。計画・結果・決定は `<データ置き場>/pipeline/<run>/meta/gen_NNNN/`。
- 調整項目は `strategy.meta.*`（§9.4）。

### 7.3 勾配アライメント選別

```bash
--set strategy.select.params.gradient_mode=lora --set strategy.select.params.fraction=0.5
```

`lora` / `last4_layers` / `random_projection`。TRAIN の最初に train コンテナで実行される。重みは `strategy.select.params.w_align` など（§9.5）。`random` は対照群（勾配を使わず同じ件数を無作為に選ぶ）。
スコアは `<データ置き場>/pipeline/<run>/pipeline/gen_NNNN/experience_scores-<ハッシュ>.jsonl`、どの方式に落ちたかは同名の `.report.json`。

### 7.4 損失

```bash
--set strategy.train.params.loss=opsd \
--set strategy.train.params.rounds=3 --set strategy.train.params.steps_per_round=200
# JSD で蒸留する場合は追加で
--set strategy.train.params.opsd.divergence=jsd --set strategy.train.params.opsd.jsd_beta=0.5
```

値は `sft` / `srt` / `opsd` / `sft_then_opsd` / `srt_then_opsd` / `grpo`（意味は [ARCHITECTURE.md §9](ARCHITECTURE.md#9-学習目的と選び方)）。ラウンド制の損失では TRAIN が train と dev を往復する（`run_generation.sh` が処理する）。トレーナーへの追加引数は `strategy.train.params.opsd` / `…grpo` にマップで渡す（例：`{max_output_tokens: 4096}`。`lr` を入れるとラウンドの学習率になる）。

### 7.5 問題の型と tool_use

```bash
--set 'strategy.curriculum.params.families={azr: 2, bugfix: 1, math_sympy: 1, logic_z3: 1, tool_use: 1}'
```

名前は `azr`、`bugfix`、`logic_z3`、`math_sympy`、`tool_use`、`lean`。値は提案回数の配分の重み。

- `tool_use` の問題は `tool_use.max_tool_calls`（既定は標準推論の値、それが 0 なら 16）の上限でツールを使って解かれる。他の型の推論設定は変わらない。
- `lean` は `lean` 実行ファイル（`RSI_LEAN_BIN` か PATH）が必要。イメージにもこのマシンにも入っていない。無いと問題を出さない。

### 7.6 診断用セット

```bash
--set diagnostic.enabled=true --set diagnostic.items_per_template=2
```

ANALYZE が毎世代、手続き生成器の `diag` 分割から各テンプレート `items_per_template` 問を新しく引き、現チェックポイントに標準推論で解かせて、弱い領域・難易度を出題役へのヒントに加える。gate・sealed とは問題が重ならない。

### 7.7 評価の隔離

```bash
# ホストごとに1回。root 権限が1度だけ要る（root コンテナで実行。sudo を使うなら RSI_EVAL_INIT_SUDO=1）
scripts/eval_isolation.sh init
scripts/eval_isolation.sh probe       # dev と train から保護領域が読めないことを確認（全部拒否で 0）

# 以後は設定を有効にして普通に回す
scripts/run_generation.sh --gen N --run main --train-gpu 7 --set eval.isolation.enabled=true
scripts/run_lineage.sh --run main --gens 6 --train-gpu 7 --set eval.isolation.enabled=true
```

- `run_generation.sh` が TRAIN の後で `scripts/eval_isolation.sh run --gen N --run <run>` を呼ぶ。中身は、dev で BUILD → 依頼書の作成 → evalbox で候補の受け入れ検査・gate の生成・評価・判定 → dev で箱の報告から EVAL と PROMOTE を記録。その後 META へ。
- 箱は EVAL と PROMOTE を一度に済ませるので、`--until EVAL` でも PROMOTE まで記録される。
- 箱に固定した設定や評価コードを変えたときは、運用者の判断で `scripts/eval_isolation.sh run … --accept-config` / `--accept-code`。同じ世代に別の候補を評価させるには `--allow-new-candidate`。いずれも箱に記録される。
- 確認：`scripts/eval_isolation.sh status`（件数）、`scripts/eval_isolation.sh audit --run main --gen N`（その世代の gate の台帳とコミットメントの照合）。
- 評価専用のレプリカを使うなら `eval.isolation.replica_urls`。
- Track B では、教師パス数のガード（`track_b.eval.teacher_passes_check`）を外さない限り併用できない（設定の読み込みでエラー）。
- `--private` で保存した自分のベンチマークは箱（別 uid）から読めないので評価できない（§7.8）。

### 7.8 自分のベンチマーク

手順の全体は [BENCHMARKS.md](BENCHMARKS.md)。最短：

```bash
$DEV python scripts/add_benchmark.py path/to/my_bench.yaml --check-only   # 検証だけ
$DEV python scripts/add_benchmark.py path/to/my_bench.yaml                # /data/bench/user/<名前>/ に保存
# 世代ループで使う
scripts/run_lineage.sh --run main --gens 6 --train-gpu 7 --set 'benchmarks=[{name: my_bench, use: veto}]'
```

- 保存済みのベンチマーク（と取得済みの公開ベンチマーク）に近い自作問題は、設定に書かなくても SELECT が学習例から黙って落とす。
- 設定に書くと、steer 役割が ANALYZE の能力分析と出題ヒントに、gate 役割が昇格判定に、sealed 役割が sealed 評価に使われる。
- 世代ループでは設定キー `benchmark_plugins` を使う。環境変数 `RSI_BENCHMARK_PLUGINS` は `run_generation.sh` がコンテナに渡さない。
- 同梱の公開ベンチマークは使わなくてよい（取得は `scripts/fetch_benchmarks.py`）。

### 7.9 sealed の節目

```bash
scripts/run_lineage.sh --run main --gens 7 --train-gpu 7 --set 'lineage.sealed_generations=[0, 3, 6]'
```

- 数字は「終わった世代の数」。0 はベースモデル（世代0の前）。最大4つ。
- 系譜ループが該当の時点で `scripts/eval_isolation.sh sealed` を呼ぶ。評価用ホームが要るので先に `scripts/eval_isolation.sh init`。
- 判定に使わない報告専用の評価で、1系譜につき4回まで（回数は保護領域の中で数える。上限は変えられない）。失敗すると系譜ループは止まる（その節目を飛ばして学習を進めない）。飛ばすなら `--no-sealed`。
- sealed の問題は、手続き生成の sealed 分割、設定した自分のベンチマークの sealed 役割、**データ置き場に取得済みの公開ベンチマークがあればその sealed 半分**。系譜ループは公開分を外すオプションを渡さない。公開ベンチマークを使わない方針なら、`<データ置き場>/bench/` に公開ベンチマークを置かないか、`--no-sealed` で回して節目ごとに手で実行する：

  ```bash
  scripts/eval_isolation.sh sealed --lineage main --milestone G3 --no-public \
    --adapter /data/ckpt/pipeline/main/adapters/<ハッシュ16桁>/vllm      # ベースモデルなら --base
  ```

  現行チェックポイントの配信用ディレクトリは `$DEV python -m rsi.pipeline.meta --config … --data-root … adapter --ckpt current` で出る。このマシンの `/mnt/nvme/rsi-dd/bench` には公開ベンチマークが取得済みで残っている。

### 7.10 公開ベンチマークの拒否権

`--set eval.public_veto.enabled=true`。取得済みの公開ベンチマークの gate 半分で候補と最良祖先を比べ、有意に悪いときだけ昇格を止める。要求数は1世代 `eval.public_veto.max_requests`（4000）まで。自分のベンチマークを `benchmarks` に書いた場合、この拒否権は「設定していない同梱ベンチマークで `use: veto` のもの」に限られる。

### 7.11 Track B

```bash
RSI_MODEL=thinkingmachines/TML-d24-varloop-research make fetch-model   # 重みの取得
scripts/serve_trackb.sh up        # 生徒用（1パス、GPU 4,5）と教師用（3パス、GPU 6,7）。ポート 8010〜8013。1つ約8分
scripts/serve_trackb.sh status
$DEV python -m rsi.pipeline.trackb check configs/track_b.yaml   # 設定の検証と表示

# 1世代。--urls は付けない（設定の replicas.urls = 生徒パス数のレプリカを使う）
scripts/run_generation.sh --gen 0 --run tb --config configs/track_b.yaml --train-gpu <空いている GPU> \
  --set strategy.select.min_experiences=1

scripts/serve_trackb.sh down
```

| `serve_trackb.sh` の引数 | 既定 |
|---|---|
| `--student-gpus LIST` / `--teacher-gpus LIST` | `4,5` / `6,7`（各最大2枚。`none` で起動しない） |
| `--student-passes N` / `--teacher-passes N` | 1 / 3 |
| `--model ID` | `thinkingmachines/TML-d24-varloop-research` |
| `--no-wait`、`--dry-run` | — |

- 既定の GPU 割り当て（4〜7）は Track B のレプリカだけで埋まる。学習 GPU を空けるには枚数を減らす（例：`--student-gpus 4 --teacher-gpus 6`。そのとき設定の URL も合わせる。`up` が対応する設定の断片を表示する）か、Track A のレプリカを止めてその GPU を使う。
- ループ自己蒸留は検証済みの解を要さないが、状態機械は TRAIN の前に `select.min_experiences` 件の経験を要求する。蒸留だけの run では上のように 1 に下げる。
- 設定項目は §9.7。学習だけを試すなら `scripts/train_loop_sd.py`（train コンテナ）。

### 7.12 自己編集（E10）

世代ループとは別の手順。ホストのドライバが run の状態を見て、次の段を正しいコンテナで実行する。

```bash
U=http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1
scripts/run_selfwrite.sh --run e10 --urls $U --train-gpu 4 --generations 1   # 1世代だけ
scripts/run_selfwrite.sh --run e10 --urls $U --train-gpu 4                   # 停止規則が働くまで
scripts/run_selfwrite.sh --run e10 --status
```

| 引数 | 意味 |
|---|---|
| `--run NAME` | run の名前（必須） |
| `--urls URLS` | レプリカ（review・propose・grade が使う。`--status` 以外は必須） |
| `--train-gpu N` | train コンテナの GPU（既定 0。レプリカと重ねない） |
| `--generations N` / `--until STEP` | 今回進める世代数 / この段の後で止める |
| `--candidates K`（8）、`--max-rank R`（64）、`--max-barren N`（3）、`--max-generations N`、`--parent-adapter DIR` | run の設定。最初の実行で固定される |
| `--init-arg ARG` | `run_selfwrite.py init` のその他の引数を1語ずつ |
| `--dry-run` | 進行中の世代のコマンドを表示するだけ |

- データは `<データ置き場>/selfwrite/<run>/` と `<データ置き場>/ckpt/selfwrite/<run>/`。
- 世代ループが使っているレプリカでは実行しない（アダプタの枠を取り合う）。

## 8. 実験と Level 2 の測定

PLAN §8 の各実験は `configs/experiments/E0.yaml`〜`E10.yaml` と `ablation.yaml` に定義されている。2026-12-05 時点で、全実験の全群が「いまのパイプラインで実行できる」と表示される（`--list` に `NOT RUNNABLE YET` は無い）。実モデルで実行済みという意味ではない。

```bash
scripts/run_experiment.sh E3 --list                       # 仮説・対照・独立変数・各群
scripts/run_experiment.sh E3 --dry-run                    # 実行されるコマンド
scripts/run_experiment.sh E3 --arm opsd-jsd --seeds 1     # 1群・1 seed
```

| 引数 | 意味 |
|---|---|
| `ID` | `E0`〜`E10`、`ablation`、または実験ファイルのパス |
| `--arm NAME` | 1群だけ（既定は実行できる全群） |
| `--seeds N` | 群あたりの学習 seed 数（既定は実験の値） |
| `--list` / `--dry-run` | 説明だけ / コマンドの表示だけ |
| `--keep-going` | 失敗しても次のコマンドへ進む |

- 生成されるコマンドは `--train-gpu` を含まない。`RSI_TRAIN_GPU`（と必要なら `RSI_REPLICA_URLS`）を export してから実行する（既定の学習 GPU は 0）。
- 各群は `<ID>-<群>-s<seed>` という別の run になる。Track B の群（E5、E1 の `passes*`・`loopcd*`）は `configs/track_b.yaml` を使い、`RSI_REPLICA_URLS` は未設定か生徒パス数のレプリカにする。E10 の群は `scripts/run_selfwrite.sh`。

Level 2 の測定（`--help` あり、`--dry-run` は何も読まない）：

```bash
scripts/experiments/l2_self_gain.sh --run main --gens "0 1 2 3 4 5" --train-gpu 7   # L2a
scripts/experiments/l2_improver.sh --run main --gens "0 3 6" --seeds 3 --train-gpu 7 # L2b
scripts/experiments/l2_branch.sh --run main --gens "0 1 2 3 4 5" --seeds 2 --train-gpu 7 # L2c
$DEV python -m rsi.eval.l2 report --help                                            # 集計
```

## 9. 設定リファレンス

設定は厳格で、どの階層でも未知のキーはエラーになる。型と既定値は `rsi/orchestrator/config.py`、`rsi/meta/strategy_schema.py`、`rsi/pipeline/*.py` から取った。「固定」が ○ のキーは世代の開始時に固定され（結果ハッシュに入る）、途中で変えるとドリフトになる。△ は既定値から変えたときだけ固定される。

### 9.1 基本設定（`configs/base.yaml`）

| キー | 型 | 既定（コード）／`base.yaml` の値 | 固定 | 意味 |
|---|---|---|---|---|
| `data_root` | 文字列 / null | null | | run のルート。null なら `$RSI_DATA_ROOT`、それも無ければ `./data`。`run_generation.sh` は上書きする |
| `track` | `A` / `B` | `A` | ○ | 系統 |
| `base_model` | 文字列 | 必須／`thinkingmachines/Inkling-2-Mini` | ○ | レプリカ上のベースモデル名 |
| `stage_set` | 文字列 | `real` | | `fake` は GPU 不要の代役（テスト用） |
| `replicas.urls` | URL のリスト（1つ以上、重複不可） | 必須／ポート 8000〜8003 | | レプリカ。`--urls`／`RSI_REPLICA_URLS` が優先 |
| `inference.standard.reasoning_effort` | `medium` か 0〜0.99 | 必須／`medium` | ○ | 標準推論の effort。数は送信時に最も近い名前（none / minimal / low / medium / high / xhigh）へ変換 |
| `inference.standard.max_tokens` | 正の整数 | 必須／8192（仮置き） | ○ | 標準推論の出力上限 |
| `inference.standard.max_tool_calls` | 0 以上の整数 | 0 | ○ | 標準推論のツール呼び出し上限 |
| `gate.items_per_domain` | 正の整数 | 必須／6000 | ○ | gate の領域あたり問題数 |
| `gate.seeds_per_item` | 正の整数 | 必須／3 | ○ | gate の推論 seed 数 |
| `promotion.config` | `rsi.eval.<モジュール>:<名前>` | `rsi.eval.promote:DEFAULT_CONFIG` | ○ | 昇格の閾値オブジェクトを指す名前。閾値そのものは変えられない |
| `budgets.generation.gpu_s` / `.tokens` | 数 / null | 無制限／1,440,000 GPU 秒、トークン無制限 | | 世代の予算（§10） |
| `budgets.stages.<STATE>.gpu_s` / `.tokens` | 数 / null | 無制限／§10 の表 | | ステージ実行1回の予算 |
| `roles.student` / `.teacher` / `.proposer` | チェックポイント ID / null | null | △ | 役割を担うチェックポイント。null は親。Level 2 測定用 |
| `lineage.sealed_generations` | 整数のリスト（昇順、最大4） | `[]` | | sealed 評価を行う時点 |
| `lineage.max_no_candidate` | 1 以上 | 2 | | 候補なしの世代が何回続いたら止めるか |
| `eval.isolation.enabled` | 真偽 | false | | gate を評価ボックスで行う |
| `eval.isolation.home` | 文字列 / null | null | | 評価用ホーム。null なら `$RSI_EVAL_HOME`、無ければ `<データ置き場>/evalbox` |
| `eval.isolation.replica_urls` | URL のリスト / null | null | | 評価専用のレプリカ。null なら `replicas.urls` |
| `eval.adapter.rank` | 1〜64 | 16 | | 評価ボックスが受け入れるアダプタのランク。学習のランクを変えたら合わせる |
| `eval.adapter.lora_alpha` | 正の整数 / null | null（ランクと同じ） | | 同、alpha |
| `eval.adapter.max_bytes` | 正の整数 | 268,435,456 | | 同、ファイルサイズの上限 |
| `eval.public_veto.enabled` | 真偽 | false | | 公開ベンチの拒否権 |
| `eval.public_veto.max_requests` | 正の整数 | 4000 | | 1世代の要求数の上限（候補と最良祖先の合計） |
| `eval.public_veto.seeds_per_item` | 正の整数 | 1 | | 推論 seed 数 |
| `eval.public_veto.benchmarks` | 名前のリスト / null | null（取得済みの全部） | | 対象 |
| `tool_use.max_tool_calls` | 正の整数 / null | null | △ | `tool_use` の問題1回あたりのツール呼び出し上限。null は `inference.standard.max_tool_calls`、それが 0 なら 16 |
| `diagnostic.enabled` | 真偽 | false | △ | ANALYZE の診断用セット |
| `diagnostic.items_per_template` | 正の整数 | 2 | △ | テンプレートあたり問題数 |
| `diagnostic.seeds_per_item` | 正の整数 | 1 | △ | 推論 seed 数 |
| `benchmarks`、`benchmark_plugins`、`benchmark_eval.*` | §9.2 | なし | △ | 自分のベンチマーク |
| `track_b` | マップ / null | null | ○（URL 以外） | Track B の設定（§9.7）。`track: B` のときだけ |
| `strategy` | パス | 必須／`strategy/default.yaml` | | 最初の戦略ファイル（この設定ファイルからの相対） |

### 9.2 ベンチマークのキー

| キー | 型 | 既定 | 意味 |
|---|---|---|---|
| `benchmarks[].name` | `a-z 0-9 _ -`、64文字まで | 必須 | 保存済み・プラグイン登録済み・同梱のベンチマーク名。重複不可 |
| `benchmarks[].spec` | パス / null | null | 保存せずに spec ファイルから直接読む（相対パスはこの設定ファイルから） |
| `benchmarks[].use` | `main` / `veto` / `report` / null | null（spec の値。同梱は `veto`） | gate 役割の使い方 |
| `benchmarks[].roles` | `{steer, gate, sealed, after, after_role}` / null | null | 役割の割合。保存済みのものは保存時と同じ値のみ。同梱には指定不可 |
| `benchmarks[].allow_style_references` | 真偽 / null | null（spec の値。既定 false） | steer 問題を書式の見本として出題役に見せるか |
| `benchmark_plugins` | パスかモジュール名のリスト | `[]` | `register` を呼ぶ `.py`、モジュール、spec ファイル |
| `benchmark_eval.steer.items` | 0 以上 | 200 | ANALYZE でベンチマークごとに解かせる steer 問題数（世代ごとに引き直す安定な標本。0 で無効） |
| `benchmark_eval.steer.seeds_per_item` | 正の整数 | 1 | 同、推論 seed 数 |
| `benchmark_eval.steer.max_requests` | 正の整数 | 2000 | 1世代の steer 要求数の上限（全ベンチマーク合計。超えると全部を同じ割合で間引く） |
| `benchmark_eval.gate.seeds_per_item` | 正の整数 / null | null（`gate.seeds_per_item`） | EVAL の推論 seed 数 |
| `benchmark_eval.gate.max_requests` | 正の整数 | 20000 | 1世代の gate 要求数の上限（全ベンチマーク・全モデル合計。超えると毎世代同じ部分集合に間引く） |
| `benchmark_eval.gate.main_by` | `benchmark` / `category` | `benchmark` | `use: main` の結果の領域の単位。`category` だと分野ごとに領域別ガードを通る必要がある |
| `benchmark_eval.style_references` | 0 以上 | 3 | PROPOSE で見せる steer 問題数（`allow_style_references: true` のベンチマークごと） |

`benchmark_eval` は `benchmarks` が空なら読まれない。詳細は [BENCHMARKS.md §5](BENCHMARKS.md#5-設定キー)。

### 9.3 戦略ファイル（`configs/strategy/default.yaml`）の型つきキー

| キー | 型 | `default.yaml` の値 | 意味 |
|---|---|---|---|
| `parent_id` | 文字列 / null | null | 元になった戦略の ID |
| `curriculum.n_tasks` | 正の整数 | 4000 | PROPOSE 1回あたりの提案回数 |
| `curriculum.difficulty` | 数 | 0.5 | 難易度つまみの初期値（0〜1） |
| `curriculum.fallback_difficulty` | 数 | 0.3 | 妥当率が低いときの再試行の難易度 |
| `student.n_attempts` | 正の整数 | 8 | 生徒の1問あたりサンプル数 |
| `teacher.b_max_tokens` | 正の整数 | 200000 | 教師の1問あたり出力トークン上限 |
| `select.min_experiences` | 1 以上 | 500 | これ未満なら PROPOSE に戻る |
| `train.learning_rate` | 正の数 | 1.0e-4 | 学習率の最大値 |
| `<節>.params` | マップ | `{}` | ステージにそのまま渡る追加設定（§9.5、§9.6） |

### 9.4 `meta` 節（メタ制御の動かし方。メタ制御自身は変更できない）

| キー | 型・範囲 | 既定 | 意味 |
|---|---|---|---|
| `meta.enabled` | 真偽 | false | false なら戦略を引き継ぐだけ |
| `meta.k` | 1〜8 | 4 | モデルに出させる変更案の数 |
| `meta.budget_fraction` | 0 より大、0.10 以下 | 0.10 | 全試行の合計が世代予算に占める割合（試行間で等分） |
| `meta.alpha` | 0 より大、0.5 未満 | 0.05 | 採用判定の片側水準 |
| `meta.max_queries` | `k + 3` 以上 | 16 | 1世代の meta_dev への問い合わせ上限 |
| `meta.trial_scale` | 0 より大、1 以下 / null | null | 試行の大きさ（提案回数と経験の下限に掛ける倍率）。null なら `budget_fraction ÷ 試行数` |
| `meta.dev_items_per_template` | 正の整数 | 6 | meta_dev のテンプレートあたり問題数 |
| `meta.dev_seeds` | 正の整数 | 1 | meta_dev の推論 seed 数 |
| `meta.use_bandit` | 真偽 | false | ランダム戦略の抽選を過去の試行結果で偏らせる |

### 9.5 メタ制御が変更できる項目（ホワイトリスト、`rsi/meta/strategy_schema.py`）

戦略ファイルでは `<節>.params.<名前>` に書く。ただし `curriculum.n_proposals` は `curriculum.n_tasks`（`curriculum.params.n_proposals` があればそちら）、`teacher.max_tokens_per_task` は `teacher.b_max_tokens`、`train.learning_rate` は `train.learning_rate` が正。`teacher.l2_samples` と `teacher.l3_revisions` は、`teacher.params.k_schedule` / `max_revisions` があればそちらが優先される。

| 項目 | 型 | 範囲・選択肢 | 既定 | 意味 |
|---|---|---|---|---|
| `curriculum.mix_deduction` / `mix_abduction` / `mix_induction` | 整数 | 0〜10 | 1 | AZR の演繹・仮説・帰納の相対的な重み |
| `curriculum.pass_rate_low` | 数 | 0.05〜0.6 | 0.2 | 目標とする生徒正解率帯の下端 |
| `curriculum.pass_rate_high` | 数 | 0.2〜0.95 | 0.6 | 同、上端（下端との差は 0.1 以上） |
| `curriculum.n_proposals` | 整数 | 250〜16000 | 4000 | 1世代の提案回数 |
| `teacher.start_level` | 整数 | 1〜3 | 2 | 教師が最初に試す段 |
| `teacher.max_level` | 整数 | 1〜4 | 3 | 教師が最後に試す段（4 = 検証器誘導探索） |
| `teacher.l2_samples` | 選択 | 4, 8, 16, 32 | 16 | L2 の累積サンプル数の上限 |
| `teacher.l3_revisions` | 整数 | 1〜5 | 3 | L3 の修正回数 |
| `teacher.max_tokens_per_task` | 整数 | 20000〜400000 | 200000 | 教師の1問あたり出力トークン上限 |
| `select.w_align` / `w_novelty` / `w_brevity` | 数 | 0〜1 | 1.0 / 0.5 / 0.25 | 勾配アライメント・新規性・短さの重み |
| `select.w_redundancy` / `w_harm` | 数 | 0〜1 | 0.5 / 0.5 | 重複と、既習得問題への害のペナルティ |
| `select.fraction` | 数 | 0.05〜1 | 1.0 | 残す割合 |
| `select.gradient_mode` | 選択 | none, lora, last4_layers, random_projection | none | 勾配の取り方 |
| `train.loss` | 選択 | sft, opsd, sft_then_opsd, srt, grpo | sft | 損失 |
| `train.learning_rate` | 数 | 1e-06〜0.001 | 0.0001 | 学習率の最大値 |
| `train.steps_per_round` | 整数 | 50〜1000 | 200 | オンポリシー1ラウンドの更新数 |
| `train.rounds` | 整数 | 1〜16 | 3 | オンポリシーのラウンド数 |
| `train.top_k` | 選択 | 64, 128, 256, 512 | 256 | OPSD で教師側に残すトークン数 |
| `stop.patience` | 整数 | 1〜10 | 2 | 途中評価が改善しないラウンドを何回まで許すか |

項目間の制約：配分の重みの少なくとも1つは正、`start_level ≤ max_level`、`w_align`・`w_novelty`・`w_brevity` が全部 0 ではない。
効く条件：`select.w_*` は `gradient_mode` が `none` 以外のとき、`train.rounds`・`steps_per_round`・`stop.patience` はラウンド制の損失のとき、`train.top_k` は OPSD のとき。
手書きの戦略ファイルでは範囲外の値も書けるが、ホワイトリストと同じ名前を `params` に書くなら型は一致させる（読み込み時に検査）。範囲外の戦略からはメタ制御は探索できない。

### 9.6 ホワイトリスト外の `params`（手書きの戦略ファイル用）

括弧内は既定。型の合わない値はステージの失敗になる。

| 節 | キー |
|---|---|
| `curriculum.params` | `families`（`{azr: 1}`）、`adaptive_difficulty`（true）、`reasoning_effort`・`max_tokens`（提案1回の推論設定。既定は標準推論）、`kinds`（AZR の種類。既定は3つ全部）、`n_refs`（3）、`n_inputs`（6）、`max_similarity`（0.85。AZR の近似重複の閾値）、`difficulty_gain`（0.5）、`difficulty_min_step`（0.02）、`difficulty_min_tasks`（4）、`pool_max`（256）、`pool_max_tries`（3）、`proposer_reward_threshold`（0.2）、`lambda_rep`（0.5） |
| `teacher.params` | `k_schedule`（L2 のサンプル数の列）、`max_revisions`、`search_children`（3）、`search_beam`（4）、`search_expansions`（6）、`search_depth`（3）、`search_history`（2）、`adaptive_start`（true）、`cost_min_runs`（8）、`retry_pool`（true）、`reasoning_effort`・`max_tokens`（1サンプルの推論設定。既定は標準推論）、`max_parallel`（16）、`task_concurrency`（32） |
| `select.params` | `target`（`shortest`。`any` も可）、`include_tool_traces`（true）、`max_similarity`（0.9。1 でフィルタなし）、`max_examples`（なし）、`include_reasoning`（true）、`max_retain`（512）、`gradient_mode: random`（対照群）、`sketch_dim`、`fallback_modes`、`reference_max`（64）、`retain_max`（32）、`previous_max`（256） |
| `train.params` | `loss` に `srt_then_opsd` も可。`rank` または `lora_rank`（新しいアダプタのランク。16。続きの学習では変えられない）、`epochs`（3）、`max_steps`、`batch_size`（4）、`grad_accum`（1）、`max_batch_tokens`、`max_seq_len`（4096。これより長い例は落ちる）、`warmup_steps`（5）、`schedule`（cosine）、`weight_decay`（0）、`max_grad_norm`（1.0）、`gc_keep_layers`（0）、`base`（`unsloth/Inkling-2-Mini`）、`alpha`（以上は SFT 相のトレーナー引数）、`rollouts_per_task`（opsd 1、grpo 4）、`lambda_len`（0.1）、`privileged_reasoning`（false）、`teacher_cache`（false）、`opsd`・`grpo`（各トレーナーへの追加引数のマップ。`opsd` には `divergence`（reverse_kl / jsd）、`jsd_beta`（0.5）、`max_output_tokens` など）、`probe_items_per_template`（2）、`probe_seeds`（1）、`train_proposer`（false）、`srt_failures_per_task`（1）、`est_gpu_s`（学習時間の見積もりを直接与える） |

### 9.7 `track_b` 節（`configs/track_b.yaml`、スキーマは `rsi/pipeline/trackb.py`）

`configs/track_b.yaml` は基本設定（§9.1）に `track_b` 節を足したもの。`replicas.urls` は生徒パス数のレプリカ群と一致させる。`train` の各項目は、戦略の `train.params` に同じ名前があればそちらが優先（`loss` は Track B の損失名のときだけ）。

| キー | 型・範囲 | 既定 | 意味 |
|---|---|---|---|
| `student_passes` | 1〜5 | 1 | 学習・昇格の対象となるパス数 |
| `teacher_passes` | 1〜5（生徒より大） | 3 | 教師のパス数 |
| `replica_groups` | `{passes, urls}` のリスト（2つ以上、パス数ごとに1つ） | 必須 | パス数ごとのレプリカ |
| `teacher_weights` | `base` / `adapter` | `base` | L5 の重み。`base` は公開重みそのまま |
| `teach.more_passes` | `{passes, samples}` のリスト / null | null（教師パス数で1サンプル） | L5 の中身。`[]` で無効 |
| `teach.loopcd.enabled` | 真偽 | false | LoopCD を使う |
| `teach.loopcd.first_passes` / `.last_passes` | 1〜5 / 2〜5 か null | 1 / null（教師パス数） | 外挿に使う最初と最後のパス数 |
| `teach.loopcd.omega` | 0 以上 | 1.0 | 外挿の強さ（`adaptive` 時は上限） |
| `teach.loopcd.adaptive` | 真偽 | false | 最終パスの確信度に応じて強さを変える |
| `teach.loopcd.plausibility` | 0 以上 1 未満 | 0.0 | 最終パスで確率の低いトークンを除く閾値 |
| `teach.loopcd.samples` / `.temperature` / `.top_k` / `.top_p` | — | 1 / 1.0 / 0 / 1.0 | サンプリング設定 |
| `teach.loopcd.cache` | `none` / `per_pass` | `none` | KV キャッシュの使い方 |
| `teach.loopcd.batch_rows` / `.max_seq_len` | 正の整数 | 16 / 8192 | バッチ行数 / 系列長の上限 |
| `train.loss` | `loop_sd` / `loop_sd_then_sft` | `loop_sd` | 損失 |
| `train.loop_teacher` | `base` / `snapshot` / `live` | `base` | 教師側でアダプタをどう扱うか |
| `train.rounds` / `.steps_per_round` | 正の整数 | 3 / 200 | ラウンド数 / 更新数 |
| `train.rollouts` | `frontier` / `all` | `frontier` | ロールアウトを取る問題（生徒が毎回は解けなかったもの / 全部） |
| `train.rollouts_per_task` / `.max_tasks` / `.heldout_tasks` | — | 2 / null / 16 | 1問あたりロールアウト数 / 問題数の上限 / KL 測定用に取り置く問題数 |
| `train.loop_sd` / `.sft` | マップ | `{}` | 各トレーナーへの追加引数 |
| `eval.teacher_passes_check` | 真偽 | true | 教師パス数でも親に対して非劣性であることを昇格の条件にする |

### 9.8 `.env` とコンテナの環境変数

| 変数 | 既定（`.env.example`） | 意味 |
|---|---|---|
| `RSI_DATA_ROOT` | `/mnt/nvme/rsi-dd` | データ置き場 |
| `RSI_MODEL` | `thinkingmachines/Inkling-2-Mini` | レプリカが配信するモデル（`make fetch-model` もこれを取る） |
| `VLLM_IMAGE` | digest 固定の vLLM nightly | 推論イメージ |
| `VLLM_PRIVILEGED` | `false` | vLLM を特権つきで起動するか（起動に失敗するときだけ `true`） |
| `TRAIN_GPUS` | `0` | train コンテナに見せる GPU（`run_generation.sh` は `--train-gpu` で上書き） |
| `HF_HUB_OFFLINE` | `0` | レプリカの Hugging Face オフライン動作 |

`.env.example` に無いが compose が読む変数：`RSI_EVAL_UID` / `RSI_EVAL_GID`（評価ボックスの uid / gid、既定 64020）、`RSI_VARLOOP_MODEL`、`TRACKB_S0_GPU` などの Track B 用（`scripts/serve_trackb.sh` が設定する）、`VLLM_GPU`（`vllm-adhoc` 用）。

### 9.9 設定では変えられない値

| 値 | 場所 |
|---|---|
| 昇格の閾値（[ARCHITECTURE.md §10](ARCHITECTURE.md#10-評価と昇格規則)） | `rsi/eval/promote.py` の `PromotionConfig` |
| PROPOSE の再試行閾値 20%、PROPOSE への戻り最大2回、発散時の学習率 ×0.5、META 強制は3連続棄却、停止は4連続棄却 | `rsi/orchestrator/state_machine.py` |
| 検証器の偽陽性検査の大きさと閾値 | `rsi/pipeline/verify.py` |
| 勾配選別の GPU 時間上限（学習時間の見積もりの 20%） | `rsi/pipeline/train.py` |
| sealed の使用回数上限（4） | `rsi/eval/sealed.py` |
| メタ試行の予算割合の上限（10%） | `rsi/orchestrator/config.py` |

## 10. 予算

- 単位は GPU 秒と出力トークン。`null` または未指定は無制限。
- 世代の予算（`budgets.generation`）と、ステージ実行1回ごとの予算（`budgets.stages.<STATE>`）がある。上限を超える計上が起きるとそのステージは止まり、世代は `budget_exceeded` で終わる。
- モデルへの要求は、出力トークン数と「所要時間 ÷ そのレプリカで同時に処理中の要求数」を GPU 秒として計上する。学習は所要時間をそのまま GPU 秒とする。
- 受理した消費は `orchestrator/gen_NNNN/budget.jsonl` に追記され、途中で落ちた実行の分も世代の消費に数える。
- 予算を上げて同じコマンドを実行すれば、止まったステージの最初から再開する（要求済みの結果は再利用）。予算の変更はドリフトにならない。
- メタ試行が派生 run で使った分は、決定時に元の世代の予算に計上される。
- 消費の確認は `$RSI status`。

`configs/base.yaml` の値（すべて仮置き。スループットの実測に基づく見直しはまだ）：

| 対象 | GPU 秒 | GPU 時間 |
|---|---|---|
| 世代全体 | 1,440,000 | 400 |
| ANALYZE | 14,400 | 4 |
| PROPOSE | 57,600 | 16 |
| STUDENT | 115,200 | 32 |
| TEACH | 432,000 | 120 |
| VERIFY | 14,400 | 4 |
| SELECT | 28,800 | 8 |
| TRAIN | 360,000 | 100 |
| BUILD | 14,400 | 4 |
| EVAL | 216,000 | 60 |
| META | 144,000 | 40 |

## 11. トラブルシューティング

### 11.1 実機で起きたこと（compat.md より）

| 症状 | 原因 | 対処 |
|---|---|---|
| ホストの `nvidia-smi` が `Driver/library version mismatch` で失敗する | OS の自動更新でドライバのユーザーランドだけが新しくなり、読み込み済みのカーネルモジュールと版がずれた（2026-12-05 06:32 に発生） | 再起動せず、NVIDIA のカーネルモジュールを読み込み直して復旧した。GPU を使うコンテナ（`make stop`、`scripts/serve_trackb.sh down`）とプロセスを止め、`nvidia_drm`・`nvidia_modeset`・`nvidia_uvm`・`nvidia` を外して読み直す。2026-12-05 に実際に使ったコマンド: `sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia` の後、`sudo modprobe nvidia && sudo modprobe nvidia_uvm && sudo modprobe nvidia_modeset && sudo modprobe nvidia_drm`（docs/compat.md）。その後 `make gpu-check`。`scripts/gpu_check.sh` は「再起動が必要」と表示するが、再起動なしで直った |
| ホストでは GPU が見えるのに、コンテナからは見えない／起動に失敗する | コンテナ用のデバイス定義（CDI、`/var/run/cdi/nvidia.yaml`）が古いドライバの版のまま | 作り直す：2026-12-05 は `sudo systemctl restart nvidia-cdi-refresh.service` で直った。サービスが無い環境では `sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml`。その後 `make gpu-check` の「container nvidia-smi」で確認 |
| スループットが急に約4分の1に落ちる | 1レプリカへの同時要求が多すぎる（同時512本で発生。原因は未調査） | 1レプリカあたり約256本までに抑える。`RSI_MAX_CONCURRENCY` は「モデル1つあたり・全レプリカ合計」。EVAL は候補・親・最良祖先の最大3モデルを同時に流すので、目安は `同時に流すモデル数 × RSI_MAX_CONCURRENCY ÷ レプリカ数 ≤ 256`。レプリカが1〜2個なら下げる |
| 学習コンテナでモデルのロードに失敗する | Unsloth が既定で入れる transformers 5.17.0 は Inkling 2 に未対応 | `docker/Dockerfile.train` が 5.25.1 に固定している。pip は Unsloth との非互換を警告するが、この版で動作を確認済み。イメージを作り直すときにこの固定を外さない |
| 最初の学習がハブへのアクセスで失敗する | 初回は追加カーネル（`kernels-community/mamba-ssm`）を取得するので `HF_HUB_OFFLINE=1` では失敗する。学習用の重み `unsloth/Inkling-2-Mini` も未取得ならこのとき取る | 最初の1回はオフライン指定なしで、ネットワークに出られる状態で実行する |

### 11.2 そのほか

| 症状・メッセージ | 対処 |
|---|---|
| vLLM の起動に時間がかかる | 正常。アダプタ対応を有効にした既定構成で約7分半（重みのロード自体は数秒、残りは自動調整とグラフ構築）。調整結果は `<データ置き場>/cache/vllm` に残す |
| vLLM が起動に失敗する | `make logs` で確認。公式レシピは特権つき起動だが実機では不要だった。必要なときだけ `.env` で `VLLM_PRIVILEGED=true` |
| `… does not serve ['rsi-…']`、`… could not load adapter …` | レプリカがアダプタの動的ロードに対応した起動か（compose の既定はそう）、`<データ置き場>/ckpt` が `/ckpt` として見えているか、別の run が同じレプリカを使っていないかを確認 |
| `N adapters wanted at once, the replicas hold 2` | `RSI_MAX_LORAS=4` を付ける（レプリカ側の上限は 4） |
| `GET …/models failed … is the server up?` | レプリカが落ちている。`make serve` の後に同じコマンドを再実行 |
| 学習でメモリ不足 | `strategy.train.params` の `batch_size` を下げ `grad_accum` を上げる、`max_seq_len` を下げる。`gc_keep_layers` は既定の 0 のまま。実測の目安は compat.md「学習コード…の実地確認」 |
| 学習例が予想より少ない | `max_seq_len`（既定 4096）より長い例は落ちる。`inference.standard.max_tokens` と合わせて `max_seq_len` を上げる（`shake.sh` は 8192） |
| サンドボックスが起動しない（`SandboxUnavailable`） | compose 経由で dev / train コンテナを使う（seccomp と AppArmor の設定が要る）。弱い方式には落ちないので、直るまで検証は進まない |
| `benchmark '…': … cannot read its data …` | `--private` で保存したベンチマークは、保存したのと別の uid（評価ボックスなど）からは読めない。`--private` なしで保存し直す（BENCHMARKS.md §6） |
| ルートディスクが足りない | 重み・アダプタ・Docker のデータは NVMe 側に置く |
| レプリカのポートに他のマシンから届かない | 意図どおり。管理 API に認証が無いので 127.0.0.1 にだけ公開している |
