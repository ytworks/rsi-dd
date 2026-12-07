# 運用手順

日々の操作と設定の一覧。仕組みは [ARCHITECTURE.md](ARCHITECTURE.md)、実モデルでの確認状況は [STATUS.md](STATUS.md)、用語は [ARCHITECTURE.md §1](ARCHITECTURE.md#1-用語)。

コマンドはリポジトリのルートで実行する。以下の省略形を使う（`.env` が無ければ `.env.example` に読み替える）。

```bash
# dev コンテナで1コマンド
DEV="docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm dev"
# ある run に対する rsi コマンド（<run> は --run で付けた名前）
RSI="$DEV python -m rsi.cli --config /data/pipeline/<run>/config/base.yaml --data-root /data/pipeline/<run>"
# GPU の割り当て（§1）をシェルに読み込む。以下の scripts/run_*.sh の例はこの後に実行する前提で、
# --urls と --train-gpu を書かない（RSI_REPLICA_URLS と RSI_TRAIN_GPU から取られる）
eval "$(scripts/runs/layout.sh env)"
```

`/data` はコンテナから見たデータ置き場（ホストでは `.env` の `RSI_DATA_ROOT`、既定 `/mnt/nvme/rsi-dd`）。

## 1. GPU の割り当てとレプリカ

### 1.1 割り当て（`.env` の1か所）

どの GPU で推論レプリカを動かし、どの GPU で学習するかは `.env` の変数（`INFER_GPUS`、`TRAIN_GPU`、正式な実験では `EVAL_GPUS`）だけで決まる。`make` のターゲット、`scripts/runs/*.sh`、`scripts/serve_trackb.sh` はここから読む（`scripts/runs/layout.sh`）。同名の環境変数を与えると `.env` より優先される（例：`INFER_GPUS=0,1,2,3 TRAIN_GPU=7 make serve`）。

| 変数 | 意味 |
|---|---|
| `INFER_GPUS` | ステージ（生成・学習側）の推論レプリカの GPU。1枚に1つ、並び順に `vllm0`、`vllm1`、…（ポート 8000、8001、…） |
| `EVAL_GPUS` | 評価専用のレプリカの GPU（空なら無し）。続きの `vllm<n>`、… になり、`RSI_EVAL_REPLICA_URLS` として export される。`TRAIN_GPU` とは重ねられない |
| `TRAIN_GPU` | 学習（train コンテナ）の GPU。1枚 |
| `RSI_EVAL_REPLICA_URLS` | 評価専用のサーバーがこの割り当ての外にあるときだけ、その URL（`.env` からだけ読む。`EVAL_GPUS` とは併用しない） |

レプリカは `INFER_GPUS` と `EVAL_GPUS` を合わせて最大4つ（compose の `vllm0`〜`vllm3`）。

| 構成 | `INFER_GPUS` | `EVAL_GPUS` | `TRAIN_GPU` | 使えるドライバ |
|---|---|---|---|---|
| **4枚・専用（既定）** | `0,1,2` | — | `3` | すべて（正式な実験を除く） |
| 4枚・正式な実験用 | `0,1` | `2` | `3` | すべて |
| 8枚の機械（compat.md で動かした構成） | `0,1,2,3` | — | `7` | すべて（正式な実験を除く） |
| 4枚・時分割（選択肢） | `0,1,2,3` | — | `3` | 1世代ずつ（`make generation`、`make shake`、`scripts/runs/*.sh`）だけ |

```bash
make layout                       # 割り当ての表示（nvidia-smi の枚数より大きい番号があれば警告）
eval "$(scripts/runs/layout.sh env)"   # 割り当てをシェルに読み込む（scripts/run_*.sh を直接使う前に）
```

`eval` は `RSI_REPLICA_URLS`（レプリカの URL）と `RSI_TRAIN_GPU`（学習 GPU）などを export する。`scripts/run_generation.sh`・`run_lineage.sh`・`run_meta_trials.sh`・`run_experiment.sh`・`run_selfwrite.sh`・`scripts/experiments/l2_*.sh` はこの2つを読む。**これらのスクリプトは `.env` を読まず、`RSI_TRAIN_GPU` も `--train-gpu` も無いと学習 GPU を 0（レプリカの GPU）にする。** `.env` を書き換えたら `eval` をやり直す。

**専用と時分割の違い。** vLLM のレプリカは1つで約91GB（重み 18GB＋KV キャッシュ 73GB、compat.md）を確保し、学習のピークは約60GB（勾配チェックポイントの既定設定）なので、同じ GPU で同時には動かない。

- 専用（既定）：推論3枚と学習1枚を分ける。どのドライバもそのまま動き、学習がレプリカを待つことはない。代わりに、学習していない間（ANALYZE〜SELECT、BUILD〜META）は GPU 3 が遊び、推論の段の壁時計は4枚より約4/3倍長い。
- 時分割：学習していない間は4枚とも推論し、TRAIN の間だけ GPU 3 のレプリカを止めてそこで学習する（`scripts/runs/generation.sh` が、SELECT まで → `vllm3` を停止 → TRAIN → `vllm3` を起動して健康になるまで待つ → BUILD 以降、と3回に分けて `run_generation.sh` を呼ぶ）。推論の段が最大で約25%短くなる一方、世代ごとにレプリカの再起動（約7分半）が1回入る。系譜ループ・メタ試行・実験・Level 2 の測定・自己編集のスクリプトは TRAIN の前にレプリカを止める手段を持たないので使えない（`make lineage` は拒否する。直接呼ぶと学習がレプリカと同じ GPU に載ってメモリ不足になる）。
- 目安：大きな世代（推論が数十 GPU 時間以上）を1つずつ回すなら時分割の方が速い。shake のような小さな世代や、系譜・メタ・実験を回すなら専用。既定を専用にしたのは、すべての手順が同じ割り当てで動くため。

**正式な実験を4枚で回す。** 実験ファイルに `formal: true` がある実験（E2、E3、E4、E6、E7、E8、E9、ablation）は、結論が独立した評価に依るので、`scripts/run_experiment.sh`（`rsi experiment`）が次を満たさない限り何も起動しない：世代・系譜の群がすべて `eval.isolation.enabled=true`（群が自分で設定する）で、評価用のレプリカ（`RSI_EVAL_REPLICA_URLS`、または設定の `eval.isolation.replica_urls`）が生成・学習側のレプリカ（`RSI_REPLICA_URLS`、無ければ `replicas.urls`）とサーバーを1つも共有しないこと。計画の最初の行は `preflight scripts/eval_isolation.sh probe`（保護領域が dev と train から読めないことの確認。失敗すれば `--keep-going` でも先へ進まない）。既定の割り当てでは評価専用のレプリカが無いので拒否される。4枚では生成・学習側のレプリカを減らして1枚を評価に回す：

```bash
scripts/eval_isolation.sh init               # ホストごとに1回（§7.7）
# .env: INFER_GPUS=0,1  EVAL_GPUS=2  TRAIN_GPU=3
make serve                                   # vllm0,1（ステージ用）と vllm2（評価専用、ポート 8002）
eval "$(scripts/runs/layout.sh env)"         # RSI_REPLICA_URLS=8000,8001、RSI_EVAL_REPLICA_URLS=8002、RSI_TRAIN_GPU=3
export RSI_MAX_CONCURRENCY=85                # 箱は最大3モデルを評価用の1レプリカに流す：3 × 85 ≤ 256（§1.2）
scripts/run_experiment.sh E8 --dry-run       # 計画（preflight の行から）
scripts/run_experiment.sh E8
```

- 得失：ステージのレプリカが2つになり、ロールアウトの壁時計は既定の約1.5倍。EVAL は評価用の1枚だけで回るので、既定の gate では 173〜259 GPU 時間がそのまま壁時計になる（§10.2）。E8・E9 の1世代 250 GPU 時間に収めるには gate の問題数を減らす必要がある（未決定）。`INFER_GPUS=0 EVAL_GPUS=1,2` にすれば EVAL は2枚、ステージは1枚。
- `RSI_MAX_CONCURRENCY` は箱とステージで共通なので、上のように下げるとステージ側も1レプリカあたり約43本になり、スループットが落ちる（同時64本で約2,100 tok/s、実測）。
- 時分割（評価用の GPU を TRAIN の間だけ学習に使う）は、同じ世代の中で TRAIN と EVAL が重ならないので原理的には可能だが、系譜ループと Level 2 のスクリプトにはレプリカを止めて起動し直す手順が無く、使えない。
- 系譜ループが節目（`lineage.sealed_generations`、E8 は G0・G3・G6）で呼ぶ `scripts/eval_isolation.sh sealed` は、明示した `--urls` だけを箱に渡し、`$RSI_EVAL_REPLICA_URLS` と `$RSI_REPLICA_URLS` は環境変数として箱に渡す。箱の中の `python -m rsi.eval.sealed` は `--urls`、`$RSI_EVAL_REPLICA_URLS`、`eval.isolation.replica_urls`、`$RSI_REPLICA_URLS`、`replicas.urls` の順に選ぶので、評価専用のレプリカがあればそちらで行われる（dry-run で確認。実行はしていない）。
- E2〜E7 と ablation は世代の群（1 run に1世代）で、各 run の EVAL も評価専用のレプリカだけで回る。実験ファイルは gate の大きさを変えていないので、既定の gate では1 run の EVAL がモデル2つ（候補と親）で 173 GPU 時間（τ = 1,900 の場合、§10.2）、この割り当てではそのまま壁時計になる。共通評価（§8.1）も評価用のレプリカで回る。

### 1.2 起動と停止

| 操作 | コマンド | 補足 |
|---|---|---|
| レプリカを起動 | `make serve` | `INFER_GPUS` と `EVAL_GPUS` の各 GPU に1つ（既定は GPU 0〜2、ポート 8000〜8002）。1つ約7分半（並行して起動） |
| 1レプリカだけ | `make serve-one` | `INFER_GPUS` の先頭の GPU、ポート 8000 |
| 起動の確認 | `make health` | 各レプリカ（評価専用も）の `/health` |
| ログ | `make logs` | Ctrl-C で抜ける |
| 載っているモデル | `curl -s http://127.0.0.1:8000/v1/models` | ベースと、ロード済みの `rsi-<ハッシュ>` |
| 停止 | `make stop` | serve・train・dev の各プロファイルを `docker compose down`。世代を回していないときに使う。Track B のレプリカは止まらない（`scripts/serve_trackb.sh down`） |
| 学習コンテナに入る | `make train-shell` | `TRAIN_GPU` の GPU |
| GPU の確認 | `make gpu-check` | ホストとコンテナの両方で `nvidia-smi` |

- レプリカは世代をまたいで動かしたままでよい。アダプタは各ステージが必要に応じて載せ替える（再起動したレプリカにも、必要になった時点で載せる）。
- レプリカ1組を同時に使ってよい run は1つ（2つだと互いのアダプタを外す）。
- `docker compose ... up vllm0` のように compose を直接使うと割り当てが渡らず、`vllm<i>` は GPU i になる。レプリカは `make serve` で起動する。
- 同時要求数：`RSI_MAX_CONCURRENCY`（既定 256）は「モデル1つあたり・全レプリカ合計」。EVAL は最大3モデルを同時に流すので、レプリカ3つでも1レプリカあたり 3 × 256 ÷ 3 = 256 本で、崩れの出た 512 本（§11.1）には届かない。レプリカを2つ以下にするなら下げる。

## 2. 1世代を回す

```bash
make generation GEN=0 RUN=main                  # = scripts/runs/generation.sh --gen 0 --run main
make generation GEN=0 RUN=main ARGS="--until SELECT --set strategy.train.params.loss=opsd"
scripts/run_generation.sh --gen 0 --run main    # 割り当てを読み込んだシェルなら直接でも同じ（専用構成のとき）
```

`scripts/runs/generation.sh` は割り当てどおりの `--urls` と `--train-gpu` を付けて `scripts/run_generation.sh` を呼ぶ（時分割の構成では §1.1 の3回に分けて呼ぶ）。`run_generation.sh` はホストから次の順に実行する。どの段階も完了済みの部分は飛ばす。

1. dev コンテナ：ANALYZE〜SELECT（経験が足りず PROPOSE に戻る場合もここ）
2. train コンテナ：TRAIN（オンポリシーの損失では dev と往復する。自動）
3. dev コンテナ：BUILD〜META

`eval.isolation.enabled` の run では、3 の前に評価ボックスが EVAL と PROMOTE を済ませる（§7.7）。

主な引数（全部は `scripts/run_generation.sh --help`）：

| 引数 | 意味 | 既定 |
|---|---|---|
| `--gen N` | 世代番号（必須） | `$RSI_GEN` |
| `--run NAME` | run の名前。データは `<データ置き場>/pipeline/NAME` | `main` |
| `--urls URLS` | レプリカの URL（カンマ区切り） | `$RSI_REPLICA_URLS`、無ければ設定の `replicas.urls` |
| `--train-gpu N` | 学習に使う GPU 番号 | `$RSI_TRAIN_GPU`、無ければ 0（割り当てを読み込めば `TRAIN_GPU`） |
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
| `scripts/runs/shake.sh [NAME] [追加引数]`（`make shake`） | 極小の世代0を最後まで（提案16、生徒4サンプル、経験下限2、出力上限6000、gate 各領域6問、SFT 1エポック）。レプリカと学習 GPU は §1 の割り当て。`RSI_CODE_VERSION` と `RSI_MAX_LORAS=4` を自分で設定する |
| `scripts/runs/generation.sh --gen N …`（`make generation`） | 割り当てどおりの1世代（§1.1）。`run_generation.sh` の引数をそのまま受ける。`--dry-run` は時分割の停止・起動のコマンドも表示する |
| `scripts/runs/layout.sh show｜env｜check` | 割り当ての表示・シェルへの読み込み・検査 |
| `scripts/runs/g0a.sh [追加引数]` | 小さめの世代0（提案300、生徒8サンプル、経験下限30、出力上限16000、gate 各領域200問） |
| `scripts/smoke_pipeline.sh` | PROPOSE〜SELECT だけ。レプリカは `SMOKE_URL`（既定 `http://localhost:8021/v1`）。`SMOKE_ADAPTER` を与えると学習を省いて BUILD〜META も通す |

## 3. 系譜を回す

```bash
make lineage RUN=main GENS=6                    # = scripts/run_lineage.sh --run main --gens 6（割り当てを読み込んで）
```

専用構成でだけ使える（時分割の構成では `make lineage` が拒否する。§1.1）。

各世代は、前の世代が BUILD で作った候補（学習先端）から学習する。gate の判定が改善確認・未確認・判定不能のどれでも同じで、改善を確認できない世代が何世代続いても系譜は止まらず、META も強制されない（2026-12-07 方針変更）。止まるのは `--gens` の世代数を終えたとき、`attention`（ステージ失敗・予算切れ・候補なしの世代の連続）のとき、手で止めたときだけ。候補を作れなかった世代（経験不足、発散）では学習先端は動かず、次の世代は同じ先端から学習する。系譜全体の判定は `$RSI status` の「verdict over the lineage」（改善を確認した世代／確認できず／判定不能）に出る。旧方式で4連続棄却により `stopped` で止まった run も、同じコマンドでそのまま続く（履歴は残る）。

スクリプトは状態を持たない。毎回 run に次に何が要るかを聞き（`rsi next`）、それを実行する。

| `rsi next` の答え | スクリプトの動作 |
|---|---|
| `run G` | `scripts/run_generation.sh --gen G`（開始または続き） |
| `meta-trials G` | `scripts/run_meta_trials.sh --gen G`、その後に世代 G をもう一度 |
| `attention G` | ステージ失敗、予算切れ、または候補なしの世代が `lineage.max_no_candidate`（2）回続いた。止まる（終了コード 2） |

| 引数 | 意味 |
|---|---|
| `--run NAME` | run の名前（既定 `main`） |
| `--gens N` | 世代 0〜N−1 が終わったら止まる（必須） |
| `--retry` | attention の世代を1回だけ再実行する（原因を直した後） |
| `--no-sealed` | sealed 評価を行わない |
| `--dry-run` | ループ全体のコマンドを表示するだけ（何も読まず、何も起動しない） |
| `--urls`、`--train-gpu` | `run_generation.sh` と同じ（既定は `RSI_REPLICA_URLS`／`RSI_TRAIN_GPU`）。META の試行にも使う |
| それ以外 | そのまま `run_generation.sh` に渡る（`--config`、`--set`、`--n-proposals` など）。毎回同じものを与える |

終了コード：0（指定の世代数が終わった）、2（要対応）、4（系譜の停止）、1（エラー）。

## 4. 状態を見る

| 知りたいこと | コマンド |
|---|---|
| 系譜、学習先端（次の世代の親）と最後に改善を確認したチェックポイント、系譜全体の判定、世代ごとのステージ完了・消費・判定理由 | `$RSI status`（`--gen N` で1世代、`--json` で機械可読） |
| 次に何が要るか | `$RSI next` |
| 1世代の集計（提案の妥当率と却下理由、p_S の分布、教師の段ごとの解決数、選別数、ステージごとの時間とトークン） | `$DEV python -m rsi.pipeline.report --config /data/pipeline/<run>/config/base.yaml --data-root /data/pipeline/<run> --gen N` |
| 実行の経過 | `<データ置き場>/pipeline/<run>/orchestrator/gen_NNNN/run_log.jsonl` |
| 学習の詳細 | `<データ置き場>/ckpt/pipeline/<run>/adapters/<ハッシュ16桁>/train_record.json` |
| 完了済みステージを再計算して保存結果と比べる | `$RSI replay --gen N --state STATE`（記録には書かない） |
| 実験の群どうしの比較（4指標） | `<データ置き場>/experiments/<ID>/common_eval/latest.json` が指す `report.json`（§8.1） |
| 1世代の親と候補の多ターンでの比較 | `python -m rsi.eval.compare generation --gen N`（§8.2） |

## 5. 中断からの再開

**同じコマンドをもう一度実行する。** これが基本。

- 完了したステージは飛ばされ、途中だったステージは最初からやり直す。モデルへの要求は保存済みの結果を使うので、再送されるのは未完了分だけ。TRAIN のサブステップ、EVAL のチャンク、TEACH の問題ごとの結果も個別に保存されている。
- 同じ世代を別のプロセスが実行中なら `generation N is being run by another process` で止まる。

再開時に起きうること：

| 表示 | 原因 | 対処 |
|---|---|---|
| `generation N was started with different inputs: code version … -> …` | 世代の途中でリポジトリのコミットが進んだ | 長い実行は最初から `RSI_CODE_VERSION=<固定ラベル>` を付ける（`shake.sh`・`g0a.sh` はそうしている）。起きた後なら、コードを戻すか、変更を承知で `--allow-drift` を付けて同じコマンドを実行 |
| `… track / base model / inference / gate / promotion settings changed` | 世代の途中で結果に影響する設定を変えた（`roles`、`track_b`、`benchmarks` 系、`diagnostic`、`tool_use` も含む） | 引数を元に戻す |
| `… strategy file changed` | 世代の途中で戦略を変えた | 引数を元に戻す。変えるのはその世代を終えてから |
| `… not started: generation budget exceeded …` | 予算切れ | 予算を上げて再実行（§10）。予算の変更はドリフトにならない |
| `… not started: stage <STATE> budget exceeded …` | 同じステージ実行の前のプロセス（落ちる前、コンテナを往復する前）の消費だけで、そのステージの予算を超えている（§10） | `budgets.stages.<STATE>` を上げて再実行 |
| `… served adapter file … has sha256 …, its checkpoint record names …`、`… the adapter changed after BUILD` | 評価するアダプタ（候補・親・最良祖先）の配信用ファイルが、BUILD で記録したハッシュと違う。何も採点されない | ファイルを BUILD 時の内容に戻す（記録の `served_hash` と一致すれば進む） |
| `X is not allowed in this container` | ステージを担当外のコンテナで実行した | `rsi run` を直接呼ばず `scripts/run_generation.sh` を使う |
| 終了コード 75 | ステージが別のコンテナでの続きを要求した | `run_generation.sh` 経由なら自動で処理される |

コードを直してから同じ世代を続けるときは `--allow-drift` を付ける（`run_generation.sh`・`scripts/eval_isolation.sh run` とも。完了済みステージはその記録のまま残り、以降のステージは新しいコードで走る。`manifest.json` の `code_version` は開始時の値のままなので、どのコミットで続けたかは実行ログに残す）。
系譜ループが attention で止まったら、`$RSI status --gen N` で理由を見て原因を直し、`scripts/run_lineage.sh … --retry` で再開する。

## 6. ロールバック

学習先端（次の世代の親）を取り下げ、1つ前の学習先端（判定にかかわらず、その前の世代が作った候補。最初の世代の前ならベースモデル）に戻す。学習先端を戻すのは、この運用者の判断だけである（gate の不合格では戻らない）。

```bash
$RSI rollback --reason "世代3の候補に問題が見つかった"
$RSI status                                       # training tip が戻ったことを確認
scripts/run_lineage.sh --run <run> --gens <N> …   # 同じコマンドで続行
$RSI adopt --ckpt <ckpt_id> --reason "…"          # 登録済みの任意のチェックポイントを学習先端にする（取り下げた候補を戻すときなど）
```

- 理由は必須。戻り先が無いと失敗する。
- 記録は消えない。系譜に `rolled_back`（`adopt` は `inherited`）イベントが追記され、次の世代はそれを親にする。

## 7. 任意機能の有効化

キーは `--set` で与えるか、設定ファイルに書く。検証状況は [STATUS.md](STATUS.md)。

### 7.1 一覧

| 機能 | キー | 既定 |
|---|---|---|
| メタ試行（Level 2） | `strategy.meta.enabled` | `false` |
| 勾配アライメント選別 | `strategy.select.params.gradient_mode` | `none` |
| 損失 | `strategy.train.params.loss` | `sft` |
| OPSD の発散 | `strategy.train.params.opsd.divergence`（`reverse_kl` / `jsd`）、`…opsd.jsd_beta` | `reverse_kl`、0.5 |
| OPSD の教師の同期 | `strategy.train.params.teacher_sync_steps` | なし（世代開始時のアダプタのまま） |
| 学習例の目標 | `strategy.select.params.target`（`shortest` / `any`） | `shortest` |
| ツール呼び出しを経た解を学習に使う | `strategy.select.params.include_tool_traces` | `true`（すべての損失） |
| 問題の型の配分 | `strategy.curriculum.params.families` | `{azr: 1}` |
| `tool_use` のツール呼び出し上限 | `tool_use.max_tool_calls` | `null`（要求の推論設定の値、0 なら `inference.standard.max_tool_calls`、それも 0 なら 16）。設定すると常にこちらが優先 |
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
make lineage RUN=main GENS=6 ARGS="--set strategy.meta.enabled=true"
```

系譜ループが「試行の計画（世代が終了コード 3 で止まる）→ `scripts/run_meta_trials.sh` → 決定」を自動でつなぐ。手で回す場合：

```bash
scripts/run_generation.sh --gen 2 --run main --set strategy.meta.enabled=true   # 終了コード 3
scripts/run_meta_trials.sh --run main --gen 2
scripts/run_generation.sh --gen 2 --run main --set strategy.meta.enabled=true   # META が決定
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

```bash
# OPSD の教師を、学習した更新が 200 に達するたびにその時点の生徒に置き換える（E4 の sync 群）
--set strategy.train.params.loss=opsd --set strategy.train.params.steps_per_round=100 \
--set strategy.train.params.teacher_sync_steps=200
```

- `teacher_sync_steps` は `steps_per_round` の倍数で、OPSD のラウンドを持つ損失（`opsd`、`sft_then_opsd`、`srt_then_opsd`）だけ。それ以外の損失に付けるか倍数でないと TRAIN が失敗する。ラウンドごとの教師のアダプタは `train_record.json` の `rounds` に残る。
- 1回の更新の損失は、その更新のすべてのマイクロバッチの重み付きトークン数の合計で正規化される（SFT、`srt` の相、OPSD、ループ自己蒸留、GRPO）。同じ例を `batch_size` と `grad_accum` でどう分けても、1回の更新の勾配は変わらない。

### 7.5 問題の型と tool_use

```bash
--set 'strategy.curriculum.params.families={azr: 2, bugfix: 1, math_sympy: 1, logic_z3: 1, tool_use: 1}'
```

名前は `azr`、`bugfix`、`logic_z3`、`math_sympy`、`tool_use`、`lean`。値は提案回数の配分の重み。

- `tool_use` の問題は `tool_use.max_tool_calls` の上限でツールを使って解かれる。設定すれば、標準推論が呼び出しを許していてもこちらが優先。未設定なら要求の推論設定の上限、それが 0 なら `inference.standard.max_tool_calls`、それも 0 なら 16。他の型の推論設定は変わらない。
- ツールループは前のターンを推論過程つきで送り返し、各ターンのダイジェストを記録する。オンポリシーのラウンドはエピソードを組み立て直してダイジェストと照合し、合わないもの（推論過程なしで送り返していた古い記録など）は学習に使わない（件数は TRAIN の notes に理由ごとに出る）。Track B のループ自己蒸留は `tool_use` の問題を使わない。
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
scripts/run_generation.sh --gen N --run main --set eval.isolation.enabled=true
scripts/run_lineage.sh --run main --gens 6 --set eval.isolation.enabled=true
```

- `run_generation.sh` が TRAIN の後で `scripts/eval_isolation.sh run --gen N --run <run>` を呼ぶ。中身は、dev で BUILD → 依頼書の作成 → evalbox で候補の受け入れ検査・gate の生成・評価・判定 → dev で箱の報告から EVAL と PROMOTE を記録。その後 META へ。
- 箱は EVAL と PROMOTE を一度に済ませるので、`--until EVAL` でも PROMOTE まで記録される。
- 箱に固定した設定や評価コードを変えたときは、運用者の判断で `scripts/eval_isolation.sh run … --accept-config` / `--accept-code`。同じ世代に別の候補を評価させるには `--allow-new-candidate`。いずれも箱に記録される。
- 確認：`scripts/eval_isolation.sh status`（件数）、`scripts/eval_isolation.sh audit --run main --gen N`（その世代の gate の台帳とコミットメントの照合）。
- 評価専用のレプリカを使うなら `eval.isolation.replica_urls`。4枚では §1.1 の「正式な実験用」の割り当て（`EVAL_GPUS=2`）で1枚を評価専用にする。`scripts/run_experiment.sh` の正式な実験は `RSI_EVAL_REPLICA_URLS` から自動で設定する。`run_generation.sh`／`run_lineage.sh` を直接使うときは `--set "eval.isolation.replica_urls=[$RSI_EVAL_REPLICA_URLS]"` を加える（`scripts/eval_isolation.sh run` は箱に `RSI_EVAL_REPLICA_URLS` を渡さないので、設定で与える）。
- Track B では、教師パス数のガード（`track_b.eval.teacher_passes_check`）を外さない限り併用できない（設定の読み込みでエラー）。
- `--private` で保存した自分のベンチマークは箱（別 uid）から読めないので評価できない（§7.8）。

### 7.8 自分のベンチマーク

手順の全体は [BENCHMARKS.md](BENCHMARKS.md)。最短：

```bash
$DEV python scripts/add_benchmark.py path/to/my_bench.yaml --check-only   # 検証だけ
$DEV python scripts/add_benchmark.py path/to/my_bench.yaml                # /data/bench/user/<名前>/ に保存
# 世代ループで使う
scripts/run_lineage.sh --run main --gens 6 --set 'benchmarks=[{name: my_bench, use: veto}]'
```

- 保存済みのベンチマーク（と取得済みの公開ベンチマーク）に近い自作問題は、設定に書かなくても SELECT が学習例から黙って落とす。
- 設定に書くと、steer 役割が ANALYZE の能力分析と出題ヒントに、gate 役割が昇格判定に、sealed 役割が sealed 評価に使われる。
- 世代ループでは設定キー `benchmark_plugins` を使う。環境変数 `RSI_BENCHMARK_PLUGINS` は `run_generation.sh` がコンテナに渡さない。
- 同梱の公開ベンチマークは使わなくてよい（取得は `scripts/fetch_benchmarks.py`）。

### 7.9 sealed の節目

```bash
scripts/run_lineage.sh --run main --gens 7 --set 'lineage.sealed_generations=[0, 3, 6]'
```

- 数字は「終わった世代の数」。0 はベースモデル（世代0の前）。最大4つ。
- 系譜ループが該当の時点で `scripts/eval_isolation.sh sealed` を呼ぶ。評価用ホームが要るので先に `scripts/eval_isolation.sh init`。
- 判定に使わない報告専用の評価で、1系譜につき4回まで（回数は保護領域の中で数える。上限は変えられない）。失敗すると系譜ループは止まる（その節目を飛ばして学習を進めない）。飛ばすなら `--no-sealed`。
- 1回の使用は1つの評価。同じ節目・同じモデルの再実行は、最初と同じ条件なら続き（終わったチャンクを再利用）になる。最初の実行で保存した定義（`definition.json`：問題、seed、推論設定、モデル、公開ベンチマークの sealed 半分、自分のベンチマークの問題）と何か1つでも違うと（`--limit` を変えた・外した、`--no-public` の有無、推論設定や seed が変わった、ベンチマークの問題が変わった）、何も送らず結果も再利用せずに `SealedChanged`（`this sealed use (…) was started as another evaluation; it differs in: …`）で止まる。この拒否は使用回数を消費しない。続けるなら最初と同じ条件で再実行し、別の条件で測るなら別の節目名（`--milestone`）にする。後者は新しい使用として1回数える。
- 箱の中の `python -m rsi.eval.sealed` は、`--urls` が無ければ `$RSI_EVAL_REPLICA_URLS`、`eval.isolation.replica_urls`、`$RSI_REPLICA_URLS`、`replicas.urls` の順にサーバーを選ぶ。`scripts/eval_isolation.sh sealed` は明示した `--urls` だけを渡す。
- sealed の問題は、手続き生成の sealed 分割、設定した自分のベンチマークの sealed 役割、**データ置き場に取得済みの公開ベンチマークがあればその sealed 半分**。系譜ループは公開分を外すオプションを渡さない。公開ベンチマークを使わない方針なら、`<データ置き場>/bench/` に公開ベンチマークを置かないか、`--no-sealed` で回して節目ごとに手で実行する：

  ```bash
  scripts/eval_isolation.sh sealed --lineage main --milestone G3 --no-public \
    --adapter /data/ckpt/pipeline/main/adapters/<ハッシュ16桁>/vllm      # ベースモデルなら --base
  ```

  現行チェックポイントの配信用ディレクトリは `$DEV python -m rsi.pipeline.meta --config … --data-root … adapter --ckpt current` で出る。このマシンの `/mnt/nvme/rsi-dd/bench` には公開ベンチマークが取得済みで残っている。

### 7.10 公開ベンチマークの拒否権

`--set eval.public_veto.enabled=true`。取得済みの公開ベンチマークの gate 半分で候補と最良祖先を比べ、有意に悪いときだけ昇格を止める。要求数は1世代 `eval.public_veto.max_requests`（4000）まで。自分のベンチマークを `benchmarks` に書いた場合、この拒否権は「設定していない同梱ベンチマークで `use: veto` のもの」に限られる。

### 7.11 Track B

4枚構成では Track B のレプリカは Track A のレプリカと同じ GPU を使うので、先に Track A を止める。既定では `INFER_GPUS` から `TRAIN_GPU` を除いた GPU を生徒用（前半、最大2枚）と教師用（残り、最大2枚）に分ける。既定の割り当てでは生徒 GPU 0,1（ポート 8010、8011）、教師 GPU 2（ポート 8012）、学習 GPU 3。

```bash
RSI_MODEL=thinkingmachines/TML-d24-varloop-research make fetch-model   # 重みの取得
make stop                         # Track A のレプリカを止める（GPU 0〜2 を空ける）
scripts/serve_trackb.sh up        # 生徒用（1パス）と教師用（3パス）。1つ約8分。最後に export の3行を表示する
scripts/serve_trackb.sh status
$DEV python -m rsi.pipeline.trackb check configs/track_b.yaml   # 設定の検証と表示

# up が表示した3行をそのまま実行する（既定の割り当てなら次のとおり）。Track A の割り当てを読み込んだ
# シェルでも、これで生徒パス数のレプリカと教師パス数のレプリカ（8012 だけ）に向く
export RSI_REPLICA_URLS=http://127.0.0.1:8010/v1,http://127.0.0.1:8011/v1
export RSI_TRACKB_TEACHER_URLS=http://127.0.0.1:8012/v1
export RSI_TRAIN_GPU=3
scripts/run_generation.sh --gen 0 --run tb --config configs/track_b.yaml --set strategy.select.min_experiences=1

scripts/serve_trackb.sh down      # Track A に戻すなら、その後 make serve と eval "$(scripts/runs/layout.sh env)"
```

| `serve_trackb.sh` の引数 | 既定 |
|---|---|
| `--student-gpus LIST` / `--teacher-gpus LIST` | `TRACKB_STUDENT_GPUS` / `TRACKB_TEACHER_GPUS`（`.env` か環境変数）、空なら上の分け方（各最大2枚。`none` で起動しない） |
| `--student-passes N` / `--teacher-passes N` | 1 / 3 |
| `--model ID` | `thinkingmachines/TML-d24-varloop-research` |
| `--no-wait`、`--dry-run` | — |

- `up` は、選んだ GPU で Track A のレプリカが動いていれば止まる（`make stop` を促す）。`TRAIN_GPU` を含めると警告する。
- 8枚の機械で Track A と並べるなら `.env` に `TRACKB_STUDENT_GPUS=4,5`、`TRACKB_TEACHER_GPUS=6,7` を書き、`TRAIN_GPU` をそれと重ならない番号にする（または Track B の枚数を減らす）。
- E5 の `teacher5` 群は教師用レプリカを5パスで起動し直す（`--teacher-passes 5`）。4枚構成では教師用は1つなので、群ごとに起動し直して順に回す。
- 時分割の構成（§1.1）の自動の停止・起動は Track A のレプリカだけが対象。Track B は専用構成で回す。
- ループ自己蒸留は検証済みの解を要さないが、状態機械は TRAIN の前に `select.min_experiences` 件の経験を要求する。蒸留だけの run では上のように 1 に下げる。
- 設定項目は §9.7。学習だけを試すなら `scripts/train_loop_sd.py`（train コンテナ）。

### 7.12 自己編集（E10）

世代ループとは別の手順。ホストのドライバが run の状態を見て、次の段を正しいコンテナで実行する。

```bash
scripts/run_selfwrite.sh --run e10 --generations 1   # 1世代だけ（レプリカと train GPU は割り当てから）
scripts/run_selfwrite.sh --run e10                   # 停止規則が働くまで
scripts/run_selfwrite.sh --run e10 --status
```

| 引数 | 意味 |
|---|---|
| `--run NAME` | run の名前（必須） |
| `--urls URLS` | レプリカ（review・propose・grade が使う。`--status` 以外は必須。既定 `$RSI_REPLICA_URLS`） |
| `--train-gpu N` | train コンテナの GPU（既定 `$RSI_TRAIN_GPU`、無ければ 0。レプリカと重ねない） |
| `--generations N` / `--until STEP` | 今回進める世代数 / この段の後で止める |
| `--candidates K`（8）、`--max-rank R`（64）、`--max-barren N`（3）、`--max-generations N`、`--parent-adapter DIR` | run の設定。最初の実行で固定される |
| `--init-arg ARG` | `run_selfwrite.py init` のその他の引数を1語ずつ |
| `--dry-run` | 進行中の世代のコマンドを表示するだけ |

- データは `<データ置き場>/selfwrite/<run>/` と `<データ置き場>/ckpt/selfwrite/<run>/`。
- 世代ループが使っているレプリカでは実行しない（アダプタの枠を取り合う）。4枚構成ではレプリカが1組しか無いので、世代を回していないときに実行する。

## 8. 実験と Level 2 の測定

PLAN §8 の各実験は `configs/experiments/E0.yaml`〜`E10.yaml` と `ablation.yaml` に定義されている。2026-12-05 時点で、全実験の全群が「いまのパイプラインで実行できる」と表示される（`--list` に `NOT RUNNABLE YET` は無い）。実モデルで実行済みという意味ではない。

```bash
scripts/run_experiment.sh E3 --list                       # 仮説・対照・独立変数・各群・最後の共通評価
scripts/run_experiment.sh E3 --dry-run                    # 実行されるコマンド
scripts/run_experiment.sh E3 --arm opsd-jsd --seeds 1     # 1群・1 seed（共通評価は含まない）
```

| 引数 | 意味 |
|---|---|
| `ID` | `E0`〜`E10`、`ablation`、または実験ファイルのパス |
| `--arm NAME` | 1群だけ（既定は実行できる全群）。1群だけのときは共通評価を計画に入れない |
| `--seeds N` | 群あたりの学習 seed 数（既定は実験の値）。共通評価にも渡る |
| `--common-eval` | 共通評価（§8.1）だけを実行する。群の run が終わった後に使う |
| `--list` / `--dry-run` | 説明だけ / コマンドの表示だけ |
| `--keep-going` | 失敗しても次のコマンドへ進む（正式な実験の `preflight` の失敗では止まる） |

- 生成されるコマンドは `--train-gpu` を含まない。先に `eval "$(scripts/runs/layout.sh env)"` で `RSI_TRAIN_GPU` と `RSI_REPLICA_URLS`（と `RSI_EVAL_REPLICA_URLS`）を export する（しないと学習 GPU は 0）。専用構成でだけ使える。
- **正式な実験**（`formal: true`。E2、E3、E4、E6、E7、E8、E9、ablation）は、世代を回す各群の評価が評価ボックスで、生成・学習側とサーバーを共有しない評価用レプリカの上で行われる場合にだけ始まる。満たさなければ `rsi experiment` が理由を群ごとに挙げて何も起動しない。計画は `preflight scripts/eval_isolation.sh probe` から始まり、各群のコマンドには `--set eval.isolation.enabled=true`（実験ファイルの上書き）と、`RSI_EVAL_REPLICA_URLS` から作った `--set 'eval.isolation.replica_urls=[…]'` が付く。4枚での割り当ては §1.1。同じ群を試しに回すだけなら `scripts/run_lineage.sh` / `run_generation.sh` を直接使う（正式な実験としては数えない）。
- 実験ファイルは gate の大きさを変えていないので、世代の群の各 run の EVAL は既定の gate（§10.2）で走る。
- 各群は `<ID>-<群>-s<seed>` という別の run になる（世代の群では、seed s はその run の世代 s）。Track B の群（E5、E1 の `passes*`・`loopcd*`）は `configs/track_b.yaml` を使い、`RSI_REPLICA_URLS` は未設定か生徒パス数のレプリカにする。E10 の群は `scripts/run_selfwrite.sh`。
- E0 の各群（`scripts/run_eval.py`）は `configs/base.yaml` の `inference.standard`（出力上限 8192 を含む、gate と同じ標準推論）を使い、effort の群は effort だけを変える。`revision`・`tool-use` 群は多ターンのスイート（ARCHITECTURE.md §10）。結果 `/data/runs/E0-<群>-s<seed>.jsonl` の隣に条件ファイル `.meta.json` が書かれ、`scripts/experiments/compare_runs.py A.jsonl B.jsonl` は条件の違う2ファイルを対にしない（終了コード 2。`--allow-different-conditions` で無視）。

### 8.1 実験を最後まで：各群と共通評価

群ごとの gate は候補ごとのハッシュから引くので問題が違い、群どうしを対にできない。`common_eval` 節のある実験（E2、E3、E4、E6、E7、ablation）では、`rsi experiment` が全群のコマンドの後に**共通評価** `scripts/experiments/common_eval.sh <ID>` を置く。全群の候補とベースモデルが、全候補が決まった後に引く1つの問題集合を、同じ推論 seed・実験の標準推論で解く（仕組みは ARCHITECTURE.md §10）。

```bash
# 正式な実験：§1.1 の「4枚・正式な実験用」の割り当てで make serve を済ませておく
eval "$(scripts/runs/layout.sh env)"          # RSI_REPLICA_URLS、RSI_EVAL_REPLICA_URLS、RSI_TRAIN_GPU
export RSI_MAX_CONCURRENCY=85                 # §1.1（評価用のレプリカが1つ）
scripts/run_experiment.sh E3 --dry-run        # preflight → 各群・各 seed の run → common_eval.sh E3
scripts/run_experiment.sh E3                  # 順に実行。中断したら同じコマンド
scripts/run_experiment.sh E3 --common-eval    # 共通評価だけ（群が全部終わった後）
scripts/experiments/common_eval.sh E3 --seeds 1 --allow-incomplete   # 直接。終わった run だけで
```

`scripts/experiments/common_eval.sh` は dev コンテナで `python -m rsi.eval.compare experiment <ID>` を実行する。隔離しない実験ならそこで評価して終わる。正式な実験（または設定・群の run が `eval.isolation.enabled` の実験）では、dev 側は依頼書 `<データ置き場>/experiments/<ID>/common_eval/request.json` を書いて終了コード 3 で終わり、スクリプトが続けて evalbox で `python -m rsi.eval.compare box --request …`、dev で `python -m rsi.eval.compare fetch --request …` を実行する。

| `common_eval.sh` の引数 | 意味 |
|---|---|
| `ID` | 実験（`E3` など） |
| `--seeds N` | 群あたりの学習 seed 数（既定は実験の値） |
| `--allow-incomplete` | 終わっていない run があっても、終わった run だけで評価する（結果は不完全と記される）。既定では止まる（終了コード 2） |
| `--dry-run` | 何を評価するか（隔離時は依頼書の中身）を表示するだけ。派生した設定は `common_eval/config/` に書かれる |
| `--items-per-domain N`、`--inference-seeds M`、`--suites standard,revision,tool_use` | 実験ファイルの `common_eval` 節（§9.10）の値を置き換える |
| `--accept-config` | 箱に固定した実験の設定のコピーを置き換える（運用者の判断） |

- レプリカ：隔離しないときは `$RSI_REPLICA_URLS`（無ければ設定の `replicas.urls`）。箱では `$RSI_EVAL_REPLICA_URLS`（無ければ `eval.isolation.replica_urls`）で、評価専用のレプリカでなければならない。隔離時に dev 側で `RSI_EVAL_REPLICA_URLS` も `eval.isolation.replica_urls` も無いと止まる。
- 対象の run：各（群, seed）の run の世代 seed の候補。候補なしで終わった run（経験不足、発散）はベースモデルで代表させ、そう記す。別のベースモデルで学習した run があると止まる。各候補の配信用ファイルは、run が記録した `served_hash` と照合してから配信する。
- 中断したら同じコマンド。終わったチャンクから続く（終わったチャンクは再計算も再計上もしない）。消費は実験の台帳（§10.3）に入り、取り置き（`common_eval.reserve_gpu_hours` または見積もり）は群より先に確保される。
- 量：既定（`common_eval: {}`）では、評価するモデルは「群の数 × 学習 seed 数 + ベースモデル」で、各モデルが標準の問題を 5領域 × 1,000問 × 推論 seed 数（既定 `gate.seeds_per_item` = 3）= 15,000 回解き、さらに自己修正とツール使用のスイートを解く。例えば E3（7群 × 3 seed）では22モデル、標準の問題だけで 330,000 要求（計算）。

結果：

| 場所 | 内容 |
|---|---|
| `<データ置き場>/experiments/<ID>/common_eval/latest.json` | 最新の結果ディレクトリ（`dir`）、seed へのコミットメント、完全か（`complete`）、箱で評価したか（`in_box`） |
| `…/common_eval/<コミットメント16桁>/report.json` | 全モデル・全スイートの4指標（正解率、API 呼び出し数、出力トークン、所要時間）と比較（対照でない各群 × 各対照群、各群 × ベースモデル。学習 seed をまとめた下限と seed ごと） |
| `…/<コミットメント16桁>/manifest.json`、`<スイート>/<ラベル>.jsonl` | 隔離しないときだけ。モデル・ハッシュ・推論設定・大きさと、モデルごとの項目別の結果（ラベルは run 名とベースモデルの `base`）。箱で評価したときは保護領域に残り、ここには `report.json` だけが来る |

```bash
$DEV python -m rsi.eval.compare report /data/experiments/E3/common_eval        # 要点の表示（隔離しないときは report.json を作り直す）
$DEV python scripts/experiments/compare_runs.py --experiment /data/experiments/E3/common_eval   # 項目別の結果から比較を作り直す（隔離しないときだけ）
```

### 8.2 1世代の親と候補を多ターンのスイートで比べる

gate は1問1要求なので、API 呼び出し数の変化はここで見る（スイートは ARCHITECTURE.md §10）。隔離しない run だけで使える（隔離した run では拒否される）。run の環境で実行する：

```bash
docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm \
  -e RSI_REPLICA_URLS="$RSI_REPLICA_URLS" -e RSI_CKPT_DIR=/data/ckpt/pipeline/<run> \
  -e RSI_CKPT_SERVE_PREFIX=/ckpt/pipeline/<run> dev \
  python -m rsi.eval.compare generation --gen N \
    --config /data/pipeline/<run>/config/base.yaml --data-root /data/pipeline/<run>
```

- 既定のスイートは `revision,tool_use`（`--suites` で変える。`standard` も可）。問題の seed は候補の `served_hash` から導き、その run がその世代までに引いた gate の問題を除く。標準推論は run の設定のもの。
- 大きさは `--items-per-domain`（既定 200。自己修正の問題はここから領域ごとに 200 まで）、`--inference-seeds`（既定 `gate.seeds_per_item`）。ツール使用はテンプレートあたり 30 問。
- 結果は `<データ置き場>/pipeline/<run>/pipeline/compare/gen_NNNN/<コミットメント16桁>/`（`--out` で変える）の `report.json` と項目別の結果。候補がまだ無ければ終了コード 2。

### 8.3 Level 2 の測定

スクリプトには `--help` があり、`--dry-run` は何も読まない：

```bash
scripts/experiments/l2_self_gain.sh --run main --gens "0 1 2 3 4 5"               # L2a
scripts/experiments/l2_improver.sh --run main --gens "0 3 6" --seeds 3            # L2b
scripts/experiments/l2_branch.sh --run main --seeds 2                             # L2c（分岐点 1〜6）
$DEV python -m rsi.eval.l2 report --run-root /data/pipeline/main                   # 集計（rsi status にも出る）
```

- 系譜のチェックポイントの指定：`gen:G` は世代 G が出発したチェックポイント M_G。まだ始まっていない世代（系譜の次の世代）なら、直前の世代が終わった時点の学習先端（その世代の候補。判定は問わない。候補が無ければその親）。`after:G` は世代 G の終わりの学習先端。ほかに `current`、`base`、`cand:G`（`rsi/pipeline/meta.py` の `resolve_ckpt`）。例えば `run_lineage.sh --gens 6`（世代0〜5）の後の M_6 は `gen:6` で、世代6が始まっていなくても解決される。
- 各スクリプトは派生 run を始める前に、必要な世代（分岐点）と seed を `<データ置き場>/pipeline/<run>/l2/<測定>/plan.json` に記録する。後から一部の世代だけで呼んでも要件は減らない。候補なしで終わった派生 run はその seed を欠けたままにし、集計は揃った seed だけを使って、欠けているものを列挙する。
- `rsi status` は L2c（E9）の判定を `supported`／`not_supported`／`incomplete` で示す。計画したすべての分岐点に3群（進化後・世代0・ランダム）の全 seed が揃うまでは `incomplete`。
- L2c の分岐点 g は M_g で、進化後の戦略は世代 g−1 の META がその M_g から試行して選んだもの。6世代（0〜5）の系譜で分岐点は g = 1〜6（既定）。g = 0 には進化後の戦略が無い（世代0の戦略そのもの）ので、`--gens "0 …"` で加えると同条件の対照（`same_condition`）として報告され、判定には入らない。世代 g−1 の META が試行に使った分は進化後の群の予算から引かれる。

## 9. 設定リファレンス

設定は厳格で、どの階層でも未知のキーはエラーになる。型と既定値は `rsi/orchestrator/config.py`、`rsi/meta/strategy_schema.py`、`rsi/pipeline/*.py` から取った。「固定」が ○ のキーは世代の開始時に固定され（結果ハッシュに入る）、途中で変えるとドリフトになる。△ は既定値から変えたときだけ固定される。

### 9.1 基本設定（`configs/base.yaml`）

| キー | 型 | 既定（コード）／`base.yaml` の値 | 固定 | 意味 |
|---|---|---|---|---|
| `data_root` | 文字列 / null | null | | run のルート。null なら `$RSI_DATA_ROOT`、それも無ければ `./data`。`run_generation.sh` は上書きする |
| `track` | `A` / `B` | `A` | ○ | 系統 |
| `base_model` | 文字列 | 必須／`thinkingmachines/Inkling-2-Mini` | ○ | レプリカ上のベースモデル名 |
| `stage_set` | 文字列 | `real` | | `fake` は GPU 不要の代役（テスト用） |
| `replicas.urls` | URL のリスト（1つ以上、重複不可） | 必須／ポート 8000〜8003 | | レプリカ。`--urls`／`RSI_REPLICA_URLS` が優先。`make` と `scripts/runs/*.sh` は §1 の割り当ての URL を渡すので、ここは直接呼んだときの予備（既定の割り当てでは 8003 は無い） |
| `inference.standard.reasoning_effort` | `medium` か 0〜0.99 | 必須／`medium` | ○ | 標準推論の effort。数は送信時に最も近い名前（none / minimal / low / medium / high / xhigh）へ変換 |
| `inference.standard.max_tokens` | 正の整数 | 必須／8192（仮置き） | ○ | 標準推論の出力上限 |
| `inference.standard.max_tool_calls` | 0 以上の整数 | 0 | ○ | 標準推論のツール呼び出し上限 |
| `gate.power` | マップ / null | null／`{mde_pp: 2.0, power: 0.8, alpha: 0.0083}` | ○ | gate を検出力から決める（`rsi/eval/sizing.py`）：検出したい最小の改善・検出力・片側水準（世代数で補正済み）・不一致率（`discordance`、既定 0.15。`discordance_file` に実測値があればそれ）・デザイン効果。`base.yaml` では1領域 786 問 |
| `gate.items_per_domain` | 正の整数 / null | null（`power` から計算） | ○ | 書けばそれを使う（小さな試験）。`sizing.mde_for` が検出できる差を示す |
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
| `tool_use.max_tool_calls` | 正の整数 / null | null | △ | `tool_use` の問題1回あたりのツール呼び出し上限。設定すれば要求の推論設定の上限より優先。null は要求の推論設定の上限（標準推論なら `inference.standard.max_tool_calls`）、それが 0 なら 16。共通評価・多ターンのスイートのツール使用もこの上限 |
| `diagnostic.enabled` | 真偽 | false | △ | ANALYZE の診断用セット |
| `diagnostic.items_per_template` | 正の整数 | 2 | △ | テンプレートあたり問題数 |
| `diagnostic.seeds_per_item` | 正の整数 | 1 | △ | 推論 seed 数 |
| `benchmarks`、`benchmark_plugins`、`benchmark_eval.*` | §9.2 | なし | △ | 自分のベンチマーク |
| `benchmark_eval.gate.insufficient` | `stop` / `continue` | `stop` | | 対象領域の gate が必須の証拠に届かないとき、世代を始めない（`stop`）か、記録して続ける（`continue`。判定は insufficient_evidence） |
| `domain` | 文字列 / null | null | ○ | 対象領域のプロファイル（docs/DOMAINS.md）。データは run のルート、無ければ共有のデータルートの取り込みを使う |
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
| `meta.domain_dev_calls` | 0 以上 | 48 | 対象領域があるとき、meta_dev セットを書く提案の回数（その役割の運用者の評価項目に加える） |
| `meta.halving_rungs` / `meta.halving_eta` | 1〜4 / 2〜4 | 1 / 2 | successive halving：全試行をまず 1/eta^(rungs−1) の大きさ・予算で学習し、段ごとにモデルの提案の上位 1/eta だけを eta 倍で続ける（現行・ランダムは常に続ける）。決定には段ごとの切り捨て・GPU 時間・短い試行と最終の順位相関が残る |

採用の規則（`rsi.meta.controller.decide`）：全試行は同じモデルから始まる。最良の挑戦者は、対になった改善の下限が 0 を超え、かつ実測の GPU 時間が現行の 1.25 倍以内のときだけ採用（精度の経路）。そうでなければ、現行の 0.8 倍以下の GPU 時間で下限が −1pp を超える挑戦者を採用する（効率の経路）。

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
| `stop.patience` | 整数 | 1〜10 | 2 | `stop.params.early_stop: true` のとき、途中評価が改善しないラウンドを何回まで許すか（既定では打ち切らず設定したラウンドまで続ける） |

項目間の制約：配分の重みの少なくとも1つは正、`start_level ≤ max_level`、`w_align`・`w_novelty`・`w_brevity` が全部 0 ではない。
効く条件：`select.w_*` は `gradient_mode` が `none` 以外のとき、`train.rounds`・`steps_per_round`・`stop.patience` はラウンド制の損失のとき、`train.top_k` は OPSD のとき。
手書きの戦略ファイルでは範囲外の値も書けるが、ホワイトリストと同じ名前を `params` に書くなら型は一致させる（読み込み時に検査）。範囲外の戦略からはメタ制御は探索できない。

### 9.6 ホワイトリスト外の `params`（手書きの戦略ファイル用）

括弧内は既定。型の合わない値はステージの失敗になる。

| 節 | キー |
|---|---|
| `student.params` | `schedule`（なし。例 `[2, 4, 8]`：少ない標本から始め、まだ信号がある問題にだけ足す）、`stop_failed_after`（4） |
| `curriculum.params` | `skill_quota_fraction`（0.6。対象領域の技能の最低枠が提案回数に占める上限）、`families`（`{azr: 1}`）、`adaptive_difficulty`（true）、`reasoning_effort`・`max_tokens`（提案1回の推論設定。既定は標準推論）、`kinds`（AZR の種類。既定は3つ全部）、`n_refs`（3）、`n_inputs`（6）、`max_similarity`（0.85。AZR の近似重複の閾値）、`difficulty_gain`（0.5）、`difficulty_min_step`（0.02）、`difficulty_min_tasks`（4）、`pool_max`（256）、`pool_max_tries`（3）、`proposer_reward_threshold`（0.2）、`lambda_rep`（0.5） |
| `teacher.params` | `k_schedule`（L2 のサンプル数の列）、`max_revisions`、`search_children`（3）、`search_beam`（4）、`search_expansions`（6）、`search_depth`（3）、`search_history`（2）、`adaptive_start`（true）、`cost_min_runs`（8）、`retry_pool`（true）、`skip_when_verified`（0。生徒の検証済み標本がこの数以上ある問題は教師に回さない）、`hard_budget_factor`（1.0。生徒が一度も解けなかった問題の教師予算の倍率）、`reasoning_effort`・`max_tokens`（1サンプルの推論設定。既定は標準推論）、`max_parallel`（16）、`task_concurrency`（32） |
| `select.params` | `target`（`shortest`。`any` も可）、`include_tool_traces`（true）、`max_similarity`（0.9。1 でフィルタなし）、`max_examples`（なし）、`include_reasoning`（true）、`max_retain`（512）、`gradient_mode: random`（対照群）、`sketch_dim`、`fallback_modes`、`reference_max`（64）、`retain_max`（32）、`previous_max`（256）、`max_seq_len`（4096。これより長い例は SELECT で落とし、その費用を記録）、`long_lane_max_seq_len`（なし。ツールのエピソードや生徒が解けなかった問題はこの長さまで残し、TRAIN の SFT 相をこの長さで学習）、`retain_mix`（0。過去に検証済みの例を混ぜる割合）、対象領域では `max_per_material`（8）と `skill_floors`（プロファイルの `min_train_items`） |
| `train.params` | `loss` に `srt_then_opsd` も可。`rank` または `lora_rank`（新しいアダプタのランク。16。続きの学習では変えられない）、`epochs`（3）、`max_steps`、`batch_size`（4）、`grad_accum`（1）、`max_batch_tokens`、`max_seq_len`（4096。これより長い例は落ちる）、`warmup_steps`（5）、`schedule`（cosine）、`weight_decay`（0）、`max_grad_norm`（1.0）、`gc_keep_layers`（0）、`base`（`unsloth/Inkling-2-Mini`）、`alpha`（以上は SFT 相のトレーナー引数）、`teacher_sync_steps`（なし。OPSD のラウンドだけ。`steps_per_round` の倍数。学習した更新数がこの値の倍数に達するたびに教師をその時点の生徒に置き換える。なしなら世代開始時のアダプタのまま。§7.4）、`rollouts_per_task`（opsd 1、grpo 4）、`lambda_len`（0.1）、`privileged_reasoning`（false）、`teacher_cache`（false）、`opsd`・`grpo`（各トレーナーへの追加引数のマップ。`opsd` には `divergence`（reverse_kl / jsd）、`jsd_beta`（0.5）、`max_output_tokens` など）、`probe_items_per_template`（2）、`probe_seeds`（1）、`train_proposer`（false）、`srt_failures_per_task`（1）、`est_gpu_s`（学習時間の見積もりを直接与える）、`lora_modules`（配信できる attention の射影の完全な名前だけ）・`lora_layers`・`gradient_checkpointing`・`head`（`positions` で必要な位置だけ LM head）・`head_chunk`・`reuse_base`（SFT 相と全ラウンドのトレーナーへ。学習前に検査）、`domain_dev_calls`（32。対象領域の train_dev セットを書く提案の回数）、`dapt`（`loss: dapt_then_sft` の継続事前学習の引数） |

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
| `INFER_GPUS` | `0,1,2` | 推論レプリカの GPU（§1.1）。`make serve` などが `INFER_GPU_<i>` に分けて compose に渡す |
| `TRAIN_GPU` | `3` | 学習の GPU（§1.1）。train コンテナの既定。`scripts/run_*.sh` は呼び出しごとに `TRAIN_GPUS` で上書きする |
| `TRACKB_STUDENT_GPUS` / `TRACKB_TEACHER_GPUS` | 空 | Track B のレプリカの GPU（§7.11）。空なら `INFER_GPUS` から `TRAIN_GPU` を除いて分ける |
| `HF_HUB_OFFLINE` | `0` | レプリカの Hugging Face オフライン動作 |

`.env.example` に無いが compose が読む変数：`RSI_EVAL_UID` / `RSI_EVAL_GID`（評価ボックスの uid / gid、既定 64020）、`RSI_VARLOOP_MODEL`、`TRACKB_S0_GPU` などの Track B 用（`scripts/serve_trackb.sh` が設定する）、`INFER_GPU_<i>`（`make` が `INFER_GPUS` から作る。無いと `vllm<i>` は GPU i）、`TRAIN_GPUS`（`scripts/run_*.sh` が呼び出しごとに設定。`TRAIN_GPU` より優先。古い `.env` に残っていると `scripts/runs/layout.sh` が警告する）、`VLLM_GPU`（`vllm-adhoc` 用）。

### 9.9 設定では変えられない値

| 値 | 場所 |
|---|---|
| 昇格の閾値（[ARCHITECTURE.md §10](ARCHITECTURE.md#10-評価と昇格規則)） | `rsi/eval/promote.py` の `PromotionConfig` |
| PROPOSE の再試行閾値 20%、PROPOSE への戻り最大2回、発散時の学習率 ×0.5（棄却が続いても META の強制・系譜の停止はしない） | `rsi/orchestrator/state_machine.py` |
| 検証器の偽陽性検査の大きさと閾値 | `rsi/pipeline/verify.py` |
| 勾配選別の GPU 時間上限（学習時間の見積もりの 20%） | `rsi/pipeline/train.py` |
| sealed の使用回数上限（4） | `rsi/eval/sealed.py` |
| メタ試行の予算割合の上限（10%） | `rsi/orchestrator/config.py` |

### 9.10 実験ファイルの `formal` と `common_eval`（`configs/experiments/*.yaml`、スキーマは `rsi/orchestrator/config.py` の `ExperimentSpec`）

| キー | 型 | 既定 | 意味 |
|---|---|---|---|
| `formal` | 真偽 | false | 正式な実験。世代・系譜の群がすべて `eval.isolation.enabled` で、評価用のレプリカが生成・学習側と別でなければ `rsi experiment` が何も起動しない（§1.1、§8）。`true` は E2、E3、E4、E6、E7、E8、E9、ablation |
| `common_eval` | マップ / null | null（共通評価なし） | 群の後の共通評価（§8.1）。`{}` で下の既定値。E2、E3、E4、E6、E7、ablation が `{}` |
| `common_eval.arms` | 群名のリスト | `[]`（実行できる世代の群すべて） | 評価する群。世代の群でなければエラー |
| `common_eval.suites` | `standard` / `revision` / `tool_use` のリスト | 3つ全部 | 解かせるスイート（ARCHITECTURE.md §10） |
| `common_eval.items_per_domain` | 正の整数 / null | 1000 | 標準の問題の領域あたり問題数。null なら `gate.items_per_domain` |
| `common_eval.inference_seeds` | 正の整数 / null | null（`gate.seeds_per_item`） | 推論 seed 数 |
| `common_eval.revision_items_per_domain` | 正の整数 | 200 | 自己修正の問題数（標準の問題の部分集合） |
| `common_eval.revision_turns` | 正の整数 | 3 | 自己修正の1エピソードの要求数の上限 |
| `common_eval.tool_per_template` | 正の整数 | 30 | ツール使用の問題のテンプレートあたり問題数 |

`common_eval.*` の数は `scripts/experiments/common_eval.sh` の `--items-per-domain`・`--inference-seeds`・`--suites` で置き換えられる。

## 10. 予算

- 単位は GPU 秒と出力トークン。`null` または未指定は無制限。
- 世代の予算（`budgets.generation`）と、ステージ実行ごとの予算（`budgets.stages.<STATE>`）がある。上限を超えるとそのステージは止まり、世代は `budget_exceeded` で終わる。
- モデルへの要求の GPU 秒は、レプリカの稼働時間（そのレプリカで1件以上の要求が処理中だった区間の和集合）を、同時に処理中だった要求で等分したもの（`rsi/serve/meter.py`）。n 件が同時に処理中の1秒は各要求に 1/n 秒ずつ配られるので、1件だけ・一部重なる・同時に終わる・別のクライアントや別のプロセスから来た、のどの場合も要求の GPU 秒の和はレプリカの稼働時間に一致する（以前の「所要時間 ÷ 完了時点の同時要求数」は、ほぼ同時に終わる8件で稼働時間の約2.7倍になっていた）。
  - レプリカごとの時計は `<データ置き場>/meter/replicas/<レプリカ>/state.json`（`$RSI_REPLICA_METER_DIR` で変更）を `flock` で共有する。dev・学習コンテナのすべてのクライアントが同じ時計を使い、レプリカはホスト・ポートで区別する（`localhost`・`127.x`・`::1` は同じ）。書けない場所（評価ボックスはデータ置き場を読み取り専用で見る）ではプロセス内の時計になる。
  - HTTP の試行ごと（失敗・再試行・取り消しも）に `intervals-YYYYMMDD.jsonl`（UTC の終了日）へ開始・終了・GPU 秒・状態が1行ずつ残り、日ごとの集計に使える。落ちたプロセスの処理中だった要求は、期限（タイムアウト＋60秒）を過ぎるか同じ PID 名前空間でプロセスが無いと分かった時点で外し、その分は `orphan_s` に入る。`busy_s` ＝ 計上済みの和 ＋ 処理中の分 ＋ `orphan_s`。
  - 要求の `gpu_s` は失敗した試行の分も含む（そのうち失敗分は台帳の `d.gpu_s_failed`）。待ち時間（クライアントの同時実行枠を待った時間）は `d.wait_s`。最後まで失敗した要求の分も台帳に入る（`d.outcome: failed`）。
  - レプリカ側の数値を使わない理由：この vLLM（0.35.0rc1、`/metrics` を実機で確認）には稼働時間のカウンタが無い。`vllm:request_queue_time_seconds`・`vllm:request_inference_time_seconds` 等は要求ごとの時間の和（重なりを重複して数える）で、どのクライアントの要求かも分からない。`vllm:num_requests_running` は瞬間値。サーバー内のキュー待ちと実行の内訳を見るには使える。
- 学習（両 Track の TRAIN の学習呼び出し、勾配選別、LoopCD の生成）は学習用 GPU 1枚の所要時間を GPU 秒とし、終わり方（成功・発散などの例外・上限超過・中断）にかかわらず呼び出しごとの実行 ID で1回だけ台帳に書く（`rsi.orchestrator.budget.MeteredRun`）。開始前の確認（`check_start`：見積もりで超える、またはすでに使い切っている）とは別で、超過した呼び出しも消費を書いてから止まる。実行中はステージの作業ディレクトリの `gpu_jobs/` に経過時間を30秒ごとに書き、強制終了で残ったものは同じ実行の次の呼び出しが最初に計上する（`d.outcome: interrupted`）。
  - 終わった学習呼び出しは `<出力先>/.call.json` に結果を残す。上限超過で止まった後に予算を上げて再実行すると、同じ入力（学習器・データの中身・引数）の呼び出しは学習し直さずにその結果を使う（台帳に 0 秒の `reused` 行）。同じ上限のままなら始まらない。
  - 学習の途中で止まった呼び出しは、`run_loop` のチェックポイント（`<出力先>/resume/`：学習中の重み、optimizer の状態、スケジュールとデータの位置＝次の step、乱数状態、損失曲線。既定600秒ごとと終了時、`$RSI_TRAIN_CHECKPOINT_S`）から続ける。台帳の行に、引き継いだ step（`d.steps_reused`）と計算し直した step（`d.steps_recomputed`）が残る。
  - 学習の行には壁時計（`d.wall_s`）、確保した GPU 時間（`d.reserved_gpu_s`）、VRAM ピーク（`d.peak_vram_gb`）、読み書きしたバイト数（`d.io_read_bytes`・`d.io_write_bytes`、`/proc/self/io`）、損失に入ったトークン数（`d.train_tokens`）も残る。
- 消費は `orchestrator/gen_NNNN/budget.jsonl` に追記され、途中で落ちた実行の分も世代の消費に数える。

上限を超えたとき（ARCHITECTURE.md §3「予算の計上」）：

- 要求は送る前に、出力上限いっぱいのトークン数で残りを確かめる。返ってきた応答は、上限を超えていても先に attempt ID ごとに1回だけ台帳に書き、それからステージを止める。送信中だった要求の分だけ上限を超えることがあり、そのとき台帳の消費は上限より大きい。
- 応答は台帳に書く前に保存されるので、再実行ではその応答を送り直さずに使う。台帳に載っている応答は再び計上されない。保存されたのに台帳に載っていない応答（保存の直後にプロセスが止まった）は、再実行で最初に使うときに計上され、そこで上限を超えればまた止まる。
- ステージ実行（ステージと入力ハッシュの組）の予算は、再実行やコンテナの往復の前のプロセスが使った分も含めて1つ。同じ上限のまま再実行しても、前の消費が上限を超えていれば `… not started: stage <STATE> budget exceeded …` で始まらない。予算を上げて同じコマンドを実行すれば、止まったステージの最初から再開する（保存済みの応答は再利用）。予算の変更はドリフトにならない。
- 評価ボックスが gate に使った分は、gate ごとに1回だけ EVAL の予算に計上される。
- メタ試行：派生 run は試行の予算から `meta_dev` 評価の取り置きを引いた額で学習し、評価は試行の予算の残りから払う（足りなければ試行は `budget_exceeded` で失敗）。学習と評価を合わせた消費が、決定時に元の世代の予算に計上される（世代の残りが上限）。計画の取り置きは `meta/gen_NNNN/plan.json` の `dev_reserve`、試行ごとの消費は試行のディレクトリの `status.json`（`spent`、そのうち評価の分が `eval_spent`）。
- 共通評価（§8.1）はチャンクごとの消費を結果ディレクトリの `spend.jsonl` に書く（残さなかったチャンク、エラーで止まったチャンクも）。評価ボックスでは報告に合計（`spend`）が付き、`fetch` が `spend_box.json` に書く。どちらも実験の台帳（§10.3）が読む。`rsi.eval.compare generation` も同じ `spend.jsonl` を書くが、世代の予算には計上されない。
- 消費の確認は `$RSI status`。日・実験・run・世代・ステージごとの和は `rsi experiment-ledger ID report`（§10.3）。

### 10.1 `configs/base.yaml` の値と、4枚構成での壁時計

予算は GPU の枚数を足し合わせた GPU 秒なので、壁時計はステージごとに「GPU 時間 ÷ そのステージで実際に使う GPU 枚数」になる。4枚の専用構成（§1.1）では推論の段は3枚、TRAIN は1枚（その間レプリカはオンポリシーのロールアウトにしか使われない）。下の壁時計は、各ステージが予算を使い切ったときの上限。

| 対象 | GPU 秒 | GPU 時間 | 使う GPU（専用／時分割） | 壁時計の上限（専用／時分割） |
|---|---|---|---|---|
| 世代全体 | 2,376,000 | 660 | — | 約285時間／約239時間 |
| ANALYZE | 14,400 | 4 | 3／4 | 1.3／1.0 時間 |
| PROPOSE | 57,600 | 16 | 3／4 | 5.3／4.0 時間 |
| STUDENT | 115,200 | 32 | 3／4 | 10.7／8.0 時間 |
| TEACH | 432,000 | 120 | 3／4 | 40／30 時間 |
| VERIFY | 14,400 | 4 | 3／4 | 1.3／1.0 時間 |
| SELECT | 28,800 | 8 | 3／4 | 2.7／2.0 時間 |
| TRAIN | 360,000 | 100 | 1／1 | 100／100 時間 |
| BUILD | 14,400 | 4 | 3／4 | 1.3／1.0 時間 |
| EVAL | 1,080,000 | 300 | 3／4 | 100／75 時間 |
| META | 237,600 | 66 | 3／4（試行の TRAIN は1枚） | 約22／17 時間 |

- EVAL 以外は仮置き（実測に基づく見直しはまだ）。EVAL だけは下の計算から決めた（以前は 60 GPU 時間で、既定の gate では必ず予算切れになっていた）。世代全体はステージの合計（654）が収まる 660、META はその10%（PLAN §4.8）に合わせた。
- 時分割では、これに TRAIN 後のレプリカ再起動（約7分半、実測）が世代ごとに1回加わる。

### 10.2 EVAL の見積もり（4枚構成）

EVAL は、評価するチェックポイントごとに gate の全問を全 seed で解かせる（PLAN §6.2 の式）。既定の gate は 5領域 × 6,000問 × seed 3 = 1モデルあたり 90,000 推論。評価するのは候補と親の2つ、最良祖先が親と別ならその3つ。

| 評価するモデル数 | 推論数 | 出力トークン | GPU 時間（τ = 1,900／4,000） | 壁時計・3枚（専用） | 壁時計・4枚（時分割） |
|---|---|---|---|---|---|
| 2（候補・親。世代0、または親が最良祖先） | 180,000 | 11.8億 | 173／82 | 58／27 時間 | 43／20 時間 |
| 3（候補・親・最良祖先） | 270,000 | 17.7億 | 259／123 | 86／41 時間 | 65／31 時間 |

使った値：

| 値 | 実測か | 出典 |
|---|---|---|
| 平均出力 T = 6,554 トークン | 実測（E0 ベースライン、手続き生成の dev 分割、出力上限 16,000）。標準推論の上限 8,192 では1件ごとにこれ以下になるので、上側の値 | compat.md「ベースライン」 |
| τ = 1,900 tok/s（レプリカ1つ） | 実測（同じ E0：594件 × 6,554 トークンを GPU 1枚で34分）。長い出力では出力上限 24,000・同時200本で 1,460〜1,700 も実測。**アダプタ経由・1レプリカ64本・出力 8,192 の本番条件では 1,424〜1,621**（2026-12-06）なので、`rsi experiment --estimate` は 1,500 を使う（この表の τ = 1,900 の値はおよそ 1.27 倍になる） | compat.md「ベースライン」「推論予算と精度」「4枚の実測」 |
| τ = 4,000 tok/s | 実測だが出力 1,024 トークン固定・同時256本の値。gate のような長い出力には楽観的な上限 | compat.md「推論」 |
| 3つのモデルの出力長が同じ、レプリカ数に比例して速くなる、アダプタ経由の速度低下（短い出力で約9%、実測）を含めない | 仮定 | — |
| 公開ベンチマークの拒否権（最大4,000要求）、自分のベンチマークの gate（最大20,000要求）、Track B の教師パス数での判定 | 含めていない | — |

- 正式な実験用の割り当て（§1.1、評価専用は1枚）では EVAL の壁時計は GPU 時間そのもの：モデル2つで 173／82 時間、3つで 259／123 時間。
- 以前の式（1モデル分 × seed 3、4枚で割る）は同じ条件で 41 GPU 時間・壁時計 約10時間（τ = 4,000）となり、GPU 時間を2〜3倍、壁時計を2.7〜4倍過小に見積もっていた。
- 上の表は以前の固定 6,000 問の値。いまの `base.yaml` は gate を検出力から決める（`gate.power`：2pp の改善を検出力 0.8、片側 0.05/6 で検出 → 1領域 786 問）。モデル3つで 5 × 786 × 3 × 3 = 35,370 推論、約34 GPU 時間（τ = 1,900。本番条件の τ = 1,500 では約43）で、E8・E9 の1世代 250 GPU 時間に収まる。E0 で不一致率を実測したら `gate.power.discordance_file` に置けば、その値で問題数が決まり直る。
- 小さな手順はすべて今の予算に収まる。`make shake`（gate 6問、180推論）は8枚の機械で全体約15分（実測）、レプリカ3つでは推論の段が最大約4/3倍（未計測）。`scripts/runs/g0a.sh`（gate 200問）の EVAL は 6,000推論・約3,900万トークンで約5.7 GPU 時間、3枚で約2時間（計算）。

### 10.2.1 4枚の実機で測る（`scripts/measure_4gpu.py`）

見積もりの τ やレプリカ並列・長さ別の待ち行列・KV プレフィックスの再利用の効き目は、実ワークロードで測ってから
決める（短い出力の 4,000 tok/s を長い出力の保証値に使わない）。`python scripts/measure_4gpu.py --urls <レプリカ> --model
<名前> --prompt-tokens 512,4096 --max-tokens 1024,8192 --concurrency 8,32 [--adapter NAME=PATH]` が、プロンプト長・
出力上限・同時数の組ごとに prefill / decode tok/s、p50/p95 の時間、レプリカごとの集計スループット、/metrics の
プレフィックスキャッシュ・preemption の計数、GPU ごとのピークメモリと遊休の割合、アダプタの再読み込み時間
（PCIe 転送を含む）を測り、`<データ置き場>/measure/4gpu-<時刻>.json` に書く。追加の並列化や投機デコードは、
対象のアダプタと本番の長さでこれが費用を下げると示したときだけ採る。基準の割り当ては、通常が推論3＋学習1、
正式評価が推論2＋評価1＋学習1（§1.1）。

### 10.3 実験の予算（`budget_gpu_hours`）

実験ファイルの `budget_gpu_hours` は、その実験のすべてのコマンド（全群・全 seed、対照群、Level 2 の run、共通評価。失敗・再試行・META を含む）にまたがる上限で、`scripts/run_experiment.sh` が `rsi experiment-ledger`（`rsi/orchestrator/ledger.py`）を通して守る。台帳は `<データ置き場>/experiments/<ID>/ledger.jsonl`。

- 始める前に、すべての項目（`<群>/s<seed>`、系譜の群は `<群>`、`common_eval`）に取り置きを決める：共通評価は `common_eval.reserve_gpu_hours`、無ければ見積もり（評価するモデル数 × スイートの要求数の上限 × min(出力上限, 6,554 トークン) ÷ 1,900 tok/s。§10.2 の実測値）。群は `reserve_gpu_hours`（seed ごと）、無ければ残りを等分（系譜の群は世代数ぶん）。`--arm` で1群だけ動かしても、取り置きは実験全体で決める。決まった取り置きだけで上限を超える計画は何も始めない（終了コード 4。`--dry-run` では `WOULD REFUSE` と表示するだけ）。共通評価の見積もりは、self-revision の最初の応答を standard と共有し、ツールのエピソードは呼び出し6回で数える。
- 各コマンドの前に残高を確かめる：その項目が使ってよいのは min(自分の取り置き − 自分の消費, 上限 − 全体の消費 − 終わっていない他の項目の取り置きの残り)。0 なら始めない（終了コード 4、`--keep-going` なら次へ）。取り置きを使い切って以前に最後まで走った項目は飛ばす。世代の群は `--set budgets.generation.gpu_s=<使ってよい額＋その世代の消費>`、系譜の群は残りの世代数で割った額を付けて起動するので、送信中だった要求の分を除いて上限を越えない。
- 消費は毎回、記録した場所から読み直す（ドライバが落ちても失われない）：世代・系譜の群は run の全世代の台帳と META 試行の派生 run（`<run>.meta-g*`）の台帳（META が世代に計上した分は二重に数えない。上限で打ち切られた分や決定前の試行も入る）、共通評価は `spend.jsonl`・`spend_box.json`、host・dev の群（E0、E10、Level 2 のスクリプト）はそのコマンドの時間帯にレプリカの時計に記録された要求と、どの run の台帳でも学習用 GPU の行（`d.kind` が train・select・loopcd）。同じレプリカを他の利用者が使っていればその分も入る（上限側）。
- 始める前の見積もり：`rsi experiment ID --estimate`（`scripts/run_experiment.sh` が最初に表示する）。各群・seed の世代をステージごと（PROPOSE・STUDENT・TEACH・TRAIN・EVAL・META）に、その群の派生設定から見積もり、学習前の段を他の群から引き継ぐ群（`--fork-from`）はその分を数えず、共通評価を検出力の設計（問題数・検出できる差）と一緒に出し、合計を予算と比べる。超えるときはそう示すだけで、予算・検出したい差・seed 数を決めるのは所有者。E2・E3・E4・E6・E7・E11 の共通評価は 3pp を検出する大きさ（`common_eval.power`）。
- 学習前の段の共有：同じ seed で学習前の条件（設定の結果ハッシュ、戦略の curriculum・student・teacher・select）が同じ群は、先の群の ANALYZE〜SELECT を引き継ぐ（`rsi fork`、`run_generation.sh --fork-from`、rsi/orchestrator/fork.py）。E3 なら seed あたり7回が2回になる。引き継いだ分の台帳の行には `shared_from` が付き、実験の台帳では物理的な GPU 時間を1回だけ数え、run の消費には `shared_gpu_s`（論理の費用）として別に出る。
- 報告：`rsi experiment-ledger ID report [--target 正解率] [--json]` は、各項目の取り置き・消費、run の台帳の日・実験・run・世代・ステージごとの和（和が合計と一致するかの確認つき）、各群の改善 pp/GPU 時間（共通評価のベースとの差）、品質目標（`--target`、gate の候補の正解率）に届くまでの GPU 時間、検証済み学習トークン/GPU 時間を出す。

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

- `... cannot be used here (... was built by an older version (unkeyed, without character n-grams) ...)` で PROPOSE や SELECT が止まる：ベンチマークの近似重複索引が古い形式。dev コンテナで `python scripts/fetch_benchmarks.py --reindex` を一度実行すると、取得済みのデータから索引を作り直し、保存済みの自分のベンチマークの索引とカナリアのハッシュも封じ直す（ダウンロードはしない）。学習側のフィルタは古い形式の索引では何も通さない。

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
