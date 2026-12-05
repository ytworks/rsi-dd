# 検証状況

何が実モデルで動くと確認済みで、何がテストだけかの一覧。基準はコミット `9030c1c`（2026-12-05）のコード。
根拠は [compat.md](compat.md)（実機の計測記録）、コミットメッセージ、データ置き場に残る実行記録（`/mnt/nvme/rsi-dd/runs/`、`/mnt/nvme/rsi-dd/pipeline/`）。ベンチマークの得点はここには載せない。

## 凡例

| 区分 | 意味 |
|---|---|
| 実モデルで確認済み | 実際の重みと GPU（または実機）で動かし、記録が残っている |
| 実サーバーで一部確認 | 実機で一部の経路だけ動かした。残りは単体テスト |
| 単体テストのみ（実モデル未実行） | GPU 不要のテスト（代役のモデル・サーバー・docker、小さな CPU モデル）でだけ動かした |

「単体テストのみ」は実モデルで動くことを意味しない。初めて実モデルで動かすときに不具合が出る前提で扱うこと。

## 1. 機能ごとの状況

### 基盤

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| vLLM による配信（RTX PRO 6000 Blackwell、GPU 1枚に1レプリカ） | 実モデルで確認済み | compat.md「推論」。起動、effort の名前指定、logprobs、ツール呼び出し、逐次実行での同一 seed 再現、スループット |
| 4レプリカ同時起動（GPU 0〜3） | 実モデルで確認済み | compat.md |
| 起動中のレプリカへのアダプタのロード／アンロード | 実モデルで確認済み | compat.md「アダプタの動的ロードとスループット」 |
| Unsloth での LoRA 学習（QLoRA、16-bit） | 実モデルで確認済み | compat.md「学習」 |
| attention だけの LoRA の SFT と自己蒸留（OPSD、reverse KL）の学習コード単体 | 実モデルで確認済み | compat.md「学習コード…の実地確認」。同じ seed でアダプタがバイト一致 |
| アダプタの名前変換と NVFP4 ベース上での配信 | 実モデルで確認済み | compat.md「学習 → 配信の経路」 |
| サンドボックス（bubblewrap）と red-team テスト | 実モデルで確認済み（GPU 不要の実機確認） | compat.md、`tests/redteam/` |
| 評価ボックスのファイル隔離（別 uid、mode 700） | 実モデルで確認済み（GPU 不要の実機確認） | `/mnt/nvme/rsi-dd/evalbox/private` が uid 64020・mode 700 |
| 記録ストア、状態機械、再開、予算、系譜 | 実サーバーで一部確認 | 下の通し動作確認で使われた（コンテナ切り替えと完了済みステージのスキップを含む）。ドリフト・中断位置ごとの再開・ロールバックは単体・結合テスト |

### 1世代（Track A）

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| SFT を使う1世代をホストのドライバ経由で最後まで（ANALYZE → PROPOSE → STUDENT → TEACH → VERIFY → SELECT → GPU 上の TRAIN → 動的ロードの BUILD → EVAL → PROMOTE → META） | 実モデルで確認済み | compat.md「通し動作確認」。`scripts/runs/shake.sh shake1`、約15分。極小（提案16回 → 問題30件、学習例5件、SFT 3ステップ）で、判定は想定どおり棄却。配管の確認であり、モデルの質については何も言えない |
| PROPOSE〜SELECT、学習を省いた BUILD〜META | 実サーバーで一部確認 | `scripts/smoke_pipeline.sh`（run `smoke-a`、`smoke-b`）。コミット `83c6455` |
| 実用的な大きさの世代 | 実サーバーで一部確認 | `scripts/runs/g0a.sh`（提案300回）は PROPOSE を終え、STUDENT の途中で止めた記録だけ。既定の大きさ（提案4000回、gate 各領域6000問）は未実行 |
| 世代1以降（親のアダプタからの継続学習、3つ目のアダプタを含む評価） | 単体テストのみ（実モデル未実行） | 実モデルで回したのは世代0だけ |
| 昇格（`promoted`）に至る世代 | 単体テストのみ（実モデル未実行） | 実モデルでの判定は棄却だけ |
| 教師 L2（多サンプル）・L3（自己修正） | 実サーバーで一部確認 | 通し動作確認の TEACH で使用。段ごとの効果（E1）は未測定 |
| 教師 L4（検証器誘導探索） | 単体テストのみ（実モデル未実行） | |
| 教師の開始段の適応選択、未解決プール、難易度の自動調整 | 単体テストのみ（実モデル未実行） | 前世代の記録が要るので、世代0だけでは働かない |
| 問題の型 `azr` | 実サーバーで一部確認 | 通し動作確認で使用 |
| 問題の型 `bugfix`・`logic_z3`・`math_sympy`・`tool_use` | 単体テストのみ（実モデル未実行） | 検証器とサンドボックスは実物、モデルは代役 |
| 問題の型 `lean` | 単体テストのみ（実モデル未実行） | 偽の `lean` 実行ファイルでだけ試験。Lean はこのマシンに無い |
| 検証器の偽陽性検査と再検証（VERIFY） | 実サーバーで一部確認 | 通し動作確認で実行 |
| SELECT のベンチマーク近似重複フィルタ、学習例の目標 `any` | 単体テストのみ（実モデル未実行） | 通し動作確認の後に入った |
| 診断用セット（ANALYZE、`diagnostic`） | 単体テストのみ（実モデル未実行） | |
| 勾配アライメント選別 | 実サーバーで一部確認 | ライブラリ単体を実重み・GPU・合成データで計測した記録がある（`runs/select_bench`、同じ seed で再現）。TRAIN の中での実行は単体テストのみ |
| オンポリシーのラウンド（`opsd`・`sft_then_opsd`・`srt_then_opsd`）をドライバ経由で（dev と train の往復、途中評価、最良ラウンドの選択） | 単体テストのみ（実モデル未実行） | OPSD の学習コード単体は上のとおり実モデルで確認済み |
| OPSD の JSD オプション | 単体テストのみ（実モデル未実行） | CPU のみ（コミット `b52ea8f`） |
| GRPO | 単体テストのみ（実モデル未実行） | 小さな CPU モジュールのみ |
| 自己修正学習（`srt`） | 単体テストのみ（実モデル未実行） | |
| 教師ロジットのキャッシュ（`teacher_cache`） | 単体テストのみ（実モデル未実行） | |
| 提案者の学習（`train_proposer`） | 単体テストのみ（実モデル未実行） | |
| ツール使用のエピソードでの学習（全損失） | 単体テストのみ（実モデル未実行） | 学習用の整形が実際のチャットテンプレートとそのマスクに一致することは train イメージのテストで照合済み。学習自体は代役と CPU のみ |
| `--restart-servers` の代替経路 | 単体テストのみ（実モデル未実行） | |

### 評価と昇格

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| 手続き生成の gate での対比較と昇格判定（隔離なし） | 実モデルで確認済み | 通し動作確認の EVAL / PROMOTE（棄却） |
| 過去の gate の問題を除いた gate の生成 | 単体テストのみ（実モデル未実行） | 世代1以降で初めて働く |
| 隔離した gate の通し（候補の受け入れ検査、秘密鍵つき seed、箱での判定、状態機械への取り込み） | 単体テストのみ（実モデル未実行） | ドライバから箱を呼ぶ部分は偽の docker を使った結合テストのみ |
| sealed 評価（使用回数の管理を含む） | 単体テストのみ（実モデル未実行） | |
| 公開ベンチマークの拒否権 | 単体テストのみ（実モデル未実行） | 同梱の公開ベンチマーク用アダプタ自体は、ベースモデルで各20問程度を流した記録がある（`runs/public_bench/smoke_base_gate20`） |
| 自分のベンチマークの登録・検証・役割分割（`scripts/add_benchmark.py`） | 単体テストのみ（実モデル未実行） | 登録と検証はモデルを呼ばない。実データでの登録は未実施 |
| 自分のベンチマークによる能力分析・出題ヒント（ANALYZE / PROPOSE） | 単体テストのみ（実モデル未実行） | 代役のみ（コミット `22a1dff`） |
| 自分のベンチマークの gate 役割での判定（main / veto / report）と sealed 役割 | 単体テストのみ（実モデル未実行） | 同上。評価ボックス内での実行も代役のみ |
| 能力尺度（Rasch）、Level 2 の解析 | 単体テストのみ（実モデル未実行） | |

### 多世代とメタ

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| 系譜ループ（`scripts/run_lineage.sh`） | 単体テストのみ（実モデル未実行） | `--dry-run` と代役のステージでのテストのみ |
| ロールバック | 単体テストのみ（実モデル未実行） | |
| メタ試行（計画 → 試行 → 決定） | 単体テストのみ（実モデル未実行） | `scripts/run_meta_trials.sh` は `--dry-run` のみ |
| Level 2 の測定スクリプト（`scripts/experiments/l2_*.sh`） | 単体テストのみ（実モデル未実行） | |
| 実験の定義（`configs/experiments/`） | 単体テストのみ（実モデル未実行） | 全実験の全群が `--list` で実行可能と表示される。実行済みという意味ではない |

### Track B と自己編集

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| varloop の配信（1 / 3 / 5 パス） | 実モデルで確認済み | compat.md「推論予算と精度」 |
| varloop のロード、パス別ロジット、ループ自己蒸留（loop-SD）の学習、学習したアダプタの1パス配信 | 実モデルで確認済み | `rsi/train/loop_sd.py` 冒頭の計測記録、`runs/loop_sd_smoke`（ロードの検査、学習ログ、配信との突き合わせ）。compat.md「未実施（GPUが必要）」の該当項目は ⏳ のままだが、記録上は実施済み |
| Track B の世代ループ（TEACH の L5、TRAIN、BUILD、教師パス数での EVAL、PROMOTE のガード） | 単体テストのみ（実モデル未実行） | `rsi/pipeline/trackb.py` 自身が「実モデル・実サーバーでは未実行」と明記。代役のレプリカとトレーナーでの結合テストのみ |
| LoopCD（`rsi/serve/loop_runner.py`、`rsi/teacher/loopcd.py`） | 単体テストのみ（実モデル未実行） | 小さな CPU モデルでのみ |
| 自己編集（`rsi/edit/`、`scripts/run_selfwrite.*`） | 単体テストのみ（実モデル未実行） | 小さな CPU モデルと台本どおりの「モデルの返答」で試験 |

## 2. 実モデルでこれから動かすもの（推奨順）

前のものが通っていることを次が前提にする順。どれも捨ててよい run 名で始める。

1. **世代0を実用的な大きさで**（`scripts/runs/g0a.sh` 相当）。経験が十分集まるか、TEACH と EVAL の時間とトークン、予算の仮置き値、`inference.standard.max_tokens` と `train.params.max_seq_len` の釣り合い（長い例は学習から落ちる）を見る。
2. **世代1**。親のアダプタからの継続学習、ANALYZE の持ち越し状態（難易度、開始段の統計、未解決プール）、過去の gate を除いた gate、（昇格していれば）3つ目のアダプタを含む評価が初めて通る。
3. **自分のベンチマーク**。実データで `add_benchmark.py --check-only` → 保存 → まず `use: report` か `veto` で `benchmarks` に書き、ANALYZE の steer 評価と出題ヒント、EVAL の gate 評価が回るかを見る。`use: main` は gate 役割が約2,100問以上あるときだけ（[BENCHMARKS.md](BENCHMARKS.md) §4）。
4. **系譜ループ**（`scripts/run_lineage.sh --gens 2` から）。途中で止めての再実行と、`rsi rollback` の後の続行も一度試す。
5. **評価の隔離を通しで**（`eval.isolation.enabled=true`）。続けて sealed を1回（使用回数を1つ消費するので捨ててよい run 名で）。
6. **オンポリシーのラウンド**（`loss=opsd`、ラウンド数を小さく）。dev と train の往復、途中評価、ラウンドの選択。次に `divergence=jsd`、`grpo`、`srt`、`srt_then_opsd`。
7. **勾配アライメント選別を TRAIN の中で**（`gradient_mode=lora`、候補を少なく）。20% 上限のもとでどの方式に落ちるか。
8. **他の問題の型**を1つずつ `families` に足す（`math_sympy`、`logic_z3`、`bugfix`、`tool_use`）。実モデルで提案の妥当率が成り立つかが最初の関門。`tool_use` ではツール使用のエピソードでの学習も確かめる。
9. **メタ試行**（`strategy.meta.enabled=true`、`k` と予算を小さく）。計画 → `run_meta_trials.sh` → 決定。
10. **教師 L4、提案者の学習、教師ロジットのキャッシュ、診断用セット**。
11. **Track B の世代ループ**、その後に LoopCD。
12. **自己編集**（`scripts/run_selfwrite.sh --generations 1`）。
13. compat.md に残る未実施項目（並行バッチ下での同一 seed 再現性、同時512本で崩れる原因、DSpark の有無、長い系列での学習 VRAM、expert LoRA の配信）。

## 3. 既知の制限

コードと compat.md で確認したもの。

**学習と配信**

- 学習できるのは attention の LoRA だけ。expert（MoE）を含むアダプタは配信できず、ベースへのマージと再量子化もできない（compat.md）。
- アダプタのランクは系譜の途中で変えられない（`pipeline/train.py`：「changing the rank … is not implemented」）。
- 勾配選別で使う候補の勾配は、ラウンドで別の損失を使うときも常に SFT 損失の勾配（`pipeline/train.py`）。
- `train.params.max_seq_len`（既定 4096）より長い学習例は落ちる。標準推論の出力上限の既定は 8192。

**評価**

- 既定では評価は隔離されていない。gate は dev コンテナで生成・評価され、項目別結果は run の中に置かれる。計画の漏洩対策を成り立たせるには `eval.isolation.enabled` が要る。
- 隔離しても、指定しなければ評価は学習側と同じレプリカを使う。
- 1世代に作る候補は1つ（計画の条件7「複数候補から dev で絞る」は未実装）。
- 壁時計のガードは信頼区間なしの点推定で、レプリカの混み具合に左右される。
- 系譜ループの sealed 評価は、データ置き場に取得済みの公開ベンチマークがあればその sealed 半分も含める（外すオプションを渡さない）。このマシンの `/mnt/nvme/rsi-dd/bench` には取得済みのデータがある。外し方は [OPERATIONS.md](OPERATIONS.md) §7.9。
- GPQA は取得していない（gated）。

**自分のベンチマーク**

- `--private` で保存したベンチマークは評価ボックス（別 uid）から読めないので、隔離時の gate 評価と sealed 評価に使えない。別 uid で保存したものは ANALYZE の steer 評価にも使えない。いずれも `NotImplementedError` で止まる（`pipeline/evaluate.py`、`eval/sealed.py`、`pipeline/analyze.py`）。
- 環境変数 `RSI_BENCHMARK_PLUGINS` は `run_generation.sh` がコンテナに渡さない。世代ループでは設定キー `benchmark_plugins` を使う。
- `use: main` の gate は `benchmark_eval.gate.max_requests`（既定 20,000、全ベンチマーク・全モデル合計）で間引かれる。seed 3本・3モデルなら約2,200問が上限。

**Track B**

- 評価の隔離と併用できない（教師パス数のガードを外せば可。`pipeline/trackb.py` の `check_supported`）。
- ループ自己蒸留のロールアウトはツールループなしの単発要求。`tool_use` の問題もツール無しでサンプルされる（`pipeline/rollout.py`、`pipeline/trackb.py`）。
- LoopCD のクライアントはツール定義を描画しない（`tools` を渡すと `NotImplementedError`。`rsi/teacher/loopcd.py`）。

**問題の生成**

- `lean` 型は Lean が無いと問題を出さない。このマシンにもイメージにも Lean は入っていない。
- 自作問題の重複は AST 正規化ハッシュとトークン n-gram の Jaccard で測る。計画にあった埋め込み（最終層平均）による重複度は実装していない。ベンチマークとの近似重複も単語 5-gram で、埋め込み近傍は使わない（`rsi/eval/benchmarks/dedup.py`）。
- AZR の参照バッファには、採用されたプログラムが能力境界フィルタの結果に関係なくすべて入る（`pipeline/propose.py`）。

**運用**

- `scripts/run_generation.sh` の `--train-gpu` の既定は 0 で、`make serve` の GPU 0 と重なる。`scripts/run_experiment.sh` の生成コマンドにも `--train-gpu` は付かない（`RSI_TRAIN_GPU` で指定）。
- レプリカ1組を同時に使える run は1つ。
- サンドボックスに cgroup は無い。メモリと CPU 時間の上限はプロセス単位で、全体の上限は壁時計だけ。seccomp は x86_64 のみ（`rsi/verify/sandbox.py`）。

**数値がまだ仮のもの**

- `configs/base.yaml` と `configs/strategy/default.yaml` の大きさと予算（出力上限 8192、gate 各領域 6000 問、世代 400 GPU 時間など）は仮置き。compat.md のベースライン計測では失敗の大半が出力上限での打ち切りだった。
- 選別の重み、ラウンド数、patience の既定値には根拠となる計測がまだ無い。
- 昇格判定の雑音幅（同じ設定の再実行のばらつき、E0）は未測定。並行バッチ下での同一 seed の再現性も未確認。
- effort を上げても正解率が上がらなかった（compat.md）ので、教師の伸び代は多サンプルと自己修正に依存する。その効果（E1）は未測定。

**未確認の外部条件**（compat.md「未実施」）：Inkling 2 Mini の Acceptable Use Policy 本文、Terminal-Bench 2.0 の採点に LLM が要るか、同時512本でスループットが崩れる原因、DSpark の有無の差、expert LoRA を vLLM の形式に変換して配信できるか。

## 4. テスト

| 種類 | 場所 | 内容 |
|---|---|---|
| 単体 | `tests/unit/` | 検証器、スキーマ、統計、各ステージ（代役のモデル）、メタ制御、ベンチマーク、Track B、自己編集など |
| 結合 | `tests/integration/` | 代役のサーバーで状態機械を全ステージ通す、途中で落として再開、ラウンドの往復、自分のベンチマーク、Track B の流れ |
| red-team | `tests/redteam/` | サンドボックス脱出、テスト改変、常に真の比較、評価データへのアクセス、メタ制御からの範囲外設定、編集プログラムの悪用 |

`make test`（並列、約2分）または `make test-serial`（約9分）。2,111 件（収集数）。この文書の作成時には全体を実行していないので、結果は `make test` で確認すること。compat.md の「`make test` ✅ 9件」は初期の記録。
