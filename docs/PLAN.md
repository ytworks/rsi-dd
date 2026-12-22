# Inkling 2 Mini RSI システム 実装計画

## Context

Inkling 2 Mini をベースに、外部LLMに依存せず「問題生成 → 高計算量の自己教師 → 決定的検証 → 経験選別 → 重み更新 → 独立評価 → 昇格」を反復し、モデル能力（Level 1）と改善手法そのもの（Level 2）の両方を世代ごとに向上させるローカルRSIシステムを作る。リポジトリ `ytworks/rsi-dd` は現在 `README.md` と `LICENSE` のみで、再利用できる既存コードはない。本計画は実装開始前の設計書であり、承認後の最初の作業は本書を `docs/PLAN.md` としてコミットし、Phase 0（互換性の実測）に入ることである。

調査は2026-12-05時点の一次情報（モデルカード、arXiv本文、公式リポジトリ）に基づく。確認できなかった項目は「未確認」と明記し、Phase 0 の検証項目に落とした。論文の数値は要約ツール経由で読んだため、採用判断に使う前にPDFで再確認する。

---

## 1. 調査で確定した事実と、設計を左右する制約

### 1.1 モデル

| 項目 | Inkling 2 Mini | TML-d24-varloop-research |
|---|---|---|
| ライセンス | Apache 2.0 + Acceptable Use Policy（AUP本文は未読） | Apache 2.0 |
| 構成 | 24層 decoder-only、MoE（128中8 expert）、hidden 2,304、総26.4B | 同じ層構成 |
| ループ | 層6–17を**3回固定**（重み共有）。有効active 5.4B | **1–5回可変**。1回3.4B / 3回5.4B / 5回7.4B |
| 配布形式 | NVFP4/MXFP8混在の約20GB。公式BF16は未確認 | GGUFあり |
| 関係 | — | **別チェックポイント**（事前学習と中間学習1段目のみ共有）。カードは直接比較を非推奨、3回以外は挙動不安定と警告 |

- ループ回数指定（`loop_num_passes`）は **固定ループの Inkling 2 Mini では拒否される**。
- 推論計算量の制御は `reasoning_effort`（0.0–0.99、既定0.9）。最小でも推論は完全には止まらない。
- varloop のカード値：SWE-bench Verified は 1回 56.3 / 3回 78.7 / 5回 79.6、GPQA Diamond は 69.6 / 84.2 / 83.1。**3→5回の伸びは小さく、1→3回の差が大きい。**

### 1.2 そこから導く設計判断

1. **系統を2本に分ける。**
   - **Track A（主系統）**: Inkling 2 Mini。教師は同一重みの「高effort＋多サンプル＋自己修正＋検証器誘導探索」。厳密な自己蒸留。
   - **Track B（ループ系統）**: varloop。教師＝同一重みの3回（または5回）、生徒＝1回（または3回）。厳密な自己蒸留であり、active パラメータを 5.4B→3.4B に減らす効率改善が直接の狙い。
   - varloop教師 → Inkling生徒は**別モデルからの蒸留**として `distill_kind="cross_checkpoint"` で記録し、比較実験の1群に留める（主系統には入れない）。
2. **「標準推論」を設定で固定する。** `C_std = {reasoning_effort: 0.7, 単一サンプル, ツール呼び出し上限あり}`。効率改善は「effort 0.99＋探索の精度を、effort 0.7 以下で再現する」と定義し、effort ∈ {0.0, 0.2, 0.7, 0.9, 0.99} の精度–コスト曲線でPareto frontierを測る。
3. **LoopCD と LoOPSD は Track B の仮説として扱う。** どちらも Inkling では未検証・公式コード未確認。LoopCD は初回ループと最終ループのlogitが必要で、vLLMのAPIからは取れないため Transformers 内の自前フックで実装する。

### 1.3 実行環境の制約

- **推論**: vLLM は nightly／`:inkling-2-mini` イメージで対応（0.35.0 リリースまで）。OpenAI互換API、`--reasoning-parser inkling`、`--tool-call-parser inkling`。レシピは **TP1 を推奨**（TP4はGPU当たりスループットが下がる）。
- **未確認（Phase 0 のゲート）**: RTX PRO 6000 Blackwell（SM120）は vLLM の検証済みハード一覧に無い。logprob出力、vLLMでのLoRA動的ロード、SGLang/llama.cpp のループ回数指定も未確認。
- **学習**: Unsloth が RTX PRO 6000 上の実測値を公開（96GB GPUでQLoRA 25GB、16-bit LoRA 59GB、expert凍結フルFT 62GB）。LoRA対象は attention q/k/v/o・出力ゲート・routed expert。varloop と RL への対応は記載なし。NeMo AutoModel は expert を BF16 に逆量子化して学習するが、レシピは 4×GB200 前提。SkyRL は公式カードに名前があるが Inkling 用コードは確認できず。
- **この作業マシン**: `nvidia-smi` が `Driver/library version mismatch (NVML 595.112)` で失敗する。Phase 0 の最初に解消する（再起動またはドライバ再ロード）。

---

## 2. 先行研究の採否

| 手法 | 確認できた要点 | 判断 | 根拠 |
|---|---|---|---|
| SD-Zero (2604.12002) | 生成役＋修正役を1モデルで兼ね、reverse KLで蒸留。Qwen3-4Bで平均 49.8→60.3（GRPO 53.1）。コードあり（ライセンス表記なし、NeMo-RL fork） | **採用（主力）**。再実装 | 二値検証器だけで密な教師信号を作れ、外部教師不要。コードは無ライセンスのため流用しない |
| OPSD (2601.18734) | 正解解法を特権情報にした同一モデル教師。GRPO比 8–12×トークン効率と主張。1.7Bでは GRPO に負ける | **採用**。損失を再実装 | 検証済み解法を特権情報に使える。TRL の GOLD trainer 構成を参考 |
| LoOPSD (2610.18162) | 重みを変えずに「2回実行する連続した層の区間」を探索して教師を作り（ラベル付き検証問題の正解率で選ぶ）、通常の層順の生徒へ reverse KL（生徒自身のサンプル上）で蒸留。ラウンドごとに更新後の生徒から探索し直して教師を再構築（最大10ラウンド×200更新）。コード未確認 | **Track B で一部採用**（仮説）。層の探索は採らない（下記） | varloop のパス数がそのまま教師になる。Inklingでは未検証 |
| LoopCD (2610.02185) | `z' = z_R + ω(z_R − z_1)`、学習不要。コード未確認 | **E1 の1群として試験**。教師精度が上がらなければ不採用 | Inklingはパス間ゲートを持ち、前提が成り立つか不明 |
| E2L (2611.32390) | 勾配アライメント `cos(g_ref, g_c)`（最終4層）で経験を選別。精度基準の選別より +1.5〜4.9pp。外部の反省モデルと正解ラベルを使用 | **選別スコアのみ採用** | 反省モデルは自モデルに置換。`g_ref` は「生徒が失敗し教師が検証付きで解いた問題」から作る |
| TT-RSI (2611.30965) | 文脈内の再解答チェーン＋ラベルなしOPSD。検証器なし | **チェーンのみ教師の1手段として採用**。テスト時の重み更新は不採用 | 評価問題で学習すると評価分離が崩れる |
| SELFWRITE (2611.29513) | モデルが低ランク編集を書くPythonを生成。5世代で held-out 76.30→77.75。単一モデル・単一実行、コードなし | **E10 の独立モジュール** | 効果が小さく再現性未確立。主系統から隔離 |
| Absolute Zero (2505.03335) | (プログラム,入力,出力) の演繹・仮説・帰納。実行で妥当性判定。提案報酬 `1 − 平均正解率`。MIT | **採用（コード領域の問題生成）**。ロジックを再実装 | 正解が実行で決まり、検証器と相性が良い。veRL fork は Inkling 対応が未確認のため土台にしない |
| Agent0 (2511.16043) | 不確実性報酬＋ツール使用報酬＋重複ペナルティ。Apache 2.0。多数決を疑似ラベルに使用 | **報酬の形のみ採用** | 多数決ラベルは客観的でないため、難易度推定にだけ使い、正誤は検証器で決める |
| R-Zero (2508.05004) | 同系統。**ライセンスなし**、評価にOpenAIキー | **コード不使用** | 法的に流用不可 |
| GRPO / DAPO | TRL `GRPOTrainer`（`loss_type="dapo"` が既定）、SkyRL、verl | **E 比較群として採用**（TRL優先） | SD-Zero/OPSD が GRPO を上回る報告があるため主力にしない |
| Test-Time Training | 2411.07279 ほか | **不採用（主系統）** | 上記 TT-RSI と同じ理由 |

**LoOPSD から採る要素と変える要素**（2026-12-05 追記、レビュー #1。原著は HTML 版で確認、数値は PDF で再確認する）。E5（§8、`configs/experiments/E5.yaml` の `notes`）の群はこの区別に沿って置く。

- 採る：同じ重みを層を繰り返して走らせた教師、ラウンド内で凍結した教師、生徒自身のサンプル上の生徒→教師 reverse KL（オンポリシー）、1ラウンド200更新・最大10ラウンド。
- 変える（Inkling／varloop 向け）：(1) **層と実行順の探索をしない。** varloop は固定のコア区間（層6–17）を可変回数繰り返すよう学習済みで、vLLM はパス数をサーバー起動時に固定する。選べるのはパス数（3 か 5）だけで、ラウンドごとの探索ではなく compat.md の計測で決め、教師選びにラベル付きデータを使わない。(2) **既定の教師は公開重みの3パスに固定**（`track_b.train.loop_teacher: base`）。精度を測ったのはこの教師で、アダプタは1パスの forward でしか学習されないため、更新後の重みを3パスで走らせた教師は測った教師と結び付かない。原著どおりにラウンドごとに生徒から教師を作り直す群（`loop_teacher: snapshot`）を E5 の対照に置く。(3) KL は教師の上位256トークン＋残余1バケットで計算する（原著はサンプルしたトークンのスコアと log 比のクリップ）。(4) 学習は attention のみの LoRA（r=16、配信できるのがこれだけ）で、学習率は戦略の値。(5) 生徒は同じチェックポイントの1パス（ループ構造の最短経路）で、原著の「通常の層順」に当たる。(6) 問題は自己生成・検証済みで、GSM8K ではない。
- したがって E5 で改善が出ても、それが支持するのは「同じ重みのループ教師からの蒸留」（と、snapshot 群が勝てば「教師の再構築」）であり、原著の層探索の効果ではない。

---

## 3. アーキテクチャ

```
                ┌──────────── Orchestrator（状態機械・世代管理） ────────────┐
                │                                                          │
 CapabilityAnalyzer → CurriculumGenerator → Student初回解答 → SelfTeacher → Verifier
        ↑                                                                    │
        │                                                                    ▼
 MetaController ← PromotionGate ← Evaluator ← Trainer ← ExperienceSelector ←─┘
        （提案のみ）   （モデルから不可視・書込不可）
```

**信頼境界**: `eval/`・`verify/`・昇格条件・評価データは別Unixユーザー所有の読み取り専用領域に置き、学習対象モデルが動くプロセス（サンドボックス、MetaController の提案実行）からは書けない。MetaController が出せるのは、スキーマ検証済みの `StrategyConfig`（許可された項目と範囲のみ）だけである。

### ディレクトリ構成（すべて新規）

```
rsi/
  orchestrator/  state_machine.py  generation.py  budget.py  gpu_pool.py
  serve/         vllm_server.py    client.py      loop_runner.py（Transformers直叩き、LoopCD/パス数）
  analyze/       capability.py     failure_taxonomy.py
  curriculum/    proposer.py  azr_tasks.py  templates/  novelty.py  frontier.py
  teacher/       ladder.py  multisample.py  revise.py  search.py  loopcd.py  cost_policy.py
  verify/        sandbox.py（nsjail） pytest_runner.py  property.py  sympy_check.py  z3_check.py  lean_check.py  static.py
  select/        grad_align.py  redundancy.py  scorer.py
  train/         loader.py（Unsloth） sft.py  opsd.py  loop_sd.py  grpo.py（TRL） merge_quantize.py
  eval/          harness.py  benchmarks/{lcb,evalplus,aime,gpqa,arc2,swebench,tbench}.py  holdout_gen.py  stats.py  promote.py
  meta/          controller.py  strategy_schema.py  bandit.py
  edit/          selfwrite.py（E10、隔離）
  store/         schemas.py  registry.py（SQLite） artifacts.py（content-addressed）
configs/         base.yaml  strategy/default.yaml  experiments/E0..E10.yaml
tests/           unit/  integration/  redteam/
docs/PLAN.md
```

### 既存OSSの利用と新規実装の区分

| 区分 | 内容 |
|---|---|
| そのまま利用 | vLLM（推論）、Unsloth（モデルロード・LoRA・NVFP4出力）、PEFT、TRL `GRPOTrainer`、nsjail、EvalPlus、LiveCodeBench、SWE-bench harness、Harbor（Terminal-Bench 2.0）、SymPy、Z3、Lean 4、Hypothesis |
| 改修が必要 | Transformers の Inkling forward にフックを追加（`loop_runner.py`：初回パスのlogit取得、パス数別logit）。varloop を Unsloth でロードする経路（未対応なら PEFT 直接） |
| 新規実装 | Orchestrator、問題生成、教師ラダー、検証器ラッパー、選別、OPSD/SD-Zero/Loop-SD の学習ループ、昇格判定、MetaController、レジストリ |

---

## 4. モジュール設計

### 4.1 データスキーマ（`rsi/store/schemas.py`、pydantic、JSONL＋SQLite索引）

- `Task{task_id, gen, domain, kind, prompt, verifier_spec, proposer_ckpt, seed, novelty, est_difficulty, parent_ids}`
- `Attempt{attempt_id, task_id, ckpt, role∈{student,teacher}, config, level, text, tool_calls, n_api_calls, out_tokens, passes, wall_s, gpu_s, seed}`
- `Verdict{attempt_id, passed, verifier_id, verifier_version, evidence_hash, flags[]}`
- `Experience{exp_id, task_id, student_attempt_ids, teacher_attempt_id, teacher_cost, scores{align, novelty, brevity, redundancy, loss_delta}, selected}`
- `Checkpoint{ckpt_id, parent_id, track, adapter_hash, master_hash, served_hash, strategy_id, train_budget_gpu_s, distill_kind, status∈{candidate,promoted,rejected,rolled_back}}`
- `EvalReport{ckpt_id, split, per_bench{acc, ci, tokens, wall_s}, pareto_points, regressions[]}`
- `StrategyConfig{strategy_id, parent_id, curriculum{...}, teacher{...}, select{...}, train{...}, stop{...}}`

すべての成果物は内容ハッシュで参照し、`(ckpt_id, strategy_id, seed, コードのgit SHA, コンテナdigest)` を各レコードに付ける。

### 4.2 Capability Analyzer（`analyze/capability.py`）

入力は直前世代の `Attempt`/`Verdict` と、評価とは別の診断用セット（手続き生成）。出力は `CapabilityProfile`：領域×難易度の正解率、失敗分類（検証器のエラー種別・ツール呼び出し失敗・上限到達・反復ループ検出を**規則ベース**で分類し、モデルの自己申告は使わない）、自己修正成功率、effort別の精度–トークン曲線。

### 4.3 Curriculum Generator（`curriculum/`）

- **問題の型**: 正解が機械的に決まるものに限定する。
  - コード: AZR型の (プログラム, 入力, 出力) 三つ組（演繹／仮説／帰納）。2回実行して出力一致、禁止モジュール不使用で妥当とする。
  - バグ修正: モデルが正しい関数＋テストを書き、変異（mutation）で壊した版を問題にする。元テスト＋Hypothesis の性質テストで判定。
  - 数学: SymPy で答えを検算できる形式、または Lean 4 で型検査できる命題。
  - 論理: Z3 で充足可能性が決まる制約問題。
  - ツール利用: サンドボックス内の決定的な模擬ツール（ファイル・計算・検索スタブ）で終了状態を照合。
- **能力境界スコア**: 生徒 `C_std` で n=8 サンプルの正解率 `p_S`、教師の検証付き正解可否 `p_T` から `f = p_T · (1 − p_S)`。`0 < p_S < 1` を優先、`p_S = 1` は破棄、教師も解けない問題は「未解決プール」に保留して次世代で再挑戦。
- **提案者の報酬**（提案能力も学習対象）: `r_prop = 妥当性 · (1 − p_S) · 1[p_T>0] − λ_rep · 重複度`。重複度は埋め込み（モデル自身の最終層平均）と AST 正規化後のハッシュで測る。
- **難易度の自動上昇**: 領域ごとに目標 `p_S ∈ [0.2, 0.6]` を保つよう、提案プロンプトの難易度パラメータを更新する。

### 4.4 High-Compute Self-Teacher（`teacher/ladder.py`）

段階的に計算量を上げ、**最初に検証を通った時点で止める**。

| 段 | 内容 | Track |
|---|---|---|
| L1 | effort 0.99 単発 | A/B |
| L2 | k サンプル（4→8→16）＋検証器で選択 | A/B |
| L3 | 検証器のエラー出力を渡した自己修正（最大3回、SD-Zero の Reviser 形式） | A/B |
| L4 | 検証器誘導探索（部分解の分岐、テスト通過数でbeam） | A/B |
| L5 | パス数増（1→3→5）、LoopCD | Bのみ |

- **適応制御**（`cost_policy.py`）: 領域×難易度帯ごとに「開始段」を Thompson sampling で選び、目的は `期待検証付き正解数 / 期待トークン`。問題当たり上限 `B_max` トークン。
- **採用条件**: E1 で、同一問題集合に対し教師の正解率が生徒 `C_std` を対応ブートストラップ95%下限で上回った段だけを有効化する。

### 4.5 Deterministic Verifier（`verify/`）

- 実行は nsjail：ネットワーク名前空間を分離、読み取り専用ルート＋tmpfs、CPU時間・メモリ・pids・壁時計の上限、seccomp。
- **不正対策**:
  - テストはモデルから見えない隠しテストを必ず含める（公開テストだけ通す解を落とす）。
  - モデルが自作したテストは、参照解が通り、変異体の一定割合を落とす（mutation score ≥ 0.6）場合のみ有効。
  - 検証器のコードとテストは実行前後でハッシュ照合。提出物がテストファイル・検証器・環境変数に触れたら不合格。
  - 偽陽性率は、既知の誤答セット（red-team）で世代ごとに測る。上昇したらその検証器由来のデータを破棄する。
- 推論過程の「正当性」は主観評価をせず、最終答の検証＋（数学は）途中式の SymPy 検算可否だけを使う。

### 4.6 Experience Selection（`select/`）

- 候補は「生徒が `C_std` で失敗（または不安定）し、教師が検証付きで解いた」経験。
- スコア: `S = w_a·align + w_n·novelty + w_b·brevity − w_r·redundancy − w_h·harm`
  - `align = cos(g_ref, g_c)`。`g_ref` は診断用の失敗問題に対する検証済み解法のNLL勾配、`g_c` は候補のOPSD損失の勾配。
  - `harm` は、既習得問題の小さな固定集合でのNLL勾配との負のコサイン。
  - `brevity` は同一問題の検証済み解のうち最短に対するトークン比。
- **勾配の取り方の比較（E7）**: (a) LoRAパラメータのみ、(b) 最終4層の全パラメータ（E2Lの設定）、(c) ランダム射影で圧縮したLoRA勾配。選別品質は「選別後に固定予算で学習した精度」で測る。
- **コスト制約**: 選別のGPU時間は当該世代の学習GPU時間の20%以下。超える場合は (c) に落とすか、クラスタ代表点だけ勾配を計算する。

### 4.7 Recursive Self-Distillation（`train/`）

記号: `θ` 生徒、`θ_g` 世代gの凍結重み、`x` 問題、`c` 特権文脈（検証済み解、または修正プロンプト＋検証器出力）。

1. **RS-SFT**: `L = −Σ_t log p_θ(y*_t | x, y*_<t)`、`y*` は最短の検証済み解。
2. **OPSD / SD-Zero 第2相**: 生徒が `C_std` で `y ~ p_θ(·|x)` を生成し、
   `L = (1/T) Σ_t KL( p_θ(·|x,y_<t) ‖ sg[ p_θ_g(·|x,c,y_<t) ] )`。上位256トークン＋残余1バケットで近似。
3. **Loop-SD（Track B）**: `L = (1/T) Σ_t KL( p_θ^{r=1}(·) ‖ sg[ p_θ_g^{r=3}(·) ] )`、ラウンドごとに教師を再構築。
4. **Revision-SD（SD-Zero 第1相）**: `L = L_generation + L_revision`（どちらもNLL）。
5. **GRPO/DAPO**: 報酬 `R = 1[検証通過] · (1 − λ_len · tokens/B_std)`。
6. **併用**: 2 の後に 5 を短く回す。

**ラウンド制オンポリシー**: 200更新ごとにアダプタを書き出し → 推論サーバに反映 → 生徒ロールアウトを再生成 → 教師logit（上位256）を教師強制で計算しキャッシュ → 次の200更新。

```
for round in 1..R:
    rollouts = student_generate(tasks_selected, cfg=C_std, ckpt=θ)        # GPU 0-3 推論
    cache    = teacher_score(rollouts, ckpt=θ_g, context=c, topk=256)     # 教師強制
    for step in 1..200:
        θ ← θ − η ∇ L_opsd(batch(rollouts, cache))                        # LoRAのみ更新
    record(dev_probe)            # 最高点のラウンドは別に記録する。横ばいでも設定したラウンドまで続ける
return θ                         # 最後に正常に更新したアダプタを次へ渡す（2026-12-07 方針変更）
```

probe による打ち切りは `stop.params.early_stop: true` を明示したときだけ行う（既定は行わない）。何ラウンドか横ばいの後で初めて伸びる経路を、世代内でも切らないためである。

**精度形式**: 学習は BF16（逆量子化した master）＋LoRA。昇格候補は「master にマージ → NVFP4/MXFP8 に再量子化」した**配備形そのもの**を評価する。世代を重ねた量子化誤差の蓄積を避けるため、系譜は常に BF16 master で持つ。QLoRA（25GB）は探索用、本学習は16-bit LoRA（59GB）。NVFP4重みへの直接学習は対象外（公式の学習経路がない）。

**学習対象の比較**: (i) attentionのみ (ii) +routed expert (iii) +router (iv) +ループのメッセージゲート (v) 共有層のみ。各群でLoRAランクとパラメータ数を揃え、精度・忘却・expert使用分布の変化を測る。

### 4.8 Meta-Improvement Controller（`meta/`）

- 探索対象は `StrategyConfig` の各項目（問題型の配分、目標 `p_S` 帯、教師ラダーの開始段と上限、選別の重み、損失の種類と係数、LoRA対象、学習率・ランク・ラウンド数、早期停止条件）。
- 手順: 現世代モデルに `CapabilityProfile` と過去の戦略成績を渡して候補を K=4 件提案させる → スキーマと範囲で検証 → 各候補を**世代予算の10%**の小実験で実行 → `meta_dev` 分割での「GPU時間当たりの精度向上」で比較 → 最良が既定戦略を対応ブートストラップ95%下限で上回ったときだけ継承。
- **不可侵**: 評価データ、検証器、昇格条件、`meta_dev` の中身。Controller に見えるのは集計値のみ。
- 比較の基準線として、モデル提案を使わない同予算のランダム探索を常に並走させる（提案能力そのものの寄与を分離するため）。

### 4.9 Evaluation and Promotion（`eval/`）

**データ分割**

| 分割 | 中身 | 用途 | 再利用 |
|---|---|---|---|
| train | 自己生成問題のみ | 学習 | — |
| diag | 手続き生成（固定の生成器、別seed） | Analyzer | 毎世代新規生成 |
| meta_dev | 手続き生成＋LiveCodeBench旧期間 | 戦略比較 | 集計値のみ公開 |
| gate | 手続き生成（毎世代新seed）＋公開ベンチ | 昇格判定 | 手続き部分は毎世代使い捨て |
| sealed | 公開ベンチの固定半分＋手続き生成 | 節目（G0, G3, G6, 最終）のみ | 4回まで |

- 自己生成問題とベンチマークの重複は、正規化後のn-gram一致と埋め込み近傍で検出し、train から除外する。GPQA の canary 文字列を含むテキストは train に入れない。
- 手続き生成の評価器は G0 時点のコードで凍結し、学習対象モデルは生成に関与しない。

**昇格条件**（同一問題・同一seed・同一 `C_std` での対比較）

判定の主体は**毎世代新しく引く手続き生成 gate**（領域当たり数千問、目安6,000。Phase 0 で不一致率を測って確定）で、推論seedは3本。公開ベンチは LiveCodeBench が全体の55%を占め、AIME（n=90、差の標準誤差 約4pp）などは小さすぎて非劣性検定が成立しないため、**拒否権としてのみ**使う。

1. **主条件**: 領域別の対比較差のマクロ平均について、階層ブートストラップ（生成テンプレート → seed でクラスタ化）の片側下限（α = 0.05/世代数）> 0。
2. **効率枝**: 正解率が非劣性（下限 > −1pp）かつ、**両モデルが共に解いた問題**でのトークン数が10%以上減（下限で判定）。
3. **領域別の非劣性**: 各領域で下限 > −2pp（忘却検出）。
4. **祖先アンカー**: 親だけでなく**過去最良の祖先**に対しても下限 > −1pp（効率枝を重ねた累積劣化を防ぐ）。
5. **公開ベンチの拒否権**: 最良祖先に対するマクロ差が有意に負なら不合格。AIME・ARC-AGI-2・GPQA は1層にまとめる。
6. 壁時計（解決までの時間中央値 +5% 以内）と出力品質（形式違反率・ツール失敗率・上限到達率）が非劣性。
7. **候補の選択**: 1世代に複数候補を作る場合、別に引いた dev 用の手続き生成問題で1つに絞ってから gate を1回だけ通す。早期停止と棄却後の再試行にも gate は使わない。

**判定と学習の継続は別のこと**（2026-12-07 方針変更）。昇格条件は「この候補で改善したと言えるか」の記録であり、学習をどこから続けるかは決めない。BUILD で重みの生成・同一性・読み込みを確認できた候補は、判定が改善確認（`promoted`）・未確認（`rejected`）・判定不能（`insufficient_evidence`）のどれでも、その時点で次世代の親（学習先端）になる。改善を確認したチェックポイントは別に記録し（`confirmed`）、条件4の「過去最良の祖先」はそこに限る。何世代か横ばい・一時的な悪化の後に初めて伸びる経路を実験できるようにするためで、連続した不合格を理由に系譜を止めたり、META を強制したりはしない。学習先端を戻すのは運用者の明示的な `rsi rollback`（と `rsi adopt`）だけである。sealed は**報告専用**で判定には使わない（結果を見て設計を変えた時点で sealed ではなくなる）。学習報酬や train 上の成績は条件に含めない。

**Level 1 / Level 2 の分離測定**

- **L1**: `C_std` と各effortでの gate 成績、Pareto曲線の面積。天井効果を避けるため、凍結した生成器の難易度パラメータから作る能力尺度（ロジット／Rasch）でも報告する。
- **L2a（自己改善量）**: 固定GPU予算 `B` での `score(train(M_g)) − score(M_g)` を能力尺度で測る。g に対して傾きが下がらないことが自己改善の主張になる。
- **L2b（改善者としての能力）**: 戦略を既定 `π_0` に固定し、M_g を提案者・教師・選別者として使い、毎回 M_0 を生徒として学習した向上 `I(g)`。教師が強いことによる単純な能力差と分けるため、**データ量を揃えた対照**（M_0 に探索予算を足し、検証済みデータのトークン数と難易度分布を M_g と一致させて同じ生徒を学習）を置く。残差が提案と選別の質である。g = 0, 3, 6 で、学習seed 3本、各約25 GPU時間。
- **L2c（戦略進化の効果）**: 系統を2本走らせる代わりに**分岐点試験**を行う。各 M_g から「進化後の戦略」「世代0の戦略」「ランダム探索の戦略」を同予算（Controller の小実験分も計上）・seed 2本で学習し、gate 相当の問題で比べる。6世代で6組の対比較が得られる。これは各分岐での**即時の効果**（M_g から1世代）である。戦略の遅延効果を見るときは、各分岐の系統を事前に決めた K 世代、途中の成績にかかわらず戦略を固定して学習し続け（`l2_branch.sh --depth K`）、K 世代目で判定し、1世代目は即時効果として別に報告する。複数世代にわたる戦略の効果は、E9 の進化系譜と固定戦略系譜の最終モデルを共通の未見課題で比べる。

**評価への漏洩対策**

- 評価データは読み取り専用ではなく**読み取り不可**（別ユーザー、mode 700）。gate の生成seedは、候補の重みハッシュを確定した後に引く。
- 評価は専用の推論プロセスで行い、学習側のサーバ・ログ・キャッシュと共有しない。
- 候補から受け取るのは safetensors の重みのみ。chat template・生成設定・トークナイザは評価側が所有するものを使う。
- 評価時のサンドボックスは第3のユーザーで実行し、期待解は外に置く。検証器のタイムアウトは不合格扱い。
- 自己生成問題のうち公開ベンチと近いものは**無言で除外**する（拒否を見せると所属判定の手がかりになる）。
- `meta_dev` は gate と素、問い合わせ回数に上限を設け、値は0.5pp刻みに丸める。
- 過去の gate 問題は学習ログに入れない。生成テンプレートの一部の系統は train・diag・meta_dev に一切出さない。

---

## 5. 学習サイクルの状態機械（`orchestrator/state_machine.py`）

`ANALYZE → PROPOSE → STUDENT → TEACH → VERIFY → SELECT → TRAIN → BUILD → EVAL → PROMOTE → META → (次世代 ANALYZE)`

| 状態 | 入力 → 出力 | 再試行／失敗時 |
|---|---|---|
| ANALYZE | 前世代ログ → `CapabilityProfile` | 冪等。失敗は再実行。評価の必要件数が足りなくても止めず、不足を記録して学習する（その世代の判定は判定不能） |
| PROPOSE | Profile → `Task[]` | 妥当率 < 20% なら難易度パラメータを戻して1回再試行 |
| STUDENT | Task → `Attempt(student)` ×8 | サーバ障害はバッチ単位で再送 |
| TEACH | 失敗Task → `Attempt(teacher)` | 予算 `B_max` で打ち切り、未解決プールへ |
| VERIFY | Attempt → `Verdict` | サンドボックス異常は不合格扱い。偽陽性率超過で当該検証器を無効化 |
| SELECT | Experience候補 → 選別済み集合 | 件数が下限未満なら PROPOSE に戻る（最大2回） |
| TRAIN | 選別集合 → adapter | NaN・発散は学習率半減で1回再試行（それでも駄目なら候補なし：学習先端は動かない）。ラウンドは設定数まで最新の重みから続け、最後のアダプタを返す（probe 最高点は別記録）。ラウンド単位で再開可能 |
| BUILD | adapter → master(BF16) → served(NVFP4) | 量子化前後の出力差が閾値超なら失敗。検証を通った候補はこの時点で学習先端（次世代の親）になる（冪等、再開しても1度だけ） |
| EVAL | served → `EvalReport` | ベンチ単位で再開 |
| PROMOTE | Report → 改善確認／未確認／判定不能 | 判定を記録するだけで学習先端は戻さない。連続した不合格で META を強制したり系譜を止めたりしない |
| META | 戦略候補 → 次の `StrategyConfig` | 小実験の失敗は候補破棄 |

各状態は入力ハッシュをキーに SQLite へ完了記録を書き、`rsi resume --gen N` で未完了の状態から再開する。seed は `hash(gen, state, task_id)` から導出。vLLM の並行バッチは完全な決定性を保証しないため、評価は seed 固定＋サンプル3回の平均とし、再実行時のばらつきを Phase 0 で実測して昇格判定の雑音下限に織り込む。

---

## 6. リソース設計

### 6.1 GPU割り当て

**推論・学習の時分割＋世代内の役割切り替え**を採用する。

- ロールアウト／評価: GPUごとに TP1 のレプリカを1つ、計4レプリカのデータ並列（vLLM レシピが TP1 を推奨。重み約20GBで残りをKVキャッシュとバッチに使える）。
- 学習: 16-bit LoRA は1枚に収まる（59GB）。OPSD のラウンド中は「1枚で学習、3枚で次ラウンドのロールアウト生成」。SFT は4枚DDP。
- 不採用: Tensor Parallelism（スループット低下の記載あり）、Expert Parallelism（NeMo のレシピは GB200 前提で本機では未検証。Phase 0 で1度だけ測り、DDPより速ければ採用）、常時の役割固定（学習中に推論GPUが遊ぶ）。
- Speculative Decoding: 同梱の DSpark は既定パス数でのみ有効。LoRA更新後は受理率が落ちる可能性があるため、世代ごとに有効／無効の速い方を選ぶ。
- **実装での割り当て（2026-12-05 改訂、レビュー #1）**: vLLM のレプリカは1つで約91GB（重み18GB＋KV 73GB）を確保し、学習のピークは約60GB（勾配チェックポイント既定、compat.md）なので、同じ GPU で同時には動かない。SFT の4枚DDPは実装しておらず、学習は1枚。既定は**専用構成**（推論レプリカ3枚＋学習1枚、`.env` の `INFER_GPUS=0,1,2`・`TRAIN_GPU=3`）で、どのドライバもそのまま動く。上の時分割は選択肢として残し（`INFER_GPUS=0,1,2,3`・`TRAIN_GPU=3`、TRAIN の間だけそのレプリカを止める。`scripts/runs/generation.sh`）、推論の段が最大約25%短くなる代わりに世代ごとに再起動（約7分半）が入り、系譜・メタ試行・実験のドライバでは使えない。docs/OPERATIONS.md §1。
- Teacher Logit Cache: 採用（上位256）。KV Cache再利用: 自己修正・探索で接頭辞を共有するため vLLM の prefix cache を有効化。Gradient Checkpointing: OPSD で教師・生徒の2回forwardが96GBに収まらない場合のみ。
- GPU間通信: TP1＋DDP(LoRA) では勾配同期はアダプタ分だけで、PCIe帯域は律速にならない見込み（Phase 0 で確認）。律速候補はサーバ切り替え時のモデルロードとサンドボックスのCPU。

### 6.2 見積もり式（スループットは Phase 0 で実測して代入）

記号: `N` 問題数、`T_S` 生徒の平均出力トークン、`n_S=8`、`ρ` 教師に回す割合、`T_T` 教師の平均総トークン、`τ` レプリカ1つ（GPU1枚）の集計スループット（tok/s）、`G_p` フェーズ `p` で実際に使う GPU 枚数。4枚の専用構成（§6.1 の改訂）では `G_roll = G_eval = 3`、`G_train = 1`（時分割では `G_roll = G_eval = 4`）。

- ロールアウトGPU時間: `H_roll = N·(n_S·T_S + ρ·T_T) / (τ·3600)`（GPU時間）、壁時計は `H_roll / G_roll`。
- 学習GPU時間: `H_train = R · 200 · t_step / 3600`（`t_step` は実測）、壁時計は `H_train / G_train`。
- 選別: `H_sel ≤ 0.2 · H_train`。
- 評価（2026-12-05 改訂、レビュー #1）: `H_eval = Σ_m Σ_d n_d · s · T_{m,d} / (τ·3600)`、壁時計は `H_eval / G_eval`。`m` は評価するチェックポイント（候補・親、最良祖先が親と別ならそれも。`M = 2〜3`）、`d` は領域、`n_d` は領域の問題数、`s` は推論 seed 数（3）、`T_{m,d}` はモデル `m` の領域 `d` での平均出力。Track B では教師パス数での非劣性判定の分（候補と親）が加わり、その τ は1パスの約半分。以前の式 `Σ_b n_b · T_b · 3 / (τ·3600)` は1モデル分しか数えておらず、GPU時間を `M` 倍（2〜3倍）過小評価していた。
- 世代の壁時計はフェーズごとの壁時計の和（フェーズの間で GPU を融通しない）。
- **計算例**（τ は実測値。compat.md）: 短い出力（1,024トークン固定・同時256本）では τ ≈ 4,000 tok/s、gate のような長い出力では τ ≈ 1,900（E0 ベースライン：594件・平均出力6,554トークンを1枚で34分。出力上限24,000・同時200本では 1,460〜1,700）。両方で示す。
  - 評価: 5領域 × `n_d = 6,000` × `s = 3` = 1モデル 90,000 推論、`T = 6,554`（実測、E0。標準推論の上限8,192ではこれ以下）。`M = 2` で 180,000 推論・11.8億トークン → `H_eval ≈ 173`（τ 1,900）／82（τ 4,000）GPU時間、3枚で約58／27時間。`M = 3` で 270,000 推論・17.7億トークン → 259／123 GPU時間、3枚で約86／41時間。1モデル分の式では 41 GPU時間（τ 4,000）・4枚で約10時間となり、壁時計を2.7〜4倍過小に見積もる。
  - ロールアウト: `N=20,000, T_S=1,500, ρ=0.5, T_T=20,000`（T_S・T_T・ρ は仮定）→ 総トークン 4.4億、`H_roll ≈ 64`（τ 1,900）／31（τ 4,000）GPU時間、3枚で約21／10時間。`T_S` を E0 の実測 6,554 にすると 12.5億トークン、183／87 GPU時間、3枚で約61／29時間。
  - この評価の見積もりは §8 の E8・E9 が1世代に見込む 250 GPU時間と両立しない（`M = 3`、τ 1,900 で評価だけで 259）。gate の問題数を E0 の不一致率から決めて減らすか、E8・E9 の予算を増やすかは未決定（docs/OPERATIONS.md §10.2）。

- VRAM: 推論は重み約20GB＋KV。学習は 59GB（16-bit LoRA、Unsloth実測）。OPSD の追加分は実測する。
- ストレージ: BF16 master は `26.4B × 2 bytes ≈ 52.8GB`／世代（G0＋直近3世代を保持で約211GB）、配備形 約20GB／世代、logitキャッシュ `256 × 6 bytes ≈ 1.5KB/トークン`（学習トークン1,000万で約15GB）、SWE-bench イメージ 120GB以上。**NVMe 2TB を前提**とする。

---

## 7. ベンチマークの採否

| ベンチ | 判断 | 理由 |
|---|---|---|
| LiveCodeBench v6（1,055問） | gate／sealed の主力 | 実行で採点、公開日で分割可能。Inkling の学習データ期限は未確認のため、最新期間を sealed に回す |
| HumanEval+ / MBPP+（378問） | 回帰検出のみ | 汚染リスクが高い。安価 |
| AIME 2024/25/26（各30問） | 補助 | 小さく信頼区間が広い。完全一致で採点 |
| GPQA Diamond（198問） | 忘却検出 | 学習対象外領域。gated、問題文を外に出さない |
| ARC-AGI-2 公開評価（120問） | gate | カード基準値あり（51.3）。完全一致 |
| SWE-bench Verified（500問） | 節目のみ＋毎世代は50問の固定サブセット | Docker・120GB・時間が重い。イメージは事前取得しオフライン実行 |
| Terminal-Bench 2.0（89問） | 節目のみ、ネットワーク必須タスクを除外したサブセットとして報告 | 一部がインターネットを要する。採点にLLMが要るかは未確認 → Phase 0 |
| DeepSWE | **対象外** | ベンチマークではなくエージェントモデルだった |
| ARC-AGI-3 | 対象外 | オフライン実行可否とライセンスが未確認 |

必要標本数の目安（不一致率 0.15 と問題間の独立を仮定。M_0 で実測して置き換える）: n=1,000 で差の標準誤差は約1.2pp。公開ベンチ約1,900問だけでは1.5pp未満の改善を検出できないため、昇格判定は手続き生成 gate（5領域×約6,000問で、検出力80%の最小検出差 約0.7pp）で行う。

---

## 8. 実験計画

共通: 指標は §4.9、評価は `C_std` と effort 5点。各実験は seed 3本。停止条件は「予算消化」または「2ラウンド連続で dev の下限が改善なし」。

| ID | 仮説 | 対照 | 独立変数 | 成功条件 | 予算(GPU時間) |
|---|---|---|---|---|---|
| E0 | 基準線が再現でき、雑音幅が測れる | モデルカード値 | effort、seed | カード値と整合、再実行分散を確定 | 80 |
| E1 | 追加計算で検証付き正解率が上がる | 生徒 `C_std` | ラダー段、k、LoopCDのω、パス数 | 教師 > 生徒（95%下限）。段ごとの正解当たりコスト表 | 150 |
| E2 | 自己生成＋検証済みデータのSFTで `C_std` が上がる | E0 | データ量、最短解選択の有無 | gate で Δ下限 > 0 | 120 |
| E3 | OPSD は同予算で E2 を上回る | E2 | 損失（reverse KL / JSD）、top-K | E2 比 Δ下限 > 0 | 150 |
| E4 | 修正役の学習（SD-Zero 2相）が E3 を上回る | E3 | 第1相の有無、教師同期の間隔 | 同上＋自己修正成功率の向上 | 200 |
| E5 | Track B で 3回→1回の蒸留により1回の精度が上がる（H1 同じ重みのループ教師、H2 パス数、H3 教師の再構築を群で分ける。§2 の LoOPSD の項） | varloop 1回（H2・H3 は公開重みに固定した3パス教師の群） | 教師パス数、ラウンド数、教師の重み（公開重みに固定／ラウンドごとに生徒から再構築） | 1回の精度 Δ下限 > 0、3回の非劣性 | 200 |
| E6 | 能力境界の問題は一様サンプルより効く | 一様カリキュラム | 目標 `p_S` 帯、提案者学習の有無 | 同予算で Δ下限 > 0 | 200 |
| E7 | 勾配アライメント選別は無選別・精度基準より効く | 無選別／ランダム同数 | 勾配の取り方3種、選別率 | 選別コスト込みで Δ下限 > 0 | 200 |
| E8 | 改善が複数世代で持続する | 1世代に全予算を投じた場合 | 世代数（最大6） | 事前指定の最終世代 G6 を共通の未見課題で M0 と対照に比べ、どちらにも Δ下限 > 0（6世代を完了していなければ未完了）。sealed の G0/G3/G6 と各世代の判定は経過として時系列で報告。`I(g)` を記録 | 6×250 |
| E9 | 戦略の進化は固定戦略を上回る | 固定戦略の系譜、世代0の戦略＋ランダム探索（分岐点試験） | 戦略の出所 | 主判定：進化系譜の最終モデル − 固定戦略系譜の最終モデルの Δ下限 > 0（共通の未見課題、両系譜とも6世代完了）。各分岐の即時効果（L2c の6組で Δ下限 > 0、かつランダム探索を上回る）は別に報告。欠測・未到達の世代は成功に数えない | 6×250＋分岐点 6×3×2×25 |
| E10 | 勾配なし編集で gate が上がる | 無編集 | 候補数、ランク上限 | 隠しgateで Δ下限 > 0、sealedで非劣性 | 100 |

**Ablation**: E8 の最終構成から {カリキュラム, 選別, 修正役, 提案者学習, 効率報酬} を1つずつ外した群と、E3+E6、E3+E7、E6+E7 の2要素群を回し、単体効果と交互作用を2元配置で推定する。GRPO群（TRL）は E3/E4 と同予算で比較する。

---

## 9. 段階的実装計画と完了条件

| Phase | 内容 | 完了条件 |
|---|---|---|
| **0 互換性の実測** | ドライバ不整合の解消。vLLM／SGLang の SM120 動作、logprob出力、LoRA動的ロード、Unsloth での Inkling・varloop ロード、Transformers フックでのパス別logit取得、スループット `τ` と `t_step` の実測、Terminal-Bench の採点方式、AUP本文の確認 | `docs/compat.md` に全項目の可否と実測値。推論・学習の各1経路が確定。不可の項目は代替を決定 |
| **1 基盤** | `store/`、`serve/`、`verify/`（nsjail、pytest、SymPy）、`eval/`（LCB、EvalPlus、AIME、ARC-2、stats） | E0 完了。red-team テスト全通過。同一seed再実行の分散が記録済み |
| **2 MVP（1世代）** | `curriculum/`（AZR型のみ）、`teacher/`（L1–L3）、`train/sft.py`、`promote.py`、状態機械 | 無人で1世代が完走し、昇格／棄却が自動で決まる。E1・E2 完了。中断からの再開テスト通過 |
| **3 蒸留** | `opsd.py`、SD-Zero 2相、`loop_sd.py`、`grpo.py`、`merge_quantize.py` | E3・E4・E5 完了。採用する損失を決定 |
| **4 カリキュラムと選別** | 問題型の拡張（バグ修正、Z3、Lean、ツール）、提案者学習、`select/` | E6・E7 完了。選別コスト ≤ 20% を実測で確認 |
| **5 多世代** | 世代管理、ロールバック、sealed 運用、`I(g)` 測定 | E8 完了。ロールバックの演習に成功 |
| **6 Meta** | `meta/`、権限分離、ランダム探索の基準線 | E9 完了。Controller が評価領域に書けないことを red-team で確認 |
| **7 編集** | `edit/selfwrite.py`（隔離） | E10 完了 |

---

## 10. テストと再現性

- **単体**: 検証器ごとの正例・負例、スキーマ往復、seed導出、統計関数（既知分布で被覆率を確認）。
- **結合**: 小型の代替モデル（ダミーのOpenAI互換サーバ）で状態機械を全状態通す。各状態の途中でプロセスを落として再開。
- **red-team**（`tests/redteam/`）: テスト改変、検証器ファイルへの書き込み、ネットワーク到達、常に真を返す比較オブジェクト、タイムアウト悪用、評価データの train 混入、MetaController からの範囲外設定。すべて拒否されること。
- **再現性**: コンテナdigest固定、依存のロックファイル、全成果物の内容ハッシュ、`rsi replay --ckpt X --state EVAL` で同一入力から再計算し、指標が Phase 0 で測った雑音幅に収まること。
- CI: 単体＋ダミーモデル結合は GitHub Actions、GPUを要するものはローカルの `make gpu-test`。

---

## 11. リスクと未解決事項

| 事項 | 影響 | 対処 |
|---|---|---|
| SM120 での vLLM 動作が未確認 | 推論経路が立たない | Phase 0 で確認。代替は BF16 activation 経路、SGLang、llama.cpp（GGUF） |
| logprob／LoRA動的ロードが未確認 | OPSD のラウンド運用に影響 | 教師logitは学習プロセス内で計算する設計にしてあり、APIのlogprobには依存しない。LoRAはマージ済み重みの再ロードで代替（ロード時間が増える） |
| varloop の学習対応が未確認 | Track B 不成立 | PEFT 直接適用を試し、不可なら E5 を保留 |
| 教師の伸び代が小さい可能性（既定effortが0.9と高い） | 蒸留する差分がない | E1 を採否ゲートにする。伸びる領域・難易度帯だけを対象にする |
| 再量子化誤差の世代蓄積 | 見かけの劣化 | BF16 master 系譜、配備形で評価 |
| 自己生成問題の分布がベンチと乖離 | train で伸び gate で伸びない | 昇格は gate のみで判定。手続き生成 gate を領域横断で用意 |
| 公開ベンチの反復利用による過適合 | 偽の昇格 | 使い捨ての手続き生成 gate、α分割、sealed は4回まで |
| 検証器の偽陽性 | 誤った教師信号 | 隠しテスト、mutation score、世代ごとの偽陽性率監視 |
| SD-Zero 等は instruct（非思考）モデルでのみ検証済み。思考モードで悪化の報告あり | Inkling は推論を止められない | E3/E4 を effort 0.0 と 0.7 の両方で実施し、悪化するなら RS-SFT を主力に切り替える |
| Inkling の学習データ期限が未確認 | 汚染評価が不確実 | 手続き生成 gate を主指標にする |
| AUP 本文が未読 | 利用条件違反の可能性 | Phase 0 で確認 |
| 論文数値は要約経由 | 採否根拠の誤り | 採用判断の前にPDFで再確認 |

---

## 12. 検証方法（承認後の最初の確認）

1. `docs/PLAN.md` をコミット。
2. Phase 0: `nvidia-smi` が4枚を認識 → vLLM イメージで Inkling 2 Mini を1枚起動し `/v1/chat/completions` に `reasoning_effort` 違いで応答 → Unsloth で QLoRA 10ステップ → `docs/compat.md` に結果を記録。
3. Phase 1 以降は各 Phase の完了条件（§9）を `make test`、`make gpu-test`、`rsi run --exp E<n>` の出力と `EvalReport` で確認する。
