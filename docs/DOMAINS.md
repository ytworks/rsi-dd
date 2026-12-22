# 対象領域（ドメイン）を定義して取り込む

特化させたい領域を **領域プロファイル**（`configs/domains/<id>.yaml`）で指定する。同じ CLI とコア実装のまま、
プロファイルごとに出題の資料・技能・出力契約・採点器・分割が変わる。

守られること：

- **採点と昇格の規則はコードにある。** プロファイルは登録済みの採点器・タスク型・ツールを名前で参照するだけで、
  中身を定義・変更できない。モデルも変えられない。
- **評価用の本文・正解・ツール履歴・カナリアは学習側に置かれない。** gate / sealed / holdout の項目は評価パッケージに
  まとめて評価ボックスへ渡し、学習側には学習に使ってよい役割の資料と、ハッシュだけの除外索引が残る。
- **相関のある項目は分割を跨がない。** 文書の改版・表記ゆれ・日本語の完全な写し・同一案件・同じ雛形から合成した
  兄弟例は、同じ分割に入る。
- **データを差し替えたら分かる。** 取り込みごとにデータ版（`data_version`）が決まり、世代の再開時に照合される。

> 現状：プロファイルの検査・取り込み・評価ボックスへの取り込みに加えて、ANALYZE から配信までの全ステージが
> プロファイルを使う（「9. 世代の中での使われ方」）。偽モデルと例の2プロファイルで単体・結合試験を通している。
> 実モデル・実データでの受け入れ（指示 1/2 の最初の受け入れ単位）はまだ。

## 1. 最短手順

1. `configs/domains/<id>.yaml` と、データ・スキーマを置く `configs/domains/<id>/` を作る（「2.」「3.」）。
   例が2つある：`ja_procedures`（日本語の手順照会、知識型）と `struct_convert`（構造化データ変換、手続き型）。
   どちらのデータも合成で、小さすぎて判定には足りない。
2. 検査する（GPU もモデルも使わない。何も書き込まない）。

   ```bash
   docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm dev \
     python -m rsi.cli domain check ja_procedures
   ```

   問題があれば全部を一覧して終了コード 1。未登録の採点器・タスク型・ツール、合計が 1 にならない分割、
   `trainable: false` なのに `train` 役割を持つ出典、存在しないファイル、壊れた JSON Schema などが対象。
3. データを取り込む（「5.」）。評価の隔離を使う run では、評価パッケージを評価ボックスへパイプで渡す。

   ```bash
   C="docker compose --env-file .env -f docker/compose.yaml"
   $C --profile dev run --rm -T dev python -m rsi.cli domain import ja_procedures --to-box \
     | $C --profile evalbox run --rm -T evalbox python -m rsi.eval.isolation import-domain
   ```

   隔離しない run（`eval.isolation.enabled: false`）では `--to-box` を外す。評価パッケージは学習側の木の外
   （`<data root>/domain_eval/`、所有者だけが読める）に置かれるが、同じ uid から読めるので隔離ではない。
4. run の設定に `domain: ja_procedures` と書く（「6.」）。読み込み時にプロファイルが検査され、問題があれば
   どのステージも始まらない。`rsi run` は取り込み済みのデータ版を世代に固定する。

内容の確認は `python -m rsi.cli domain show ja_procedures`（`--json` で全項目）。

## 2. プロファイルの書き方

知らないキーはエラー。データとスキーマのパスは `configs/domains/<id>/` からの相対（絶対パスも可、`$RSI_DATA_ROOT`
のような環境変数は展開される）。ファイル名は `<id>.yaml` にする。

| キー | 意味 |
|---|---|
| `id` | `a-z 0-9 _`、64文字まで。系譜は（id, version, プロファイル hash）に結び付く |
| `version` | 1 以上の整数。変えたら上げる |
| `title` / `purpose` / `out_of_scope` | 何のための特化か、何をさせないか（提案者に見せる文） |
| `language` | `ja`、`en` など。採点器の正規化（全角半角、空白、漢数字）に使う |
| `io.input` / `io.output` | `text` / `json` / `table`、`text` / `json` |
| `io.output_schema` | 出力の JSON Schema（`io.output: json` のときだけ）。値の制約もここに書く |
| `io.answer_contract` | 回答の書き方（例：最終行に出典ID・版・根拠） |
| `io.abstain` | 保留の語（拡張。省略時は言語の既定） |
| `skills[]` | 技能分類。`id`、`description`、`important`（昇格で技能別の下限がかかる）、`min_eval_items`（gate に要る件数）、`min_train_items`（世代ごとの学習例の下限） |
| `sources[]` | データの出典（「3.」） |
| `splits` | `train / steer / train_dev / meta_dev / gate / sealed / holdout` の割合（合計 1、`holdout` の既定は 0）と任意の `time_cutoff`（ISO 日付） |
| `tools` | 許可するツール（登録済みの実装の名前） |
| `families` | 出題に使うタスク型（登録済み）と重み |
| `scorer` | 採点器（登録済み） |
| `required` | `primary_metric`（`solve_rate` / `pass_at_1`）、`min_clusters` |
| `retain[]` | 退行させてはいけない汎用能力：`procedural_gate`、`procedural_gate:<領域>`、`multiturn:<suite>`、`benchmark:<名前>` と許容幅 `margin_pp` |
| `protect_steer` | `true` なら steer 役割の本文も評価ボックスにだけ置く（拡張、既定 `false`） |

`profile_hash` はプロファイルの全項目と `io.output_schema` のファイルの中身の sha256。スキーマを書き換えても変わる。

## 3. 出典とデータの形式

```yaml
sources:
  - id: manual
    kind: document              # document | table | task_template | tool_spec | benchmark
    path: data/manual.jsonl     # ファイルかディレクトリ（中の .jsonl .json .csv .md .txt を全部）
    version: "2026-11"
    license: 社内利用可（学習可）
    trainable: true             # false: 提案者にも学習器にも渡らない（評価の役割だけ）
    roles: [train, steer, train_dev, meta_dev, gate, sealed, holdout]   # この出典を使ってよい役割
    group_by: [doc_id]          # 同じ値の項目は同じ分割に入る（改版・同一案件・派生雛形）
    time_field: published_at    # splits.time_cutoff と比べる日付の項目
    skills: [lookup_step]       # 拡張：技能を書いていない項目の既定
    purpose: 手順文書            # 拡張：manifest に記録する用途
    canary: RSI-CANARY-xxxx     # 拡張：この出典の文に入れた目印（12文字以上）
```

1行1項目の JSON Lines が基本。どの項目にも `id`（出典内で一意）が要り、`skills`（技能 id のリスト）は任意。
それ以外の項目（`doc_id`、`revision`、`title` など）は `meta` として残る。`version` か `revision` があれば
その項目の版として `meta.version` に入る。

| kind | 必須の項目 | 中身 |
|---|---|---|
| `document` | `text` | 文書の本文。`.md` / `.txt` は1ファイル1文書（先頭に YAML front matter を書ける） |
| `table` | `rows`（オブジェクトのリスト） | 入力の表。`.csv` は1ファイル1表 |
| `task_template` | `template`（オブジェクト） | 課題の雛形（指示、手順、必須・禁止ツールなど。タスク型が読む） |
| `tool_spec` | `tool`、`spec` | ツールの説明。`tool` は `tools` にある名前。分割せず両側で使う |
| `benchmark` | `prompt`（または `question`）、`answer` | 運用者の評価項目。`evidence`・`tool_history`・`expected_state`・`verifier` も隠し項目として扱う |

## 4. 分割と役割

| 役割 | 使い道 | 置き場所 |
|---|---|---|
| `train` | 提案者の資料。学習器の入力になってよい唯一の役割 | 学習側 |
| `steer` | 能力分析と出題ヒント（提案者には集計だけ） | 学習側（`protect_steer` なら評価ボックス） |
| `train_dev` | 世代内のラウンド（チェックポイント）選び | 学習側 |
| `meta_dev` | 改善戦略（META）選び | 学習側 |
| `gate` | 昇格判定 | 評価パッケージ（評価ボックス） |
| `sealed` | 節目の報告だけ。領域単独の設定でも G0・G3・G6 に同じデータ版と採点器を使用 | 評価パッケージ（評価ボックス） |
| `holdout` | 実験の最終比較・Level 2 専用。昇格や戦略の選択には使わない | 評価パッケージ（評価ボックス） |

最終比較を行う実験では、開始前に `splits.holdout` に正の割合を割り当て、その分だけ他の割合を減らす。
評価問題と根拠資料の両方に `sources[].roles` で `holdout` を許可する。取り込み後に独立した出典グループが
十分あることを確認し、実験を通してデータ版を固定する。該当する評価問題が 0 件なら最終比較を停止する。

分け方：

1. **グループを作る。** 次のどれかでつながる項目は1つのグループになる（連鎖も含む）。
   - `group_by` の値が同じ（出典をまたいでも同じ項目名・同じ値ならつながる。評価項目に根拠文書の `doc_id` を
     書けば、その文書は評価側に入り学習に使われない）
   - 完全な写し：`dedup.normalize`（NFKC、カタカナ→ひらがな、空白・句読点を除く）で同じ文。日本語の写しは
     改行や全角空白が違っても写しと分かる
   - 近似重複：`rsi.eval.benchmarks.dedup.near_duplicate_groups`（表記ゆれ、改版、段落の引用、雛形の兄弟例）
   - カナリア：ある出典の `canary` を含む文は、その出典の役割に従い、`train` には入らない
2. **グループに役割を1つ与える。** 構成員の出典がみな許す役割の中から、`splits` の割合で、グループのハッシュ
   （`SPLIT_SALT`）で決める。項目を足しても他のグループの役割は変わらない。`time_cutoff` より後の日付を含む
   グループは `gate` / `sealed` / `holdout` だけ。共通の役割がないグループは、構成員のどれかが許す最も保護の強い役割
   （sealed/gate/holdout → steer → meta_dev/train_dev → train）になり、それを許さない構成員は落とす（件数を記録）。
3. **学習側を検査する。** 評価パッケージの項目の本文全体、正解と隠し項目（入れ子の文字列も含め、正規化して16文字以上）、
   カナリアを含む学習側の項目は落とす（`dropped.carries_protected_content`）。学習側のファイルにこれらは残らない。

再取り込みでは同じ領域の歴代の評価パッケージと照合する。項目キー、正規化した本文、出典グループの
いずれかが一致した項目が学習側の役割に移る場合は停止する（`--force` はこの検査を解除する）。
履歴を保つために過去の取り込みディレクトリも保存する。旧形式のデータを使っていた場合は、
改版する前に元のプロファイルと出典ファイルで取り込み直して索引を更新する。
取り込みで確定したグループ ID は、評価項目数の事前検査とペア比較の再標本化で共用する。
同じ問題・正解のミラーは `dropped.mirrored_question` に計上する。

## 5. 取り込み（`rsi domain import`）

学習側 `<data root>/domains/<id>/<data_version>/`：

| ファイル | 中身 |
|---|---|
| `train.jsonl` `steer.jsonl` `train_dev.jsonl` `meta_dev.jsonl` | 各役割の資料（`rsi.domain.data.materials` だけが読む） |
| `shared.jsonl` | ツールの説明 |
| `exclusion.idx` `exclusion.json` `near_filter.key` | `train` 以外の本文・長い正解・根拠・カナリアの鍵付きハッシュ索引。生成後の回答と最終学習入力も検査する |
| `protected.json` | 改版時に再照合する項目・本文・出典グループのハッシュ |
| `assignment.json` | 項目キーのハッシュ → 役割 |
| `manifest.json` | 出典ごとの版・利用条件・用途・ファイルの sha256、役割ごとの用途と出典、役割×技能・種類・出典の件数、落とした件数、グループの統計、評価パッケージのファイルの sha256、`gate_evidence`（gate の運用者の評価項目：技能別と全体の件数・グループ数）と `evidence_shortfalls`（技能の `min_eval_items`、重要技能のグループ数、`required.min_clusters` に届かないもの）、`data_version` |

`<data root>/domains/<id>/CURRENT` が今の版を指す。`data_version` はプロファイル、出典ファイル、役割の割り当て、
学習側と評価パッケージのファイルのハッシュ。同じデータとプロファイルなら同じ版になり、何も書き換えない。

評価パッケージ（`domain.json` と `gate.jsonl` `sealed.jsonl` `holdout.jsonl`、`protect_steer` なら `steer.jsonl`、`shared.jsonl`）の
行き先（`domain.json` はプロファイルの正規形と出力スキーマの原文を持つので、ボックスはプロファイルのファイル無しで
採点できる。原文はプロファイル hash が覆う sha256 と照合する）：

- `--to-box`：tar を標準出力へ。評価ボックスの `python -m rsi.eval.isolation import-domain` が標準入力から読み、
  各ファイルの sha256 と、学習側の `manifest.json`（ボックスからは `/data/domains/<id>/<版>/manifest.json`、
  `--manifest` で指定も可）の記録が一致する場合だけ `<eval home>/private/domains/<id>/<版>/` に置く。
  評価パッケージはパイプを通るだけで、学習側のディスクには書かれない。標準出力が端末なら拒否する。
- `--local`：`<data root>/domain_eval/<id>/<版>/`（0700）。隔離ではない。
- 指定なし：run の設定（`--config`、既定 `$RSI_CONFIG` か `configs/base.yaml`）が `eval.isolation.enabled` なら
  `--to-box` を求めて止まり、そうでなければ `--local` と同じ。

評価用データの原本（プロファイルが指すファイル）は運用者の入力そのものなので、学習側から読める場所に置いたままに
しない。実データでは、学習コンテナから見えない場所に置いて取り込むか、取り込み後に移す。

## 6. 実行設定の `domain`

```yaml
domain: ja_procedures            # configs/domains/ の id、またはプロファイルファイルのパス（この設定ファイルからの相対）
```

- 読み込み時に `check_profile` を通す。未登録の採点器・タスク型・ツールや不整合があれば `ConfigError` で、
  どのステージも始まらない（GPU を使う前に止まる）。
- 設定したときだけ、結果ハッシュ（`result_hash`）と評価ボックスの固定コピーに入る。結果ハッシュには参照名に加えて
  プロファイルの id・版・hash と取り込み済みの `data_version` が入る。設定しない run のハッシュは変わらない。
- `rsi run` / `rsi resume` は開始前に、データが取り込み済みで改変されていないことを確かめ、世代のディレクトリに
  `domain.json`（id・版・hash・data_version）を書く。再開時にデータ版が違えば、何が変わったかを示して止まる
  （`--allow-drift` で続行できるが、最初の記録は残る）。結果ハッシュも変わるので、状態機械のドリフト検査でも止まる。

## 7. 登録された実装

| 種類 | 置き場所 | 登録 |
|---|---|---|
| 採点器 | `rsi.domain.scorers.SCORERS` | `register_scorer(obj)`。`obj.id`、`obj.version`、`obj.score(verifier_spec, answer, *, attempt_id, tool_calls) -> Verdict`。任意の `check_profile(profile)` でプロファイルに要るもの（JSON 出力など）を検査できる |
| タスク型 | `rsi.curriculum.registry.FAMILIES` | 既存のタスク型と同じ `register`。領域用のタスク型は提案時に `profile` と `manifest` を受け取る |
| ツール | `rsi.domain.tools.TOOLS` | `register_tool(ToolImpl(name, spec, run))` |

同梱の実装：採点器 `doc_grounded`・`struct_schema`、タスク型 `doc_qa`・`struct_transform`、記録ストアのツール群
（`lookup_code` `validate_record` `put_record` `commit` など）。自分の実装は Python モジュールで登録し、環境変数
`RSI_DOMAIN_PLUGINS`（`:` か `,` 区切りのモジュール名か `.py` のパス）で読み込ませる。プロファイルの検査はその後で
行われる。

## 8. 秘匿ベンチマークを評価ボックスへ（`import-private`）

`scripts/add_benchmark.py --private` で保存したベンチマークは所有者しか読めず、評価ボックス（別 uid）からは
読めない。所有者がホストで一度、保存済みの3ファイルをボックスへパイプで渡す。

```bash
tar -C "$RSI_DATA_ROOT/bench/user/my_math" -cf - items.jsonl spec.json manifest.json \
  | docker compose --env-file .env -f docker/compose.yaml --profile evalbox run --rm -T evalbox \
      python -m rsi.eval.isolation import-private --name my_math
```

ボックスは `manifest.json` の sha256 と照合してから `<eval home>/private/bench/user/my_math/` に置く。ボックスに
ベンチマークの写しがまだ無ければ、先にベンチマークのルートの読める部分（同梱ベンチマーク、`--private` でない
ベンチマーク）を写す（`import-bench` と同じ。以後ボックスは自分の写しを読む）。隔離した run の gate 評価と sealed
評価はこの写しを使う。取り込まずに読めないベンチマークを評価しようとすると、EVAL はこのコマンドを示して止まる。

## 9. 世代の中での使われ方

run の設定に `domain` があるときだけ働く。無い run は以前と同じ。

| 段階 | すること | 実装 |
|---|---|---|
| データの場所 | run 自身のデータルートに取り込みがあればそれ、無ければ共有のデータルート（`$RSI_DATA_ROOT`、コンテナでは `/data`）。`pipeline/<run>` の run、META の試行、実験の各群が同じ取り込みを読む。run 固有の取り込みは META のサブ run へシンボリックリンクされる | `RunConfig.domain_root`、`meta.link_domain_data` |
| ANALYZE（世代の最初） | 取り込みの `evidence_shortfalls`（gate の評価項目が技能の `min_eval_items`、重要技能のグループ数、`required.min_clusters` に届かない）があれば、何も使う前に止まる。`benchmark_eval.gate.insufficient: continue` なら記録して続ける（小規模試験。判定は insufficient_evidence）。前世代の技能別の提案・採択・学生の正解率・選ばれた例から、未習得・希少・新規の技能に提案回数の最低枠を割り当てる（`curriculum.params.skill_quota_fraction`、既定 0.6） | `analyze.check_evidence` `domain_skill_table` `skill_quotas` |
| PROPOSE | タスク型はプロファイルの `families`。領域のタスク型に、プロファイル、取り込み、`train` 役割の資料、技能の最低枠を渡す。技能別の生成数・重複率・検証可能率・採択数と、判定が曖昧で除外した件数を記録する。提案者に見せる参照（AZR のバッファ）も学習データと同じ検査を通す | `propose.Propose`、`domain_common.skill_stats` `shown_buffer` |
| STUDENT / TEACH | 手順を固定したタスクは、ツール呼び出しの上限を手順の `min_calls` 以上にする | `runtime.tool_cap_for` |
| SELECT | 全ての学習例を、ベンチマークに加えて領域の除外索引（`train` 以外の全項目とカナリアの鍵付きハッシュ）と照合する（黙って落とす）。同じ資料からの例は `max_per_material`（8）まで、各技能は `min_train_items`（`skill_floors`）だけの枠を持つ。`retain_mix` で過去に検証済みの例を混ぜる。技能別の候補数・採択数を記録する | `select.repetition_cap` `with_floors` `retention_mix`、`Runtime.domain_exclusion` |
| TRAIN | 学習器の入力も同じ除外索引と照合する。ラウンドの選択と停止は領域の `train_dev`（その役割の運用者の評価項目と、その役割の資料から提案者が書いて検証した課題。`train.params.domain_dev_calls`、32）で測り、技能別の正解率を残す。損失 `dapt_then_sft` は `train` 役割の文書（と表）で継続事前学習してから SFT（別群。採用は実測で効いた場合だけ） | `pipeline.domain_dev`、`train._domain_probe`、`rsi.train.dapt` |
| META | 戦略は領域の `meta_dev`（`meta.domain_dev_calls`、48）で比べる | `meta.evaluate_domain_dev` |
| EVAL / PROMOTE | 評価パッケージの gate 項目を、プロファイルのタスク型の課題に変えて（`DomainFamily.eval_task`）、ベンチマーク `domain-<id>`（`use: main`）として採点する。手順の項目はツールを使う1エピソード。採点器のフラグ（誤った出典・版、根拠の欠落、禁止ツール、最終状態の誤りなど）を項目ごとに残し、率を報告に並べる。重要技能ごとの `min_eval_items` と `required.min_clusters` が必須 suite になり、足りなければ insufficient_evidence。隔離した run ではボックスが自分の写し（要求が指すデータ版）を使う | `rsi.domain.bench`、`evaluate.box_domain_benchmark` |
| 共通評価・Level 2 | 実験の最終比較では領域の固定 holdout が表の target 列になる。Level 2 は汎用と領域で結論を分けて表示する。領域の通信失敗があると未完了になり、再実行で失敗した項目・seed のみ再試行する。データ版・採点器・問題の組み合わせが変わったときはキャッシュを作り直す | `compare.domain_holdout`、`l2._box_domain` |
| 配信・再現 | TRAIN が入れた全アダプタの横に `binding.json`（領域の id・版・hash・データ版、ベースモデル、ツール仕様の hash、標準推論、配信イメージ、chat template）。配信（`ensure_served`）、運用者向けの `rsi.pipeline.meta adapter --ckpt`、ボックスの受け入れが、別領域・別版・別ベースのアダプタを拒む。BUILD は候補の代表課題への応答を記録し、`python -m rsi.serve.reproduce --config C --ckpt current` がアダプタをファイルから読み直して（任意でプレフィックスキャッシュも消して）同じ課題・seed（参照は1課題3 seed）に答え直し、判定を参照と比べる。全レプリカで再ロードを確認後、正解率の差を出典グループごとに集計する。全応答が揃い独立グループが 30 以上なら、事前に定めた許容差 10 ポイントに対して、片側信頼下限が −10 ポイントを上回ると reproduced、上限が下回ると degraded。その他は inconclusive とする（`--alpha` の既定 0.05）。前世代への戻しは `rsi rollback` | `rsi.serve.binding`、`rsi.serve.reproduce` |

ホストからの短縮コマンド：`scripts/eval_isolation.sh import-domain <id>`（学習側の取り込みと、評価パッケージの
ボックスへのパイプ）、`scripts/eval_isolation.sh import-private <name>`。

公開の `steer` は ANALYZE がその世代の学生で測る。`protect_steer: true` の評価問題には
`eval.isolation.enabled: true` が必要。評価ボックスでは前世代の EVAL で候補と親を測り、
チェックポイントとデータ版が一致した技能別の件数と正解率だけを次の ANALYZE に渡す。
最初の世代は初期配分で始める。技能別の `steer_p_s` が `pass_rate_low` 未満なら、
次の出題でその技能の最低枠を増やす。`steer` は昇格判定の母数に含めない。

`retain[]` の各 suite について、候補と親の同じ問題・seed の結果がそろい、
独立グループが 2 以上必要。欠測時は `insufficient_evidence` とする。正解率の差の
片側信頼下限が `-margin_pp` ポイントを下回る場合は昇格を棄却する。
手続き生成の標準 suite は通常の gate の結果を使う。追加の revision と tool_use は
対応する複数ターンの評価を行い、最大リクエスト数を先に確保する。

実験 `E11`（`configs/experiments/E11.yaml`）は、適応カリキュラム（対照）・固定混合・保持例あり・DAPT→SFT を同じ予算で
比べる。全群で `retention_bank: arithmetic_v1` を指定し、保持例ありの群だけが検算済みの固定算術問題を
混合後の件数の 20% 以上（端数切り上げ）使用する。新規 20 件なら保持例は 5 件。
絞り込み後の件数不足や、長さ超過による学習例の脱落があれば、その試行を停止する。
