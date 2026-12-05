# 対象領域（ドメイン）を定義して取り込む

特化させたい領域を **領域プロファイル**（`configs/domains/<id>.yaml`）で指定する。同じ CLI とコア実装のまま、
プロファイルごとに出題の資料・技能・出力契約・採点器・分割が変わる。

守られること：

- **採点と昇格の規則はコードにある。** プロファイルは登録済みの採点器・タスク型・ツールを名前で参照するだけで、
  中身を定義・変更できない。モデルも変えられない。
- **評価用の本文・正解・ツール履歴・カナリアは学習側に置かれない。** gate / sealed の項目は評価パッケージに
  まとめて評価ボックスへ渡し、学習側には学習に使ってよい役割の資料と、ハッシュだけの除外索引が残る。
- **相関のある項目は分割を跨がない。** 文書の改版・表記ゆれ・日本語の完全な写し・同一案件・同じ雛形から合成した
  兄弟例は、同じ分割に入る。
- **データを差し替えたら分かる。** 取り込みごとにデータ版（`data_version`）が決まり、世代の再開時に照合される。

> 現状：プロファイルの検査（`rsi domain check`）、データの取り込み（`rsi domain import`）、評価ボックスへの管理者
> 取り込み、実行設定の `domain` キー（開始前の検査とデータ版の固定）までを実装した。ANALYZE / PROPOSE / SELECT /
> TRAIN / EVAL がプロファイルを使う配線はまだ無い（「8. 後続の統合」）。実モデル・実データでは試していない。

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
| `splits` | `train / steer / train_dev / meta_dev / gate / sealed` の割合（合計 1）と任意の `time_cutoff`（ISO 日付） |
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
    roles: [train, steer, train_dev, meta_dev, gate, sealed]   # この出典を使ってよい役割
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
| `sealed` | 節目の報告だけ | 評価パッケージ（評価ボックス） |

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
   グループは `gate` / `sealed` だけ。共通の役割がないグループは、構成員のどれかが許す最も保護の強い役割
   （sealed/gate → steer → meta_dev/train_dev → train）になり、それを許さない構成員は落とす（件数を記録）。
3. **学習側を検査する。** 評価パッケージの項目の本文全体、正解と隠し項目（それぞれ全体、正規化して16文字以上）、
   カナリアを含む学習側の項目は落とす（`dropped.carries_protected_content`）。学習側のファイルにこれらは残らない。

再取り込みで、前の版の評価パッケージにあった項目が学習側の役割に移る場合は止まる（`--force` で明示的に受け入れる）。
評価に使った項目が学習資料になってはいけないため。

## 5. 取り込み（`rsi domain import`）

学習側 `<data root>/domains/<id>/<data_version>/`：

| ファイル | 中身 |
|---|---|
| `train.jsonl` `steer.jsonl` `train_dev.jsonl` `meta_dev.jsonl` | 各役割の資料（`rsi.domain.data.materials` だけが読む） |
| `shared.jsonl` | ツールの説明 |
| `exclusion.idx` `exclusion.json` `near_filter.key` | `train` 以外の全項目の鍵付きハッシュ索引とカナリア（本文なし）。自己生成の課題を落とすため |
| `assignment.json` | 項目キーのハッシュ → 役割 |
| `manifest.json` | 出典ごとの版・利用条件・用途・ファイルの sha256、役割ごとの用途と出典、役割×技能・種類・出典の件数、落とした件数、グループの統計、評価パッケージのファイルの sha256、`evidence_shortfalls`（gate の件数が `min_eval_items` に届かない技能）、`data_version` |

`<data root>/domains/<id>/CURRENT` が今の版を指す。`data_version` はプロファイル、出典ファイル、役割の割り当て、
学習側と評価パッケージのファイルのハッシュ。同じデータとプロファイルなら同じ版になり、何も書き換えない。

評価パッケージ（`domain.json` と `gate.jsonl` `sealed.jsonl`、`protect_steer` なら `steer.jsonl`、`shared.jsonl`）の
行き先：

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

## 9. 後続の統合（まだ配線していないもの）

| 段階 | 使うもの |
|---|---|
| PROPOSE | 領域のタスク型に `profile` と `manifest`（`rsi.domain.data.load_manifest`）を渡す。資料は `materials(profile, manifest, "train")` だけ |
| ANALYZE | `materials(..., "steer")` で技能別の能力分析（`protect_steer` なら評価ボックスで） |
| SELECT | `rsi.domain.data.exclusion_index(manifest)` を学習データのフィルタに加える（`is_near` / `blocks` は `TrainingIndex` と同じ形。落としたことは黙っておく） |
| TRAIN / META | ラウンド選びに `train_dev`、戦略選びに `meta_dev` の資料 |
| EVAL（ボックス） | `isolation.domain_package_dir(store, id, 版)` と `data.package_items(dir, "gate")`。世代に固定した `data_version` と一致を確かめる。`evidence_shortfalls` は判定保留の根拠 |
| 世代・チェックポイント・配信 | 世代の `domain.json`（`data.pin_generation`）を状態機械の manifest に入れ、チェックポイントと配信 manifest にプロファイル hash とデータ版を結び付ける（指示の手順 6） |
| `scripts/eval_isolation.sh` | `import-domain` / `import-private` の短縮コマンド |
