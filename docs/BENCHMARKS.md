# 自分のベンチマークを追加する

同梱の公開ベンチマーク（LiveCodeBench・AIME など）は使わなくてよい。取得する必要もない。
自分で用意したベンチマークを、パッケージのコードを変更せずに追加し、精度向上の目標と昇格判定に使える。

守られること：**ベンチマークの問題は学習データにならない。** 既定では、モデルに届くのは「どの分野が弱いか」という集計だけである（仕組みは「3. 役割」を参照）。

> 現状（コミット `9030c1c`）：追加・検証・保存（`scripts/add_benchmark.py`）と、世代ループへの組み込みは実装済み。設定キー `benchmarks` に書いたベンチマークは、ANALYZE（steer 役割で能力分析と出題ヒント）、PROPOSE（ヒントと、許可した場合だけ書式の見本）、EVAL / PROMOTE（gate 役割を `use` に従って判定に使う）、sealed 評価（sealed 役割）で使われる（「5. 設定キー」）。設定に書かなくても、保存済みのベンチマークに近い自作問題は SELECT が学習データから落とす。
> **どれも代役のモデルとサーバーを使うテストでしか動かしていない。実モデルでも実データでもまだ試していない**（[STATUS.md](STATUS.md)）。

## 1. 最短手順

1. データを JSON Lines（1行1問）で用意し、spec ファイル（YAML）を書く。
2. 検証する（何も書き込まない。モデルも呼ばない）。

   ```bash
   docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm dev \
     python scripts/add_benchmark.py path/to/my_bench.yaml --check-only
   ```

   壊れた行はすべて行番号つきで表示される。あわせて、役割ごとの問題数、分野ごとの内訳、gate 役割で検出できる差の目安、steer 役割の問題の抜粋（正解は表示しない）が出る。各問題の「データに書かれた正解」を採点器に通す自己検査も行う。

3. `--check-only` を外して保存する。`/data/bench/user/<name>/` に `items.jsonl`・`spec.json`・`manifest.json`（sha256、件数、役割の割合）が書かれ、以後は名前で読み込める。
4. run の設定の `benchmarks` に名前と `use` を書いて世代を回す（「5. 設定キー」）。最初は `use: report` か `veto` で始め、`main` は gate 役割の問題が十分あるときだけにする（「4.」）。

spec ファイルの例：

```yaml
name: my_math              # a-z 0-9 _ - のみ、64文字まで。同梱ベンチマークと同じ名前は不可
format: exact              # exact | multiple_choice | code_tests | sympy
data: items.jsonl          # spec ファイルからの相対パス
use: main                  # main | veto | report（既定 veto）
roles: {steer: 0.3, gate: 0.5, sealed: 0.2}   # 既定値。合計 1
allow_style_references: false                 # 既定 false
options: {}                # 形式ごとの設定（下記）
```

そのほかのキー：`stratum`（veto で1つの層にまとめるベンチマークに同じ名前をつける）、`index_by_cluster`、`canary`（12文字以上の目印文字列。これを含む文章は学習データから除外される）、`description`、`licence`。知らないキーはエラーになる。

## 2. 4つの形式

どの形式も `id` が必須。任意の共通フィールドは次のとおり。

| フィールド | 意味 |
|---|---|
| `cluster` | 相関のある問題のまとまり（同じコンテスト、同じ題材など）。ブートストラップと役割分割の単位。省略時は `id` |
| `category`（別名 `domain`） | 分野。能力分析はこの単位で弱点を集計する。64文字までの短いラベル |
| `difficulty` | 0以上の整数、または `easy` / `medium` / `hard` |
| `release_date` | 公開日（`YYYY-MM-DD`）。`roles.after` を使う場合は全問に必要 |

上記と各形式のフィールド以外があるとエラーになる（`options: {extra_fields: ignore}` で無視できる）。
どの形式でも `options.instruction` で、問題文の後ろに付ける回答形式の指示文を差し替えられる（`""` で付けない）。

### exact：整数・数値・短い文字列の完全一致

```json
{"id": "q1", "prompt": "17 と 25 の和は？", "answer": 42, "category": "arithmetic"}
```

- `answer` は整数・数値・文字列、またはその配列（どれかに一致すれば正解）。
- 回答は、最後の `\boxed{...}`、なければ最終行（`Answer: 42` の形）から取り出す。
- `options`：`answer_type`（`auto` | `integer` | `number` | `string`、既定 `auto` は JSON の型で決める）、`tolerance`（数値の絶対許容誤差、既定 1e-6）、`rel_tolerance`（相対、既定 0）、`case_sensitive`（既定 false）、`answer_regex`（回答を取り出す正規表現。最後の一致の第1グループを使う）。
- 文字列は、記号装飾・`Answer:`・空白・大文字小文字をそろえてから比べる。数値は小数・`1e3`・分数 `p/q` を読む。

### multiple_choice：選択式

```json
{"id": "m1", "question": "光の三原色に含まれないものは？", "choices": ["赤", "緑", "黄", "青"], "answer": 2}
```

- `choices` は 2〜26 個。`answer` は 0 始まりの番号、文字（`"C"`）、または選択肢の文面そのもの。
- 選択肢の並びは問題ごとに決定的にシャッフルされる（`options.shuffle_seed`、既定 0。同じ seed なら行の順序や他の問題に関係なく同じ並び）。`options.shuffle: false` で並べ替えない。
- モデルには最終行を `Answer: C` の形で書かせる（大文字1文字）。

### code_tests：コードをテストで採点

```json
{"id": "c1", "prompt": "整数のリストの最大値を返せ。", "entry_point": "solve",
 "tests": [{"input": [[3, 1, 2]], "output": 3}, {"input": [[-5]], "output": -5}]}
{"id": "c2", "prompt": "整数 n を読み、n の2乗を出力せよ。", "tests": [["4\n", "16\n"]]}
```

- `entry_point` あり：関数問題。`input` は位置引数の配列、`output` は期待する戻り値（JSON の値）。
- `entry_point` なし：標準入出力の問題。`input` と `output` は文字列。
- `tests` は `{"input", "output"}` でも `[input, output]` でもよい。全テストに通れば正解。
- 任意：`solution`（参照解。プロンプトには出ず、`add_benchmark.py` の自己検査でテストの正しさを確かめるためだけに使う）、`time_limit_s`（問題ごとの制限）。
- `options`：`time_limit_s`（1テストあたり、既定 6 秒）、`float_tolerance`（既定 1e-6）、`memory_mb`（既定 4096）。
- モデルが書いたコードは bubblewrap サンドボックスの中でだけ実行される。サンドボックスに入るのはテストの入力だけで、期待値との比較は外側で行う（出力を偽装しても通らない）。使えるのは Python 標準ライブラリのみ。
- 戻り値の比較は Python の `==`。ただしタプルはリストと同じ扱い、浮動小数は許容誤差つき。集合など JSON で書けない値は、リストで返すよう問題文で指定すること。

### sympy：数式として等しいか

```json
{"id": "e1", "prompt": "(x+1)^2 を展開せよ。", "answer": "x**2 + 2*x + 1"}
```

- `answer`（または `expected`）は式。モデルの回答（最後の `\boxed{...}`、なければ最終行）と、`rsi.verify.sympy_check` で「差が 0 になるか」を判定する（`(x+1)^2` と書いても正解、`1/2` と `0.5` も一致）。
- 書けるもの：数、変数名、`+ - * / **`（`^` も可）、`sqrt` `exp` `log` `sin` `cos` などの関数、`\frac{}{}` `\sqrt{}` などの一部の LaTeX。読めない期待値は検証時にエラーになる。
- `options`：`timeout_s`（既定 10 秒。時間切れは不正解）、`answer_regex`。

### 形式に合わない場合：Python プラグイン

独自の読み込みと採点を書く。モジュールを読み込んだときに `register` を呼ぶこと。

```python
# my_plugin.py
from rsi.eval.benchmarks import BenchItem, Benchmark, Score, register

def load(root=None):
    return [BenchItem(item_id="my_bench/1", benchmark="my_bench", cluster="1",
                      prompt="...", source_text="...（指示文を除いた問題文）", payload="正解",
                      meta={"category": "logic"})]

def score(item, attempt_text):
    text = attempt_text if isinstance(attempt_text, str) else attempt_text[0]
    return Score(text.strip() == item.payload)

register(Benchmark("my_bench", "user/my_bench", load, score),
         use="veto", roles={"steer": 0.3, "gate": 0.5, "sealed": 0.2})
```

設定の `benchmark_plugins`、または環境変数 `RSI_BENCHMARK_PLUGINS`（`:` か `,` 区切り。`.py` のパス、モジュール名、spec ファイル、保存済みベンチマークの名前を書ける）で読み込む。環境変数は `rsi.eval.benchmarks` を import した時点で読まれる。
正解やテストは `payload` にだけ入れる（`meta` や `prompt` に入れない）。プラグインは評価プロセスの権限でそのまま実行されるので、自分で書いたものだけを指定すること。

## 3. 役割：steer / gate / sealed

追加したベンチマークの問題は、`cluster` のハッシュで3つの役割に分かれる。

| 役割 | 使ってよいこと | 使ってはいけないこと |
|---|---|---|
| `steer` | 能力分析（分野別の正解率・失敗の種類）、出題方針へのヒント | 昇格判定 |
| `gate` | 昇格判定（`use` に従い、主証拠または拒否権） | 出題方針・学習への反映 |
| `sealed` | 節目の報告のみ | 自動的な判断のすべて |

- 役割は「ベンチマーク名・cluster・割合」だけで決まる。**問題を追加しても既存の問題の役割は変わらない。** 同じ cluster の問題は必ず同じ役割になる。
- 割合を変えると問題が役割間を移動する（sealed だった問題が steer になりうる）。そのため保存後は割合を固定し、違う割合を指定するとエラーにする。変えたいときは別の名前で保存し直す。
- 公開日のあるベンチマークは `roles: {after: 2026-06-30, after_role: sealed}` と書くと、その日より後に公開された問題をすべて sealed（または `gate`）に回せる。モデルの学習データより新しい問題を steer で消費しないためである。
- `--update` で問題を足したり減らしたりできる。残る問題の役割が変わる更新（cluster や公開日の変更）は拒否される。

### なぜ問題が学習データにならないのか

ベンチマークが学習ループに触れる経路は次の4つだけで、関数が役割を確認する（違う役割の問題を渡すと `RoleViolation`）。

1. **能力プロファイル**（`target.capability_profile`、steer のみ。ANALYZE が使う）。現チェックポイントに steer 問題の標本を解かせ、分野・難易度・回答形式ごとの正解率、トークン数、失敗の種類を集計する。出題役のモデルに渡すヒントは「geometry が弱い（0.23）」のようなラベルと数字だけで、問題文・正解・ID は含まない。5問未満の分野名は出さない。
2. **書式の見本**（`target.style_references`、steer のみ、既定で無効。PROPOSE が使う）。`allow_style_references: true` にしたベンチマークに限り、steer の問題文を数問だけ形式の見本として出題役に見せる。見本は学習用に残す提案プロンプトからは切り取られる。ライセンスと目的がそれを許す場合だけ有効にすること。既定のままなら、ベンチマークの中身がモデルに見せられることはない。
3. **昇格判定**（`target.promotion_inputs`、gate のみ。EVAL / PROMOTE が使う）。評価結果が判定に使われるだけで、学習側には戻らない。
4. **学習データのフィルタ**（`target.training_filter`、全役割。SELECT が使う）。モデルが自分で作った問題のうち、登録・保存済みのベンチマークのどれかの問題（steer・gate・sealed すべて）に近いものを学習データから落とす。どれを落としたかは返さず、記録もしない（落とされたと分かると、どの自作問題がベンチマークに近いかをモデルが知る手がかりになるため）。返すのは残った問題と件数だけである。設定に書いていない保存済みベンチマークも索引で対象になる。

フィルタ用の索引（`/data/bench/user_index/<name>.idx`）は n-gram のハッシュだけを持ち、問題文を含まない。`--private` で保存するとデータ本体は所有者以外読めなくなる（0700）が、索引は学習側から読める。ただし `--private` のデータは評価ボックス（別 uid）から読めないので、評価の隔離を有効にした run の gate 評価と sealed 評価には使えない（「6. 補足」）。

sealed 役割は判定に使わず、節目の報告だけに使う。設定した自分のベンチマークの sealed 役割は、系譜ループの sealed 評価（`lineage.sealed_generations`）に入り、評価ボックスの使用回数（1系譜4回まで）で数えられる。手で取り出す場合は `target.sealed_items(name, milestone="G3")` を使い、その使用も `/data/bench/sealed_uses.jsonl` に記録されて同じ上限に数えられる。

## 4. `use`：main / veto / report の選び方

gate 役割の結果を昇格判定でどう使うかを、ベンチマークごとに選ぶ。

| `use` | 意味 | 向いている場合 |
|---|---|---|
| `main` | 昇格の主証拠。候補と親を同じ問題・同じ seed で比べ、cluster 単位の階層ブートストラップの下限で判定する | gate の問題数が多い（目安 2,000 問以上） |
| `veto` | 拒否権。最良祖先より有意に悪いときだけ昇格を止める。昇格の根拠にはしない | 問題数が少ない、または「悪化していないこと」だけ確かめたい |
| `report` | 判定に使わず、集計だけ報告する | 傾向を見たいだけの場合 |

問題数の目安（候補と親の正誤が食い違う問題の割合を15%、問題どうしは独立と仮定した近似）：

| gate の問題数 | 差の標準誤差 | 検出できる最小の改善（検出力80%） |
|---|---|---|
| 100 | 3.9pp | 12.5pp |
| 500 | 1.7pp | 5.6pp |
| 2,000 | 0.9pp | 2.8pp |

昇格規則には「各領域で下限 > −2pp」という非劣性の条件がある。`main` にしたベンチマークは1つの領域（`target:<名前>`）として扱われるので、gate が約2,100問より少ないと、実力が同じ候補でもこの条件をほぼ通過できない（上の近似で、下限の典型値が −2pp を上回るのは約2,150問から）。少ないベンチマークを `main` にすると昇格が起きなくなるので、その場合は `veto` にする。`add_benchmark.py` は自分のデータでの数値を表示し、この状況では警告を出す。

`main` のときの判定（指定された対象への特化。`rsi.eval.promote` の冒頭に規則）：

- `use: main` のベンチマーク（とドメイン：docs/DOMAINS.md の `domain-<id>`）は「指定された対象」になり、昇格の主条件と効率枝は**対象だけ**で判定する。手続き生成の gate（汎用能力）は主条件に入らず、保持の監視（候補−親の下限 > −1pp、最良祖先に対しても）になる。汎用だけが改善した候補は昇格しない。
- 必須 suite：`benchmark_eval.gate.required`（またはドメインのプロファイル）が、対象のベンチマークごとに最低件数・最低クラスタ数と必須技能（技能ごとの最低件数・クラスタ数）を事前に決める。名前の無い `main` ベンチマークはそれぞれ自分だけの suite（最低は昇格設定の下限：2件・2クラスタ）。必須技能ごとに「下限 > −5pp」のガードが付く。
- 最低件数に届かない（データが足りない、または予算で届かない）ときは、評価をせずに `insufficient_evidence`（棄却と同じく親のまま）。予算はまず各 suite・技能の最低件数に割り当て、残りで他を間引く。
- 効率枝：対象の正解率が非劣性（下限 > −1pp）で、候補と親が共に解いた（問題, seed）での生成トークンが10%以上減った（下限で）ときだけ。
- `benchmark_eval.gate.base_reference`（既定 true）：ベースモデル M0 も対象の問題を解き、Level 1（ベース超え）として報告する（判定には使わない）。最低件数しか予算に入らないときは外す。
- 対象の各問題の採点器のフラグ（根拠・ツールの正しさなど）は結果に残り、報告に率として並ぶ。結果はデータと採点コードのダイジェストに結び付けて保存し、ダイジェストが変われば採点し直す。
- gate の評価は `benchmark_eval.gate.max_requests`（既定 20,000。全ベンチマーク・候補・親・最良祖先・M0 の合計）で間引かれる。間引きは毎世代同じ部分集合で、EVAL の報告（`available_requests`）で確認できる。

## 5. 設定キー

run の設定（`configs/base.yaml` の写しを自分用に作って `--config` で渡す、または `--set`）に書く。`benchmarks` が空なら、下の処理はどれも行われない（SELECT のフィルタを除く）。

```yaml
benchmarks:
  - name: my_math                 # add_benchmark.py で保存済みの名前
    use: main
  - name: my_code
    spec: ../bench/my_code.yaml   # 保存せず、spec ファイルから直接読む場合（この設定ファイルからの相対パス）
    use: veto
    roles: {steer: 0.3, gate: 0.5, sealed: 0.2}
    allow_style_references: false
  - name: livecodebench           # 同梱ベンチマークは use だけ指定できる（既定 veto）
    use: report
benchmark_plugins:                # register を呼ぶ Python モジュール（または spec ファイル）
  - ../bench/my_plugin.py
benchmark_eval:                   # 既定値。benchmarks が空なら読まれない
  steer: {items: 200, seeds_per_item: 1, max_requests: 2000}
  gate: {seeds_per_item: null, max_requests: 20000, main_by: benchmark}
  style_references: 3
```

コマンドラインで足すなら：

```bash
# 学習 GPU などは .env の GPU 配置（scripts/runs/layout.sh）から取られる
eval "$(scripts/runs/layout.sh env)"
scripts/run_lineage.sh --run main --gens 6 \
  --set 'benchmarks=[{name: my_math, use: main}, {name: my_code, use: veto}]'
```

各ステージがすること：

| ステージ | 使う役割 | すること | 関係するキー |
|---|---|---|---|
| ANALYZE | steer | 現チェックポイントに、各ベンチマークの steer 問題の標本（毎世代引き直す安定な標本）を標準推論で解かせ、能力プロファイルと出題ヒントに加える。ヒントはすべての型の出題役に渡る。要求はモデルの記録に入らず、次の ANALYZE で生徒の成績として数えられることもない。同梱ベンチマークには steer 役割が無いので飛ばす | `benchmark_eval.steer.items`（ベンチマークごとの問題数。0 で無効）、`.seeds_per_item`、`.max_requests`（1世代の合計。超えると全部を同じ割合で間引く） |
| PROPOSE | steer | ヒントを受け取る。`allow_style_references: true` のベンチマークだけ、steer 問題を数問、書式の見本として提案プロンプトに入れる（学習用に残すプロンプトからは切り取る） | `benchmark_eval.style_references` |
| SELECT | 全役割 | 近い自作問題を黙って落とす。`benchmarks` に書いていない保存済みベンチマークと、取得済みの公開ベンチマークも対象 | なし（常に有効） |
| EVAL / PROMOTE | gate | 候補・親・最良祖先が同じ問題・同じ seed で解く。`use: main` は領域 `target:<名前>` として手続き生成の gate の結果に足され、主条件と領域別ガードに入る。`use: veto` は最良祖先に対する差の上限が 0 未満なら昇格を止める（同梱の公開拒否権と両方あれば厳しい方）。`use: report` は報告だけ | `benchmark_eval.gate.seeds_per_item`（null で `gate.seeds_per_item`）、`.max_requests`（全ベンチマーク・全モデルの合計。超えると毎世代同じ部分集合に間引く）、`.main_by`（`benchmark` / `category`） |
| sealed 評価 | sealed | 系譜ループの節目（`lineage.sealed_generations`）に、手続き生成の sealed 分割と一緒に評価する。判定には使わない。1系譜4回まで | `lineage.sealed_generations` |

- `name` は必須。`use`・`roles`・`allow_style_references` は spec の値を上書きする。保存済みベンチマークの `roles` は保存時と同じ値しか受け付けない。同梱ベンチマークには `use` しか指定できない。
- 相対パスは設定ファイルのあるディレクトリから解決し、`run_generation.sh` が作る派生設定では絶対パスに直される。ファイルはコンテナから見える場所（リポジトリ内か `/data` 以下）に置く。
- 世代ループでは `benchmark_plugins` を使う。環境変数 `RSI_BENCHMARK_PLUGINS` は `run_generation.sh` がコンテナに渡さない。
- これらのキーは、既定から変えると世代の「結果に影響する設定」に入る。世代の途中で変えるとドリフトとして止まるので、変えるのは世代の区切りで。
- 設定した自分のベンチマークのデータが無い、またはサンドボックスが要るのに使えないと、EVAL は失敗して止まる。同梱ベンチマークはデータを取得していなければ名前を報告して飛ばす。取得しなくてよい。
- 評価の隔離（`eval.isolation.enabled`）を有効にした run では、gate と sealed の評価は評価ボックスの中で行われ、問題・出力・項目別結果は保護領域に残る。ANALYZE の steer 評価は隔離されず、その項目別結果は run の作業ディレクトリに残る（steer 役割は分析に使ってよい役割なので）。

## 6. 補足

- 検証・保存はモデルを呼ばない。`code_tests` の自己検査だけはサンドボックスが必要なので dev コンテナで実行する。
- 保存後にデータファイルを書き換えると、読み込み時に sha256 の不一致でエラーになる。変更は `add_benchmark.py --update` で行う。
- 追加したベンチマークを世代ループの外で単体評価する例（dev コンテナで。gate 役割のみ。sealed には `--allow-sealed` が必要で、その使用は sealed の回数に数えられる）：

  ```bash
  RSI_BENCHMARK_PLUGINS=my_math python scripts/run_public_bench.py --base http://127.0.0.1:8000/v1 \
    --benchmarks my_math --half gate --out /data/runs/public/my_math_base
  ```

- `--private` で保存したデータは保存したユーザーにしか読めない。評価ボックスは別の uid（既定 64020）で動くので、所有者がホストで一度ボックスへ写す：`scripts/eval_isolation.sh import-private <name>`（docs/DOMAINS.md「8.」）。以後、隔離した run の gate 評価と sealed 評価はボックスの写しを読む。写さずに評価しようとすると EVAL はこのコマンドを示して止まる。別の uid で保存したものは ANALYZE の steer 評価には使えない。
- 保存したベンチマークのカナリアは、学習側が読む索引のメタデータに鍵付きハッシュ（`canary_hashes`）としてだけ残る（文字列そのものは書かない）。
- `sympy` 形式の採点は、記号比較が必要な回答1件につき子プロセスを1つ起動する（上限 `timeout_s`）。問題数が多いと採点に時間がかかる。
