# 自分のベンチマークを追加する

同梱の公開ベンチマーク（LiveCodeBench・AIME など）は使わなくてよい。取得する必要もない。
自分で用意したベンチマークを、パッケージのコードを変更せずに追加し、精度向上の目標と昇格判定に使える。

守られること：**ベンチマークの問題は学習データにならない。** モデルに届くのは「どの分野が弱いか」という集計だけである（仕組みは「3. 役割」を参照）。

> 現状：追加・検証・保存（`scripts/add_benchmark.py`）と、評価用ライブラリ（`rsi/eval/benchmarks/{plugins,formats,roles,target}.py`）は実装済み。
> 追加したベンチマークの gate 役割は、既存の `scripts/run_public_bench.py --benchmarks <名前>` で評価できる（環境変数 `RSI_BENCHMARK_PLUGINS=<名前>` を付ける。6. の例を参照）。
> 世代ループ（ANALYZE / PROPOSE / EVAL）からの自動呼び出しは次の統合作業で配線する。「5. 設定キー」はそのとき読むキーの案である。

## 1. 最短手順

1. データを JSON Lines（1行1問）で用意し、spec ファイル（YAML）を書く。
2. 検証する（何も書き込まない。モデルも呼ばない）。

   ```bash
   docker compose --env-file .env -f docker/compose.yaml --profile dev run --rm dev \
     python scripts/add_benchmark.py path/to/my_bench.yaml --check-only
   ```

   壊れた行はすべて行番号つきで表示される。あわせて、役割ごとの問題数、分野ごとの内訳、gate 役割で検出できる差の目安、steer 役割の問題の抜粋（正解は表示しない）が出る。各問題の「データに書かれた正解」を採点器に通す自己検査も行う。

3. `--check-only` を外して保存する。`/data/bench/user/<name>/` に `items.jsonl`・`spec.json`・`manifest.json`（sha256、件数、役割の割合）が書かれ、以後は名前で読み込める。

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

1. **能力プロファイル**（`target.capability_profile`、steer のみ）。分野・難易度・回答形式ごとの正解率、トークン数、失敗の種類を集計する。出題役のモデルに渡すヒントは「geometry が弱い（0.23）」のようなラベルと数字だけで、問題文・正解・ID は含まない。5問未満の分野名は出さない。
2. **書式の見本**（`target.style_references`、steer のみ、既定で無効）。`allow_style_references: true` にしたベンチマークに限り、steer の問題文を数問だけ形式の見本として出題役に見せる。ライセンスと目的がそれを許す場合だけ有効にすること。既定のままなら、ベンチマークの中身がモデルに見せられることはない。
3. **昇格判定**（`target.promotion_inputs`、gate のみ）。評価結果が判定に使われるだけで、学習側には戻らない。
4. **学習データのフィルタ**（`target.training_filter`、全役割）。モデルが自分で作った問題のうち、登録済みベンチマークのどれかの問題（steer・gate・sealed すべて）に近いものを学習データから落とす。どれを落としたかは返さず、記録もしない（落とされたと分かると、どの自作問題がベンチマークに近いかをモデルが知る手がかりになるため）。返すのは残った問題と件数だけである。

フィルタ用の索引（`/data/bench/user_index/<name>.idx`）は n-gram のハッシュだけを持ち、問題文を含まない。`--private` で保存するとデータ本体は所有者以外読めなくなる（0700）が、索引は学習側から読める。

sealed は `target.sealed_items(name, milestone="G3")` で取り出す。使用は `/data/bench/sealed_uses.jsonl` に記録され、節目4回までに制限される。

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

昇格規則には「各領域で下限 > −2pp」という非劣性の条件がある。`main` にしたベンチマークは1つの領域として扱われるので、gate が約2,100問より少ないと、実力が同じ候補でもこの条件をほぼ通過できない。少ないベンチマークを `main` にすると昇格が起きなくなるので、その場合は `veto` にする。`add_benchmark.py` は自分のデータでの数値を表示し、この状況では警告を出す。

## 5. 設定キー（統合時に読むキーの案）

`configs/base.yaml` に次を追加する想定である。`plugins.load_configured` がこの形をそのまま受け取る。

```yaml
benchmarks:
  - name: my_math                 # add_benchmark.py で保存済みの名前
    use: main
  - name: my_code
    spec: ../bench/my_code.yaml   # 保存せず、spec ファイルから直接読む場合
    use: veto
    roles: {steer: 0.3, gate: 0.5, sealed: 0.2}
    allow_style_references: false
  - name: livecodebench           # 同梱ベンチマークは use だけ指定できる（既定 veto）
    use: report
benchmark_plugins:                # register を呼ぶ Python モジュール（または spec ファイル）
  - ../bench/my_plugin.py
```

- `name` は必須。`use`・`roles`・`allow_style_references` は spec の値を上書きする。保存済みベンチマークの `roles` は保存時と同じ値しか受け付けない。
- 相対パスは設定ファイルのあるディレクトリから解決する。
- 同梱ベンチマークは、データを取得していなければ評価されない。取得しなくてよい。

## 6. 補足

- 検証・保存はモデルを呼ばない。`code_tests` の自己検査だけはサンドボックスが必要なので dev コンテナで実行する。
- 保存後にデータファイルを書き換えると、読み込み時に sha256 の不一致でエラーになる。変更は `add_benchmark.py --update` で行う。
- 追加したベンチマークを単体で評価する例（gate 役割のみ。sealed には `--allow-sealed` が必要）：

  ```bash
  RSI_BENCHMARK_PLUGINS=my_math python scripts/run_public_bench.py --base http://127.0.0.1:8000/v1 \
    --benchmarks my_math --half gate --out /data/runs/public/my_math_base
  ```

- `sympy` 形式の採点は、記号比較が必要な回答1件につき子プロセスを1つ起動する（上限 `timeout_s`）。問題数が多いと採点に時間がかかる。
