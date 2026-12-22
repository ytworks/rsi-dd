# Inkling 2 Mini の MedChem 実験

**新しい学習系統は v4 を使用する。** [学習設計](medchem-learning-design-v4.md)と[移行手順](medchem-migration-v4.md)を優先する。旧 main は保存し、新しい名前で M0 から始める。旧版の指示追加・修正依頼・出力変換・推論の文章判定を使用しない。

[変更監査](medchem-native-audit.md) · [課題と回帰テスト](medchem-issue-register.md) · [比較計画](medchem-experiment-plan-v4.md) · [旧 v3 学習設計](medchem-v3-learning.md)

**目的は、通常の推論設定で未見の医薬化学の問題を解けるようにすること。** 本線は手動停止まで学習し、独立評価の平均点と完全正解率を世代別に記録する。外部の教師・採点用 LLM は使わない。

このリポジトリで実行する評価は **MedChem-Local-v3**。OpenAI の [MedChemBench 原論文の Table 3 と採点方法](https://cdn.openai.com/pdf/09c4ec60-a32e-4652-837b-1811368a3bb0/medchembench-paper.pdf) を参考にした独自の代理評価である。公式99問と同じ入力、配点、GPT-6 Astra による科学的説明の判定を再現していない。公式ベンチマークの得点として報告したり、公開ランキングと比較したりしない。公式の例題や解答は学習に取り込まない。

**v3 は出題、採点、データ分割を変更した。** v1・v2 の結果と直接比較しない。既存の互換な継続運転は同じルートで最新の確定状態から再開する。旧版などデータや学習状態に互換性がない場合は新規の `RSI_MEDCHEM_ROOT` を指定し、M0 から学習する。

停止済みの本線を維持したまま行う[比較実験と検証](medchem-v2.md)と[視覚LoRAの独立試験](medchem-vision-trial.md)を追加した。

## 4技能を8形式で測る

[医薬化学の文献マップ](medchem-review.md)、[測定値と不確実性](medchem-evidence.md)、[物性と薬物動態](medchem-physchem.md) に、読んだ範囲と各資料が支える判断をまとめた。本文・例題を教師データに取り込まず、論文と教科書で確認した概念を既報の別系列について問う。出題頻度、部分点、閾値はこの実験の設計値である。

| 技能 | 従来形式 | 新しい形式と採点 |
|---|---|---|
| 構造 | `structure` で立体・同位体を保つ構造転記と部分図復元 | [analogue](../rsi/medchem/analogue.py) で図と別順の構造記録を対応付ける。対象の同定を必須とし、原子数、電荷、指定された四面体配置、別の行との照合を採点する。局所ペア問題では結合位置まで一致するコアを求め、該当する別の図と実測値の大小を照合する |
| 根拠 | `rationale` で根拠行・差・向き・構造差の一致を問う | [evidence](../rsi/medchem/evidence.py) で区間からの差の上下限、検出限界の片側報告、測定量・条件の違い、条件が欠ける場合の判断保留を問う。区間と条件は教材用の仮定と明記する |
| 順位・選択 | `ranking` で一部の値を伏せ、同順位を含む順位または条件を満たす集合を推定する | [tradeoff](../rsi/medchem/tradeoff.py) で2指標を同時に比較する。両方で同等以上かつ一方で優れる候補が存在しない集合、指定行を上回る根拠行、1行を除いたときの集合を照合する。同点は残す。目的は設問で明示し、医学上の適否を判定しない |
| 予測・定量 | `prediction` で伏せた実測値の倍率誤差または二値判定を測る | [physchem](../rsi/medchem/physchem.py) で線形量と対数値の倍率を区別する。一価の酸・塩基、pH に依存する分布、一次消失は独立の仮想モデルに限定する。どの行を参照すべきかと数値の両方を採点する |

立体表記は [McMurry『Organic Chemistry』5.5節](https://openstax.org/books/organic-chemistry/pages/5-5-sequence-rules-for-specifying-configuration) と [7.5節](https://openstax.org/books/organic-chemistry/pages/7-5-alkene-stereochemistry-and-the-e-z-designation) の区別に従い、二重結合の幾何配置を四面体配置の数に含めない。[Hussain・Rea の MMP 探索論文の抄録](https://pubmed.ncbi.nlm.nih.gov/20121045/) を参考に、非環状単結合を1か所ずつ切り、重原子1〜6個かつ全体の3分の1以下の側鎖を除いて結合位置を含む共通部分が一致する場合だけ採用する。再結合時に元の構造を復元できることを確認する。[非加算性と測定誤差の研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC4372821/) を踏まえ、2行の観察差から一般的な置換効果や因果を断定させない。

評価は8出典ごとに各形式を1回ずつ割り当て、32出典で各形式の難易度2段階と変種2通りを一巡する。99出典なら形式あたり12〜13問で、全モデルが同じ入力を解く。最終評価では図のラベルを独立に振り直し、アルファベット順に読んだだけでは対応しないようにする。元の問題とラベルを変えた問題を二重に数えない。

## 結果を解釈する

- 総合点は問題ごとの成分平均を等重みで平均する。難しい従来形式では主技能と構造転記を各半分とする。新形式は1つの技能内で部分点を付ける。技能別の `components` は複数形式を含む。形式固有の得点は `families.<形式>.primary_credit` を使う。
- 継続版の各世代の `blind_forecast` と `stats.blind_credit` は、伏せた実測値を推定する順位・予測問題だけを集計する。併記した構造転記や教材計算の点は含めない。対応付き両側95%区間は診断用で、昇格や改善確定には使わない。192問ではこの部分は48出典、99問では25出典である。
- `diagnostics.median_prediction_credit` は提示された実測値の中央値で予測する単純な基準で、`families.prediction.primary_credit` と比べる。二値問題では中央値を同じ境界と比較する。`empty_partner_fraction` は局所ペアが存在しない出題の割合で、空配列を返すだけでペア欄を当てられる頻度を表す。
- `diagnostics.by_model` に出題内容別・類似度別の件数と得点を示す。出典が3未満の内容別得点、8未満の類似度別得点は非表示とする。該当する問題がない区分は出力されない。総合点が上昇しても、実測値の予測や自由記述の説明が改善したとは限らない。

## 旧系統の運用記録

以下は過去の結果と処理を追うための記録。v4 の運転手順は[移行手順](medchem-migration-v4.md)を参照する。旧 main に対する上書き、再開、HF登録は行わない。

### 8 GPU ホストでの旧起動例

Linux x86_64、ホストの Python 3.11 以上、RTX PRO 6000 Blackwell 96 GB × 8、NVIDIA ドライバ、NVIDIA Container Toolkit、Docker Compose、GNU make と Bash を使用する。Python の学習・推論依存はコンテナ内に置く。汎用実験の `make serve` や `make lineage` で同じ GPU を同時に使わない。

リポジトリ直下で実行する。

```bash
make medchem-8gpu
make medchem-progress
```

初回はイメージ・公開アセット・分割を準備してから、[監視プロセス](../scripts/continuous_host.py)をバックグラウンドで起動する。開始コマンドの終了は学習完了を意味しない。`make medchem-progress` の「確定」が1以上なら学習用重みを保存済み。起動のたびに校正や再読込比較を行う必要はない。

標準のデータ保存先は `/mnt/nvme/rsi-dd/medchem`。`.env` の `RSI_DATA_ROOT` は親ディレクトリ、環境変数 `RSI_MEDCHEM_ROOT` は専用の絶対パスとして指定する。排他ロックとアトミックな置換ができるローカル NVMe が必要。ChEMBL の圧縮・展開に約36.25 GB、[実機の準備時点](medchem-hardware-20261220.md)でモデルと分割込み約57.2 GB。Docker イメージ、学習状態、配信物、評価記録は追加で容量を使う。長期運転では空き容量を監視する。

| コマンド | 操作と保存範囲 |
|---|---|
| `make medchem-8gpu` | 本線を開始する。新規なら M0、既存なら直近の確定状態から、手動停止まで継続 |
| `make medchem-8gpu GENS=3` | 開始時の完了世代＋3を終了目標として保存する。G1の途中で指定した場合はG3まで。世代数は正の整数 |
| `make medchem-stop` | 停止要求を記録する。進行中の本更新を保存し、新たな更新を開始しない。未採点分を待たず終了 |
| `make medchem-resume` | 保存した終了目標と位置から再開。再起動のたびに世代数を加算しない。有限目標の達成後に追加学習するには新規の開始コマンドを使う |
| `make medchem-progress` / `make medchem-report` | 進捗表 / 集計 JSON。いずれも読み取り専用 |
| `make medchem-final GEN=3` | 保存中の G3 と M0 の独立最終比較を予約。対象を決めてから一度だけ使用 |
| `make medchem-assess` | 停止中に未処理の評価を進める。学習は再開しない。停止後に最終比較を申請した場合にも使う |
| `make medchem-rollback RUN_NAME=new GEN=3` | 停止中に保存中の本線 G3 から別の系譜を作る。`GEN=0` は M0。未使用の名前を指定し、分岐後は `make medchem-8gpu RUN_NAME=new` で開始。元の本線を上書きしない |
| `make medchem-control GENS=3` | 本線停止中に、戦略を固定した別の系譜を学習。進捗や再開には `RUN_NAME=control` を付ける |
| `make medchem-l2 GEN=3` | 本線と `control` の双方に保存中の同じ完了世代を使う独立比較を予約する。比較対象の出典・実費・学習条件も確認する |
| `make medchem-build` / `make medchem-prepare` | 前者は継続運転のイメージと入力を準備。後者は既存の専用準備経路で公開データ・モデルを取得 |
| `make medchem-check` / `make medchem-verify` | CPU テスト / 任意の実機診断。前者はローカルの `RSI_INKLING_PROCESSOR` も使用可能。後者は[新方式の8 GPU動作確認](medchem-migration-v4.md#8-gpu-の動作確認)。新規M0で16例ずつ2回の更新と復元・推論学習・配信・公開8問の前後測定を実行 |

`RUN_NAME` の既定は `main`。別系譜の停止や集計にも同じ名前を指定する。[専用の Compose](../docker/continuous.yaml)では GPU 7 が本線、0 が出題、1 が教師、2・3 が生徒、4 が解答能力の比較と生徒、5・6 が隔離評価を担当する。教育効果または戦略の比較中は3・4を試験用に切り替える。各推論レプリカは TP=1。評価用ネットワークは分離し、管理ポートをホストに公開しない。評価器はアダプタを専用領域へコピーし、テンソル名・形状・型・サイズを検査して配信用設定を作る。本線は評価問題・正解表・個別応答を読めない。ホスト管理者と実行コードは信頼する。モデルが生成したコードの実行は行わない。

## 世代ごとの進捗を読む

[モデル交代と教師の選び方](medchem-champions.md)に、各 GPU が重みを切り替えるタイミング、比較費用、進行中の処理と待ち件数の確認方法をまとめた。

```bash
make medchem-progress
make medchem-report
python3 scripts/continuous_progress.py --root "${RSI_MEDCHEM_ROOT:-/mnt/nvme/rsi-dd/medchem}/continuous/main" --brief
```

最後の例は本線の短縮表示。直接指定する `--root` は系譜のディレクトリまで含む。`--json` で構造化された全件を取得できる。

| 表示 | 読み方 |
|---|---|
| 本学習 | 現在の世代と確定した更新回数、次に確定する位置、累積更新数。G1 は16例×8更新、G2 は16更新、G3 は32更新、G4 は64更新、G5 以降は各128更新。世代数に上限はない |
| モデルの担当 | 最新の配信、直近の受付、実行中の古い重みを区別する。総合・技能別の担当を選ぶ `train_dev` の点数と独立評価は別に読む |
| 自己生成 | 直近の出題・検証件数、初回正解、再試行、修正成功、待機数。検証済みのうち実際に使った例は学習側の教材内訳に表示 |
| 評価 | M0 と世代末の重みを各192出典×3シードで測る。576回答が揃う前は未測定。32出典の弱点診断は別欄。両方で平均生成量、報告のあった回答の平均推論量と件数、形式不正率、打ち切り率を表示する。独立評価には M0 差、直前世代との差、予測点も示す |
| 戦略比較 | 提案、試験学習、候補選択、再比較、採否。比較が未完でも現在の戦略で本線を続ける |
| 最終評価 | 指定世代と事前固定した比較先を別の99出典×10シードで比較。最高平均点は探索上の参考値として扱う |

例えば G1 が 8/8 更新で確定し、評価が 100/576 回答なら、G2 の学習を開始できる。まだ G1 の精度は確定していない。損失の低下、G0 の試験結果、過去の開発64問の得点を独立評価の精度として報告しない。

## 材料と分割

[EMBL-EBI の ChEMBL 37](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/) を取得し、[公表 SHA-256](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/checksums.txt) と照合する。通信断では `.part` の末尾から再開する。[ChEMBL のライセンス](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions) は [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。作成する JSONL は原資料を抽出・変換したもので、帰属と変更を manifest に記録する。データ本体は Git に含めない。

[抽出処理](../rsi/medchem/data.py) は雑誌由来の物性・体内動態の既報値に絞る。同一アッセイ・項目・単位の等号測定のみを使い、重複疑い、値の矛盾、混合物、骨格がないものを除外する。1出典から4〜8化合物を選び、文献 DOI（欠落時は文献 ID）、InChIKey の結合情報、立体情報を省いた Murcko 骨格を分割間で共有しない。同じ結合情報でも立体や同位体の記録が異なる場合は不確実な照合を除く。重複を解消した後、別の固定順で分割し、早い分割だけが頻出骨格を優先的に取る偏りを抑える。

第2指標は同一出典の別アッセイ・別項目で、選択した全化合物の立体・同位体を保った正規化済みの SMILESが完全一致する場合だけ結合する。出題時は測定値の大小を参照せず、2指標の揃った出典を優先して多目的比較に割り当てる。揃わない場合は図から得る重原子数を第2軸とする。前者は `paired_endpoints`、後者は `measured_vs_size` に分けて報告する。

非公開系列内の各化合物と公開3分割の全化合物との最大Tanimoto類似度を計算する。Morgan 指紋は半径2、2048ビット、立体なし。0.5未満、0.5以上0.8未満、0.8以上の区分は監査用で、選別には使わない。個別の類似度はプロンプトに入れない。類似した別骨格や、事前学習時点ですでに読まれた文献の影響は残り得る。

| 分割 | 出典数 | 用途 |
|---|---:|---|
| train | 残り、最低128（実測4,814） | 出題、解答、根拠、学習 |
| train_dev | 64 | 総合・技能別の解答能力の比較、任意の実機検証での復元検査と M0 の校正 |
| meta_dev | 64 | 教育効果と戦略の小規模比較 |
| steer | 32 | 出題配分に使う技能別集計。任意の実機検証では配信を確認する |
| gate | 192 | M0と各世代の記録、3シード |
| sealed | 99 | 指定世代と M0 の独立比較、10シード |
| l2_holdout | 99 | 任意の固定戦略実験終了時に M0・進化系・固定系を比較、10シード |

準備時には重みの取得前に、分割間の重複、固定問題の形式と件数、画像の照合、全参照解の再採点を実行する。必要な独立出典数は計678以上。足りないときは分割別の件数を出して停止する。公開側は先頭3分割のみ。評価中のチェックポイントの組み合わせは最終評価開始時に固定し、障害後も同じ組み合わせで再開する。

推論には [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)、学習には [unsloth/Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini/tree/78ac8edb76a2b7379a97067be7f1c4ac86d11c99) を使い、主重みファイルが同じ SHA-256 を持つことを検査する。画像処理と会話テンプレートは配信元のものを使う。カーネルの版、重み、設定、データ、実行コードを照合してから実行する。Unsloth の宣言上限を超える Transformers 5.25.1 と Datasets 5.2.0 は [明示した例外](../docker/inkling.override) で固定している。画像付きの SFT と OPSD は8 GPU 実機で小規模に確認した。オフライン起動のため、`mamba-ssm` v6、依存先の `einops` v1、`activation` v2 のリビジョンと対象ビルドを[準備処理](../rsi/medchem/prepare.py)で固定し、メタデータにある各ファイルの SHA-256 も検査する。[汎用 PR の実機検証](compat.md) の対象と今回の画像付き構成は異なる。

## 学習と判定

[プロファイル](../configs/medchem-profile.yaml) と [実験設定](../configs/medchem.yaml) は M0 の前に固定する。テキスト用の汎用ドメイン設定とは独立に読み込む。

[継続学習の教材配分と6世代の比較実験](medchem-curriculum.md)、[薬学教育から選んだ20単元](medchem-pedagogy.md)、[機械学習の研究と比較実験](medchem-curriculum-research.md) に設計根拠をまとめた。今回のカリキュラム変更では v3 の評価問題と採点規則を維持している。

### 継続運転の実装

学習の世代数と実験の配分は [継続用の設定](../configs/continuous.yaml) と起動引数を使う。既存の `configs/medchem.yaml` にある固定6世代、72時間、576 GPU時は有限実験用で、継続運転の停止条件には使わない。

1. **重み更新**。GPU 7 が M0 から始め、最初の16例は `train` の実測値や検証可能な計算を使って8形式を2例ずつ作る。以後も1更新ごとに16出典を使う。8形式を各1例確保し、空きがあれば応用を1例加え、構造の転記・部分図復元・照合を補う。[教材選別](../rsi/medchem/stream.py)は検証済みの自己解答・修正・出題・復習を通常合計6例、思考8枠の比較では合計8例まで取り込み、空きは訓練用の参照解で補う。
2. **独立した自己生成**。[生成担当](../rsi/medchem/online.py)は最新の生徒と[役割別の教師](../rsi/medchem/teacher.py)を使う。全問の完了を待たず、検証した教材を1件ずつ公開する。未知値の[独立予測](../rsi/medchem/blind.py)は、生徒と担当教師が互いの答えや採点結果を見ずに各1回答える。片側だけが完全正解でも、元の推論が入力と整合し、機械検証できる根拠がある場合に限って採用候補にする。同じ対から採る完全な推論は最大1例。思考付き教材の上限は1更新で既定4例、比較候補は2・4・6・8例。トークン列の整合性も検査するが、途中の各主張の正しさは保証できない。
3. **推論と学習窓**。通常は `low`。解答には出力4,096トークンの上限や推論部分への個別上限を設けない。画像を含む入力と出力の合計には vLLM の文脈長32,768がある。[開発64問と長文の実機試験](medchem-budget-20261220.md)を参照。既存の5投影に rank 16 の LoRA を使う。長い応答は8,192の学習窓に分割し、画像・設問と直前の履歴を保持して各対象位置を1回ずつ学習する。本線では応答冒頭の2位置を M0 の分布に近づけ、思考と回答の損失に例ごとの重みを割り当てる。[修正前の実測と変更内容](medchem-reasoning-20261220.md)にまとめた。既存の OPSD 経路は独立した比較用に残す。既定の損失配分は各例の冒頭10%、思考がある例では思考40%、残りを回答に割り振る。16例中4例に思考があればバッチ全体では10%になる。実投入した例数と損失の重みは進捗で確認できる。
4. **独立評価**。[評価サービス](../rsi/medchem/assessment.py)は受け取った解答を1件ずつ採点・保存する。中断後は不足分だけを再実行。通信失敗を未完とし、打ち切りや形式不正は0点で数える。出典と共通シードを対応させた4,000回の再標本化で差の区間を求める。`gate` の値による学習停止や自動巻き戻しは行わない。[追加の128出典](medchem-forecast.md)はM0から全世代を別集計し、通常評価128回答ごとに32回答分の処理機会を設ける。
5. **教育効果と学習戦略の比較**。[共通の生徒を使った比較](medchem-champions.md)で解答指導と出題の担当を別々に選ぶ。本線の生成・学習実費から累積20%を上限に [試験枝](../rsi/medchem/shadow.py)の配分を計算し、余裕があるときに別 GPU でモデル提案・現行・無作為案を比較する。学習率や教材の配分に加え、思考の損失配分（25・40・60%）、思考例数、例・技能・形式別の重み、LoRA の範囲（全体、Q/K/V/O、Q/V）を1要因ずつ比較する。部分更新では対象外の勾配を外し、その AdamW のモーメントと重みを維持する。2学習シードに異なる推論シードを対応させ、各案で同じ組を使う。`meta_dev` の前半32出典で絞り、後半32出典で再比較する。総合点の差の片側95%下限と両シードの差が正で、4技能の低下分を引いた改善も正なら、次の未開始世代から戦略だけを採用する。試験が遅れても本線は進む。
6. **最終判定**。本線で保存中の確定世代を事前に指定し、`sealed` は M0 と、`l2_holdout` は別系譜の固定戦略と比較する。各分割の比較対象は一度固定したら変更しない。全体32出典以上、各技能8出典以上、主比較の片側95%下限が正のときに改善を確認したと記録する。各技能の差には4比較を補正した区間を付ける。独立評価の得点は本線へ返さない。

固定戦略の対照実験は本線停止後に `make medchem-control GENS=3` で始める。`make medchem-progress RUN_NAME=control` で完了を確認し、必要なら `make medchem-assess RUN_NAME=control` で配信と未採点分を処理する。`make medchem-l2 GEN=3` は本線に対して実行し、停止中なら `make medchem-assess` で比較を進める。固定戦略では従来の一括生成経路を使い、教師交代と比較試験を行わない。両系譜が同じ世代に達しただけでは実際の計算費が等しいとは限らない。

### 既存実装との対応

[旧 Compose](../docker/medchem.yaml) と専用の有限実験は `scripts/medchem.sh legacy-main`、`scripts/medchem.sh legacy-control`、`scripts/medchem.sh legacy-progress`、`scripts/medchem.sh legacy-report` に残す。旧方式の試験用G0と開発64問の再読込比較は `make medchem-verify-legacy` を明示した場合に限る。旧版の `runs/main`、`runs/control` と任意診断の `verify-*` は継続運転の学習状態へ自動で取り込まない。

## 研究から採用した部分と検証方法

- [AR3PO](https://arxiv.org/abs/2509.25808) の段階的な試行配分を、検証済み学習例が1つ得られればよい条件に合わせた。過去の応答を使った GRPO 更新は行わない。有限実験の `sampling: fixed` に変えて別のルートで実行すれば、最初に全問4試行する方式と比較できる。`collection` の初回正答率、検証成功率、観測値で補った件数、生成トークン、出題費用を分けて読む。[模擬試験](../tests/medchem/test_runner.py) では、初回正解・2回目で正解・再考で正解・未解決を各4問として、両方式とも12問が検証を通過した。解答生成の呼び出しは固定108回、段階式40回で、出題は別途どちらも4回。応答は固定長で、実モデルを使っていない。実際の正答率や処理時間は実機測定が必要。
- [SD-Zero の論文](https://arxiv.org/abs/2604.12002) と [公開実装](https://github.com/princeton-pli/Self-Distillation-Zero) を参考に、教師に直前の回答と判定を見せる案を加えた。ここでは検証フラグと圧縮した分布を使う。医薬化学への転移は未検証なので、継続版では SFT を使い、OPSD との比較は個別に行う。
- [MolScribe](https://arxiv.org/abs/2205.14311) の[学習用描画](https://github.com/thomas0809/MolScribe/blob/main/molscribe/dataset.py)を参考に、学習図の一部で向き・線幅・配色を変える。鏡映は使わず、評価図は固定する。構造認識の得点と、複数の測定ペアの向きや差を同時に問う根拠問題の得点を別々に確認する。
- [HumanEval の推定方法](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py) に沿って全 k の Pass@k を計算する。失敗分を含む1解決当たりのコール数・トークン・時間と、正誤を即座に知れる場合の仮想的な打ち切り費用を分ける。後者や複数回答の最高点は昇格判定に使わない。
- [E2L](https://arxiv.org/abs/2611.32390) の勾配に基づく選別はこの構成で選別費用を回収できるか未測定。[LoOPSD](https://arxiv.org/abs/2610.18162) と [LoopCD](https://arxiv.org/abs/2610.02185) で必要になるループ制御と本番重みの互換性も未確認で、いずれも既定の実行経路から外した。

## 予算と障害復旧

運転中のファイルは `RSI_MEDCHEM_ROOT/continuous/<RUN_NAME>/` 以下に置く。各ファイルはホストで読み取る。稼働中の台帳や評価用のファイルを手動で編集しない。

- `state/ledger.db` が確定した更新、親、次の教材位置、消費済み ID の原本。`status.json` と `heartbeat.json` は `state/` 以下にあり、古い工程記録だけで稼働中と判定しない。プロセス起動の失敗は `supervisor.log` と各サービスのログで確認する。
- `ckpt/<キー>/train_binding.json` は学習用 LoRA と AdamW、乱数、教材、親を照合する。`serve_binding.json` と `vllm/` は配信用。配信や評価が失敗しても学習用状態を消さない。`make medchem-resume` は直近の確定状態から復帰する。
- [保存容量の管理](../scripts/continuous_cache.py)は約60秒ごとに、台帳に確定した古い更新から順に、使用済みの中間チェックポイントをディレクトリ単位で回収する。学習用 LoRA と配信用コピー、古い世代末の AdamW、他のモデルと共有しない評価用コピーが対象。台帳、学習履歴、採点結果、モデルの初期ファイルは保持する。旧実験や別の系譜、台帳外のファイルは対象外。
- 初期モデル M0 と最新の確定更新を保存する。最新の重みと AdamW の整合性を確認できない場合は回収を見送る。最新の破損時に復旧する直前の親、直近の完了世代、配信・生成中の重み、担当と選考中の候補、教育効果・学習戦略の比較に使う重み、評価待ちの重みは使用中として保護する。世代末の回収には、該当する重みでの独立評価576回答と弱点診断32回答の完了が必要。予約済みの最終比較がある場合はその完了も待つ。学習自体はこれらを待たない。
- 回収済みの世代は履歴と点数を参照できる。その世代からの分岐や新たな最終比較には重みが必要なため、先に `make medchem-progress` の「保護中の世代末」を確認する。保存中の世代を起点にする場合、既に回収された祖先の配信は行わない。
- `retention.json` に回収件数、累計回収量、残存量と直近24時間の計測を記録する。進捗の残日数は、今回の起動以降で1時間以上の計測がある場合に、回収後の `ckpt/` と `archive-lora/` の合計純増量から概算する。容量が横ばい・減少中、または記録が古い場合は日数を表示しない。他の用途による空き容量の変化は予測に含まない。残り3日または50 GiBを下回ると注意、1日または10 GiBを下回ると逼迫と表示する。表示による停止はない。
- `reports/continuous/` には世代ごとの集計と進行件数のみを出す。個別の採点とエラー詳細は非公開の `evalstate/continuous/` に残る。`reports/steer/` には出題に使える集計だけを複製する。
- [改訂計画](RSI_CONTINUOUS_PLAN.md)のうち、継続更新・配信・独立評価・小規模戦略比較はこの運転経路に含む。追加の独立評価群、全手法の比較、共通の生徒を使った教師能力の長期検証、複数シードでの同一費用の長期比較は別の研究課題である。従来の[8 GPU 実機測定](medchem-hardware-20261220.md)と CPU 試験だけから、継続的な精度改善や自己改善能力の向上は確認できない。

### 世代末のLoRAと非公開モデルの保存

各世代の最終更新が学習台帳で確定すると、[保存処理](../scripts/continuous_archive.py) が `archive-lora/G000000015/` のような世代別ディレクトリを作る。学習用の `adapter/` と配信用の `vllm/` に各2ファイル、ローカルの検証用に `train_binding.json`、`binding.json`、`manifest.json` を持つ。保存期限は設けない。初回は残存する世代末と、同じ台帳に照合できる `protected-lora/G番号` の退避分も取り込む。既に回収された世代を再現したとは扱わない。

- 台帳と両形式のハッシュを確認し、一時ディレクトリから一括で確定する。保存先の競合、破損、容量不足時には元の世代末を保護して再試行する。元の回収直前にも両方の重みと設定を再照合する。古い中間ファイルの回収は継続する。
- `make medchem-archive` は回収を行わずに今ある世代末を取り込む。最新の完全なチェックポイントにはAdamW等が含まれ、再開に使える。永久保存分はLoRAの推論・再利用用で、過去のOptimizer状態は含まない。同一ディスクなので、物理故障に備えるには別媒体での保管も必要になる。
- `make medchem-progress` で永久保存数、バイト数、保存待ち、エラーを確認する。1世代当たり約70 MB（学習・配信用の合計、rank 16での実測）。実機での起動時と同じ `RSI_MEDCHEM_ROOT` を使う。

#### 非公開登録を有効にする場合

本線のホストだけで次を実行する。初期状態は無効。ログイン時は [HFの公式デバイス認証](https://huggingface.co/docs/huggingface_hub/guides/cli) に従い、自分のブラウザで表示されたコードを入力する。秘密情報をチャットやリポジトリ、学習用の環境変数へ渡さない。

```sh
umask 077
python3 -m venv "$HOME/.local/share/rsi-medchem-publisher/venv"
"$HOME/.local/share/rsi-medchem-publisher/venv/bin/python" -m pip install 'huggingface_hub==2.7.0'
make medchem-hf-login
make medchem-hf-check
make medchem-hf-enable
```

- `hf-check` はオフラインで候補のファイルと採点結果を照合する。`hf-enable` はこの台帳に登録を許可し、認証した本人の `Inkling-2-Mini-MedChem` に送信する。認証前に有効にした場合は最初に認証が成功した本人に固定する。既存の公開リポジトリ、他の系統、異なるアカウントには送らない。
- [選抜](../scripts/continuous_release.py) は保存済みの世代のうち、同じM0・評価条件で完了した MedChem-Local-v3 の192出典×3シードの平均点を丸めずに比較する。過去最高が既に回収済みの場合は、保存分の最高を別表示する。32問の診断、追加128出典、教師選抜、最終判定の点数は混ぜない。学習済みの世代の初回登録後は厳密に上回った場合だけ更新する。
- [転送](../scripts/continuous_hub.py) は専用プロセスで実行し、非公開設定と親コミットを検査する。送信対象はPEFTとvLLMの設定と重み、モデルカード、集計値の6ファイルに限定する。教材、個別回答、Optimizer、内部の結合記録は送らない。コミット後に非公開状態と各ファイルのハッシュを照合して登録済みとする。
- 本線の回収処理がロック解放後に約60秒ごとに起動する。通信や認証に失敗しても学習と保存は続き、次回に再試行する。復旧後はその時点の保存済み最高を選ぶ。状態は `private-hub/status.json` と進捗で確認できる。`make medchem-hf-sync` で即時再照合できる。専用認証は `~/.config/rsi-medchem/hf/` に保存し、各コンテナにはマウントしない。

### 本線と独立した追加試験

* [実測値予測用の評価群](../scripts/medchem_forecast_cohort.py) は、評価側で用意したデータの別コピーに対して `python -m scripts.medchem_forecast_cohort --assets DATA --candidates UNUSED.jsonl` で作る。`UNUSED.jsonl` は同じ ChEMBL 37 の出典識別規則で作成した未使用系列。学習・評価の全分割から出典、化合物、骨格の重複を除き、順位、集合選択、二値分類、数値推定を各32出典まで選ぶ。不足時は `complete=false`。中央値と最近傍の基準は分類・数値推定に限る。既存の独立評価には混ぜない。
* [自己改善能力の比較手順](medchem-l2.md)に従い、一定費用での伸び、共通の生徒を改善する能力、学習戦略の継承効果を別々に事前登録・解析できる。試験枝の実行と非公開評価は別途行う。これらの比較を連続学習の開始条件にしない。

## 実測例を使った CPU 動作確認

[ChEMBL の公開データ API](https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services) から ChEMBL 37 の時点で、[LogD・A](https://www.ebi.ac.uk/chembl/api/data/activity.json?standard_type=LogD&standard_relation=%3D&assay_type=A&limit=250&only=assay_chembl_id,document_chembl_id,standard_type,standard_value,standard_units,canonical_smiles,data_validity_comment,potential_duplicate,standard_relation)、[LogD・P](https://www.ebi.ac.uk/chembl/api/data/activity.json?standard_type=LogD&standard_relation=%3D&assay_type=P&limit=350&only=assay_chembl_id,document_chembl_id,assay_type,standard_type,standard_value,standard_units,canonical_smiles,data_validity_comment,potential_duplicate,standard_relation)、[溶解度・AとP](https://www.ebi.ac.uk/chembl/api/data/activity.json?standard_type=Solubility&standard_relation=%3D&assay_type__in=A,P&limit=500&only=assay_chembl_id,document_chembl_id,assay_type,standard_type,standard_value,standard_units,canonical_smiles,data_validity_comment,potential_duplicate,standard_relation) の先頭ページを取得した。API のデータと順序は更新されうる。3ファイルをこの順で指定すれば、外部通信なしで確認できる。プロセッサを省略するとトークン計数以外を実施する。

```bash
python -m scripts.medchem_sample_check logd-a.json logd-p.json solubility.json --processor /path/to/local/Inkling-2-Mini --curriculum
```

入力は順に89、350、500行。等号などの条件を確認した後、26文献 ID に由来する43系列に各32問を生成した。1,376問すべてで画像を照合し、参照解を満点、空オブジェクトを0点と判定した。Inkling 2 Mini の公式プロセッサで、画像・問題・参照解を連結した最長系列は1,832トークン。多目的比較172問のうち32問が実測2項目、140問が実測1項目とサイズの比較だった。局所ペア86問のうち、該当する別構造が存在したのは34問だった。

`--curriculum` は16以上の独立出典を確保できる場合の追加試験。模擬応答で両配分を6世代実行し、`mock_curriculum` に出典ごとの形式数の分布と、単元別の出題・選別件数を出す。[集計結果と制約](medchem-curriculum.md)を参照。

この標本は API で取得できた系列を繰り返し使う動作試験である。文献誌の絞り込み、DOI 統合、骨格分離を施す本試験とは標本が異なる。入力、教師データ、結果ファイルを本線に流用しない。全量からは5,364出典を確保した。実機での汎化性能の向上は未確認。
