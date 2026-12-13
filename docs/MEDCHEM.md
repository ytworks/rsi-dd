# Inkling 2 Mini の MedChem 実験

**目的は、通常の推論設定で未見の医薬化学の問題を解けるようにすること。** 本線は6世代の学習で、優先する指標は独立な問題での部分点の平均。外部の教師・採点用 LLM は使わない。

このリポジトリで実行する評価は **MedChem-Local-v3**。OpenAI の [MedChemBench 原論文の Table 3 と採点方法](https://cdn.openai.com/pdf/09c4ec60-a32e-4652-837b-1811368a3bb0/medchembench-paper.pdf) を参考にした独自の代理評価である。公式99問と同じ入力、配点、GPT-6 Astra による科学的説明の判定を再現していない。公式ベンチマークの得点として報告したり、公開ランキングと比較したりしない。公式の例題や解答は学習に取り込まない。

**v3 は出題、採点、データ分割を変更した。** v1・v2 の結果と直接比較しない。旧版またはカリキュラム変更前の v3 の学習履歴がある場合は新規の `RSI_MEDCHEM_ROOT` を指定し、M0 から測定する。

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
- 最終結果の `diagnostics.blind_forecast` は、伏せた実測値を推定する順位・予測問題だけを集計する。併記した構造転記や教材計算の点は含めない。対応付き両側95%区間は診断用で、昇格や改善確定には使わない。99問ではこの部分は25出典である。
- `diagnostics.median_prediction_credit` は提示された実測値の中央値で予測する単純な基準で、`families.prediction.primary_credit` と比べる。二値問題では中央値を同じ境界と比較する。`empty_partner_fraction` は局所ペアが存在しない出題の割合で、空配列を返すだけでペア欄を当てられる頻度を表す。
- `diagnostics.by_model` に出題内容別・類似度別の件数と得点を示す。出典が3未満の内容別得点、8未満の類似度別得点は非表示とする。該当する問題がない区分は出力されない。総合点が上昇しても、実測値の予測や自由記述の説明が改善したとは限らない。

## 8 GPU ホストで起動する

Linux x86_64、RTX PRO 6000 Blackwell 96 GB × 8、対応する NVIDIA ドライバ、NVIDIA Container Toolkit、Docker Compose、GNU make・coreutils・flock を使用する。各 GPU の空き 90,000 MiB 以上を確認する。ホストの Python 環境は本番実行に不要。既存の推論サーバー等で同じ GPU を使用していないこと。

リポジトリ直下で実行する。

```bash
make medchem-8gpu
```

初回だけイメージ構築、公開アセットの取得、分割・検証を自動で行い、続けて本線を起動する。標準の保存先は `/mnt/nvme/rsi-dd/medchem`。`.env` の `RSI_DATA_ROOT` には親ディレクトリ、環境変数 `RSI_MEDCHEM_ROOT` には専用の絶対パスを設定できる。実行ユーザーが書き込めて、排他ロックとアトミックなファイル置換が使えるローカル NVMe を使う。ChEMBL の圧縮・展開に約36.25 GB、これに2リポジトリ分の重み、カーネル、Docker イメージ、更新データと応答キャッシュが加わる。余裕を見てデータ領域に 200 GB 以上と Docker の空き容量を別途確保することを推奨する。全体容量の実測値は未取得。

| コマンド | 動作 |
|---|---|
| `make medchem-check` | CPU で Compose と配置、合成 SQLite、採点、画像付き学習、再開と比較を試験する。Python 3.12、Docker Compose を推奨。依存がない場合は仮想環境に導入する。手元の公式プロセッサで試す場合は `RSI_INKLING_PROCESSOR` にそのディレクトリを指定する |
| `make medchem-prepare` | ネットワークが使える間にイメージ構築とデータ・重みの準備までを行う。GPU は起動しない。準備完了後、コードとイメージが同じならオフラインで本線を起動できる |
| `make medchem-8gpu` | 本線の開始または再開。全世代と最終評価を完了すると集計 JSON を表示する。完了済みの系譜で再度学習しない |
| `make medchem-report` | 集計済みの成績、世代、戦略、消費 GPU 時間、進行中の世代、エラーを読む。GPU を使わない |
| `make medchem-control` | 本線完了後に限り、初期戦略を固定した6世代を別予算で学習し、独立の比較用データで Level 2 を測る。自動起動しない |
| `make medchem-rollback GEN=1` | 停止中の本線で次の学習の出発点を G1 に戻す。GEN=0 は M0。評価待ちの重みがある時と6世代完了後は拒否する。履歴・費用・最良モデル・戦略・世代番号は保持する。介入は報告に残る |

汎用実験の `make serve` や `make lineage` は併用しない。専用の [Compose](../docker/medchem.yaml) が 0〜4 を生成・自己教師、5〜6 を評価、7 を学習に固定する。各推論レプリカは TP=1。学習と評価は別の内部ネットワークで動作し、ホストには API ポートを公開しない。管理用の `admin` サービスにはネットワークがない。評価器は受け取ったアダプタのコピーのテンソル名・形状・型・サイズを検査し、自分で配信用設定を書く。学習側は評価用の正解、問題、個別応答、評価用 vLLM、採点器の書き換えにアクセスできない。ホスト管理者と実行コードは信頼する。モデル出力はデータであり、生成コードの実行は行わない。

## 材料と分割

[EMBL-EBI の ChEMBL 37](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/) を取得し、[公表 SHA-256](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/checksums.txt) と照合する。通信断では `.part` の末尾から再開する。[ChEMBL のライセンス](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions) は [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。作成する JSONL は原資料を抽出・変換したもので、帰属と変更を manifest に記録する。データ本体は Git に含めない。

[抽出処理](../rsi/medchem/data.py) は雑誌由来の物性・体内動態の既報値に絞る。同一アッセイ・項目・単位の等号測定のみを使い、重複疑い、値の矛盾、混合物、骨格がないものを除外する。1出典から4〜8化合物を選び、文献 DOI（欠落時は文献 ID）、InChIKey の結合情報、立体情報を省いた Murcko 骨格を分割間で共有しない。同じ結合情報でも立体や同位体の記録が異なる場合は不確実な照合を除く。重複を解消した後、別の固定順で分割し、早い分割だけが頻出骨格を優先的に取る偏りを抑える。

第2指標は同一出典の別アッセイ・別項目で、選択した全化合物の立体・同位体を保った正規化済みの SMILESが完全一致する場合だけ結合する。出題時は測定値の大小を参照せず、2指標の揃った出典を優先して多目的比較に割り当てる。揃わない場合は図から得る重原子数を第2軸とする。前者は `paired_endpoints`、後者は `measured_vs_size` に分けて報告する。

非公開系列内の各化合物と公開3分割の全化合物との最大Tanimoto類似度を計算する。Morgan 指紋は半径2、2048ビット、立体なし。0.5未満、0.5以上0.8未満、0.8以上の区分は監査用で、選別には使わない。個別の類似度はプロンプトに入れない。類似した別骨格や、事前学習時点ですでに読まれた文献の影響は残り得る。

| 分割 | 出典数 | 用途 |
|---|---:|---|
| train | 残り、最低128 | 出題、解答、根拠、学習 |
| train_dev | 64 | 起動時の復元検査と M0 の校正 |
| meta_dev | 64 | 戦略の小規模比較のみ |
| steer | 32 | 現在のモデルの技能別集計を出題配分に使用 |
| gate | 192 | 各世代の判定、3シード |
| sealed | 99 | 本線終了時の M0・G6・best の比較、10シード |
| l2_holdout | 99 | 任意の固定戦略実験終了時に M0・進化系・固定系を比較、10シード |

準備時には重みの取得前に、分割間の重複、固定問題の形式と件数、画像の照合、全参照解の再採点を実行する。必要な独立出典数は計678以上。足りないときは分割別の件数を出して停止する。公開側は先頭3分割のみ。評価中のチェックポイントの組み合わせは最終評価開始時に固定し、障害後も同じ組み合わせで再開する。

推論には [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)、学習には [unsloth/Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini/tree/78ac8edb76a2b7379a97067be7f1c4ac86d11c99) を使い、主重みファイルが同じ SHA-256 を持つことを検査する。画像処理と会話テンプレートは配信元のものを使う。カーネルの版、重み、設定、データ、実行コードを照合してから実行する。Unsloth の宣言上限を超える Transformers 5.25.1 と Datasets 5.2.0 は [明示した例外](../docker/inkling.override) で固定している。GPU 上での互換性は要検証。[汎用 PR の実機検証](compat.md) の対象と今回の画像付き構成は異なる。

## 学習と判定

[プロファイル](../configs/medchem-profile.yaml) と [実験設定](../configs/medchem.yaml) は M0 の前に固定する。テキスト用の汎用ドメイン設定とは独立に読み込む。

[6世代のカリキュラムとレポートの読み方](medchem-curriculum.md)、[薬学教育から選んだ20単元](medchem-pedagogy.md)、[機械学習の研究と比較実験](medchem-curriculum-research.md) に設計根拠をまとめた。今回のカリキュラム変更では v3 の評価問題と採点規則を維持している。

1. 校正で各形式1問ずつ計8問を生成して attention LoRA を学習し、vLLM に実際に載せ直す。キャッシュを使わず同じ64問を再評価する。復元後の差の片側95%下限が −0.10 以下、独立出典不足、全回答が形式不正、または生成トークン ID を取得できない場合は停止する。校正用重みを本線に継承しない。
2. 16問ごとに各形式1問ずつを確保する。これら8問は問題群と世代に応じて難易度と形式を順に変え、出題用のモデル呼び出しを省き、選別後も残す。4問は前提技能・重点練習・復習・応用に配分する。残る4問は現在のモデルが図を見て、対象・難易度・変種を提案する。均等配分の対照でもモデルが出題する件数は同じ。回答は JSON。構造は立体・同位体を含むグラフ一致と部分図の復元、根拠は参照行・方向・差・構造差、順位はペア一致率または候補集合の Jaccard、予測は数値の倍率誤差または分類で採点する。項目内と問題間でそれぞれ平均する。測定値だけでは機序の正しさや自由記述の科学的妥当性を検証できない。
3. 出題は low・最大512トークン。解答は累計1、2、4回と増やし、検証に成功した時点で次の段階に進めない。未解決ならさらに4回、戦略によりもう4回まで使う。同じ誤答が続けば再考に移り、再考は最大2回。G1〜G2 は1回目、G3〜G4 は2回目の再考で解法のヒントを添える。G5〜G6 ではヒントを外す。連続値の予測で部分点が付いたら完全一致を探す追加生成を打ち切る。正解がなければ train の観測値などから確定したラベルを使い、件数を `reference_labels` に記録する。外部教師 LLM を使わず、実測値による監督を含む。
4. 各形式の必須例と既習例の枠を確保してから、初回で解けず後に検証できた出題と、誤答・検証結果を読んで正解した修正例をそれぞれ最大1割混ぜる。推論過程自体の正しさは保証できないため、再考後や512トークン超の生成では最終回答だけを採用する。SFT は画像展開後の応答部分の交差エントロピーを例ごとに平均する。LoRA は attention の5投影、rank 16、系列長8192、勾配蓄積16。長すぎる例は途中で切らず件数を記録して除外する。
5. OPSD では SFT 後に通常の一問一答を新しく生成する。その応答の実トークン ID 列を両側で固定し、教師側の凍結コピーにだけ正解例、または直前の回答と検証結果を加える。top-256 と残余確率で分布差を計算する。出題や再考用の例をこの蒸留に混ぜない。
6. 正常に保存・変換・再ロードできた候補を探索の `current` にする。比較は同一問題・共通シード・medium・最大4096生成トークン。出典、次いでシードを再標本化する4,000回の対応付きブートストラップを使う。`best` 更新には、総合差の片側下限（α=0.05/6）が正、技能別下限が各 −0.05 より大きく、形式不正率・打ち切り率の悪化が各1ポイント以内であることを求める。G1〜G5 で逆向きの総合差の下限が0.05を超えれば、次の学習は best とそれを作った戦略から再開する。単に昇格しなかっただけでは戻さない。
7. G1〜G5 の META では現行・出題配分の対照・無作為・SFT・正解参照 OPSD・検証結果参照 OPSD・モデル提案から重複と不正な提案を除く。重複除去後は最大6案。各案は同じ親モデルと次世代の条件で原則16問から12例を選び、共通の meta_dev 64問で比較する。変更できるのは学習率、追加試行数、難易度、既習例の割合、蒸留、重点技能、選別方式、適応配分と均等配分の切り替え。候補数と5世代で補正した現行との差の下限が正の案だけを残し、得点を優先、同点ならトークンが少ないものを選ぶ。未完なら戦略を維持する。モデルが変更できる項目に評価規則と予算は含まれない。
8. G6 と M0 の sealed 上の差を主結果とする。best は選択済み参考値。Level 2 は別系譜で各世代の出題数・シード・初期戦略・予算上限をそろえ、l2_holdout 上で進化系と比較する。両比較とも独立出典が全体32以上、各技能8以上で片側95%下限が正の場合のみ `improvement_confirmed` と記録する。技能別には4比較を補正した両側区間を出す。各技能32出典未満の差は参考値とする。実消費時間が異なるため世代別の得点差/GPU時も併記する。

## 研究から採用した部分と検証方法

- [AR3PO](https://arxiv.org/abs/2509.25808) の段階的な試行配分を、検証済み学習例が1つ得られればよい条件に合わせた。過去の応答を使った GRPO 更新は行わない。`sampling: fixed` に変えて別のルートで実行すれば、最初に全問4試行する方式と比較できる。`collection` の初回正答率、検証成功率、観測値で補った件数、生成トークン、出題費用を分けて読む。[模擬試験](../tests/medchem/test_runner.py) では、初回正解・2回目で正解・再考で正解・未解決を各4問として、両方式とも12問が検証を通過した。解答生成の呼び出しは固定108回、段階式40回で、出題は別途どちらも4回。応答は固定長で、実モデルを使っていない。実際の正答率や処理時間は実機測定が必要。
- [SD-Zero の論文](https://arxiv.org/abs/2604.12002) と [公開実装](https://github.com/princeton-pli/Self-Distillation-Zero) を参考に、教師に直前の回答と判定を見せる案を加えた。ここでは検証フラグと圧縮した分布を使う。医薬化学への転移は未検証なので、初期戦略は SFT とし、前述の比較結果で採否を決める。
- [MolScribe](https://arxiv.org/abs/2205.14311) の[学習用描画](https://github.com/thomas0809/MolScribe/blob/main/molscribe/dataset.py)を参考に、学習図の一部で向き・線幅・配色を変える。鏡映は使わず、評価図は固定する。構造認識の得点と、複数の測定ペアの向きや差を同時に問う根拠問題の得点を別々に確認する。
- [HumanEval の推定方法](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py) に沿って全 k の Pass@k を計算する。失敗分を含む1解決当たりのコール数・トークン・時間と、正誤を即座に知れる場合の仮想的な打ち切り費用を分ける。後者や複数回答の最高点は昇格判定に使わない。
- [E2L](https://arxiv.org/abs/2611.32390) の勾配に基づく選別はこの構成で選別費用を回収できるか未測定。[LoOPSD](https://arxiv.org/abs/2610.18162) と [LoopCD](https://arxiv.org/abs/2610.02185) で必要になるループ制御と本番重みの互換性も未確認で、いずれも既定の実行経路から外した。

## 予算と障害復旧

1系譜につき最大72時間、8枚で576 GPU時。準備用ダウンロードは含まない。別途対照系を実行すると、さらに最大576 GPU時を使用する。配分は校正24、生成240、学習60、評価108、META 44、最終評価72、予備28 GPU時。予備を自動で使い切らない。META は世代配分の10%以内に抑え、各試行の生成・学習・評価を課金する。実際に使った GPU 数と区間時間を掛けた値と、全8枚を予約した壁時計の上限を並行して管理する。最終評価の時間を先取りし、校正と直近最大3世代の実測時間から各世代の問題数を16〜2048の範囲で決め、前の世代からの増加は最大2倍に制限する。完了が見込めない場合は不完全な結果を成功扱いにしない。

- 同じコマンドで再開する。停止中も72時間の期限は進む。個々の推論応答を保存し、学習中は約120秒ごとに最適化状態を保存する。強制停止時の未精算区間は次の起動時までを保守的に計上する。
- `runs/main/state.json` と `cost.json` が世代・費用の原本。`ckpt/<キー>/binding.json` は親、コード、学習件数、重みハッシュ、損失、VRAM などを記録する。採用済みモデルを使う場合は `best` が指す `ckpt/<キー>/vllm` を使用する。`M0` はアダプタなしを表す。
- `reports/` は集計のみ。個別の評価エラーはホストの `evalstate/errors/` に残る。評価データを修正して同じ系譜を再実行しない。別条件の実験は別の `RSI_MEDCHEM_ROOT` で始める。
- 初回の実機確認項目は全データでの分割数、オフラインでの7レプリカと学習器の同時起動、画像付き LoRA の変換・再読込、VRAM、校正値、6世代の完走、独立評価での改善。小型 CPU モデルや模擬サーバーの試験だけでは保証できない。

## 実測例を使った CPU 動作確認

[ChEMBL の公開データ API](https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services) から ChEMBL 37 の時点で、[LogD・A](https://www.ebi.ac.uk/chembl/api/data/activity.json?standard_type=LogD&standard_relation=%3D&assay_type=A&limit=250&only=assay_chembl_id,document_chembl_id,standard_type,standard_value,standard_units,canonical_smiles,data_validity_comment,potential_duplicate,standard_relation)、[LogD・P](https://www.ebi.ac.uk/chembl/api/data/activity.json?standard_type=LogD&standard_relation=%3D&assay_type=P&limit=350&only=assay_chembl_id,document_chembl_id,assay_type,standard_type,standard_value,standard_units,canonical_smiles,data_validity_comment,potential_duplicate,standard_relation)、[溶解度・AとP](https://www.ebi.ac.uk/chembl/api/data/activity.json?standard_type=Solubility&standard_relation=%3D&assay_type__in=A,P&limit=500&only=assay_chembl_id,document_chembl_id,assay_type,standard_type,standard_value,standard_units,canonical_smiles,data_validity_comment,potential_duplicate,standard_relation) の先頭ページを取得した。API のデータと順序は更新されうる。3ファイルをこの順で指定すれば、外部通信なしで確認できる。プロセッサを省略するとトークン計数以外を実施する。

```bash
python -m scripts.medchem_sample_check logd-a.json logd-p.json solubility.json --processor /path/to/local/Inkling-2-Mini --curriculum
```

入力は順に89、350、500行。等号などの条件を確認した後、26文献 ID に由来する43系列に各32問を生成した。1,376問すべてで画像を照合し、参照解を満点、空オブジェクトを0点と判定した。Inkling 2 Mini の公式プロセッサで、画像・問題・参照解を連結した最長系列は1,832トークン。多目的比較172問のうち32問が実測2項目、140問が実測1項目とサイズの比較だった。局所ペア86問のうち、該当する別構造が存在したのは34問だった。

`--curriculum` は16以上の独立出典を確保できる場合の追加試験。模擬応答で両配分を6世代実行し、`mock_curriculum` に出典ごとの形式数の分布と、単元別の出題・選別件数を出す。[集計結果と制約](medchem-curriculum.md)を参照。

この標本は API で取得できた系列を繰り返し使う動作試験である。文献誌の絞り込み、DOI 統合、骨格分離を施す本試験とは標本が異なる。入力、教師データ、結果ファイルを本線に流用しない。全量での出典確保や、実機での性能向上は未確認。
