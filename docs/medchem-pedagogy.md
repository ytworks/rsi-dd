# 医薬化学のカリキュラムで何を順に学ぶか

MedChem-Local-v3 の目標は、評価用に取り分けた文献の構造図と測定表から、条件を踏まえた判断を一度の解答で返せることにある。ここでは[出題と採点](MEDCHEM.md)の8形式・20題材に対応する**学習順の仮説**を示す。表の順序は、苦手な課題のどこに立ち戻るかを考える手掛かりである。初期から応用問題も解き、基礎ができていても転移に失敗する場合を見つける。[前提技能の定義](../rsi/medchem/syllabus.py)は関連する基礎の優先度を上げるために使い、応用の練習機会を残す。

## 学習の道筋

| 先に確かめること | 次に組み合わせる課題 | つまずいたときに切り分ける点 |
|---|---|---|
| 図を転記する `transcription`、順序の異なる記録を照合する `identity` | 部分図の復元 `reassembly`、局所ペアと観測差の照合 `local_pairs` | 図の取り違え、結合位置、立体表記、該当なしの判断を分ける。原子数が同じでも結合位置が違えば同一構造とは限らない |
| 根拠行と差の向きを選ぶ `observation` | 独立した2組で向きが揃うかを確かめる `cross_check` | 行の選択と引き算の順序を確認する。2組が同方向でも因果までは断定できない |
| 差の範囲 `measurement_bounds`、片側の限界 `reporting_limits`、測定量・条件の一致 `comparability` | 条件差と打ち切りが混在する `censored_comparability` | まず比較できる行を決める。次に等号を許すかを確認し、厳密な大小が決まらない場合は判断を保留する |
| 対数と倍率の換算 `log_fold`、酸と塩基の区別 `ionization` | pH による分布の変化 `log_distribution`、別系統の単位換算と一次消失 `pk_decay` | 測定行の選択、対数の符号、単位、仮想モデルの前提を分ける。薬物動態の計算に酸塩基の習得を必須としない |
| 難易度0で値を開示したときの順位 `ordering` と条件集合 `subset` | 測定値とサイズの比較 `measured_vs_size`、2つの実測項目での比較 `paired_endpoints` | 同点、指標ごとの方向、行を取り除いた後の再判定を点検する。サイズは図に由来する独立の指標である |
| 境界を超えるかの予測 `classification` と数値予測 `estimation` を早期から併行する | 一部の値を伏せた順位と条件集合に移し、別の文献で再確認する | 数値の予測誤差と、値が分かれば解ける選択規則の誤りを分ける。表示値の中央値から得た基準点と比較する |

### 誤答の分析例

現行のスケジューラは単元ごとの得点を使う。以下の個々の誤りの原因を自動で診断する機能はない。たとえば、同じ量・条件で基準値が 1.2 のとき、`> 1.2` と `≥ 1.2` の両方を「高い」と答えたら、厳密な大小と同値の可能性を区別する練習を優先する。別の系列で条件が欠落した行を混ぜれば、数値の比較に進んでよいかも問える。条件が異なる理由と、値の範囲が重なったために大小を決められない理由は別々に採点できる。[測定問題の判定規則](medchem-evidence.md)に従う。

逆に、対数差を倍率に直せても未知値の予測が弱い場合、換算練習を増やしても予測に効くかは分からない。[定量問題](medchem-physchem.md)の成績、`families.prediction.primary_credit` と `diagnostics.median_prediction_credit` の差、`diagnostics.blind_forecast` を区別する。最後の2つの診断は本線終了後の確認専用で、学習中の出題配分に戻さない。

## 教育研究から採った考え方

| 設計の根拠と確認範囲 | この実験で試すこと |
|---|---|
| [文科省の薬学教育モデル・コア・カリキュラム](https://www.mext.go.jp/content/20230227-mxt_igaku-100000058_01.pdf) の C-2-1、C-2-2、C-3、C-4-3 と [AACP の到達目標](https://www.aacp.org/sites/default/files/2023-11/CAPE2013SupplementalOutcomesPharmaceuticalSciences.pdf) §4.1 は、分析の信頼性、構造、物性、体内動態を関連付ける。EFMC が公開した [Ganellin による UCL の教育事例](https://www.efmc.info/data/1545379028Educating_Chemists_for_Medicinal_Chemistry.pdf) 表2では pKa と構造差の分析を同じ授業群で扱う | 図の照合と数値解釈を並行し、両者を必要とする設問に進む。ここで扱うのは既報の物性の解釈と明示した仮想条件に限る |
| [マンチェスター大学の授業報告](https://www.ceebl.manchester.ac.uk/projects/casestudies/14.pdf) pp. 2–4 は比較する物性を選ぶ演習、[Belani らの薬化学教育研究](https://www.mdpi.com/2226-4787/13/5/126) の方法・抄録は構造分析の翌週に別構造で確かめる演習を記す。後者の成績との関連は観察結果である | 正解した概念を別の出典で再確認する。異なる指標を併記したときに選択と根拠が一致するかを見る |
| [Graulich・Lieber の有機化学教育に関する論考](https://www.frontiersin.org/journals/education/articles/10.3389/feduc.2024.1374793/full) §§1–2 は事例間の対比を重視する。[Rohrer らの数学授業の無作為化比較試験](https://gwern.net/doc/psychology/spaced-repetition/2019-rohrer.pdf) の抄録・序論と [Brunmair・Richter のメタ分析](https://pubmed.ncbi.nlm.nih.gov/31556629/) の抄録から、交互練習の効果は教材によって異なる | 表記の似た logP と logD、比較不能と判断保留など、使う規則を見分ける必要がある課題を混ぜる。形式ごとに効果を見る |
| [Karpicke・Bauernschmidt の間隔を変えた想起実験](https://learninglab.psych.purdue.edu/downloads/2011/2011_Karpicke_Bauernschmidt_JEPLMC.pdf) の抄録・序論では間隔を広げ続ける方式の優越は示されていない。[Butler の転移実験](https://andymatuschak.org/files/Butler%20-%202010%20-%20Repeated%20Testing%20Produces%20Superior%20Transfer%20of%20Learning%20Relative%20to%20Repeated.pdf) の抄録・序論と [Butler らの事例を変えた4実験](https://pubmed.ncbi.nlm.nih.gov/29265856/) の抄録は、学んだ内容を別の問題に適用する過程を検討した | 同じ入力での即時再考と、世代を隔てて類題に初回回答する力を分けて観察する。既習項目の復習にも新しい系列を使う |

[Renkl・Atkinson の論考の抄録](https://www.tandfonline.com/doi/abs/10.1207/S15326985EP3801_3) は、解答例を読む段階から自力で解く段階へ徐々に移す方法を提案している。今回は解答例の手順を一部ずつ隠す実験をそのまま移植せず、検証に失敗した場合だけ方法を短く示し、後半では外す。初回の解答と評価時には一度も示さない。

これらは人を対象とした教育設計・研究である。世代間隔、出題比率、重み更新後の効果を直接決める証拠はない。ある順序の効果を検証するなら、初期重み・出典群・問題数・推論上限・学習予算を合わせ、順序や復習配分だけを変えて比較する。複数の戦略が同時に変わる META 全体の比較からは、個別の教育手法の寄与を特定できない。[機械学習研究と比較実験案](medchem-curriculum-research.md)に検証方法をまとめた。
