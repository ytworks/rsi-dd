# MedChem-Local の設計を支える文献と評価上の限界

この評価で問うのは、既報の構造・測定値を照合し、明記された条件の下で結論と根拠を返せるかである。測定条件が不明な場合もある。個々の化合物の優劣、作用機序、臨床での有用性までを正解とする根拠はない。

このページの参考資料は、論文・総説・プレプリントの該当節を参照した **本文** 11件、出版社が公開した教科書・専門書の該当箇所を参照した **章** 8件、著者 **抄録** までの確認にとどめた研究13件、仕様・実装資料4件である。全巻の通読や本文の学習データへの収録は行っていない。文献の知見と、ここで選んだ出題規則・閾値・診断案を区別する。

## 公式評価との対応

[MedChemBench 原論文](https://cdn.openai.com/pdf/09c4ec60-a32e-4652-837b-1811368a3bb0/medchembench-paper.pdf)（本文 pp. 3–9、19）には、実務上の問いを分ける7分類と、解答を採点する4成分がある。99問中48問が候補の総合選択、26問が局所構造変化に関する予測である。各問の配点を正規化してから問題間で平均する。Table 3 に示された構成比を新しい各問に一律適用する根拠はない。

ローカル版では4成分の内訳を保持しながら、各成分で複数の問い方を用意する。自由記述の科学的説明を人や外部モデルが判定する部分は、根拠行、比較可能性、反例や判断保留を検査できる範囲に限定する。公式の7分類全体や、文献の発見順に沿った意思決定の再現性は主張しない。

## 何を問うか

| 論点 | 確認した資料 | 設計への反映 |
|---|---|---|
| 複数条件の衝突 | 章 [Kerns・Di, Drug-like Properties 第1章](https://booksite.elsevier.com/samplechapters/9780123695208/Sample_Chapters/02~Chapter_1.pdf)、[Dorwald, Lead Optimization for Medicinal Chemists §1.1](https://www.wiley-vch.de/books/sample/352733226X_c01.pdf)、[Smith, When and How to Apply ADMET Principles §§1.1–1.3](https://catalogimages.wiley.com/images/db/pdf/9781118149768.excerpt.pdf) | 単一の測定値を大きくすれば常によいという仮定を置かない。症例ごとに比較基準を提示し、基準と観測値を分ける。 |
| 評価軸と判断の感度 | 本文 [Fromer・Coley, Pareto front と Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9982302/)。抄録 [Segall ほか、基準への感度](https://pubmed.ncbi.nlm.nih.gov/26901568/)、[Sosnina ほか、記述子実装の影響](https://pubmed.ncbi.nlm.nih.gov/29689160/) | [tradeoff.py](../rsi/medchem/tradeoff.py) では同点を保った非劣解集合、指定行を支配する行、行を除いた後の再判定を照合する。参照値を固定し、母集団を変えた影響だけを問う。 |
| 経験則の適用範囲 | 抄録 [Bickerton ほか、QED](https://pubmed.ncbi.nlm.nih.gov/22270643/)、[Soares ほか、経口薬での経験則の検討](https://pubmed.ncbi.nlm.nih.gov/37550251/)。章 [Schnider, The Medicinal Chemist’s Guide to Solving ADMET Challenges §1.1](https://books.rsc.org/books/edited-volume/779/chapter/426943/Overview-of-Strategies-for-Solving-ADMET) | QED や単一の物性閾値を薬としての合否に変換しない。第2の実測項目が揃わない場合に用いる重原子数は図由来のサイズ指標と明記し、実測2項目の課題と分ける。 |
| 同一物と局所変化 | 本文 [Tyrchan・Evertsson、MMP の定義と限界](https://spj.science.org/doi/10.1016/j.csbj.2016.12.003)。抄録 [Papadatos ほか、周辺構造の影響](https://pubmed.ncbi.nlm.nih.gov/20873842/)。実装資料 [mmpdb](https://github.com/rdkit/mmpdb) | [analogue.py](../rsi/medchem/analogue.py) では原子数差が一致するだけのペアを除き、共通コア、結合箇所、立体の復元を要求する。単一切断、側鎖の重原子数が1〜6かつ全体の3分の1以下という制約は本評価の部分集合の定義である。 |
| 図と表の照合 | 本文 [ChemTable](https://arxiv.org/pdf/2506.11375)、[MolRecBench-Wild](https://arxiv.org/pdf/2605.05832)（いずれもプレプリント） | 構造図の表示順、記録の順、SMILES の走査順を切り離す。RDKit による再描画での成績から、雑誌の図版や複雑な誌面を直接読めるとは判断しない。 |
| 中性種と全化学種、環境依存性 | 章 [The Handbook of Medicinal Chemistry §§1.2–1.3](https://books.rsc.org/books/edited-volume/2061/chapter/6376976/Physicochemical-Properties)、[Testa ほか、分子構造と物性](https://application.wiley-vch.de/books/sample/3527317554_c01.pdf)、[Karlgren ほか、物性とクリアランス §1.1](https://books.rsc.org/books/edited-volume/1092/chapter/910517/How-Physicochemical-Properties-of-Drugs-Affect) | [physchem.py](../rsi/medchem/physchem.py) では実測の対数値と線形値を区別する。仮想モデルの解離定数・分布容積などは図の化合物の測定値に含めない。 |
| 報告精度と比較の可否 | 章 [Practical Statistics for the Analytical Scientist §1.2](https://books.rsc.org/books/monograph/1968/chapter/2923298/Introduction-Choosing-the-Correct-Statistics)。抄録 [UNGAP の溶解度データ品質に関する合意](https://pubmed.ncbi.nlm.nih.gov/34662708/)、[Solubility Challenge 再検討](https://pubmed.ncbi.nlm.nih.gov/31042031/) | [evidence.py](../rsi/medchem/evidence.py) では仮に開示された区間や条件から大小関係を断定できるかを問う。問題用の区間を原著の測定誤差や信頼区間として扱わない。 |

## 何を独立な証拠と数えるか

- **測定系列。** [ChEMBL のデータ品質管理](https://link.springer.com/article/10.1007/s10822-015-9860-5)（本文）と [PharmaBench](https://pubmed.ncbi.nlm.nih.gov/39256394/)（抄録）は測定条件の取り扱いを検討している。[data.py](../rsi/medchem/data.py) では各系列を出典、アッセイ、項目、単位で分ける。別の実測項目を併記する場合は同じ出典内で立体を含む構造が全行揃う場合に限り、測定条件が揃うとは仮定しない。
- **化合物の同一性。** [ChEMBL の構造標準化](https://link.springer.com/article/10.1186/s13321-020-00456-1)（本文）と [InChI Trust の仕様解説](https://www.inchi-trust.org/technical-faq/) に基づき、分割間の重複排除には結合情報を表す InChIKey 先頭ブロックを使う。立体・同位体を含む解答照合には異性体情報を保持した構造表現を使う。この2段階を混同すると、異性体が同じ測定行に誤って結合されうる。
- **骨格をまたぐ近縁性。** 本文 [Wallach・Heifets](https://arxiv.org/pdf/1706.06619)、[Guo ほか](https://arxiv.org/pdf/2406.00873)、[Truong ほか、分割法の比較](https://www.nature.com/articles/s44386-026-00105-x) は、近傍への依存や骨格分割の限界を論じる。分割の割当てと重複排除の順序を独立にする。監査用には評価系列ごとに、公開3分割の全化合物との最大 [Tanimoto 類似度](https://www.rdkit.org/docs/source/rdkit.DataStructs.cDataStructs.html) を計算する。[Morgan 指紋](https://www.rdkit.org/docs/source/rdkit.Chem.rdFingerprintGenerator.html) の半径2、2048ビット、立体情報なしはこの実験の設定である。最大値は系列中の1組でも高くなり、全体の類似性や漏洩を単独で証明しない。
- **測定ばらつきと件数。** 抄録 [Palmer ほか](https://pubmed.ncbi.nlm.nih.gov/24919008/) と [Zhao ほか](https://pubmed.ncbi.nlm.nih.gov/39267585/) では、データ品質・件数が溶解度予測へ与える影響は評価条件により異なる。既報値への完全一致と倍率誤差の部分点を併記し、未知の連続値を厳密に当てる問題と、与えた条件から数値を計算する問題を別々に点検する。
- **汎化の範囲。** [SIMPD](https://pubmed.ncbi.nlm.nih.gov/38082357/)、[Aleksić ほか](https://pubmed.ncbi.nlm.nih.gov/34473408/)、[Walter ほか](https://pubmed.ncbi.nlm.nih.gov/38973777/)（抄録）および [ADMET 予測の信頼性評価](https://link.springer.com/article/10.1186/s13321-026-01217-2)（本文）から、出典分割、時系列分割、測定項目別の難しさを区別する。同一問題の反復生成は独立出典数に加えない。本分割では将来の文献への外挿や事前学習中の文献接触を判定できない。

## 最終評価の診断と次回の監査案

[評価器](../rsi/medchem/evaluation.py) は最終評価で、提示行の中央値に基づく数値・分類予測、局所ペアの正解が空集合となる割合、出題内容別・構造類似度別の集計を返す。中央値は予測成分の得点と比べ、立体構造の転記を含む総合点とは比較しない。空集合の割合はペアの列挙欄だけを常に空としたときの正答率に相当する。実測2項目の出典が少なければ、サイズ記述子を使った課題の改善を実測2項目への汎化として報告しない。

追加実験の候補は、同じ実測値・構造のまま行 ID と図の順序を一貫して交換し、回答を元の ID に戻して得点差を測ることである。原問と変換後の問を同じ出典に対応付け、独立出典数を水増ししない。
