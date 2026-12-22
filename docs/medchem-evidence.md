# 測定結果からどこまで言えるか

[出題器と採点器](../rsi/medchem/evidence.py) は、測定の定義が揃っているか、報告値が片側の限界しか示さないか、差の符号まで断言できるかを問う。[データ抽出](../rsi/medchem/data.py) は同一アッセイ・同一項目・同一単位の等号付き記録を使う。**区間、打ち切り記号、比較用の条件欄は、すべて問題用の仮定**と英語の問題文に明記する。元論文の測定誤差、実験条件、検出限界の推定には使えない。論文本文や教科書の例題は入力にも教師データにも加えない。

## 判定の例

架空の同一尺度で基準値が 1.2 の場合、報告が `> 1.2` なら必ず高い。`>= 1.2` では同値も許されるため、厳密な大小は保留する。さらに一方が logD、もう一方が中性種の logP なら、数値を比べる前に測定量の違いを指摘する。この判定は、表示された報告だけに基づき、換算も補完もせず直接比較できるかを調べる規則である。

| 集計名 | 何を判定するか | 採点 |
|---|---|---|
| `measurement_bounds` | 閉区間 A = [a, b]、B = [c, d] に対し、表示尺度のまま A − B の範囲 [a − d, b − c] を求める | 下限・上限・引く順の根拠 ID・確実な大小を各 1/4。数値は正解に対する相対誤差 0.1% 以内。ゼロは完全一致 |
| `reporting_limits` | 等号や不等号で表した各報告を基準値と比べる | 高い、低い、同値、判定保留のいずれか。報告 ID ごとの一致率 |
| `comparability` | 略称と同義表現を認識し、測定量の違い・条件差・記載欠落を区別する | 比較できない理由を指摘し、比較できる報告にのみ大小を答える。報告 ID ごとの一致率 |
| `censored_comparability` | 条件を照合した後、比較可能な報告の不等号から断言できる範囲を絞る | 条件の判定を優先し、各報告に一つの結論を対応させる。報告 ID ごとの一致率 |

単位の違い、回答キーの過不足、監査対象 ID の欠落や追加は 0 点。区間は元の数値を含むように作り、両端が接する場合も許す。全組合せが可能と仮定し、差の範囲が [0, 0] のときだけ同値と断言する。統計的有意差、信頼区間の重なり、臨床的な優劣は問わない。問題間で ID と表示順を入れ替える。[独立テスト](../tests/medchem/test_evidence.py) は表示した文面から区間の四隅、不等号の許容値、logD と logP の区別を再計算する。

## 根拠と読んだ範囲

以下は公開された章の該当箇所、原著の本文・表または抄録を確認した記録である。出題比率や配点はこのベンチの設計判断である。

| 資料と確認箇所 | 出題への反映 |
|---|---|
| Davis・Leeson [The Handbook of Medicinal Chemistry 第1章 序論・物性表](https://books.rsc.org/books/edited-volume/2061/chapter/6376976/Physicochemical-Properties)、IUPAC Gold Book の [partition ratio](https://goldbook.iupac.org/terms/view/P04440) と [distribution ratio](https://goldbook.iupac.org/terms/view/D01817) の定義 | 化学種を指定した分配と全形態の分布を区別。logD では pH、logP では溶媒対の一致を確認する |
| [Assay Guidance Manual の報告指針](https://www.ncbi.nlm.nih.gov/sites/books/NBK550206/) の数値・誤差の記載、[ChEMBL 登録ガイドの範囲値](https://chembl.gitbook.io/chembl-data-deposition-guide/file-structure/field-names-and-data-types-minimal-data-submission/activity.tsv/when-to-use-value-and-text_value)、[ChEMBL のデータ品質論文の表1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4607714/) | 報告範囲、単位、対象行、測定条件を分けて扱う。未記録の条件を補わない |
| [Enhancing Uncertainty Quantification in Drug Discovery with Censored Regression Labels](https://arxiv.org/html/2409.04313v1) の打ち切り定義・表1、[Quantifying sources of uncertainty in drug discovery predictions](https://arxiv.org/abs/2105.09474) の抄録 | 左右の打ち切りを区別し、値が一意に決まらないときの判定保留を正解にする。予測分布を推定する課題は含めない |
| [Kinetic versus thermodynamic solubility](https://pubmed.ncbi.nlm.nih.gov/22885099/) の比較結果と [Wiki-pS0 研究の誤差要因](https://pmc.ncbi.nlm.nih.gov/articles/PMC8915599/) | Solubility と LogS の設問では速度論的な値と平衡値、測定時の pH を区別する |
| [Assay Guidance Manual の ADME・PK 章](https://www.ncbi.nlm.nih.gov/sites/books/NBK326710/?report=reader) のタンパク結合・クリアランスの記述、[見かけの固有クリアランスの研究](https://pubmed.ncbi.nlm.nih.gov/11560877/) の抄録 | PPB と Fu の結合側・非結合側、CLint の見かけ値と非結合基準を分ける。種の異なる値を直接比較しない |
| [Caco-2 の測定間変動](https://pubmed.ncbi.nlm.nih.gov/21105755/) と [双方向透過測定の解釈](https://pubmed.ncbi.nlm.nih.gov/39669004/) の抄録 | Papp では方向が逆の記録、見かけと受動透過の量の混同を区別する |
| [Volumes of distribution](https://pubmed.ncbi.nlm.nih.gov/15601439/)、[Vβ と Vss の差](https://pubmed.ncbi.nlm.nih.gov/15614832/)、[分布相と終末相を分けて報告した原著](https://pubmed.ncbi.nlm.nih.gov/7400276/) の抄録 | Vdss の定常状態と終末相、T1/2 の分布相と終末相を明示する。元の T1/2 がどの相かはこの仕組みでは確定しない |

実データに由来する打ち切り報告での検証、条件欄の原著との照合、専門家間の採点一致率は未測定である。本設問だけで構造読解や自由記述の科学的妥当性は評価できない。
