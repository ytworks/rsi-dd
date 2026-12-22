# 物性と薬物動態を数値で読み解く

[出題・採点コード](../rsi/medchem/physchem.py) の全問で、同一アッセイの2行から、指定した向きの倍率を常用対数で答える。次に設問の条件で行を選び、その行に対応する計算を行う。測定値は ChEMBL 由来で、計算用の酸・塩基や体内動態のパラメーターは問題文に明記した架空の教材である。実在する図中の化合物に仮の物性値を付けない。この技能の得点で、未知化合物の物性や実際の体内動態を予測できるとは判断しない。

| 集計名 | 問う内容 | 典型的な誤り |
|---|---|---|
| `log_fold` | 2行の差を元の量の倍率に直し、指定倍率以内か判定する | 対数値同士を割る、増減の向きを逆にする |
| `ionization` | 一価の弱酸か弱塩基を選び、2つの pH の非イオン形分率を比較する | 塩基の共役酸の pKa に酸と同じ符号を使う |
| `log_distribution` | 最初の pH での logD から中性種の logP を逆算し、別の pH での logD を求める | 中性種の分配と全化学種の分布を混同する |
| `pk_decay` | 全身クリアランスと見かけの分布容積から、半減期と一定時間後の濃度比を求める | mL/min と L/h を混同する、固有クリアランスをそのまま使う |

## 採点式と根拠

**尺度。** 表示値が同じ単位の線形量なら `log10(Xa) − log10(Xb)`、同一基準の常用対数表示なら表示値の差を使う。LogP、LogD、LogS に関しては問題内で対数の基準が同じと明示する。たとえば LogD が 0.8 と −1.2 なら答えは +2 で、元の量は100倍になる。大きな値が良いという判断は含めない。

**酸塩基平衡。** [McMurry『Organic Chemistry』20.3 節](https://openstax.org/books/organic-chemistry/pages/20-3-biological-acids-and-the-henderson-hasselbalch-equation) の酸解離式と、[OpenStax『Chemistry 2e』14.6 節](https://openstax.org/books/chemistry-2e/pages/14-6-buffers) の共役酸・塩基対の扱いに従った。非イオン形分率を `f = 1/(1 + 10^d)` とすると、弱酸では `d = pH − pKa`、弱塩基では `d = pKa − pH` となる。pH と pKa が一致する場合はどちらも 0.5 である。[SAMPL6 の pKa 予測比較の抄録と図の説明](https://pubmed.ncbi.nlm.nih.gov/33394238/) は、多価の系で微視的な状態と巨視的な解離を区別する重要性を示している。ここでは滴定可能な部位を1つに限定する。

**分配と分布。** [SAMPL5 原著の Theory of distribution coefficients 節](https://pmc.ncbi.nlm.nih.gov/articles/PMC5209288/) と [SAMPL6 分配係数測定論文の抄録](https://pubmed.ncbi.nlm.nih.gov/31858363/) から、対象化学種、溶媒対、pH を区別した。前者のシクロヘキサン系の数値をオクタノール系に流用しない。[Harvey『Analytical Chemistry 2.1』7.7 節の式 7.11](https://chem.libretexts.org/Bookshelves/Analytical_Chemistry/Analytical_Chemistry_2.1_by_David_Harvey/Analytical_Chemistry_2.1_%28Harvey%29/07%3A_Obtaining_and_Preparing_Samples_for_Analysis/7.07%3A_Liquid-Liquid_Extractions) を参考に、有機相へ移るのが中性種だけで、その分配係数が一定という条件を明示した。このとき `D = P × f` なので `logP = logD₁ − log10(f₁)`、`logD₂ = logP + log10(f₂)` で照合できる。

**薬物動態。** [Merck Manual の薬物動態パラメーター表](https://www.merckmanuals.com/professional/clinical-pharmacology/pharmacokinetics/overview-of-pharmacokinetics) と [Volume of Distribution in Drug Design の抄録](https://pubmed.ncbi.nlm.nih.gov/25799158/) を参照した。全身クリアランスを `CL`（mL/min）、分布容積を `V`（L）とすると `k = 0.06 × CL / V`（毎時）、半減期は `ln(2) / k`（時間）、t 時間後の濃度比は `exp(−kt)` である。[生理学的薬物動態モデルにおける終末相の研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC9589903/) の抄録と二コンパートメントモデルの公開抜粋も踏まえ、既知の一定容積・追加流入なし・一次消失の一コンパートメントに問題を限定する。実測の CLint や Vdss から臨床値を推定する設問は設けていない。

## 誤答の扱いと再現試験

各キーを等配点にする。行の選択を誤った場合、選択に依存する教材の計算には点を与えず、独立した倍率計算には部分点を残す。対数は符号一致かつ絶対誤差 0.005 以内で、正解がゼロならゼロだけ認める。他の計算は相対誤差 1% 以内で、分率は 0 と 1 の間に限る。閾値は採点上の許容誤差であり、測定精度を示す値ではない。

[単体試験](../tests/medchem/test_physchem.py) は出題テキストの pH、pKa、時間、単位を読み取り、独立した計算で解答を再現する。酸・塩基の両方、pH の上昇と低下、同値、負の対数、ゼロ、真偽値と数値の混同も検査する。

```bash
python -m pytest -q tests/medchem/test_physchem.py
```
