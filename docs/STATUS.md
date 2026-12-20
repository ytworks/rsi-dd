# 検証状況

## MedChem 8 GPU 追加分

[専用の実行手順](MEDCHEM.md) を参照。PR #1 の上で、CPU の小型 Inkling による画像付き SFT・OPSD の重み更新、公式のローカルプロセッサによる画像展開、模擬サーバーでの6世代・中断復帰・固定対照・評価隔離を検査した。[8 GPU 実機の記録](medchem-hardware-20261220.md)には、ChEMBL 37 全量での独立5,364出典の分割、実際の Inkling 2 Mini の画像付き SFT・OPSD と配信の測定値を掲載した。6世代の完走、独立評価での改善、戦略進化の効果は未確認。公式 MedChemBench との直接比較はできない。

## 以下は汎用構成の過去の検証記録

何が実モデルで動くと確認済みで、何がテストだけかの一覧。基準はコミット `d8e66da`（2026-12-05。レビュー #1 への対応 `055dbd0`・`3f6f80d`・`45cec26`・`d8e66da` を含む）のコード。レビュー #1 の対応で入った機能は、どれも実モデルでは一度も動かしていない。
根拠は [compat.md](compat.md)（実機の計測記録）、コミットメッセージ、データ置き場に残る実行記録（`/mnt/nvme/rsi-dd/runs/`、`/mnt/nvme/rsi-dd/pipeline/`）。ベンチマークの得点はここには載せない。

## 凡例

| 区分 | 意味 |
|---|---|
| 実モデルで確認済み | 実際の重みと GPU（または実機）で動かし、記録が残っている |
| 実サーバーで一部確認 | 実機で一部の経路だけ動かした。残りは単体テスト |
| 単体テストのみ（実モデル未実行） | GPU 不要のテスト（代役のモデル・サーバー・docker、小さな CPU モデル）でだけ動かした |

「単体テストのみ」は実モデルで動くことを意味しない。初めて実モデルで動かすときに不具合が出る前提で扱うこと。

## フェーズの完了条件（PLAN §9）

当初の成果物は実装前の計画書（PLAN §12 の1）だった。この PR は計画書と Phase 0〜7 の実装を同梱している。**実装はどのフェーズにもあるが、完了条件をすべて満たしたフェーズはない。** 実モデルで端から端まで通したのは極小の SFT 世代1回だけで、候補は棄却された。複数世代にわたる能力の向上と、改善戦略の進化（メタ制御）の効果は、どちらも示されていない。

| Phase | 完了条件（PLAN §9） | 状況 | 根拠 |
|---|---|---|---|
| 0 互換性の実測 | compat.md に全項目の可否と実測値。推論・学習の各1経路が確定。不可の項目は代替を決定 | 一部達成 | 推論経路（digest 固定の vLLM nightly、TP1、アダプタの動的ロード）と学習経路（Unsloth の 16-bit LoRA、attention のみ）は確定。不可だった項目（マージ後の配信、NVFP4 の書き出し、expert を含む LoRA の配信）は「アダプタのまま配信」で代替。τ は実測（短い出力で約4,000 tok/s、長い出力で1,500〜1,900、アダプタ経由・本番の同時数・出力 8,192 で 1,424〜1,621）、パス別ロジットも取得済み。未実施：SGLang、AUP 本文、Terminal-Bench の採点方式、DSpark の有無、同時512本で崩れる原因、長い系列での学習 VRAM と `t_step`、expert LoRA の変換（compat.md「未実施」） |
| 1 基盤 | E0 完了。red-team テスト全通過。同一 seed 再実行の分散が記録済み | 一部達成 | red-team（`tests/redteam/`）は Linux の dev コンテナの `make test` で通る（レビューの macOS 実行では bubblewrap が無く2件停止）。E0 は初回ベースライン1回だけ（198問 × seed 3、信頼区間なし。compat.md「ベースライン」。出力上限 16,000 で、いまの E0 の定義（gate と同じ `inference.standard` の上限、自己修正とツール使用の群）では未実行）。同一 seed の一致は逐次実行でだけ確認し、再実行のばらつき（昇格判定の雑音幅）は未測定 |
| 2 MVP（1世代） | 無人で1世代が完走し、昇格／棄却が自動で決まる。E1・E2 完了。中断からの再開テスト通過 | 一部達成 | 極小の SFT 世代（`shake1`：提案16回、学習例5件、3ステップ）がホストのドライバ経由で無人で完走し、自動で棄却（compat.md「通し動作確認」）。再開は代役での結合テスト（`tests/integration/test_crash_resume.py`）と、`shake1` での完了済みステージのスキップ。E1・E2 は未実行（E2 の試行 `runs/pilot_e2a` は収集の途中で止まっている） |
| 3 蒸留 | E3・E4・E5 完了。採用する損失を決定 | 未達成 | OPSD、SD-Zero の2相（`srt`）、ループ自己蒸留、GRPO は実装済み。OPSD とループ自己蒸留の学習コード単体は実モデルで動作（compat.md、`runs/loop_sd_smoke`）。ラウンド制をドライバ経由で通したことはなく、E3〜E5 は未実行。損失の既定 `sft` は比較で選んだものではない。E3・E4 の群を同じ問題で比べる共通評価、OPSD の教師の同期（E4）、1回の更新ごとの損失の正規化は、単体テストだけ。計画の `merge_quantize`（マージ → 再量子化）は配信できないため実装せず、アダプタのまま配信する |
| 4 カリキュラムと選別 | E6・E7 完了。選別コスト ≤ 20% を実測で確認 | 未達成 | 問題の型（`bugfix`、`logic_z3`、`math_sympy`、`tool_use`、`lean`）、提案者の学習、勾配アライメント選別は実装済みで、代役でのテストのみ（`lean` は Lean が無く問題を出さない）。勾配選別のライブラリは実重みと合成データで計測した（`runs/select_bench`）が、TRAIN の中では未実行。20% の上限はコードで強制するが実測はない。E6・E7 は未実行 |
| 5 多世代 | E8 完了。ロールバックの演習に成功 | 未達成 | 系譜ループ、ロールバック、sealed 評価は実装済みで、代役と `--dry-run` でのみ動作。実モデルで回したのは世代0だけで、世代1以降も昇格した世代もない。**複数世代の能力向上は示されていない**。`I(g)` は未測定。ロールバックの演習は未実施 |
| 6 Meta | E9 完了。Controller が評価領域に書けないことを red-team で確認 | 一部達成（red-team のみ） | red-team（`tests/redteam/test_redteam_meta.py`、`test_redteam_eval.py`）は、許可外の戦略の提案と、評価の保護領域の読み書きが拒否されることを GPU なしで確認。メタ試行は `--dry-run` と代役のみ。E9 は未実行で、**戦略の進化の効果は示されていない** |
| 7 編集 | E10 完了 | 未達成 | 自己編集は小さな CPU モデルと台本どおりの返答でのみ試験。E10 は未実行 |

E8・E9 の測定と判定については、レビュー #1 の指摘（E9 の第0分岐の比較、欠けた分岐や seed のある成功判定、E8 の最終チェックポイント M_6 の参照）に対するコードの変更が入った：分岐点は既定で g = 1〜6（g = 0 は同条件の対照で判定に入らない）、計画した分岐点と seed を `l2/<測定>/plan.json` に先に記録し、揃うまで判定は `incomplete`、`gen:G` は未開始の世代でも直前の世代の結果から解決される。E8・E9 は正式な実験になり、評価ボックスと評価専用のレプリカが無いと始まらない。いずれも代役でのテストだけで、実モデルでは一度も動かしていない。

レビュー #1 の2つ目の優先事項（独立評価と同一推論予算）に対しても、コードとテストだけが入った：E2・E3・E4・E6・E7・ablation も正式な実験になり、群どうしは全群の後の共通評価（全候補が決まった後に引く共通の問題、同じ推論 seed、実験の標準推論、ベースモデルを含む）で比べる。正解率・API 呼び出し数・総生成トークン・所要時間の4指標を同じ問題と推論条件で報告する経路（共通評価、多ターンのスイート、`rsi.eval.compare generation`）はあるが、実モデルで報告したことはない。SELECT は提案者の例も含めて学習が読むものすべてをベンチマークと照合するようになり、E0 は gate と同じ出力上限を使う。

レビュー #2（2026-12-05〜06）の対応は、指示 1/2 の最初の受け入れ単位（下）を除いて、コードとテスト（偽モデル、代役のサーバー・docker、例の2プロファイルの合成データ）だけで、実モデルでは動かしていない：

- 指示 1/2（設定で対象を選べる特化型 LLM）：領域プロファイルと取り込み、ANALYZE〜配信の全ステージでのプロファイルの使用（技能の最低枠、領域の除外索引、反復上限・技能の枠・保持例の混合、`train_dev`／`meta_dev` での選択、DAPT→SFT の別群、評価パッケージを対象ベンチマークとする判定と必須 suite、共通評価と Level 2 の領域 suite、アダプタの結び付けと別領域の拒否、代表課題の再現）。docs/DOMAINS.md「9.」。**最初の受け入れ単位（1設定 → 自己出題 → 検証 → SFT → M0 との領域での独立比較 → 配信・復元）は実モデルで一度通した**（2026-12-05、run `acc-ja`、下の「受け入れ試験 acc-ja」）。例のデータは必須の証拠に遠く及ばないので判定は insufficient_evidence（昇格なし）で、領域の比較は3問で何も言えない。**領域の精度向上は示されていない。**
- 指示 2/2（GPU 時間を減らす）：実費の精算と実験の台帳、学習前の段の共有（E3 で seed あたり7回→2回）、共通評価の初回応答の共有、生徒の適応サンプリング・教師の早期終了と段ごとの効率・長すぎる例の把握、損失を変えない forward の削減、META の successive halving と実測予算での採用、検出力からの評価の大きさと実行前の全工程の見積もり、4枚の計測スクリプト。docs/ARCHITECTURE.md「16.5」。**最初の費用比較は小規模に実機で行った**（下の「最初の費用比較 COST」）：学習前の段の共有と GRPO の使用行だけの旧 logprob は採用条件を満たし、適応 Student／Teacher は満たさなかった。4枚の実測は compat.md「4枚の実測」：アダプタ経由・本番の同時数・出力 8,192 で1枚 1,424〜1,621 tok/s（見積もりは 1,900 → 1,500 に直し、既定の大きさの1世代は約165 GPU 時間、E2 は約2,192）。

### 実機での動作確認（最小サイズ、4枚構成、2026-12-06）

コードの経路を実モデル・実サーバーで1回ずつ通すための確認で、精度は見ない。各経路を、データが通る最小の大きさ（提案 8 回、生徒 2 標本、出力上限 4,096、gate 2 問/領域・seed 1、オンポリシー 2 ラウンド × 50 ステップ）で流した。学習前の段が同じものは `--fork-from` で引き継いだ。構成は 4 枚の標準（レプリカ GPU 0〜2＋学習 GPU 3）、評価ボックスを使うものは正式構成（GPU 0〜1＋評価専用 GPU 2＋学習 GPU 3）、Track B は生徒 GPU 0〜1（1 パス）＋教師 GPU 2（3 パス）＋学習 GPU 3。

| 経路 | run | 結果 | 見つけて直したこと |
|---|---|---|---|
| 1 世代の全段（azr、SFT、BUILD、EVAL、PROMOTE、META） | v-base | 通過（6 分） | |
| 学習前の段の引継ぎ（fork） | v-srt ほか 6 つ | 通過 | |
| 損失 srt | v-srt | 通過 | |
| opsd（教師ロジットのキャッシュ、教師の同期、JSD） | v-opsd | 1 回目失敗 → 通過 | 出力上限まで伸びた rollout が学習長を超えると全部捨てられ、ラウンドが空になった（`no rollouts left`）。学習長に切り詰めるようにした（OPSD・ループ自己蒸留） |
| sft_then_opsd（privileged_reasoning、ラウンド間の probe、最良ラウンドの選択） | v-sto | 通過 | |
| srt_then_opsd | v-srto | 通過 | |
| grpo（報酬が揃ったラウンドの省略） | v-grpo | 通過 | |
| 提案者の学習 | v-prop | 通過 | |
| 教師 L4（探索）、学習例の目標 any | v-sel | 通過 | |
| 勾配アライメント選別 | v-sel2 | 通過（勾配 74 GPU 秒） | v-sel では選別の予算（学習見積もりの 20 %）が 9 秒で勾配を計算せずに戻った。`train.params.est_gpu_s` で予算を与えて確認 |
| 診断用セット（ANALYZE） | v-diag | 通過 | |
| 5 つの問題の型（azr・bugfix・logic_z3・math_sympy・tool_use） | lin4 | 通過 | tool_use の提案は 20 件中 13 件がモデル自身の誤り（`re` の import 忘れなど）で除外。検証側の不具合ではない |
| ツール使用のエピソードでの学習（提示したツール、モデルの全ターン、ツール結果を除いた損失） | lin4 | 通過（世代 0・1 で 7・8 件を学習、除外 0） | |
| 系譜 2〜3 世代（前世代の記録を読む ANALYZE、未解決プールの持ち越し、問題の型ごとの難易度の自動調整、過去の gate の問題を除いた gate） | v-lin、lin4 | 通過 | |
| ロールバック | v-lin | 「戻す先の昇格がない」で正しく拒否 | 昇格した世代がないので、戻す経路そのものは未確認 |
| 評価ボックスへの公開ベンチマークの取り込み | v3-import-bench | 失敗 → 通過 | 学習側の鍵付き索引（所有者だけが読める `near_filter.key`）まで写そうとして失敗。箱は学習しないので写さない |
| 評価ボックスの gate（公開ベンチマークの拒否権、自分のベンチマーク `use: main`） | v-box | 通過 | ベンチマークが箱に無いと箱が理由と手順を示して拒否する（正しい挙動）ことも確認 |
| 評価ボックスの gate（対象領域、insufficient_evidence） | v-boxd | 通過 | |
| sealed 評価（使用回数の管理） | v-sealed | 通過（使用 1/4） | |
| 正式な実験（preflight、各群の箱での gate、箱での共通評価：standard・revision・tool_use、台帳） | SMOKE | 通過（5 コマンド、失敗 0） | |
| 領域の取り込み（箱と手元） | – | 修正 | 同じデータでも箱への取り込みと手元への取り込みでデータ版が変わった（ハッシュに送り先が入っていた）。そのため箱にだけ取り込んだ後の手元評価の run は対象なしで gate を回し、PROMOTE で失敗していた。送り先をハッシュから外し、手元に評価パッケージが無いときは世代の最初に止めて手順を示す |
| 第 2 領域 struct_convert（struct_transform 型） | v-struct、v-struct2 | 選別 0 件で止まる | 難易度 0.9 でも生徒が全 22 問を全標本で解く（p_S = 1）ので学習例ができない。この型の SELECT・TRAIN は未確認（出題の強さの問題で、コードの経路の失敗ではない） |
| Track B（パス数の検証つき配信、各段、ループ自己蒸留、教師パス数での EVAL） | v-trackb | 通過 | 教師が L2 で全問を解き、L5（パス数増）と LoopCD に届かなかった |
| Track B の L5（パス数増） | v-trackb2 | 通過（7 問中 6 問が L5 へ、3 問を L5 で解決） | L1 だけの教師と難易度 0.95 で L5 に回した。LoopCD は課題ごとのトークン予算（8,000）を L1・L5 が使い切り、走らなかった |
| LoopCD（TEACH の最後、学習イメージでの生成、dev での検証） | v-trackb7 | 通過 | 未解決の 7 問すべてに L5 の 3 回目として LoopCD の解答が付いた。キャッシュなし（`none`）は出力 256 トークン × 7 問で約 20 分、1,024 トークンでは 1 時間を超えた（`per_pass` は下の行）。出力上限 128 では 1 回の下限 256 トークンに届かず黙って省かれる（v-trackb6） |
| 4 枚の時分割構成（GPU 0〜3 がレプリカ、TRAIN の間だけ GPU 3 を止めて学習、BUILD の前に戻す） | v-tshare | 通過 | |
| LoopCD のキャッシュ `per_pass` | v-trackb4 | **実モデルで不一致**（安全検査が拒否） | キャッシュから出した 1 パスのロジットが、キャッシュなしの forward と 0.95 違った（許容 0.25、生成 16 トークン目）。検査が正しく止め、TEACH は失敗として記録された。`per_pass` はこの checkpoint では使えない（既定の `none` は正しいが、出力長の 2 乗で遅い：出力上限 4,096 では 1 時間以上） |
| DAPT → SFT（ja_procedures の学習用文書 3 件） | v-dapt2 | 通過 | 1 回目は上の「領域の取り込み」の不具合で PROMOTE が失敗 |
| META の試行（計画、試行の準備・実行・集計、失敗した試行の自動の除外） | v-meta2 | 通過（途中で停止） | 戦略空間の下限（提案 250 回、教師予算 20,000）未満の戦略では探索しない（v-meta）。生徒の例が足りない試行が「一時停止」のまま残り、運用者を待った → 最後の SELECT が足りなければ `--until SELECT` でも insufficient_experiences で終わるように直した。無作為探索の試行が GRPO 652 ステップ（数時間）を引いたので止め、世代予算を小さくして v-meta3 で再確認 |
| Level 2a（自己改善量）、2b（改善者としての能力） | v-l2a、v-l2b | 通過 | |
| Level 2c（分岐点試験） | v-l2c | 進化・世代 0 の分岐は通過、無作為探索の分岐は拒否 | 系譜の戦略が戦略空間の外（提案 8 回）。拒否の文言が下限だけで何をすればよいか言わなかったので直した |
| 勾配なしの自己編集（E10：review、extract、propose、build、grade、decide） | v-sw3 | 通過（4 分、2 候補を採点し 1 つを採用） | v-sw（既定の大きさ）は grade に 40 分かかるので止め、v-sw2 は提案の出力上限 8,000 で編集プログラムが作れなかった。grade と review を 1 問/テンプレート・seed 1 にして確認 |
| META の判定（試行の予算の強制、失敗した試行だけのときの判定） | v-meta3 | 通過 | 3 試行とも予算（182 GPU 秒）超過か例不足で失敗し、「現行の試行が失敗、比べる相手なし」で現行戦略を維持 |
| META の判定（successive halving の 2 段目、実測費用での採否） | v-meta4 | 通過（27 分） | 試行を世代の 30 % にして、1 段目の 3 試行から現行とモデル提案の 2 つが 2 段目へ。「最良の挑戦者 41.5、現行 41.5、安い経路の下限 −8.5 pp が −1 を超えない」で現行を維持 |

実機で通していない経路：昇格に至る世代と、それに続くもの（ロールバック、昇格した親からの継続学習、最良祖先を含む 3 モデルの評価。昇格には本当の改善が要り、判定の閾値はコードで固定）、struct_transform 型の例での SELECT・TRAIN（例ができない）、Level 2c の無作為探索の分岐（戦略空間の中の系譜が要る）、`--restart-servers` の代替経路、アダプタの sealed 評価（ベースだけ確認）。

### 受け入れ試験 acc-ja（指示 1/2 の最初の受け入れ単位、2026-12-05）

`scripts/run_generation.sh --gen 0 --run acc-ja --set domain=ja_procedures --set benchmark_eval.gate.insufficient=continue --gate-items 20 --n-proposals 64 --n-attempts 4 --min-experiences 4 --b-max-tokens 16000 --train-gpu 7`（Inkling 2 Mini、レプリカ GPU 0〜3、学習 GPU 7）。途中で見つかった不具合を直してから `--allow-drift` で続けたので、ANALYZE〜SELECT round 0 はコミット 157bbe2、round 1 以降はその後のコード。

| 段 | 結果 |
|---|---|
| PROPOSE round 0 | 64 呼び出し → 有効 16。lookup_step は全件「答が根拠にない」で除外（「4番目」のような順序の答）。abstain・version_diff は素材なし |
| （修正） | 順序の答は引用が同じ番号の手順で始まれば受理（`derived:ordinal`）。abstain は open book ならどの文書からも出題。round 1 の後、abstain の提案文を「答えられる質問と根拠を書く（根拠は後で消す）」に変更（round 1 では 10 件中 7 件が根拠なしの提案だった。変更後は未実行） |
| SELECT round 0 | 候補 6 → 選別 3（必要 4）→ PROPOSE に戻る。ここで `--until SELECT` を繰り返すと完了済みの不足 SELECT で毎回止まる不具合が出て、修正 |
| round 1 | PROPOSE 64 → 有効 26（deadline 14、lookup_step 8、required_docs 4、abstain 0、version_diff 素材なし：改版のある唯一の文書 proc-001 が評価用の役割にある）。STUDENT 28 問 × 4。TEACH 18 問中 17 を解く。SELECT 候補 23 → 選別 9 |
| TRAIN | SFT（attention の LoRA、rank 16）9 例・9 ステップ、172 GPU 秒。`binding.json` は ja_procedures（profile d5fe8489…、データ版 f66fc1ce…）に結び付く。配信イメージが null だった（コンテナに `VLLM_IMAGE` が無い）のを修正 |
| BUILD | 参照課題（train_dev の 11 問、seed 1）で候補 0.909 |
| EVAL / PROMOTE | 手続き生成 gate 120 問 × seed 3：候補 0.644、親 0.642。領域の評価パッケージは gate 役割が 3 問（必要 180 問・20 クラスタ）なので、判定を変えられない領域の問題は評価せず、**insufficient_evidence で昇格なし** |
| M0 との比較（`rsi.eval.compare generation --gen 0`） | 領域：3 問 × seed 3、M0 6/9、候補 5/9（差 −11 pp、片側下限 −33 pp）。標準（各領域 20 問）：0.639 → 0.656（差 +1.8 pp、下限 −1.4 pp）。どちらも差は示せない |
| 配信・復元（`rsi.serve.reproduce --ckpt cand:0`） | アダプタを全レプリカから外してファイルから載せ直し、参照課題に答え直した。判定の一致 0.82（正→誤 2、誤→正 0、偶然とした p = 0.25）で、再現の判定は可。同じ seed でも出力は一致しない（1件ずつで 11 問中 2 問、同時で 0 問。compat.md）ので、固定の一致率 0.9 の判定は正しく戻したアダプタも落としていた。判定の入れ替わりの検定に変えた |

### 最初の費用比較 COST（指示 2/2、2026-12-05）

`configs/experiments/cost/COST.yaml`（正式でない小規模実験、`RSI_CODE_VERSION=cost-6a1f60b` で全群同じコード、seed 0、ja_procedures、提案 64 回、生徒 8 標本、選別の下限 4、gate 10 問/領域）。採用条件は実行前に実験ファイルに書いた：GPU 時間が下がり、領域の解決率の下限が対照比 −5 pp より上、汎用（standard suite）の下限が −2 pp より上。領域の評価項目は 3 問しかないので、領域の品質側は判定できない（表の値は参考）。共通評価は全候補とベースを同じ問題（standard 5 領域 × 20 問、領域 3 問、推論 seed 3）で比べた。GPU 時間は実験台帳（`rsi experiment-ledger … report`）。

| 条件 | 総 GPU 時間 | 内訳（GPU 秒：PROPOSE / STUDENT / TEACH / TRAIN / BUILD / EVAL） | TEACH（対象 → 解決、新たな検証済み例） | 選別 | 損失に入ったトークン | 領域（3問×3seed） | 汎用 standard（対照比の差と片側下限） | 1解決あたり API 回数 / 出力トークン（standard） |
|---|---|---|---|---|---|---|---|---|
| fixed（対照：8 標本、固定の教師予算） | 0.591 | 135 / 117 / 568 / 224（うち OOM で落ちた 63）/ 112 / 971 | 25 → 24、16 | 11 | 46,461 | 5/9 | 0.628 | 1.59 / 7,523 |
| adaptive（2→4→8 標本、検証済み2件で教師を省く、未解決に2倍の予算） | 0.522（−12 %） | 127 / 98 / 467 / 124 / 101 / 964 | 12 → 7、7 | 5 | 17,424 | 5/9 | 0.608（−1.8 pp、下限 −5.5） | 1.64 / 7,617 |
| fixed-shared（対照の ANALYZE..SELECT を引き継ぐ） | 0.351 | – / – / – / 170 / 115 / 977 | （引継ぎ） | 11 | 46,461 | 5/9 | 0.628（差 0：対照と同一のアダプタ） | 1.59 / 7,523 |
| fixed-unshared（同じ条件を計算し直す） | 0.543 | 133 / 116 / 496 / 131 / 107 / 972 | 16 → 11、4 | 7 | 18,783 | 6/9 | 0.625（−0.3 pp、下限 −3.9） | 1.60 / 7,560 |
| ベース（M0） | – | – | – | – | – | 6/9 | 0.603 | 1.66 / 7,768 |

- **学習前の段の共有：採用**。同じ条件の2つ目の群は 0.543 → 0.351 GPU 時間（−35 %）。引き継いだ群の TRAIN は対照とバイト単位で同じアダプタ（同じ served hash）を作るので、品質は対照と同一。計算し直した群は、同じ seed・設定でも PROPOSE の有効問題が 27 → 19 に変わる（標本化は再現しない、compat.md）ので、「同じ条件の計算し直し」自体が別のデータになる。
- **適応 Student／Teacher：不採用（この規模の証拠では）**。GPU 時間は 12 % 下がったが、汎用の下限 −5.5 pp が事前の幅 −2 pp を割り、教師に回る課題（25 → 12）・新たな検証済み例（16 → 7）・損失に入ったトークン（46k → 17k）が大きく減った。2 標本とも通った課題をそこで「解けた」として止めるので、8 標本なら不安定と分かった課題が学習から落ちる。`skip_when_verified` は一度も発動しなかった（2件通った課題はすべて p_S = 1 で教師に回らない）。PROPOSE の差（有効 27 と 21）も効いており、1 seed では切り分けられない。
- **GRPO の旧 logprob を使う行だけ：採用**（`scripts/bench_trainers.py --configs grpo_ref,grpo_old_logps_all`、GPU 7、256 rollout × 4,096 トークン、5 ステップ × 蓄積 8）。旧 logprob 167 秒 → 26 秒（256 行 → 使う 40 行）、プロセス全体 350 秒 → 230 秒（−34 %）、最初の更新の損失と勾配の差は 0。
- この実験で見つけて直した不具合：SFT の既定（バッチ 4、全語彙のヘッド）が 3,792 トークンの例 4 つでメモリ不足（既定で 1 マイクロバッチ 8,192 トークンまでに）；教師の修正（L3）を、検証器の指摘に答えた推論ごと素の課題への答として学習していた（修正した会話のまま、最後の答だけを学習するように）；掲示版の写し（全角数字・「下さい」）が残っていて、保留が正解の課題が実は答えられた（表記違いの写しも同じ根拠とみなす）；台帳の「検証済み学習トークン」が常に 0。最後の3つは COST の各群の実行後に直したので、上の表はその前のコード。受け入れ試験 acc-ja の候補も、修正前のコードで選んだ例で学習している。

## 1. 機能ごとの状況

### 基盤

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| vLLM による配信（RTX PRO 6000 Blackwell、GPU 1枚に1レプリカ） | 実モデルで確認済み | compat.md「推論」。起動、effort の名前指定、logprobs、ツール呼び出し、逐次実行での同一 seed 再現、スループット |
| 4レプリカ同時起動（GPU 0〜3） | 実モデルで確認済み | compat.md。8枚の機械で、学習は GPU 7 |
| 4枚構成（`.env` の `INFER_GPUS=0,1,2`・`TRAIN_GPU=3`：レプリカ3つ＋学習1枚）、その時分割（`INFER_GPUS=0,1,2,3`・`TRAIN_GPU=3`）、正式な実験用（`INFER_GPUS=0,1`・`EVAL_GPUS=2`・`TRAIN_GPU=3`） | 単体テストのみ（実モデル未実行）。**dry-run だけで確認** | 下の「4枚構成の確認範囲」 |
| 起動中のレプリカへのアダプタのロード／アンロード | 実モデルで確認済み | compat.md「アダプタの動的ロードとスループット」 |
| Unsloth での LoRA 学習（QLoRA、16-bit） | 実モデルで確認済み | compat.md「学習」 |
| attention だけの LoRA の SFT と自己蒸留（OPSD、reverse KL）の学習コード単体 | 実モデルで確認済み | compat.md「学習コード…の実地確認」。同じ seed でアダプタがバイト一致 |
| アダプタの名前変換と NVFP4 ベース上での配信 | 実モデルで確認済み | compat.md「学習 → 配信の経路」 |
| サンドボックス（bubblewrap）と red-team テスト | 実モデルで確認済み（GPU 不要の実機確認） | compat.md、`tests/redteam/` |
| 評価ボックスのファイル隔離（別 uid、mode 700） | 実モデルで確認済み（GPU 不要の実機確認） | `/mnt/nvme/rsi-dd/evalbox/private` が uid 64020・mode 700 |
| 記録ストア、状態機械、再開、予算、系譜 | 実サーバーで一部確認 | 下の通し動作確認で使われた（コンテナ切り替えと完了済みステージのスキップを含む）。ドリフト・中断位置ごとの再開・ロールバックは単体・結合テスト |
| 予算の精算（応答ごとに attempt ID で1回だけ、上限を超えても台帳に書いてから停止。台帳に無い保存済みの応答は再利用時に計上。ステージの予算は同じ実行の再実行・往復を含む。評価ボックスの消費は gate ごとに1回） | 単体テストのみ（実モデル未実行） | `tests/unit/test_pipeline_budget_settle.py`、`test_pipeline_evaluate_isolated.py`（コミット `3f6f80d`）。通し動作確認より後に入った |

### 1世代（Track A）

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| SFT を使う1世代をホストのドライバ経由で最後まで（ANALYZE → PROPOSE → STUDENT → TEACH → VERIFY → SELECT → GPU 上の TRAIN → 動的ロードの BUILD → EVAL → PROMOTE → META） | 実モデルで確認済み | compat.md「通し動作確認」。`scripts/runs/shake.sh shake1`、約15分。極小（提案16回 → 問題30件、学習例5件、SFT 3ステップ）で、判定は想定どおり棄却。配管の確認であり、モデルの質については何も言えない |
| PROPOSE〜SELECT、学習を省いた BUILD〜META | 実サーバーで一部確認 | `scripts/smoke_pipeline.sh`（run `smoke-a`、`smoke-b`）。コミット `83c6455` |
| 実用的な大きさの世代 | 実サーバーで一部確認 | `scripts/runs/g0a.sh`（提案300回）は PROPOSE を終え、STUDENT の途中で止めた記録だけ。既定の大きさ（提案4000回、gate 各領域6000問）は未実行 |
| 世代1以降（親のアダプタからの継続学習、3つ目のアダプタを含む評価） | 単体テストのみ（実モデル未実行） | 実モデルで回したのは世代0だけ |
| 昇格（`promoted`）に至る世代 | 単体テストのみ（実モデル未実行） | 実モデルでの判定は棄却だけ |
| 教師 L2（多サンプル）・L3（自己修正） | 実サーバーで一部確認 | 通し動作確認の TEACH で使用。段ごとの効果（E1）は未測定 |
| 教師 L4（検証器誘導探索） | 単体テストのみ（実モデル未実行） | |
| 教師の開始段の適応選択、未解決プール、難易度の自動調整 | 単体テストのみ（実モデル未実行） | 前世代の記録が要るので、世代0だけでは働かない |
| 問題の型 `azr` | 実サーバーで一部確認 | 通し動作確認で使用 |
| 問題の型 `bugfix`・`logic_z3`・`math_sympy`・`tool_use` | 単体テストのみ（実モデル未実行） | 検証器とサンドボックスは実物、モデルは代役 |
| 問題の型 `lean` | 単体テストのみ（実モデル未実行） | 偽の `lean` 実行ファイルでだけ試験。Lean はこのマシンに無い |
| 検証器の偽陽性検査と再検証（VERIFY） | 実サーバーで一部確認 | 通し動作確認で実行 |
| SELECT のベンチマーク近似重複フィルタ、学習例の目標 `any` | 単体テストのみ（実モデル未実行） | 通し動作確認の後に入った |
| SELECT のベンチマーク照合を、学習が読むものすべて（解答者の例・retain 集合・提案者の例、推論過程とツールのターンを含む）に1回で | 単体テストのみ（実モデル未実行） | `tests/unit/test_pipeline_select.py`（コミット `3f6f80d`）。レビューで再現された「解答者側で落とした文字列が `proposer_examples.jsonl` に残る」ケースを含む |
| ツール使用のエピソードで、前のターンを推論過程つきで送り返し、各ターンのダイジェストを記録する。SELECT（`sft`・`srt` の例）とオンポリシーのラウンドは、組み立て直したエピソードをダイジェストと照合し、合わないものを除く | 単体テストのみ（実モデル未実行） | `tests/unit/test_family_tool_use.py`、`test_pipeline_train_tools.py`、`test_train_data.py`（コミット `055dbd0`）。送り返した推論過程を vLLM の Inkling の描画が保つことは、実サーバーへの要求では確かめていない |
| `tool_use.max_tool_calls` を標準推論の上限より優先 | 単体テストのみ（実モデル未実行） | コミット `055dbd0` |
| 1回の更新ごとの損失の正規化（SFT・`srt`・OPSD・ループ自己蒸留・GRPO） | 単体テストのみ（実モデル未実行） | `tests/unit/test_train_accum.py`。torch が要る train イメージ用の CPU テストで、dev コンテナの `make test` では飛ばされる |
| OPSD の教師の同期（`teacher_sync_steps`） | 単体テストのみ（実モデル未実行） | `tests/unit/test_teacher_sync.py`（コミット `45cec26`） |
| 診断用セット（ANALYZE、`diagnostic`） | 単体テストのみ（実モデル未実行） | |
| 勾配アライメント選別 | 実サーバーで一部確認 | ライブラリ単体を実重み・GPU・合成データで計測した記録がある（`runs/select_bench`、同じ seed で再現）。TRAIN の中での実行は単体テストのみ |
| オンポリシーのラウンド（`opsd`・`sft_then_opsd`・`srt_then_opsd`）をドライバ経由で（dev と train の往復、途中評価、最良ラウンドの選択） | 単体テストのみ（実モデル未実行） | OPSD の学習コード単体は上のとおり実モデルで確認済み |
| OPSD の JSD オプション | 単体テストのみ（実モデル未実行） | CPU のみ（コミット `b52ea8f`） |
| GRPO | 単体テストのみ（実モデル未実行） | 小さな CPU モジュールのみ |
| 自己修正学習（`srt`） | 単体テストのみ（実モデル未実行） | |
| 教師ロジットのキャッシュ（`teacher_cache`） | 単体テストのみ（実モデル未実行） | |
| 提案者の学習（`train_proposer`） | 単体テストのみ（実モデル未実行） | |
| ツール使用のエピソードでの学習（全損失） | 単体テストのみ（実モデル未実行） | 学習用の整形が実際のチャットテンプレートとそのマスクに一致することは train イメージのテストで照合済み。学習自体は代役と CPU のみ |
| `--restart-servers` の代替経路 | 単体テストのみ（実モデル未実行） | |

### 評価と昇格

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| 手続き生成の gate での対比較と昇格判定（隔離なし） | 実モデルで確認済み | 通し動作確認の EVAL / PROMOTE（棄却） |
| 過去の gate の問題を除いた gate の生成 | 単体テストのみ（実モデル未実行） | 世代1以降で初めて働く |
| 隔離した gate の通し（候補の受け入れ検査、秘密鍵つき seed、箱での判定、状態機械への取り込み） | 単体テストのみ（実モデル未実行） | ドライバから箱を呼ぶ部分は偽の docker を使った結合テストのみ |
| sealed 評価（使用回数の管理を含む） | 単体テストのみ（実モデル未実行） | |
| 公開ベンチマークの拒否権 | 単体テストのみ（実モデル未実行） | 同梱の公開ベンチマーク用アダプタ自体は、ベースモデルで各20問程度を流した記録がある（`runs/public_bench/smoke_base_gate20`） |
| 自分のベンチマークの登録・検証・役割分割（`scripts/add_benchmark.py`） | 単体テストのみ（実モデル未実行） | 登録と検証はモデルを呼ばない。実データでの登録は未実施 |
| 自分のベンチマークによる能力分析・出題ヒント（ANALYZE / PROPOSE） | 単体テストのみ（実モデル未実行） | 代役のみ（コミット `22a1dff`） |
| 自分のベンチマークの gate 役割での判定（main / veto / report）と sealed 役割 | 単体テストのみ（実モデル未実行） | 同上。評価ボックス内での実行も代役のみ |
| 能力尺度（Rasch）、Level 2 の解析 | 単体テストのみ（実モデル未実行） | |
| ベース以外の全アダプタ（候補・親・最良祖先）の `served_hash` 照合（隔離なしは gate を引く前と評価の後、箱では受け入れ時） | 単体テストのみ（実モデル未実行） | `tests/unit/test_pipeline_evaluate_isolated.py`（コミット `3f6f80d`） |
| gate の報告の平均 API 呼び出し数と平均所要時間（隔離なし） | 単体テストのみ（実モデル未実行） | `tests/unit/test_pipeline_evaluate_summary.py` |
| sealed の使用の定義（`definition.json`）と、条件の違う再実行の拒否（使用回数は消費しない） | 単体テストのみ（実モデル未実行） | `tests/unit/test_eval_sealed.py`（コミット `3f6f80d`）。sealed 評価そのものが実モデル未実行 |
| 実験の共通評価（`rsi.eval.compare experiment`、`scripts/experiments/common_eval.sh`、評価ボックスでの変種 `box`／`fetch`） | 単体テストのみ（実モデル未実行） | `tests/unit/test_eval_compare.py`（コミット `45cec26`、代役のサーバー）。`rsi experiment E3 --list`／`--common-eval` と `scripts/run_experiment.sh E3 --common-eval --dry-run` の表示は dev コンテナで確認（2026-12-05）。共通評価を最後まで実行したことはない |
| 多ターンの評価スイート（`revision`、`tool_use`）と `ItemResult` の `n_api_calls`／`n_tool_calls`、1世代の比較（`rsi.eval.compare generation`） | 単体テストのみ（実モデル未実行） | `tests/unit/test_eval_compare.py`。`generation` が候補の無い世代で終了コード 2、隔離した設定で拒否することは dev コンテナで確認（2026-12-05、モデルへの要求なし） |
| 評価の入口の標準推論を1か所から（`scripts/run_eval.py`、`scripts/run_public_bench.py`、E0）と、条件の違う結果ファイルを `compare_runs.py` が対にしないこと | 単体テストのみ（実モデル未実行） | `tests/unit/test_eval_compare.py`（コミット `45cec26`） |

### 多世代とメタ

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| 系譜ループ（`scripts/run_lineage.sh`） | 単体テストのみ（実モデル未実行） | `--dry-run` と代役のステージでのテストのみ |
| ロールバック | 単体テストのみ（実モデル未実行） | |
| メタ試行（計画 → 試行 → 決定） | 単体テストのみ（実モデル未実行） | `scripts/run_meta_trials.sh` は `--dry-run` のみ |
| Level 2 の測定スクリプト（`scripts/experiments/l2_*.sh`） | 単体テストのみ（実モデル未実行） | |
| 実験の定義（`configs/experiments/`） | 単体テストのみ（実モデル未実行） | 全実験の全群が `--list` で実行可能と表示される。実行済みという意味ではない |
| 正式な実験の検査（`rsi/cli.py` の `formal_problems`）と、計画の先頭の `preflight scripts/eval_isolation.sh probe` | 単体テストのみ（実モデル未実行） | `tests/unit/test_formal_experiments.py`、`test_eval_compare.py`。dev コンテナで Python だけ実行（2026-12-05）：正式な実験用の割り当ての URL では E2・E3・E4・E6・E7・E8・E9・ablation の全群が通り、既定の割り当て（評価専用レプリカなし）では世代・系譜の全群が拒否される。`probe` は実行していない |
| メタ試行の `meta_dev` 評価を試行の予算から払い（学習は評価の取り置きを引いた額で）、学習と評価の合計を世代に計上 | 単体テストのみ（実モデル未実行） | `tests/unit/test_pipeline_meta.py`（コミット `45cec26`） |

### Track B と自己編集

| 機能 | 状況 | 根拠・補足 |
|---|---|---|
| varloop の配信（1 / 3 / 5 パス） | 実モデルで確認済み | compat.md「推論予算と精度」 |
| varloop のロード、パス別ロジット、ループ自己蒸留（loop-SD）の学習、学習したアダプタの1パス配信 | 実モデルで確認済み | `rsi/train/loop_sd.py` 冒頭の計測記録、`runs/loop_sd_smoke`（ロードの検査、学習ログ、配信との突き合わせ）。compat.md「未実施（GPUが必要）」の該当項目は ⏳ のままだが、記録上は実施済み |
| Track B の世代ループ（TEACH の L5、TRAIN、BUILD、教師パス数での EVAL、PROMOTE のガード） | 単体テストのみ（実モデル未実行） | `rsi/pipeline/trackb.py` 自身が「実モデル・実サーバーでは未実行」と明記。代役のレプリカとトレーナーでの結合テストのみ |
| Track B の TRAIN の問題選び（STUDENT の出力の問題 ID・試行 ID から。ツールループの途中の要求とツール型の問題を除く） | 単体テストのみ（実モデル未実行） | `tests/unit/test_trackb_pipeline.py`（コミット `055dbd0`） |
| LoopCD（`rsi/serve/loop_runner.py`、`rsi/teacher/loopcd.py`） | 単体テストのみ（実モデル未実行） | 小さな CPU モデルでのみ |
| 自己編集（`rsi/edit/`、`scripts/run_selfwrite.*`） | 単体テストのみ（実モデル未実行） | 小さな CPU モデルと台本どおりの「モデルの返答」で試験 |

### 4枚構成の確認範囲（2026-12-05、レビュー #1 の対応）

GPU はすべて別の検証に使われていたので、コンテナも GPU も使わずに確認した。**4枚の割り当てでレプリカを起動したことも、学習したことも、世代を通したこともない。**

dry-run などで確認したこと：

- `docker compose --env-file .env.example -f docker/compose.yaml`（全プロファイル）の `config -q` が通る。`scripts/runs/layout.sh env` を読み込んだ状態の `config` で、既定の割り当てでは `vllm0〜2` が GPU 0〜2・ポート 8000〜8002、train が GPU 3。`INFER_GPUS=0,1,2,3 TRAIN_GPU=7` では `vllm0〜3` が GPU 0〜3、train が 7。`run_generation.sh` が呼び出しごとに渡す `TRAIN_GPUS` が `TRAIN_GPU` より優先される。
- `make -n` で `serve`、`serve-one`、`health`、`train-shell`、`shake`、`generation`、`lineage`、`stop`、`logs`、`test` のコマンド。`make lineage` が時分割の割り当てを拒否すること。
- `scripts/runs/layout.sh` の `show`／`env`／`check` が、正しい割り当てと誤った割り当て（重複、合わせて5つ以上、時分割で推論1枚、評価用 GPU と学習 GPU の重複、数字でない、`--dedicated` での時分割）を見分けること。正式な実験用の割り当てで `vllm2` が評価専用（`RSI_EVAL_REPLICA_URLS` がポート 8002、`RSI_REPLICA_URLS` が 8000・8001）になること。
- 正式な実験の検査（`rsi/cli.py` の `formal_problems`、dev コンテナで Python だけ実行）：正式な実験用の割り当ての URL では E8・E9 の全群が通り、既定の割り当て（評価専用レプリカなし）では全群が拒否されること。その後、正式な実験になった E2・E3・E4・E6・E7・ablation でも同じ結果を確認した（2026-12-05、ドキュメントの更新時）。
- `scripts/runs/shake.sh --dry-run` を、呼び出しを記録するだけの偽の `docker` を PATH の先頭に置いて実行（コンテナは起動しない）。専用構成：dev の全ステップに3つのレプリカの URL、TRAIN は GPU 3、評価の隔離は「無効」で何もしない。時分割：SELECT までを4つの URL で → `vllm3` の停止 → TRAIN を GPU 3 と残り3つの URL で → `INFER_GPU_3=3` で `vllm3` を起動 → BUILD 以降を4つの URL で。時分割で `--urls`／`--train-gpu`／`--restart-servers` を拒否すること。
- `scripts/serve_trackb.sh up --dry-run`／`down --dry-run`：既定の割り当てで生徒 GPU 0,1・教師 GPU 2 と、それに合う `RSI_REPLICA_URLS`／`RSI_TRACKB_TEACHER_URLS` の表示。`TRAIN_GPU` を含む指定への警告。
- `make test`。

確認していないこと（GPU が要る）：レプリカが `INFER_GPU_<i>` どおりの GPU で起動すること、レプリカ3つと GPU 3 の学習を並べて shake が BUILD・EVAL まで通ること、時分割の停止 → 学習 → 再起動（約7分半）→ 健康の待ち、レプリカ3つでの所要時間とスループット、4枚での Track B、`make serve` と `make shake` そのもの（偽の docker でも実行していない）。予算の EVAL の値は実測のスループットからの計算で、既定の大きさで EVAL を流したことはない（OPERATIONS.md §10.2）。

## 2. 実モデルでこれから動かすもの（推奨順）

前のものが通っていることを次が前提にする順。どれも捨ててよい run 名で始める。

0. **4枚の既定構成で shake**（`make serve` → `make health` → `make shake`）。上の「確認していないこと」のうち、レプリカ3つ＋学習1枚で BUILD・EVAL まで通るかをここで確かめる。時分割を使うなら続けて `INFER_GPUS=0,1,2,3 TRAIN_GPU=3 make shake NAME=shake-ts`。
1. **世代0を実用的な大きさで**（`scripts/runs/g0a.sh` 相当）。経験が十分集まるか、TEACH と EVAL の時間とトークン、予算の仮置き値、`inference.standard.max_tokens` と `train.params.max_seq_len` の釣り合い（長い例は学習から落ちる）を見る。
2. **世代1**。親のアダプタからの継続学習、ANALYZE の持ち越し状態（難易度、開始段の統計、未解決プール）、過去の gate を除いた gate、（昇格していれば）3つ目のアダプタを含む評価が初めて通る。
3. **自分のベンチマーク**。実データで `add_benchmark.py --check-only` → 保存 → まず `use: report` か `veto` で `benchmarks` に書き、ANALYZE の steer 評価と出題ヒント、EVAL の gate 評価が回るかを見る。`use: main` は gate 役割が約2,100問以上あるときだけ（[BENCHMARKS.md](BENCHMARKS.md) §4）。
4. **系譜ループ**（`scripts/run_lineage.sh --gens 2` から）。途中で止めての再実行と、`rsi rollback` の後の続行も一度試す。
5. **評価の隔離を通しで**（`eval.isolation.enabled=true`）。親と候補の両方のアダプタのハッシュ照合も箱の中で初めて通る。続けて sealed を1回（使用回数を1つ消費するので捨ててよい run 名で）。同じ節目を同じ条件で再実行して続きになること、`--limit` を変えた再実行が使用を消費せずに拒否されることもここで見る。
6. **オンポリシーのラウンド**（`loss=opsd`、ラウンド数を小さく）。dev と train の往復、途中評価、ラウンドの選択、1回の更新ごとの損失の正規化（`grad_accum` > 1 で）。次に `divergence=jsd`、`teacher_sync_steps`、`grpo`、`srt`、`srt_then_opsd`。
   続けて**同条件の比較**：隔離しない run で `python -m rsi.eval.compare generation --gen N`（小さな `--items-per-domain`）を1回、2群以上を回した実験で共通評価（`scripts/experiments/common_eval.sh`）を1回。4指標が同じ問題・同じ推論条件で出るかを見る。
7. **勾配アライメント選別を TRAIN の中で**（`gradient_mode=lora`、候補を少なく）。20% 上限のもとでどの方式に落ちるか。
8. **他の問題の型**を1つずつ `families` に足す（`math_sympy`、`logic_z3`、`bugfix`、`tool_use`）。実モデルで提案の妥当率が成り立つかが最初の関門。`tool_use` ではツール使用のエピソードでの学習も確かめる（推論過程つきで送り返したターンを vLLM がそのまま描画するか、ラウンドで組み立て直したエピソードがダイジェストの照合を通るか。`left_out` の件数）。
9. **メタ試行**（`strategy.meta.enabled=true`、`k` と予算を小さく）。計画 → `run_meta_trials.sh` → 決定。
10. **教師 L4、提案者の学習、教師ロジットのキャッシュ、診断用セット**。
11. **Track B の世代ループ**、その後に LoopCD。
12. **自己編集**（`scripts/run_selfwrite.sh --generations 1`）。
13. compat.md に残る未実施項目（並行バッチ下での同一 seed 再現性、同時512本で崩れる原因、DSpark の有無、長い系列での学習 VRAM、expert LoRA の配信）。

## 3. 既知の制限

コードと compat.md で確認したもの。

**学習と配信**

- 学習できるのは attention の LoRA だけ。expert（MoE）を含むアダプタは配信できず、ベースへのマージと再量子化もできない（compat.md）。
- アダプタのランクは系譜の途中で変えられない（`pipeline/train.py`：「changing the rank … is not implemented」）。
- 勾配選別で使う候補の勾配は、ラウンドで別の損失を使うときも常に SFT 損失の勾配（`pipeline/train.py`）。
- `train.params.max_seq_len`（既定 4096）より長い学習例は落ちる。標準推論の出力上限の既定は 8192。

**評価**

- 既定では評価は隔離されていない。gate は dev コンテナで生成・評価され、項目別結果は run の中に置かれる。計画の漏洩対策を成り立たせるには `eval.isolation.enabled` が要る。
- 隔離しても、指定しなければ評価は学習側と同じレプリカを使う。
- 1世代に作る候補は1つ（計画の条件7「複数候補から dev で絞る」は未実装）。
- gate は1問1要求なので、gate の API 呼び出し数は世代間で変わらない。API 呼び出し数の比較は多ターンのスイート（共通評価、`rsi.eval.compare generation`）でだけ出る。`rsi.eval.compare generation` は隔離した run では使えず、隔離時の箱の gate の報告には API 呼び出し数が載らない。
- 共通評価と `rsi.eval.compare generation` は予算の台帳に計上されない。
- 壁時計のガードは信頼区間なしの点推定で、レプリカの混み具合に左右される。
- 系譜ループの sealed 評価は、データ置き場に取得済みの公開ベンチマークがあればその sealed 半分も含める（外すオプションを渡さない）。このマシンの `/mnt/nvme/rsi-dd/bench` には取得済みのデータがある。外し方は [OPERATIONS.md](OPERATIONS.md) §7.9。
- GPQA は取得していない（gated）。

**自分のベンチマーク**

- `--private` で保存したベンチマークは評価ボックス（別 uid）から読めないので、隔離時の gate 評価と sealed 評価に使えない。別 uid で保存したものは ANALYZE の steer 評価にも使えない。いずれも `NotImplementedError` で止まる（`pipeline/evaluate.py`、`eval/sealed.py`、`pipeline/analyze.py`）。
- 環境変数 `RSI_BENCHMARK_PLUGINS` は `run_generation.sh` がコンテナに渡さない。世代ループでは設定キー `benchmark_plugins` を使う。
- `use: main` の gate は `benchmark_eval.gate.max_requests`（既定 20,000、全ベンチマーク・全モデル合計）で間引かれる。seed 3本・3モデルなら約2,200問が上限。

**Track B**

- 評価の隔離と併用できない（教師パス数のガードを外せば可。`pipeline/trackb.py` の `check_supported`）。
- ループ自己蒸留はツールループなしの単発要求だけを使い、ツールを提供する型（`tool_use`）の問題と複数の要求からなる試行は学習に使わない（`pipeline/trackb.py` の `student_stage_samples`）。
- LoopCD のクライアントはツール定義を描画しない（`tools` を渡すと `NotImplementedError`。`rsi/teacher/loopcd.py`）。

**問題の生成**

- `lean` 型は Lean が無いと問題を出さない。このマシンにもイメージにも Lean は入っていない。
- 自作問題の重複は AST 正規化ハッシュとトークン n-gram の Jaccard で測る。計画にあった埋め込み（最終層平均）による重複度は実装していない。ベンチマークとの近似重複も単語 5-gram で、埋め込み近傍は使わない（`rsi/eval/benchmarks/dedup.py`）。
- AZR の参照バッファには、採用されたプログラムが能力境界フィルタの結果に関係なくすべて入る（`pipeline/propose.py`）。

**運用**

- `scripts/run_*.sh` は `.env` の `TRAIN_GPU` を読まず、`--train-gpu` も `RSI_TRAIN_GPU` も無いと学習 GPU を 0（レプリカの GPU）にする。`make` のターゲットと `scripts/runs/*.sh` は割り当てを渡す。直接呼ぶときは先に `eval "$(scripts/runs/layout.sh env)"`。`scripts/run_experiment.sh` の生成コマンドにも `--train-gpu` は付かない（同じく `RSI_TRAIN_GPU`）。
- 時分割の構成（TRAIN の間だけレプリカを1つ止める）は `scripts/runs/generation.sh`（`make generation`、`make shake`）でだけ使える。系譜ループ、メタ試行、実験、Level 2 の測定、自己編集のスクリプトにはその手順が無い。
- 4枚の既定構成には評価専用のレプリカが無く、正式な実験（E2、E3、E4、E6、E7、E8、E9、ablation）は始まらない。正式な実験用の割り当て（`EVAL_GPUS=2`）ではステージ用のレプリカが2つ、評価が1枚になり、既定の gate では EVAL の壁時計が GPU 時間そのもの（173〜259時間）になる（OPERATIONS.md §1.1、§10.2）。
- 評価ボックスとステージは同じ `RSI_MAX_CONCURRENCY` を使う。評価用のレプリカが1つなら、箱が3モデルを流すと1レプリカに 3 × 256 本が集まり、スループットが崩れた 512 本を超える。正式な実験用の割り当てでは 85 に下げる（ステージも遅くなる）。
- `scripts/experiments/pilot_e2.sh` は今も4つのレプリカ（8000〜8003）と学習 GPU 7 を既定にしている（`URLS`／`TRAIN_GPU` で変える）。
- レプリカ1組を同時に使える run は1つ。
- サンドボックスに cgroup は無い。メモリと CPU 時間の上限はプロセス単位で、全体の上限は壁時計だけ。seccomp は x86_64 のみ（`rsi/verify/sandbox.py`）。

**数値がまだ仮のもの**

- `configs/base.yaml` と `configs/strategy/default.yaml` の大きさと予算（出力上限 8192、gate 各領域 6000 問など）は仮置き。予算のうち EVAL（300 GPU 時間）だけは実測のスループットからの計算で決め、世代全体（660）と META（66）をそれに合わせた。既定の gate では EVAL だけで 82〜259 GPU 時間かかり、PLAN の E8・E9 が1世代に見込む 250 GPU 時間と両立しない（OPERATIONS.md §10.2）。E2〜E7 と ablation も実験ファイルが gate の大きさを変えていないので、各群の1 run の EVAL が既定の gate（候補と親で 82〜173 GPU 時間）で走り、例えば E3 の `budget_gpu_hours`（実験全体で 150）を1 run で超えうる。共通評価も既定では1モデルあたり標準の問題を 15,000 回解く（E3 では22モデル、OPERATIONS.md §8.1）。compat.md のベースライン計測では失敗の大半が出力上限での打ち切りだった。
- 選別の重み、ラウンド数、patience の既定値には根拠となる計測がまだ無い。
- 昇格判定の雑音幅（同じ設定の再実行のばらつき、E0）は未測定。並行バッチ下での同一 seed の再現性も未確認。
- effort を上げても正解率が上がらなかった（compat.md）ので、教師の伸び代は多サンプルと自己修正に依存する。その効果（E1）は未測定。

**未確認の外部条件**（compat.md「未実施」）：Inkling 2 Mini の Acceptable Use Policy 本文、Terminal-Bench 2.0 の採点に LLM が要るか、同時512本でスループットが崩れる原因、DSpark の有無の差、expert LoRA を vLLM の形式に変換して配信できるか。

## 4. テスト

| 種類 | 場所 | 内容 |
|---|---|---|
| 単体 | `tests/unit/` | 検証器、スキーマ、統計、各ステージ（代役のモデル）、メタ制御、ベンチマーク、Track B、自己編集など |
| 結合 | `tests/integration/` | 代役のサーバーで状態機械を全ステージ通す、途中で落として再開、ラウンドの往復、自分のベンチマーク、Track B の流れ |
| red-team | `tests/redteam/` | サンドボックス脱出、テスト改変、常に真の比較、評価データへのアクセス、メタ制御からの範囲外設定、編集プログラムの悪用 |

`make test`（並列、約2分）または `make test-serial`（約9分）。2026-12-05（コミット `d8e66da`、この文書の更新時）の `make test` は 2,110 件通過・75 件スキップ（torch が要る `test_train_accum.py` など、dev コンテナで動かないもの）。compat.md の「`make test` ✅ 9件」は初期の記録。
