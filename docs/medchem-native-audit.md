# MedChem 系統の変更監査

対象を Git の初回導入から実装開始直前までに固定した。実験条件は[設計書](medchem-learning-design-v4.md)、測定事実・再発例・検査先は[課題台帳](medchem-issue-register.md)にまとめた。履歴を再現するための関数が存在しても、新規解答に使えるという意味にはならない。

## 37コミットの扱い

| 版 | 変更 | v4の判断と根拠 |
|---|---|---|
| `a5d9022` | Add eight-GPU MedChem self-training and isolated evaluation for Inkling 2 Mini | 維持。8形式へ拡張した評価隔離を継続 |
| `dad308f` | Allocate MedChem rollouts adaptively and compare verified self-revision across generations | 再設計。自己修正への前回答投入を独立試行へ |
| `6ca1755` | Broaden MedChem-Local v3 with evidence audits, property reasoning and held-out diagnostics | 維持。v3公開問題と採点の比較可能性を保持 |
| `696dfa2` | Schedule MedChem practice by prerequisites and retention with a matched uniform comparison | 再設計。前提技能と復習に実投入の不足量を追加 |
| `86a81ea` | Check equivalent Inkling head paths across different CPU matrix sizes on Apple Silicon | 維持。CPUでの同値性検査 |
| `e34f673` | Fix offline Inkling training, improve MedChem sampling and isolate 8-GPU verification | 維持。オフライン初期化と合成テスト |
| `4b20d79` | Record 8-GPU calibration, independent ChEMBL splits and measured MedChem results | 維持。過去の計測と分割の記録 |
| `901e1ad` | Use the full MedChem inference context, train long answers in windows and report each generation | 維持。生成を4096で切らず学習窓を分割 |
| `b4f1220` | Document continuous RSI, shared training audit and MedChem validation plan | 更新。新系統用の手順を別記 |
| `cf359df` | Run continuous MedChem training with durable AdamW, verified self-play and independent evaluation on eight GPUs | 維持。台帳でAdamW・乱数・消費を一括確定 |
| `b56f2ae` | Monitor storage, retire reproducible exports and add independent MedChem cohort and Level 2 analysis tools | 維持。保存と独立評価を分離 |
| `ec984a5` | Reclaim obsolete MedChem checkpoints oldest first while protecting recovery and live evaluations | 維持。使用中の教師・参照も回収対象から除外 |
| `dad2fea` | Restore Inkling reasoning with frozen opening KL and verified native MedChem trajectories | 再設計。開始KLを維持し生成推論全文の模倣を停止 |
| `a0d0b35` | Report actual reasoning supervision by source and measure native thought probabilities | 維持。自己生成数と実際の勾配を区別 |
| `94d15cf` | Record MedChem token attribution and live matched recovery measurements through step 177 | 維持。別世代の調査記録を新系統に移さない |
| `e8a9c9c` | Separate live MedChem students from solver, specialist, teaching and curriculum champions | 維持。最新生徒と確認済み技能教師を分ける |
| `6eb5ba0` | Flush rollout metrics before comparison handoff and document MedChem teacher selection | 維持。比較開始時に進行中の計上を保護 |
| `1a6cb2e` | Preserve MedChem transfer practice, distill independent forecasts and retain specialist teachers across live updates | 再設計。独立予測の同一入力化 |
| `308baa8` | Reserve independent forecast capacity and rehearse retained MedChem teachers across rolling probes | 維持。旧教師復習と独立予測を別集計 |
| `9dca8c8` | Archive every MedChem generation LoRA and publish the best verified adapter to a private Hugging Face repo | 維持。世代末保存。HF公開は実行しない |
| `f0d5f09` | Implement 37 MedChem audit actions across learning, specialist selection, paired trials and recovery | 再設計。個別判定は課題台帳01〜37を参照 |
| `25f688b` | Preserve verified MedChem reasoning and add resumable teacher, curriculum and vision comparisons | 再設計。推論の検証を採点差と原文照合に限定 |
| `b730907` | Fix MedChem training evidence, strategy exposure, trial accounting and evaluation recovery | 維持。戦略の実投入と再開を検査 |
| `2025803` | Verify MedChem reasoning and actual E8 exposure; repair teacher replay, trial budgets and offline reporting | 再設計。旧履歴の復旧と新規の学習を分離 |
| `1a15175` | Apply the full new MedChem policy on main upgrade and verify formatted numeric claims | 廃止。旧本線の自動移行と表記による推論選別 |
| `e760a6f` | Verify wrapped MedChem claims and E8 exposure, finish E10 exports and restore regular assessments | 分離。比較の再開を維持し表記規則は履歴専用 |
| `8ba59ee` | Preserve complete MedChem numbers across styled mantissas, separators and exponents | 分離。装飾数字の解析を新規学習に使用しない |
| `33ca259` | Keep signed bases grouped in styled MedChem powers and check concentration suffixes | 分離。符号と濃度の解析も同じ扱い |
| `84ff90f` | Distinguish styled signed powers from fragments of decimal literals in MedChem traces | 分離。指数表現の解析も同じ扱い |
| `085aa9b` | Resolve signs after MedChem display markup and complete numeric literals are normalized | 保存。前回本線の固定点。文字規則を引き継がない |
| `70450ad` | Train MedChem structure and hidden-value skills jointly on fresh M0 lineages | 再設計。画像課題と数値損失を別教材と訓練専用層へ |
| `7636ef0` | Fix MedChem v3 training mix, teacher routing, diagnostics and resumable experiment integrity | 維持。実担当・比較資産・診断の一致を検査 |
| `f75b923` | Cover delayed legacy observations, explicit unit qualifiers and pre-journal trial recovery | 分離。遅着排除と旧試験の保護を維持 |
| `bff7178` | Verify complete assay unit claims across MedChem reasoning, partial evidence and replay | 分離。単位照合を過去の記録検査に限定 |
| `c35d8e3` | Share MedChem assay validation across supervision paths and reconcile historical evidence counts | 分離。旧件数を新規の採用指標にしない |
| `b21e88c` | Verify structured MedChem forecast evidence and preserve sampled reasoning across replay | 廃止。根拠形式の強制を独立教材に置換 |
| `2d6b7d8` | Distill MedChem reasoning from verified observations and prioritize complementary skills | 再設計。教師の追加情報を除去し同じ入力で異なる重みを比較 |

## 停止後の変更と開始時の作業ツリー

`git diff --numstat 085aa9b 2d6b7d8` の7コミット、67ファイル、追加10,069行、削除347行。作業中だった18ファイルを重ねた。行数のダッシュは作業ツリーのみ。作業中の変更を含めて 78 ファイルを分類した。テストは旧経路を再稼働させずに検査する。最新の実装はこの一覧の範囲外のファイルも含む。

| パス | 追加 / 削除 | 作業中 | 判断と用途 |
|---|---:|---|---|
| `docs/MEDCHEM.md` | 2 / 0 | – | 保存。旧仕様の参照資料。v4手順を優先 |
| `docs/medchem-v2.md` | 2 / 0 | – | 保存。旧仕様の参照資料。v4手順を優先 |
| `docs/medchem-v3-learning.md` | 125 / 0 | – | 保存。旧仕様の参照資料。v4手順を優先 |
| `rsi/continuous/experiments.py` | 61 / 2 | – | 比較条件を固定し実投入を検査 |
| `rsi/continuous/ledger.py` | 39 / 3 | – | 確定時だけ技能残高と参照を更新 |
| `rsi/medchem/balanced_stream.py` | 251 / 0 | – | 初期16枠と実投入後の再配分 |
| `rsi/medchem/blind.py` | 106 / 24 | – | 独力の初答・教師別の独立解答と原文を保存 |
| `rsi/medchem/branch_eval.py` | 53 / 4 | – | 同一条件の開発評価 |
| `rsi/medchem/champion.py` | 83 / 9 | 有 | 全構造成分と技能別教師の選考 |
| `rsi/medchem/dev_diagnostics.py` | 54 / 5 | 有 | 解答時の正解テキスト対照を削除 |
| `rsi/medchem/development_split.py` | 51 / 0 | – | 開発出典の分離 |
| `rsi/medchem/diagnostic_report.py` | 253 / 0 | – | 形式不正と技能別の母数を維持 |
| `rsi/medchem/field_loss.py` | 42 / 8 | – | 出力の並べ替えを廃止し項目位置だけを重み付け |
| `rsi/medchem/forecast.py` | 56 / 10 | – | 追加128の確定と再開 |
| `rsi/medchem/forecast_curriculum.py` | 189 / 0 | – | 候補値のヒントを避け独立教材化 |
| `rsi/medchem/gradient_audit.py` | 138 / 0 | – | 実効更新量と干渉を監査 |
| `rsi/medchem/live.py` | 137 / 16 | – | 旧予約の混入を拒否 |
| `rsi/medchem/model_registry.py` | 26 / 5 | – | 技能別未確定を区別 |
| `rsi/medchem/numeric_loss.py` | 200 / 0 | – | 数値候補を挿入する損失を廃止 |
| `rsi/medchem/online.py` | 53 / 8 | 有 | 独立試行の生成とGPU再配分 |
| `rsi/medchem/partial_evidence.py` | 264 / 0 | – | 旧証跡の読み取りに限定 |
| `rsi/medchem/practice.py` | 105 / 5 | – | 教員の指摘を入力せず独立の基礎問題へ |
| `rsi/medchem/reasoning.py` | 113 / 5 | – | 推論の文体・長さによる評価を廃止 |
| `rsi/medchem/retention_control.py` | 13 / 4 | – | 復習時にも出題条件を再現 |
| `rsi/medchem/session.py` | 246 / 24 | – | 損失ごとに再試行し勾配を復元 |
| `rsi/medchem/shadow.py` | 130 / 12 | – | 同じ親を使い実適用された戦略のみ比較 |
| `rsi/medchem/strategy_experiment.py` | 140 / 0 | – | 学習と評価の乱数を分離 |
| `rsi/medchem/stream.py` | 384 / 55 | 有 | 予約前に原文と生成IDを照合 |
| `rsi/medchem/structure_curriculum.py` | 196 / 0 | – | 画像からグラフを予測 |
| `rsi/medchem/structured_evidence.py` | 359 / 0 | – | 旧記録用。新規に根拠JSONを要求しない |
| `rsi/medchem/syllabus.py` | 24 / 2 | 有 | 出典の周回と習得履歴 |
| `rsi/medchem/teacher.py` | 67 / 6 | – | 教師への前回答・正解・講評の入力を削除 |
| `rsi/medchem/teacher_effect.py` | 313 / 0 | – | 遅着の重複を排除 |
| `rsi/medchem/teaching_effect.py` | 94 / 17 | – | 実配信の担当と比較を一致 |
| `rsi/medchem/trace_objective.py` | 130 / 0 | – | ヒント付き蒸留を削除し比較と同一入力KLに配分 |
| `rsi/medchem/trial_resume.py` | 9 / 2 | – | 入力単位で比較キャッシュを照合 |
| `rsi/medchem/turns.py` | 739 / 80 | – | 生成IDを補完せず履歴解析を隔離 |
| `rsi/medchem/vision_trial.py` | 48 / 5 | 有 | 配信可能性を別測定 |
| `scripts/continuous_audit.py` | 85 / 4 | – | 実使用の集計 |
| `scripts/continuous_cache.py` | 3 / 0 | – | 必要な凍結参照を保持 |
| `scripts/continuous_host.py` | 108 / 5 | – | 旧本線保護と新M0の識別 |
| `scripts/continuous_progress.py` | 188 / 6 | – | 採点進捗と実投入の表示 |
| `scripts/continuous_telemetry.py` | 7 / 4 | – | 供給不足による比較資源返却 |
| `scripts/medchem_branch.py` | 3 / 2 | – | 分岐と本線を分ける |
| `scripts/medchem_compare.py` | 70 / 11 | – | 比較した損失の実投入を確認 |
| `tests/medchem/test_assay_supervision.py` | 200 / 0 | – | 維持。旧履歴の互換性と新規利用の禁止を区別 |
| `tests/medchem/test_branch_eval.py` | 104 / 0 | – | 維持。同一条件の開発評価 |
| `tests/medchem/test_causal_curriculum.py` | 298 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_champion.py` | 164 / 1 | – | 維持。全構造成分と技能別教師の選考 |
| `tests/medchem/test_continuous_audit.py` | 25 / 0 | – | 維持。実使用の集計 |
| `tests/medchem/test_continuous_host.py` | 49 / 0 | – | 維持。旧本線保護と新M0の識別 |
| `tests/medchem/test_joint_policy.py` | 436 / 0 | 有 | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_learning_objectives.py` | 384 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_live.py` | 6 / 1 | – | 維持。旧予約の混入を拒否 |
| `tests/medchem/test_measurement_replay.py` | 332 / 0 | – | 維持。旧履歴の互換性と新規利用の禁止を区別 |
| `tests/medchem/test_measurement_units.py` | 355 / 0 | – | 維持。旧履歴の互換性と新規利用の禁止を区別 |
| `tests/medchem/test_reasoning_kl.py` | 134 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_reasoning_selection.py` | 113 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_retention_control.py` | 29 / 2 | – | 維持。復習時にも出題条件を再現 |
| `tests/medchem/test_shadow.py` | 15 / 0 | – | 維持。同じ親を使い実適用された戦略のみ比較 |
| `tests/medchem/test_stream_admissions.py` | 190 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_structured_evidence.py` | 193 / 0 | – | 維持。旧履歴の互換性と新規利用の禁止を区別 |
| `tests/medchem/test_structured_supervision.py` | 217 / 0 | – | 維持。旧履歴の互換性と新規利用の禁止を区別 |
| `tests/medchem/test_teacher_v3.py` | 569 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_trace_objective.py` | 325 / 0 | – | 維持。ヒント付き蒸留を削除し比較と同一入力KLに配分 |
| `tests/medchem/test_trace_progress.py` | 106 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_verified_experience.py` | 66 / 0 | – | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `rsi/medchem/curriculum.py` | – / – | 有 | 教師入力への追記を廃止 |
| `rsi/medchem/inference.py` | – / – | 有 | 公開された設問と画像のみ転送 |
| `rsi/medchem/runner.py` | – / – | 有 | 旧経路も独立解答に統一 |
| `tests/medchem/test_adapter_pool.py` | – / – | 有 | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_dev_diagnostics.py` | – / – | 有 | 維持。解答時の正解テキスト対照を削除 |
| `tests/medchem/test_inference.py` | – / – | 有 | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_online.py` | – / – | 有 | 維持。独立試行の生成とGPU再配分 |
| `tests/medchem/test_runner.py` | – / – | 有 | 維持。従来の回帰例に対し変更後の仕様を照合 |
| `tests/medchem/test_stream.py` | – / – | 有 | 維持。予約前に原文と生成IDを照合 |
| `tests/medchem/test_syllabus.py` | – / – | 有 | 維持。出典の周回と習得履歴 |
| `tests/medchem/test_vision_trial.py` | – / – | 有 | 維持。配信可能性を別測定 |
