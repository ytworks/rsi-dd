# Phase 0: 互換性の実測結果

状態の凡例: ✅ 確認済み / ⏳ 未実施 / ❌ 不可

## ホスト（2026-12-05）

| 項目 | 結果 |
|---|---|
| CPU / メモリ | 128コア / 約1TB ✅ |
| Docker | 29.6.1、Compose v5.3.1、`nvidia` ランタイム登録済み、保存先 `/mnt/nvme/docker` ✅ |
| NVMe | `/mnt/nvme`（3.5TB、空き約2.1TB）。プロジェクト用は `/mnt/nvme/rsi-dd` ✅ |
| ルートディスク | 436GB 中 空き約25GB。大きなファイルは置かない |
| GPUドライバ | ✅ 595.112.07。RTX PRO 6000 Blackwell Server Edition（97,887 MiB）が**8枚**。当日 06:32 の自動更新でユーザーランドだけ上がり `nvidia-smi` が失敗していたため、再起動せずに次のコマンドで復旧（GPU を使うプロセスが無い状態で実行）: `sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia` → `sudo modprobe nvidia && sudo modprobe nvidia_uvm && sudo modprobe nvidia_modeset && sudo modprobe nvidia_drm`。さらにコンテナから GPU が見えなかった（CDI 定義が古い版のライブラリを指していた）ため `sudo systemctl restart nvidia-cdi-refresh.service` で `/var/run/cdi/nvidia.yaml` を作り直した |

## モデル（重みを取得して `config.json` を直接確認）

`thinkingmachines/Inkling-2-Mini`、snapshot `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`、`/mnt/nvme/rsi-dd/hf` に配置。

| 項目 | 値 |
|---|---|
| ファイル | `model-00001-of-00001.safetensors` 19.5GB、`mtp.safetensors` 0.64GB（投機デコード用ドラフタ） |
| クラス | `Inkling2LoopForConditionalGeneration`（`model_type: inkling2_loop`） |
| 層・幅 | 24層、hidden 2,304、attention 24ヘッド / KV 8ヘッド、head_dim 128 |
| MoE | routed expert 128、トークン当たり8、shared expert 0、中間幅 1,152、`route_scale` 8.0 |
| ループ | `core_start=6`、`core_end=18`、`num_passes=3`、`gate_rank=64`、**`is_varloop=false`** |
| 注意機構 | 6層ブロックごとに5層がスライディングウィンドウ（1,024）、1層が全域（層5, 11, 17, 23） |
| 語彙 | `vocab_size` 201,024（パディング前 200,058）、`PreTrainedTokenizerFast` |
| 文脈長 | 1,048,576 |
| 量子化 | `quant_method: modelopt`、`quant_algo: NVFP4` |
| 既定の生成設定 | `do_sample=true`、`temperature=1.0`、EOS 200006、PAD 199999 |
| その他 | 画像エンコーダ（23層、hidden 1,024）を含む |

計画書（`docs/PLAN.md` §1.1）の記述と矛盾する項目はなかった。語彙数とトークナイザ種別は計画時点で未確認だったもの。

## 実行環境

| 項目 | 結果 |
|---|---|
| `make build`（開発用・学習用イメージ） | ✅ |
| `make test` | ✅ 9件 |
| `make fetch-model` | ✅ |
| vLLM イメージ | ✅ nightly（2026-12-04 作成）を取得し digest で固定: `sha256:9224f65c…c9b2`。中身は vLLM `0.35.0rc1.dev208+g9bf392079`、PyTorch `2.14.0+cu130`（CUDA 13.0）。以前ローカルにあった `nightly` は 2026-09-30 作成で古かった |

## 推論（vLLM、GPU 1枚、TP1、`--privileged` なし）

計測は `scripts/phase0/probe_api.py` ほか。生データは `/mnt/nvme/rsi-dd/runs/phase0/`。

| 項目 | 結果 |
|---|---|
| RTX PRO 6000 Blackwell での起動 | ✅ 公式の検証済み一覧には無いが動作。`--privileged` は不要 |
| 起動時間 | 初回 約6分（重みロードは 8.5秒、残りは FlashInfer の自動調整と CUDA graph の構築） |
| VRAM | 重み 18.24 GiB、KVキャッシュに 72.57 GiB |
| `reasoning_effort` | ✅ `none / minimal / low / medium / high / xhigh / max` の**名前のみ**受け付ける。数値（0.7 など）は 400 で拒否 |
| `logprobs` | ✅ `top_logprobs=20` で20件返る |
| ツール呼び出し | ✅ `--tool-call-parser inkling` で `tool_calls` が返る |
| 同一seedの再現性 | 短い出力の逐次実行では temperature 0 と 1.0 のどちらも3回一致。**アダプタ配信・数百トークンの出力では再現しない**（2026-12-05、下の「未実施」の項） |
| スループット（出力1,024トークン、effort medium） | 同時32本 1,179 / 64本 2,094 / 128本 2,811 / 256本 4,006・4,175 tok/s。256本でもまだ伸びている |

`reasoning_effort` 別の精度と出力量（整数答の数学6問 × seed 8、答は総当たりで算出）:

| effort | 正解率 | 平均出力トークン |
|---|---|---|
| none | 1.000 | 933 |
| low | 1.000 | 748 |
| medium | 1.000 | 991 |
| high | 1.000 | 1,244 |
| max | 1.000 | 1,600 |

この難易度では全水準で全問正解になり、effort による精度差は測れなかった。出力量は low から max へ約2.1倍に増える（none は low より多い）。E1 にはこれよりかなり難しい問題が必要。

## 学習（Unsloth、GPU 1枚、LoRA r=16、attention＋routed expert、系列長 1,024、バッチ1、10ステップ）

| 項目 | QLoRA（4bit） | 16-bit LoRA |
|---|---|---|
| 動作 | ✅ | ✅ |
| ロード時間 | 128秒 | 20秒 |
| ロード後のVRAM | 14.55 GB | 50.91 GB |
| 学習中のピークVRAM | 54.84 GB | 88.57 GB |
| 1ステップ（中央値） | 0.855秒 | 0.791秒 |
| 学習可能パラメータ | 405,110,784 | 405,110,784 |
| 損失（1→10ステップ） | 0.0909 → 0.0119 | 0.0819 → 0.0116 |

- 版の組み合わせ: Unsloth 2026.12.3、PyTorch 2.14.1+cu130、**transformers 5.25.1**。Unsloth が既定で入れる 5.17.0 は Inkling 2 未対応でロードに失敗する。Unsloth は `<=5.17.0` を要求しているため pip は非互換と警告するが、5.25.1 で動作した（`docker/Dockerfile.train` で固定）。
- 初回はハブから追加カーネル（`kernels-community/mamba-ssm`）を取得するため、`HF_HUB_OFFLINE=1` では失敗する。
- ピークVRAMは、Unsloth が「空きVRAMに収まる層は勾配チェックポイントの再計算を省く」設定のため空きに応じて膨らむ。最小値ではない。16-bit LoRA の 88.57 GB は96GBに対して余裕が小さく、長い系列や教師・生徒の2回forward（OPSD）では `UNSLOTH_GC_KEEP_LAYERS=0` などでの調整が要る。

### 学習コード（`rsi/train/sft.py`、`rsi/train/opsd.py`）の実地確認

attention のみの LoRA（r=16）、バッチ1、GPU 1枚。

| 実行 | トークン数 | 勾配チェックポイント | ピークVRAM | 1ステップ |
|---|---|---|---|---|
| SFT | 2,037 | Unsloth 既定 | 92.6 GB | 1.11秒 |
| SFT | 2,037 | 活性を保持しない（`gc_keep_layers=0`） | 58.4 GB | 1.21秒 |
| 自己蒸留（OPSD） | 生徒 2,037 / 教師 2,549 | Unsloth 既定 | 91.0 GB | 1.52秒 |
| 自己蒸留（OPSD） | 同上 | 活性を保持しない | 60.3 GB | 1.60秒 |

- 既定を「活性を保持しない」にした。同一seedの2回の学習で**アダプタがバイト単位で一致**する（Unsloth 既定では2ステップ目からずれる）。SFT のバッチ4は Unsloth 既定ではメモリ不足、保持なしなら 85.6 GB で動く。
- チャットテンプレート: 配信側のテンプレートは生成開始の目印を付けず、モデル自身が `<|message_model|><|content_thinking|>…<|end_message|><|message_model|><|content_text|>…<|end_message|><|content_model_end_sampling|>` を出す。学習時の損失はこの範囲にだけかける。effort は system 行で渡り、`none` でもモデルは思考を出す。学習用の整形は、実テンプレートと vLLM の `/tokenize` の結果に一致することを確認した。
- SFT の動作確認: モデルが知り得ない対応表を50例・100ステップ学習（損失 1.81 → 0.009）。vLLM 経由で、言い回しを変えた未見の質問20件にアダプタは19件正答、ベースは0件。
- 自己蒸留の動作確認: ベースの実ロールアウト12件で36ステップ。教師との KL が 0.453 → 0.198 に低下し、保存したアダプタの再読み込みで同じ値を再現。

## 学習 → 配信の経路（BUILD）

| 経路 | 結果 |
|---|---|
| attention のみの LoRA → 名前変換 → vLLM `--enable-lora --lora-modules` | ✅ **通った**。NVFP4 のベースにアダプタを載せ、同じサーバーでアダプタ付きは学習させた合言葉を答え、ベースは答えない。アダプタは r=16 で 35MB |
| 16-bit マージ（52.8GB）→ vLLM | ❌ vLLM が拒否: `BF16 expert weights are not supported; the Inkling2 experts are NVFP4 / MXFP8` |
| Unsloth の NVFP4 書き出し | ❌ `FP8/FP4 compressed-tensors export is not available for this model`（llm-compressor が transformers ≤ 4.57.6 までしか対応しない） |
| expert を含む LoRA（1.6GB）→ vLLM | ❌ そのままでは不可。vLLM 側は expert LoRA の実装を持つが、テンソルの形（expert ごとの3次元）が Unsloth の出力と違い、かつ BF16 の expert を要求する |

- アダプタの名前の違い: Transformers は `self_attn.q_proj.linear` など、vLLM はチェックポイントの名前（`model.llm.layers.N.attn.wq_du` など）を期待する。形状は一致するため `rsi/train/adapter_convert.py` で名前だけ付け替える。
- チャットテンプレートは effort を system 行（`Thinking effort level: 0.9`）として埋め込む。

## アダプタの動的ロードとスループット

vLLM を `--enable-lora --max-lora-rank=64 --max-loras=4` と環境変数 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` で起動すると、起動中のサーバーにアダプタを載せ替えられる（`docker/compose.yaml` の既定にした）。

| 項目 | 結果 |
|---|---|
| `POST /v1/load_lora_adapter` | ✅ 0.07秒で完了、再起動不要。以後 `GET /v1/models` に名前が出て、ベースのモデル名と同じサーバーで併用できる |
| `POST /v1/unload_lora_adapter` | ✅ 外した後はその名前への要求が 404 になる |
| 数値の一致 | ✅ `lora_B` を全て0にしたアダプタは、温度0・同一seedでベースと同一の出力（ハッシュ一致、1件で確認） |
| KVキャッシュに残るVRAM | LoRA なし 72.57 GiB / 2枠 72.40 GiB / 4枠 72.29 GiB |
| 起動時間 | LoRA 有効で約7分半（LoRA なしは約6分） |

これにより BUILD は「アダプタを変換して各レプリカに読み込ませる」だけになり、候補ごとのサーバー再起動（約8分）は不要。この管理APIは認証がないため、ポートは 127.0.0.1 にだけ公開している。

スループット（GPU 1枚、出力1,024トークン固定、同時256本を2回）:

| 構成 | tok/s |
|---|---|
| LoRA なしのサーバー、ベース | 4,061 / 3,892 |
| LoRA 有効のサーバー、ベース | 4,036 / 3,821（別レプリカでは 3,633 / 3,809） |
| LoRA 有効のサーバー、アダプタ経由（ゼロアダプタ） | 3,559 / 3,556 |
| 同時512本（LoRA なし／有効、ベース） | 937 / 826 |

- LoRA を有効にしただけではベースの速度はほぼ変わらない。アダプタ経由は約9%遅い。
- **同時512本ではスループットが約4分の1に崩れる**（原因は未調査）。1レプリカあたりの同時実行は256本程度までに抑える。

## 推論予算と精度（自動生成の数学50問 × seed 4 = 200件、出力上限 24,000 トークン）

答は総当たりで算出。打ち切り（上限到達）は不正解に数える。各行 n=200 で、正解率の標準誤差は約3pt。

| モデル | effort | 正解率 | 平均出力トークン | 打ち切り | tok/s（同時200本） |
|---|---|---|---|---|---|
| Inkling 2 Mini | none | 0.845 | 6,527 | 28 | 1,583 |
| Inkling 2 Mini | low | 0.865 | 4,104 | 4 | 1,460 |
| Inkling 2 Mini | medium | 0.840 | 6,356 | 25 | 1,577 |
| Inkling 2 Mini | high | 0.780 | 8,643 | 43 | 1,696 |
| Inkling 2 Mini | max | 0.810 | 8,418 | 37 | 1,695 |
| varloop 1パス | low | 0.595 | 10,312 | 61 | 3,350 |
| varloop 1パス | medium | 0.585 | 11,120 | 64 | 3,474 |
| varloop 1パス | max | 0.655 | 11,401 | 63 | 3,552 |
| varloop 3パス | low | 0.745 | 7,027 | 35 | 1,554 |
| varloop 3パス | medium | 0.805 | 7,476 | 36 | 1,629 |
| varloop 3パス | max | 0.765 | 9,061 | 47 | 1,699 |
| varloop 5パス | low | 0.790 | 6,974 | 28 | 1,050 |
| varloop 5パス | medium | 0.795 | 7,725 | 33 | 1,096 |
| varloop 5パス | max | 0.770 | 8,765 | 45 | 1,139 |

- **effort を上げても正解率は上がっていない。** Inkling 2 Mini は low が最も高く（0.865）、high（0.780）と max（0.810）は出力が約2倍に増えて打ち切りが増え、むしろ下がった。出力上限つきでは「effort を上げた同一モデル」は教師にならない。教師は多サンプル＋検証器選択と自己修正で作る必要がある（E1 で確認する）。
- **パス数は効く。** varloop は 1パス 0.59〜0.66、3パス 0.75〜0.81、5パス 0.77〜0.80。1→3 の差が大きく、3→5 はほぼ頭打ちで、速度は 5パスで約3分の2に落ちる。「3パス教師 → 1パス生徒」には蒸留する差があり、1パスは約2倍速い。

## ベースライン（E0 の初回、手続き生成 dev 分割）

`scripts/run_eval.py`。198問 × seed 3 = 594件、Inkling 2 Mini、effort medium、出力上限 16,000。

| | 正解率 |
|---|---|
| 全体 | 0.754 |
| 難易度 0 / 1 / 2 | 0.949 / 0.773 / 0.540 |
| algo_trace / combinatorics / sequences | 0.889 / 0.880 / 0.778 |
| big_arithmetic / number_theory | 0.627 / 0.619 |

平均出力 6,554 トークン、打ち切り 114件（19%）、GPU 1枚で34分。難易度と領域で差が出ており、改善を測る余地がある。信頼区間は未算出。

同じ結果の内訳（198問、各3サンプル）:

- 3回とも正解 135問、2回 19問、1回 5問、0回 39問。pass@1 は 0.754、3回中1回でも正解は 0.803、3回とも正解は 0.682。
- **不正解 146件のうち 114件（78%）は出力上限での打ち切り**で、誤答して終わったものは32件だけ。正解時の平均出力は 4,047 トークン、誤答時は 7,987 トークン。
- つまりこの分割での失敗の大半は「間違える」ではなく「上限までに答えを出し切れない」。短い検証済み解法を学習させて推論を短くする方針（効率目標）は、正解率にも直接効く可能性がある。一方、同じ設定で3回引いても伸びは約5ptで、多サンプルだけの教師の上積みは限られる。

## 通し動作確認（1世代を最後まで）

`scripts/runs/shake.sh shake1` で、ごく小さい1世代をホストのドライバ（`scripts/run_generation.sh`）経由で最後まで流した。配管が通ることの確認であり、規模が小さすぎるのでモデルの質については何も言えない。

| 段 | コンテナ | 所要時間 | 内容 |
|---|---|---|---|
| ANALYZE | dev | 0秒 | 履歴なしの既定プロファイル |
| PROPOSE | dev | 68秒 | 提案16回 → 問題30件 |
| STUDENT | dev | 115秒 | 各4サンプル |
| TEACH | dev | 449秒 | 多サンプル＋自己修正 |
| VERIFY / SELECT | dev | 1秒 | 学習例5件 |
| TRAIN | train（GPU 7） | 122秒 | SFT 3ステップ、最長 5,971 トークン |
| BUILD | dev | 0.4秒 | アダプタを変換して4レプリカに読み込み |
| EVAL | dev | 124秒 | 候補と親を同じ gate 問題・同じ seed で評価 |
| PROMOTE / META | dev | 0.4秒 | 棄却（下記） |

- 全体で約15分。ドライバは dev → train → dev とコンテナを切り替え、完了済みの段は再開時にスキップされた。
- 昇格判定は**棄却**。主条件（差の下限 > 0）を満たさず（推定 +0.033、下限 0.000）、効率枝のトークン削減も不足、解決までの時間の比も上限 1.05 を超えた（1.17）。学習例5件・3ステップの候補なので、棄却されるのが正しい挙動。
- これで、SFT を使う1世代は実モデル上で端から端まで動作を確認できた。自己蒸留のラウンド制、GRPO、自己修正学習、勾配選別、メタ試行、評価の隔離、ループ系統は、ドライバ経由ではまだ動かしていない。

## 計画（docs/PLAN.md）からの変更点

| 計画 | 実際 | 理由 |
|---|---|---|
| GPU 4枚 | 8枚ある。当面は計画どおり4枚相当の予算で設計し、残りは並行実験に使う | 実機確認 |
| 標準推論 `reasoning_effort: 0.7` | API は名前のみ。`medium` を使う | vLLM が数値を拒否 |
| LoRA 対象は attention＋expert を比較 | **既定は attention のみ**。expert は配信経路ができるまで保留 | expert を含むと vLLM で配信できない |
| BUILD はマージ → NVFP4 再量子化 | アダプタの名前変換と、起動中の各レプリカへの読み込みのみ。ベース重みは変えず、世代はアダプタで表す | マージ後の配信ができない。量子化誤差の蓄積も起きず、サーバー再起動も要らない |
| 教師の第1段は effort 0.99 単発 | effort 引き上げ単独は教師として採用しない見込み（E1 で判定） | 上の計測 |
| サンドボックスは nsjail | bubblewrap | コンテナ内の非特権ユーザーで動作を確認できた |

## 未実施（GPUが必要）

- ✅ 4レプリカ同時起動（GPU 0〜3、ポート 8000〜8003）
- ⏳ DSpark 有無の差、同時512本で崩れる原因
- ❌ 同一seedの再現性（アダプタ配信時）: 受け入れ試験 acc-ja の候補アダプタ（`rsi-06192bbbd6c57e5d`、GPU 0 の1レプリカ）で、ja_procedures の参照課題11問（出力 200〜700 トークン、temperature 1.0、effort medium、seed 7）を2回ずつ送った。出力（推論＋本文）が一致したのは、1件ずつ順に送って **11問中2問**、11問同時に送って **0問**、順と同時の間で0問。判定（正誤）は4回の再実行で参照との一致が 0.82〜0.91、正答率 0.82〜1.0 と揺れた。したがって配信の復元確認（`rsi.serve.reproduce`）は出力の一致ではなく判定を比べ、「参照で正しく今回誤ったセルが、逆向きより偶然以上に多くない」（片側の正確 McNemar 検定）で合否を決める
- ⏳ expert LoRA を vLLM の形式に変換して配信できるか
- ✅ パス別 logit の取得（LoopCD 用）: パス数は forward のたびに `config.text_config.loop_num_passes` から読まれるので、1つのモデルで1パスと3パスを両方計算できる（`rsi/train/loop_utils.py` の `forward_passes`）。`model(..., loop_num_passes=1)` という引数は受け付けられるが無視されるので使わないこと
- ✅ varloop のロードと学習: Unsloth（16-bit、20秒、49.3 GB）、Transformers＋PEFT（17秒、49.2 GB）のどちらでも可。attention のみの LoRA でループ自己蒸留（3パス教師→1パス生徒）を40ステップ学習し、アダプタを vLLM の1パス構成で配信できた（`/mnt/nvme/rsi-dd/runs/loop_sd_smoke/`）。タスク正解率への効果は未測定
- ⏳ 長い系列・大きいバッチでの学習VRAMと `t_step`

## 未実施（GPU不要）

- ⏳ Acceptable Use Policy 本文の確認
- ⏳ Terminal-Bench 2.0 の採点に LLM が要るか
- ✅ サンドボックス（bubblewrap）と red-team テスト
