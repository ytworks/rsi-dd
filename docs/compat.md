# Phase 0: 互換性の実測結果

状態の凡例: ✅ 確認済み / ⏳ 未実施 / ❌ 不可

## ホスト（2026-12-05）

| 項目 | 結果 |
|---|---|
| CPU / メモリ | 128コア / 約1TB ✅ |
| Docker | 29.6.1、Compose v5.3.1、`nvidia` ランタイム登録済み、保存先 `/mnt/nvme/docker` ✅ |
| NVMe | `/mnt/nvme`（3.5TB、空き約2.1TB）。プロジェクト用は `/mnt/nvme/rsi-dd` ✅ |
| ルートディスク | 436GB 中 空き約25GB。大きなファイルは置かない |
| GPUドライバ | ✅ 595.112.07。RTX PRO 6000 Blackwell Server Edition（97,887 MiB）が**8枚**。当日 06:32 の自動更新でユーザーランドだけ上がり `nvidia-smi` が失敗していたため、カーネルモジュールを再ロードし、コンテナ用の CDI 定義（`/var/run/cdi/nvidia.yaml`）を再生成して復旧 |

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
| 同一seedの再現性 | ✅ 逐次実行では temperature 0 と 1.0 のどちらも3回一致。並行バッチ下では未確認 |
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

## 未実施（GPUが必要）

- ⏳ 4レプリカ同時起動、同時256本超でのスループット上限、DSpark 有無の差
- ⏳ 並行バッチ下での同一seedの再現性
- ⏳ LoRA アダプタの動的ロード（vLLM）
- ⏳ `TML-d24-varloop-research`（重みは取得済み）のパス数指定、Unsloth／PEFT でのロード
- ⏳ Transformers のフックでパス別 logit を取得できるか（LoopCD 用）
- ⏳ 学習後のアダプタをマージして NVFP4 に書き出し、vLLM で配信できるか
- ⏳ 長い系列・大きいバッチでの学習VRAMと `t_step`

## 未実施（GPU不要）

- ⏳ Acceptable Use Policy 本文の確認
- ⏳ Terminal-Bench 2.0 の採点に LLM が要るか
- ⏳ nsjail のビルドと red-team テスト
