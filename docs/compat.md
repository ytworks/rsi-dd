# Phase 0: 互換性の実測結果

状態の凡例: ✅ 確認済み / ⏳ 未実施 / ❌ 不可

## ホスト（2026-12-05）

| 項目 | 結果 |
|---|---|
| CPU / メモリ | 128コア / 約1TB ✅ |
| Docker | 29.6.1、Compose v5.3.1、`nvidia` ランタイム登録済み、保存先 `/mnt/nvme/docker` ✅ |
| NVMe | `/mnt/nvme`（3.5TB、空き約2.1TB）。プロジェクト用は `/mnt/nvme/rsi-dd` ✅ |
| ルートディスク | 436GB 中 空き約25GB。大きなファイルは置かない |
| GPUドライバ | ❌ カーネルモジュール 595.99.02 とユーザーランド 595.112 が不一致で `nvidia-smi` が失敗。**再起動が必要** |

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
| `make test` | ✅（import 確認のみ） |
| `make fetch-model` | ✅ |
| vLLM イメージ | ✅ nightly（2026-12-04 作成）を取得し digest で固定: `sha256:9224f65c…c9b2`。中身は vLLM `0.35.0rc1.dev208+g9bf392079`、PyTorch `2.14.0+cu130`（CUDA 13.0）。以前ローカルにあった `nightly` は 2026-09-30 作成で古かった |

## 未実施（GPUが必要）

- ⏳ `make gpu-check`: ホストとコンテナから4枚が見えること
- ⏳ vLLM が RTX PRO 6000 Blackwell（SM120）で起動するか。公式の検証済み一覧に無い
- ⏳ `--privileged` なしで起動できるか（公式レシピは指定している）
- ⏳ `reasoning_effort` の渡し方と効き方、`logprobs` / `top_logprobs` の出力
- ⏳ LoRA アダプタの動的ロード
- ⏳ スループット `τ`（tok/s、同時実行数別）と DSpark 有無の差
- ⏳ Unsloth で QLoRA 10ステップ、16-bit LoRA のピークVRAM、1ステップ時間 `t_step`
- ⏳ `TML-d24-varloop-research` の取得、パス数指定、Unsloth／PEFT でのロード
- ⏳ Transformers のフックでパス別 logit を取得できるか（LoopCD 用）
- ⏳ 同一seed再実行の出力のばらつき

## 未実施（GPU不要）

- ⏳ Acceptable Use Policy 本文の確認
- ⏳ Terminal-Bench 2.0 の採点に LLM が要るか
- ⏳ nsjail のビルドと red-team テスト
