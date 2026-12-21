# 視覚 LoRA の独立比較

GPU 検証は実装後にユーザーの許可を得てから行う。本線の起動、世代更新、教師選考からは呼ばれない。設定は `configs/continuous.yaml` の `vision.trial_only: true` と `vision.auto_promote: false` の組み合わせだけを受け付ける。結果の自動採用、配信、HF への送信は行わない。

| 試験 | 共通部分 | 追加の学習対象 |
|---|---|---|
| V0 | 言語側の attention LoRA | なし |
| V1 | 同上 | 視覚塔の接続層 `merger` |
| V2 | 同上 | 視覚塔の最終ブロック `layers[-1]` |
| V3 | 同上 | V1 と V2 の両方 |

親は新規 M0。v4 の独立した訓練用数値層も AdamW と一緒に保存・復元する。各試験は同じ親・実測教材・順序・更新数・学習率・推論方式を使う。公開 train から TrainStream で 1 更新 16 例を構成する。ライブキューは読まない。追加対象は読み込んだ実モデルの凍結済み Linear から解決し、rank と alpha は本線と同じ値。ゼロ初期化した上側行列を使い、M0 の開始分布を計算するときは視覚側も無効化する。既存の言語 LoRA のみを配信する経路は変更しない。

## 許可取得後の実行例

対象のコードを含む学習用イメージ、読み取り専用の既存データと親、専用 GPU 1 枚、本線外の空の出力ディレクトリを使用する。下記の 64 更新、seed 417、1 試験 7200 秒は引数例。承認された予算に合わせて変更する。各試験は別プロセスで実行する。

```sh
docker run --rm --network none --gpus "device=$GPU" --user "$(id -u):$(id -g)" \
  -e USER=rsi -e UNSLOTH_COMPILE_LOCATION=/tmp/unsloth-compiled \
  -e UNSLOTH_DISABLE_CPU_FALLBACK=1 \
  -v "$MC_INPUT/hf:/hf:ro" -v "$MC_ROOT/ckpt:/ckpt:ro" \
  -v "$MC_INPUT/public/manifest.json:/public/manifest.json:ro" \
  -v "$MC_INPUT/public/train.jsonl:/public/train.jsonl:ro" \
  -v "$MC_INPUT/public/train_dev.jsonl:/public/train_dev.jsonl:ro" \
  -v "$TRIAL_ROOT:/trial" rsi-medchem-train:local \
  python -m rsi.medchem.vision_trial run --arm "$ARM" --parent M0 \
  --hf /hf --ckpt /ckpt --public /public --out "/trial/$ARM" \
  --seed 417 --steps 64 --gpu-seconds 7200
```

`ARM` を V0、V1、V2、V3 に変える。GPU 秒は専用 1 枚を占有する経過秒。モデル読込・更新中の処理は境界で、生成は各トークンで時間と出力先の `stop` ファイルを確認する。長い処理中は予算を超過することがある。生成の上限はモデルのネイティブ文脈長から入力を引いた残り。打ち切り時は正解に数えない。

`trial.json` に親の検証情報、コードと教材のハッシュ、構成、対象層を記録する。試験専用の `step-XXXXXX/trial.pt` に学習パラメータ、AdamW、乱数、投入教材のハッシュを更新単位で保存する。容量は各更新の保存サイズに更新数を掛けて見積もる。中断後は同じ引数と出力先で、追加の実行予算を得てから再開する。保存済みの学習は再利用し、採点は先頭から行う。終了した試験の上書きは拒否する。

## CPU での比較

```sh
python -m rsi.medchem.vision_trial compare \
  "$TRIAL_ROOT/V0" "$TRIAL_ROOT/V1" "$TRIAL_ROOT/V2" "$TRIAL_ROOT/V3"
```

`report.json` の `complete` だけを V0 と比較できる。技術的な非対応は `incompatible`、時間・手動中断は `interrupted`、実行例外は `error` として点数を付けない。対象ごとの非ゼロ勾配と重み変化、初期出力の一致、学習後の出力変化、保存・復元後の出力一致、生成時の視覚層の実行を検査する。報告には専用 GPU の累積経過秒、最終試行の学習と評価の秒数、PyTorch の割当・予約メモリのピークを含める。強制終了で記録できなかった時間は含まれない。

- 主指標は訓練用から除外した技能開発の 256 出典 × 評価 seed 53・97 の平均点、完全正解数、技能別主答、構造エラー、未知値、形式不正率、打切率、平均生成・推論トークン。独立評価 576 回答や追加 128 出典とは集計を分ける。
- 画像・設問は原本のまま、各 seed の初答のみを集計する。再描画、ラベル変更、画像の省略・誤置換、SMILES 置換、生成結果の修正は行わない。
- 学習 seed 417 と 733 で別の出力先を使用する。比較時に親、教材、順序、seed、実装、デバイス、更新量が異なる組み合わせを拒否する。
- 試験内の復元に成功しても、通常配信の復元は別に確認する。配信用の変換器が層名を拒否する V1〜V3 は `serving.status=unsupported`。V0 も配信実機での復元が未確認のため `unverified` とする。配信への昇格は行わない。
