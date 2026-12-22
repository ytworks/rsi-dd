# struct_convert のデータ（すべて合成）

架空の会社の架空の経費申請です。実在の人物・組織とは関係ありません。各レコードの `synthetic` にも同じ注記が
あります。動作確認用の小さな例なので、件数は判定に足りません。

- `data/records.jsonl`（`records`、表）: 入力の申請記録。`T02` と `T02-resubmitted` は同じ案件（`case_id`）の
  訂正版で、同じ分割に入ります。`T04` は評価用の課題 `e03` と同じ案件なので評価側に入ります。
- `data/templates/`（`templates`、課題の雛形）: `family` が同じものは同じ雛形から合成した兄弟例で、同じ分割に
  入ります。`proc-store-*` は手順（必須のツール呼出し順・禁止ツール）を固定する雛形です。
- `data/tools.jsonl`（`tool_specs`）: 許可ツールの説明と、`lookup_code` のコード表。両側で使います。
- `data/eval_cases.jsonl`（`eval_cases`、評価専用）: 変換課題と正解（出力 JSON、ツール呼出し列、最終状態）。
- `schemas/output.json`: 出力契約（JSON Schema）。値の制約は `pattern`・`enum`・`minimum`・`format` で書きます。
