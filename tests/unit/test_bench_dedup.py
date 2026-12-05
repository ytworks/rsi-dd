"""Near-duplicate detector for filtering self-generated training tasks against public benchmark prompts."""
import json

import pytest

from rsi.eval.benchmarks import dedup
from rsi.eval.benchmarks.dedup import PublicIndex, is_near_public, shingles, tokens

BOILER = "Write a python function to solve the task described below and return the result."
DOCS = [
    ("bench/a", BOILER + " Given a list of train departure times, compute how many platforms the station needs "
                "so that no train has to wait for another one to leave."),
    ("bench/b", BOILER + " Let $ABC$ be a triangle inscribed in circle $\\omega$ with tangents at $B$ and $C$ "
                "meeting at $D$; find $AP$ when $AB=5$, $BC=9$ and $AC=10$, as a reduced fraction."),
    ("bench/c", BOILER + " You are given a string consisting of lowercase letters; delete the minimum number of "
                "characters so that no two adjacent characters are equal and print the remaining length."),
    ("bench/d", BOILER + " Count the pairs of indices whose elements sum to a multiple of the given modulus."),
    ("bench/e", BOILER + " Rotate the matrix clockwise once and report the trace of the rotated matrix."),
    ("bench/grid", "0 0 3 3 0\n0 3 0 0 3\n3 3 3 0 0\n0 1 0 1 0\n4 4 0 4 4\n0 2 2 2 0\n5 0 5 0 5\n6 6 0 0 6"),
]


@pytest.fixture(scope="module")
def index():
    return PublicIndex.build(DOCS)


def test_tokens_normalise_case_punctuation_width_and_grid_rows():
    assert tokens("Hello,  WORLD!\nfoo_bar") == ["hello", "world", "foo", "bar"]
    assert tokens("ＡＢＣ １２") == ["abc", "12"]  # NFKC folds full-width forms
    assert tokens("[[0, 0, 3], [3, 0, 0]]") == ["003", "300"] == tokens("0 0 3\n3 0 0") == tokens("003|300")
    assert tokens("a 1 2 b") == ["a", "1", "2", "b"]  # short digit runs are left alone
    assert shingles("too short") == [] and len(shingles("one two three")) == 1
    assert len(shingles("a b c d e f g")) == 3


def test_copies_and_light_edits_are_near(index):
    text = DOCS[0][1]
    assert index.is_near(text)
    assert index.is_near(text.upper().replace(",", " ;").replace(" ", "  "))
    assert index.is_near(text[len(BOILER):])  # without the shared boilerplate
    assert index.is_near(DOCS[1][1].replace("as a reduced fraction", "as a fraction in lowest terms"))
    ov = index.overlap(text)
    assert ov.best_item == "bench/a" and ov.best_item_coverage == 1.0 and ov.containment > 0.6


def test_a_benchmark_problem_embedded_in_a_longer_task_is_near(index):
    wrapper = ("Here is a brand new exercise that I invented for practice today, with a long preamble about "
               "railway logistics, timetables, signalling and the history of the station building. ") * 4
    text = wrapper + DOCS[0][1][len(BOILER):] + " Also explain your reasoning in detail before answering."
    ov = index.overlap(text)
    assert ov.containment < 0.5 and ov.best_item == "bench/a" and ov.best_item_coverage >= 0.8
    assert index.is_near(text)


def test_unrelated_text_and_boilerplate_are_not_near(index):
    assert not index.is_near("Implement a queue with two stacks and analyse the amortised cost of each operation.")
    assert not index.is_near(BOILER)  # occurs in more than max_df items: carries no signal
    assert not index.is_near(BOILER + " Given two integers, return their greatest common divisor using recursion.")
    assert not index.is_near("") and not index.is_near("hi there")
    assert index.overlap("hi").n_shingles == 0


def test_grid_is_matched_in_any_rendering(index):
    rows = [[0, 0, 3, 3, 0], [0, 3, 0, 0, 3], [3, 3, 3, 0, 0], [0, 1, 0, 1, 0], [4, 4, 0, 4, 4], [0, 2, 2, 2, 0],
            [5, 0, 5, 0, 5], [6, 6, 0, 0, 6]]
    assert index.is_near("Solve this puzzle. Input grid:\n" + json.dumps(rows))
    assert index.is_near("\n".join("".join(map(str, r)) for r in rows))
    other = [[(c + 1) % 10 for c in r] for r in rows]
    assert not index.is_near(json.dumps(other))


def test_save_load_roundtrip_and_no_text_on_disk(index, tmp_path):
    path = tmp_path / "near.idx"
    index.save(path)
    blob = path.read_bytes()
    assert b"platforms" not in blob and b"triangle" not in blob and b"departure" not in blob
    assert b"bench/a" in blob  # item ids are stored, text is not
    loaded = PublicIndex.load(path)
    assert len(loaded) == len(index) == len(DOCS)
    for _, text in DOCS:
        assert loaded.overlap(text) == index.overlap(text)
    (tmp_path / "junk").write_bytes(b"not an index")
    with pytest.raises(ValueError):
        PublicIndex.load(tmp_path / "junk")


def test_threshold(index):
    half = " ".join(DOCS[2][1][len(BOILER):].split()[:14])
    ov = index.overlap(half)
    assert ov.containment == 1.0 and 0.2 < ov.best_item_coverage < 0.6
    assert index.is_near(half)  # everything it says is benchmark text
    padded = half + " " + " ".join(f"filler{i} word{i}" for i in range(40))
    assert not index.is_near(padded, threshold=0.9) or index.overlap(padded).best_item_coverage >= 0.9


def test_index_over_fetched_benchmarks(tmp_path, monkeypatch):
    # Two benchmarks on disk in their real formats; the others (not fetched) are skipped.
    (tmp_path / "aime_2025").mkdir()
    (tmp_path / "aime_2025" / "aime2025-I.jsonl").write_text(json.dumps({
        "question": "A toy sequence of positive integers satisfies a strange recurrence involving nine "
                    "consecutive terms; find the remainder when the hundredth term is divided by one thousand.",
        "answer": "123"}) + "\n")
    d = tmp_path / "arc_agi_2" / "evaluation"
    d.mkdir(parents=True)
    grid = [[1, 0, 0, 2, 0], [0, 3, 0, 0, 4], [5, 5, 0, 6, 6], [0, 7, 7, 7, 0], [8, 0, 9, 0, 8], [2, 2, 1, 1, 0]]
    task = {"train": [{"input": grid, "output": grid[::-1]}],
            "test": [{"input": grid[1:], "output": grid[:1]}, {"input": grid[2:], "output": grid[:2]}]}
    (d / "abcd1234.json").write_text(json.dumps(task))

    idx, counts = dedup.build_public_index(tmp_path)
    assert counts["aime_2025"] == 1 and counts["arc_agi_2"] == 2 and counts["gpqa_diamond"] == 0
    assert counts["livecodebench"] == 0 and counts["humaneval_plus"] == 0
    assert sorted(idx.item_ids) == ["aime_2025/I-1", "arc_agi_2/abcd1234"]  # one ARC document per task
    assert idx.is_near("find the remainder when the hundredth term is divided by one thousand, given that a toy "
                       "sequence of positive integers satisfies a strange recurrence involving nine consecutive terms")
    assert idx.is_near("My new puzzle:\n" + json.dumps(grid))
    assert not idx.is_near("Prove that the sum of two even integers is even.")

    monkeypatch.setattr(dedup, "_DEFAULT", {})
    assert is_near_public("puzzle " + json.dumps(grid), root=tmp_path)  # built in memory when no index file exists
    assert not is_near_public("Prove that the sum of two even integers is even.", root=tmp_path)
    idx.save(tmp_path / dedup.INDEX_FILE)
    monkeypatch.setattr(dedup, "_DEFAULT", {})
    assert is_near_public("puzzle " + json.dumps(grid), root=tmp_path)  # loaded from the file
    own = PublicIndex.build([("x/1", "Anything at all, really: it works here!")])
    assert is_near_public("anything at all really it works here", index=own)  # an explicit index wins


# ---------------------------------------------------------------- languages without spaces (review 4810811449)

ITEMS_JA = [
    "配送予定日の変更手順を教えてください。",
    "注文番号ＡＢ１２３４５の配送先住所を、東京都新宿区西新宿二丁目に変更したいのですが、どのような手続きが必要ですか。",
    "iPhone 15 ProでWi-Fiの設定画面を開き、ネットワーク名を手動で追加する方法を順番に説明してください。",
    "返品・交換の受付期間は商品到着後何日以内ですか。また、送料はどちらの負担になりますか。",
    "クレジットカードの有効期限が切れた場合、定期購入の支払い方法を変更する手順を教えてください。",
    "パスワードを忘れてしまい、ログインできません。登録済みのメールアドレスに再設定用のリンクを送ってもらうことはできますか。",
    "ポイントの有効期限は最終利用日から一年間と聞きましたが、キャンペーンで付与されたポイントも同じ扱いになりますか。",
    "請求書に記載された金額と、マイページで確認できる利用明細の合計金額が一致しない理由を調べてください。",
    "ギフトラッピングを指定した注文に、のし紙と手書きのメッセージカードを追加することは可能でしょうか。",
    "定期便の配送間隔を四週間ごとから六週間ごとに変更し、次回のお届け日を来月の第二土曜日にしたいです。",
    "会員ランクがゴールドからシルバーに下がった理由と、元のランクに戻すための条件を詳しく知りたいです。",
    "海外の住所へ配送する場合の関税と、通関手続きにかかるおおよその日数を国別に一覧にしてください。",
    "スマートフォンのアプリでバーコードを読み取っても、店舗の在庫情報が表示されない不具合について報告します。",
    "領収書の宛名を会社名に変更して、PDF形式で再発行していただくことはできますか。",
    "テレワーク用に購入したノートパソコンのキーボードが一部反応しないため、保証期間内の無償修理を依頼したいです。",
    "Excelで作成した売上表のうち、前年同月比が百十パーセントを超えた店舗だけを抽出する関数の書き方を教えてください。",
    "引っ越しに伴い電気の契約を停止したいのですが、最終検針日と精算方法について教えてください。",
    "予約したホテルのチェックイン時刻を午後十時以降に変更する場合、追加料金は発生しますか。",
    "子ども向け英会話教室の無料体験レッスンを、土曜日の午前中に二名分予約したいと考えています。",
    "社内システムのVPN接続が毎朝九時ごろに切断される現象について、考えられる原因と対処法を挙げてください。",
    "賃貸契約の更新時に必要な書類と、更新料の支払期限を確認したいです。",
    "医療費控除の対象になる市販薬の購入費用を、確定申告でどのように記入すればよいか説明してください。",
    "新幹線の指定席を予約した後で、乗車日を変更する場合の手数料と払い戻しの条件を教えてください。",
    "図書館で借りた本を紛失してしまった場合の弁償方法と、同じ本が絶版になっているときの対応を知りたいです。",
    "電子書籍リーダーの文字サイズを大きくすると、ページ番号の表示が崩れてしまう問題の回避策はありますか。",
    "ネットバンキングで振込限度額を一時的に引き上げるための手続きと、反映されるまでの時間を教えてください。",
    "アカウントを削除した後に、過去の購入履歴や領収書を再び確認する方法はありますか。",
    # items that start or end with stock phrases: the greetings below occur in benchmark text
    "お世話になっております。注文した商品がまだ届いていないので、現在の配送状況を確認していただけますか。",
    "こんにちは。先週申し込んだセミナーの参加証がメールで届いていません。再送をお願いできますか。",
    "お問い合わせいただきありがとうございます。ご注文の商品は本日発送いたしましたので、到着まで今しばらくお待ちください。",
    "年末年始の営業時間と、休業期間中に届いた問い合わせへの回答時期を教えてください。よろしくお願いいたします。",
    "解約方法を教えて。",
]
ITEMS_EN = [
    ("Hello, thank you for contacting us. I would like to change the delivery address of order 12345 to my "
     "office in Osaka before it ships."),
    "Good morning. The invoice for March lists two charges for the same subscription; please refund the duplicate.",
]
GREETINGS = [  # short common phrases: none may be excluded although several of them occur in the items
    "こんにちは。", "こんばんは", "おはようございます。", "お世話になっております。", "いつもお世話になっております。",
    "ありがとうございます。", "ありがとうございました！", "よろしくお願いいたします。", "今後ともよろしくお願いいたします。",
    "お問い合わせいただきありがとうございます。", "お疲れ様です。", "お疲れ様でした。", "申し訳ございません。",
    "ご不便をおかけして申し訳ございません。", "承知いたしました。", "はい、承知しました。", "了解です。",
    "少々お待ちください。", "本日もよろしくお願いいたします。", "ご丁寧にありがとうございます。",
    "お返事が遅くなり申し訳ありません。", "またのご利用をお待ちしております。", "ご質問があればお気軽にどうぞ。",
    "いつもご利用いただき誠にありがとうございます。", "Hello!", "Good morning.", "Thank you very much.",
    "Thank you for contacting us.", "Hi there, nice to meet you.", "Best regards,", "Thanks!",
]
PARAPHRASES = [  # the same topics in other words: not copies
    "配達日を別の日にずらしたいのですが、どうすればいいでしょうか。",
    "注文した品物の届け先を新しい住所に直したいです。手続きはありますか。",
    "スマホのWi-Fiで、ネットワークを手で登録するやり方を知りたい。",
    "商品を返したい場合、いつまでに連絡すれば大丈夫ですか。送料は誰が払いますか。",
    "カードの期限が切れたので、毎月の支払いに使うカードを別のものにしたい。",
    "ログイン用の暗証番号がわからなくなりました。どうすれば入れますか。",
    "ポイントはいつまで使えますか。キャンペーンでもらった分も教えて。",
    "請求額が明細と合わないので確認してほしい。",
    "プレゼント用に包装して、カードも付けてもらえますか。",
    "定期購入の届く間隔を長くしたいです。",
    "海外に送るときの税金とかかる日数を知りたいです。",
    "アプリで在庫が見られないのですが、故障でしょうか。",
    "領収書を会社名義で作り直してほしいです。",
    "パソコンのキーが効かないので修理を頼みたい。",
    "売上の表から、去年より一割以上伸びた店を選び出したい。",
    "電気の契約を止めたい。清算はどうなりますか。",
    "ホテルに夜遅く着くと追加でお金がかかりますか。",
    "新幹線の切符の日付を変えたいときの手数料は？",
    "Could you tell me how to update the shipping address for my order?",
    "I was billed twice this month; can you check it?",
]


def _fullwidth(text):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else "\u3000" if c == " " else c for c in text)


def _halfwidth_table():
    import unicodedata
    table = {}
    for cp in range(0xFF66, 0xFF9E):
        half = chr(cp)
        table.setdefault(unicodedata.normalize("NFKC", half), half)
        for mark in ("ﾞ", "ﾟ"):  # voiced / semi-voiced sound marks
            full = unicodedata.normalize("NFKC", half + mark)
            if len(full) == 1:
                table.setdefault(full, half + mark)
    return table


HALF = _halfwidth_table()


def _halfwidth_kana(text):
    return "".join(HALF.get(c, c) for c in text)


def _hiragana(text):  # katakana words written in hiragana
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def _katakana(text):  # and the other way round
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


VARIANTS = {
    "full-width Latin and digits": _fullwidth,
    "half-width katakana": _halfwidth_kana,
    "katakana as hiragana": _hiragana,
    "hiragana as katakana": _katakana,
    "other punctuation": lambda t: t.replace("。", "．").replace("、", "，").replace("？", "?").replace("・", "/"),
    "no punctuation": lambda t: "".join(c for c in t if c not in "。、・？！，．"),
    "spaces and line breaks": lambda t: "\n".join(" ".join(t[i:i + 3] for i in range(j, min(j + 12, len(t)), 3))
                                                   for j in range(0, len(t), 12)),
}


def _rate(flags):
    return sum(flags) / len(flags)


@pytest.fixture(scope="module")
def ja_index():
    return PublicIndex.build([(f"ja/{i}", t) for i, t in enumerate(ITEMS_JA)]
                             + [(f"en/{i}", t) for i, t in enumerate(ITEMS_EN)])


def test_the_reviewed_japanese_copy_is_found():
    """Review 4810811449: one regex token, no shingle, is_near False for an exact Japanese copy."""
    item = "配送予定日の変更手順を教えてください。"
    index = PublicIndex.build([("x/1", item)])
    assert len(tokens(item)) == 1 and shingles(item) == []  # the word shingles alone see nothing here
    assert index.is_near(item) and index.overlap(item).exact
    assert index.is_near("配送予定日の 変更手順を、教えてください")
    assert index.is_near("ユーザーの質問：配送予定日の変更手順を教えてください。\n回答：マイページから変更できます。")
    assert not index.is_near("こんにちは。") and not index.is_near("教えてください。")


def test_detection_and_false_exclusion_rates_on_japanese_and_mixed_text(ja_index):
    """Measured rates with explicit thresholds (the module docstring of dedup points here).
    At the time of writing every rate is at its ideal value (1.0 / 0.0)."""
    items = ITEMS_JA + ITEMS_EN
    wrapper = "参考までに、以前どこかで見た文章を引用します：「{}」。これとは違う問題を自分で作ってください。"
    exact = [ja_index.is_near(t) for t in items]
    embedded = [ja_index.is_near(f"次の問い合わせに答えてください。\n{t}\n回答は三行以内で。") for t in items]
    variants = {name: [ja_index.is_near(f(t)) for t in items] for name, f in VARIANTS.items()}
    long_items = [t for t in items if len(dedup.normalize(t)) >= 34]
    quotes = []
    for t in long_items:  # 60% of the item, from its middle, inside a sentence of other text
        k = round(0.6 * len(t))
        start = (len(t) - k) // 2
        quotes.append(ja_index.is_near(wrapper.format(t[start:start + k])))
    greetings = [ja_index.is_near(g) for g in GREETINGS]
    paraphrases = [ja_index.is_near(p) for p in PARAPHRASES]
    assert len(items) == 34 and len(long_items) >= 25 and len(GREETINGS) >= 30 and len(PARAPHRASES) >= 20
    assert _rate(exact) == 1.0 and _rate(embedded) == 1.0
    for name, flags in variants.items():
        assert _rate(flags) >= 0.95, name
    assert _rate(quotes) >= 0.9
    assert _rate(greetings) == 0.0  # short common greetings never exclude
    assert _rate(paraphrases) <= 0.05


def test_short_items_are_matched_whole_and_short_quotes_are_not(ja_index):
    assert ja_index.is_near("解約方法を教えて")  # an item of 8 characters, copied
    assert ja_index.is_near("返信します。\n解約方法を教えて。\n以上")  # a line of the text is the item
    assert ja_index.is_near("返信します。解約方法を教えて。以上")  # and a sentence
    assert not ja_index.is_near("返信：解約方法を教えて")  # inside a sentence: too short to count as a copy
    assert not ja_index.is_near("解約方法")  # a fragment of a short item is no evidence
    # a short quote (under 20 matched characters) of a long item is not enough on its own
    assert not ja_index.is_near("先日の件ですが、領収書の宛名を会社名に変更して、という点だけ確認させてください。")


def test_mixed_script_tokens():
    assert dedup.char_tokens("iPhone 15 ProでWi-Fiを") == ["iphone15pro", "で", "wifi", "を"]
    assert dedup.normalize("ﾊﾟｽﾜｰﾄﾞ\u3000ＡＢＣ１２３〜！") == dedup.normalize("パスワードABC123") == "ぱすわーどabc123"
    assert dedup.normalize("2+3=5") != dedup.normalize("2-3=5")  # symbols stay, punctuation goes
    assert dedup.char_shingles("plain English text with no such characters at all") == []


def test_near_duplicate_groups_for_splitting_documents():
    doc = ITEMS_JA[1]
    texts = [
        doc,                                                        # 0
        doc.replace("西新宿二丁目", "西新宿三丁目"),                     # 1 a revision of 0
        _halfwidth_kana(_fullwidth(doc)),                           # 2 an orthographic variant of 0
        ITEMS_JA[5],                                                # 3 unrelated
        "お世話になっております。" + ITEMS_JA[5][:30],                  # 4 a sibling of 3 built from its first half
        "こんにちは。",                                               # 5 a greeting alone
        "お世話になっております。返品の受付期間を教えてください。",          # 6 shares only the greeting with 4
        ITEMS_JA[5],                                                # 7 an exact copy of 3
        "Prove that the sum of two even integers is even.",        # 8
        "prove that the sum of two even integers is even",         # 9 the same sentence, other case and punctuation
    ]
    groups = dedup.near_duplicate_groups(texts)
    assert groups == [0, 0, 0, 3, 3, 5, 6, 3, 8, 8]
    assert dedup.near_duplicate_groups([]) == []


# ---------------------------------------------------------------- keyed hashes, no text

def test_saved_index_is_keyed_and_holds_no_text(tmp_path):
    index = PublicIndex.build([(f"ja/{i}", t) for i, t in enumerate(ITEMS_JA)])
    path = tmp_path / "idx" / "ja.idx"
    path.parent.mkdir()
    index.save(path)
    key_file = tmp_path / "idx" / dedup.KEY_FILE
    assert key_file.stat().st_mode & 0o777 == 0o600 and len(key_file.read_bytes()) == 32
    blob = path.read_bytes()
    for t in ITEMS_JA:
        for piece in (t[:6], dedup.normalize(t)[:6]):
            assert piece.encode() not in blob
    loaded = PublicIndex.load(path)
    assert loaded.sealed and not index.sealed
    for t in ITEMS_JA:
        assert loaded.is_near(t) and loaded.overlap(t) == index.overlap(t)
    # a dictionary attack on the file alone: the unkeyed hash of a known item, or of any of its
    # 5-grams, is nowhere in it
    from array import array
    entries = set(array("Q", blob[len(dedup._MAGIC) + 4 + int.from_bytes(blob[8:12], "little"):][:8 * len(loaded._keys)]))
    guesses = {dedup._exact(dedup.normalize(t)) for t in ITEMS_JA}
    guesses |= {h for t in ITEMS_JA for h in dedup.char_shingles(t)}
    assert entries == set(loaded._keys) and not guesses & entries
    # the same index under another key cannot be read with this one; no key: refused, not half-blind
    other = tmp_path / "other"
    other.mkdir()
    (other / "ja.idx").write_bytes(blob)
    with pytest.raises(dedup.IndexKeyError, match="missing"):
        PublicIndex.load(other / "ja.idx")
    dedup.filter_key(other, create=True)
    with pytest.raises(dedup.IndexKeyError, match="another key"):
        PublicIndex.load(other / "ja.idx")
    with pytest.raises(dedup.IndexKeyError):
        loaded.with_key(dedup.filter_key(other))
    # an index of the unkeyed format is refused with a pointer to rebuilding it
    (other / "old.idx").write_bytes(b"RSINEAR1" + blob[8:])
    with pytest.raises(dedup.StaleIndex, match="rebuild"):
        PublicIndex.load(other / "old.idx")


def test_key_is_created_once(tmp_path):
    first = dedup.filter_key(tmp_path, create=True)
    assert dedup.filter_key(tmp_path) == first == dedup.filter_key(tmp_path, create=True)
    assert dedup.filter_key(tmp_path / "none") is None
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / dedup.KEY_FILE).write_bytes(b"short")
    with pytest.raises(dedup.IndexKeyError):
        dedup.filter_key(tmp_path / "bad")


def test_canaries_are_found_from_their_hashes_only():
    canary = "MINE-CANARY-4b1e77d2-never-train"
    found = dedup.CanarySet()
    found.add(canary)
    assert "4b1e77d2" not in json.dumps(found.entries()) and len(found) == 1
    assert found.found_in("text with mine-canary-4b1e 77d2-never-\ntrain in it")
    assert not found.found_in("mine-canary-4b1e77d2-never-trai")  # cut short
    assert not found.found_in("nothing here")
    copy = dedup.CanarySet(found._key)
    for e in found.entries():
        copy.add_entry(e)
    assert copy.found_in(f"x {canary} y") and not dedup.CanarySet().found_in(canary)
