from ml.training.model import Vocabulary


def test_vocab_encode_decode_roundtrip():
    # "world" has no consecutive duplicate chars, so CTC collapse is a no-op
    vocab = Vocabulary.from_labels(["hello", "world"])
    encoded = vocab.encode("world")
    assert vocab.decode(encoded) == "world"


def test_vocab_blank_at_index_zero():
    vocab = Vocabulary.from_labels(["abc"])
    assert vocab._chars[0] == Vocabulary.BLANK_TOKEN


def test_vocab_len_includes_blank():
    vocab = Vocabulary.from_labels(["abc"])
    unique_chars = set("abc")
    assert len(vocab) == len(unique_chars) + 1


def test_ctc_collapse_removes_duplicates():
    vocab = Vocabulary.from_labels(["ab"])
    a_idx = vocab._char2idx["a"]
    b_idx = vocab._char2idx["b"]
    # sequence: a a b b a → should decode to "aba"
    result = vocab.decode([a_idx, a_idx, b_idx, b_idx, a_idx])
    assert result == "aba"


def test_ctc_collapse_strips_blanks():
    vocab = Vocabulary.from_labels(["ab"])
    blank = vocab._char2idx[Vocabulary.BLANK_TOKEN]
    a_idx = vocab._char2idx["a"]
    b_idx = vocab._char2idx["b"]
    result = vocab.decode([blank, a_idx, blank, b_idx, blank])
    assert result == "ab"


def test_encode_unknown_char_skipped():
    vocab = Vocabulary.from_labels(["abc"])
    encoded = vocab.encode("aXb")
    decoded = vocab.decode(encoded)
    assert decoded == "ab"
