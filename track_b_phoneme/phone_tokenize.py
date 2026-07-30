"""Tie-bar-safe IPA phone tokenizer for the Monpa `twm` transcription tier.

The raw transcriptions mix genuine phones (including two-base tie-bar
affricates like `t͡ʃ`, `d͡ʒ`, `t͡s`, and modified consonants like `tʰ`, `kʲ`,
nasalized/voiceless vowels like `ẽ`, `n̥`, and length `aː`-style `a:`) with a
few transcription-convention symbols that are not phones at all:

  '???'  unintelligible speech (excluded entirely, not a phone)
  '-'    disfluency/cutoff marker (dropped)

Because HF's `Wav2Vec2CTCTokenizer` tokenizes by raw Unicode codepoint, a
multi-codepoint phone like `t͡ʃ` would otherwise get silently split into
`t` + `͡` + `ʃ` as three separate CTC labels. To keep each phone atomic we
map every distinct phone in the training data to a single Private-Use-Area
surrogate character; `vocab.json` is built over those surrogates, and
`phone_map.json` records the surrogate -> real-phone mapping so hypotheses
can be mapped back to real IPA for scoring/reporting.
"""
import unicodedata

TIE_BAR = "͡"
COMBINING_MODIFIERS = set(
    chr(c) for c in range(0x0300, 0x0370)
)  # combining diacritical marks block (nasalization, voicelessness, etc.)
LETTER_MODIFIERS = {"ʰ", "ʲ"}  # ʰ aspiration, ʲ palatalization
LENGTH_MARK = ":"
UNCLEAR_MARKER = "???"
DISFLUENCY_CHARS = {"-"}

PUA_START = 0xE000


def is_unclear(text):
    return UNCLEAR_MARKER in text


def flatten_phones(text):
    """IPA text -> flat space-joined phone string (word boundaries dropped),
    tie-bar-safe. Matches the granularity of decode_surrogates() output, so
    ref/hyp can be scored as a genuine phone-level PER via jiwer.wer."""
    return " ".join(p for word_phones in tokenize_text(text) for p in word_phones)


def tokenize_word(word):
    """Split one whitespace-delimited word into a list of atomic phone strings."""
    phones = []
    i = 0
    n = len(word)
    while i < n:
        c = word[i]
        if c in DISFLUENCY_CHARS:
            i += 1
            continue
        tok = c
        i += 1
        if i < n and word[i] == TIE_BAR and i + 1 < n:
            tok += word[i] + word[i + 1]
            i += 2
        while i < n and (word[i] in COMBINING_MODIFIERS or word[i] in LETTER_MODIFIERS or word[i] == LENGTH_MARK):
            tok += word[i]
            i += 1
        phones.append(unicodedata.normalize("NFC", tok))
    return phones


def tokenize_text(text):
    """Split whitespace-separated words into a flat list of (word_idx-tagged) phones.

    Returns a list of lists (one inner list of phones per word), so callers
    can rejoin with '|' word boundaries as needed.
    """
    return [tokenize_word(w) for w in text.split() if w]


class PhoneVocab:
    """Bidirectional phone <-> single-char PUA surrogate mapping."""

    def __init__(self, phones):
        phones = sorted(set(phones))
        self.phone_to_surrogate = {p: chr(PUA_START + i) for i, p in enumerate(phones)}
        self.surrogate_to_phone = {v: k for k, v in self.phone_to_surrogate.items()}

    @classmethod
    def from_texts(cls, texts):
        phones = set()
        for t in texts:
            if is_unclear(t):
                continue
            for word_phones in tokenize_text(t):
                phones.update(word_phones)
        return cls(phones)

    def encode(self, text):
        """IPA text -> surrogate string, words separated by a literal space."""
        words = []
        for word_phones in tokenize_text(text):
            surrogates = [self.phone_to_surrogate.get(p, "[UNK]") for p in word_phones]
            words.append("".join(s if s != "[UNK]" else "�" for s in surrogates))
        return " ".join(words)

    def decode(self, surrogate_text):
        """Surrogate string (as produced by CTC decode) -> real IPA phones, space-separated."""
        phones = []
        for ch in surrogate_text:
            if ch == "|" or ch == " ":
                continue
            phones.append(self.surrogate_to_phone.get(ch, "?"))
        return " ".join(phones)

    def to_vocab_json(self):
        # "|" reserved as id 0 (word delimiter), matching the dis/lmk vocab.json convention.
        vocab = {"|": 0}
        for i, surrogate in enumerate(sorted(self.surrogate_to_phone)):
            vocab[surrogate] = i + 1
        vocab["[UNK]"] = len(vocab)
        vocab["[PAD]"] = len(vocab) + 1
        return vocab
