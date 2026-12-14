"""
Shared Amharic text rules: normalisation, tokenisation, sentence splitting and
<UNK> classes.

Every component (WIC preprocessing, the HMM, the command-line tagger and the
GPAC pipeline) imports from this single module, so the *same* rules are applied
to training data and to new text (Task 4.3, Task 6.2).
"""
import re
import unicodedata

# --------------------------------------------------------------------------
# 1. Character normalisation
# --------------------------------------------------------------------------
# C1 control characters (U+0080-U+009F) are mis-decoded Windows-1252 bytes
# that leaked into a few WIC tokens. U+0093/U+0094 were curly quotes.
_C1_QUOTES = {"\u0093": '"', "\u0094": '"', "\u0091": "'", "\u0092": "'"}
_C1_RE = re.compile("[\u0080-\u009f]")

# Ethiopic word separator / full stop variants
_FULLSTOP_RE = re.compile(r"(፡\s*፡|::)")          # "፡፡" or "::" written for "።"
_WS_RE = re.compile(r"\s+")

# Homophone letter families (optional, chosen on validation).
# Each pair maps a whole 7-order row (base code point) onto another row.
_HOMOPHONE_ROWS = [
    (0x1210, 0x1200),  # ሐ-row -> ሀ-row
    (0x1280, 0x1200),  # ኀ-row -> ሀ-row
    (0x1220, 0x1230),  # ሠ-row -> ሰ-row
    (0x12D0, 0x12A0),  # ዐ-row -> አ-row
    (0x1340, 0x1338),  # ፀ-row -> ጸ-row
]
_HOMOPHONE_MAP = {}
for src, dst in _HOMOPHONE_ROWS:
    for order in range(7):
        _HOMOPHONE_MAP[chr(src + order)] = chr(dst + order)
_HOMOPHONE_TABLE = str.maketrans(_HOMOPHONE_MAP)


def normalise(text: str, homophones: bool = False) -> str:
    """Normalise one string (a token or raw text).

    * Unicode NFC
    * C1 control characters: curly quotes -> ASCII quotes, others removed
    * "፡፡" / "::" -> "።"
    * internal whitespace collapsed to one space, ends stripped
    * optional homophone folding (ሐ/ኀ->ሀ, ሠ->ሰ, ዐ->አ, ፀ->ጸ)
    """
    text = unicodedata.normalize("NFC", text)
    for k, v in _C1_QUOTES.items():
        text = text.replace(k, v)
    text = _C1_RE.sub("", text)
    text = _FULLSTOP_RE.sub("።", text)
    text = _WS_RE.sub(" ", text).strip()
    if homophones:
        text = text.translate(_HOMOPHONE_TABLE)
    return text


# --------------------------------------------------------------------------
# 2. Tokenisation of raw text (tagger tool, GPAC)
# --------------------------------------------------------------------------
# Punctuation that WIC writes as separate PUNC tokens.
SENT_END = {"።", "?", "!", "፧"}
PUNCT_CHARS = "።፣፤፥፦፧፨!?\"“”‘’«»()[]{}/;,:"
_PUNCT_RE = re.compile("([" + re.escape(PUNCT_CHARS) + "])")


def tokenise(text: str, homophones: bool = False) -> list:
    """Split a raw Amharic string into WIC-style tokens.

    Rules (mirroring the WIC annotation): every punctuation mark in
    PUNCT_CHARS becomes its own token; words are separated by whitespace;
    hyphens and decimal points stay inside words (WIC: "ስነ-", "8.5621").
    A lone "፡" (old word separator) is treated as whitespace.
    """
    text = normalise(text, homophones)
    text = text.replace("፡", " ")
    text = _PUNCT_RE.sub(r" \1 ", text)
    return [t for t in text.split(" ") if t]


def split_sentences(tokens: list) -> list:
    """Group a token list into sentences, closing after ።, ?, ! or ፧."""
    sents, cur = [], []
    for tok in tokens:
        cur.append(tok)
        if tok in SENT_END:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents


def is_sentence_end(word: str) -> bool:
    """WIC sentence boundary test: token is, or ends with, a full stop/?/!."""
    return bool(word) and word[-1] in SENT_END


# --------------------------------------------------------------------------
# 3. Unknown-word classes (Task 2E, optional extension)
# --------------------------------------------------------------------------
UNK = "<UNK>"
_ETHIOPIC = re.compile("[ሀ-፿]")
_LATIN = re.compile("[A-Za-z]")
_DIGIT = re.compile(r"[0-9፩-፼]")


def unk_class(word: str) -> str:
    """Map an unseen word to an <UNK-...> class by surface features.

    Classes follow common Amharic morphology:
      digits                          -> <UNK-NUM>   (numbers: NUMCR / NUMP)
      only punctuation                -> <UNK-PUNC>
      Latin letters                   -> <UNK-LATIN> (foreign names)
      prefix የሚ/የተ/የማ/የሚያ             -> <UNK-YEMI>  (relative verbs VREL)
      prefix የ                         -> <UNK-YE>    (genitive: NP)
      prefix በ/ለ/ከ/እንደ/ስለ/ወደ          -> <UNK-PREP>  (prep. attached: NP/VP)
      suffix ና / ም                    -> <UNK-CONJ>  (conj. attached: NC/..C)
      suffix ዋል/ል/ሉ/ች/ቷል/ነው            -> <UNK-VFIN>  (finite verbs V)
      suffix ዎች/ኦች/ች (plural)          -> <UNK-PL>    (plural nouns)
      suffix ት/ነት/ቱ/ው (nominal)        -> <UNK-NOM>
      anything else                   -> <UNK>
    """
    if _DIGIT.search(word):
        return "<UNK-NUM>"
    if word and all(unicodedata.category(c).startswith(("P", "S")) or c in PUNCT_CHARS for c in word):
        return "<UNK-PUNC>"
    if _LATIN.search(word) and not _ETHIOPIC.search(word):
        return "<UNK-LATIN>"
    if word.startswith(("የሚ", "የተ", "የማ", "ያ")):
        return "<UNK-YEMI>"
    if word.startswith("የ"):
        return "<UNK-YE>"
    if word.startswith(("በ", "ለ", "ከ", "እንደ", "ስለ", "ወደ")):
        return "<UNK-PREP>"
    if word.endswith(("ና", "ም")):
        return "<UNK-CONJ>"
    if word.endswith(("ዋል", "ቷል", "ል", "ሉ", "ነው")):
        return "<UNK-VFIN>"
    if word.endswith(("ዎች", "ች")):
        return "<UNK-PL>"
    if word.endswith(("ነት", "ት", "ቱ", "ው")):
        return "<UNK-NOM>"
    return UNK


UNK_CLASSES = ["<UNK-NUM>", "<UNK-PUNC>", "<UNK-LATIN>", "<UNK-YEMI>", "<UNK-YE>",
               "<UNK-PREP>", "<UNK-CONJ>", "<UNK-VFIN>", "<UNK-PL>", "<UNK-NOM>", UNK]


def is_unk_token(sym: str) -> bool:
    return sym.startswith("<UNK")
