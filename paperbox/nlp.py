from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from janome.tokenizer import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# NOTE:
# - is_probably_japanese() に依存すると「文書の一部に英字が多い」等で誤判定が起き、
#   英語トークナイズ側に倒れて日本語語彙が消える -> cosine 0 が起き得る。
# - ここでは "ハイブリッド" にして事故を根絶する。
# from .utils import is_probably_japanese

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?\.])\s+|\n+")
_word_re = re.compile(r"[A-Za-z][A-Za-z0-9\-']{1,}")
_japanese_char_re = re.compile(r"[ぁ-んァ-ン一-龥]")

_JA_TOKENIZER = Tokenizer(wakati=True)

EN_STOP = set([
    "the","a","an","and","or","to","of","in","for","on","with","as","by","at","from",
    "is","are","was","were","be","been","being","this","that","these","those","it",
    "we","you","they","i","he","she","them","his","her","their","our","your",
])

JA_STOP = set([
    "これ","それ","あれ","こと","ため","よう","もの","ところ","そして","しかし","また",
    "です","ます","する","いる","ある","なる","できる","られる","など","にて","による",
])

def _norm(text: str) -> str:
    # 表記ゆれ（全角英数、互換文字など）を寄せる
    return unicodedata.normalize("NFKC", text)

def _is_noise_token(tok: str) -> bool:
    # 記号だらけ/空白だらけを落とす
    t = tok.strip()
    if not t:
        return True
    # 数字だけ・記号だけを除外
    if all(ch.isdigit() for ch in t):
        return True
    # 日本語/英字/数字いずれも含まない（記号のみ）ならノイズ扱い
    if not re.search(r"[A-Za-z0-9ぁ-んァ-ン一-龥]", t):
        return True
    return False

def split_sentences(text: str) -> List[str]:
    text = _norm(text)
    raw = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s and s.strip()]
    # merge tiny fragments
    out: List[str] = []
    buf = ""
    for s in raw:
        if len(s) < 20 and buf:
            buf = (buf + " " + s).strip()
        else:
            if buf:
                out.append(buf)
            buf = s
    if buf:
        out.append(buf)
    return out

def tokenize(text: str) -> List[str]:
    """
    Hybrid tokenizer:
      - Japanese: Janome wakati
      - English-ish: regex words
    This avoids "doc-level language misclassification" that can cause cosine=0.000.
    """
    text = _norm(text)

    toks: List[str] = []

    # 1) Japanese tokens (Janome)
    try:
        ja = [t for t in _JA_TOKENIZER.tokenize(text) if t.strip()]
    except Exception:
        ja = []

    for t in ja:
        t = t.strip()
        if _is_noise_token(t):
            continue
        # 日本語が含まれている or 長さ>=2 を基本採用
        # (Janome は英字断片も返すので、英字のみは英語側に任せてもいいが、
        #  ここでは落としすぎを避けるため「長さ>=2」も拾う)
        if t in JA_STOP:
            continue
        if len(t) <= 1:
            continue
        # 記号比率が高いものは除外（例: "――" 等）
        if not re.search(r"[A-Za-z0-9ぁ-んァ-ン一-龥]", t):
            continue
        toks.append(t)

    # 2) English-ish tokens (regex)
    en = [m.group(0).lower() for m in _word_re.finditer(text)]
    for t in en:
        if t in EN_STOP:
            continue
        if len(t) <= 2:
            continue
        toks.append(t)

    return toks

def summarize(text: str, sentences: int = 7) -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    # score sentences by token frequency
    freq = {}
    for tok in tokenize(text):
        freq[tok] = freq.get(tok, 0) + 1
    if not freq:
        # fallback: head
        return "\n".join(sents[:sentences])

    maxf = max(freq.values())
    for k in list(freq.keys()):
        freq[k] = freq[k] / maxf

    scored: List[Tuple[int, float]] = []
    for i, s in enumerate(sents):
        toks = tokenize(s)
        if not toks:
            scored.append((i, 0.0))
            continue
        score = sum(freq.get(t, 0.0) for t in toks) / (1.0 + math.log(1 + len(toks)))
        scored.append((i, score))

    top_idx = sorted(sorted(scored, key=lambda x: x[1], reverse=True)[:sentences], key=lambda x: x[0])
    chosen = [sents[i] for i, _ in top_idx]
    return "\n".join(chosen).strip()

@dataclass(frozen=True)
class CompareResult:
    similarity: float
    common_terms: List[Tuple[str, float]]
    doc1_unique_terms: List[Tuple[str, float]]
    doc2_unique_terms: List[Tuple[str, float]]

def _make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,   # custom tokenizer を使うので無効化（warning抑止）
        lowercase=False,
        min_df=1,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,    # 頻出語の支配を弱めて比較を安定化
        norm="l2",
    )

def compare_texts(text1: str, text2: str, top_terms: int = 15) -> CompareResult:
    vec = _make_vectorizer()
    X = vec.fit_transform([_norm(text1), _norm(text2)])
    sim = float(cosine_similarity(X[0], X[1])[0][0])

    feature_names = np.array(vec.get_feature_names_out())
    v1 = X[0].toarray().ravel()
    v2 = X[1].toarray().ravel()

    common = np.minimum(v1, v2)
    c_idx = common.argsort()[::-1][:top_terms]
    common_terms = [(feature_names[i], float(common[i])) for i in c_idx if common[i] > 0]

    u1 = np.maximum(v1 - v2, 0.0)
    u1_idx = u1.argsort()[::-1][:top_terms]
    doc1_unique = [(feature_names[i], float(u1[i])) for i in u1_idx if u1[i] > 0]

    u2 = np.maximum(v2 - v1, 0.0)
    u2_idx = u2.argsort()[::-1][:top_terms]
    doc2_unique = [(feature_names[i], float(u2[i])) for i in u2_idx if u2[i] > 0]

    return CompareResult(
        similarity=sim,
        common_terms=common_terms,
        doc1_unique_terms=doc1_unique,
        doc2_unique_terms=doc2_unique,
    )

def pairwise_similarity(texts: Sequence[str]) -> np.ndarray:
    vec = _make_vectorizer()
    X = vec.fit_transform([_norm(t) for t in texts])
    return cosine_similarity(X)

