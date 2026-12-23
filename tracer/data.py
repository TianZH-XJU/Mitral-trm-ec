"""Minimal data helpers: COGS loading, vocabularies and exact match."""
from collections import Counter

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def tokenize_lf(logical_form):
    """Split a COGS logical form on spaces and stand-alone parentheses."""
    out = []
    for tok in logical_form.split():
        buf = ""
        for ch in tok:
            if ch in "()":
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(ch)
            else:
                buf += ch
        if buf:
            out.append(buf)
    return out


def load_cogs(path):
    """Read a COGS TSV. Returns ``[(source_tokens, target_tokens, category)]``."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            src, lf, cat = line.split("\t")
            pairs.append((src.split(), tokenize_lf(lf), cat))
    return pairs


def build_vocab(pairs, side):
    """``(itos, stoi)`` for side 0 (source) or 1 (target) of the pairs."""
    counter = Counter(tok for p in pairs for tok in p[side])
    itos = SPECIALS + sorted(counter)
    return itos, {t: i for i, t in enumerate(itos)}


def to_ids(tokens, stoi):
    return [stoi.get(t, UNK) for t in tokens]


def exact_match(hypothesis, reference):
    """COGS exact match: the token sequences must be identical."""
    return list(hypothesis) == list(reference)


def ids_to_tokens(ids, itos):
    """Inverse of :func:`to_ids`, stopping at EOS or padding."""
    toks = []
    for i in ids:
        if i in (EOS, PAD):
            break
        toks.append(itos[i])
    return toks


class VerbSkeletonGrouper:
    """Cluster key of a COGS sentence, derived from the training split only.

    The paper's bootstrap intervals resample these keys instead of single
    examples. A key replaces each noun and each proper name by ``<ARG>``
    and maps inflected verbs and thematic roles back to their base form, so
    that sentences built on the same template land in one group.

    Parameters
    ----------
    train_pairs : ``[(source_tokens, target_tokens, category)]``
        The training split. Nouns, verbs and inflections are read from it;
        nothing is learned from the evaluated data.
    """

    FUNCTION_WORDS = {"a", "the", "an", "and", "or", "that", "was", "were",
                      "to", "by", "of", "in", "on", "beside", "behind", ".",
                      "'s", "is", "did", "do", "does", "n’t", "not", "some"}

    def __init__(self, train_pairs):
        nouns, verbs, proper = set(), set(), set()
        for src, tgt, _ in train_pairs:
            for i in range(len(tgt) - 1):
                if tgt[i + 1] == "(":
                    nouns.add(tgt[i])
            for i in range(len(tgt) - 2):
                if (tgt[i + 1] == "." and i + 2 < len(tgt)
                        and tgt[i + 2].isalpha() and tgt[i] not in nouns):
                    verbs.add(tgt[i])
            for j, tok in enumerate(src):
                if tok[0].isupper() and not (
                        j == 0 and tok.lower() in ("a", "the", "some", "an")):
                    proper.add(tok)
        coverage = {}
        for src, tgt, _ in train_pairs:
            present = {w for w in verbs if w in tgt}
            for tok in src:
                if (tok not in verbs and tok not in nouns
                        and tok not in self.FUNCTION_WORDS
                        and tok not in proper and not tok[0].isupper()):
                    for v in present:
                        coverage.setdefault(tok, {}).setdefault(v, 0)
                        coverage[tok][v] += 1
        inflection = {}
        for tok, counts in coverage.items():
            top = sorted(counts.items(), key=lambda kv: -kv[1])
            if len(top) == 1 or top[0][1] > top[1][1]:
                inflection[tok] = top[0][0]
        self._nouns, self._verbs, self._proper = nouns, verbs, proper
        self._inflection = inflection

    def key(self, source_tokens):
        out = []
        for tok in source_tokens:
            verb = self._inflection.get(
                tok, tok if tok in self._verbs else None)
            if tok in self._proper:
                out.append("<ARG>")
            elif verb is not None and verb not in self.FUNCTION_WORDS:
                out.append(verb)
            elif tok in self.FUNCTION_WORDS:
                out.append(tok.lower())
            else:
                out.append("<ARG>")
        return " ".join(out)

    __call__ = key
