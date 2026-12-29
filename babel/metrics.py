"""Numbers that describe a language. Everything is per seed."""
import numpy as np

from .bots import N_ATTR, N_OBJ, joint, make_receiver, pack


def noise_matrix(vocab, length, flip):
    """P(heard message | sent message) when each symbol is replaced, with
    probability flip, by a different symbol chosen at random."""
    one = np.full((vocab, vocab), flip / (vocab - 1))
    np.fill_diagonal(one, 1 - flip)
    out = one
    for _ in range(length - 1):
        out = np.kron(out, one)
    return out


def accuracy(sender_table, receiver_table, channel=None):
    """Exact expected accuracy (no sampling), averaged over objects.
    Inputs are Bot.table() outputs for matching contexts: [seeds, contexts, ...]."""
    said = joint(sender_table)  # [seeds, contexts, objects, messages]
    if channel is not None:
        said = said @ channel
    guess = joint(receiver_table)  # [seeds, contexts, messages, objects]
    return np.einsum("scom,scmo->sc", said, guess) / N_OBJ


def codes(sender_table):
    """The dictionary: most likely symbol at each position, [seeds, objects, length]."""
    return sender_table[:, 0].argmax(-1)


def distinct_symbols(code):
    return np.array([len(np.unique(c)) for c in code])


def distinct_words(code):
    return np.array([len(np.unique(c, axis=0)) for c in code])


def _ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


_A, _B = np.triu_indices(N_OBJ, 1)
_ATTR = np.stack([np.arange(N_OBJ) // N_ATTR, np.arange(N_OBJ) % N_ATTR], 1)
_MEANING_RANKS = _ranks((_ATTR[_A] != _ATTR[_B]).sum(1))


def topsim(code):
    """Topographic similarity (Brighton & Kirby 2006): Spearman correlation between
    'how different are two objects' and 'how different are their words'.
    1 = similar things get similar words. NaN if every pair of words is equally far apart."""
    out = []
    for c in code:
        d = _ranks((c[_A] != c[_B]).sum(1))
        out.append(np.nan if d.std() == 0 else np.corrcoef(d, _MEANING_RANKS)[0, 1])
    return np.array(out)


def outsider(sender, vocab, length, lessons, rngs, style="table", lr=1.0):
    """Readability: accuracy of a brand-new receiver that never played with the sender.
    It first overhears `lessons` labelled examples (object, message). lessons=0 is
    the strict version, and equals chance because an untrained bot can only guess."""
    seeds = len(rngs)
    new = make_receiver(seeds, vocab, length, style)
    zero = np.zeros(seeds, int)
    u = np.stack([r.random((lessons, 1 + length)) for r in rngs], 1)
    for t in range(lessons):
        obj = (u[t, :, 0] * N_OBJ).astype(int)
        word, _ = sender.act(zero, obj, u[t, :, 1:])
        msg = pack(word, vocab)
        target = obj[:, None] if style == "table" else np.stack(
            [obj // N_ATTR, obj % N_ATTR], 1)
        new.learn(zero, msg, target, new.probs(zero, msg), np.full(seeds, lr))
    return accuracy(sender.table()[:, :1], new.table())[:, 0]
