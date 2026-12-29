"""Iterated learning: each generation learns only from the previous one's messages."""
import numpy as np

from . import metrics
from .bots import N_ATTR, N_OBJ, make_receiver, make_sender, pack
from .game import Config, train

EPOCHS = 5


def teach(old_sender, seeds, gen, lessons, cfg):
    """Fresh bots see `lessons` (object, message) pairs from the old sender.
    The sender learns object -> message, the receiver learns message -> object."""
    n, zero = len(seeds), np.zeros(len(seeds), int)
    rngs = [np.random.default_rng([s, gen, 1]) for s in seeds]
    sender = make_sender(n, cfg.vocab, cfg.length, cfg.style)
    receiver = make_receiver(n, cfg.vocab, cfg.length, cfg.style)
    # Tiny random hunches, so an untaught object gets a random word, not always "AA".
    for bot in (sender, receiver):
        bot.theta += 0.1 * np.stack([r.normal(size=bot.theta.shape[1:]) for r in rngs])
    u = np.stack([r.random((lessons, 1 + cfg.length)) for r in rngs], 1)
    obj = (u[:, :, 0] * N_OBJ).astype(int)
    words = [old_sender.act(zero, obj[i], u[i, :, 1:])[0] for i in range(lessons)]
    step = np.full(n, 1.0)
    for _ in range(EPOCHS):
        for o, w in zip(obj, words):
            m = pack(w, cfg.vocab)
            target = o[:, None] if cfg.style == "table" else np.stack(
                [o // N_ATTR, o % N_ATTR], 1)
            sender.learn(zero, o, w, sender.probs(zero, o), step)
            receiver.learn(zero, m, target, receiver.probs(zero, m), step)
    return sender, receiver


def run(seeds, style, lessons, play, generations=10, founder_rounds=5000):
    """Returns the history over generations. play = practice rounds after the lessons."""
    cfg = Config(rounds=founder_rounds, style=style, evals=1)
    _, (sender, receiver, _) = train(cfg, seeds)
    rows = []
    for gen in range(generations + 1):
        if gen:
            sender, receiver = teach(sender, seeds, gen, lessons, cfg)
            if play:
                train(Config(rounds=play, style=style, evals=1),
                      [[s, gen, 2] for s in seeds], sender, receiver)
        s = sender.table()
        rows.append((metrics.accuracy(s, receiver.table())[:, 0], metrics.codes(s)))
    acc, code = zip(*rows)
    return {"round": np.arange(generations + 1), "acc": np.array(acc), "code": np.array(code)}
