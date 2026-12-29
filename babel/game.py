"""The signaling game and every rule-bending variant of it."""
from dataclasses import dataclass

import numpy as np

from . import metrics
from .bots import N_ATTR, N_OBJ, joint, make_receiver, make_sender, pack


@dataclass
class Config:
    rounds: int = 20000
    vocab: int = 5
    length: int = 2
    lr: float = 0.5
    style: str = "table"        # "table" or "parts", see bots.py
    # a. liar: on this share of rounds the sender is paid when the receiver is WRONG
    liar_rate: float = 0.0
    liar_knows: bool = False    # can the sender see which rounds are lying rounds?
    # b. eavesdropper
    eve: bool = False
    hide: float = 0.0           # sender loses this much whenever Eve guesses right
    keys: int = 1               # secret shared by sender and receiver, unseen by Eve
    # d. lazy: price per spoken symbol. Symbol 0 is then silence and is free.
    cost: float = 0.0
    cost_from: int = 0
    # e. noise and taboo
    flip: float = 0.0
    ban_at: int = -1            # round at which the most-used symbol is banned
    evals: int = 100


def train(cfg, seeds, sender=None, receiver=None):
    """Play cfg.rounds games for each seed. Returns (history, bots).
    Pass existing bots to continue from what they already know."""
    n = len(seeds)
    rngs = [np.random.default_rng(s) for s in seeds]
    contexts = 2 if cfg.liar_knows else cfg.keys
    sender = sender or make_sender(n, cfg.vocab, cfg.length, cfg.style, contexts)
    receiver = receiver or make_receiver(n, cfg.vocab, cfg.length, cfg.style, cfg.keys)
    eve = make_receiver(n, cfg.vocab, cfg.length, cfg.style) if cfg.eve else None
    zero = np.zeros(n, int)
    base_s, base_r, base_e = np.zeros(n), np.zeros(n), np.zeros(n)
    history = {"round": []}
    every = max(1, cfg.rounds // cfg.evals)
    heads = receiver.theta.shape[3]
    draws = 3 + 3 * cfg.length + 2 * heads

    def guess(bot, ctx, heard, u):
        act, p = bot.act(ctx, heard, u)
        return act, p, pack(act, N_ATTR if heads == 2 else N_OBJ)

    for start in range(0, cfg.rounds, 1000):
        size = min(1000, cfg.rounds - start)
        # Each seed has its own random stream, so a seed gives the same run in any batch.
        chunk = np.stack([r.random((size, draws)) for r in rngs], 1)
        for i in range(size):
            t, u = start + i, chunk[i]
            if t == cfg.ban_at:
                ban_most_used(sender)
            if t % every == 0:
                snapshot(history, t, cfg, sender, receiver, eve)

            obj = (u[:, 0] * N_OBJ).astype(int)
            key = (u[:, 1] * cfg.keys).astype(int)
            lying = u[:, 2] < cfg.liar_rate
            ctx = lying.astype(int) if cfg.liar_knows else key
            a, b = 3, 3 + cfg.length
            word, p_s = sender.act(ctx, obj, u[:, a:b])
            heard = word
            if cfg.flip:
                flips = u[:, b:b + cfg.length] < cfg.flip
                shift = 1 + (u[:, b + cfg.length:b + 2 * cfg.length] * (cfg.vocab - 1)).astype(int)
                heard = np.where(flips, (word + shift) % cfg.vocab, word)
            b += 2 * cfg.length
            msg = pack(heard, cfg.vocab)

            act_r, p_r, said = guess(receiver, key, msg, u[:, b:b + heads])
            right = (said == obj).astype(float)
            pay_s = np.where(lying, 1 - right, right)
            if cfg.cost and t >= cfg.cost_from:
                pay_s = pay_s - cfg.cost * (word != 0).sum(1)
            if eve:
                act_e, p_e, said_e = guess(eve, zero, msg, u[:, b + heads:b + 2 * heads])
                eve_right = (said_e == obj).astype(float)
                pay_s = pay_s - cfg.hide * eve_right
                eve.learn(zero, msg, act_e, p_e, cfg.lr * (eve_right - base_e))
                base_e += 0.01 * (eve_right - base_e)

            sender.learn(ctx, obj, word, p_s, cfg.lr * (pay_s - base_s))
            receiver.learn(key, msg, act_r, p_r, cfg.lr * (right - base_r))
            base_s += 0.01 * (pay_s - base_s)
            base_r += 0.01 * (right - base_r)
    snapshot(history, cfg.rounds, cfg, sender, receiver, eve)
    return {k: np.array(v) for k, v in history.items()}, (sender, receiver, eve)


def ban_most_used(sender):
    use = sender.table()[:, 0].sum((1, 2))
    sender.banned[np.arange(len(use)), use.argmax(1)] = True


def snapshot(history, t, cfg, sender, receiver, eve):
    """Measure the current language exactly from the two probability tables."""
    channel = metrics.noise_matrix(cfg.vocab, cfg.length, cfg.flip) if cfg.flip else None
    s, r = sender.table(), receiver.table()
    per_context = metrics.accuracy(s, r, channel)
    row = {"round": t, "code": metrics.codes(s),
           "spoken": (1 - s[:, 0, :, :, 0]).sum(-1).mean(-1)}
    if cfg.liar_knows:
        row["acc_honest"], row["acc_lying"] = per_context.T
        row["acc"] = per_context @ [1 - cfg.liar_rate, cfg.liar_rate]
    else:
        row["acc"] = per_context.mean(1)
    # Listening: how far the guess moves with the message (0 = message ignored).
    g = joint(r)[:, 0]
    row["listening"] = 0.5 * np.abs(g - g.mean(1, keepdims=True)).sum(-1).mean(1)
    if eve:
        row["eve"] = metrics.accuracy(s, np.repeat(eve.table(), cfg.keys, 1)).mean(1)
    for k, v in row.items():
        history.setdefault(k, []).append(v)
