"""The world and the one kind of learner that every bot in the project uses."""
import numpy as np

COLORS = ["red", "green", "blue"]
SHAPES = ["circle", "square", "triangle"]
N_ATTR = 3
N_OBJ = N_ATTR * N_ATTR
OBJECTS = [f"{c} {s}" for c in COLORS for s in SHAPES]  # object id = 3 * color + shape
CHANCE = 1 / N_OBJ


class Bot:
    """A softmax policy stored in a table, trained by policy gradient.

    theta has shape [seeds, contexts, features, heads, options].
    An input switches on some features; their rows are added up to give logits.
    A sender has one head per message position and one option per symbol.
    Every seed is an independent copy; they are stacked only for speed.
    """

    def __init__(self, seeds, contexts, input_features, heads, options):
        self.inputs = np.asarray(input_features)  # [inputs, active features]
        self.theta = np.zeros((seeds, contexts, self.inputs.max() + 1, heads, options))
        self.banned = np.zeros((seeds, options), bool)
        self.rows = np.arange(seeds)
        self.options = np.arange(options)

    def _softmax(self, logits, banned):
        if self.banned.any():
            logits = np.where(banned, -np.inf, logits)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def probs(self, context, x):
        """Action probabilities for one input per seed: [seeds, heads, options]."""
        features = self.inputs[x].T
        logits = self.theta[self.rows, context, features[0]]
        for f in features[1:]:
            logits = logits + self.theta[self.rows, context, f]
        return self._softmax(logits, self.banned[:, None])

    def act(self, context, x, u):
        """Sample one action per head, using uniform numbers u [seeds, heads]."""
        p = self.probs(context, x)
        action = (u[..., None] > p.cumsum(-1)).sum(-1)
        # Rounding can leave the total just below 1; fall back to the likeliest option.
        action = np.where(action >= p.shape[-1], p.argmax(-1), action)
        return action, p

    def learn(self, context, x, action, p, step):
        """theta += step * grad log p(action). step = lr * advantage for RL,
        or just lr when copying a teacher's example."""
        chosen = action[..., None] == self.options  # one-hot
        grad = (chosen - p) * step[:, None, None]
        for f in self.inputs[x].T:
            self.theta[self.rows, context, f] += grad

    def table(self):
        """Probabilities for every input: [seeds, contexts, inputs, heads, options]."""
        logits = self.theta[:, :, self.inputs].sum(3)
        return self._softmax(logits, self.banned[:, None, None, None])


def make_sender(seeds, vocab, length, style="table", contexts=1):
    """'table' memorises each object separately; 'parts' only sees color and shape."""
    if style == "table":
        inputs = [[o] for o in range(N_OBJ)]
    else:
        inputs = [[o // N_ATTR, N_ATTR + o % N_ATTR] for o in range(N_OBJ)]
    return Bot(seeds, contexts, inputs, length, vocab)


def make_receiver(seeds, vocab, length, style="table", contexts=1):
    """'table' memorises whole messages; 'parts' reads symbols, guesses color and shape."""
    n = vocab ** length
    if style == "table":
        return Bot(seeds, contexts, [[m] for m in range(n)], 1, N_OBJ)
    digits = np.stack(np.unravel_index(np.arange(n), (vocab,) * length), 1)
    return Bot(seeds, contexts, digits + vocab * np.arange(length), 2, N_ATTR)


def pack(digits, base):
    """Turn a list of digits per seed into one id, e.g. symbols -> message id."""
    out = 0
    for i in range(digits.shape[1]):
        out = out * base + digits[:, i]
    return out


def joint(p):
    """Independent heads [..., heads, options] -> one distribution over combinations."""
    out = p[..., 0, :]
    for h in range(1, p.shape[-2]):
        out = (out[..., :, None] * p[..., h, None, :]).reshape(*out.shape[:-1], -1)
    return out
