import numpy as np
import pytest

from babel import metrics
from babel.bots import CHANCE, N_OBJ, joint, make_receiver, make_sender, pack
from babel.game import Config, ban_most_used, train

COMPOSITIONAL = np.array([[[o // 3, o % 3] for o in range(N_OBJ)]])


def perfect_pair(code, vocab):
    s = make_sender(1, vocab, 2)
    r = make_receiver(1, vocab, 2)
    for o in range(N_OBJ):
        for pos in range(2):
            s.theta[0, 0, o, pos, code[o, pos]] = 50
        r.theta[0, 0, code[o, 0] * vocab + code[o, 1], 0, o] = 50
    return s, r


def test_untrained_pair_is_at_chance():
    for style in ("table", "parts"):
        s, r = make_sender(3, 5, 2, style), make_receiver(3, 5, 2, style)
        assert np.allclose(metrics.accuracy(s.table(), r.table()), CHANCE)


def test_perfect_code_scores_one_and_one_word_scores_chance():
    s, r = perfect_pair(COMPOSITIONAL[0], 3)
    assert metrics.accuracy(s.table(), r.table())[0, 0] == pytest.approx(1)
    s, r = perfect_pair(np.zeros((9, 2), int), 3)
    assert metrics.accuracy(s.table(), r.table())[0, 0] <= CHANCE + 1e-9


def test_topsim_known_values():
    assert metrics.topsim(COMPOSITIONAL)[0] == pytest.approx(1)
    assert np.isnan(metrics.topsim(np.zeros((1, 9, 2), int))[0])
    rng = np.random.default_rng(0)
    shuffled = np.stack([COMPOSITIONAL[0][rng.permutation(9)] for _ in range(500)])
    assert abs(metrics.topsim(shuffled).mean()) < 0.03


def test_exact_accuracy_matches_simulated_play():
    rng = np.random.default_rng(1)
    s, r = make_sender(1, 4, 2), make_receiver(1, 4, 2)
    s.theta += rng.normal(size=s.theta.shape) * 2
    r.theta += rng.normal(size=r.theta.shape) * 2
    exact = metrics.accuracy(s.table(), r.table())[0, 0]
    n = 40000
    for b in (s, r):
        b.theta = np.repeat(b.theta, n, 0)
        b.rows, b.banned = np.arange(n), np.zeros((n, b.theta.shape[-1]), bool)
    zero, obj = np.zeros(n, int), rng.integers(0, 9, n)
    word, _ = s.act(zero, obj, rng.random((n, 2)))
    said, _ = r.act(zero, pack(word, 4), rng.random((n, 1)))
    assert (said[:, 0] == obj).mean() == pytest.approx(exact, abs=0.01)


def test_learn_is_the_log_probability_gradient():
    rng = np.random.default_rng(2)
    b = make_sender(1, 3, 2, "parts")
    b.theta += rng.normal(size=b.theta.shape)
    zero, x, a = np.zeros(1, int), np.array([5]), np.array([[2, 0]])
    logp = lambda: np.log(np.take_along_axis(b.probs(zero, x), a[..., None], -1)).sum()
    before = b.theta.copy()
    b.learn(zero, x, a, b.probs(zero, x), np.ones(1))
    grad = b.theta - before
    b.theta = before.copy()
    numeric = np.zeros_like(before)
    for i in np.ndindex(before.shape):
        b.theta[i] += 1e-5; up = logp()
        b.theta[i] -= 2e-5; down = logp()
        b.theta[i] = before[i]
        numeric[i] = (up - down) / 2e-5
    assert np.allclose(grad, numeric, atol=1e-6)


def test_noise_matrix_and_ban():
    c = metrics.noise_matrix(4, 2, 0.1)
    assert np.allclose(c.sum(1), 1) and c[5, 5] == pytest.approx(0.81)
    s, _ = perfect_pair(COMPOSITIONAL[0] * 0 + 2, 4)
    ban_most_used(s)
    assert s.table()[0, 0, :, :, 2].max() == 0
    assert np.allclose(joint(s.table()).sum(-1), 1)


def test_outsider_starts_at_chance_and_learns_from_lessons():
    s, _ = perfect_pair(COMPOSITIONAL[0], 3)
    rng = lambda: [np.random.default_rng(0)]
    assert metrics.outsider(s, 3, 2, 0, rng())[0] == pytest.approx(CHANCE)
    assert metrics.outsider(s, 3, 2, 200, rng())[0] > 0.8


def test_training_beats_chance_and_a_seed_does_not_depend_on_its_batch():
    cfg = Config(rounds=3000)
    alone, _ = train(cfg, [7])
    batch, _ = train(cfg, [3, 7])
    assert np.allclose(alone["acc"][-1, 0], batch["acc"][-1, 1])
    assert batch["acc"][-1].min() > 2 * CHANCE


def test_children_copy_a_clear_teacher_given_many_lessons():
    from babel.generations import teach
    s, _ = perfect_pair(COMPOSITIONAL[0], 5)
    new_s, new_r = teach(s, [0], 1, 100, Config())
    assert (metrics.codes(new_s.table())[0] == COMPOSITIONAL[0]).all()
    assert metrics.accuracy(new_s.table(), new_r.table())[0, 0] > 0.9
