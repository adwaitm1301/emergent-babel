# emergent-babel

Two tiny bots invent a language from scratch, and then I break the rules in strange ways to see what happens to it.

One bot (the sender) sees an object, such as a red square, and sends two letters. The other bot (the receiver) sees only the letters and guesses the object. Both are rewarded when the guess is right. No letter means anything at the start.

This is my small replication of a classic setup, the Lewis signaling game, plus my own experiments on top. It is not a new discovery. It runs on a laptop CPU with numpy.

![Accuracy over time, and how well pairs understand each other](figures/core.png)

**Demo:** open [`docs/index.html`](docs/index.html) in a browser. It replays recorded runs, so there is nothing to install.

## Results

100 seeds per setting. Guessing gives 11.1%. Accuracy is computed exactly from the bots' probability tables, not from a test sample. Full tables with 95% intervals are in [`results/summary.md`](results/summary.md).

| Question | Answer |
|---|---|
| Do they invent a working language? | Yes. 99.3% mean accuracy, and 99 of 100 pairs pass 95%. |
| Can an outsider read it? | Not at first: a fresh receiver scores 11.1%. After overhearing 27 labelled examples it scores 53.6%, and after 90 it scores 87.3%. |
| Do separate pairs invent the same language? | Almost never. A stranger scores 11.0% on average, and all 9,900 stranger pairings score below 55%. |
| Do words split into parts, like "red" + "square"? | Only if the bots see objects that way. Bots that memorise each object show no structure (topographic similarity -0.04). Bots that see color and shape separately score 0.83, where 1 is perfect. |

One seed's dictionary (seed 0): red circle = AD, red square = DB, red triangle = BE, green circle = BA, green square = BC, green triangle = BD, blue circle = DE, blue square = EA, blue triangle = AC.

## Weird findings

Ordered by how many seeds showed the effect.

**1. Old habits ignore a new price (100 of 100 seeds).** I charged the sender 0.8 per spoken letter after the language had formed. It kept talking at the same length, even though every seed earned less than total silence would have paid. When the same price was there from the start, 82 of 100 seeds went down to a single word. Both outcomes are bad deals: an efficient full language would have paid 0.289, silence pays 0.111, and the talkers earned -0.274. The likely reason is simple: a trained sender almost never tries anything new, so it never finds the cheaper words.

![Cost from birth against cost added later](figures/lazy.png)

**2. A sender that knows when lying pays learns to lie exactly then (100 of 100 seeds when lying pays on 25% or 40% of rounds).** At 25%, accuracy is 99.6% on honest rounds and 1.7% on lying rounds, far below guessing. The receiver does not learn to ignore the sender. That is sensible: even when lying pays on 75% of rounds, trusting the word gives 25.1%, which still beats 11.1%.

**3. Banning a letter only damages the words that used it (438 of 438 untouched words survived).** With 5 letters, banning the favourite drops accuracy from 98.5% to 55.0%, and 88 of 100 pairs heal. With 4 letters, exactly 9 words remain for 9 objects, and only 20 of 100 heal. With 3 letters there are too few words left, so none can. Spare words are what makes healing possible.

**4. An eavesdropper cracks the code for free, and hiding needs a secret (92 of 100 seeds).** With no reason to hide, Eve matches the pair at 99.6%. Punishing the sender whenever Eve is right does not create a private code, because Eve hears exactly what the partner hears. A strong penalty just destroys the language (30.1% for the pair). If the pair also shares a secret key with 3 values, the pair reaches 94.4% while Eve is held to 38.2%. In 92 of 100 seeds Eve stayed below 50% while the pair stayed above 90%.

**5. A sender with nothing to gain still becomes understandable (above 50% accuracy in 90 of 100 seeds).** If the sender's pay is flipped on a hidden half of the rounds, being understood is worth nothing to it on average. The pair still reaches 69.0%. My reading is that the sender drifts into random habits and the receiver, which is still paid to understand, learns them.

**6. Fewer lessons gave tidier languages (89 of 100 families perfectly structured, up from 42).** Each new generation saw a few of its parents' messages, then practised for 1,000 rounds. With 10 lessons per generation, structure rose from 0.83 to 0.98, and with 50 lessons only to 0.88. As a control, families with no lessons at all did not improve (0.78, 35 of 100 perfect). This only happened for bots that see color and shape separately. It fits the known idea that passing a language through a narrow bottleneck favours structure.

![Generations](figures/generations.png)

### All variants in one table

| Variant | Setting | Pair accuracy | What surprised me | Seeds |
|---|---|---|---|---|
| Liar | pay flipped on a hidden 40% of rounds | 98.1% | Almost no harm | 100/100 above 50% |
| Liar | pay flipped on a hidden 50% | 69.0% | Works with no net incentive | 90/100 above 50% |
| Liar | sender always paid for errors | 12.7% | It wins: the receiver is near guessing | 0/100 above 50% |
| Liar | sender knows, 25% of rounds | 75.1% | Lies only when it pays | 100/100 |
| Eavesdropper | no penalty | 99.6% | Eve understands everything | 99/100 above 90% |
| Eavesdropper | secret key, penalty 1 | 94.4% | The pair hides successfully | 92/100 |
| Generations | copying only, 10 lessons | 36.8% | Fewer words, and structure is lost too | 98/100 lost words |
| Generations | 10 lessons, then practice | 97.4% | More structure than the founders | 58 rose, 38 same, 4 fell |
| Lazy | cost 0.8 from birth | 13.2% | One word left | 82/100 |
| Lazy | cost 0.8 added later | 99.2% | Nothing changes | 99/100 above 95% |
| Taboo | 5 letters, 1 banned | 97.7% | Heals | 88/100 |
| Taboo | 4 letters, 1 banned | 87.7% | Mostly does not fully heal | 20/100 healed |
| Noise | 20% of letters swapped | 69.3% | Words do not become harder to confuse | see below |

### Null results

- **Noise did not produce sturdier words.** I expected words to move further apart so that a swapped letter does less damage. They did not: the average number of differing letters changed by -0.009 to +0.007 across noise levels, and every interval includes zero. Pairs raised in noise did beat quiet-raised pairs tested in the same noise, but only by 0.2 to 2.5 points.
- **Memorising bots never gained structure over generations**, whatever the number of lessons.
- **Copying without practice did not produce a simple, neat language.** It decayed. Fewer words survived, and structure fell along with accuracy.

## How it works

Every bot is one small table of scores turned into probabilities, trained with REINFORCE: if a round went better than the running average, make the chosen action more likely. The same class is used for the sender, the receiver and the eavesdropper.

| File | What it does |
|---|---|
| [`babel/bots.py`](babel/bots.py) | The objects and the learner |
| [`babel/game.py`](babel/game.py) | The game and the liar, eavesdropper, cost, ban and noise rules |
| [`babel/generations.py`](babel/generations.py) | Teaching new bots from old messages |
| [`babel/metrics.py`](babel/metrics.py) | Accuracy, topographic similarity, outsider test |
| [`scripts/run.py`](scripts/run.py) | Runs the experiments and saves per-seed results |
| [`scripts/report.py`](scripts/report.py) | Builds the tables, figures and demo data |

```
pip install -r requirements.txt
python -m pytest
python scripts/run.py --workers 6
python scripts/report.py
```

The default game has 9 objects (3 colors x 3 shapes), 5 letters and 2 letters per message. The learning rate was picked on separate seeds that are not in the results. To host the demo on GitHub Pages, serve the `docs` folder from the main branch.

## Limitations

- The agents are tiny tables and the world has nine objects. These are not language models, and I make no claim about ChatGPT-style systems.
- Structure depends on how the bots are built. The "color and shape" bots are given that split. They did not discover it.
- Finding 1 depends on the learning rule. A learner that kept exploring might find the cheaper words. I did not test that.
- Results come from one learning rate, one world size and fixed training lengths. Some settings, mainly the strong liar and Eve penalties, may not have settled.
- The explanations for findings 1 and 5 are my reading of the mechanism. I did not run separate tests for them.
- "Seeds" are independent random restarts of the same setup. They show that a result is repeatable here, not that it holds elsewhere.

## Background

- David Lewis, *Convention: A Philosophical Study*, 1969. The origin of the signaling game.
- Lazaridou, Peysakhovich and Baroni, [Multi-Agent Cooperation and the Emergence of (Natural) Language](https://arxiv.org/abs/1612.07182), ICLR 2017. Neural agents learning to communicate about images.
- Brighton and Kirby, [Understanding Linguistic Evolution by Visualizing the Emergence of Topographic Mappings](https://langev.com/pdf/brighton_visualizing_ALife.pdf), Artificial Life, 2006. The source of topographic similarity.
- Talebirad et al., [From Signals to Structure](https://arxiv.org/abs/2607.00233), 2026. A Lewis game between LLM agents with different kinds of memory. Their agents are pretrained, mine start blank. They also find that having exactly as many messages as objects is fragile, which matches my 4-letter ban.
- [From Grunts to Lexicons: Emergent Language from Cooperative Foraging](https://arxiv.org/abs/2505.12872), 2025. Agents that develop messages while finding food together.
- Bailey, Child and Weyde, [Deep Learning Agents and the Emergence of Compositional Languages](https://jair.org/index.php/jair/article/view/17302), JAIR, 2026. A review of the field and its measures.
