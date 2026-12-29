"use strict";
/* What each tab says and plots. Numbers in the text come from results/summary.md. */
const NAMES = { acc: "pair accuracy", acc_honest: "honest rounds", acc_lying: "lying rounds", eve: "Eve",
  words: "distinct words", spoken: "letters per message", topsim: "structure (topsim)" };
const PLAIN = new Set(["words", "spoken", "topsim"]);
const share = r => Math.round(100 * r.config.liar_rate) + "%";
const STORIES = [
  { tab: "Liar", variant: "liar", keep: r => r.config.liar_knows, start: 1,
    text: "On some rounds the sender is paid when the receiver is wrong, and it knows which rounds those are. It learns to lie on exactly those rounds. The receiver never stops listening, because even when most rounds are lies, trusting the word still beats guessing.",
    x: share, xlabel: "share of rounds where lying pays", caption: "Final accuracy. Dotted line: guessing.",
    lines: [{ key: "acc_honest", name: "honest rounds" }, { key: "acc_lying", name: "lying rounds" }] },
  { tab: "Hidden liar", variant: "liar", keep: r => !r.config.liar_knows, start: 4,
    text: "Same twisted pay, but the sender cannot see which rounds are twisted. Up to 40% does almost no harm. At 50% the sender has nothing to gain either way, yet the receiver still reaches 69%: the sender drifts into random habits and the receiver learns them.",
    x: share, xlabel: "share of rounds with twisted pay", caption: "Final accuracy. Dotted line: guessing.",
    lines: [{ key: "acc", name: "pair accuracy" }] },
  { tab: "Eavesdropper", variant: "eavesdropper", start: 6,
    text: "Eve hears every message and learns privately. With no reason to hide, the pair is fully understood by Eve. Punishing the sender when Eve is right does not help without a secret, because Eve hears exactly what the partner hears. With a shared secret key, the pair can hide.",
    x: r => r.config.hide, xlabel: "penalty when Eve guesses right", caption: "Final accuracy. Dotted line: guessing.",
    lines: [{ key: "acc", name: "pair, secret key", of: r => r.config.keys === 3 },
      { key: "eve", name: "Eve, secret key", of: r => r.config.keys === 3 },
      { key: "eve", name: "Eve, no key", of: r => r.config.keys === 1 }] },
  { tab: "Generations", variant: "generations", start: 1, time: "generation",
    keep: r => r.config.play && r.config.style === "parts",
    text: "New bots see only a few of their parents' messages, then practise together. For bots that see objects as color plus shape, fewer lessons gave tidier languages: with 10 lessons, 89 of 100 families ended perfectly structured, up from 42. With no lessons at all it was 35. Copying without practice makes the language decay.",
    x: r => r.config.lessons, xlabel: "lessons per generation", plain: true, max: 1,
    caption: "Structure after 10 generations. 1 means similar objects always get similar words.",
    lines: [{ key: "topsim", name: "structure (topsim)" }] },
  { tab: "Lazy", variant: "lazy", start: 6,
    text: "Each spoken letter costs the sender something, and one letter is free silence. If the cost is there from birth, talking shrinks and then dies. If the same cost arrives after the language has formed, nothing changes: the pair keeps talking even at a loss.",
    x: r => r.config.cost, xlabel: "cost per spoken letter", caption: "Final accuracy. Dotted line: guessing.",
    lines: [{ key: "acc", name: "cost from birth", of: r => !r.config.cost_from },
      { key: "acc", name: "cost added later", of: r => r.config.cost_from }] },
  { tab: "Taboo", variant: "taboo",
    text: "Halfway through, the pair's favourite letter is banned. With spare words available most pairs heal. With no spare words few recover fully, and with too few words full recovery is impossible. Words that never used the banned letter stay as they were.",
    x: r => r.config.vocab, xlabel: "letters before the ban", caption: "Final accuracy after the ban. Dotted line: guessing.",
    lines: [{ key: "acc", name: "pair accuracy" }] },
  { tab: "Noise", variant: "noise", start: 2,
    text: "Letters are randomly swapped on the way. The language survives with lower accuracy. I expected the bots to pick words that are harder to confuse, but they did not: words were no further apart than in a quiet world.",
    x: r => Math.round(100 * r.config.flip) + "%", xlabel: "chance each letter is swapped", caption: "Final accuracy. Dotted line: guessing.",
    lines: [{ key: "acc", name: "pair accuracy" }] }
];
