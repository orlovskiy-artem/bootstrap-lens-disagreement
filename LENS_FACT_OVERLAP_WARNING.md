# Warning about factual overlap in lens fitting and evaluation

**Confirmed example — Linden Ashby’s occupation**

The reconstructed lens fitting text contains a biography identifying Linden Ashby as an American actor and martial artist. The factual evaluation asks “The occupation of Linden Ashby is” and accepts “actor.”

The saved evaluation records identify the same fitted lens ensembles whose training chunks included that biography. This is confirmed for the Pythia-410M factual evaluation and the Pythia-1.4B few-shot factual evaluation.

## Evidence

- The fitting corpus is `NeelNanda/pile-10k`. The biography is at dataset row 9428, in packed fitting window 20 and training chunk 0. These indices start at zero.
- The evaluated fact has ID `3098902`. It occurs at array row 1159 in `s1_measures.npz` and `a4f_measures.npz`.
- The 410M measurement configuration names `results/phaseA/lens_K16_m32_seed0.pt`. The 1.4B configuration names `results/phaseA/lens14b_K16_seed0.pt`.
- Reconstructing the recorded bootstrap draws gives chunk-0 multiplicities `[2, 4, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1]`. Twelve of the sixteen members in each ensemble included the chunk. The reconstructed counts agree with the explicit 1.4B lens metadata.

## Scientific implication

The study cannot claim that every evaluated fact was absent from the lens fitting text. The absence of exact test-prompt matches does not establish that the underlying factual content was unseen.

This finding establishes exposure to a fitting input and chunk. It does not establish that a lens memorized the fact, that every biography token survived the training-position filter, or that the overlap caused the measured disagreement or changed the conclusions. The original training did not preserve a token-stream hash, so reconstruction from the current cache and saved metadata has a historical authentication limit.

A controlled follow-up could remove fact-bearing fitting documents, refit otherwise matched lenses and compare their held-out factual results. Until then, describe this evaluation without claiming generalization exclusively to facts unseen during lens fitting.

## Evidence retained on the Mac

The audit script, input hashes, per-fact results, fitting-window excerpts and the training-to-evaluation trace are retained in

`/Users/artemorlovskyi/Documents/Codex/2026-12-21/i-want-you-to-check-herdr/outputs/overlap-check/`

The trace is `linden-ashby-training-evaluation.md`. The broader audit is `README.md`, with detailed records in `results-complete.json` and `selected-windows.json`.

**Коротка примітка українською.** У тексті для навчання лінз знайдено біографію Linden Ashby із зазначенням професії актора. Ті самі ансамблі лінз використовувалися під час перевірки факту про його професію. Отже, не можна стверджувати, що всі перевірювані факти були відсутні в навчальних текстах лінз. Це не доводить запам’ятовування факту лінзою або причинного впливу перекриття на результати.

This note records an additional audit finding. It does not modify the manuscript or the archived experiment outputs.

