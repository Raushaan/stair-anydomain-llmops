# Experiment log

Book: *Nursing Pharmacology* (Open RN, CC BY 4.0), chapters 5-7 (Antimicrobials,
Autonomic Nervous System, Respiratory System): 56 leaf sections.
Base model: `Qwen/Qwen2.5-3B-Instruct`, QLoRA r=16, alpha=32, dropout 0.05, all
attention + MLP projections, lr 1e-4 cosine, effective batch 8, fp16.
Questions: Gemini (`gemini-3.5-flash-lite`, free tier) via `stair.generate_queries`.
Decoding: ToC-constrained beam search (3 beams); "free" = unconstrained greedy.
Checkpoint selection: best dev R@1 among per-epoch checkpoints.
Significance: two-sided paired randomization test (20,000 permutations).

## Runs

| | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Question budget | `config.quick.yaml` (~28/section) | `config.yaml` (~46/section) | same data as round 2 |
| Test questions | 589 | 1,039 | 1,039 (identical to round 2) |
| Epochs (best) | 2 (2) | 3 (3) | 5 (4) |
| Hardware | Colab, 1x T4 | Kaggle, 2x T4 | Kaggle, 2x T4 |
| Wall time | ~4 h | 3.8 h | 5.2 h |
| Software | transformers 5.22.1 | transformers 5.20.2, PEFT 0.21.2 | transformers 5.20.2, PEFT 0.21.2 |
| Notebook | `stair_gpu.ipynb` | `stair_kaggle.ipynb` | `stair_kaggle.ipynb` (`RUN_NAME=round3`) |

## Results (test set)

| System | R1: R@1 / R@3 | R2: R@1 / R@3 | R3: R@1 / R@3 | Invented sections (R1 / R2 / R3) |
|---|---|---|---|---|
| BM25 | 75.2 / 92.4 | 73.3 / 91.1 | 73.3 / 91.1 | n/a |
| DSI (no ToC) | 67.6 / 78.4 | 74.6 / 86.9 | 77.2 / 90.4 | 15.0% / 4.7% / 4.4% |
| STAIR | 67.6 / 83.0 | 75.3 / 88.4 | 76.2 / 90.0 | 0.0% / 0.0% / 0.0% |
| STAIR + BM25 (RRF) | - | 78.0 / 93.4 | 77.9 / 93.9 | n/a |

Round 1 hallucination was measured on 300 queries; rounds 2-3 on all 1,039.

## Key findings

1. **No invented sections with STAIR** in any round (0 of 1,039), versus 4.4-15% for DSI.
2. **Content sections** (excluding glossary / learning-activity sections, 932 queries,
   round 3): STAIR 80.6 vs BM25 74.5 R@1 (+6.1, p < 0.001).
3. **Hybrid is best**: STAIR + BM25 fusion R@3 93.9, significantly above every single system.
4. **Training length** (round 2 -> 3, same queries): DSI +2.6 R@1 (p = 0.007), STAIR +1.0
   (n.s.). STAIR reads the structure from the ToC and converges fast; DSI must memorise it.
5. **STAIR vs DSI R@1 is not significant** in rounds 2-3 (p = 0.60, 0.41): with only 56
   sections and balanced question counts, DSI can memorise the label set.

## Known issues

- Glossary and Learning Activities sections were not excluded (numbered headings did not
  match the exclusion rules; fixed in `build_corpus.py` after round 3). ~10% of test
  queries target these duplicate-content sections; see the content-only rows above.
- Test questions are synthetic (same generator as training questions); see the golden
  question gate (`tests/golden/`) for hand-written questions.
