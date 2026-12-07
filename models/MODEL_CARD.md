---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
license: apache-2.0
tags: [lora, retrieval, table-of-contents, stair, education]
---

# STAIR retriever: Nursing Pharmacology (chapters 5-7)

A LoRA adapter for `Qwen/Qwen2.5-3B-Instruct` that implements **STAIR**
(STructure Aware Information Retriever): given a question and a book's table of
contents, it generates the section that answers the question. Decoding is
constrained to real section names, so it cannot invent sections.

- **Book:** *Nursing Pharmacology* (Open RN, CC BY 4.0), chapters 5-7, 56 sections
- **Training:** QLoRA r=16, alpha=32, 4 epochs (best of 5), ~23 synthetic questions per section
- **Results (1,039 synthetic test questions):** Recall@1 76.2, Recall@3 90.0,
  0% invented sections; 80.6 Recall@1 on content sections (BM25: 74.5).
  Combined with BM25 (reciprocal rank fusion): Recall@3 93.9.
- **Code:** STAIR-anydomain (link your GitHub repository here)

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = "Qwen/Qwen2.5-3B-Instruct"
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), "<your-hf-user>/stair-pharm-round3")
tok = AutoTokenizer.from_pretrained(base)
```
Prompts must follow the STAIR format (`stair.common.build_prompt`), and outputs
should be constrained to the book's ToC (`stair.evaluate.constrained_beam`).

## Limitations

Only knows this book's ToC. Trained and tested on synthetic questions; for study
use, not medical advice.
