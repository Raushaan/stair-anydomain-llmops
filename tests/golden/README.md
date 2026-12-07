# Golden questions (evaluation gate)

`pharm.jsonl` holds questions phrased the way students actually ask, each with
the section that answers it. They are **not** generated from the textbook, so
they test real-world retrieval quality instead of matching the book's wording.

The starter set was drafted from general pharmacology knowledge. Before relying
on it: open each gold section in the book (or the app's ToC tab) and confirm it
answers the question, fix any label that is wrong, and add your own questions
(aim for 40-50). List valid labels with:

    python -m stair.eval_gate --data data/pharm --golden tests/golden/pharm.jsonl --list-labels

Then save the baseline once:

    python -m stair.eval_gate --data data/pharm --golden tests/golden/pharm.jsonl --update-baseline

CI re-runs the gate on every push and fails if Recall@1 or Recall@3 drops more
than 2 points below the baseline.
