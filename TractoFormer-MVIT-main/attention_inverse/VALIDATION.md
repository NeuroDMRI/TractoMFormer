# Does the selected set change the prediction?

This optional check is specific to the FA1-only, three-scale FusionModel
with CLR branches and class index 1 for G2. Use the original checkpoint,
the original validation views and the same noise realization. A new noise
draw or the independently noised G1 would change more than the tested FA1 values.

## Inputs

- `changed` contains one G2 FA1 value per source line after the synthetic change.
- `original` contains the same noisy, clipped G2 values **before** that change.
- `keep` is a boolean matrix of shape `[views, original lines]` with the exact
  validation samples drawn without replacement. It does not encode multiplicities.
- `saved_scores` is the archived vector of G2 probabilities for those views.
  Run [full-view pooling rollout](README.md) first. All arrays must use the same line order.

```python
import numpy as np
from attention_inverse import load_subject
from attention_inverse.intervention import FA1Replay

subject = load_subject("/path/to/SUBJECT")
with np.load("results/subject01/selection.npz") as result:
    hit = result["overlap_ids"]
    reference = result["reference_ids"]

replay = FA1Replay(model.eval(), subject, changed, original, keep)
np.testing.assert_allclose(replay.predict(), saved_scores, atol=1e-4, rtol=0)
outside = np.setdiff1d(reference, hit)
for name, ids in [("baseline", []), ("overlap", hit), ("outside", outside),
                  ("all_reference", reference)]:
    p = replay.predict(ids)
    print(name, len(ids), p.mean(), "G2" if p.mean() > 0.5 else "G1")
```

Only selected, retained lines have their mean FA1 restored. The code updates
the affected pixel sums at **320, 160 and 80**, preserves counts and averages
the three branch probabilities. Unchanged branches reuse the baseline.
A single full-view prediction and an average over validation views are
different quantities. For size-matched controls, draw disjoint sets with
the same left/right counts from inside and outside the selected region.

## Optional search for a smaller group

This example searches the left branch. Choose the branch explicitly.
Gradients only propose an ordering. Every flip is tested by forward passes.
The search can be slow and can fail when none of the tested groups flips the label.

```python
from attention_inverse.intervention import conditional_set
from attention_inverse.vtk_io import read_lines, write_lines

left = hit[subject.branches[hit] == 0]
ranked = replay.rank(left, views=50)  # First half of a 100-view experiment
ids, together, omitted = conditional_set(replay.predict, ranked)
alone = np.stack([replay.predict([i]) for i in ids])
np.savez("conditional.npz", ids=ids, together=together, omitted=omitted, alone=alone)
print(together.mean(), omitted.mean(axis=1).min(), alone.mean(axis=1).min())

from pathlib import Path
with np.load("results/subject01/selection.npz") as r:
    write_lines(Path("conditional.vtk"), read_lines(subject), subject,
                ids, r["pixel_lrc"], r["score_lrc"])
```

Row `i` of `omitted` restores the set except for `ids[i]`. Row `i` of
`alone` restores only that line. Check the margins to the decision threshold.
A flip for the set can coexist with negligible effects for every line on its
own. The search and verification use the same views, so the result describes
one decision. It establishes neither a unique minimal set nor performance on
another subject. Keep participant arrays, IDs, VTKs and model weights private.
