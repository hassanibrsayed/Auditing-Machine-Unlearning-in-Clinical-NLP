"""
Entity-level evaluation variants for the baseline NER tagger (reviewer comments on F1 = 0.392).

Computes micro and per-entity precision/recall/F1 on the held-out test set under:
  A  as_is           - exactly the paper's protocol (seqeval-style strict span match on wordpiece tokens)
  B  merge_adjacent  - touching same-label spans are merged in BOTH reference and prediction
                       (removes the artefact of the weak tagger splitting a word, e.g. scar|ring)
  C  no_DATE         - as A, ignoring the DATE class (the weak DATE labels are mostly durations,
                       relative expressions and noise; the model never predicts them)
  D  merge_no_DATE   - B and C together
  E  relaxed         - a predicted span counts if it overlaps a reference span of the same label
                       (after merging adjacent spans), reported next to the strict numbers

Run as a Colab cell in notebook 02 (needs ds_test_tok, id2label and the saved baseline model),
or import the functions and call them with your own label sequences.
Check: variant A must reproduce the micro F1 of Table 11 (0.392); if it does not, stop and investigate.
"""
import csv
from collections import defaultdict

# --------------------------------------------------------------------------- spans


def bio_to_spans(seq):
    """seqeval-compatible (non-strict) BIO decoding -> list of (label, start, end_exclusive)."""
    spans, start, cur = [], None, None
    for i, tag in enumerate(list(seq) + ["O"]):
        if tag == "O":
            prefix, lab = "O", None
        else:
            prefix, lab = tag.split("-", 1)
        starts_new = prefix == "B" or (prefix == "I" and lab != cur)
        if cur is not None and (prefix == "O" or starts_new):
            spans.append((cur, start, i))
            cur, start = None, None
        if prefix != "O" and cur is None:
            cur, start = lab, i
    return spans


def merge_adjacent(spans):
    """Merge same-label spans that touch (end of one == start of the next)."""
    out = []
    for lab, s, e in sorted(spans, key=lambda x: (x[1], x[2])):
        if out and out[-1][0] == lab and out[-1][2] == s:
            out[-1] = (lab, out[-1][1], e)
        else:
            out.append((lab, s, e))
    return out


def _overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


# --------------------------------------------------------------------------- scoring


def score(ref_docs, pred_docs, relaxed=False):
    """ref_docs / pred_docs: list (one per document) of span lists. Returns {label|'micro': (P, R, F1, support)}."""
    tp, n_pred, n_ref = defaultdict(int), defaultdict(int), defaultdict(int)
    for ref, pred in zip(ref_docs, pred_docs):
        for lab, _, _ in ref:
            n_ref[lab] += 1
        for lab, _, _ in pred:
            n_pred[lab] += 1
        if relaxed:
            for r in ref:
                if any(_overlap(r, p) for p in pred):
                    tp[r[0]] += 1
        else:
            ref_set = set(ref)
            for p in pred:
                if p in ref_set:
                    tp[p[0]] += 1
    labels = sorted(set(n_ref) | set(n_pred))
    res = {}
    for lab in labels:
        p = tp[lab] / n_pred[lab] if n_pred[lab] else 0.0
        r = tp[lab] / n_ref[lab] if n_ref[lab] else 0.0
        res[lab] = (p, r, 2 * p * r / (p + r) if p + r else 0.0, n_ref[lab])
    T, P_, R_ = sum(tp.values()), sum(n_pred.values()), sum(n_ref.values())
    p = T / P_ if P_ else 0.0
    r = T / R_ if R_ else 0.0
    res["micro"] = (p, r, 2 * p * r / (p + r) if p + r else 0.0, R_)
    return res


def run_variants(ref_seqs, pred_seqs, drop_label="DATE"):
    """ref_seqs / pred_seqs: list of BIO-tag-string lists. Returns {variant: score dict}."""
    ref = [bio_to_spans(s) for s in ref_seqs]
    pred = [bio_to_spans(s) for s in pred_seqs]
    refm = [merge_adjacent(s) for s in ref]
    predm = [merge_adjacent(s) for s in pred]

    def drop(docs):
        return [[x for x in d if x[0] != drop_label] for d in docs]

    return {
        "A_as_is": score(ref, pred),
        "B_merge_adjacent": score(refm, predm),
        "C_no_DATE": score(drop(ref), drop(pred)),
        "D_merge_no_DATE": score(drop(refm), drop(predm)),
        "E_relaxed_merged": score(refm, predm, relaxed=True),
    }


def fragmentation_report(ref_seqs):
    """How many reference spans touch a neighbouring span of the same label (weak-label fragmentation)."""
    spans = [bio_to_spans(s) for s in ref_seqs]
    total = sum(len(s) for s in spans)
    merged = sum(len(merge_adjacent(s)) for s in spans)
    return {"ref_spans": total, "after_merge": merged,
            "fragments_removed": total - merged,
            "pct_removed": round(100 * (total - merged) / max(total, 1), 1)}


def write_csv(results, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "entity", "precision", "recall", "f1", "support"])
        for v, res in results.items():
            for lab, (p, r, f1, n) in res.items():
                w.writerow([v, lab, round(p, 4), round(r, 4), round(f1, 4), n])


# --------------------------------------------------------------------------- Colab cell
# Paste everything below into a notebook cell after defining the functions above.
COLAB_CELL = r'''
import numpy as np, torch
from transformers import (AutoModelForTokenClassification, Trainer, TrainingArguments,
                          DataCollatorForTokenClassification)

model = AutoModelForTokenClassification.from_pretrained("/content/models/baseline")
trainer = Trainer(model=model,
                  args=TrainingArguments(output_dir="/content/tmp_eval", per_device_eval_batch_size=32,
                                         report_to=[]),
                  data_collator=DataCollatorForTokenClassification(tokenizer))
out = trainer.predict(ds_test_tok)
pred_ids = out.predictions.argmax(-1)
ref_seqs, pred_seqs = [], []
for p_row, l_row in zip(pred_ids, out.label_ids):
    keep = l_row != -100
    ref_seqs.append([id2label[int(l)] for l in l_row[keep]])
    pred_seqs.append([id2label[int(p)] for p in p_row[keep]])

results = run_variants(ref_seqs, pred_seqs)
print("Reference fragmentation:", fragmentation_report(ref_seqs))
for v, res in results.items():
    p, r, f1, n = res["micro"]
    print(f"{v:18s} micro P={p:.3f} R={r:.3f} F1={f1:.3f} (support {n})")
print("Check: A_as_is micro F1 should equal Table 11 (0.392).")
write_csv(results, "/content/drive/MyDrive/revision/eval_variants.csv")
'''
