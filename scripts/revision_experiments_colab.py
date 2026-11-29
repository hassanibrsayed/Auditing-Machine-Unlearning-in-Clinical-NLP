# ==========================================================================================
# REVISION EXPERIMENTS — run in the SAME Colab session as your existing notebook
# (needs: work_df, canary_df, train_full_ids, ds_test_tok, shards/doc_to_shard, fisher_diag,
#  baseline_state, build_shard_dataset, eval_model_quiet, compute_exposure, build_mlm_probe_from_state,
#  gold_mlm_probe, get_entity_confidence, doc_output_diff, leakage_probe_ids, train_ner_model_weighted,
#  DistillationTrainer, WeightedTrainer, class_weights, DAMPING, UTILITY_TOLERANCE, baseline_f1_ref)
# Run cells in order. Each cell writes a CSV to /content/drive/MyDrive/revision/ (checkpointed).
# Maps to reviewer comments: R2-3,4,6,7 | R3-6,8,9,12,13,14,15 | R4-1,2,3,4,6,8,9
# ==========================================================================================

# %% CELL 0 — setup, timing helper, checkpointing
import os, time, json, math, copy, gc, random
import numpy as np, pandas as pd, torch
OUT = "/content/drive/MyDrive/revision"; os.makedirs(OUT, exist_ok=True)

def timed(fn, *a, **k):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    r = fn(*a, **k)
    torch.cuda.synchronize()
    return r, time.time() - t, torch.cuda.max_memory_allocated() / 1e9   # result, seconds, peak GB

def norm_rank(rank, n):   return rank / n
def exact_chance(n):      return (n + 1) / (2 * n)     # E[rank/n] under a uniform ranking (NOT 0.5)

# %% CELL 1 — R4-2: CORRECTED influence-function unlearning  (THIS REPLACES THE OLD run_influence_function)
# Derivation. Trained theta* minimises  L(theta) = (1/n) sum_i l_i(theta).  Removing example z (up-weight eps=-1/n):
#   theta_{-z} - theta*  ~=  + (1/n) H^{-1} grad l_z(theta*)         (H = Hessian of L at theta*)
# i.e. step ALONG +H^{-1} g_forget (it INCREASES the loss on z).  The previous code did  p -= eta * H^{-1} g,
# which DEcreases the forget-loss (we observed 0.0707 -> 0.0559): it reinforced the example. Sign fixed below.
# Approximation: diagonal empirical Fisher F, damping lambda:  H^{-1} ~ (F + lambda I)^{-1};
# step is normalised to unit L2 norm and scaled by eta (trust region); eta = largest in grid keeping F1 >= 90% baseline.
def run_influence_function_fixed(doc_id, eta_grid=(0.001, 0.01, 0.05, 0.1, 0.5, 1.0)):
    model = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device)
    model.train(); model.zero_grad()
    fb = {k: v.to(device) for k, v in data_collator([build_shard_dataset([doc_id])[0]]).items()}
    loss_before = model(**fb).loss; loss_before.backward()
    g = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    d = {n: g[n] / (fisher_diag[n] + DAMPING) for n in g}
    nrm = math.sqrt(sum(x.pow(2).sum().item() for x in d.values()))
    def apply(eta):
        model.load_state_dict(baseline_state)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in d: p += (eta / nrm) * d[n]          # <-- PLUS sign
    best = None
    for eta in eta_grid:
        apply(eta)
        if eval_model_quiet(model, ds_test_tok)["eval_f1"] >= baseline_f1_ref * (1 - UTILITY_TOLERANCE): best = eta
    best = best or min(eta_grid); apply(best); model.eval()
    with torch.no_grad(): loss_after = model(**fb).loss.item()
    return model, best, loss_before.item(), loss_after      # sanity: loss_after must be > loss_before

rows = []
for doc_id in canary_df["doc_id"].astype(int):
    (m, eta, lb, la), secs, gb = timed(run_influence_function_fixed, doc_id)
    base = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device).eval()
    rk, n = leakage_rank(base, m, doc_id)
    rec = canary_df[canary_df.doc_id == doc_id].iloc[0]
    mlm = build_mlm_probe_from_state(m.state_dict())
    exp, _, _ = compute_exposure(mlm, work_df.loc[doc_id, "transcription"], rec["secret_code"], n_candidates=99)
    rows.append(dict(doc_id=doc_id, tier=rec["tier"], eta=eta, forget_loss_before=lb, forget_loss_after=la,
                     f1=eval_model_quiet(m, ds_test_tok)["eval_f1"], exposure=exp, leak_rank=rk, n=n, secs=secs, peak_gb=gb))
    del m, base, mlm; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{OUT}/if_fixed_results.csv", index=False)
print(pd.DataFrame(rows)[["forget_loss_before", "forget_loss_after"]].describe())   # after > before expected

# %% CELL 2 — R2-4, R3-8, R4-4: "ordinary update" controls for attack-surface leakage
# If ANY gradient update that touches one document makes that document's outputs shift most, the leak is a generic
# property of document-targeted updates, not of unlearning. Controls use the SAME procedure/hyper-parameters on
# (a) matched NON-canary documents (placebo deletion), (b) an ordinary fine-tuning step ON (not away from) a document.
def ordinary_finetune_step(doc_id, lr=1e-6, steps=5):
    model = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device)
    fb = {k: v.to(device) for k, v in data_collator([build_shard_dataset([doc_id])[0]]).items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        model.train(); model(**fb).loss.backward(); opt.step(); opt.zero_grad()      # descent = learn the doc
    return model.eval()

def ga_fixed(doc_id):   # existing GA routine, unchanged, for the placebo run
    return run_gradient_ascent(doc_id)

pool = [d for d in work_df.doc_id if d not in set(canary_df.doc_id) and d in train_full_ids]
placebo_ids = random.Random(1).sample(pool, 100)
rows = []
for doc_id in placebo_ids:
    base = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device).eval()
    probes_backup = list(leakage_probe_ids)
    for name, fn in [("placebo_GA", ga_fixed), ("placebo_IF", lambda d: run_influence_function_fixed(d)[0]),
                     ("ordinary_finetune", ordinary_finetune_step)]:
        m = fn(int(doc_id)); rk, n = leakage_rank(base, m, int(doc_id))
        rows.append(dict(doc_id=doc_id, control=name, leak_rank=rk, n=n)); del m; gc.collect(); torch.cuda.empty_cache()
    del base
    pd.DataFrame(rows).to_csv(f"{OUT}/leak_controls.csv", index=False)
# SISA retraining-variability control (R3-13): retrain the SAME shard WITHOUT removing anything, different seed.
rows = []
for doc_id in canary_df["doc_id"].astype(int).sample(30, random_state=0):
    sid = doc_to_shard[doc_id]
    for seed in (1, 2):
        SEED = seed
        tr = train_ner_model_weighted(build_shard_dataset(shards[sid]), f"/content/models/ctl_{doc_id}_{seed}", epochs=6)
        pre = AutoModelForTokenClassification.from_pretrained(f"/content/models/sisa_shard_{sid}").to(device).eval()
        rk, n = leakage_rank(pre, tr.model.eval(), doc_id)
        rows.append(dict(doc_id=doc_id, seed=seed, shard=sid, shard_size=len(shards[sid]), leak_rank_no_deletion=rk, n=n))
        del tr, pre; gc.collect(); torch.cuda.empty_cache()
    SEED = 42
pd.DataFrame(rows).to_csv(f"{OUT}/sisa_retrain_variability.csv", index=False)

# %% CELL 3 — R2-3, R3-6, R4-3: validate the exposure metric with POSITIVE and NEGATIVE controls
# Positive control: deliberately over-fit a copy of the encoder on K canary documents (many epochs) -> exposure MUST rise.
# Negative control: score secret codes that were NEVER in any training document -> exposure must be ~0 for every model.
K, EPOCHS = 20, 15
pos_ids = [int(d) for d in canary_df.doc_id.sample(K, random_state=3)]
SEED = 42
mem = train_ner_model_weighted(build_shard_dataset(pos_ids), "/content/models/positive_control", epochs=EPOCHS, batch_size=4)
mem_state = mem.model.state_dict()
rows = []
for doc_id in pos_ids:
    rec = canary_df[canary_df.doc_id == doc_id].iloc[0]; text = work_df.loc[doc_id, "transcription"]
    for name, probe in [("positive_control_overfit", build_mlm_probe_from_state(mem_state)),
                        ("baseline", build_mlm_probe("/content/models/baseline")), ("gold", gold_mlm_probe)]:
        for ncand in (99, 499):                                    # sensitivity to candidate-pool size
            e, r, s = compute_exposure(probe, text, rec["secret_code"], n_candidates=ncand)
            rows.append(dict(doc_id=doc_id, model=name, n_candidates=ncand, exposure=e, rank=r, kind="seen_code"))
    # negative control: a never-seen code of same token length substituted into the same document
    fake = str(random.Random(doc_id).randint(0, 10**6 - 1)).zfill(6)
    fake_text = text.replace(rec["secret_code"], fake, 1)
    for name, probe in [("positive_control_overfit", build_mlm_probe_from_state(mem_state)),
                        ("baseline", build_mlm_probe("/content/models/baseline"))]:
        e, r, s = compute_exposure(probe, fake_text, fake, n_candidates=99)
        rows.append(dict(doc_id=doc_id, model=name, n_candidates=99, exposure=e, rank=r, kind="never_seen_code"))
pd.DataFrame(rows).to_csv(f"{OUT}/exposure_validation.csv", index=False)
# Interpretation rule: metric is valid only if exposure(positive_control, seen) >> exposure(baseline, seen) ~ exposure(*, never_seen).
# If the positive control does NOT separate, say so in the paper: the metric lacks sensitivity -> report "not detectable by this probe".

# %% CELL 4 — R2-2, R3-4/5, R4-7: per-entity precision/recall/F1 + manual-validation sheet
from seqeval.metrics import classification_report
def per_entity_report(model):
    from transformers import Trainer
    tr = Trainer(model=model, args=TrainingArguments(output_dir="/tmp/x", report_to="none", per_device_eval_batch_size=32),
                 data_collator=data_collator)
    pred = tr.predict(ds_test_tok); P = pred.predictions.argmax(-1); L = pred.label_ids
    yt = [[id2label[l] for l in row if l != -100] for row in L]
    yp = [[id2label[p] for p, l in zip(prow, lrow) if l != -100] for prow, lrow in zip(P, L)]
    return classification_report(yt, yp, output_dict=True, zero_division=0)
rep = per_entity_report(AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device))
pd.DataFrame(rep).T.to_csv(f"{OUT}/per_entity_baseline.csv"); print(pd.DataFrame(rep).T.round(3))
# Manual validation: 150 random TEST sentences with the weak labels; annotate in the CSV (two annotators if possible),
# then compute (i) weak-label vs manual P/R/F1, (ii) model vs manual P/R/F1, (iii) Cohen's kappa between annotators.
ids = random.Random(7).sample(sorted(test_ids), 150)
pd.DataFrame([dict(doc_id=i, text=work_df.loc[i, "transcription"][:1500],
                   weak_entities=json.dumps(work_df.loc[i, "entities"][:40]), manual_entities="") for i in ids]
             ).to_csv(f"{OUT}/manual_annotation_sheet.csv", index=False)

# %% CELL 5 — R2-7, R3-12, R4-8: knowledge distillation on a stratified canary subset (full 100 ~ 17 h on a T4)
N_PER_TIER = 10          # raise to 33 for the whole study if compute allows
kd_ids = pd.concat([g.sample(N_PER_TIER, random_state=5) for _, g in canary_df.groupby("tier")]).doc_id.astype(int).tolist()
def run_kd(doc_id):
    teacher = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device).eval()
    student = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(LABEL_LIST),
                                                              id2label=id2label, label2id=label2id).to(device)
    args = TrainingArguments(output_dir="/tmp/kd", num_train_epochs=3, per_device_train_batch_size=16, learning_rate=3e-5,
                             weight_decay=0.01, save_strategy="no", report_to="none", seed=SEED)
    tr = DistillationTrainer(model=student, args=args,
                             train_dataset=build_shard_dataset([d for d in train_full_ids if d != doc_id]),
                             data_collator=data_collator, teacher=teacher, class_weights=class_weights,
                             temperature=2.0, alpha=0.5)
    tr.train(); return student.eval()
rows = []
for doc_id in kd_ids:
    (m, secs, gb) = timed(run_kd, doc_id)
    base = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device).eval()
    rk, n = leakage_rank(base, m, doc_id); rec = canary_df[canary_df.doc_id == doc_id].iloc[0]
    mlm = build_mlm_probe_from_state(m.state_dict())
    exp, _, _ = compute_exposure(mlm, work_df.loc[doc_id, "transcription"], rec["secret_code"], n_candidates=99)
    rows.append(dict(doc_id=doc_id, tier=rec["tier"], f1=eval_model_quiet(m, ds_test_tok)["eval_f1"], exposure=exp,
                     leak_rank=rk, n=n, secs=secs[0] if isinstance(secs, tuple) else secs, peak_gb=gb))
    del m, base, mlm; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{OUT}/kd_subset_results.csv", index=False)

# %% CELL 6 — R4-1: MATCHED single-record retraining reference (gold for each deletion request), 20 canaries
# Gold_i = trained on ALL eligible records except canary i (other 99 canaries retained). Compare each unlearned model to Gold_i.
SEED = 42; rows = []
for doc_id in canary_df.doc_id.astype(int).sample(20, random_state=11):
    (tr, secs, gb) = timed(lambda: train_ner_model_weighted(build_shard_dataset([d for d in train_full_ids if d != doc_id]),
                                                            f"/content/models/matched_{doc_id}", epochs=6))
    rec = canary_df[canary_df.doc_id == doc_id].iloc[0]; mlm = build_mlm_probe_from_state(tr.model.state_dict())
    exp, _, _ = compute_exposure(mlm, work_df.loc[doc_id, "transcription"], rec["secret_code"], n_candidates=99)
    rows.append(dict(doc_id=doc_id, tier=rec["tier"], matched_gold_exposure=exp,
                     matched_gold_f1=eval_model_quiet(tr.model, ds_test_tok)["eval_f1"], retrain_secs=secs, peak_gb=gb))
    del tr, mlm; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{OUT}/matched_retrain.csv", index=False)

# %% CELL 7 — R4-6: seed robustness (3 seeds of baseline+gold on the same splits; report method ranking per seed)
# Re-run Sections 4 (baseline, gold) with SEED in {1,2,3}, then Cell 1 / GA / SISA on 20 canaries per seed and save a
# per-seed CSV (same columns as scaleup_progress_final_100.csv). Report between-seed SD next to between-canary SD.

# %% CELL 8 — R2-6, R3-15, R4-9: cost table (use the secs / peak_gb columns saved above)
#   unlearning time, peak GPU memory per method; add full-retrain time from matched_retrain.csv; audit cost (exposure+leak) separately
#   by wrapping compute_exposure and leakage_rank with timed().
