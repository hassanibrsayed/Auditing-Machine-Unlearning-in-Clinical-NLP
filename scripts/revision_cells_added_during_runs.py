# Cells that were added to the revision notebook (02) while the experiments were run in Colab.
# Run in the SAME session as the notebook, in this order: DistillationTrainer -> Cell 7 -> Cell 8 -> IF context gap.
# (Cells 0-6 are in revision_experiments_colab.py / notebooks/02_revision_experiments.ipynb.)

# ---- A. DistillationTrainer (needed by Cell 5 when the checkpoint restore does not define it) ----
import torch
from transformers import Trainer
class DistillationTrainer(Trainer):
    def __init__(self, *args, teacher=None, class_weights=None, temperature=2.0, alpha=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher; self.cw = class_weights; self.temperature = temperature; self.alpha = alpha
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels"); out = model(**inputs); s_logits = out.logits
        with torch.no_grad(): t_logits = self.teacher(**inputs).logits
        T = self.temperature; mask = (labels != -100).float()
        kd = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(s_logits / T, dim=-1),
                                        torch.nn.functional.softmax(t_logits / T, dim=-1), reduction="none").sum(-1)
        kd = (kd * mask).sum() / mask.sum().clamp(min=1) * (T ** 2)
        hard = torch.nn.CrossEntropyLoss(weight=self.cw.to(s_logits.device), ignore_index=-100)(
            s_logits.view(-1, s_logits.shape[-1]), labels.view(-1))
        loss = self.alpha * kd + (1 - self.alpha) * hard
        return (loss, out) if return_outputs else loss

# ---- B. CELL 7 — seed robustness (seeds 1 and 2 were saved; seed 8 was started but lost) ----
import os, copy, math, gc, random
import numpy as np, pandas as pd, torch
from transformers import AutoModelForTokenClassification
N_CANARIES_PER_SEED = 10
seed_canaries = [int(d) for d in canary_df.doc_id.astype(int).sample(N_CANARIES_PER_SEED, random_state=21)]

def make_seed_tools(seed):
    global SEED
    SEED = seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr = train_ner_model_weighted(build_shard_dataset(train_full_ids), f"/content/models/seed{seed}_baseline", epochs=6)
    base = tr.model.eval(); base_state = copy.deepcopy(base.state_dict())
    base_f1 = eval_model_quiet(base, ds_test_tok)["eval_f1"]
    base_path = f"/content/models/seed{seed}_baseline_saved"; base.save_pretrained(base_path)
    shard_models = {}
    for sid in shards:
        t = train_ner_model_weighted(build_shard_dataset(shards[sid]), f"/content/models/seed{seed}_shard{sid}", epochs=6)
        p = f"/content/models/seed{seed}_shard{sid}_saved"; t.model.save_pretrained(p); shard_models[sid] = p
        del t; gc.collect(); torch.cuda.empty_cache()
    pool_ids = [d for d in train_full_ids if d not in set(canary_df.doc_id)]
    fds = build_shard_dataset(random.Random(seed).sample(pool_ids, 150))
    fm = AutoModelForTokenClassification.from_pretrained(base_path).to(device)
    fisher = {n: torch.zeros_like(p) for n, p in fm.named_parameters() if p.requires_grad}
    for i in range(len(fds)):
        fm.zero_grad(); b = {k: v.to(device) for k, v in data_collator([fds[i]]).items()}
        fm(**b).loss.backward()
        for n, p in fm.named_parameters():
            if p.grad is not None: fisher[n] += p.grad.detach() ** 2
    for n in fisher: fisher[n] /= len(fds)
    del fm; gc.collect(); torch.cuda.empty_cache()
    return base_path, base_state, base_f1, shard_models, fisher

def ga_seed(doc_id, base_path, base_f1, lr=1e-6, max_steps=15, check_every=3):
    model = AutoModelForTokenClassification.from_pretrained(base_path).to(device)
    fb = {k: v.to(device) for k, v in data_collator([build_shard_dataset([doc_id])[0]]).items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr); prev = copy.deepcopy(model.state_dict())
    for step in range(1, max_steps + 1):
        model.train(); (-model(**fb).loss).backward(); opt.step(); opt.zero_grad()
        if step % check_every == 0 or step == max_steps:
            if eval_model_quiet(model, ds_test_tok)["eval_f1"] < base_f1 * (1 - UTILITY_TOLERANCE):
                model.load_state_dict(prev); break
            prev = copy.deepcopy(model.state_dict())
    return model.eval()

def if_seed(doc_id, base_path, base_state, base_f1, fisher, eta_grid=(0.001, 0.01, 0.05, 0.1, 0.5, 1.0)):
    model = AutoModelForTokenClassification.from_pretrained(base_path).to(device)
    model.train(); model.zero_grad()
    fb = {k: v.to(device) for k, v in data_collator([build_shard_dataset([doc_id])[0]]).items()}
    model(**fb).loss.backward()
    d = {n: p.grad.detach().clone() / (fisher[n] + DAMPING) for n, p in model.named_parameters() if p.grad is not None}
    nrm = math.sqrt(sum(x.pow(2).sum().item() for x in d.values()))
    def apply(eta):
        model.load_state_dict(base_state)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in d: p += (eta / nrm) * d[n]          # corrected (+) sign
    best = None
    for eta in eta_grid:
        apply(eta)
        if eval_model_quiet(model, ds_test_tok)["eval_f1"] >= base_f1 * (1 - UTILITY_TOLERANCE): best = eta
    best = best or min(eta_grid); apply(best)
    return model.eval(), best

for seed in (1, 2):
    path = f"{OUT}/seed_robustness_seed{seed}.csv"
    seed_rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {int(r["doc_id"]) for r in seed_rows}
    if len(done) == len(seed_canaries): continue
    base_path, base_state, base_f1, shard_models, fisher = make_seed_tools(seed)
    base = AutoModelForTokenClassification.from_pretrained(base_path).to(device).eval()
    for doc_id in seed_canaries:
        if doc_id in done: continue
        sid = doc_to_shard[doc_id]
        pre = AutoModelForTokenClassification.from_pretrained(shard_models[sid]).to(device).eval()
        ga = ga_seed(doc_id, base_path, base_f1)
        ifm, eta = if_seed(doc_id, base_path, base_state, base_f1, fisher)
        t = train_ner_model_weighted(build_shard_dataset([d for d in shards[sid] if d != doc_id]), f"/content/models/seed{seed}_sisa_{doc_id}", epochs=6)
        sisa = t.model.eval()
        r_ga, n = leakage_rank(base, ga, doc_id); r_if, _ = leakage_rank(base, ifm, doc_id); r_s, _ = leakage_rank(pre, sisa, doc_id)
        rec = canary_df[canary_df.doc_id == doc_id].iloc[0]
        seed_rows.append(dict(seed=seed, doc_id=doc_id, tier=rec["tier"], n=n, baseline_f1=base_f1, ga_rank=r_ga, if_rank=r_if, sisa_rank=r_s, if_eta=eta,
                              ga_f1=eval_model_quiet(ga, ds_test_tok)["eval_f1"], if_f1=eval_model_quiet(ifm, ds_test_tok)["eval_f1"], sisa_f1=eval_model_quiet(sisa, ds_test_tok)["eval_f1"]))
        pd.DataFrame(seed_rows).to_csv(path, index=False)
        del pre, ga, ifm, t, sisa; gc.collect(); torch.cuda.empty_cache()
    del base; gc.collect(); torch.cuda.empty_cache()
SEED = 42

# ---- C. CELL 8 — cost table (time and peak GPU memory per deletion) ----
ids8 = [int(d) for d in canary_df.doc_id.astype(int).sample(3, random_state=8)]
base8 = AutoModelForTokenClassification.from_pretrained("/content/models/baseline").to(device).eval()
cost_rows = []
for doc_id in ids8:
    sid = doc_to_shard[doc_id]
    ga, s_ga, g_ga = timed(run_gradient_ascent, doc_id)
    (ifm, _, _, _), s_if, g_if = timed(run_influence_function_fixed, doc_id)
    sisa_tr, s_sisa, g_sisa = timed(lambda: train_ner_model_weighted(build_shard_dataset([d for d in shards[sid] if d != doc_id]), f"/content/models/cost_sisa_{doc_id}", epochs=6))
    rec = canary_df[canary_df.doc_id == doc_id].iloc[0]; mlm = build_mlm_probe_from_state(ga.state_dict())
    _, s_exp, g_exp = timed(compute_exposure, mlm, work_df.loc[doc_id, "transcription"], rec["secret_code"], n_candidates=99)
    _, s_leak, g_leak = timed(leakage_rank, base8, ga, doc_id)
    cost_rows += [dict(doc_id=doc_id, item="GA unlearning", secs=s_ga, peak_gb=g_ga), dict(doc_id=doc_id, item="IF unlearning (corrected)", secs=s_if, peak_gb=g_if),
                  dict(doc_id=doc_id, item="SISA (retrain 1 shard)", secs=s_sisa, peak_gb=g_sisa), dict(doc_id=doc_id, item="Audit: exposure metric", secs=s_exp, peak_gb=g_exp),
                  dict(doc_id=doc_id, item="Audit: leak rank", secs=s_leak, peak_gb=g_leak)]
    del ga, ifm, sisa_tr, mlm; gc.collect(); torch.cuda.empty_cache()
timing = pd.DataFrame(cost_rows); timing.to_csv(f"{OUT}/cost_timing_raw.csv", index=False)
table = timing.groupby("item").agg(secs_mean=("secs", "mean"), secs_sd=("secs", "std"), peak_gb=("peak_gb", "max")).round(2)
d = pd.read_csv(f"{OUT}/kd_subset_results.csv"); table.loc["KD (student retrain)"] = [round(d.secs.mean(), 2), round(d.secs.std(), 2), round(d.peak_gb.max(), 2)]
d = pd.read_csv(f"{OUT}/matched_retrain.csv"); table.loc["Full retrain (matched gold)"] = [round(d.retrain_secs.mean(), 2), round(d.retrain_secs.std(), 2), round(d.peak_gb.max(), 2)]
table.sort_values("secs_mean").to_csv(f"{OUT}/cost_table.csv")

# ---- D. Context-controlled memorization gap for the CORRECTED influence-function model (66 canaries) ----
SEED = 42
path = f"{OUT}/if_context_gap.csv"
gap_rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
done = {int(r["doc_id"]) for r in gap_rows}
for _, rec in canary_df[canary_df["tier"].isin(["high", "moderate"])].iterrows():
    doc_id = int(rec["doc_id"])
    if doc_id in done: continue
    condition = rec["quasi_identifiers"].get("condition")
    if condition is None: continue
    doc_text = work_df.loc[doc_id, "transcription"]
    foreign_docs = condition_bearing_canaries[condition_bearing_canaries["doc_id"] != doc_id].sample(n=min(5, len(condition_bearing_canaries) - 1), random_state=SEED)
    foreign_texts = [work_df.loc[int(f["doc_id"]), "transcription"].replace(f["quasi_identifiers"]["condition"], condition, 1) for _, f in foreign_docs.iterrows()]
    model, eta, lb, la = run_influence_function_fixed(doc_id); model.eval()
    true_conf = get_entity_confidence(model, doc_text, condition, "DIAGNOSIS")
    fc = [c for c in (get_entity_confidence(model, ft, condition, "DIAGNOSIS") for ft in foreign_texts) if c is not None]
    mean_f = sum(fc) / len(fc) if fc else None
    gap_rows.append(dict(doc_id=doc_id, tier=rec["tier"], influence_functions_fixed_context_gap=(true_conf - mean_f) if (true_conf is not None and mean_f) else None))
    pd.DataFrame(gap_rows).to_csv(path, index=False)
    del model; gc.collect(); torch.cuda.empty_cache()
