#!/usr/bin/env python3
"""Whale-Mix fine-tune round 1: start from the Whale-Mix checkpoint; loss = blend of
  (a) BCE on human Blue A labels (Dryad doi:10.5061/dryad.x0k6djj2d TRAINING zip, reviewed windows only), and
  (b) distillation BCE on MBARI soft scores for MARS windows (+7.5 s label offset, as train_v4),
with hard-negative up-weighting (final.pt-mined human negatives + MARS windows MBARI<0.1 that final.pt scores high,
plus train_v4's Light-v1 hard negatives). Input (x+11)/2.7, SpecAugment mean-fill (train only), bf16 + channels_last.
Model selection and the operating threshold use ONLY the held-out human val split (hl_common.human_val) and the MARS
val days (day % 7 == 0). The sealed 163-file set is never read here; a guard refuses any sealed file name/recorder-day.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hl_common as H  # noqa: E402
T = H.T
from model_v2 import WhaleMixV2  # noqa: E402
import metrics_repo as M  # noqa: E402

COL = {}


class Rows(Dataset):
    """Columns: stem(int) frame0 target src(0 MARS,1 human) w(hard weight)."""
    def __init__(self, idx, mmap, stems, width, train):
        self.idx, self.mmap, self.stems, self.width, self.train = idx, mmap, stems, width, train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        arr = self.mmap.window(self.stems[COL["stem"][i]], int(COL["frame0"][i]), self.width)
        x = (torch.from_numpy(arr).unsqueeze(0) - T.INPUT_MEAN) / T.INPUT_STD
        return {"x": x, "t": torch.tensor([COL["target"][i]], dtype=torch.float32),
                "src": torch.tensor([COL["src"][i]], dtype=torch.float32),
                "w": torch.tensor([COL["w"][i]], dtype=torch.float32)}


def human_cache(files, cache, spec, dev):
    meta = {}
    cache.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files, 1):
        stem = "H__" + f["rel"].replace("/", "__")[:-4]
        b, js = cache / f"{stem}.spec.f32", cache / f"{stem}.spec.json"
        if not js.is_file():
            arr = H.compute_log_spec_any(Path(f["path"]), spec, dev)
            np.ascontiguousarray(arr.T.astype(np.float32)).tofile(b.with_suffix(".tmp")); os.replace(b.with_suffix(".tmp"), b)
            js.write_text(json.dumps({"stem": stem, "n_bins": int(arr.shape[0]), "n_frames": int(arr.shape[1]), "path": str(b), "layout": "frames_bins"}))
        meta[stem] = {**json.loads(js.read_text()), "path": str(b)}  # cache may have been built on another machine
        if i % 500 == 0:
            T.log(f"human spec {i}/{len(files)}")
    return meta


@torch.no_grad()
def score(model, loader, dev):
    model.eval(); out = []
    for b in loader:
        x = b["x"].to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x).float()).squeeze(1).cpu())
    model.train()
    return torch.cat(out).numpy()


def window_ap(y, s):
    o = np.argsort(-s, kind="mergesort"); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    last = np.r_[np.diff(s[o]) != 0, True]; tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0, tp / max(ys.sum(), 1)]) * tp / (tp + fp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--hardneg", type=Path, required=True)
    ap.add_argument("--mars-wav-dir", type=Path, required=True)
    ap.add_argument("--teacher-dir", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--sealed-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-updates", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--human-frac", type=float, default=0.5, help="share of each batch drawn from human-labelled windows")
    ap.add_argument("--human-pos-frac", type=float, default=0.2, help="share of human draws that are Blue A positives")
    ap.add_argument("--lambda-human", type=float, default=1.0)
    ap.add_argument("--lambda-distill", type=float, default=1.0)
    ap.add_argument("--hard-weight", type=float, default=3.0)
    ap.add_argument("--mars-mine-mbari", type=float, default=0.1)
    ap.add_argument("--mars-mine-score", type=float, default=0.3)
    ap.add_argument("--pos-hop-frames", type=int, default=10, help="1 s hop for human positives (more views of each call)")
    ap.add_argument("--mars-val-n", type=int, default=60000)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--early-stop-vals", type=int, default=6)
    ap.add_argument("--max-forget", type=float, default=0.02, help="max allowed drop in MARS val PR-AUC vs init")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--limit-files", type=int, default=0, help="smoke test: keep N train + N val human files")
    ap.add_argument("--dry-run", action="store_true", help="build indexes, print stats, exit (CPU ok)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    T.MASK_FILL_MEAN, T.NORM_INPUT = True, True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = T.spec_from_bundle(a.bundle)
    span = ((spec.window_frames - 1) * spec.hop_length + spec.n_fft) / spec.sample_rate
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- sealed guard
    sealed = {Path(json.loads(l)["relative_path"]).name for l in a.sealed_manifest.read_text().splitlines() if l.strip()} if a.sealed_manifest.is_file() else set()
    labels = json.loads(a.labels.read_text())["files"]
    if a.limit_files:
        labels = [f for f in labels if not H.human_val(f) and f["blue_a"]][:a.limit_files] + [f for f in labels if H.human_val(f) and f["blue_a"]][:a.limit_files]
    leak = [f["rel"] for f in labels if Path(f["rel"]).name in sealed]
    mars = sorted(p for p in a.mars_wav_dir.glob("*.wav")) if a.mars_wav_dir.is_dir() else []
    leak += [p.name for p in mars if p.name in sealed]
    if leak:
        T.log(f"REFUSING: sealed overlap {leak[:5]}"); return 2

    stems, smeta = [], {}
    def sid(stem):
        if stem not in smeta: smeta[stem] = len(stems); stems.append(stem)
        return smeta[stem]
    cols = {k: [] for k in ("stem", "frame0", "target", "src", "w", "val", "pos", "scope")}
    def add(stem_id, f0, tgt, src, w, val, pos, scope=1):
        n = len(f0)
        for k, v in (("stem", np.full(n, stem_id, np.int32)), ("frame0", np.asarray(f0, np.int32)), ("target", np.asarray(tgt, np.float32)),
                     ("src", np.full(n, src, np.int8)), ("w", np.asarray(w, np.float32)), ("val", np.full(n, val, bool)),
                     ("pos", np.asarray(tgt, np.float32) >= 0.5), ("scope", np.full(n, scope, np.int8) if np.isscalar(scope) else np.asarray(scope, np.int8))):
            cols[k].append(v)

    # ---- human rows
    cache_dir = a.out_dir / "human-cache"
    if a.dry_run:
        hmeta = {}
        for f in labels:
            stem = "H__" + f["rel"].replace("/", "__")[:-4]
            js = cache_dir / f"{stem}.spec.json"
            if js.is_file():
                hmeta[stem] = json.loads(js.read_text())
        T.log(f"dry-run human-cache metadata {len(hmeta)}/{len(labels)}")
    else:
        hmeta = human_cache(labels, cache_dir, spec, dev)
    hard = {}
    hard_doc = json.loads(a.hardneg.read_text()) if a.hardneg.is_file() else {}
    if hard_doc:
        for h in hard_doc["hard"]:
            hard.setdefault(h["rel"], set()).add(int(h["frame0"]))
    hstats = {"train_pos": 0, "train_neg": 0, "train_hard": 0, "val_pos": 0, "val_neg": 0, "ignored": 0}
    for f in labels:
        stem = "H__" + f["rel"].replace("/", "__")[:-4]
        nfr = hmeta[stem]["n_frames"] if stem in hmeta else int(round(f["dur_s"] * spec.sample_rate / spec.hop_length)) - 2
        val = H.human_val(f)
        st, lab = H.label_windows(nfr, spec, f["blue_a"], spec.window_hop_frames, span)
        scope = np.ones(len(st), np.int8)
        sc = H.negative_scope(f)
        if sc is not None:
            t = st * spec.hop_length / spec.sample_rate
            ins = np.zeros(len(st), bool)
            for s, e in sc: ins |= (t >= s) & (t + span <= e)
            scope = ins.astype(np.int8)
        neg = (lab == 0) & (scope == 1)
        hstats["ignored"] += int((lab == -1).sum() + ((lab == 0) & (scope == 0)).sum())
        k = sid(stem)
        hw = np.array([a.hard_weight if int(s) in hard.get(f["rel"], ()) else 1.0 for s in st[neg]], np.float32)
        if val:  # val: native 5 s hop only, labels 0/1
            keep = (lab == 1) | neg
            add(k, st[keep], lab[keep].astype(np.float32), 1, np.ones(keep.sum()), True, None)
            hstats["val_pos"] += int((lab == 1).sum()); hstats["val_neg"] += int(neg.sum())
        else:
            add(k, st[neg], np.zeros(neg.sum()), 1, hw * a.lambda_human, False, None)
            hstats["train_neg"] += int(neg.sum()); hstats["train_hard"] += int((hw > 1).sum())
            sp, lp = H.label_windows(nfr, spec, f["blue_a"], a.pos_hop_frames, span)
            add(k, sp[lp == 1], np.ones((lp == 1).sum()), 1, np.full((lp == 1).sum(), a.lambda_human), False, None)
            hstats["train_pos"] += int((lp == 1).sum())
    T.log(f"human rows {hstats}")

    # ---- MARS distill rows (train_v4.build_index: +7.5 s offset, Light-v1 hard negs, val = day % 7 == 0)
    mstats = {}
    if mars and not a.dry_run:
        mmeta = T.precompute_specs(mars, a.out_dir / "mars-cache", spec, dev, transpose=True)
        rows, mstats = T.build_index(a.teacher_dir, mmeta, spec, 7.5, None)
        C = T._COLS
        base = len(stems)
        for s in T._STEMS: sid(s)
        w = np.where(C["hard"], T.HARD_NEG_WEIGHT, 1.0).astype(np.float32) * a.lambda_distill
        add(0, C["frame0"], C["p_mbari"], 0, w, False, None)
        cols["stem"][-1] = (C["stem"].astype(np.int32) + base)
        cols["val"][-1] = C["val"].astype(bool)
        smeta_all = {**hmeta, **mmeta}
    else:
        smeta_all = dict(hmeta)
    for k in cols: COL[k] = np.concatenate(cols[k]) if cols[k] else np.zeros(0)
    listed = int(hard_doc.get("n_hard", sum(len(v) for v in hard.values())))
    listed_rels = set(hard)
    val_rels = {f["rel"] for f in labels if H.human_val(f)}
    hard_on_val = sorted(listed_rels & val_rels)
    # count listed hardneg windows that actually landed on a train human-neg row
    if len(COL["frame0"]):
        rel_of = {sid("H__" + f["rel"].replace("/", "__")[:-4]): f["rel"] for f in labels}
        matched = 0
        for i in range(len(COL["frame0"])):
            if COL["src"][i] != 1 or COL["val"][i] or COL["pos"][i]:
                continue
            rel = rel_of.get(int(COL["stem"][i]))
            if rel and int(COL["frame0"][i]) in hard.get(rel, ()):
                matched += 1
    else:
        matched = 0
    stats = {
        "human": hstats,
        "mars": mstats,
        "n_rows": int(len(COL["frame0"])),
        "hardneg": {
            "path": str(a.hardneg),
            "exists": a.hardneg.is_file(),
            "n_listed": listed,
            "n_listed_rels": len(listed_rels),
            "n_matched_train_neg": int(matched),
            "n_unmatched": int(listed - matched),
            "n_listed_on_val_split": len(hard_on_val),
            "rule": hard_doc.get("rule"),
        },
        "blend": {
            "human_frac": a.human_frac,
            "human_pos_frac": a.human_pos_frac,
            "lambda_human": a.lambda_human,
            "lambda_distill": a.lambda_distill,
            "hard_weight": a.hard_weight,
            "human_pos_batch_share": a.human_frac * a.human_pos_frac,
            "human_neg_batch_share": a.human_frac * (1 - a.human_pos_frac),
            "mars_batch_share": 1.0 - a.human_frac,
            "human_hard_loss_weight": a.hard_weight * a.lambda_human,
            "human_other_loss_weight": a.lambda_human,
            "mars_lightv1_hard_loss_weight": T.HARD_NEG_WEIGHT * a.lambda_distill,
            "mars_other_loss_weight": a.lambda_distill,
        },
    }
    (a.out_dir / "index-stats.json").write_text(json.dumps(stats, indent=1, default=str))
    if a.dry_run:
        print(json.dumps(stats, indent=1, default=str)); return 0

    mmap = T.WindowMMAP(smeta_all)
    model = WhaleMixV2(); model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    W = spec.window_frames
    src, val, pos = COL["src"], COL["val"], COL["pos"]
    hv = np.nonzero((src == 1) & val)[0]
    mv_all = np.nonzero((src == 0) & val)[0]
    rng = np.random.RandomState(12345)
    mpos = mv_all[COL["target"][mv_all] >= 0.7]; mneg = mv_all[COL["target"][mv_all] < 0.7]
    mv = np.sort(np.r_[mpos, rng.choice(mneg, min(len(mneg), max(0, a.mars_val_n - len(mpos))), replace=False)]) if len(mv_all) else mv_all
    ld = lambda idx: DataLoader(Rows(idx, mmap, stems, W, False), batch_size=512, num_workers=a.workers // 2, pin_memory=True)
    hv_loader, mv_loader = ld(hv), ld(mv)

    # ---- MARS student-mined hard negatives (train days only): MBARI < 0.1 but final.pt >= 0.3
    mt = np.nonzero((src == 0) & ~val)[0]
    if a.limit_files and len(mt) > 2000:
        mt = mt[:2000]
    if len(mt):
        s_mt = score(model, ld(mt), dev)
        hm = mt[(COL["target"][mt] < a.mars_mine_mbari) & (s_mt >= a.mars_mine_score)]
        COL["w"][hm] = np.maximum(COL["w"][hm], a.hard_weight * a.lambda_distill)
        stats["mars_student_hard"] = int(len(hm)); T.log(f"MARS student-mined hard negatives {len(hm)} of {len(mt)}")

    def evaluate(upd):
        sh = score(model, hv_loader, dev); yh = COL["target"][hv].astype(int)
        r = {"update": upd, "human_val_window_ap": window_ap(yh, sh), "human_val_n": int(len(hv)), "human_val_pos": int(yh.sum())}
        if len(mv):
            sm = score(model, mv_loader, dev); ym = (COL["target"][mv] >= 0.7).astype(int)
            r["mars_val_pr_auc"] = T.pr_auc(ym, sm); r["mars_val_roc"] = T.roc_auc(ym, sm)
        return r, sh

    base_m, _ = evaluate(0); T.log(f"VAL init {base_m}")
    tr = np.nonzero(~val)[0]
    hp = tr[(src[tr] == 1) & pos[tr]]; hn = tr[(src[tr] == 1) & ~pos[tr]]; mt = tr[src[tr] == 0]
    p = np.zeros(len(tr))
    pos_in = {i: j for j, i in enumerate(tr)}
    hf = a.human_frac if len(mt) else 1.0
    for grp, share in ((hp, hf * a.human_pos_frac), (hn, hf * (1 - a.human_pos_frac)), (mt, 1 - hf)):
        if len(grp): p[np.searchsorted(tr, grp)] = share / len(grp)
    sampler = WeightedRandomSampler(torch.from_numpy(p), num_samples=a.max_updates * a.batch, replacement=True)
    loader = DataLoader(Rows(tr, mmap, stems, W, True), batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                        pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    g = torch.Generator(); g.manual_seed(a.seed)
    best, best_u, since, upd, t0 = -1.0, 0, 0, 0, time.time()
    hist = [base_m]
    ck = a.out_dir / "checkpoints"; ck.mkdir(exist_ok=True)
    model.train()
    for b in loader:
        x = T.spec_augment(b["x"].to(dev, non_blocking=True), g).contiguous(memory_format=torch.channels_last)
        t, w = b["t"].to(dev), b["w"].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            logit = model(x)
        loss = (F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none") * w).sum() / w.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = T.lr_at(upd, a.lr, a.warmup, a.max_updates)
        for pg in opt.param_groups: pg["lr"] = lr
        opt.step(); upd += 1
        if upd % 100 == 0:
            T.log(f"update {upd}/{a.max_updates} loss={loss.item():.4f} lr={lr:.2e} {upd/(time.time()-t0):.2f} u/s")
        if upd % a.val_every == 0 or upd == a.max_updates:
            m, _ = evaluate(upd); hist.append(m)
            b0, m0 = base_m.get("mars_val_pr_auc", float("nan")), m.get("mars_val_pr_auc", float("nan"))
            ok = not (np.isfinite(b0) and np.isfinite(m0)) or m0 >= b0 - a.max_forget
            sc = m["human_val_window_ap"] if ok else -1.0
            if sc > best + 1e-5:
                best, best_u, since = sc, upd, 0
                T.atomic_save({"model": model.state_dict(), "update": upd, "val": m, "init": str(a.init), "args": vars(a)}, ck / "best.pt")
            else:
                since += 1
            T.log(f"VAL {m} forget_ok={ok} best={best:.4f}@{best_u}")
            (a.out_dir / "val-history.json").write_text(json.dumps(hist, indent=1, default=str))
            if since >= a.early_stop_vals:
                T.log("early stop"); break
        if upd >= a.max_updates:
            break
    T.atomic_save({"model": model.state_dict(), "update": upd}, ck / "latest.pt")

    # ---- lock thresholds on held-out HUMAN val with the official event rule (never on the sealed set)
    if (ck / "best.pt").is_file():
        model.load_state_dict(torch.load(ck / "best.pt", map_location=dev, weights_only=False)["model"])
    m, sh = evaluate(best_u)
    truth, reviewed, preds = [], [], []
    vfiles = [f for f in labels if H.human_val(f)]
    for f in vfiles:
        rid = f["rel"]
        truth += [{"recording_id": rid, "channel": 0, "label": "blue_a", "start_s": s, "end_s": e} for s, e in f["blue_a"]]
        sc_ = H.negative_scope(f) or [(0.0, f["dur_s"])]
        reviewed += [{"recording_id": rid, "channel": 0, "label": "blue_a", "start_s": max(0.0, s), "end_s": min(f["dur_s"], e)} for s, e in sc_]
    st_names = np.array([stems[i] for i in COL["stem"][hv]])
    rid_of = {"H__" + f["rel"].replace("/", "__")[:-4]: f["rel"] for f in vfiles}
    for i, s in zip(range(len(hv)), sh):
        t0_ = COL["frame0"][hv[i]] * spec.hop_length / spec.sample_rate
        preds.append({"recording_id": rid_of[st_names[i]], "channel": 0, "label": "blue_a", "start_s": float(t0_), "end_s": float(t0_ + span), "score": float(s)})
    rule = M.MatchRule()
    spans, rh, _ = M.reviewed_exposure(truth, reviewed, "blue_a")
    pts = M.precision_recall_sweep(truth, preds, rule, lambda q: M._centre_in(q, spans))
    n = len(truth)
    for q in pts:
        P = q["tp"] / (q["tp"] + q["fp"]) if q["tp"] + q["fp"] else 0.0; R = q["tp"] / max(n, 1)
        q.update(precision=P, recall=R, f1=2 * P * R / (P + R) if P + R else 0.0, fa_per_h=q["fp"] / rh if rh else None)
    bestf1 = max(pts, key=lambda q: (q["f1"], q["threshold"]))
    elig = [q for q in pts if q["recall"] >= T.LIGHT_V1_RECALL]
    matched = max(elig, key=lambda q: q["threshold"]) if elig else None
    lock = {"locked_on": "held-out human val (Dryad training zip, hl_common.human_val), event-match-v1 / ap-sweep-v2",
            "best_update": best_u, "val": m, "event_ap": M.sweep_average_precision(pts, n), "truth_events": n, "reviewed_hours": rh,
            "locked_threshold_best_f1": bestf1, "locked_threshold_matched_recall": matched,
            "note": "Use locked_threshold_best_f1 as the primary operating point on the sealed set; do not refit on sealed."}
    (a.out_dir / "locked-threshold.json").write_text(json.dumps(lock, indent=1, default=str))
    T.log(f"LOCKED {json.dumps({k: lock[k] for k in ('best_update', 'event_ap', 'locked_threshold_best_f1')}, default=str)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
