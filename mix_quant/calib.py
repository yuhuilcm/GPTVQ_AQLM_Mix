import random
from pathlib import Path

import torch

WIKI_TRAIN_PT = "/data/yuhui/dataset/calibration/qwen3_8_wikitext2_n256_s2048.pt"
AGENT_TRAIN_PT = "/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt"


def load_corpus_ids():
    wiki = torch.load(WIKI_TRAIN_PT, map_location="cpu", weights_only=True)
    agent = torch.load(AGENT_TRAIN_PT, map_location="cpu", weights_only=True)
    return wiki, agent


def calibration_splits(n_train=128, n_sel_per_domain=16, n_report_per_domain=32, seed=2026):
    wiki, agent = load_corpus_ids()
    wo = list(range(wiki.shape[0]))
    ao = list(range(agent.shape[0]))
    random.Random(seed).shuffle(wo)
    random.Random(seed + 1).shuffle(ao)

    w_tr, w_sel, w_rep = wo[:n_train], wo[n_train:n_train + n_sel_per_domain], wo[n_train + n_sel_per_domain:n_train + n_sel_per_domain + n_report_per_domain]
    a_tr, a_sel, a_rep = ao[:n_train], ao[n_train:n_train + n_sel_per_domain], ao[n_train + n_sel_per_domain:n_train + n_sel_per_domain + n_report_per_domain]
    assert not set(w_tr) & set(w_sel) and not set(w_tr) & set(w_rep) and not set(w_sel) & set(w_rep)
    assert not set(a_tr) & set(a_sel) and not set(a_tr) & set(a_rep) and not set(a_sel) & set(a_rep)

    def build(mode):
        if mode == "wiki":
            ids = wiki[w_tr]
        elif mode == "agent":
            ids = agent[a_tr]
        elif mode == "mix":
            ids = torch.cat([wiki[w_tr[:n_train // 2]]], dim=0)
            ids = torch.cat([ids, agent[a_tr[:n_train // 2]]], dim=0)
        else:
            raise ValueError(mode)
        return ids

    report = {
        "report_wiki_ids": wiki[w_rep],
        "report_agent_ids": agent[a_rep],
        "sel_ids": torch.cat([wiki[w_sel], agent[a_sel]], dim=0),
        # fixed token subsets for exact activation-MSE cross-checks
        "sel_wiki_ids": wiki[w_sel],
        "sel_agent_ids": agent[a_sel],
        "split_meta": {
            "seed": seed,
            "n_train": n_train,
            "n_sel_per_domain": n_sel_per_domain,
            "n_report_per_domain": n_report_per_domain,
            "w_tr": w_tr, "w_sel": w_sel, "w_rep": w_rep,
            "a_tr": a_tr, "a_sel": a_sel, "a_rep": a_rep,
        },
    }
    return build, report, wiki, agent


def get_wikitext_test_ids(model_path="/data/models/Qwen3.8-27B", seqlen=2048, max_windows=145, cache_path=None):
    if cache_path is not None and Path(cache_path).exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset
    from transformers import AutoTokenizer

    testdata = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")
    ids = testenc.input_ids
    n = min(max_windows, ids.numel() // seqlen)
    out = torch.stack([ids[0, i * seqlen:(i + 1) * seqlen] for i in range(n)], dim=0).contiguous()
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, cache_path)
    return out
