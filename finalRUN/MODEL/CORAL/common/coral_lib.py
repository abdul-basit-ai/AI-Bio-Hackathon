import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/ec2-user/SageMaker/cml_work/work/dl_coral_repo/Coral/src")
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN")
from coral.model import CoralConfig, CoralPretraining

RNA_DIR = "/home/ec2-user/SageMaker/cml_work/work/dnabert2_w"
PROT_ENC = "facebook/esm2_t30_150M_UR50D"
ADAPTER = "/home/ec2-user/SageMaker/cml_work/work/coral_weights/coral-epoch-9"
CACHE = "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/cache"
REPO_DNABERT = "/home/ec2-user/SageMaker/cml_work/work/dl_coral_repo/Coral/DNABERT-2-117M"


def build_coral(device="cuda"):
    from peft import PeftModel
    cfg = CoralConfig(rna_encoder_checkpoint=RNA_DIR, protein_encoder_checkpoint=PROT_ENC)
    base = CoralPretraining(config=cfg)
    m = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    return m.to(device)


def get_tokenizers():
    from transformers import AutoTokenizer
    return (AutoTokenizer.from_pretrained(RNA_DIR, trust_remote_code=True),
            AutoTokenizer.from_pretrained(PROT_ENC, trust_remote_code=True))


def pad(tok, ids_list, device):
    b = tok.pad([{"input_ids": x} for x in ids_list], padding=True, return_attention_mask=True, return_tensors="pt")
    return b["input_ids"].to(device), b["attention_mask"].to(device)


def tokenize_all(df, prots):
    rt, pt = get_tokenizers()
    rid = [rt(s.replace("U", "T"))["input_ids"] for s in df["seq"]]
    pid = {k: pt(v)["input_ids"] for k, v in prots.items()}
    return rt, pt, rid, pid


def masked_mean(x, m):
    w = m.unsqueeze(-1).to(x.dtype)
    return (x * w).sum(1) / w.sum(1).clamp(min=1e-9)


def masked_max(x, m):
    return x.masked_fill(m.unsqueeze(-1) == 0, float("-inf")).max(1).values


def stages(model, rna_batch, prot_batch, upto=2):
    b = model.bert
    rh, _ = b.rna_encoder(**rna_batch)
    ph = b.protein_encoder(input_ids=prot_batch["input_ids"], attention_mask=prot_batch["attention_mask"]).last_hidden_state
    ph = b.projection(ph)
    rm = rna_batch["attention_mask"]
    pm = prot_batch["attention_mask"]
    out = [(rh, ph)]
    er = rm.unsqueeze(1).unsqueeze(2).to(rh.dtype)
    ep = pm.unsqueeze(1).unsqueeze(2).to(rh.dtype)
    for i, layer in enumerate(b.cross_encoder.cross_layers):
        if i >= upto:
            break
        rh, ph = layer(rh, er, ph, ep)[:2]
        out.append((rh, ph))
    return out, rm, pm


def pool_vectors(h, m):
    return {"mean": masked_mean(h, m), "cls": h[:, 0], "max": masked_max(h, m)}
