import math
import torch
import torch.nn as nn
from coral_lib import build_coral, pad, masked_mean, masked_max


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * self.scale


def wrap_lora(module, names, r, alpha):
    n = 0
    for pn, child in list(module.named_modules()):
        for cn, c in list(child.named_children()):
            if isinstance(c, nn.Linear) and cn in names:
                setattr(child, cn, LoRALinear(c, r, alpha))
                n += 1
    return n


class CoralRegressor(nn.Module):
    def __init__(self, protein_ids, cross_train=(), rna_blocks=0, prot_blocks=0, lora_rna=0, lora_prot=0, lora_cross=False,
                 lora_r=8, lora_alpha=16, feat="final", head_h=1024, head_dropout=0.6, head_layers=2, train_projection=False, n_layers=2):
        super().__init__()
        full = build_coral("cpu")
        b = full.bert
        self.rna_encoder = b.rna_encoder
        self.protein_encoder = b.protein_encoder
        self.projection = b.projection
        self.cross_layers = b.cross_encoder.cross_layers[:n_layers]
        del full
        for p in self.parameters():
            p.requires_grad_(False)
        self.lora_params = []
        if lora_rna:
            layers = self.rna_encoder.encoder.layer
            for blk in layers[len(layers) - lora_rna:]:
                wrap_lora(blk, {"Wqkv", "wo", "dense"}, lora_r, lora_alpha)
        if lora_prot:
            layers = self.protein_encoder.encoder.layer
            for blk in layers[len(layers) - lora_prot:]:
                wrap_lora(blk, {"query", "key", "value", "dense"}, lora_r, lora_alpha)
        if lora_cross:
            for i, l in enumerate(self.cross_layers):
                wrap_lora(l, {"query", "key", "value", "dense"}, lora_r, lora_alpha)
        for n, p in self.named_parameters():
            if n.endswith(".A") or n.endswith(".B"):
                p.requires_grad_(True)
        self.cross_train = set(cross_train)
        for i in self.cross_train:
            for p in self.cross_layers[i].parameters():
                p.requires_grad_(True)
        if rna_blocks:
            for blk in self.rna_encoder.encoder.layer[-rna_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        if prot_blocks:
            for blk in self.protein_encoder.encoder.layer[-prot_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in self.protein_encoder.encoder.emb_layer_norm_after.parameters():
                p.requires_grad_(True)
        if train_projection:
            for p in self.projection.parameters():
                p.requires_grad_(True)
        self.feat = feat
        self.register_buffer("pids", protein_ids["input_ids"])
        self.register_buffer("pmask", protein_ids["attention_mask"])
        nstage = {"final": 1, "s0+final": 2, "all": n_layers + 1}[feat]
        d = 768 * 3 * nstage + 768 * nstage
        if feat == "s0+final":
            d = 768 * 3 + 768 + 768 * 3 + 768
        mods, din = [], d
        for _ in range(head_layers):
            mods += [nn.Linear(din, head_h), nn.GELU(), nn.Dropout(head_dropout)]
            din = head_h
        mods += [nn.Linear(din, 1)]
        self.head = nn.Sequential(*mods)
        self.n_pre_trainable = sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and not n.startswith("head"))
        self.n_head = sum(p.numel() for p in self.head.parameters())

    def set_modes(self):
        self.eval()
        for i in self.cross_train:
            self.cross_layers[i].train()
        if any(p.requires_grad for p in self.rna_encoder.parameters()):
            self.rna_encoder.train()
        if any(p.requires_grad for p in self.protein_encoder.parameters()):
            self.protein_encoder.train()
        self.head.train()

    def _cross(self, rh, rm, ph, pm, protein_grad):
        er = rm.unsqueeze(1).unsqueeze(2).to(rh.dtype)
        ep = pm.unsqueeze(1).unsqueeze(2).to(rh.dtype)
        outs = [(rh, ph)]
        for i, layer in enumerate(self.cross_layers):
            trainable = any(p.requires_grad for p in layer.parameters())
            hasgrad = trainable or rh.requires_grad
            if hasgrad:
                rh, ph = layer(rh, er, ph, ep)[:2]
            else:
                with torch.no_grad():
                    rh, ph = layer(rh, er, ph, ep)[:2]
            outs.append((rh, ph))
        return outs

    def forward(self, rna_ids, rna_mask, pidx):
        rna_grad = any(p.requires_grad for p in self.rna_encoder.parameters())
        prot_grad = any(p.requires_grad for p in self.protein_encoder.parameters())
        with torch.set_grad_enabled(rna_grad):
            rh, _ = self.rna_encoder(input_ids=rna_ids, attention_mask=rna_mask)
        with torch.set_grad_enabled(prot_grad):
            up = self.protein_encoder(input_ids=self.pids, attention_mask=self.pmask).last_hidden_state
        with torch.set_grad_enabled(prot_grad or any(p.requires_grad for p in self.projection.parameters())):
            up = self.projection(up)
        ph = up[pidx]
        pm = self.pmask[pidx]
        outs = self._cross(rh, rna_mask, ph, pm, prot_grad)
        sel = {"final": [-1], "s0+final": [0, -1], "all": list(range(len(outs)))}[self.feat]
        parts = []
        for s in sel:
            r, p = outs[s]
            parts += [masked_mean(r, rna_mask), r[:, 0], masked_max(r, rna_mask), masked_mean(p, pm)]
        z = torch.cat(parts, -1).float()
        return self.head(z).squeeze(-1)
