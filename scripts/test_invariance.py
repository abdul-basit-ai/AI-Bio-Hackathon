"""Unit tests: (1) rotation invariance of the model output, (2) translation invariance, (3) mirror images differ (chirality)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import model as M, dataset as DS
D = sys.argv[1]
ds = DS.PdbSamples(D, ("val",))
items = [ds.get(i, False) for i in range(4)]
dev = "cuda" if torch.cuda.is_available() else "cpu"
b = DS.collate(items, dev)
net = M.ContactModel().to(dev).eval()
print("params: %.2f M" % (M.n_params(net) / 1e6))
def rot():
    q, _ = np.linalg.qr(np.random.randn(3, 3)); q = q * np.sign(np.linalg.det(q)); return torch.tensor(q, dtype=torch.float32, device=dev)
def transform(b, R, t, mirror=False):
    b2 = dict(b)
    for k in ("p_pos", "r_pos"): b2[k] = b[k] @ R + t
    for k in ("p_vec", "r_vec"): b2[k] = b[k] @ R
    if mirror:
        for k in ("p_pos", "r_pos"): b2[k] = b2[k] * torch.tensor([-1., 1, 1], device=dev)
        for k in ("p_vec", "r_vec"): b2[k] = b2[k] * torch.tensor([-1., 1, 1], device=dev)
    return b2
with torch.no_grad():
    y0 = net(b)
    m = (b["p_mask"][:, :, None] & b["r_mask"][:, None, :])[..., None]
    for name, b2 in [("random rotation", transform(b, rot(), 0)), ("rotation+translation", transform(b, rot(), torch.randn(3, device=dev) * 30)),
                     ("mirror image", transform(b, torch.eye(3, device=dev), 0, mirror=True))]:
        y = net(b2); err = ((y - y0).abs() * m).max().item()
        print(f"{name:22s} max |delta logit| = {err:.2e}   (output scale {((y0.abs())*m).mean().item():.3f})")
