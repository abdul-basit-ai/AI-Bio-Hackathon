import sys

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from omni_lib import *

torch.set_num_threads(1)
torch.set_grad_enabled(False)
HID = [4, 8, 11]


def main():
    d, seqs, lp, ln = build_tokens()
    model = load_model()
    enc = model.omnibiota
    N = len(d)
    lens = np.array([len(s) for s in seqs])
    offs = np.concatenate([[0], np.cumsum(lens)])
    np.save(CACHE / "hid_offsets.npy", offs)
    mm = {L: np.lib.format.open_memmap(CACHE / f"hid_b{L}.npy", mode="w+", dtype=np.float16, shape=(int(offs[-1]), D)) for L in HID}
    order = np.argsort(lens)
    t = time.time()
    for s in range(0, N, 64):
        idx = order[s : s + 64]
        ids, mask, pm, rm = collate(seqs, lp, ln, idx)
        x = embed(enc, ids)
        am = mask[:, None, None, :]
        for i in range(max(HID)):
            x = enc.transformer.h[i](x, attn_mask=am)
            if (i + 1) in HID:
                xc = x.float().cpu().numpy().astype(np.float16)
                for j, r in enumerate(idx):
                    mm[i + 1][offs[r] : offs[r + 1]] = xc[j, : lens[r]]
        if (s // 64) % 50 == 0:
            print(s, round(time.time() - t), flush=True)
    for v in mm.values():
        v.flush()
    print("done", round(time.time() - t))


main()
