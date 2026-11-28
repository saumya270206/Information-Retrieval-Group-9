import numpy as np, torch


def predict_logits(model, tok, evid, claims, order, max_len, bs, device):
    """Logits in canonical label order [True, Conflicting, False]."""
    model.eval()
    idx = np.argsort([len(e) + len(c) for e, c in zip(evid, claims)])
    out = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        enc = tok([evid[i] for i in b], [claims[i] for i in b], truncation="only_first",
                  max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            lg = model(**enc).logits.float()
        out.append(lg[:, order].cpu().numpy())
    res = np.concatenate(out)
    inv = np.empty_like(idx); inv[idx] = np.arange(len(idx))
    return res[inv]
