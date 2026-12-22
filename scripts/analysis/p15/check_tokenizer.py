"""P15 diagnostic: which ViSoBERT tokenization matches pre-training? Masked-LM pseudo-log-likelihood (mask one token at
a time, score it) of the original SentencePiece segmentation vs the HF transformers tokenizer, on the same captions.
The segmentation the model was pre-trained on should score much better. Train captions only, CPU, no labels used.

    VIMMSD_ENV=server HF_HUB_OFFLINE=1 python scripts/analysis/p15/check_tokenizer.py --n 40
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from extract_features import ENCODERS, SentencePieceIds, captions  # noqa: E402

from vimmsd.utils.config import load_config  # noqa: E402


@torch.no_grad()
def pll(model, ids, mask_id):
    ids = torch.tensor(ids)
    pos = torch.arange(1, len(ids) - 1)
    batch = ids.repeat(len(pos), 1)
    batch[torch.arange(len(pos)), pos] = mask_id
    logp = model(input_ids=batch).logits.log_softmax(-1)
    return logp[torch.arange(len(pos)), pos, ids[pos]].sum().item(), len(pos)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/fusion_cross_attn_frozen_logit_adjustment.yaml")
    p.add_argument("--out", default="data/server/outputs/p15_visobert_probe")
    p.add_argument("--n", type=int, default=40)
    args = p.parse_args()
    cfg = load_config(args.config)
    _, _, texts, _ = captions(cfg, ENCODERS["visobert"]["text"], Path(args.out), "text_preprocessed_visobert.json",
                              require_cache=False)
    rng = np.random.default_rng(0)
    pick = [texts[i] for i in rng.permutation(len(texts)) if 5 <= len(texts[i].split()) <= 40][:args.n]
    spm_tok, hf_tok = SentencePieceIds("uitnlp/visobert"), AutoTokenizer.from_pretrained("uitnlp/visobert")
    model = AutoModelForMaskedLM.from_pretrained("uitnlp/visobert", dtype=torch.float32).eval()
    mask_id = hf_tok.mask_token_id
    rows = []
    for t in pick:
        a, b = spm_tok.full_ids(t), hf_tok(t)["input_ids"]
        (la, na), (lb, nb) = pll(model, a, mask_id), pll(model, b, mask_id)
        rows.append({"spm_tokens": na, "hf_tokens": nb, "spm_pll": la, "hf_pll": lb, "same": a == b,
                     "spm_ppl_per_char": float(np.exp(-la / len(t))), "hf_ppl_per_char": float(np.exp(-lb / len(t)))})
    res = {"n_captions": len(rows), "mask_token_id": mask_id,
           "share_identical": float(np.mean([r["same"] for r in rows])),
           "mean_tokens": {"spm": float(np.mean([r["spm_tokens"] for r in rows])),
                           "hf": float(np.mean([r["hf_tokens"] for r in rows]))},
           "pll_per_char_total": {"spm": sum(r["spm_pll"] for r in rows) / sum(len(t) for t in pick),
                                  "hf": sum(r["hf_pll"] for r in rows) / sum(len(t) for t in pick)},
           "share_spm_better": float(np.mean([r["spm_pll"] > r["hf_pll"] for r in rows if not r["same"]] or [np.nan])),
           "example": {"text": pick[0][:120], "spm": spm_tok.sp.encode(pick[0], out_type=str)[:20],
                       "hf": hf_tok.tokenize(pick[0])[:20]}}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "tokenizer_check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
