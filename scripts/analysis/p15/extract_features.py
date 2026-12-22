"""P15 Stage A: caption features of all 10,805 training posts from frozen PhoBERT / ViSoBERT (cls + masked mean).

    export VIMMSD_ENV=server HF_HUB_OFFLINE=1
    python scripts/analysis/p15/extract_features.py                      # all three encoders
    python scripts/analysis/p15/extract_features.py --encoders visobert --limit 64 --out-dir /tmp/x   # smoke

Protocol: reports/results/p15_visobert_probe/PROTOCOL.md. Only the train file is read; no test split is loaded.
ViSoBERT is tokenized with its original SentencePiece BPE model (model id = piece id + 1), because the HF tokenizer
of transformers 5.x mis-segments that BPE model; the HF/SentencePiece disagreement rate is reported as a diagnostic.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from vimmsd.data.dataset import ViMMSDDataset, load_records
from vimmsd.data.preprocessing import TextPreprocessor
from vimmsd.utils.config import load_config

MAX_LEN = 256
ENCODERS = {
    "phobert": {"model": "vinai/phobert-base", "text": {}},
    "visobert": {"model": "uitnlp/visobert", "text": {"word_segment": "none"}},
    "visobert_raw": {"model": "uitnlp/visobert",
                     "text": {"word_segment": "none", "emoji": "keep", "normalize_teencode": False}},
}


class SentencePieceIds:
    """ViSoBERT tokenization with the original SentencePiece model: <s>=0, <pad>=1, </s>=2, <unk>=3, id = piece + 1."""

    def __init__(self, name):
        import sentencepiece as spm
        from huggingface_hub import snapshot_download
        self.sp = spm.SentencePieceProcessor(model_file=str(Path(snapshot_download(name)) / "sentencepiece.bpe.model"))
        self.bos, self.pad, self.eos, self.unk = 0, 1, 2, 3

    def full_ids(self, text):
        return [self.bos] + [self.unk if i == self.sp.unk_id() else i + 1 for i in self.sp.encode(text)] + [self.eos]


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                           text=True).stdout.strip()
    return head, bool(dirty)


def captions(cfg, text_overrides, cache_dir, cache_file, require_cache):
    data_dir = Path(cfg.paths.data_dir)
    label2id = {l: i for i, l in enumerate(cfg.data.labels)}
    records = load_records(data_dir / cfg.data.train_json, data_dir / cfg.data.train_image_dir, label2id)
    text_cfg = {**dict(cfg.data.text), **text_overrides, "cache_file": cache_file}
    pre = TextPreprocessor.from_config(text_cfg)
    if require_cache:  # PhoBERT: the shared cache must match, otherwise process_all would overwrite it
        cached = pre.load_cache(Path(cache_dir) / cache_file)
        missing = [r["caption"] for r in records if r["caption"] not in cached]
        assert cached and not missing, f"shared cache mismatch: {len(cached)} cached, {len(missing)} missing"
    ds = ViMMSDDataset(records, text_preprocessor=pre, load_image=False, cache_dir=str(cache_dir))
    return [r["id"] for r in records], np.array([r["label"] for r in records]), list(ds.texts), pre.kwargs


@torch.no_grad()
def encode(model, id_lists, device, batch_size):
    order = np.argsort([len(x) for x in id_lists], kind="stable")
    cls = torch.empty(len(id_lists), model.config.hidden_size)
    mean = torch.empty_like(cls)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = max(len(id_lists[i]) for i in idx)
        ids = torch.full((len(idx), L), model.config.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(id_lists[i])] = torch.tensor(id_lists[i])
            mask[r, :len(id_lists[i])] = 1
        h = model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state.float().cpu()
        m = mask.unsqueeze(-1).float()
        cls[torch.as_tensor(idx)] = h[:, 0]
        mean[torch.as_tensor(idx)] = (h * m).sum(1) / m.sum(1)
    return cls, mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/fusion_cross_attn_frozen_logit_adjustment.yaml")
    p.add_argument("--encoders", nargs="*", default=list(ENCODERS))
    p.add_argument("--out-dir", default="data/server/outputs/p15_visobert_probe")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N captions only")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_config(args.config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())
    head, dirty = git_state()
    meta_path = out / "extraction_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    for enc in args.encoders:
        spec = ENCODERS[enc]
        t0 = time.time()
        shared = enc == "phobert"
        cache_dir = Path(cfg.data.text.cache_dir or cfg.paths.cache_dir) if shared else out
        cache_file = cfg.data.text.cache_file if shared else f"text_preprocessed_{enc}.json"
        ids, labels, texts, text_kwargs = captions(cfg, spec["text"], cache_dir, cache_file, require_cache=shared)
        if args.limit:
            ids, labels, texts = ids[:args.limit], labels[:args.limit], texts[:args.limit]
        else:
            assert len(ids) == 10805 and set(ids) == set(manifest["folds"]), "train ids must equal the fold manifest"
        hf_tok = AutoTokenizer.from_pretrained(spec["model"])
        if spec["model"] == "uitnlp/visobert":
            spm_tok = SentencePieceIds(spec["model"])
            full = [spm_tok.full_ids(t) for t in texts]
            hf_full = [hf_tok(t)["input_ids"] for t in texts]
            diag_extra = {"hf_tokenizer_differs_share": float(np.mean([a != b for a, b in zip(full, hf_full)])),
                          "tokenizer": "sentencepiece BPE (sentencepiece.bpe.model), id = piece id + 1"}
            unk = spm_tok.unk
            id_lists = [x if len(x) <= MAX_LEN else x[:MAX_LEN - 1] + [spm_tok.eos] for x in full]
        else:
            full = [hf_tok(t)["input_ids"] for t in texts]
            id_lists = [hf_tok(t, truncation=True, max_length=MAX_LEN)["input_ids"] for t in texts]
            unk = hf_tok.unk_token_id
            diag_extra = {"tokenizer": f"HF {type(hf_tok).__name__}"}
        lens = np.array([len(x) for x in full])
        n_words = np.array([max(len(t.split()), 1) for t in texts])
        diag = {
            "n": len(ids), "truncated": int((lens > MAX_LEN).sum()), "truncated_share": float((lens > MAX_LEN).mean()),
            "len_with_specials": {"median": float(np.median(lens)), "p95": float(np.percentile(lens, 95)),
                                  "max": int(lens.max())},
            "unk_rate": float(sum(x.count(unk) for x in full) / max(sum(len(x) - 2 for x in full), 1)),
            "tokens_per_word": float(np.mean([(len(x) - 2) / w for x, w in zip(full, n_words)])),
            "empty_captions": int(sum(not t.strip() for t in texts)),
            **diag_extra,
        }
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        model = AutoModel.from_pretrained(spec["model"], dtype=torch.float32)
        assert model.config.hidden_size == 768
        try:
            model = model.to(device).eval()
            cls, mean = encode(model, id_lists, device, args.batch_size)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            device = "cpu"
            model = model.to(device).eval()
            cls, mean = encode(model, id_lists, device, args.batch_size)
        assert torch.isfinite(cls).all() and torch.isfinite(mean).all()
        for pooling, z in (("cls", cls), ("mean", mean)):
            torch.save({"ids": ids, "labels": torch.as_tensor(labels), "z": z, "encoder": enc, "pooling": pooling,
                        "model": spec["model"]}, out / f"features_{enc}_{pooling}.pt")
        meta[enc] = {"model": spec["model"], "preprocessing": text_kwargs, "max_length": MAX_LEN, "device": device,
                     "dtype": "float32", "batch_size": args.batch_size, "runtime_s": round(time.time() - t0, 1),
                     "git_head": head, "git_dirty_tracked": dirty, "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__, "limit": args.limit, **diag}
        print(enc, json.dumps(meta[enc], ensure_ascii=False))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
