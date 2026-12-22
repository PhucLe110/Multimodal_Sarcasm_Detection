"""Tokenizer SentencePiece gốc cho ViSoBERT (uitnlp/visobert), dùng thay AutoTokenizer khi
model.text_encoder.tokenizer = sentencepiece.

Tokenizer HF của transformers 5.x tách sai mô hình BPE của ViSoBERT (P15, scripts/analysis/p15/check_tokenizer.py),
nên các run dùng ViSoBERT tokenize bằng file sentencepiece.bpe.model gốc, giống hệt extract_features.py của P15:
<s>=0, <pad>=1, </s>=2, <unk>=3, id của piece = id SentencePiece + 1; cắt dài thì giữ </s> ở cuối.
Chỉ hỗ trợ một segment (caption), đủ cho collator khi không ghép OCR/mô tả ảnh vào caption."""
from pathlib import Path

import torch


class SentencePieceTokenizer:
    bos_token_id, pad_token_id, eos_token_id, unk_token_id = 0, 1, 2, 3

    def __init__(self, name):
        import sentencepiece as spm
        from huggingface_hub import snapshot_download

        path = Path(name) if Path(name).is_dir() else Path(snapshot_download(name))
        self.sp = spm.SentencePieceProcessor(model_file=str(path / "sentencepiece.bpe.model"))
        self.mask_token_id = self.sp.get_piece_size() + 1
        self.all_special_ids = [self.bos_token_id, self.pad_token_id, self.eos_token_id, self.unk_token_id,
                                self.mask_token_id]
        self.all_special_tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]

    def full_ids(self, text):
        unk = self.sp.unk_id()
        return [self.bos_token_id] + [self.unk_token_id if i == unk else i + 1 for i in self.sp.encode(text)] + \
            [self.eos_token_id]

    def encode(self, text, truncation=False, max_length=None):
        ids = self.full_ids(text)
        if truncation and max_length and len(ids) > max_length:
            ids = ids[:max_length - 1] + [self.eos_token_id]
        return ids

    def __call__(self, text, text_pair=None, padding=False, truncation=False, max_length=None, return_tensors=None,
                 **_):
        if text_pair is not None:
            raise NotImplementedError("SentencePieceTokenizer chỉ hỗ trợ một segment (không ghép text từ ảnh)")
        single = isinstance(text, str)
        ids = [self.encode(t, truncation, max_length) for t in ([text] if single else text)]
        if return_tensors is None:
            out = {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}
            return {k: v[0] for k, v in out.items()} if single else out
        if return_tensors != "pt":
            raise ValueError("chỉ hỗ trợ return_tensors='pt'")
        width = max(len(x) for x in ids)
        if not padding and any(len(x) != width for x in ids):
            raise ValueError("các chuỗi dài khác nhau: cần padding=True để trả về tensor")
        input_ids = torch.full((len(ids), width), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(ids), width), dtype=torch.long)
        for r, x in enumerate(ids):
            input_ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}

    def num_special_tokens_to_add(self, pair=False):
        return 4 if pair else 2

    def tokenize(self, text):
        return self.sp.encode(text, out_type=str)

    def convert_tokens_to_string(self, tokens):
        return self.sp.decode_pieces(tokens)

    def convert_ids_to_tokens(self, ids):
        special = dict(zip(self.all_special_ids, self.all_special_tokens))
        return [special[i] if i in special else self.sp.id_to_piece(i - 1) for i in ids]
