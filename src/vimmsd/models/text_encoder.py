import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from vimmsd.models.freezing import freeze_encoder
from vimmsd.models.spm_tokenizer import SentencePieceTokenizer


class TextEncoder(nn.Module):
    """Wrapper PhoBERT: trả về hidden state từng token (cho cross-attention) và vector <s> (cho concat)."""

    def __init__(self, name="vinai/phobert-base", freeze=False, unfreeze_last_n=0, tokenizer="auto"):
        super().__init__()
        self.model = AutoModel.from_pretrained(name)
        if tokenizer == "sentencepiece":  # ViSoBERT: tokenizer HF của transformers 5.x tách sai, xem spm_tokenizer.py
            self.tokenizer = SentencePieceTokenizer(name)
        elif tokenizer == "auto":
            self.tokenizer = AutoTokenizer.from_pretrained(name)
        else:
            raise ValueError(f"model.text_encoder.tokenizer phải là auto | sentencepiece, nhận {tokenizer!r}")
        self.hidden_size = self.model.config.hidden_size
        self.frozen = freeze
        self.unfrozen_blocks = freeze_encoder(self.model, freeze, unfreeze_last_n)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()  # phần đóng băng luôn tắt dropout
            for block in self.unfrozen_blocks:
                block.train(mode)
        return self

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        tokens = out.last_hidden_state
        return {"tokens": tokens, "mask": attention_mask.bool(), "pooled": tokens[:, 0]}
