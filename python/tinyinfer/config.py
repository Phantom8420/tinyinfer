# DRAFT - research code, results unreviewed.
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    vocab_size: int
    d_model: int
    d_ff: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    rope_theta: float
    max_seq: int
    tied: bool

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    @classmethod
    def from_hf(cls, c):
        # Refuse anything the forward pass does not implement rather than compute wrong logits.
        required = {
            "model_type": "llama", "hidden_act": "silu", "rope_scaling": None,
            "attention_bias": False, "mlp_bias": False, "rope_interleaved": False,
        }
        for key, want in required.items():
            if c.get(key, want) != want:
                raise ValueError(f"unsupported config: {key}={c[key]!r}")
        n_heads, n_kv, d = c["num_attention_heads"], c["num_key_value_heads"], c["hidden_size"]
        if n_heads % n_kv or d % n_heads or c.get("head_dim", d // n_heads) != d // n_heads:
            raise ValueError("unsupported head layout")
        return cls(
            vocab_size=c["vocab_size"], d_model=d, d_ff=c["intermediate_size"],
            n_layers=c["num_hidden_layers"], n_heads=n_heads, n_kv_heads=n_kv,
            norm_eps=c["rms_norm_eps"], rope_theta=c["rope_theta"],
            max_seq=c["max_position_embeddings"], tied=c["tie_word_embeddings"],
        )

    @classmethod
    def load(cls, model_dir):
        return cls.from_hf(json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8")))
