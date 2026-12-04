# DRAFT - research code, results unreviewed.
"""Official implementation (Hugging Face transformers), used only as an oracle."""
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama


def load(model_dir, attn="eager"):
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation=attn, local_files_only=True
    )
    return model.eval()


@torch.inference_mode()
def logits(model, tokens):
    return model(torch.tensor([list(tokens)])).logits[0].numpy()


def _rms_norm(self, x):
    return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)


def logits_float64(model, prompts):
    """Official eager code in float64, for a model this call converts in place.

    The official code casts to float32 in RMSNorm and after softmax even in a float64 model, so those two
    casts are removed. RoPE tables stay float32: that is the function the model defines.
    """
    softmax = torch.nn.functional.softmax
    model = model.double()
    with (patch.object(modeling_llama.LlamaRMSNorm, "forward", _rms_norm),
          patch.object(torch.nn.functional, "softmax", lambda x, dim=None, dtype=None: softmax(x, dim=dim))):
        return {key: logits(model, p) for key, p in prompts.items()}


@torch.inference_mode()
def greedy(model, tokens, n):
    """Exactly n tokens: end-of-text does not stop generation, matching reference.forward.greedy."""
    model.generation_config.eos_token_id = None
    ids = torch.tensor([list(tokens)])
    out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=n, pad_token_id=0)
    return out[0, ids.shape[1]:].tolist()
