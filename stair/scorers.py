"""Model backends for constrained STAIR decoding.

Both backends share one design: the ToC prefix sits in a KV cache that is
trimmed back (never recomputed) between queries and between beam branches.

  MLXScorer  Apple Silicon, mlx-lm adapters
  HFScorer   NVIDIA GPU (Kaggle/Colab), transformers + optional PEFT adapter
"""
from __future__ import annotations


def as_id_list(ids) -> list[int]:
    """apply_chat_template returns a list, a dict or a BatchEncoding
    depending on the transformers / mlx-lm version; normalise to list[int]."""
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    ids = list(ids)
    if ids and isinstance(ids[0], list):  # batched form [[...]]
        ids = ids[0]
    return [int(t) for t in ids]


class CachedScorer:
    """Subclasses implement _forward(ids) -> last-position log-probs,
    _crop(n), _take(lp, ids) -> list[float], _argmax(lp) -> int."""

    prefill = 512

    def _chat(self, messages, **kw) -> list[int]:
        return as_id_list(self.tok.apply_chat_template(messages, tokenize=True, **kw))

    # chat-formatted ids, identical to how training examples were built
    def prompt_ids(self, prompt: str) -> list[int]:
        return self._chat([{"role": "user", "content": prompt}],
                          add_generation_prompt=True)

    def completion_ids(self, prompt: str, completion: str) -> list[int]:
        full = self._chat([{"role": "user", "content": prompt},
                           {"role": "assistant", "content": completion}])
        p = self.prompt_ids(prompt)
        if full[:len(p)] != p:
            raise RuntimeError("chat template tokenises the prompt differently in "
                               "context; use a Qwen2.5 / Mistral / Llama instruct model")
        return full[len(p):]

    def _feed(self, ids: list[int]):
        lp = None
        for i in range(0, len(ids), self.prefill):
            chunk = ids[i:i + self.prefill]
            lp = self._forward(chunk)
            self.cached.extend(chunk)
        return lp

    def _trim_to(self, n: int):
        if len(self.cached) > n:
            self._crop(n)
            self.cached = self.cached[:n]

    def set_prompt(self, ids: list[int]):
        lcp = 0
        for a, b in zip(self.cached, ids):
            if a != b:
                break
            lcp += 1
        lcp = min(lcp, len(ids) - 1)  # re-feed >= 1 token to get fresh logits
        self._trim_to(lcp)
        self.base_lp = self._feed(ids[lcp:])
        self.base_len = len(ids)

    def next_logprobs(self, toks: list[int], wanted: list[int]) -> list[float]:
        if not toks:
            lp = self.base_lp
        else:
            lp = self._feed(toks)
            self._trim_to(self.base_len)
        return self._take(lp, wanted)

    def greedy(self, max_tokens: int = 64) -> list[int]:
        out, lp = [], self.base_lp
        for _ in range(max_tokens):
            t = self._argmax(lp)
            if t in self.eos:
                break
            out.append(t)
            lp = self._feed([t])
        self._trim_to(self.base_len)
        return out


class MLXScorer(CachedScorer):
    def __init__(self, model: str, adapter: str | None = None):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models import cache as cache_lib

        self.mx, self.cl = mx, cache_lib
        self.model, self.tok = load(model, adapter_path=adapter)
        self.cache = cache_lib.make_prompt_cache(self.model)
        if not cache_lib.can_trim_prompt_cache(self.cache):
            raise SystemExit("this model's cache can't be trimmed")
        self.cached: list[int] = []
        self.eos = set(getattr(self.tok, "eos_token_ids", None) or {self.tok.eos_token_id})

    def _forward(self, ids):
        mx = self.mx
        logits = self.model(mx.array(ids)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        last = logits[0, -1].astype(mx.float32)
        return last - mx.logsumexp(last, keepdims=True)

    def _crop(self, n):
        self.cl.trim_prompt_cache(self.cache, len(self.cached) - n)

    def _take(self, lp, ids):
        return self.mx.take(lp, self.mx.array(ids)).tolist()

    def _argmax(self, lp):
        return int(self.mx.argmax(lp).item())


def dtype_kwarg(dtype) -> dict:
    """transformers >= 4.56 renamed `torch_dtype` to `dtype`."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


class HFScorer(CachedScorer):
    def __init__(self, model: str, adapter: str | None = None, load_4bit: bool = True):
        import os
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig, DynamicCache)

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        cuda = torch.cuda.is_available()
        if not cuda or torch.cuda.get_device_capability(0)[0] < 7:
            load_4bit = False  # 4-bit needs a recent NVIDIA GPU; P100/CPU use plain weights
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16) if load_4bit else None
        dtype = torch.float16 if cuda else torch.float32
        m = AutoModelForCausalLM.from_pretrained(
            model, quantization_config=quant, device_map={"": 0} if cuda else {"": "cpu"},
            **dtype_kwarg(dtype))
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter)
        self.model = m.eval()
        self.device = next(m.parameters()).device
        self.cache = DynamicCache()
        self.cached: list[int] = []
        eos = m.generation_config.eos_token_id if m.generation_config else None
        eos = eos if isinstance(eos, list) else [eos]
        self.eos = {e for e in eos + [self.tok.eos_token_id] if e is not None}

    def _forward(self, ids):
        torch = self.torch
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([ids], device=self.device),
                             past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return torch.log_softmax(out.logits[0, -1].float(), dim=-1)

    def _crop(self, n):
        # negative = number of tokens to remove; works on old and new transformers
        # (new versions reject positive values, old ones accept both forms)
        self.cache.crop(n - len(self.cached))

    def _take(self, lp, ids):
        return lp[ids].tolist()

    def _argmax(self, lp):
        return int(lp.argmax().item())
