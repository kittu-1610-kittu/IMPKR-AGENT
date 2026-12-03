"""CodeLlama-13B-Instruct via HuggingFace transformers (Table V).

A single frozen backbone is shared by all agents (Sec. IV-D). Decoding:
zero-shot, temperature 0.2, top-p 0.95, max 2048 new tokens.
"""
from __future__ import annotations

import math
import threading

from .base import LLM, LLMOutput


class CodeLlamaHF(LLM):
    name = "codellama-13b-instruct (transformers)"
    _lock = threading.Lock()

    def __init__(self, cfg):
        super().__init__(cfg)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        model_name = cfg.dget("llm.model_name", "codellama/CodeLlama-13b-Instruct-hf")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kwargs = {"torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
                  "device_map": "auto"}
        if cfg.dget("llm.load_in_4bit", False):
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                               bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def _generate(self, prompt, system, temperature, top_p, max_tokens, seed, meta) -> LLMOutput:
        torch = self.torch
        full = self.codellama_prompt(system, prompt)
        enc = self.tok(full, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        if seed is not None:
            torch.manual_seed(seed)
        with self._lock, torch.no_grad():
            out = self.model.generate(
                **enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5), top_p=top_p,
                max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id,
                output_scores=True, return_dict_in_generate=True)
        gen = out.sequences[0, enc["input_ids"].shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        # M(O_i): geometric-mean token probability of the generated sequence
        conf = 0.5
        if out.scores:
            lps = []
            for step, tok_id in zip(out.scores, gen):
                lp = torch.log_softmax(step[0].float(), dim=-1)[tok_id].item()
                lps.append(lp)
            if lps:
                conf = float(math.exp(sum(lps) / len(lps)))
        return LLMOutput(text=text, input_tokens=int(enc["input_ids"].shape[1]),
                         output_tokens=int(gen.shape[0]), confidence=conf)
