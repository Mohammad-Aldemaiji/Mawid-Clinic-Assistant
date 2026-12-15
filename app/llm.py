"""ALLaM tokenizer and model wrappers.

The tokenizer tries the normal transformers loader first. Some Colab images
have a protobuf/sentencepiece version clash that breaks it, so it falls back
to reading the SentencePiece file directly and rendering the model's own chat
template from tokenizer_config.json.
"""

import json
import re
import time

MODEL_NAME = "humain-ai/ALLaM-7B-Instruct-preview"


class AllamTokenizer:
    def __init__(self, name=MODEL_NAME):
        self.name = name
        try:
            from transformers import AutoTokenizer
            self.hf = AutoTokenizer.from_pretrained(name)
            self.hf.encode("test")
            self.backend = "transformers"
            self.eos_id = self.hf.eos_token_id
        except Exception:
            self._load_sentencepiece(name)

    def _load_sentencepiece(self, name):
        import jinja2
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download

        self.hf = None
        self.backend = "sentencepiece"
        self.sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
        config = json.load(open(hf_hub_download(name, "tokenizer_config.json"), encoding="utf-8"))
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

        def raise_exception(msg):
            raise ValueError(msg)

        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(config["chat_template"])
        b = config.get("bos_token", "<s>"); self.bos_text = b["content"] if isinstance(b, dict) else b
        e = config.get("eos_token", "</s>"); self.eos_text = e["content"] if isinstance(e, dict) else e
        self.eos_id = self.sp.eos_id()

    def count(self, text):
        if self.backend == "transformers":
            return len(self.hf.encode(text, add_special_tokens=False))
        return len(self.sp.encode(text))

    def encode_chat(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.backend == "transformers":
            text = self.hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return self.hf(text, add_special_tokens=False)["input_ids"]
        text = self.template.render(
            messages=messages, bos_token=self.bos_text, eos_token=self.eos_text,
            add_generation_prompt=True,
        )
        ids = []
        for piece in re.split(f"({re.escape(self.bos_text)}|{re.escape(self.eos_text)})", text):
            if piece == self.bos_text:
                ids.append(self.sp.bos_id())
            elif piece == self.eos_text:
                ids.append(self.sp.eos_id())
            elif piece:
                ids.extend(self.sp.encode(piece))
        return ids

    def decode(self, ids):
        if self.backend == "transformers":
            return self.hf.decode(ids, skip_special_tokens=True)
        return self.sp.decode([i for i in ids if i != self.sp.eos_id()])


class AllamModel:
    """ALLaM-7B in 4-bit on a GPU (about 5 GB of GPU memory)."""

    def __init__(self, tokenizer, name=MODEL_NAME):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
        self.torch = torch
        self.tok = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
            device_map="auto",
        )
        self.model.eval()

    def chat(self, system, user, max_new_tokens=200):
        ids = self.tok.encode_chat(system, user)
        input_ids = self.torch.tensor([ids], device=self.model.device)
        start = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                input_ids,
                attention_mask=self.torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=self.tok.eos_id,
                pad_token_id=self.tok.eos_id,
            )
        new_ids = out[0][len(ids):].tolist()
        return {
            "text": self.tok.decode(new_ids).strip(),
            "tokens_in": len(ids),
            "tokens_out": len(new_ids),
            "seconds": time.perf_counter() - start,
        }
