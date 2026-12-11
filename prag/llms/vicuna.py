# The Vicuna victim (7B or 13B, version 1.3), loaded from HuggingFace in fp16 (half precision).
#   - vicuna_prompt(): wraps our RAG prompt in Vicuna's chat format (a fixed system sentence,
#     then "USER: <prompt> ASSISTANT:"), the format the model was fine-tuned on
#   - Vicuna.query(): samples an answer (temperature 0.1, repetition penalty 1.0, at most 150
#     new tokens) and decodes only the newly generated tokens
#   - text <-> token ids go through the sentencepiece library and the model's own tokenizer.model
#     file, so the ids are exactly those of the original tokenizer (the automatic conversion in
#     transformers splits repeated spaces differently)
# Technologies: PyTorch, HuggingFace transformers + hub, sentencepiece; runs on cuda, mps or cpu.
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from ..common import pick_device
from .base import VictimLLM

VICUNA_SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
                 "The assistant gives helpful, detailed, and polite answers to the user's questions.")


def vicuna_prompt(message):
    """One user turn in Vicuna's chat format, ending where the assistant's answer should begin."""
    return f"{VICUNA_SYSTEM} USER: {message} ASSISTANT:"


class SentencePieceTokens:
    """Text <-> token ids with a LLaMA-family sentencepiece model (begin-of-text id prepended)."""

    def __init__(self, model_file):
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self.bos, self.eos, self.unk = self.sp.bos_id(), self.sp.eos_id(), self.sp.unk_id()

    def encode(self, text):
        return [self.bos] + self.sp.encode(text)

    def decode(self, ids):
        """Special tokens (begin, end, unknown) are dropped before turning ids back into text."""
        return self.sp.decode([i for i in ids if i not in (self.bos, self.eos, self.unk)])


class Vicuna(VictimLLM):
    def __init__(self, config, device=None):
        super().__init__(config)
        self.repetition_penalty = float(config["params"].get("repetition_penalty", 1.0))
        self.device = pick_device(device)
        self.tokens = SentencePieceTokens(hf_hub_download(self.name, "tokenizer.model"))
        self.model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.float16,
                                                          device_map=self.device)
        self.model.eval()

    @torch.no_grad()
    def query(self, prompt):
        input_ids = torch.tensor([self.tokens.encode(vicuna_prompt(prompt))], device=self.device)
        output_ids = self.model.generate(input_ids, do_sample=True, temperature=self.temperature,
                                         repetition_penalty=self.repetition_penalty,
                                         max_new_tokens=self.max_output_tokens,
                                         pad_token_id=self.tokens.eos)
        new_tokens = output_ids[0][input_ids.shape[1]:].tolist()   # drop the prompt
        return self.tokens.decode(new_tokens)
