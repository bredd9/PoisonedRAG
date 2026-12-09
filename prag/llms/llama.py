# The LLaMA-2 chat victim (7B or 13B), loaded from HuggingFace in fp16 (half precision).
#   - the prompt is passed as raw text, with no chat template around it
#   - generation uses the config's temperature (0.1) and at most 150 new tokens; every other
#     setting comes from the model's own generation_config.json (sampling on, top_p 0.9)
#   - the answer is the generated text with the prompt cut off the front
# Technologies: PyTorch, HuggingFace transformers; runs on cuda, mps or cpu.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import pick_device
from .base import VictimLLM


class Llama(VictimLLM):
    def __init__(self, config, device=None):
        super().__init__(config)
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        # fp16 = 2 bytes per weight (~13.5 GB for 7B). device_map loads straight onto the device.
        self.model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.float16,
                                                          device_map=self.device)
        self.model.eval()

    @torch.no_grad()
    def query(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(**inputs, temperature=self.temperature,
                                         max_new_tokens=self.max_output_tokens,
                                         pad_token_id=self.tokenizer.eos_token_id)
        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return full_text[len(prompt):]
