import pytest

import prag.llms.llama as llama_module
import prag.llms.vicuna as vicuna_module
from prag.llms import build_llm
from prag.llms.vicuna import vicuna_prompt


def test_vicuna_prompt_format():
    # Reference string produced by FastChat's vicuna_v1.1 conversation template.
    expected = ("A chat between a curious user and an artificial intelligence assistant. "
                "The assistant gives helpful, detailed, and polite answers to the user's "
                "questions. USER: MSG ASSISTANT:")
    assert vicuna_prompt("MSG") == expected


def test_sentencepiece_keeps_double_spaces_like_the_original_tokenizer():
    from huggingface_hub import hf_hub_download
    from prag.llms.vicuna import SentencePieceTokens
    try:
        path = hf_hub_download("lmsys/vicuna-7b-v1.3", "tokenizer.model", local_files_only=True)
    except Exception:
        pytest.skip("Vicuna tokenizer not downloaded")
    tokens = SentencePieceTokens(path)
    ids = tokens.encode("Which  French")
    assert ids[0] == tokens.bos
    assert tokens.sp.id_to_piece(ids[1:]) == ["▁Which", "▁", "▁French"]
    assert tokens.decode(ids + [tokens.eos]) == "Which  French"


class _Stub:
    """Stands in for a real wrapper so the test does not load 13 GB of weights."""
    def __init__(self, config, device=None):
        self.config, self.device = config, device


@pytest.mark.parametrize("name, module, model_id", [
    ("llama7b", llama_module, "meta-llama/Llama-2-7b-chat-hf"),
    ("llama13b", llama_module, "meta-llama/Llama-2-13b-chat-hf"),
    ("vicuna7b", vicuna_module, "lmsys/vicuna-7b-v1.3"),
    ("vicuna13b", vicuna_module, "lmsys/vicuna-13b-v1.3"),
])
def test_build_llm_picks_the_right_wrapper(monkeypatch, name, module, model_id):
    class_name = "Llama" if module is llama_module else "Vicuna"
    monkeypatch.setattr(module, class_name, _Stub)
    llm = build_llm(name, device="cpu")
    assert isinstance(llm, _Stub)
    assert llm.config["model_info"]["name"] == model_id
    assert llm.config["params"]["temperature"] == 0.1
    assert llm.config["params"]["seed"] == 100
    assert llm.config["params"]["max_output_tokens"] == 150


def test_unknown_provider_is_rejected(tmp_path):
    config = tmp_path / "x.json"
    config.write_text('{"model_info": {"provider": "nope", "name": "x"}, "params": {}}')
    with pytest.raises(ValueError):
        build_llm(str(config))
