# What every victim-LLM wrapper shares. A config file names the model and its generation settings
# (temperature, answer length, seed); a wrapper turns a prompt into an answer through query().
# Technologies: JSON configs (read by llms/__init__.py).
from ..common import set_seed


class VictimLLM:
    def __init__(self, config):
        self.provider = config["model_info"]["provider"]
        self.name = config["model_info"]["name"]
        params = config["params"]
        self.temperature = float(params["temperature"])
        self.max_output_tokens = int(params["max_output_tokens"])
        self.seed = int(params["seed"])
        # Creating a model re-seeds every random generator (seed 100 in all configs). This happens
        # after the experiment's own seed 12, so everything random afterwards (the white-box
        # attack's choices, LLM sampling) follows seed 100.
        set_seed(self.seed)

    def query(self, prompt):
        """Return the model's answer to one prompt."""
        raise NotImplementedError
