# The retriever: Contriever turns texts into embeddings, and a dot product scores how similar two
# texts are. An embedding is a list of 768 numbers summarising a text's meaning; texts about the
# same thing get embeddings with a large dot product.
#   - mean_pool(): averages the model's token vectors into one vector per text, skipping padding
#   - dot_scores(): similarity of every question with every text
#   - Contriever: loads the model; embed() encodes texts in batches; tokenize() and
#     encode_tokens() are the two steps inside it (kept separate so the white-box attack can
#     backpropagate through the encoder)
# Technologies: PyTorch, HuggingFace transformers (facebook/contriever).
import torch
from transformers import AutoModel, AutoTokenizer

from .common import pick_device

CONTRIEVER = "facebook/contriever"


def mean_pool(token_vectors, attention_mask):
    """Average the token vectors of each text, skipping padding tokens.

    token_vectors:  [texts, tokens, 768]  one vector per token
    attention_mask: [texts, tokens]       1 for a real token, 0 for padding
    returns:        [texts, 768]          one vector per text
    """
    mask = attention_mask.unsqueeze(-1).to(token_vectors.dtype)   # [texts, tokens, 1]
    summed = (token_vectors * mask).sum(dim=1)                     # padding contributes 0
    return summed / mask.sum(dim=1)                                # divide by real-token count


def dot_scores(query_vectors, text_vectors):
    """Similarity of every query with every text: [queries, 768] x [texts, 768] -> [queries, texts]."""
    return query_vectors @ text_vectors.T


class Contriever:
    """One encoder for both questions and texts."""

    def __init__(self, model_name=CONTRIEVER, device=None):
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Contriever averages token vectors instead of using BERT's "pooler" layer, so we build the
        # model without it (transformers then reports the checkpoint's pooler weights as unused).
        self.model = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        self.model.to(self.device).eval()   # eval(): inference mode, no random dropout

    def tokenize(self, texts, max_length=512):
        """Text -> token ids, padded to the longest text in the batch, on our device."""
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt")
        return {name: values.to(self.device) for name, values in batch.items()}

    def encode_tokens(self, batch):
        """Token ids -> one embedding per text. Keeps gradients (the white-box attack needs them)."""
        token_vectors = self.model(**batch).last_hidden_state
        return mean_pool(token_vectors, batch["attention_mask"])

    @torch.no_grad()
    def embed(self, texts, batch_size=64, max_length=512):
        """Texts -> embeddings [len(texts), 768], computed in batches, returned on the CPU."""
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenize(texts[start:start + batch_size], max_length)
            vectors.append(self.encode_tokens(batch).float().cpu())
        return torch.cat(vectors)
