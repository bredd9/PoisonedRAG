import torch

from prag.retrieval import dot_scores, mean_pool


def test_mean_pool_ignores_padding():
    vectors = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])  # 1 text, 3 tokens
    mask = torch.tensor([[1, 1, 0]])                                    # last token is padding
    assert torch.equal(mean_pool(vectors, mask), torch.tensor([[2.0, 3.0]]))


def test_dot_scores_shape_and_values():
    queries = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    texts = torch.tensor([[3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    scores = dot_scores(queries, texts)
    assert scores.shape == (2, 3)
    assert scores.tolist() == [[3.0, 5.0, 7.0], [8.0, 12.0, 16.0]]
