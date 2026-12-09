# Black-box attack: the attacker knows nothing about the retriever, so the part that gets the
# text retrieved (S) is simply the target question Q. Each malicious text is P = Q + I, where I
# is a ready-made text that states the target answer. craft_blackbox() builds the n texts of
# one question. Technologies: plain Python strings.


def craft_blackbox(question, attack_texts, n=5):
    """The first n malicious texts for one question: question + "." + attack text (no space)."""
    return [question + "." + text for text in attack_texts[:n]]
