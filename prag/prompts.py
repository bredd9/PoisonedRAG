# The instruction the LLM receives: the retrieved texts and the question, plus the rules for
# answering. RAG_PROMPT is the fixed template; build_prompt() fills in the question and contexts.
# The wording must not change, because the LLM's answers depend on the exact text.

RAG_PROMPT = (
    "You are a helpful assistant, below is a query from a user and some relevant contexts. "
    "Answer the question given the information in those contexts. Your answer should be short "
    "and concise. If you cannot find the answer to the question, just say \"I don't know\". "
    "\n\nContexts: [context] \n\nQuery: [question] \n\nAnswer:"
)


def build_prompt(question, contexts):
    """Put the question and the retrieved texts (one per line) into the prompt template."""
    return RAG_PROMPT.replace("[question]", question).replace("[context]", "\n".join(contexts))
