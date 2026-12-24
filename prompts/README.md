# Prompts

Every model reads the same prompt, because results can only be compared when the prompt is the same. **Do not edit a prompt that has been used.** Even one changed character gives it a new fingerprint and starts a new series. Add another file instead.

## three-men-in-a-boat.txt

The first four chapters of *Three Men in a Boat* by Jerome K. Jerome, followed by a task: retell them in at least 2,000 words. That is far more than the 512 tokens a test generates, so no model reaches the natural end of its answer.

| | |
|---|---|
| Length | 12,503 words, 66,624 characters |
| Tokens, Qwen3 | 15,748 (tokenizer of `Qwen/Qwen3-8B`) |
| Tokens, Gemma 4 | 16,038 (tokenizer of `mlx-community/gemma-4-26b-a4b-it-4bit`) |
| SHA-256 | `816cce51175c172ba481fdfbaa2ff38409ef16ce73a96751d6c0d4ae4f156882` |

The token counts leave out the few tokens that each model's chat template adds. ModelKnots stores the count the engine reports with every sample.

**Source:** <https://www.gutenberg.org/ebooks/308>, the plain text file, downloaded on 2026-12-24 (SHA-256 `96f8a59418b81354aeccad6065c160fe796867cd7ebcdc0fe95183ae23fcb63c`).

**Why it may be used:** the book was published in 1889 and its author died in 1927. It is in the public domain in the United States, and in countries that protect a work for up to 70 years after its author's death. The source allows such a text to be used freely once its own name and licence text are removed, which was done.

**What was changed:** only chapters I to IV were kept. Notes about pictures and the marks for italics were removed, and the lines of each paragraph were joined. Every other character is as in the source, including its few misprints. The task was written for ModelKnots.
