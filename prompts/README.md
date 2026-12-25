# Prompts

Every model of a run reads the same prompt, because results can only be compared when the prompt is the same. **Do not edit a prompt that has been used.** Even one changed character gives it a new fingerprint and starts a new series. Add another file instead.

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

## sqlite-printf.txt

The whole of `src/printf.c` of SQLite, which formats text and numbers, followed by a task: write a full set of tests for it, at least 200 of them. That is far more than the 512 tokens a test generates. Most of the answer is new code, so an engine that drafts by copying from the prompt does not look faster than it is.

| | |
|---|---|
| Length | 7,250 words, 57,940 characters |
| Tokens, Qwen3 | 16,760 (tokenizer of `Qwen/Qwen3-8B`) |
| Tokens, Gemma 4 | 19,186 (tokenizer of `mlx-community/gemma-4-26b-a4b-it-4bit`) |
| SHA-256 | `0a2bc508c6b3e75a1c6245e6d82161ed5669b5abf808aec8fd5e8c40a51b279e` |

Tokenizers differ more with code than with prose. For Gemma 4 this prompt is a fifth longer than `three-men-in-a-boat.txt`, for Qwen3 only 6%. Keep that in mind when you compare the two kinds of text.

**Source:** <https://github.com/sqlite/sqlite/blob/version-3.55.0/src/printf.c>, version 3.55.0, downloaded on 2026-12-25 (SHA-256 `a6153c5dd4a28ba5d6f30a64f6ce76daab36f7db700b48778c31e19e51c35322`).

**Why it may be used:** it is in the public domain, as its first lines and SQLite's `LICENSE.md` say. No notice has to be kept.

**What was changed:** nothing in the file. The task after it was written for ModelKnots.

## the-spring-chart.txt

The background of a story: a country of rivers whose map is drawn anew every spring, its people, what happened and who knows of it. Then a task: write the story, at least 10,000 words of it. That is far more than the 512 tokens a test generates, and all of it has to be made up.

| | |
|---|---|
| Length | 12,874 words, 66,402 characters |
| Tokens, Qwen3 | 15,807 (tokenizer of `Qwen/Qwen3-8B`) |
| Tokens, Gemma 4 | 15,688 (tokenizer of `mlx-community/gemma-4-26b-a4b-it-4bit`) |
| SHA-256 | `170a7be5093aeb2346500fd581e167d2440890282f67fb34c83e6fa9f56a232c` |

**Source:** written for ModelKnots on 2026-12-25 by Claude, an AI model, and approved by the maintainer.

**Why it may be used:** it is part of ModelKnots and under the same [licence](../LICENSE).
