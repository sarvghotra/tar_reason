"""Sequence formats for AlphaGRPO-style self-reflective refinement on Tar.

Shared by the trainer (llava/train/rl/train_alphagrpo.py) and the iterative
eval scripts (eval/iterative_generation_adhoc.py ``--prompt_format``), so a
model is evaluated on exactly the token layout it was trained on.

Two formats (``--prompt_format``):

``alphagrpo`` -- the AlphaGRPO / BAGEL layout ported to Tar. The draft comes
from a plain text-to-image turn; the refinement is a *new* conversation in
which the draft is an input image (Tar's understanding layout: ``<S0>`` + the
image tokens + ``\\n`` + text, see llava/model/llava_arch.py), followed by
AlphaGRPO's reflection prompt (alpha_grpo/constants.py). BAGEL prepends
GEN_THINK_SYSTEM_PROMPT whenever it thinks before generating
(Bagel/inferencer.py::batch_generate_images), so it is the system prompt here::

    draft   : <|im_start|>system\\nYou are a helpful assistant.<|im_end|>
              <|im_start|>user\\n{prompt}<|im_end|>
              <|im_start|>assistant\\n<im_start><S0>{729 image tokens}
    refine  : <|im_start|>system\\n{GEN_THINK_SYSTEM_PROMPT}<|im_end|>
              <|im_start|>user\\n<S0>{draft image tokens}\\n{REFLECTION_PROMPT}<|im_end|>
              <|im_start|>assistant\\n{think text, sampled}
              \\n<im_start><S0>{729 image tokens, sampled}

Every refinement conditions on the prompt and the previous image only, i.e.
it is Markov by construction.

``sft`` -- this repo's SFT layout (eval/iterative_generation_adhoc.py,
llava/train/rl/rollout.py): one assistant turn, draft then
``<im_end>\\nSelf-reflect:`` then the critique then ``\\n<im_start><S0>`` and
the refined image. Use it to run the AlphaGRPO RL recipe from an SFT
checkpoint that already speaks this format.
"""

from typing import List, Sequence

PROMPT_FORMATS = ("alphagrpo", "sft")

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# Verbatim from AlphaGRPO: Bagel/inferencer.py and alpha_grpo/constants.py.
GEN_THINK_SYSTEM_PROMPT = (
    "You should first think about the planning process in the mind and then generate the image. \n"
    "The planning process is enclosed within <think> </think> tags, i.e. "
    "<think> planning process here </think> image here")
REFLECTION_PROMPT = (
    "The user requires to generate image of `{}`. You tried to generate an image based on the "
    "user's request, but you failed to create the correct image.\n"
    "Reflect on what went wrong and write down the editing instruction that will help you do "
    "better and refine the image to meet user's request based on your own reflection.")

ITERATIVE_PROMPT_PREFIX = "Generate an image iteratively by self-reflecting and correcting.\n"
SFT_REFLECT_SPLICE = "<im_end>\nSelf-reflect:"

THINK_START, THINK_END = "<think>", "</think>"
_IMAGE_PLACEHOLDER = "@@TAR_IMAGE@@"


def image_splice(scale: int = 0) -> str:
    """Text spliced between a critique / think text and the next image."""
    return f"\n<im_start><S{scale}>"


def _encode(tokenizer, text: str) -> List[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def draft_prefix_ids(tokenizer, prompt: str, fmt: str, scale: int = 0,
                     system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> List[int]:
    """Token ids up to (and including) ``<im_start><S{scale}>`` of the draft."""
    if fmt not in PROMPT_FORMATS:
        raise ValueError(f"unknown prompt format {fmt!r}")
    user = prompt if fmt == "alphagrpo" else ITERATIVE_PROMPT_PREFIX + prompt
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return _encode(tokenizer, text + f"<im_start><S{scale}>")


def alphagrpo_reflect_ids(tokenizer, prompt: str, image_token_ids: Sequence[int],
                          scale: int = 0) -> List[int]:
    """Prefix of an ``alphagrpo`` refinement: everything before the think text.

    ``image_token_ids`` are the previous image's LM-vocab ids (``<I{code}>``).
    The chat template is rendered once with a placeholder and the image ids
    are inserted between the two encoded halves: ``<S0>`` and the image tokens
    are added (special) tokens, so tokenising the halves apart gives the same
    ids as tokenising the whole string.
    """
    messages = [
        {"role": "system", "content": GEN_THINK_SYSTEM_PROMPT},
        {"role": "user", "content": f"<S{scale}>{_IMAGE_PLACEHOLDER}\n"
                                    + REFLECTION_PROMPT.format(prompt)},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    head, tail = text.split(_IMAGE_PLACEHOLDER)
    return _encode(tokenizer, head) + list(image_token_ids) + _encode(tokenizer, tail)


def sft_reflect_ids(draft_prefix: Sequence[int], image_token_ids: Sequence[int],
                    tokenizer) -> List[int]:
    """Prefix of an ``sft`` refinement: draft context + ``<im_end>\\nSelf-reflect:``."""
    return list(draft_prefix) + list(image_token_ids) + _encode(tokenizer, SFT_REFLECT_SPLICE)


def think_format_ok(text: str) -> bool:
    """AlphaGRPO's think_tag_format reward (alpha_grpo/rewards/rewards.py)."""
    return text.startswith(THINK_START) and text.endswith(THINK_END)
