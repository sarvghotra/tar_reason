"""Generative VLM critique: the external judge writes the reflection itself.

Counterpart of oracle_critique.py for prompt sets without GenEval2-template
questions. The judge (``pixel_reward_server.py`` ``POST /critique``) sees the
image and its prompt, optionally with the benchmark questions the image failed,
and replies in the SFT critique format the refiner was trained to execute:

    <the problems, one sentence>\\nCorrection: <the edits, one sentence>

or the SFT no-issue text (``NO_ISSUE_CRITIQUE``). ``build_messages`` is used on
the server, ``parse_reply`` on the client
(eval/iterative_generation_adhoc_MDP_ext_critic.py); both are pure Python so
they import in the judge env and in the tar env.
"""

import re

from llava.train.rl.oracle_critique import NO_ISSUE_CRITIQUE

# Spliced when a reply cannot be parsed and there is nothing better to say
# (same text as the probe's generic condition, eval/analyze/critique_sensitivity.py).
GENERIC_CRITIQUE = ("the image does not fully match the prompt\n"
                    "Correction: regenerate the image so that it matches the prompt")

SYSTEM_PROMPT = """You are the critic of a text-to-image model. You are shown an image the model generated and the prompt it was generated from. Check whether the image shows everything the prompt asks for. The model then edits its image by following your correction, so the correction must be concrete edits it can carry out.

Rules:
- Only check what the prompt asks for: objects, counts, attributes (color, material, shape, texture), positions, actions, text to be rendered, and style. Do not fault details the prompt does not mention, and do not ask for improvements beyond the prompt.
- If the image matches the prompt, reply with exactly:
no issues, it matches the prompt.
Correction: looks good.
- Otherwise reply with exactly two lines and nothing else:
<the problems in one sentence; join several problems with ", and ">
Correction: <one edit per problem, imperative, joined with ", and ">
- Describe a problem as what the image shows instead of what the prompt asks ("the image shows two cats instead of three"), as what is missing ("there is no clock in the image"), or as what is not as asked ("the cup is not on the left of the pig").
- Each edit is one action on one object: add, remove, replace, move or change. Name the target the prompt asks for: the exact number, color, position, or the exact text in quotes. Never write a step that keeps something unchanged.

Examples:

Prompt: three red apples on a wooden table
Reply:
the image shows two apples instead of three, and the apples are green instead of red
Correction: add one red apple, and change the color of the apples to red

Prompt: a cup to the left of a pig
Reply:
the cup is on the right of the pig instead of on its left
Correction: move the cup to the left of the pig

Prompt: a storefront sign that reads "OPEN 24 HOURS"
Reply:
the sign reads "OPEN 24 HOUR" instead of "OPEN 24 HOURS"
Correction: change the text on the sign to "OPEN 24 HOURS\""""

FAILED_HEADER = ("A checker asked yes/no questions about this image, and the image "
                 "fails these:")
FAILED_FOOTER = ("Write the critique for exactly these failures (merge failures that "
                 "are the same problem), do not add other problems, and do not reply "
                 "that it looks good.")

LOOKS_GOOD_RE = re.compile(r"looks good", re.IGNORECASE)
CORRECTION_RE = re.compile(r"\bcorrection\s*:", re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def build_messages(image, prompt, failed=()):
    """Chat messages for one critique; ``failed`` = [(question, answer), ...]."""
    text = f"Prompt: {prompt}\n"
    if failed:
        text += FAILED_HEADER + "\n"
        text += "".join(f"- {q} (expected answer: {a})\n" for q, a in failed)
        text += FAILED_FOOTER + "\n"
    text += "Reply:"
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": image},
                                     {"type": "text", "text": text}]},
    ]


LIST_MARKER_RE = re.compile(r"(?:^|(?<=\s))(?:[-*\u2022]|\d+[.)])\s+")


def _one_line(text):
    """One sentence in the SFT style: list items (models sometimes number
    them) are joined with ", and ", anything else is just unwrapped."""
    if not LIST_MARKER_RE.search(text):
        return " ".join(text.split()).strip(" .")
    items = [" ".join(part.split()).strip(" .;,") for part in LIST_MARKER_RE.split(text)]
    return ", and ".join(item for item in items if item)


def parse_reply(text):
    """Reply -> (critique, status), status in {"ok", "pass", "malformed"}.

    "pass" returns the SFT no-issue text. "malformed" (no Correction, or an
    empty half) returns None so the caller picks its own fallback.
    """
    text = THINK_RE.sub("", text or "").strip()
    if not text:
        return None, "malformed"
    if LOOKS_GOOD_RE.search(text):
        return NO_ISSUE_CRITIQUE, "pass"
    m = CORRECTION_RE.search(text)
    if not m:
        return None, "malformed"
    issue = re.sub(r"^\s*(reply|self-reflect)\s*:", "", text[:m.start()],
                   flags=re.IGNORECASE)
    issue, correction = _one_line(issue), _one_line(text[m.end():])
    if not issue or not correction:
        return None, "malformed"
    return f"{issue}\nCorrection: {correction}", "ok"
