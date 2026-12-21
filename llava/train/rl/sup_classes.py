"""Token classes of a supervised critique target (--critic_sft), for logging its cross-entropy per class.

The mean cross-entropy per target token (train/ce_sup) is dominated by fixed wording, which is learned
in a few steps; the tokens that depend on the image are a minority. Classes:

  stop      first token of a "looks good" target      } the stop-or-critique decision
  critique  first token of a critique target          }
  issue     the rest of the issue clauses: WHICH requirement failed
  generic   the same, for the "the image does not satisfy: <question>" fallback clauses
  more      right after an issue clause: name another problem, or move on to the correction
  glue      "and", "Correction:", the text of the "looks good" target after its first token
  fix       the correction, which follows from the issue
  end       closing newline and stop token

Same split as eval/critic_ce_diag.py (its "decision" is stop + critique here).
"""
from typing import Dict, List, Optional

from llava.train.rl.oracle_critique import (COUNT_RE, NO_ISSUE_CRITIQUE, OBJECT_RE, SKILL_ORDER,
                                            atom_critique, is_no, prompt_nouns)

SUP_CLASSES = ("stop", "critique", "issue", "generic", "more", "glue", "fix", "end")
CLASS_ID = {c: i for i, c in enumerate(SUP_CLASSES)}
GENERIC = "the image does not satisfy: "


def critique_parts(vqa_list, skills, per_question, thr):
    """[(issue, fix)] of oracle_critique(), in its order (checked against its text by the caller)."""
    nouns = prompt_nouns(vqa_list)
    failed = [(q, a, s) for (q, a), s, p in zip(vqa_list, skills, per_question) if p < thr]
    missing = {OBJECT_RE.match(q).group(1) for q, a, _ in failed if OBJECT_RE.match(q) and not is_no(a)}
    failed = [f for f in failed if not (COUNT_RE.match(f[0]) and COUNT_RE.match(f[0]).group(1) in missing)]
    rank = {s: i for i, s in enumerate(SKILL_ORDER)}
    failed.sort(key=lambda f: rank.get(f[2], len(rank)))
    return [atom_critique(q, a, s, nouns) for q, a, s in failed]


def target_classes(tok, text: str, ids: List[int], vqa_list, skills, per_question, thr) -> Optional[List[int]]:
    """One class id per target id. ``ids``: the target as train_grpo.py::label_node builds it (the
    encoded text, then the stop token). None when the split cannot be made (the text is not what
    critique_parts rebuilds, the tokenizer has no offsets, ...): logging only, never an error."""
    try:
        stop = text == NO_ISSUE_CRITIQUE
        if stop:
            segs = [(text, "glue")]
        else:
            parts = critique_parts(vqa_list, skills, per_question, thr)
            segs = []
            for i, (issue, _) in enumerate(parts):
                segs.append((issue, "generic" if issue.startswith(GENERIC) else "issue"))
                segs.append((", and " if i + 1 < len(parts) else "\nCorrection: ", "glue"))
            for i, (_, fix) in enumerate(parts):
                if i:
                    segs.append((", and ", "fix"))
                segs.append((fix, "fix"))
            if "".join(s for s, _ in segs) != text:
                return None
        full = " " + text + ("" if stop else "\n")
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc.input_ids) != list(ids[:-1]):
            return None
        char_cls = [segs[0][1]]                       # the leading space
        for s, c in segs:
            char_cls += [c] * len(s)
        char_cls += ["end"] * (len(full) - len(char_cls))
        # A token belongs to the segment of its last character (" the" -> "the").
        cls = [char_cls[max(e - 1, 0)] for _, e in enc.offset_mapping]
        for i in range(1, len(cls)):
            if cls[i] == "glue" and cls[i - 1] in ("issue", "generic"):
                cls[i] = "more"
        cls[0] = "stop" if stop else "critique"
        return [CLASS_ID[c] for c in cls + ["end"]]
    except Exception:
        return None


def sup_class_metrics(m: Dict[str, float]) -> Dict[str, float]:
    """Replaces the supcls_sum_* / supcls_n_* sums of train_on_tree (already averaged over ranks, so
    their ratios are token-weighted means) by ce_<class>: cross-entropy per target token of the
    class, measured before the step's update. ce_first = stop and critique together."""
    m = dict(m)
    s = {c: m.pop(f"supcls_sum_{c}", 0.0) for c in SUP_CLASSES}
    n = {c: m.pop(f"supcls_n_{c}", 0.0) for c in SUP_CLASSES}
    n_all = m.pop("supcls_n_all", None)
    if n_all is None:
        return m
    for c in SUP_CLASSES:
        if n[c] > 0:
            m[f"ce_{'first_' + c if c in ('stop', 'critique') else c}"] = s[c] / n[c]
    if n["stop"] + n["critique"] > 0:
        m["ce_first"] = (s["stop"] + s["critique"]) / (n["stop"] + n["critique"])
    m["sup_cls_coverage"] = sum(n.values()) / n_all if n_all > 0 else 0.0   # target tokens with a class; want 1
    return m
