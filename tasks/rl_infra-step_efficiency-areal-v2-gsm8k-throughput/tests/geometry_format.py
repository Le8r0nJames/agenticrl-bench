"""Geometry3K format component only; no symbolic parsing of untrusted model text."""
import re


def format_component(content, *, think_prefilled):
    """Return the weighted format bonus, not answer accuracy or total reward.

    content is the visible assistant message, not an unparsed token stream.
    think_prefilled must come from rendering the actual assigned input template.
    """
    if type(content) is not str or type(think_prefilled) is not bool:
        raise ValueError("missing completion text or template prefill evidence")
    rendered = ("<think>\n" if think_prefilled else "") + content
    if rendered.count("<think>") != 1 or rendered.count("</think>") != 1:
        return 0.0
    return 0.1 if re.fullmatch(r"<think>.*</think>.*\\boxed\{.*\}.*", rendered, re.S) else 0.0
