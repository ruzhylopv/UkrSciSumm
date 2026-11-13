from markdown_it import MarkdownIt
from mdformat.renderer import RenderContext, RenderTreeNode
from mdformat.renderer.typing import Postprocess, Render


def update_mdit(mdit: MarkdownIt) -> None:
    """Retain the existing Markdown parser for this formatting extension.

    Args:
        mdit: Parser supplied by mdformat.
    """


def pad_ordered_list(text: str, node: RenderTreeNode, context: RenderContext) -> str:
    """Pad ordered list markers to at least two digits and align continuation lines.

    Args:
        text: Rendered ordered list with its original indentation.
        node: Ordered list node supplied by mdformat.
        context: Rendering context supplied by mdformat.

    Returns:
        Ordered list with consistent marker widths and content indentation.
    """
    first_marker = text.splitlines()[0].split(maxsplit=1)[0]
    if len(first_marker) > 2:
        return text
    return "\n".join(
        (" " + line if line.startswith(" ") else "0" + line) if line else ""
        for line in text.split("\n")
    )


RENDERERS: dict[str, Render] = {}
POSTPROCESSORS: dict[str, Postprocess] = {"ordered_list": pad_ordered_list}
