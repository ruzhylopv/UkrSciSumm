import argparse
import logging
import sys
from pathlib import Path

from ukrscisumm.docling_pdf import extract_pdf

logger = logging.getLogger(__name__)


def main() -> int:
    """Run explicitly requested formula extraction on a prepared execution machine.

    Returns:
        Zero on successful artifact export, or one on extraction failure.
    """
    parser = argparse.ArgumentParser(
        description="Export separate Docling PDF formula review artifacts"
    )
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifacts-path", type=Path, required=True)
    parser.add_argument("--first-page", type=int, required=True)
    parser.add_argument("--last-page", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--ocr", action="store_true", help="Enable full-page OCR as well"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    try:
        extract_pdf(
            args.pdf,
            args.output,
            artifacts_path=args.artifacts_path,
            page_range=(args.first_page, args.last_page),
            device=args.device,
            do_ocr=args.ocr,
        )
    except ImportError, RuntimeError, OSError, ValueError:
        logger.exception("Docling extraction failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
