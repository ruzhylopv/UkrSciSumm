import importlib
import importlib.metadata
import json
import logging
import re
from hashlib import file_digest
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _formula_record(
    item: Any, document: Any, output: Path, index: int
) -> dict[str, object]:
    regions = []
    for region_index, provenance in enumerate(item.prov):
        image = item.get_image(document, prov_index=region_index)
        filename = f"formula_{index:04d}_{region_index + 1:02d}.png"
        if image is not None:
            image.save(output / filename)
        else:
            logger.warning(
                "Formula %s has no crop on page %d", item.self_ref, provenance.page_no
            )
        regions.append(
            {
                "page": provenance.page_no,
                "bbox": provenance.bbox.as_tuple(),
                "coord_origin": provenance.bbox.coord_origin.value,
                "image": filename if image is not None else None,
            }
        )
    text = item.text.strip()
    return {
        "id": item.self_ref,
        "latex": item.text if text and item.text != item.orig else None,
        "recognition_status": "unverified" if text else "unrecognized",
        "regions": regions,
    }


def extract_pdf(
    source: str | Path,
    output: str | Path,
    *,
    artifacts_path: str | Path,
    page_range: tuple[int, int],
    device: str = "auto",
    do_ocr: bool = False,
) -> Path:
    """Extract PDF formula candidates into separate Docling review artifacts.

    Run only explicitly on a prepared execution machine. Save native Docling JSON
    and crops with PDF-space coordinates; do not reuse Poppler character offsets or
    forward unverified mathematics to summarization. Empty and unchanged enrichment
    results never count as confirmed LaTeX recognition.

    Args:
        source: Existing local PDF file.
        output: New directory for native JSON, formula crops and the review manifest.
        artifacts_path: Existing directory of prepopulated Docling model artifacts.
        page_range: Inclusive one-based PDF page range for this extraction.
        device: auto, cpu, cuda, or an explicit cuda:N device.
        do_ocr: Whether to enable the separate full-page OCR stage.

    Returns:
        Review manifest path retaining source hash and extraction settings.
    """
    source, output, artifacts_path = Path(source), Path(output), Path(artifacts_path)
    if not source.is_file():
        raise FileNotFoundError(f"PDF not found: {source}")
    if not artifacts_path.is_dir():
        raise ValueError(
            "artifacts_path must contain prepopulated Docling model artifacts"
        )
    if (
        len(page_range) != 2
        or any(type(page) is not int for page in page_range)
        or not 1 <= page_range[0] <= page_range[1]
    ):
        raise ValueError("page_range must be an inclusive positive (first, last) pair")
    if not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if output.exists():
        raise FileExistsError(f"Use a new extraction output directory: {output}")
    try:
        converter_module = importlib.import_module("docling.document_converter")
        base_models = importlib.import_module("docling.datamodel.base_models")
        pipeline_options = importlib.import_module("docling.datamodel.pipeline_options")
        accelerator_options = importlib.import_module(
            "docling.datamodel.accelerator_options"
        )
        doc_types = importlib.import_module("docling_core.types.doc")
        if device.startswith("cuda"):
            torch = importlib.import_module("torch")
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was required for Docling but is unavailable")
            if ":" in device and int(device.split(":")[1]) >= torch.cuda.device_count():
                raise RuntimeError(f"Required CUDA device is unavailable: {device}")
    except ModuleNotFoundError as error:
        raise ImportError(
            "Install the optional PDF runtime with uv sync --locked --extra ingestion"
        ) from error
    options = pipeline_options.PdfPipelineOptions(
        artifacts_path=artifacts_path,
        do_formula_enrichment=True,
        do_code_enrichment=False,
        do_ocr=do_ocr,
        generate_page_images=True,
        enable_remote_services=False,
        accelerator_options=accelerator_options.AcceleratorOptions(device=device),
    )
    converter = converter_module.DocumentConverter(
        allowed_formats=[base_models.InputFormat.PDF],
        format_options={
            base_models.InputFormat.PDF: converter_module.PdfFormatOption(
                pipeline_options=options
            )
        },
    )
    logger.info(
        "Extracting Docling review artifacts: pages=%s device=%s", page_range, device
    )
    result = converter.convert(source, page_range=page_range)
    status = result.status.value
    if status not in ("success", "partial_success"):
        raise RuntimeError(f"Docling PDF conversion failed: {status}")
    output.mkdir(parents=True)
    document = result.document
    document.save_as_json(
        output / "document.docling.json", image_mode=doc_types.ImageRefMode.PLACEHOLDER
    )
    formulas = [
        item
        for item, _ in document.iterate_items()
        if item.label == doc_types.DocItemLabel.FORMULA
    ]
    records = [
        _formula_record(item, document, output, index)
        for index, item in enumerate(formulas, 1)
    ]
    with source.open("rb") as stream:
        source_hash = file_digest(stream, "sha256").hexdigest()
    manifest = {
        "backend": "docling",
        "backend_version": importlib.metadata.version("docling"),
        "source_pdf": str(source.resolve()),
        "source_sha256": source_hash,
        "page_range": page_range,
        "conversion_status": status,
        "artifacts_path": str(artifacts_path.resolve()),
        "requested_device": device,
        "do_formula_enrichment": True,
        "do_ocr": do_ocr,
        "document": "document.docling.json",
        "formulas": records,
    }
    manifest_path = output / "formulas.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Saved %d unverified formula records to %s", len(records), manifest_path
    )
    return manifest_path
