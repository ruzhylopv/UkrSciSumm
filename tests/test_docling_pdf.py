import importlib
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ukrscisumm.docling_pdf import extract_pdf


class Crop:
    """A tiny image fixture without PDF or OCR execution."""

    def save(self, path: Path) -> None:
        """Record a saved crop without an image-processing runtime."""
        path.write_bytes(b"mock image")


@pytest.fixture
def runtime() -> Iterator[SimpleNamespace]:
    """Replace optional Docling and accelerator imports at their public boundaries."""
    formula = SimpleNamespace(
        self_ref="#/texts/0",
        label="formula",
        orig="E = mc2",
        text="E = mc^{2}",
        prov=[
            SimpleNamespace(
                page_no=3,
                bbox=SimpleNamespace(
                    as_tuple=lambda: (10.0, 20.0, 30.0, 40.0),
                    coord_origin=SimpleNamespace(value="BOTTOMLEFT"),
                ),
            )
        ],
        get_image=MagicMock(return_value=Crop()),
    )
    document = MagicMock()
    document.iterate_items.return_value = [(formula, 0)]
    converter = MagicMock()
    converter.convert.return_value = SimpleNamespace(
        status=SimpleNamespace(value="success"), document=document
    )
    converter_module = SimpleNamespace(
        DocumentConverter=MagicMock(return_value=converter), PdfFormatOption=MagicMock()
    )
    options_module = SimpleNamespace(PdfPipelineOptions=MagicMock())
    accelerator_module = SimpleNamespace(AcceleratorOptions=MagicMock())
    doc_types = SimpleNamespace(
        DocItemLabel=SimpleNamespace(FORMULA="formula"),
        ImageRefMode=SimpleNamespace(PLACEHOLDER="placeholder"),
    )
    torch = MagicMock()
    torch.cuda.is_available.return_value = False
    modules = {
        "docling.document_converter": converter_module,
        "docling.datamodel.base_models": SimpleNamespace(
            InputFormat=SimpleNamespace(PDF="pdf")
        ),
        "docling.datamodel.pipeline_options": options_module,
        "docling.datamodel.accelerator_options": accelerator_module,
        "docling_core.types.doc": doc_types,
        "torch": torch,
    }
    original_import = importlib.import_module
    with (
        patch(
            "importlib.import_module",
            side_effect=lambda name: modules.get(name) or original_import(name),
        ),
        patch("importlib.metadata.version", return_value="test-docling"),
    ):
        yield SimpleNamespace(
            converter=converter,
            constructor=converter_module.DocumentConverter,
            options=options_module.PdfPipelineOptions,
            document=document,
            formula=formula,
            torch=torch,
        )


def inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create paths without requiring a valid PDF or model artifacts."""
    source = tmp_path / "section.pdf"
    source.write_bytes(b"mock PDF, never parsed")
    artifacts = tmp_path / "models"
    artifacts.mkdir()
    return source, artifacts, tmp_path / "docling-review"


def test_formula_ingestion_preserves_pdf_provenance_separately(
    tmp_path: Path, runtime: SimpleNamespace
) -> None:
    """Keep native Docling locators and unverified candidates without Poppler offsets."""
    source, artifacts, output = inputs(tmp_path)
    manifest_path = extract_pdf(
        source, output, artifacts_path=artifacts, page_range=(3, 4)
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["backend"] == "docling"
    assert manifest["backend_version"] == "test-docling"
    assert manifest["page_range"] == [3, 4]
    assert len(manifest["source_sha256"]) == 64
    formula = manifest["formulas"][0]
    assert formula["id"] == "#/texts/0"
    assert formula["latex"] == "E = mc^{2}"
    assert formula["recognition_status"] == "unverified"
    assert formula["regions"][0]["page"] == 3
    assert formula["regions"][0]["bbox"] == [10.0, 20.0, 30.0, 40.0]
    assert formula["regions"][0]["coord_origin"] == "BOTTOMLEFT"
    assert (output / formula["regions"][0]["image"]).is_file()
    assert "start" not in formula
    runtime.converter.convert.assert_called_once_with(source, page_range=(3, 4))
    options = runtime.options.call_args.kwargs
    assert options["do_formula_enrichment"] is True
    assert options["artifacts_path"] == artifacts
    assert options["generate_page_images"] is True
    assert options["do_ocr"] is False
    runtime.document.save_as_json.assert_called_once_with(
        output / "document.docling.json", image_mode="placeholder"
    )


@pytest.mark.parametrize("text", ["", "E = mc2"])
def test_empty_or_unchanged_formula_is_not_claimed_as_latex(
    tmp_path: Path, runtime: SimpleNamespace, text: str
) -> None:
    """Keep crops even when enrichment leaves no evidence of a new recognition result."""
    source, artifacts, output = inputs(tmp_path)
    runtime.formula.text = text
    manifest_path = extract_pdf(
        source, output, artifacts_path=artifacts, page_range=(1, 2)
    )
    formula = json.loads(manifest_path.read_text())["formulas"][0]
    assert formula["latex"] is None
    assert formula["recognition_status"] != "recognized"
    assert (output / formula["regions"][0]["image"]).is_file()


def test_required_cuda_fails_before_pdf_conversion(
    tmp_path: Path, runtime: SimpleNamespace
) -> None:
    """Reject a required accelerator instead of accepting an implicit CPU fallback."""
    source, artifacts, output = inputs(tmp_path)
    with pytest.raises(RuntimeError, match="CUDA"):
        extract_pdf(
            source, output, artifacts_path=artifacts, page_range=(1, 2), device="cuda"
        )
    runtime.constructor.assert_not_called()
    assert not output.exists()


def test_missing_crop_is_recorded_without_inventing_an_image(
    tmp_path: Path, runtime: SimpleNamespace
) -> None:
    """Retain PDF coordinates when the extractor cannot supply a formula crop."""
    source, artifacts, output = inputs(tmp_path)
    runtime.formula.get_image.return_value = None
    manifest = extract_pdf(source, output, artifacts_path=artifacts, page_range=(1, 2))
    region = json.loads(manifest.read_text())["formulas"][0]["regions"][0]
    assert region["image"] is None
    assert region["page"] == 3
    assert not list(output.glob("*.png"))


def test_failed_conversion_does_not_export_successful_artifacts(
    tmp_path: Path, runtime: SimpleNamespace
) -> None:
    """Propagate a failed extraction instead of reporting a completed ingestion."""
    source, artifacts, output = inputs(tmp_path)
    runtime.converter.convert.return_value.status.value = "failure"
    with pytest.raises(RuntimeError, match="conversion failed"):
        extract_pdf(source, output, artifacts_path=artifacts, page_range=(1, 2))
    assert not output.exists()


def test_existing_outputs_are_preserved(
    tmp_path: Path, runtime: SimpleNamespace
) -> None:
    """Require separate run outputs rather than overwriting an earlier pilot."""
    source, artifacts, output = inputs(tmp_path)
    output.mkdir()
    existing = output / "formulas.json"
    existing.write_text("original")
    with pytest.raises(FileExistsError):
        extract_pdf(source, output, artifacts_path=artifacts, page_range=(1, 2))
    assert existing.read_text() == "original"
    runtime.constructor.assert_not_called()


def test_missing_optional_runtime_has_actionable_error(tmp_path: Path) -> None:
    """Keep ordinary development independent of optional OCR dependencies."""
    source, artifacts, output = inputs(tmp_path)
    with patch("importlib.import_module", side_effect=ModuleNotFoundError("docling")):
        with pytest.raises(ImportError, match="--extra ingestion") as error:
            extract_pdf(source, output, artifacts_path=artifacts, page_range=(1, 2))
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert not output.exists()


@pytest.mark.parametrize("page_range", [(0, 1), (4, 3), (True, 2)])
def test_invalid_page_ranges_fail_before_loading_runtime(
    tmp_path: Path, page_range: tuple[int, int]
) -> None:
    """Validate explicit pilot page limits without triggering optional imports."""
    source, artifacts, output = inputs(tmp_path)
    with patch("importlib.import_module") as imports:
        with pytest.raises(ValueError, match="page_range"):
            extract_pdf(source, output, artifacts_path=artifacts, page_range=page_range)
    imports.assert_not_called()
