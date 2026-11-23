import hashlib
import json
from typing import Any

import polars as pl
import requests

from ukrscisumm.export import attach_licenses
from ukrscisumm.fetch import PoliteSession
from ukrscisumm.licenses import (
    LicenseRules,
    RightsStatement,
    fetch_license,
    items_behind_pairs,
    license_flags,
    license_from_uri,
    load_license_rules,
    read_item_license,
    resolve_license,
)
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, save_json


def bronze_item(layers: Layers, item: str, metadata: dict[str, list[str]] | None = None) -> None:
    values = {key: [{"value": value} for value in texts] for key, texts in (metadata or {}).items()}
    save_json(
        layers.bronze / item / "item.json",
        {
            "uuid": f"u-{item}",
            "lastModified": "2024-01-01T00:00:00Z",
            "metadata": values,
            "_links": {"bundles": {"href": f"https://r.example/api/core/items/u-{item}/bundles"}},
        },
    )
    save_json(
        layers.bronze / item / "receipt.json",
        {"api_base": "https://r.example/api", "item_uuid": f"u-{item}"},
    )


def license_files(
    layers: Layers,
    item: str,
    *,
    cc_url: str | None = None,
    deposit: str | None = None,
    stream_metadata: dict[str, Any] | None = None,
    last_modified: str = "2024-01-01T00:00:00Z",
) -> None:
    folder = layers.licenses / item
    bundles: list[dict[str, Any]] = [
        {
            "name": "ORIGINAL",
            "uuid": "b1",
            "bitstreams": [{"name": "thesis.pdf", "uuid": "s1", "metadata": stream_metadata}],
        }
    ]
    if cc_url:
        (folder / "files" / "CC-LICENSE").mkdir(parents=True)
        (folder / "files" / "CC-LICENSE" / "license_url").write_text(cc_url)
        bundles.append({"name": "CC-LICENSE", "uuid": "b2", "bitstreams": []})
    if deposit:
        (folder / "files" / "LICENSE").mkdir(parents=True)
        (folder / "files" / "LICENSE" / "license.txt").write_text(deposit)
        bundles.append({"name": "LICENSE", "uuid": "b3", "bitstreams": []})
    save_json(folder / "bundles.json", bundles)
    save_json(
        folder / "receipt.json",
        {
            "api_base": "https://r.example/api",
            "item_uuid": f"u-{item}",
            "last_modified": last_modified,
            "fetched_at": "2026-11-23T00:00:00+00:00",
            "files": [],
        },
    )


def held(layers: Layers, item: str, rules: LicenseRules | None = None) -> dict[str, Any]:
    return read_item_license(layers, item, "thesis.pdf", rules or LicenseRules())


def test_creative_commons_urls_become_spdx_identifiers() -> None:
    assert (
        license_from_uri("https://creativecommons.org/licenses/by-nc-nd/4.0/") == "CC-BY-NC-ND-4.0"
    )
    assert license_from_uri("http://creativecommons.org/licenses/by/3.0/legalcode") == "CC-BY-3.0"
    assert license_from_uri("https://creativecommons.org/publicdomain/zero/1.0/") == "CC0-1.0"
    assert license_from_uri("https://example.org/terms") is None


def test_flags_follow_the_license_terms() -> None:
    assert license_flags("CC-BY-NC-ND-4.0") == {
        "allows_redistribution": True,
        "allows_derivatives": False,
        "allows_commercial": False,
        "requires_attribution": True,
        "requires_share_alike": False,
    }
    assert license_flags("CC-BY-SA-4.0")["requires_share_alike"]
    assert not any(license_flags("all-rights-reserved").values())
    assert not any(license_flags("unknown").values())


def test_a_bitstream_license_beats_a_cc_bundle_which_beats_dc_rights_uri(layers: Layers) -> None:
    bronze_item(
        layers, "a-1", {"dc.rights.uri": ["https://creativecommons.org/licenses/by-nc/4.0/"]}
    )
    license_files(
        layers,
        "a-1",
        cc_url="https://creativecommons.org/licenses/by-sa/4.0/",
        stream_metadata={
            "dc.rights.uri": [{"value": "https://creativecommons.org/licenses/by/4.0/"}]
        },
    )
    statements = held(layers, "a-1")["statements"]
    assert statements == {
        "bitstream_metadata": "CC-BY-4.0",
        "cc_bundle": "CC-BY-SA-4.0",
        "item_metadata": "CC-BY-NC-4.0",
    }
    record = resolve_license([held(layers, "a-1")], LicenseRules())
    assert record["license_id"] == "CC-BY-NC-4.0" and record["license_conflict"]
    assert record["license_source"] == "item_metadata"


def test_without_a_conflict_the_most_specific_source_wins(layers: Layers) -> None:
    bronze_item(layers, "a-1", {"dc.rights.uri": ["https://creativecommons.org/licenses/by/4.0/"]})
    license_files(layers, "a-1", cc_url="https://creativecommons.org/licenses/by/4.0/legalcode")
    record = resolve_license([held(layers, "a-1")], LicenseRules())
    assert (record["license_id"], record["license_source"]) == ("CC-BY-4.0", "cc_bundle")
    assert not record["license_conflict"] and record["license_uri"].startswith(
        "creativecommons.org"
    )


def test_a_rights_statement_forbidding_copying_is_all_rights_reserved(layers: Layers) -> None:
    text = (
        "Дисертація захищена авторським правом. Переглянути її можливо з цього джерела з "
        "будь-якою метою, але копіювання та розповсюдження в будь-якому форматі забороняється "
        "без письмового дозволу."
    )
    bronze_item(layers, "ela-1", {"dc.rights": [text]})
    license_files(layers, "ela-1")
    record = resolve_license([held(layers, "ela-1", load_license_rules())], load_license_rules())
    assert (record["license_id"], record["license_source"]) == (
        "all-rights-reserved",
        "rights_statement",
    )
    assert record["rights_statement"] == text and not record["allows_redistribution"]


def test_knu_statement_and_uri_give_cc_by_nc_nd(layers: Layers) -> None:
    bronze_item(
        layers,
        "knu-1",
        {
            "dc.rights": [
                "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International"
            ],
            "dc.rights.uri": ["https://creativecommons.org/licenses/by-nc-nd/4.0/"],
        },
    )
    license_files(layers, "knu-1")
    record = resolve_license([held(layers, "knu-1", load_license_rules())], load_license_rules())
    assert record["license_id"] == "CC-BY-NC-ND-4.0" and not record["license_conflict"]


def test_empty_bundles_are_unknown_and_a_deposit_agreement_grants_nothing(layers: Layers) -> None:
    bronze_item(layers, "a-1")
    license_files(layers, "a-1")
    unknown = resolve_license([held(layers, "a-1")], LicenseRules())
    assert (unknown["license_id"], unknown["license_source"]) == ("unknown", "none")
    assert not any(unknown[flag] for flag in ("allows_redistribution", "allows_derivatives"))
    bronze_item(layers, "a-2")
    license_files(layers, "a-2", deposit="The author grants the repository the right to store.")
    deposit = resolve_license([held(layers, "a-2")], LicenseRules())
    digest = hashlib.sha256(b"The author grants the repository the right to store.").hexdigest()
    assert deposit["license_id"] == "all-rights-reserved"
    assert (deposit["license_source"], deposit["deposit_license_sha256"]) == (
        "deposit_license",
        digest,
    )


def test_two_items_holding_one_pdf_with_different_licenses_keep_the_more_restrictive(
    layers: Layers,
) -> None:
    for item, uri in (("a-1", "by/4.0"), ("a-2", "by-nc-nd/4.0")):
        bronze_item(
            layers, item, {"dc.rights.uri": [f"https://creativecommons.org/licenses/{uri}/"]}
        )
        license_files(layers, item)
    record = resolve_license([held(layers, "a-1"), held(layers, "a-2")], LicenseRules())
    assert record["license_id"] == "CC-BY-NC-ND-4.0" and record["license_conflict"]


def test_an_item_changed_after_its_bronze_fetch_is_flagged(layers: Layers) -> None:
    bronze_item(layers, "a-1")
    license_files(layers, "a-1", last_modified="2025-06-01T00:00:00Z")
    assert resolve_license([held(layers, "a-1")], LicenseRules())["item_changed"]


def test_a_reviewed_pattern_beats_nothing_and_a_reviewed_deposit_is_used(layers: Layers) -> None:
    bronze_item(layers, "a-1", {"dc.rights": ["Відкритий доступ за ліцензією університету"]})
    license_files(layers, "a-1", deposit="Open deposit")
    sha256 = hashlib.sha256(b"Open deposit").hexdigest()
    rules = LicenseRules(
        rights_statement=[
            RightsStatement(pattern="ліцензією університету", license_id="CC-BY-4.0", note="x")
        ]
    )
    assert (
        resolve_license([held(layers, "a-1", rules)], rules)["license_source"] == "rights_statement"
    )
    bronze_item(layers, "a-2")
    license_files(layers, "a-2", deposit="Open deposit")
    deposit_rules = LicenseRules.model_validate(
        {"deposit_license": [{"sha256": sha256, "license_id": "CC-BY-4.0", "note": "reviewed"}]}
    )
    record = resolve_license([held(layers, "a-2")], deposit_rules)
    assert (record["license_id"], record["license_source"]) == ("CC-BY-4.0", "deposit_license")


def test_only_items_behind_aligned_pairs_are_selected_including_also_in(layers: Layers) -> None:
    pairs = pl.DataFrame(
        {
            "dissertation_items": [["a-1", "a-2"], ["b-1"]],
            "autoreferat_items": [["a-3"], ["b-1"]],
        }
    )
    (layers.platinum / "alignments").mkdir(parents=True)
    pairs.write_parquet(layers.platinum / "alignments" / "pairs.parquet")
    assert items_behind_pairs(layers)["item"].to_list() == ["a-1", "a-2", "a-3", "b-1"]


def fake_response(payload: Any = None, content: bytes = b"") -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(payload).encode() if payload is not None else content
    response._content_consumed = True
    return response


class FakeSession(PoliteSession):
    def __init__(self, routes: dict[str, requests.Response]) -> None:
        super().__init__(load_settings().fetch)
        self.routes, self.urls = routes, []

    def request(self, method: Any, url: Any, *args: Any, **kwargs: Any) -> requests.Response:
        self.urls.append(url)
        return self.routes[url]


def test_fetch_license_downloads_only_license_bundles_and_writes_the_receipt_last(
    layers: Layers,
) -> None:
    bronze_item(layers, "a-1")
    api = "https://r.example/api"
    stream = {"name": "thesis.pdf", "uuid": "s1", "sizeBytes": 10, "checkSum": {}, "metadata": {}}
    license_stream = {
        "name": "license_url",
        "uuid": "s2",
        "_links": {"content": {"href": f"{api}/content/s2"}},
        "metadata": {},
    }
    routes = {
        f"{api}/core/items/u-a-1": fake_response({"lastModified": "2024-01-01T00:00:00Z"}),
        f"{api}/core/items/u-a-1/bundles": fake_response(
            {
                "_embedded": {
                    "bundles": [
                        {
                            "name": "ORIGINAL",
                            "uuid": "b1",
                            "_links": {"bitstreams": {"href": f"{api}/b/1"}},
                        },
                        {
                            "name": "CC-LICENSE",
                            "uuid": "b2",
                            "_links": {"bitstreams": {"href": f"{api}/b/2"}},
                        },
                    ]
                },
                "_links": {},
            }
        ),
        f"{api}/b/1": fake_response({"_embedded": {"bitstreams": [stream]}, "_links": {}}),
        f"{api}/b/2": fake_response({"_embedded": {"bitstreams": [license_stream]}, "_links": {}}),
        f"{api}/content/s2": fake_response(content=b"https://creativecommons.org/licenses/by/4.0/"),
    }
    session = FakeSession(routes)
    receipt = fetch_license(session, layers, "a-1")
    folder = layers.licenses / "a-1"
    assert [file.name for file in receipt.files] == ["CC-LICENSE/license_url"]
    assert (folder / "files" / "CC-LICENSE" / "license_url").exists()
    assert not (folder / "files" / "ORIGINAL").exists()
    assert [bundle["name"] for bundle in load_json(folder / "bundles.json")] == [
        "ORIGINAL",
        "CC-LICENSE",
    ]
    assert not any("content/s1" in url for url in session.urls)
    assert held(layers, "a-1")["statements"] == {"cc_bundle": "CC-BY-4.0"}


def test_a_pair_of_cc_by_and_cc_by_nc_nd_allows_no_derivatives_and_no_commercial_use() -> None:
    examples = pl.DataFrame({"example_id": ["e-1"], "pair_id": ["p-1"]})
    pairs = pl.DataFrame({"pair_id": ["p-1"], "dissertation": ["d-1"], "autoreferat": ["a-1"]})
    ids = ("CC-BY-4.0", "CC-BY-NC-ND-4.0")
    licenses = pl.DataFrame(
        [
            {"doc_id": doc, "license_id": license_id, **license_flags(license_id)}
            for doc, license_id in zip(("d-1", "a-1"), ids, strict=True)
        ]
    )
    row = attach_licenses(examples, pairs, licenses).row(0, named=True)
    assert (row["dissertation_license_id"], row["autoreferat_license_id"]) == ids
    assert row["allows_redistribution"] and row["requires_attribution"]
    assert not row["allows_derivatives"] and not row["allows_commercial"]
