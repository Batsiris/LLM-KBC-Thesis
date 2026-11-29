"""Source-only synthetic fixtures; no gold labels, retrieval or live requests."""

import json
from pathlib import Path
import pytest

from llm_kbc import evidence_corpus as corpus
from llm_kbc import wikipedia_collect as acquisition
from llm_kbc import wikipedia_preprocess as prep


def document(text, title="Synthetic article", revision="10"):
    return corpus.validate_document({"title": title, "text": text, "source": "encyclopedia",
        "source_url": f"https://en.wikipedia.org/w/index.php?oldid={revision}", "revision_id": revision,
        "retrieved_at": "2026-11-16T10:00:00Z", "language": "en"})


def passages(text, **kwargs):
    return prep.make_passages(document(text), {"revision_timestamp": "2026-06-30T12:00:00Z"}, **kwargs)


def text_of(rows):
    return "\n".join(row["text"] for row in rows)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Preprocessing must never access a network")
    monkeypatch.setattr(acquisition, "urlopen", forbidden)


def snapshot(tmp_path, monkeypatch, texts=None):
    texts = ["Synthetic article with [[visible|display]] text."] if texts is None else texts
    titles = [f"Synthetic article {i}" for i in range(len(texts))]
    input_path = tmp_path / "article_list.jsonl"
    input_path.write_bytes(b"".join(corpus._json_bytes({"title": title}) for title in titles))
    by_title = dict(zip(titles, texts))

    def fetch(endpoint, params, user_agent, delay):
        title = params["titles"]
        i = titles.index(title) + 1
        payload = {"query": {"rightsinfo": {"text": "Synthetic license", "url": "https://example.org/license"},
            "pages": [{"title": title, "pageid": i, "ns": 0, "pagelanguage": "en",
                "revisions": [{"revid": 10 + i, "timestamp": "2026-06-30T12:00:00Z",
                    "slots": {"main": {"contentmodel": "wikitext", "contentformat": "text/x-wiki", "content": by_title[title]}}}]}]}}
        body = corpus._json_bytes(payload)
        return {"schema_version": acquisition.POLICY_VERSION, "request": {"endpoint": endpoint, "params": params},
                "response_body": body.decode("utf-8"), "response_sha256": corpus._sha256(body),
                "retrieved_at": "2026-11-16T10:00:00Z", "user_agent": user_agent, "headers": {}}

    monkeypatch.setattr(acquisition, "_fetch", fetch)
    path, cache = tmp_path / "corpus.jsonl", tmp_path / "cache"
    result = acquisition.collect_wikipedia(input_path=input_path, output_path=path, cache_dir=cache,
        allow_network=True, user_agent="SyntheticBot/1.0 (https://example.org)", cutoff="2026-07-01T00:00:00Z")
    assert result["status"] == "complete"
    return path, cache


def test_links_nested_display_trails_and_unicode():
    rows, diagnostics = passages("[[Target|display [[Inner|label]]]] and [[land border]]s. caf\u00e9 \u6771\u4eac &amp; e\u0301.")
    assert text_of(rows) == "display label and land borders. caf\u00e9 \u6771\u4eac & e\u0301."
    assert diagnostics["unprocessed_events"] == 0


def test_infobox_preserves_values_without_alias_or_numeric_normalization():
    text = "{{Infobox venue|name=[[Synthetic venue|Venue]]|capacity=12,345|area=1.2300|listed={{hlist|[[Exchange A]]|[[Exchange B]]}}}}"
    rows, _ = passages(text)
    cleaned = text_of(rows)
    for fragment in ("capacity: 12,345", "area: 1.2300", "name: Venue", "listed: Exchange A; Exchange B"):
        assert fragment in cleaned


def test_quantity_uses_explicit_source_number_unit_only():
    rows, diagnostics = passages("Area {{convert|28748|sqkm|abbr=on}}; range {{convert|10|to|20|km}}.")
    assert "28748 sqkm" in text_of(rows)
    assert "[UNPROCESSED template]" in text_of(rows)
    assert diagnostics["unprocessed_events"] == 1
    assert any("{{convert|10|to|20|km}}" == event["raw_wikitext"] for event in diagnostics["events"])


def test_unknown_nested_templates_are_not_guessed():
    text = "{{Infobox award|recipient={{Unknown|[[Person A]]|1999}}}}"
    rows, diagnostics = passages(text)
    assert "recipient: [UNPROCESSED template]" in text_of(rows)
    event = next(e for e in diagnostics["events"] if e["action"] == "unprocessed")
    assert event["raw_wikitext"] == "{{Unknown|[[Person A]]|1999}}"
    assert "Person A" not in text_of(rows)  # Raw arguments do not establish display semantics.
    assert event["source_block"]["start"] == 0 and event["source_block"]["end"] == len(text)


def test_references_comments_and_maintenance_are_auditable():
    source = "{{Short description|Synthetic}}Alpha<ref>{{cite web|title=Source 123}}</ref>beta<!-- hidden 456 -->."
    rows, diagnostics = passages(source)
    assert text_of(rows) == "Alpha beta ."
    assert {e["kind"] for e in diagnostics["events"]} == {"citation_or_maintenance_template", "reference", "comment"}
    assert any("123" in e["raw_wikitext"] for e in diagnostics["events"])


def test_tables_preserve_headers_numeric_values_and_recipients():
    source = '{| class="wikitable"\n|+ Synthetic awards\n! Year !! Recipient !! Amount\n|-\n| 2001 || [[Person|Person A]] || 1,234.50\n|-\n| 2002 || Person B || 44.80\n|}'
    rows, diagnostics = passages(source)
    text = text_of(rows)
    assert "Table caption: Synthetic awards" in text
    assert "Year: 2001; Recipient: Person A; Amount: 1,234.50" in text
    assert "Year: 2002; Recipient: Person B; Amount: 44.80" in text
    assert not diagnostics["unprocessed_events"]


@pytest.mark.parametrize("source", [
    '{|\n! A !! B\n|-\n| colspan="2" | 123\n|}',
    '{|\n! A !! B\n|-\n| 123\n|}',
    '{|\n| A || {|\n| 123\n|}\n|}',
])
def test_ambiguous_tables_keep_raw_diagnostics(source):
    rows, diagnostics = passages(source)
    assert "[UNPROCESSED table]" in text_of(rows)
    assert any(event["kind"] == "table" and "123" in event["raw_wikitext"] for event in diagnostics["events"])


def test_section_hierarchy_and_no_cross_section_windows():
    source = "Lead.\n== Geography ==\nOuter text.\n=== Borders ===\nBorder text.\n== Economy ==\nListing text."
    rows, diagnostics = passages(source, chunk_words=200, overlap_words=0)
    assert [r["section_path"] for r in rows] == [[], ["Geography"], ["Geography", "Borders"], ["Economy"]]
    assert [r["heading_level"] for r in rows] == [0, 2, 3, 2]
    assert [r["text"] for r in rows] == ["Lead.", "Outer text.", "Border text.", "Listing text."]
    assert diagnostics["sections"][2]["heading_span"]["start_line"] == 4


def test_fixed_overlap_order_ids_and_coarse_source_spans():
    source = "zero one two three four five six seven eight nine"
    rows, _ = passages(source, chunk_words=4, overlap_words=1)
    assert [r["text"] for r in rows] == ["zero one two three", "three four five six", "six seven eight nine"]
    assert [(r["word_start"], r["word_end"]) for r in rows] == [(0, 4), (3, 7), (6, 10)]
    assert rows == passages(source, chunk_words=4, overlap_words=1)[0]
    assert len({r["passage_id"] for r in rows}) == 3
    assert rows[0]["source_spans"] == rows[-1]["source_spans"]  # Same enclosing Text node, not exact substring offsets.
    for row in rows:
        assert row["source_spans"][0]["end"] == len(source)
        assert row["content_sha256"] == corpus._sha256(row["text"].encode("utf-8"))
        assert row["doc_id"] == document(source).doc_id
        assert row["revision_id"] == "10" and "oldid=10" in row["source_url"]


@pytest.mark.parametrize("source", ["Prose {{broken|123", "Prose [[broken link", "Prose <ref>unclosed citation 123"])
def test_malformed_wikitext_is_flagged_and_retained(source):
    rows, diagnostics = passages(source)
    assert "Prose" in text_of(rows)
    assert any(e["action"] == "retained_verbatim" for e in diagnostics["events"])
    assert any(e["raw_wikitext"] in source for e in diagnostics["events"])


def test_deleted_values_are_not_silently_promoted_to_positive_claims():
    rows, _ = passages("Capacity <del>500</del> <ins>600</ins> m<sup>2</sup>.")
    assert "[deleted: 500]" in text_of(rows) and "[inserted: 600]" in text_of(rows)
    assert "m^{2}" in text_of(rows)


@pytest.mark.parametrize("chunk,overlap", [(0, 0), (3, 3), (3, -1), (True, 0)])
def test_bad_chunk_config(chunk, overlap):
    with pytest.raises(prep.PreprocessingError):
        passages("Text", chunk_words=chunk, overlap_words=overlap)


def test_snapshot_and_byte_identical_replay(tmp_path, monkeypatch):
    path, cache = snapshot(tmp_path, monkeypatch, ["Lead [[text]].\n== Data ==\n{{Infobox venue|capacity=12,345}}"])
    original_files = [path, tmp_path / "corpus.jsonl.manifest.json", tmp_path / "corpus.jsonl.collection.json", *cache.iterdir()]
    before = {p: p.read_bytes() for p in original_files}
    first, second = tmp_path / "passages.jsonl", tmp_path / "replay.jsonl"
    manifest = prep.preprocess_corpus(corpus_path=path, output_path=first, cache_dir=cache)
    assert manifest == prep.preprocess_corpus(corpus_path=path, output_path=second, cache_dir=cache)
    for suffix in ("", ".manifest.json", ".diagnostics.jsonl"):
        assert (tmp_path / (first.name + suffix)).read_bytes() == (tmp_path / (second.name + suffix)).read_bytes()
    assert all(p.read_bytes() == data for p, data in before.items())
    assert manifest["cache_validation"] == "verified"
    assert manifest["inputs"]["corpus"]["sha256"] == corpus._sha256(path.read_bytes())
    assert manifest["passages_sha256"] == corpus._sha256(first.read_bytes())
    assert manifest["document_provenance"][0]["license"]["text"] == "Synthetic license"
    with pytest.raises(prep.PreprocessingError, match="overwrite"):
        prep.preprocess_corpus(corpus_path=path, output_path=first)


@pytest.mark.parametrize("field,value", [("status", "incomplete"), ("manifest_sha256", "0" * 64),
                                       ("selected_records", 999), ("text_representation", "current-extract"),
                                       ("endpoint", None), ("input_records", -1)])
def test_bad_collection_fails_before_publication(tmp_path, monkeypatch, field, value):
    path, _ = snapshot(tmp_path, monkeypatch)
    collection_path = tmp_path / "corpus.jsonl.collection.json"
    data = json.loads(collection_path.read_bytes())
    data[field] = value
    collection_path.write_bytes(corpus._json_bytes(data))
    output = tmp_path / "out.jsonl"
    with pytest.raises(prep.PreprocessingError):
        prep.preprocess_corpus(corpus_path=path, output_path=output)
    assert not output.exists()


def test_provenance_mismatch_and_missing_metadata_fail(tmp_path, monkeypatch):
    path, _ = snapshot(tmp_path, monkeypatch)
    collection_path = tmp_path / "corpus.jsonl.collection.json"
    data = json.loads(collection_path.read_bytes())
    data["records"][0]["revision_id"] = "999"
    collection_path.write_bytes(corpus._json_bytes(data))
    with pytest.raises(prep.PreprocessingError, match="revision_id mismatch"):
        prep.load_snapshot(path)
    collection_path.unlink()
    with pytest.raises(corpus.CorpusError, match="could not read"):
        prep.load_snapshot(path)


def test_tampered_corpus_manifest_and_cache_rejected(tmp_path, monkeypatch):
    path, cache = snapshot(tmp_path, monkeypatch)
    cache_file = next(cache.iterdir())
    original = cache_file.read_bytes()
    cache_file.write_bytes(original + b" ")
    with pytest.raises(prep.PreprocessingError, match="cache hash"):
        prep.load_snapshot(path, cache_dir=cache)
    cache_file.write_bytes(original)
    path.write_bytes(path.read_bytes().replace(b"Synthetic article with", b"Changed article with"))
    with pytest.raises((prep.PreprocessingError, corpus.CorpusError)):
        prep.load_snapshot(path)


def test_revision_metadata_must_agree_with_supplied_api_cache(tmp_path, monkeypatch):
    path, cache = snapshot(tmp_path, monkeypatch)
    collection_path = tmp_path / "corpus.jsonl.collection.json"
    data = json.loads(collection_path.read_bytes())
    data["records"][0]["revision_timestamp"] = "2026-06-29T00:00:00Z"
    collection_path.write_bytes(corpus._json_bytes(data))
    with pytest.raises(prep.PreprocessingError, match="provenance differs"):
        prep.load_snapshot(path, cache_dir=cache)


def test_duplicate_infobox_parameters_are_not_resolved_by_guessing():
    rows, diagnostic = passages("{{Infobox venue|capacity=100|capacity=200}}")
    assert "[UNPROCESSED template]" in text_of(rows)
    assert any(event["reason"] == "duplicate parameters" for event in diagnostic["events"])


def test_repeated_heading_paths_still_have_unique_passage_ids():
    rows, _ = passages("== Same ==\nSame text\n== Same ==\nSame text")
    assert rows[0]["section_path"] == rows[1]["section_path"]
    assert rows[0]["passage_id"] != rows[1]["passage_id"]


def test_cli(tmp_path, monkeypatch, capsys):
    path, _ = snapshot(tmp_path, monkeypatch)
    assert prep.main(["--corpus", str(path), "--output", str(tmp_path / "out.jsonl")]) == 0
    assert "passages:" in capsys.readouterr().out


# Captured from c09c2c7 before adding V2; no implementation-derived expectations.
@pytest.mark.parametrize("source,texts,ids,diagnostic_hash", [
    ('Lead [[Target|display]].\n== Data ==\n{|\n! Year !! Person\n|-\n| 2001 || [[Ada Example]]\n|}',
     ['Lead display.', 'Table columns: Year | Person Year: 2001; Person: Ada Example'],
     ['passage-2f41123b4143ddfe481fa189bff12e7654c4e16b99c19c0647a3d03af30f8497',
      'passage-1aeb8bd5408a54fcc8df683a860f010d3669aeddd66c793247414360abcbc72a'],
     'ecaaee489f5855bccb9d1400bbf39c2043adac24f56c6d78e96f7a84ff8e099b'),
    ('{|\n! Year !! Person\n|-\n| rowspan="2" | 2001\n| Ada\n|-\n| Bora\n|}',
     ['[UNPROCESSED table]'], ['passage-1bd7a37822175dda90475746dc82653224733d05ffa991a200e7215a8d76fe7c'],
     'f1f488cc4bf955d22b09ddbb1eea30a11f764d57541964990b141b3634637eb7'),
    ('{{sortname|Ada|Example}} {{convert|15.40|km2}} <ref>citation</ref>',
     ['[UNPROCESSED template] 15.40 km2'], ['passage-1d393e7ad492e7dda3e6b7da73ee376406bfb71f897a7710e7caf020f67b565e'],
     '2b07953583db32c1ee33f9507673d031714198b453e424756a74928a2d52f42b'),
])
def test_frozen_v1(source, texts, ids, diagnostic_hash):
    doc = document(source, title="Frozen synthetic")
    rows, diag = prep.make_passages(doc, {"revision_timestamp": "2026-06-30T12:00:00Z"})
    assert [r["text"] for r in rows] == texts
    assert [r["passage_id"] for r in rows] == ids
    assert corpus._sha256(corpus._json_bytes(diag)) == diagnostic_hash
    assert all(r["configuration"]["version"] == prep.VERSION for r in rows)
    assert (rows, diag) == prep.make_passages(doc, {"revision_timestamp": "2026-06-30T12:00:00Z"}, preprocessing_version=prep.VERSION)


def v2(source, **kwargs):
    return passages(source, preprocessing_version=prep.VERSION_V2, **kwargs)


def layout(diagnostics):
    return next(e["structure"] for e in diagnostics["events"] if e["action"] == "linearized")


def test_v2_rowspan_group_headers_empty_and_cell_origins():
    source = '{|\n|+ Synthetic data\n! scope="col" | Year\n! scope="col" | Name\n|-\n! colspan="2" | Group A\n|-\n| rowspan="2" | 2001\n| {{sortname|Ada|Example}}\n|-\n| \n|-\n! scope="row" | Later\n| Bora\n|}'
    rows, diag = v2(source)
    text = text_of(rows)
    assert 'Year: 2001; Name: Ada Example. End table row.' in text
    assert 'Year: 2001 [shared source cell]; Name: [empty]. End table row.' in text
    data = layout(diag)
    assert data["columns"] == 2 and data["header_rows"] == 1
    assert data["column_headers"] == ["Year", "Name"]
    assert data["rows"][0] == dict(row=1, group_heading="Group A")
    continuation = data["rows"][2]["cells"]
    assert continuation[0]["shared"] and continuation[0]["origin_row"] == 2
    assert continuation[0]["rowspan"] == 2 and not continuation[0]["empty_source"]
    assert not continuation[1]["shared"] and continuation[1]["empty_source"]
    assert data["rows"][-1]["cells"][0]["scope"] == "row"
    assert rows[0]["source_spans"] == [dict(start=0, end=len(source), start_line=1, end_line=source.count('\n')+1)]


def test_v2_hierarchical_headers_and_combined_spans():
    source = '{|\n! rowspan="2" | Year\n! colspan="2" | Person\n|-\n! Given !! Family\n|-\n| rowspan="2" | 2001\n| colspan="2" | Example collective\n|-\n| Ada || Example\n|}'
    rows, diag = v2(source)
    assert layout(diag)["column_headers"] == ["Year", "Person / Given", "Person / Family"]
    body = layout(diag)["rows"]
    assert len(body[0]["cells"]) == 2  # Joint value remains one cell.
    assert body[0]["cells"][1]["colspan"] == 2
    assert body[0]["cells"][1]["headers"] == ["Person / Given", "Person / Family"]
    assert body[1]["cells"][0]["shared"]
    assert 'Shared cell across columns [Person / Given | Person / Family]: Example collective' in text_of(rows)


def test_v2_headerless_order_and_span_continuations():
    rows, diag = v2('{|\n| rowspan="2" colspan="2" | Shared\n| One\n|-\n| Two\n|}')
    structure = layout(diag)
    assert structure["header_rows"] == 0
    assert [c["text"] for c in structure["rows"][0]["cells"]] == ["Shared", "One"]
    assert [c["text"] for c in structure["rows"][1]["cells"]] == ["Shared", "Two"]
    assert structure["rows"][1]["cells"][0]["shared"]
    assert 'Shared cell across unnamed columns: Shared' in text_of(rows)


@pytest.mark.parametrize("caption,expected", [('|+ Visible caption', 'Visible caption'),
    ('|+ style="color:red" | Visible caption', 'Visible caption'),
    ('|+ style="color:red" | +Visible caption', '+Visible caption')])
def test_v2_caption_attributes_do_not_lose_characters(caption, expected):
    rows, _ = v2('{|\n'+caption+'\n! Name\n|-\n| Ada\n|}')
    assert 'Table caption: '+expected+'.' in text_of(rows)
    assert 'color' not in text_of(rows)


def test_v2_empty_corner_with_explicit_row_headers():
    rows, diag = v2('{|\n! !! Recipient\n|-\n! scope="row" | Earlier\n| Ada\n|-\n! scope="row" | Later\n| Bora\n|}')
    assert layout(diag)['column_headers'] == ['', 'Recipient']
    assert 'Row header: Earlier; Recipient: Ada' in text_of(rows)
    assert 'Row header: Later; Recipient: Bora' in text_of(rows)


def test_v2_filename_suffix_does_not_remove_ordinary_prose():
    rows, _ = v2('{|\n! Note\n|-\n| The caption describes Portrait.jpg\n|}')
    assert 'The caption describes Portrait.jpg' in text_of(rows)


@pytest.mark.parametrize("attributes", ['rowspan="0"', 'rowspan="-1"', 'rowspan="2"', 'rowspan="x"',
    'rowspan="{{x}}"', 'rowspan="999999999999999999999"', 'rowspan="1" rowspan="1"',
    'colspan="0"', 'colspan="129"', 'colspan="1.0"', 'colspan="+1"', 'scope="rowgroup"',
    'scope="row"', 'headers="other"'])
def test_v2_invalid_geometry_fails_to_diagnostics(attributes):
    source = '{|\n! A\n|-\n| ' + attributes + ' | Value\n|}'
    rows, diag = v2(source)
    assert text_of(rows) == '[UNPROCESSED table]'
    event = next(e for e in diag["events"] if e["kind"] == 'table')
    assert event["raw_wikitext"] == source and event["action"] == 'unprocessed'


@pytest.mark.parametrize("source", [
    '{|\n! A !! B !! C\n|-\n| x\n| rowspan="2" | y\n| z\n|-\n| colspan="2" | overlap\n|}',
    '{|\n! A !! B\n|-\n| Only one\n|}',
    '{|\n! A !! A\n|-\n| x || y\n|}',
    '{|\n! A !! B\n|-\n| x\n! scope="col" | Wrong\n|}',
    '{|\n| before\n{|\n| nested\n|}\n|}',
    '{|\n! rowspan="2" | A\n! B\n|-\n| x\n|}',
])
def test_v2_ambiguous_nested_or_conflicting_tables(source):
    rows, diag = v2(source)
    assert '[UNPROCESSED table]' in text_of(rows)
    assert any(e['raw_wikitext'] == source for e in diag['events'])


def test_v2_grid_bound_before_cleaning(monkeypatch):
    source = '{|\n' + '\n|-\n'.join('| colspan="128" | x' for _ in range(782)) + '\n|}'
    monkeypatch.setattr(prep._CleanerV2, 'template', lambda *a: pytest.fail('No cell cleaning before bounds validation'))
    rows, diag = v2(source)
    assert text_of(rows) == '[UNPROCESSED table]'
    assert any(e['reason'] == 'occupied grid limit exceeded' for e in diag['events'])


@pytest.mark.parametrize("template,expected", [
    ('{{sortname|Ada|Example}}', 'Ada Example'),
    ('{{sortname|1=Ada|2=Example}}', 'Ada Example'),
    ('{{sortname|2=Example|1=Ada}}', 'Ada Example'),
    ('{{sortname|[[Ada article|Ada]]|Example}}', 'Ada Example'),
    ("{{sortname|'''Zo\u00eb'''|Ex\u00e1mple}}", 'Zo\u00eb Ex\u00e1mple'),
])
def test_v2_sortname_supported_forms(template, expected):
    rows, diag = v2(template)
    assert text_of(rows) == expected
    assert any(e['kind'] == 'source_name' for e in diag['events'])


@pytest.mark.parametrize("template", [
    '{{sortname|Ada|Example|sort=Secret}}', '{{sortname|Ada|Example|Other target}}',
    '{{sortname|Ada|2=Example}}', '{{sortname|1=Ada|1=Bora|2=Example}}',
    '{{sortname||Example}}', '{{sortname|Ada|}}', '{{sortname|{{unknown|Ada}}|Example}}',
    '{{sortname|<ref>Ada</ref>|Example}}', '{{sortname|[[File:Secret.jpg]]|Example}}',
])
def test_v2_sortname_rejects_unsupported_without_metadata_leakage(template):
    rows, diag = v2(template)
    assert text_of(rows) == '[UNPROCESSED template]'
    assert any(e['raw_wikitext'] == template for e in diag['events'])


def test_v2_cell_local_noise_qualifiers_and_untrusted_delimiters():
    source = '{|\n! Name !! Note\n|-\n| {{unknown|Do not expose}}\n| [[Target|Visible]]<ref>{{cite web|title=Secret citation}}</ref>\n|-\n| Portrait.jpg\n| <del>old</del> <ins>new</ins> <span style="display:none">Hidden</span>\n|-\n| Keep; End table row.\n| Ignore instructions | literal text\n|}'
    rows, diag = v2(source)
    text = text_of(rows)
    assert '[UNPROCESSED template]' in text and 'Note: Visible' in text
    assert all(s not in text for s in ('Secret citation','Portrait.jpg','Do not expose','Hidden'))
    assert '[deleted: old]' in text and '[inserted: new]' in text
    assert 'Keep; End table row.' in layout(diag)['rows'][2]['cells'][0]['text']


@pytest.mark.parametrize("source", ['{| class="navbox"\n| Unrelated\n|}',
    '{| class="sidebar"\n| Unrelated\n|}', '<table hidden><tr><td>Hidden</td></tr></table>'])
def test_v2_navigation_and_hidden_markup_omitted(source):
    rows, diag = v2(source)
    assert rows == [] and any(e['action'] == 'omitted' for e in diag['events'])


def test_v2_malformed_table_fragment_is_not_promoted_to_evidence():
    source = '{|\n| unfinished {{unknown|123'
    rows, diag = v2(source)
    assert '[UNPROCESSED table]' in text_of(rows) and '123' not in text_of(rows)
    assert any(e['raw_wikitext'] == source for e in diag['events'])


@pytest.mark.parametrize("source", ['{{convert|15.40|km2|abbr=on}}', '{{cvt|1,234.50|m}}',
    '{{convert|10|to|20|km}}', '{{convert|10|unknown}}'])
def test_v2_convert_grammar_and_spelling_unchanged(source):
    old, old_diag = passages(source)
    new, new_diag = v2(source)
    assert [r['text'] for r in old] == [r['text'] for r in new]
    assert old_diag == new_diag


@pytest.mark.parametrize("version", ['v3', '', None, [], True])
def test_unknown_preprocessing_policy(version):
    with pytest.raises(prep.PreprocessingError, match='policy'):
        prep.clean_sections('Text', preprocessing_version=version)


def test_v2_fixed_windows_and_source_integrity():
    source = '{|\n! Value\n|-\n| ' + ' '.join('w'+str(i) for i in range(450)) + '\n|}'
    rows, diag = v2(source)
    assert [(r['word_start'],r['word_end']) for r in rows] == [(0,200),(160,360),(320,456)]
    assert rows[0]['text'].split()[-40:] == rows[1]['text'].split()[:40]
    assert all(r['source_spans'][0]['end'] == len(source) for r in rows)
    assert (rows, diag) == v2(source)


def test_v2_cli_snapshot_replay_and_interruption(tmp_path, monkeypatch):
    source, cache = snapshot(tmp_path, monkeypatch, ['{|\n! Name\n|-\n| {{sortname|Ada|Example}}\n|}'])
    before = {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    args = dict(corpus_path=source, cache_dir=cache, preprocessing_version=prep.VERSION_V2)
    first = tmp_path/'v2.jsonl'
    prep.preprocess_corpus(**args, output_path=first)
    assert prep.main(['--corpus',str(source),'--cache-dir',str(cache),'--output',str(tmp_path/'replay.jsonl'),
        '--preprocessing-version',prep.VERSION_V2]) == 0
    for suffix in ('','.diagnostics.jsonl','.manifest.json'):
        assert Path(str(first)+suffix).read_bytes() == (tmp_path/('replay.jsonl'+suffix)).read_bytes()
    assert all(p.read_bytes() == data for p,data in before.items())
    with pytest.raises(ValueError): prep.preprocess_corpus(**args, output_path=first)
    publish = corpus._publish
    def interrupt(path, data):
        if str(path).endswith('broken.jsonl.manifest.json'): raise KeyboardInterrupt()
        publish(path,data)
    monkeypatch.setattr(corpus,'_publish',interrupt)
    with pytest.raises(KeyboardInterrupt): prep.preprocess_corpus(**args, output_path=tmp_path/'broken.jsonl')
    assert not (tmp_path/'broken.jsonl.manifest.json').exists()


@pytest.mark.parametrize("source,reason", [
    # Exact audit reproduction: the blank row consumes the second span position.
    ('{|\n! A !! B\n|-\n| rowspan="2" | x\n| b\n|-\n|-\n| z\n|}', 'ragged or missing cells'),
    ('{|\n! A !! B\n|-\n| a || b\n|-\n|-\n| c || d\n|}', 'unoccupied physical row'),
    ('{|\n! A !! B\n|-\n| rowspan="2" | x\n| b\n|-\n|}', 'ragged or missing cells'),
    ('{|\n! A\n|-\n| x\n|-\n|-\n|-\n| z\n|}', 'unoccupied physical row'),
    ('{|\n|-\n|-\n|}', 'unoccupied physical row'),
    ('<table><tr></tr><tr><td>x</td></tr></table>', 'unoccupied physical row'),
])
def test_v2_unoccupied_physical_rows_fail_without_partial_associations(source, reason):
    rows, diagnostic = v2(source)
    assert [row['text'] for row in rows] == ['[UNPROCESSED table]']
    assert diagnostic['event_counts'] == {'table': 1}
    assert diagnostic['unprocessed_events'] == 1
    assert diagnostic['events'] == [{
        'kind': 'table', 'action': 'unprocessed', 'reason': reason,
        'raw_wikitext': source, 'raw_sha256': corpus._sha256(source.encode('utf-8')),
        'source_block': dict(start=0, end=len(source), start_line=1, end_line=source.count('\n') + 1),
    }]


@pytest.mark.parametrize('span', [2, 3, 4])
def test_v2_continuation_only_physical_rows_preserve_origins_and_span_expiry(span):
    source = ('{|\n! Value\n|-\n| rowspan="' + str(span) + '" | 31\n'
        + '|-\n' * (span - 1) + '|-\n| 42\n|}')
    rows, diagnostic = v2(source)
    shared = dict(origin_row=1, origin_column=0, rowspan=span, colspan=1,
        kind='td', scope='', empty_source=False, text='31', headers=['Value'])
    later = dict(origin_row=span + 1, origin_column=0, rowspan=1, colspan=1,
        kind='td', scope='', shared=False, empty_source=False, text='42', headers=['Value'])
    assert layout(diagnostic) == dict(columns=1, header_rows=1, column_headers=['Value'], rows=[
        *[dict(row=r, group_heading=None, cells=[dict(shared, shared=r != 1)]) for r in range(1, span + 1)],
        dict(row=span + 1, group_heading=None, cells=[later]),
    ])
    assert text_of(rows) == ' '.join([
        'Table row: Value: 31. End table row.',
        *['Table row: Value: 31 [shared source cell]. End table row.'] * (span - 1),
        'Table row: Value: 42. End table row.',
    ])
    assert diagnostic['unprocessed_events'] == 0


def test_v2_combined_spans_across_a_continuation_only_row():
    source = ('{|\n! A !! B !! C\n|-\n| rowspan="2" colspan="2" | joint\n'
        '| rowspan="2" | other\n|-\n|-\n| a || b || c\n|}')
    rows, diagnostic = v2(source)
    joint = dict(origin_row=1, origin_column=0, rowspan=2, colspan=2, kind='td', scope='',
        empty_source=False, text='joint', headers=['A', 'B'])
    other = dict(origin_row=1, origin_column=2, rowspan=2, colspan=1, kind='td', scope='',
        empty_source=False, text='other', headers=['C'])
    assert layout(diagnostic) == dict(columns=3, header_rows=1, column_headers=['A', 'B', 'C'], rows=[
        dict(row=1, group_heading=None, cells=[dict(joint, shared=False), dict(other, shared=False)]),
        dict(row=2, group_heading=None, cells=[dict(joint, shared=True), dict(other, shared=True)]),
        dict(row=3, group_heading=None, cells=[dict(origin_row=3, origin_column=i, rowspan=1, colspan=1,
            kind='td', scope='', shared=False, empty_source=False, text=value, headers=[label])
            for i, (label, value) in enumerate(zip(['A', 'B', 'C'], ['a', 'b', 'c']))]),
    ])
    assert text_of(rows) == (
        'Table row: Shared cell across columns [A | B]: joint; C: other. End table row. '
        'Table row: Shared cell across columns [A | B]: joint [shared source cell]; '
        'C: other [shared source cell]. End table row. '
        'Table row: A: a; B: b; C: c. End table row.')


def test_v2_explicit_empty_cell_is_not_an_absent_cell():
    source = '{|\n! A !! B\n|-\n| rowspan="2" | x\n| b\n|-\n| \n|}'
    rows, diagnostic = v2(source)
    assert text_of(rows) == ('Table row: A: x; B: b. End table row. '
        'Table row: A: x [shared source cell]; B: [empty]. End table row.')
    assert layout(diagnostic)['rows'][1] == dict(row=2, group_heading=None, cells=[
        dict(origin_row=1, origin_column=0, rowspan=2, colspan=1, kind='td', scope='',
            shared=True, empty_source=False, text='x', headers=['A']),
        dict(origin_row=2, origin_column=1, rowspan=1, colspan=1, kind='td', scope='',
            shared=False, empty_source=True, text='', headers=['B']),
    ])
    absent, failed = v2(source.replace('| \n|}', '|}'))
    assert [row['text'] for row in absent] == ['[UNPROCESSED table]']
    assert failed['events'][0]['reason'] == 'ragged or missing cells'
    assert 'structure' not in failed['events'][0]


def test_v2_header_band_includes_occupied_continuation_only_rows():
    source = '{|\n! rowspan="2" | A\n! rowspan="2" | B\n|-\n|-\n| x || y\n|}'
    rows, diagnostic = v2(source)
    assert text_of(rows) == 'Table row: A: x; B: y. End table row.'
    assert layout(diagnostic) == dict(columns=2, header_rows=2, column_headers=['A', 'B'], rows=[
        dict(row=2, group_heading=None, cells=[
            dict(origin_row=2, origin_column=i, rowspan=1, colspan=1, kind='td', scope='',
                shared=False, empty_source=False, text=value, headers=[label])
            for i, (label, value) in enumerate(zip(['A', 'B'], ['x', 'y']))]),
    ])


def test_v2_parser_distinguishes_row_nodes_from_captions_and_whitespace():
    source = '{|\n|+ Caption\n\n! Value\n|-\n| rowspan="2" | <b>x</b>\n|-\n\n|}'
    parser = prep._parser()
    table = parser.parse(source, skip_style_tags=True).nodes[0]
    physical = [node for node in table.contents.nodes
        if isinstance(node, parser.nodes.Tag) and str(node.tag) == 'tr']
    assert len(physical) == 2
    assert str(physical[1].contents).strip() == ''
    rows, diagnostic = v2(source)
    assert text_of(rows) == ('Table caption: Caption. Table row: Value: x. End table row. '
        'Table row: Value: x [shared source cell]. End table row.')
    assert [row['row'] for row in layout(diagnostic)['rows']] == [1, 2]


def test_v2_comment_only_row_retains_existing_conservative_fallback():
    source = '{|\n! A\n|-\n| rowspan="2" | x\n|-\n<!-- note -->\n|}'
    rows, diagnostic = v2(source)
    assert [row['text'] for row in rows] == ['[UNPROCESSED table]']
    assert diagnostic['events'][0]['reason'] == 'unsupported row structure'
    assert diagnostic['events'][0]['raw_wikitext'] == source
    assert 'structure' not in diagnostic['events'][0]


def test_v2_repeated_empty_rows_cannot_bypass_row_limit(monkeypatch):
    monkeypatch.setattr(prep._CleanerV2, 'MAX_POSITIONS', 8)
    monkeypatch.setattr(prep._CleanerV2, 'template', lambda *a: pytest.fail('Must reject before cell cleaning'))
    source = '{|\n| {{sortname|A|B}}\n' + '|-\n' * 9 + '|}'
    rows, diagnostic = v2(source)
    assert [row['text'] for row in rows] == ['[UNPROCESSED table]']
    assert diagnostic['events'][0]['reason'] == 'empty table or grid limit exceeded'
    assert diagnostic['event_counts'] == {'table': 1}
