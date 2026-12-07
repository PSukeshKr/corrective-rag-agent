"""Unit tests for dataset loading and evaluation metrics."""

import json
from pathlib import Path

import pytest

from evaluation.metrics import exact_match
from main import load_custom_dataset


def test_load_custom_dataset_csv_json_txt(tmp_path: Path) -> None:
    csv_file = tmp_path / "docs.csv"
    csv_file.write_text("text,other\nFirst doc,1\nSecond doc,2\n", encoding="utf-8")
    assert load_custom_dataset(str(csv_file)) == ["First doc", "Second doc"]

    json_file = tmp_path / "docs.json"
    json_file.write_text(json.dumps([{"text": "Alpha"}, {"text": "Beta"}]), encoding="utf-8")
    assert load_custom_dataset(str(json_file)) == ["Alpha", "Beta"]

    txt_file = tmp_path / "docs.txt"
    txt_file.write_text("Line one\n\nLine two\n", encoding="utf-8")
    assert load_custom_dataset(str(txt_file)) == ["Line one", "Line two"]

    bad_file = tmp_path / "docs.md"
    bad_file.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError):
        load_custom_dataset(str(bad_file))


def test_exact_match_normalizes_punctuation_and_case() -> None:
    assert exact_match("Paris, France!", "paris france") == 1.0
    assert exact_match("Berlin", "Paris") == 0.0
