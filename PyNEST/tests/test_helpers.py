# -*- coding: utf-8 -*-
#
# test_helpers.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tests of helper functions.
"""

import pytest

from microcircuit.helpers import load_mapping

# ---------------------------------------------------------------------------
# load_mapping(): dict, YAML file or inline string
# ---------------------------------------------------------------------------

INLINE_EXPECTED = {"N_scaling": 0.5, "use_compressed_spikes": False}


def test_load_mapping_returns_copy_of_dict():
    source = {"N_scaling": 0.5}

    loaded = load_mapping(source)

    assert loaded == source
    assert loaded is not source


@pytest.mark.parametrize("as_str", [False, True])
def test_load_mapping_reads_file(tmp_path, as_str):
    f = tmp_path / "p.yaml"
    f.write_text("N_scaling: 0.5\nuse_compressed_spikes: false\n")

    assert load_mapping(str(f) if as_str else f) == INLINE_EXPECTED


def test_load_mapping_reads_file_relative_to_working_directory(tmp_path, monkeypatch):
    (tmp_path / "p.yaml").write_text("N_scaling: 0.5\nuse_compressed_spikes: false\n")
    monkeypatch.chdir(tmp_path)

    assert load_mapping("p.yaml") == INLINE_EXPECTED


def test_load_mapping_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mapping(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "source",
    [
        "{'N_scaling': 0.5, 'use_compressed_spikes': False}",  # Python-like
        '{"N_scaling": 0.5, "use_compressed_spikes": false}',  # JSON
        '{"N_scaling":0.5,"use_compressed_spikes":false}',  # JSON without spaces
        "N_scaling: 0.5\nuse_compressed_spikes: false",  # block YAML
    ],
)
def test_load_mapping_parses_inline_string(source):
    assert load_mapping(source) == INLINE_EXPECTED


def test_load_mapping_parses_long_inline_string():
    """An inline mapping too long to be a file name is parsed, without an OSError."""

    expected = {f"key_{i}": i for i in range(40)}
    source = "{" + ", ".join(f"'{k}': {v}" for k, v in expected.items()) + "}"
    assert len(source) > 255

    assert load_mapping(source) == expected


@pytest.mark.parametrize("source", ["", "# only a comment"])
def test_load_mapping_empty_string_yields_empty_mapping(source):
    assert load_mapping(source) == {}


def test_load_mapping_empty_file_yields_empty_mapping(tmp_path):
    f = tmp_path / "empty.yaml"
    f.write_text("# only comments\n")

    assert load_mapping(f) == {}


def test_load_mapping_reports_misspelled_file_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="neither an existing file nor an inline mapping"):
        load_mapping("params.yml")


def test_load_mapping_rejects_non_mapping_inline_string():
    with pytest.raises(TypeError, match="mapping"):
        load_mapping("[1, 2]")
