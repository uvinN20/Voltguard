import json

import numpy as np
import pandas as pd
import pytest

from voltguard.team_labels import FEATURES, digest, join, verified_indices


def test_replay_checks_all_features_and_preserves_first_duplicate():
    values = np.stack([np.zeros(20), np.ones(20), np.ones(20), np.full(20, 2)])
    frame = pd.DataFrame(values, columns=FEATURES, index=[20, 21, 22, 23])
    exported = frame.iloc[[0, 1, 3]].reset_index(drop=True)
    keys, delta = verified_indices(frame, exported, "test")
    assert keys.tolist() == [20, 21, 23]
    assert delta == 0
    with pytest.raises(ValueError, match="differ"):
        verified_indices(frame, exported.iloc[::-1], "test")


def paired_files(tmp_path):
    export = tmp_path / "test_features.csv"
    mapping = tmp_path / "verified_rows.csv"
    manifest = tmp_path / "manifest.json"
    export.write_text("Pg\n0.1\n0.2\n0.3\n", encoding="utf-8")
    mapping.write_text("export_row,time_utc,archive_fault_code\n"
                       "1,2022-10-12T09:00:00Z,0.0\n"
                       "2,2022-10-12T09:01:00Z,0.0\n"
                       "3,2022-10-12T09:02:00Z,0.0\n", encoding="utf-8")
    e = {"rows": 3, "map_sha256": digest(mapping), "export_sha256": digest(export)}
    manifest.write_text(json.dumps({"splits": {"testing": e}}), encoding="utf-8")
    return export, mapping, manifest


def test_attach_preserves_archive_labels_and_keeps_unannotated_rows_blank(tmp_path):
    export, mapping, manifest = paired_files(tmp_path)
    manual = tmp_path / "annotations.csv"
    manual.write_text("start,end,label\n2022-10-12T13:00:30+04:00,2022-10-12T13:02:00+04:00,Panel fault\n",
                      encoding="utf-8")
    out = tmp_path / "joined.csv"
    result = join(export, mapping, manifest, "testing", out, intervals=manual)
    df = pd.read_csv(out)
    assert result["manual_labels_joined"] == 1
    assert df.manual_label.fillna("").tolist() == ["", "Panel fault", ""]
    assert df.archive_fault_code.tolist() == [0, 0, 0]


def test_different_export_or_incorrect_row_hash_refused(tmp_path):
    export, mapping, manifest = paired_files(tmp_path)
    manual = tmp_path / "annotations.csv"
    manual.write_text("export_row,export_sha256,label\n2,wrong,Shading\n", encoding="utf-8")
    out = tmp_path / "joined.csv"
    with pytest.raises(ValueError, match="SHA-256"):
        join(export, mapping, manifest, "testing", out, manual_rows=manual)
    manual.write_text(f"export_row,export_sha256,label\n2,{digest(export)},Shading\n", encoding="utf-8")
    info = join(export, mapping, manifest, "testing", out, manual_rows=manual)
    assert info["manual_labels_joined"] == 1
    export.write_text("Pg\n0.3\n0.2\n0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        join(export, mapping, manifest, "testing", tmp_path / "wrong.csv")
