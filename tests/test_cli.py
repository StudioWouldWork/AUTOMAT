import json

from automat.cli import main


def test_schema_export(tmp_path):
    out = tmp_path / "schema.json"
    assert main(["schema", "export", "--out", str(out)]) == 0
    assert "RoomLaugh" in json.loads(out.read_text())["payloads"]
