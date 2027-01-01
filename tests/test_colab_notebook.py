import json
from pathlib import Path


def test_colab_notebook_has_one_valid_python_cell():
    path = Path("notebooks/01_train_filou_colab.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [
        cell for cell in notebook["cells"] if cell.get("cell_type") == "code"
    ]
    assert len(code_cells) == 1
    source = "".join(code_cells[0]["source"])
    compile(source, str(path), "exec")
    assert "drive.mount" in source
    assert "gradient_checkpointing" in source
    assert "--resume" in source
    assert "experiment.json" in source
    assert ".json" in source
