import json
import os

import build_notebooks as bn


def test_notebooks_match_the_scripts_on_disk():
    """Run scripts/build_notebooks.py if this fails. Outputs are ignored, so a
    notebook saved after a run still passes."""
    for platform in (bn.KAGGLE, bn.COLAB):
        saved = json.load(open(os.path.join(bn.ROOT, platform["file"])))
        want = [(c["cell_type"], "".join(c["source"])) for c in bn.notebook(platform)["cells"]]
        have = [(c["cell_type"], "".join(c["source"])) for c in saved["cells"]]
        assert have == want, platform["file"]


def test_every_script_is_embedded():
    scripts = {f for f in os.listdir(os.path.join(bn.ROOT, "scripts"))
               if f.endswith(".py") and f != "build_notebooks.py"}
    assert scripts == set(bn.SCRIPTS)
