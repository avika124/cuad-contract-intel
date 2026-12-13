"""Write the two self-contained notebooks from the scripts on disk.

Each notebook carries a copy of every script in a %%writefile cell, so it runs on
Kaggle or Colab with no clone and no upload. Rerun this after changing a script,
so the copies cannot drift from the files:

    python scripts/build_notebooks.py

tests/test_notebooks.py fails if a notebook is out of date.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = ["promptlib.py", "download_data.py", "train_qlora.py", "eval_classify.py",
           "rag_eval.py", "significance.py", "plot_results.py"]
FIRST_VERSION = ["results/v1/classification.json", "results/v1/rag.json"]

KAGGLE = {
    "file": "notebooks/cuad_kaggle.ipynb",
    "home": "/kaggle/working",
    "intro": """# CUAD Contract Intelligence: fully self contained

Everything is inside this notebook. No zip and no uploads needed.

1. **Right sidebar: set Accelerator to GPU T4 x2 and turn Internet on.** Both need a phone verified Kaggle account.
2. **Add-ons > Secrets:** add a secret named `ANTHROPIC_API_KEY` and tick the box that attaches it to this notebook.
3. **Save Version > Save & Run All** runs it in the background. The run takes a few hours, so this is safer than keeping a tab open.
4. The last cell shows a link to `results.zip`.
""",
    "secrets": """# Kaggle gives two T4s. The scripts use one GPU, so pin everything to the first card.
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# The key lives in Kaggle Secrets (Add-ons > Secrets), never in the notebook.
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['ANTHROPIC_API_KEY'] = UserSecretsClient().get_secret('ANTHROPIC_API_KEY') or ''
except Exception as e:
    print('could not read the secret:', type(e).__name__)
print('key set' if os.environ.get('ANTHROPIC_API_KEY') else 'no key: Claude evals will be skipped')
""",
    "finish": """!python scripts/significance.py
!python scripts/plot_results.py
import shutil
from IPython.display import FileLink, display
shutil.make_archive('/kaggle/working/results', 'zip', 'results')
%cd /kaggle/working
display(FileLink('results.zip'))
""",
}
COLAB = {
    "file": "notebooks/cuad_colab.ipynb",
    "home": "/content",
    "intro": """# CUAD Contract Intelligence: fully self contained

Everything is inside this notebook. No zip and no uploads needed.

1. **Runtime > Change runtime type > T4 GPU**
2. Add your Anthropic API key in Colab Secrets (key icon in the left sidebar) with the name `ANTHROPIC_API_KEY`, and switch on notebook access.
3. **Runtime > Run all.** Keep the tab open. The run takes a few hours, and a free Colab session can end before that. Kaggle is the safer choice.
4. The last cell downloads `results.zip`.
""",
    "secrets": """# The key lives in Colab Secrets (key icon, left sidebar), never in the notebook.
import os
try:
    from google.colab import userdata
    os.environ['ANTHROPIC_API_KEY'] = userdata.get('ANTHROPIC_API_KEY') or ''
except Exception as e:
    print('could not read the secret:', type(e).__name__)
print('key set' if os.environ.get('ANTHROPIC_API_KEY') else 'no key: Claude evals will be skipped')
""",
    "finish": """!python scripts/significance.py
!python scripts/plot_results.py
!cd results && zip -q -r ../results.zip .
from google.colab import files
files.download('results.zip')
""",
}

INSTALL = """!pip install -q -U transformers datasets peft bitsandbytes accelerate sentence-transformers anthropic matplotlib tqdm
import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE, fix the runtime type!')
"""
CLAUDE_CHECK = """# One tiny Claude call so a bad key or model name fails now, not after training.
import os
if os.environ.get('ANTHROPIC_API_KEY'):
    from anthropic import Anthropic
    r = Anthropic().messages.create(model='claude-sonnet-5-5', max_tokens=10,
                                    thinking={'type': 'between_tools'},
                                    messages=[{'role': 'user', 'content': 'Reply with OK.'}])
    print('Claude reachable:', ''.join(b.text for b in r.content if b.type == 'text'))
"""
OPTIONS = """# True also retrains the first version's recipe (labels only). That adds about 75 minutes
# of training and saves its raw answers, which the first run did not keep.
RETRAIN_LABELS_ONLY = False
"""
LABELS_ONLY_TRAIN = """if RETRAIN_LABELS_ONLY:
    !python scripts/train_qlora.py --tasks classify --loss full --warmup 0 --none first --out outputs/qlora-labels-only
"""
LABELS_ONLY_CLASSIFY = """if RETRAIN_LABELS_ONLY:
    !python scripts/eval_classify.py --system qlora --adapter outputs/qlora-labels-only --tag qlora_labels
"""
LABELS_ONLY_RAG = """if RETRAIN_LABELS_ONLY:
    !python scripts/rag_eval.py --system qlora --adapter outputs/qlora-labels-only --tag qlora_labels
"""


def if_key(command):
    return ("import os\nif os.environ.get('ANTHROPIC_API_KEY'):\n"
            f"    !python {command}\nelse: print('skipped: no API key')")


def cells(platform):
    def read(path):
        with open(os.path.join(ROOT, path)) as f:
            return f.read()

    out = [("markdown", platform["intro"]), ("code", platform["secrets"]), ("code", INSTALL),
           ("code", CLAUDE_CHECK), ("code", OPTIONS),
           ("code", f"%cd {platform['home']}\n!mkdir -p cuad-contract-intel/scripts "
                    "cuad-contract-intel/results/v1\n%cd cuad-contract-intel\n")]
    out += [("code", f"%%writefile scripts/{name}\n" + read(f"scripts/{name}")) for name in SCRIPTS]
    out += [("markdown", "The first version's results. The charts draw its adapter beside the new one.\n")]
    out += [("code", f"%%writefile {path}\n" + read(path)) for path in FIRST_VERSION]
    out += [
        ("code", "!python scripts/download_data.py\n"),
        ("markdown", "## QLoRA training (estimated 2 hours on a T4)\n"),
        ("code", "!python scripts/train_qlora.py\n"),
        ("code", "import os\nassert os.path.exists('outputs/qlora-adapter/train_info.json'), "
                 "'training failed: read the cell above'\n"),
        ("code", LABELS_ONLY_TRAIN),
        ("markdown", "## Classification evals\n"),
        ("code", "!python scripts/eval_classify.py --system base"),
        ("code", "!python scripts/eval_classify.py --system qlora"),
        ("code", LABELS_ONLY_CLASSIFY),
        ("code", if_key("scripts/eval_classify.py --system claude")),
        ("markdown", "## RAG evals\n"),
        ("code", "!python scripts/rag_eval.py --system none\n"
                 "!python scripts/rag_eval.py --system none --retriever bm25"),
        ("code", if_key("scripts/rag_eval.py --system claude")),
        ("code", "!python scripts/rag_eval.py --system qlora"),
        ("code", "!python scripts/rag_eval.py --system base"),
        ("code", LABELS_ONLY_RAG),
        ("markdown", "## Significance, charts and download\n"),
        ("code", platform["finish"]),
    ]
    return out


def notebook(platform):
    body = []
    for kind, source in cells(platform):
        cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        body.append(cell)
    return {"cells": body, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}}}


def main() -> None:
    for platform in (KAGGLE, COLAB):
        with open(os.path.join(ROOT, platform["file"]), "w") as f:
            json.dump(notebook(platform), f, indent=1)
            f.write("\n")
        print(platform["file"])


if __name__ == "__main__":
    main()
