"""Install a local TrackNet checkpoint and export label-only ONNX output.

Downloads model data only; no code from the checkpoint repository is run.
The upstream checkpoint is not redistributed with this repository.
"""
import hashlib
import json
from pathlib import Path
import urllib.request
from urllib.error import HTTPError

import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "WhiteMasky/TrackNet"


def main():
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    target = models / "tracknet_tennis.onnx"
    manifest = models / "tracknet_tennis.json"
    if target.is_file() and manifest.is_file():
        print("Tennis-ball model already installed.")
        return
    headers = {"User-Agent": "CourtLab-local-prototype"}
    def read(url):
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    try:
        with read(f"https://api.github.com/repos/{REPOSITORY}/commits/main") as response:
            commit = json.load(response)["sha"]
    except HTTPError as exc:
        if exc.code != 403:
            raise
        commit = None  # The file SHA-256 below still records the exact artifact.
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit or 'main'}/model.onnx"
    source = models / "tracknet_source.onnx"
    with read(url) as response, source.open("wb") as output:
        while block := response.read(1 << 20):
            output.write(block)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if shape != [1, 9, 360, 640]:
        raise ValueError(f"Unexpected TrackNet input shape: {shape}")
    logits = model.graph.output[0].name
    producer = next((n for n in model.graph.node if logits in n.output), None)
    if producer is not None and producer.op_type == "Softmax":
        axis = next((a.i for a in producer.attribute if a.name == "axis"), -1)
        if axis == 1:
            logits = producer.input[0]
    model.graph.node.append(helper.make_node("ArgMax", [logits], ["ball_labels"], axis=1, keepdims=0))
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("ball_labels", TensorProto.INT64, [1, 360 * 640]))
    onnx.checker.check_model(model)
    temporary = target.with_suffix(".onnx.tmp")
    onnx.save(model, temporary)
    temporary.replace(target)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"name": "TrackNet tennis V1, local label-output export", "source_url": url,
        "source_commit": commit, "source_sha256": sha(source), "sha256": sha(target),
        "license": "Upstream checkpoint has no explicit license; local research artifact, not redistributed.",
        "input": "current, previous, previous-previous BGR frames; /255; NCHW 1x9x360x640",
        "output": "argmax class labels reshaped to 360x640; heatmap intensity classes are not calibrated probabilities.",
        "reference": "https://arxiv.org/abs/1907.03698"}, indent=2))
    print("Installed local tennis-ball model:", target.name, sha(target))


if __name__ == "__main__":
    main()
