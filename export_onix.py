"""Rebuild the browser and API model from the pinned YOLO11s or YOLOv8n checkpoint."""
import argparse
import hashlib
from pathlib import Path

import onnx
import torch
from torch import nn
from ultralytics.nn.modules.block import Attention, C2PSA, C3k, C3k2, PSABlock
from ultralytics.nn.modules import DWConv, Bottleneck, C2f, Concat, Conv, Detect, DFL, SPPF
from ultralytics.nn.tasks import DetectionModel

CHECKSUMS = {
    'c8eb324e365cf4faeab491d9cc301535ec745171b55e8b1acadea62be5101a9d': '8n',
    '511e40f72464ec997f40e083368b6dc2abc97bf34cfeaee7e065b9c57c12b01b': '11s',
}


def export_model(path: Path):
    name = CHECKSUMS.get(hashlib.sha256(path.read_bytes()).hexdigest())
    if not name:
        raise ValueError("Unknown checkpoint. See README for download instructions.")
    output = Path(__file__).resolve().parent / f'public/models/helmet-{name}.onnx'
    classes = [Attention, C2PSA, C3k, C3k2, DWConv, PSABlock, nn.Identity, nn.Sequential, nn.ModuleList, nn.Conv2d, nn.BatchNorm2d, nn.SiLU,
               nn.MaxPool2d, nn.Upsample, Bottleneck, C2f, Concat, Conv, Detect,
               DFL, SPPF, DetectionModel]
    with torch.serialization.safe_globals(classes):
        model = torch.load(path, map_location='cpu', weights_only=True)['model']
    assert model.names == {0: 'With Helmet', 1: 'Without Helmet'}, model.names
    model = model.float().eval().fuse()
    head = model.model[-1]
    head.export, head.format, head.dynamic = True, 'onnx', False
    example = torch.zeros((1, 3, 640, 640))
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        model(example)  # initialize the static anchor grid
        torch.onnx.export(model, example, output, opset_version=17,
                          input_names=['images'], output_names=['output0'])
    graph = onnx.load(output)
    onnx.checker.check_model(graph)
    print(f'Saved {output} ({output.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    export_model(parser.parse_args().checkpoint)
