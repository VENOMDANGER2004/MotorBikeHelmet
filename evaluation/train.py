"""Fine-tune YOLO26n-cls on labeled head crops; select weights using validation only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from ultralytics.nn.modules.block import Attention, C2PSA, C3k, C3k2, PSABlock, Bottleneck
from ultralytics.nn.modules import Classify, Conv
from ultralytics.nn.tasks import ClassificationModel

from MotorBikeHelNoHelDetect import MODELS

SHA = '0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81'


def backbone(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Use the pinned YOLO26n-cls checkpoint')
    classes = [T.Compose, T.Resize, T.Normalize, T.ToTensor, T.CenterCrop, T.InterpolationMode,
               nn.Conv2d, nn.Identity, nn.Linear, nn.SiLU, nn.Dropout, nn.BatchNorm2d, nn.ModuleList,
               nn.AdaptiveAvgPool2d, nn.Sequential, Conv, Attention, C2PSA, C3k, C3k2, PSABlock,
               Classify, ClassificationModel, Bottleneck]
    with torch.serialization.safe_globals(classes):
        base = torch.load(path, weights_only=True, map_location='cpu')['model'].float().model
    head = base[-1]
    return nn.Sequential(*list(base.children())[:-1], head.conv, head.pool, nn.Flatten(),
                         nn.Dropout(0.2), nn.Linear(head.linear.in_features, 2))


def dataset(directory):
    from MotorBikeHelNoHelDetect import crop_bounds
    data = json.loads((directory / '_annotations.coco.json').read_text())
    indexed = {row['id']: row['file_name'] for row in data['images']}
    crops, labels = [], []
    for row in data['annotations']:
        x, y, w, h = row['bbox']
        if min(w, h) <= 0:
            continue
        with Image.open(directory / indexed[row['image_id']]) as image:
            bounds = crop_bounds((x, y, x+w, y+h), *image.size)
            crop = image.convert('RGB').crop(bounds).resize((96, 96), Image.Resampling.BILINEAR)
            crops.append(T.functional.to_tensor(crop))
            labels.append(row['category_id']-1)
    return torch.stack(crops), torch.tensor(labels)


def train(directory, checkpoint):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = backbone(checkpoint).to(device, memory_format=torch.channels_last)
    # Retain low-level features; update the attention blocks and classifier.
    for layer in model[:6]:
        layer.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {'params': model[6:-1].parameters(), 'lr': 0.00035},
        {'params': model[-1].parameters(), 'lr': 0.002}
    ], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 7)
    x, y = dataset(directory / 'train')
    vx, vy = dataset(directory / 'valid')
    print('Crops', len(y), len(vy), flush=True)
    loss = nn.CrossEntropyLoss(weight=torch.tensor([1., 1.4], device=device), label_smoothing=0.025)
    best = -1
    for epoch in range(7):
        model.train()
        for block in model[:6]:
            block.eval()
        for ids in torch.randperm(len(y)).split(48):
            images = x[ids].to(device)
            mask = torch.rand(len(ids)) < 0.5
            images[mask] = images[mask].flip(-1)
            images = (images * (0.8+0.4*torch.rand(len(ids),1,1,1,device=device))).clamp(0,1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.contiguous(memory_format=torch.channels_last))
            loss(logits, y[ids].to(device)).backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(t.to(device)).cpu() for t in vx.split(48)]).argmax(1)
            acc = [(pred[vy == i] == i).float().mean().item() for i in (0,1)]
        print(f'Epoch {epoch+1}: class recall {acc}, balanced {np.mean(acc):.4f}', flush=True)
        if np.mean(acc) > best:
            best = np.mean(acc)
            torch.onnx.export(model, torch.zeros(1,3,96,96,device=device),
                              MODELS/'helmet-26n.onnx', input_names=['images'], output_names=['logits'],
                              opset_version=17)


if __name__ == '__main__':
    train(Path(sys.argv[1]), Path(sys.argv[2]))
