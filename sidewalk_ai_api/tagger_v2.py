"""The second-generation tagger: one ensemble of five DINOv2-B models that tags all four label types and rates the
severity of surface problems. Same ``inference()`` as ``tagger.ImageTagger``, so /process treats both alike.

    ensemble = TaggerEnsemble("tagger-v2-b.pth")
    tagger = TaggerV2(ensemble, "curbramp")
    present, absent, scores = tagger.inference(crop)      # crop: PIL image, a VIEW_FOV degree view aimed at the label

Each score is the mean over the five models and over the crop and its mirror image. ``tag_thresholds_v2.json`` holds the
thresholds; a tag whose thresholds are null is scored but never suggested. The weights file is written by
``deploy/convert.py`` in sidewalk-tagger-ai, which also checks it against the training code.
"""
import json

import numpy as np
import torch
from PIL import Image
from torch import nn

from dinov2.models.vision_transformer import vit_base

VIEW_FOV = 35     # degrees across the view the tagger is given
INPUT_SIZE = 448  # px: 32 x 32 patches
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Fold(nn.Module):
    """DINOv2-B with registers, three pooled features (class token, mean patch, centre-weighted patch), two linear heads."""

    def __init__(self, n_tags, n_types):
        super().__init__()
        self.trunk = vit_base(patch_size=14, img_size=INPUT_SIZE, init_values=1.0, num_register_tokens=4, block_chunks=0)
        self.tags = nn.Linear(3 * 768, n_tags)
        self.severity = nn.Linear(3 * 768, n_types)
        n = INPUT_SIZE // 14
        c = (torch.arange(n) + 0.5) / n - 0.5
        w = torch.exp(-(c[:, None] ** 2 + c[None] ** 2) / (2 * 0.12 ** 2)).reshape(-1)
        self.register_buffer("centre", w / w.sum(), persistent=False)

    def forward(self, x):
        f = self.trunk.forward_features(x)
        p = f["x_norm_patchtokens"]
        z = torch.cat([f["x_norm_clstoken"], p.mean(1), torch.einsum("bpc,p->bc", p, self.centre)], 1)
        return torch.sigmoid(self.tags(z)), self.severity(z)


class TaggerEnsemble:
    """The five models, loaded once and shared by the four label types (half precision on a GPU: about 0.9 GB)."""

    def __init__(self, path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.tags, self.types, self.severity_cuts = saved["tags"], saved["types"], saved["severity_cuts"]
        self.folds = []
        for state in saved["folds"]:
            net = Fold(len(self.tags), len(self.types))
            net.load_state_dict(state)
            self.folds.append(net.to(self.device, self.dtype).eval())

    def predict(self, image):
        """(probability per tag of ``self.tags``, raw severity score per type of ``self.types``) for one PIL image."""
        image = image.convert("RGB")
        if image.size != (INPUT_SIZE, INPUT_SIZE):
            image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC, reducing_gap=2.0)
        x = (np.asarray(image, np.float32) / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(self.device, self.dtype)
        with torch.inference_mode():
            out = [net(torch.cat([x, x.flip(3)])) for net in self.folds]
        return tuple(torch.stack([o[k].float().mean(0) for o in out]).mean(0).cpu().numpy() for k in (0, 1))


class TaggerV2:
    """The ensemble seen through one label type. ``inference`` returns what ``ImageTagger.inference`` does."""
    view_fov, input_size = VIEW_FOV, INPUT_SIZE

    def __init__(self, ensemble, label_type, thresholds_path="tag_thresholds_v2.json"):
        self.ensemble, self.label_type = ensemble, label_type
        with open(thresholds_path) as f:
            self.tag_thresholds = json.load(f)[label_type]
        self.columns = {tag: ensemble.tags.index(f"{label_type}/{tag}") for tag in self.tag_thresholds}
        self.cuts = ensemble.severity_cuts.get(label_type)  # None: this type's severity is not good enough to serve

    def assess(self, image):
        """(tags present, tags not present, score per tag, severity 1 to 3 or None)."""
        prob, severity = self.ensemble.predict(image)
        scores = {tag: float(prob[j]) for tag, j in self.columns.items()}
        present = [t for t, b in self.tag_thresholds.items() if b["present"] is not None and scores[t] >= b["present"]]
        absent = [t for t, b in self.tag_thresholds.items() if b["absent"] is not None and scores[t] <= b["absent"]]
        if self.cuts is None:
            return present, absent, scores, None
        return present, absent, scores, 1 + sum(float(severity[self.ensemble.types.index(self.label_type)]) > c
                                                for c in self.cuts)

    def inference(self, image):
        """What ``ImageTagger.inference`` returns: (tags present, tags not present, score per tag)."""
        return self.assess(image)[:3]
