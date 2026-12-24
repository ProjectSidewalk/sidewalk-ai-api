from transformers import AutoImageProcessor, AutoModelForImageClassification
import torch
import torch.nn.functional as F
from sidewalk_ai_api.model_map import MODEL_MAP, pinned_revision

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class ImageValidator:
    def __init__(self, label_type: str):
        entry = MODEL_MAP["validator_models"][label_type]
        repo = f"projectsidewalk/{entry['model_id']}"
        # Pin the repo commit so every instance serves the same weights, even if the repo is updated. A placeholder
        # revision (a model not yet published) is a startup error, not a fallback to whatever the repo's HEAD holds.
        revision = pinned_revision(entry, f"validator {label_type}")
        # The PIL backend matches the preprocessing of transformers 4.x; the torchvision default resizes differently.
        self.image_processor = AutoImageProcessor.from_pretrained(repo, revision=revision, backend="pil")
        # transformers falls back to torchvision with only a warning if the PIL class can't load.
        assert type(self.image_processor).__name__.endswith("Pil"), type(self.image_processor).__name__
        # transformers 5 loads weights in the checkpoint's saved precision; keep them float32 to match the inputs.
        # use_kernels=False: since transformers 5.25, from_pretrained by default replaces some layers on a GPU (for
        # this model, every GELU) with compiled kernels it downloads from the HuggingFace Hub at load. The models were
        # trained with PyTorch's own GELU, and the container is offline, so keep the plain PyTorch layers.
        self.model = AutoModelForImageClassification.from_pretrained(
            repo, revision=revision, dtype=torch.float32, use_kernels=False).to(DEVICE)
        # Read the attribute directly: if a later transformers renames it, this must fail, not pass unchecked.
        assert not self.model.use_kernels, "Hub kernels are on; outputs were only compared without them"

    def validate(self, image):
        """Classifies one crop.

        Returns ``(verdict, score, map_score)``: the predicted class name ("correct" or "incorrect"), its softmax
        probability computed in float64, and the same probability computed in float32.

        The two differ only by rounding, but that matters near 1. In float32 every logit margin from 16.64 (ln 2**24)
        up is exactly 1.0, which was 21% of the served Disagrees, so they could not be ranked. ``score`` keeps them
        apart, up to a margin of about 37, where float64 reaches 1.0 too.
        ``map_score`` exists because the accuracy maps were fitted on float32 scores and have a step at exactly 1.0:
        looked up with ``score``, such a label would fall to the step below (for an Obstacle "correct", 0.956 to
        0.788, under the website's 0.92 gate). Use it only for that lookup, and don't compute it by rounding ``score``:
        for margins 16.64 to 17.33 that gives 0.99999994, not 1.0.

        Example: validator.validate(crop) -> ("incorrect", 0.99999999793884..., 1.0)
        """
        inputs = self.image_processor(image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        predicted_label = logits.argmax(-1).item()
        predicted_label_name = self.model.config.id2label[predicted_label]
        # .cpu() because not every backend has float64 (Apple's MPS doesn't).
        score = F.softmax(logits.cpu().double(), dim=-1)[0, predicted_label].item()
        map_score = F.softmax(logits, dim=-1)[0, predicted_label].item()
        return predicted_label_name, score, map_score
