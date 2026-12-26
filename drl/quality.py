"""Checks for failures that an HTTP 200 would hide."""
import numpy as np

MIN_STD = 0.02  # below this the image is a single flat colour
MAX_NEIGHBOUR_DIFF = 0.20  # uniform random pixels give about 0.33


def check_image(img: np.ndarray) -> list[str]:
    """Return the reasons an image is broken. An empty list means it passed."""
    if not np.isfinite(img).all():
        return ["non_finite"]
    if float(img.std()) < MIN_STD:
        return ["blank"]
    dx = np.abs(np.diff(img, axis=1)).mean()
    dy = np.abs(np.diff(img, axis=0)).mean()
    if float(dx + dy) / 2 > MAX_NEIGHBOUR_DIFF:
        return ["noise"]
    return []


class ClipScorer:
    """Prompt-image agreement: CLIP cosine similarity x 100. Higher is better."""

    def __init__(self, path: str = "models/clip", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(path, local_files_only=True)

    def score(self, prompt: str, img: np.ndarray) -> float:
        from PIL import Image

        pil = Image.fromarray((img * 255).round().astype("uint8"))
        batch = self.processor(text=[prompt], images=pil, return_tensors="pt", padding=True, truncation=True)
        with self.torch.no_grad():
            out = self.model(**batch.to(self.device))
        cos = self.torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)
        return float(cos.item() * 100)
