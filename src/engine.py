import torch
import open_clip
from PIL import Image


def get_device() -> str:
    """Select the best available compute device (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class VisionLanguageEngine:
    """OpenCLIP-based vision-language feature extractor and zero-shot classifier."""

    def __init__(
        self,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str | None = None,
    ):
        self.device = device or get_device()
        self.model_name = model_name
        self.pretrained = pretrained
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def extract_image_features(self, image: Image.Image) -> torch.Tensor:
        """Extract L2-normalized CLIP visual embedding for a single PIL image."""
        rgb_image = image.convert("RGB")
        tensor_img = self.preprocess(rgb_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(tensor_img)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def extract_batch_image_features(self, images: list[Image.Image]) -> torch.Tensor:
        """Extract L2-normalized CLIP visual embeddings for a batch of PIL images."""
        if not images:
            return torch.empty((0, 0), device=self.device)
        tensors = torch.stack([self.preprocess(img.convert("RGB")) for img in images]).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(tensors)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def encode_texts(self, prompts: list[str]) -> torch.Tensor:
        """Encode and L2-normalize a list of text prompts."""
        text_tokens = self.tokenizer(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    @staticmethod
    def format_prompts(
        class_names: list[str], prompt_template: str = "a photo of a {label}"
    ) -> list[str]:
        """Format class names using a template supporting `{label}` or `{}`."""
        prompts = []
        for name in class_names:
            if "{label}" in prompt_template:
                prompts.append(prompt_template.format(label=name))
            elif "{}" in prompt_template:
                prompts.append(prompt_template.format(name))
            else:
                prompts.append(f"{prompt_template.strip()} {name}".strip())
        return prompts

    def zero_shot_classify(
        self,
        image: Image.Image,
        class_names: list[str],
        prompt_template: str = "a photo of a {label}",
    ) -> tuple[str, dict[str, float]]:
        """Run zero-shot vision-language classification and return top class and probabilities."""
        prompts = self.format_prompts(class_names, prompt_template)
        image_features = self.extract_image_features(image)
        text_features = self.encode_texts(prompts)

        with torch.no_grad():
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]

        scores = {c: float(prob) for c, prob in zip(class_names, similarity.tolist())}
        top_prediction = class_names[int(similarity.argmax().item())]
        return top_prediction, scores
