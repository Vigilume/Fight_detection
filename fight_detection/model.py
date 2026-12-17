import torch
from movinets import MoViNet
from movinets.config import _C

from .config import WEIGHTS_PATH, FIGHT_CLASS_ID


class FightModel:

    def __init__(self, weights_path=WEIGHTS_PATH, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = MoViNet(
            _C.MODEL.MoViNetA2,
            causal=False,
            pretrained=False,
            num_classes=2,
            tf_like=True
        )

        checkpoint = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, clip: torch.Tensor) -> float:
        clip = clip.to(self.device)

        with torch.autocast(
            device_type=self.device.type,
            enabled=self.device.type == "cuda"
        ):
            logits = self.model(clip)

        probabilities = torch.softmax(logits.float(), dim=1)

        return probabilities[0, FIGHT_CLASS_ID].item()