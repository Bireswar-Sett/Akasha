import torch
from torch import nn
from transformers import AutoConfig

from .image.configuration_image import LanguageBindImageConfig
from .image.modeling_image import LanguageBindImage
from .image.tokenization_image import LanguageBindImageTokenizer
from .image.processing_image import LanguageBindImageProcessor

config_dict = {
    "image": LanguageBindImageConfig,
}

model_dict = {
    "image": LanguageBindImage,
}

transform_dict = {
    "image": LanguageBindImageProcessor,
}


class LanguageBindImageTower(nn.Module):
    """LanguageBind image encoder used by TEOChat.

    The original project also contains audio, depth, thermal, and video
    encoders. TEOChat inference in this Space feeds temporal frames as a
    sequence of individual images, so those extra modalities are not needed.
    """

    def __init__(self, image_tower, args, delay_load=False, cache_dir="./cache_dir"):
        super().__init__()

        self.is_loaded = False
        self.image_tower_name = image_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, "mm_vision_select_feature", "patch")
        self.cache_dir = cache_dir

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = LanguageBindImageConfig.from_pretrained(
                self.image_tower_name, cache_dir=self.cache_dir
            )

    def load_model(self):
        model = LanguageBindImage.from_pretrained(
            self.image_tower_name, cache_dir=self.cache_dir
        )
        self.image_tower = model.vision_model
        self.image_tower.requires_grad_(False)
        self.image_processor = LanguageBindImageProcessor(model.config)
        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            return image_features[:, 1:]
        if self.select_feature == "cls_patch":
            return image_features
        raise ValueError(f"Unexpected select feature: {self.select_feature}")

    @torch.no_grad()
    def forward(self, images):
        if isinstance(images, list):
            image_features = []
            for image in images:
                output = self.image_tower(
                    image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                    output_hidden_states=True,
                )
                image_features.append(self.feature_select(output).to(image.dtype))
            return image_features

        output = self.image_tower(
            images.to(device=self.device, dtype=self.dtype),
            output_hidden_states=True,
        )
        return self.feature_select(output).to(images.dtype)

    @property
    def dummy_feature(self):
        return torch.zeros(
            1, self.hidden_size, device=self.device, dtype=self.dtype
        )

    @property
    def dtype(self):
        return self.image_tower.embeddings.class_embedding.dtype

    @property
    def device(self):
        return self.image_tower.embeddings.class_embedding.device

    @property
    def config(self):
        return self.image_tower.config if self.is_loaded else self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2
