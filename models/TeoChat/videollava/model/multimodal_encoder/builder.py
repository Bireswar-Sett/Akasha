import os

from .clip_encoder import CLIPVisionTower
from .languagebind import LanguageBindImageTower


def build_image_tower(image_tower_cfg, **kwargs):
    image_tower = getattr(
        image_tower_cfg,
        "mm_image_tower",
        getattr(image_tower_cfg, "image_tower", None),
    )
    cache_dir = getattr(image_tower_cfg, "cache_dir", "./cache_dir")

    if image_tower is None:
        raise ValueError("No image tower was configured.")

    if (
        os.path.exists(image_tower)
        or image_tower.startswith("openai")
        or image_tower.startswith("laion")
    ):
        return CLIPVisionTower(image_tower, args=image_tower_cfg, **kwargs)

    if image_tower.endswith("LanguageBind_Image"):
        return LanguageBindImageTower(
            image_tower,
            args=image_tower_cfg,
            cache_dir=cache_dir,
            **kwargs,
        )

    raise ValueError(f"Unknown image tower: {image_tower}")
