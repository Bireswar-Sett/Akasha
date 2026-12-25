import torch
from PIL import Image
from torchvision import transforms

OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)

def make_list_of_images(x):
    if not isinstance(x, list):
        return [x]
    return x

def get_image_transform(config):
    config = config.vision_config
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)  # assume image
        ]
    )
    return transform


import numpy as np


def _convert_array_to_rgb_image(arr: np.ndarray) -> Image.Image:
    """Convert arbitrary satellite arrays (multi-band, 16-bit, float) to 8-bit RGB PIL Image."""
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3:
        # Check if channels-first: (C, H, W) where C in (1, 3, 4) and H, W > 4
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] > 3:
            # Take first 3 channels (RGB)
            arr = arr[:, :, :3]
        elif arr.shape[-1] == 2:
            arr = np.pad(arr, ((0, 0), (0, 0), (0, 1)), mode="edge")
    elif arr.ndim > 3:
        arr = arr[0]
        return _convert_array_to_rgb_image(arr)

    if arr.dtype == np.uint8:
        return Image.fromarray(arr, mode="RGB")

    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)

    # Scaling for Sentinel-2 / Landsat reflectance or high bit-depth:
    p2 = float(np.percentile(arr, 2)) if arr.size > 0 else 0.0
    p98 = float(np.percentile(arr, 98)) if arr.size > 0 else 1.0

    if p98 > p2:
        arr = (arr - p2) / (p98 - p2)
    else:
        max_val = float(arr.max())
        if max_val > 0:
            arr = arr / max_val

    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def load_image_rgb(image_input) -> Image.Image:
    """Safely load any image format (including Sentinel-2 GeoTIFF / BigTIFF / 16-bit) to RGB."""
    if isinstance(image_input, Image.Image):
        if image_input.mode != "RGB":
            return image_input.convert("RGB")
        return image_input

    if isinstance(image_input, np.ndarray):
        return _convert_array_to_rgb_image(image_input)

    image_path = str(image_input)

    # Allow large satellite images without DecompressionBombError
    Image.MAX_IMAGE_PIXELS = None

    pil_error = None
    try:
        img = Image.open(image_path)
        img.load()
        if img.mode == "RGB":
            return img
        elif img.mode in ("I;16", "I", "F"):
            arr = np.array(img)
            return _convert_array_to_rgb_image(arr)
        else:
            return img.convert("RGB")
    except Exception as exc:
        pil_error = exc

    # Fallback to tifffile (robust GeoTIFF, BigTIFF, tiled Sentinel-2 images)
    try:
        import tifffile
        arr = tifffile.imread(image_path)
        return _convert_array_to_rgb_image(arr)
    except Exception:
        pass

    # Fallback to imageio
    try:
        import imageio.v3 as iio
        arr = iio.imread(image_path)
        return _convert_array_to_rgb_image(arr)
    except Exception:
        pass

    raise ValueError(
        f"Unable to read satellite image from '{image_path}'. "
        f"Pillow error: {pil_error}"
    )


def load_and_transform_image(image_path, transform):
    image = load_image_rgb(image_path)
    image_outputs = transform(image)
    return image_outputs

class LanguageBindImageProcessor:
    """Minimal image processor used by the legacy TEOChat LanguageBind tower.

    This intentionally does not inherit from Transformers' ProcessorMixin.
    Recent Transformers releases require ProcessorMixin subclasses to declare
    and receive their tokenizer/processor components during initialization,
    while this legacy TEOChat path only needs image preprocessing. Keeping this
    class standalone preserves the original TEOChat API (``preprocess`` /
    ``__call__``) without triggering the ProcessorMixin constructor validation.
    """

    def __init__(self, config, tokenizer=None, **kwargs):
        self.config = config
        self.transform = get_image_transform(config)
        self.image_processor = load_and_transform_image
        self.tokenizer = tokenizer
        self.image_mean = OPENAI_DATASET_MEAN
        self.crop_size = {'height': 224, 'width': 224}

    def __call__(self, images=None, text=None, context_length=77, return_tensors=None, **kwargs):
        if text is None and images is None:
            raise ValueError("You have to specify either text or images. Both cannot be none.")

        if text is not None:
            encoding = self.tokenizer(text, max_length=context_length, padding='max_length',
                                      truncation=True, return_tensors=return_tensors, **kwargs)

        if images is not None:
            images = make_list_of_images(images)
            image_features = [self.image_processor(image, self.transform) for image in images]
            image_features = torch.stack(image_features)

        if text is not None and images is not None:
            encoding["pixel_values"] = image_features
            return encoding
        elif text is not None:
            return encoding
        else:
            return {"pixel_values": image_features}

    def preprocess(self, images, return_tensors):
        return self.__call__(images=images, return_tensors=return_tensors)

    def batch_decode(self, skip_special_tokens=True, *args, **kwargs):
        """
        This method forwards all its arguments to CLIPTokenizerFast's [`~PreTrainedTokenizer.batch_decode`]. Please
        refer to the docstring of this method for more information.
        """
        return self.tokenizer.batch_decode(*args, skip_special_tokens=skip_special_tokens, **kwargs)

    def decode(self, skip_special_tokens=True, *args, **kwargs):
        """
        This method forwards all its arguments to CLIPTokenizerFast's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.
        """
        return self.tokenizer.decode(*args, skip_special_tokens=skip_special_tokens, **kwargs)
