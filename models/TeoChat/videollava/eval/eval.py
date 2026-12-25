from videollava.model.builder import load_pretrained_model
from videollava.mm_utils import get_model_name_from_path
from videollava.utils import disable_torch_init


def load_model(
    model_path,
    model_base=None,
    load_8bit=False,
    load_4bit=False,
    quantization=None,
    cache_dir=None,
    device="cuda",
):
    """Load TEOChat for Space inference.

    TEOChat represents temporal imagery as a sequence of image tensors.
    Its original repository also defines a video tower, but that tower is
    not needed for this inference path and adds several legacy dependencies.
    """

    if device != "cuda":
        raise RuntimeError(
            "This Space is GPU-only. Use a CUDA device for TEOChat inference."
        )

    disable_torch_init()
    model_name = get_model_name_from_path(model_path)

    tokenizer, model, processor, _ = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
        model_name=model_name,
        load_4bit=load_4bit,
        load_8bit=load_8bit,
        quantization=quantization,
        device=device,
        cache_dir=cache_dir,
        disable_video_tower=True,
    )

    image_processor = processor.get("image")
    if image_processor is None:
        raise RuntimeError("TEOChat image processor failed to initialize.")

    return tokenizer, model, image_processor
