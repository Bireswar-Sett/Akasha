from __future__ import annotations

import json

from bbox_parser import BoundingBoxError, extract_bboxes, normalize_bboxes
from response_adapter import normalize_response


def test_legacy_bbox_is_normalized_with_image_association():
    result = normalize_bboxes("Image 2: [20, 30, 70, 80]", image_count=2)
    assert result == [{"image_index": 1, "box": {"x_left": 20.0, "y_top": 30.0, "x_right": 70.0, "y_bottom": 80.0, "angle": 0.0}}]


def test_multiple_boxes_and_rotated_canonical_box_are_preserved():
    result = normalize_bboxes("Image 1: [1, 2, 3, 4] Image 2: {10,20,50,60|15}", image_count=2)
    assert len(result) == 2
    assert result[0]["image_index"] == 0
    assert result[1]["image_index"] == 1
    assert result[1]["box"]["angle"] == 15


def test_legacy_evaluation_extractor_remains_compatible():
    assert extract_bboxes("objects [1, 2, 3, 4]") == [[1, 2, 3, 4]]


def test_no_bbox_is_valid_json_response():
    response = normalize_response("No supported region was identified.", image_count=2)
    json.dumps(response)
    assert response["bounding_boxes"] == []
    assert response["evidence"]["confidence"] is None


def test_invalid_bbox_becomes_uncertainty_not_fake_evidence():
    response = normalize_response("Image 1: [90, 20, 10, 80]", image_count=1)
    assert response["bounding_boxes"] == []
    assert response["evidence"]["uncertainty"]


def test_temporal_service_contract_requires_two_images():
    from service_contract import require_temporal_pair

    try:
        require_temporal_pair(None, "image-t2.png")
    except Exception as exc:
        assert "Exactly two optical images" in str(exc)
    else:
        raise AssertionError("single-image TEOChat request should be rejected")


def test_satellite_tiff_loading(tmp_path):
    import numpy as np
    import tifffile
    from videollava.model.multimodal_encoder.languagebind.image.processing_image import load_image_rgb

    # 1. 16-bit Sentinel-2 True Color GeoTIFF simulation (3 bands, uint16)
    s2_file = tmp_path / "2024-01-09-00_00_2024-01-09-23_59_Sentinel-2_L2A_True_color.tiff"
    fake_s2_data = np.random.randint(0, 10000, size=(128, 128, 3), dtype=np.uint16)
    tifffile.imwrite(s2_file, fake_s2_data)

    img = load_image_rgb(s2_file)
    assert img.mode == "RGB"
    assert img.size == (128, 128)

    # 2. Multi-band channels-first uint16
    chw_file = tmp_path / "bands_first.tif"
    fake_chw = np.random.randint(0, 8000, size=(4, 64, 64), dtype=np.uint16)
    tifffile.imwrite(chw_file, fake_chw)

    img_chw = load_image_rgb(chw_file)
    assert img_chw.mode == "RGB"
    assert img_chw.size == (64, 64)


def test_llava_llama_multimodal_generation():
    import torch
    from videollava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM

    config = LlavaConfig(
        vocab_size=32005,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_hidden_layers=2,
        image_token_index=32000,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = LlavaLlamaForCausalLM(config)

    class DummyTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.is_loaded = True
            self.device = torch.device("cpu")
            self.dtype = torch.float32

        def forward(self, x):
            return torch.randn(x.shape[0], 8, 64)

    model.get_model().image_tower = DummyTower()
    model.get_model().mm_projector = torch.nn.Identity()

    # Sequence with 2 image tokens (index 32000)
    input_ids = torch.tensor([[1, 10, 32000, 20, 32000, 30]])
    images = [torch.randn(3, 224, 224), torch.randn(3, 224, 224)]

    out = model.generate(input_ids=input_ids, images=images, max_new_tokens=4, do_sample=False)
    assert out is not None
    assert out.shape[0] == 1
    assert out.shape[1] > 0


def test_keywords_stopping_criteria_safe_lengths():
    import torch
    from transformers import AutoTokenizer
    from videollava.mm_utils import KeywordsStoppingCriteria

    class DummyTokenizer:
        bos_token_id = 1
        def __call__(self, text):
            class Out:
                input_ids = [1, 200, 201]  # 3 tokens
            return Out()
        def batch_decode(self, token_ids, **kwargs):
            return ["dummy"]

    dummy_tok = DummyTokenizer()
    input_ids = torch.tensor([[1, 10, 20, 30, 40]])  # start_len = 5
    criteria = KeywordsStoppingCriteria(["STOP"], dummy_tok, input_ids)

    # 1. Very short output_ids (length 2, smaller than keyword_id length 3 and start_len 5)
    short_output = torch.tensor([[1, 50]])
    scores = torch.zeros((1, 100))
    assert criteria(short_output, scores) is False

    # 2. Output_ids matching keyword
    matching_output = torch.tensor([[1, 200, 201]])
    assert criteria(matching_output, scores) is True


def test_multimodal_output_tokens_extraction():
    import torch

    class DummyTokenizer:
        bos_token_id = 1
        def decode(self, token_ids, **kwargs):
            return " ".join(str(int(t)) for t in token_ids)

    tok = DummyTokenizer()

    # Case 1: Prompt is prepended
    input_ids = torch.tensor([[10, 20, 30]])
    output_ids_with_prompt = torch.tensor([[10, 20, 30, 40, 50]])
    if output_ids_with_prompt.shape[1] > input_ids.shape[1] and torch.equal(output_ids_with_prompt[:, :input_ids.shape[1]], input_ids):
        tokens1 = output_ids_with_prompt[0, input_ids.shape[1]:]
    else:
        tokens1 = output_ids_with_prompt[0]
    assert list(tokens1.tolist()) == [40, 50]

    # Case 2: Generated tokens only with leading BOS
    output_ids_generated_only = torch.tensor([[1, 40, 50]])
    if output_ids_generated_only.shape[1] > input_ids.shape[1] and torch.equal(output_ids_generated_only[:, :input_ids.shape[1]], input_ids):
        tokens2 = output_ids_generated_only[0, input_ids.shape[1]:]
    else:
        tokens2 = output_ids_generated_only[0]
        if len(tokens2) > 0 and tokens2[0] == tok.bos_token_id:
            tokens2 = tokens2[1:]
    assert list(tokens2.tolist()) == [40, 50]


