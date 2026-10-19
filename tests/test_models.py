import pytest
import torch

from brain_mri_seg.data import normalization
from brain_mri_seg.gradcam import GradCAM
from brain_mri_seg.models import build_model, get_target_layer, load_checkpoint, save_checkpoint

ARCHS = ["AttentionUnet", "TransUNet", "UNETR"]


@pytest.fixture
def arch_cfg(cfg, request):
    cfg["model"]["arch"] = request.param
    cfg["data"]["img_size"] = 64  # the ViT position embeddings are built for this size (4 x 4 patches)
    return cfg


@pytest.mark.parametrize("arch_cfg", ARCHS, indirect=True)
@pytest.mark.parametrize("context", [0, 1])
def test_forward_backward(arch_cfg, context):
    arch_cfg["data"]["context_slices"] = context
    model = build_model(arch_cfg, pretrained=False)
    logits = model(torch.rand(2, 3 * (2 * context + 1), 64, 64))
    assert logits.shape == (2, 1, 64, 64)
    logits.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("arch_cfg", ARCHS, indirect=True)
def test_checkpoint_round_trip(arch_cfg, tmp_path):
    model = build_model(arch_cfg, pretrained=False).eval()
    x = torch.rand(1, 3, 64, 64)
    save_checkpoint(tmp_path / "m.pth", model, arch_cfg, epoch=1, metrics={})
    loaded, loaded_cfg = load_checkpoint(tmp_path / "m.pth")
    assert loaded_cfg["model"]["arch"] == arch_cfg["model"]["arch"]
    torch.testing.assert_close(loaded(x), model(x))


@pytest.mark.parametrize("arch_cfg", ARCHS, indirect=True)
def test_gradcam_default_layer(arch_cfg):
    model = build_model(arch_cfg, pretrained=False).eval()
    with GradCAM(model, get_target_layer(model)) as cam:
        heatmap, prob = cam(torch.rand(3, 64, 64))
    assert heatmap.shape == prob.shape == (64, 64)
    assert heatmap.min() >= 0 and heatmap.max() <= 1


@pytest.mark.parametrize("arch_cfg", ["TransUNet", "UNETR"], indirect=True)
def test_vit_models_use_the_timm_normalisation(arch_cfg):
    arch_cfg["model"]["encoder_weights"] = "imagenet"
    arch_cfg["data"]["context_slices"] = 1
    assert normalization(arch_cfg) == ((0.5,) * 9, (0.5,) * 9)
