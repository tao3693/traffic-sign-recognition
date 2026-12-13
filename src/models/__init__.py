from src.models.cnn import build_cnn
from src.utils import NUM_CLASSES


def build_model(cfg: dict):
    if cfg["model"] == "cnn":
        return build_cnn(NUM_CLASSES, cfg.get("cnn_variant", "improved"),
                         cfg.get("dropout", 0.3), cfg.get("img_size", 48),
                         bn=cfg.get("cnn_bn", True), head=cfg.get("cnn_head", "gap"),
                         activation=cfg.get("cnn_activation", "relu"))
    if cfg["model"] == "myresnet":
        from src.models.my_resnet import MyResNet
        return MyResNet(NUM_CLASSES,
                        widths=tuple(cfg.get("resnet_widths", (32, 64, 128))),
                        blocks=tuple(cfg.get("resnet_blocks", (2, 2, 2))),
                        residual=cfg.get("residual", True),
                        imagenet_stem=cfg.get("imagenet_stem", False))
    raise ValueError(f"Unknown model: {cfg['model']}")


def get_gradcam_layer(model, cfg: dict = None):
    """Layer whose activations / gradients Grad-CAM uses.

    Every model exposes a `gradcam_layer` property: the output of its last convolutional
    stage, before the final pooling. For a 48x48 input this is 12x12 in the improved CNN and
    in MyResNet, 8x8 in the Week 8 baseline CNN, and 3x3 (3 stages) or 2x2 (4 stages) in MyResNet with
    imagenet_stem=True.
    `cfg` is not used; it is kept so that older calls still work.
    Grad-CAM method: https://arxiv.org/abs/1610.02391
    """
    return model.gradcam_layer
