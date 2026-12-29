import torch
import torch.nn as nn


def create_dinov3_linear_input(tokens, num_prefix_tokens=1, use_avgpool=True):
    if tokens.ndim != 3:
        raise ValueError(f"Expected token tensor with shape [B, N, C], got {tuple(tokens.shape)}")

    cls_token = tokens[:, 0]
    output = [cls_token]

    if use_avgpool:
        patch_tokens = tokens[:, num_prefix_tokens:]
        if patch_tokens.numel() == 0:
            raise ValueError("No patch tokens were found after removing prefix tokens.")
        output.append(patch_tokens.mean(dim=1))

    return torch.cat(output, dim=-1).float()


class DINOv3LinearProbeModel(nn.Module):
    def __init__(self, backbone, num_classes=1000, use_avgpool=True):
        super().__init__()
        self.backbone = backbone
        self.use_avgpool = use_avgpool
        self.num_prefix_tokens = getattr(backbone, "num_prefix_tokens", 1)
        backbone_dim = getattr(backbone, "num_features", None)
        if backbone_dim is None:
            raise ValueError("Backbone is missing num_features, cannot build linear probe.")
        head_dim = backbone_dim * (2 if use_avgpool else 1)
        self.num_features = head_dim
        self.num_classes = num_classes
        self.head = nn.Linear(head_dim, num_classes)
        self.head.weight.data.normal_(mean=0.0, std=0.01)
        self.head.bias.data.zero_()

    def forward_features(self, x):
        tokens = self.backbone.forward_features(x)
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"Unsupported forward_features output type: {type(tokens)}")
        return create_dinov3_linear_input(
            tokens,
            num_prefix_tokens=self.num_prefix_tokens,
            use_avgpool=self.use_avgpool,
        )

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes):
        self.num_classes = num_classes
        self.head = nn.Linear(self.num_features, num_classes)
        self.head.weight.data.normal_(mean=0.0, std=0.01)
        self.head.bias.data.zero_()

    def forward(self, x):
        features = self.forward_features(x)
        return self.head(features)
