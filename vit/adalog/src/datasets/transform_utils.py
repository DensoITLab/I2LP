# taken from https://github.com/pytorch/vision/blob/main/references/classification/presets.py
import torch
from torchvision.transforms.functional import InterpolationMode


def get_module(use_v2):
    # We need a protected import to avoid the V2 warning in case just V1 is used
    if use_v2:
        import torchvision.transforms.v2

        return torchvision.transforms.v2
    else:
        import torchvision.transforms

        return torchvision.transforms


class ClassificationPresetEval:
    def __init__(
        self,
        *,
        crop_size,
        resize_size=256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        interpolation="bilinear",
        backend="pil",
        use_v2=False,
    ):
        interpolation = get_interpolation(interpolation)
        T = get_module(use_v2)
        transforms = []
        backend = backend.lower()
        if backend == "tensor":
            transforms.append(T.PILToTensor())
        elif backend != "pil":
            raise ValueError(f"backend can be 'tensor' or 'pil', but got {backend}")

        transforms += [
            T.Resize(resize_size, interpolation=interpolation, antialias=True),
            T.CenterCrop(crop_size),
        ]

        if backend == "pil":
            transforms.append(T.PILToTensor())

        transforms += [
            T.ToDtype(torch.float, scale=True) if use_v2 else T.ConvertImageDtype(torch.float),
            T.Normalize(mean=mean, std=std),
        ]

        if use_v2:
            transforms.append(T.ToPureTensor())

        self.transforms = T.Compose(transforms)

    def __call__(self, img):
        return self.transforms(img)


def get_interpolation(mode: str):
    if isinstance(mode, InterpolationMode):
        return mode
    if isinstance(mode, str):
        mode = mode.lower()
        if mode == "bilinear":
            return InterpolationMode.BILINEAR
        elif mode == "bicubic":
            return InterpolationMode.BICUBIC
        elif mode == "nearest":
            return InterpolationMode.NEAREST
        elif mode == "lanczos":
            return InterpolationMode.LANCZOS
        # Add other interpolation modes here as needed.
        else:
            raise ValueError(f"Unknown interpolation: {mode}")
    raise TypeError(f"Unsupported type: {type(mode)}")
