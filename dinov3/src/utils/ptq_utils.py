from ..quantizer import module_quantization as Q


def resolve_class(name: str, model_name=None):
    if name != "QModule":
        raise ValueError(f"Unexpected Table 4 bit selection target: {name}")
    return Q.QModule
