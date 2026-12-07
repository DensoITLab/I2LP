# I2LP · NeurIPS 2026

**Iterative ILP with Update-Size Control for Reducing Surrogate–Task Mismatch in Bit-Width Selection**

Shinya Gongyo<sup>1</sup>, Ryosuke Ogasawara<sup>1</sup>, Tatsuya Moe<sup>1</sup>, Masafumi Mori<sup>2</sup>, Yusuke Sekikawa<sup>1</sup>, and Mitsuru Ambai<sup>1</sup>

<sup>1</sup> DENSO IT Laboratory · <sup>2</sup> DENSO Corporation

[Project Page](https://densoitlab.github.io/I2LP/) | [Paper](https://openreview.net/pdf?id=X9Qr7zejV9)

## Overview

**Surrogate optimum ≠ task optimum.**

Optimizing a layer-wise additive surrogate does not necessarily lead to an optimal bit allocation for the network-level task.

I2LP addresses this mismatch by controlling the number of layers whose bit-widths can change in each ILP update. It iteratively generates candidates with different update sizes and selects improvements based on the actual network-level task loss.

The reconstruction-aware variant, recI2LP, further integrates reconstruction into the bit selection process.

## Code Availability

The project page is now available. The implementation, experiment configurations, and reproduction instructions will be added to this repository when released.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{gongyo2026i2lp,
  title     = {Iterative ILP with Update-Size Control for Reducing
               Surrogate--Task Mismatch in Bit-Width Selection},
  author    = {Gongyo, Shinya and Ogasawara, Ryosuke and Moe, Tatsuya
               and Mori, Masafumi and Sekikawa, Yusuke and Ambai, Mitsuru},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

The license for the implementation will be specified upon release.
