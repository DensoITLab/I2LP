# I2LP · NeurIPS 2026

**Iterative ILP with Update-Size Control for Reducing Surrogate–Task Mismatch in Bit-Width Selection**

Shinya Gongyo<sup>1</sup>, Ryosuke Ogasawara<sup>1</sup>, Tatsuya Moe<sup>1</sup>, Masafumi Mori<sup>2</sup>, Yusuke Sekikawa<sup>1</sup>, and Mitsuru Ambai<sup>1</sup>

<sup>1</sup> DENSO IT Laboratory · <sup>2</sup> DENSO Corporation

I2LP iteratively refines mixed-precision bit allocations by generating update-size-constrained ILP candidates and accepting improvements evaluated with the network-level task loss. The reconstruction-aware variant, recI2LP, incorporates reconstruction into bit selection.

## Availability

This repository currently contains the project page in `docs/`. Implementation, experiment configurations, and reproduction instructions will be added here when released.

## Project page

The page uses plain HTML, CSS, and JavaScript with local assets. No build or external dependencies are required. Configure GitHub Pages to publish `main` → `/docs`.

See `SETUP_ja.md` for setup and editing instructions. Source and metadata review notes are in `SOURCE_NOTES.md`.

## Citation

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

The license for the implementation will be specified before its release.
