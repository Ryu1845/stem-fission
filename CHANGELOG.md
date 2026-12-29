# Changelog

## Unreleased

- Kernels for x86 processors with AMX make separation on the CPU much faster. They are compiled on first use.
- The new quality setting `balanced` refines the estimates in 2 passes and barely overlaps the chunks.
- `v1-Large` defaults to `balanced` instead of `highest`, so its output changes. Use `--quality highest` for the previous
  output.
- `StemSeparator.overlap` can be a fraction.

## 1.0.0

First release. It contains the inference code and the weights of three models:

- `v1-Large` separates songs into vocals, drums, bass and everything else.
- `v1-Small` separates songs into the same stems. It is faster, but its quality is lower.
- `dereverb-v1-Large` removes the reverb from isolated vocals.
