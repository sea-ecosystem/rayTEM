# Bloch optical handoff

A wave is a Signal: operate on it directly, or read its samples with `.data`
(`.data[...]` evaluates the lazy view). Do not add a helper for this (Eric,
2026-12-28). Torch tensors keep their complex dtype/device. Only seashells imports sea-eco;
Collins/waveoptics access its backend through that seam. Metadata/frame geometry
remains CPU NumPy. Tensor FFT/detector results agree with the established NumPy
Collins path; rotated mixed cubic interpolation is intentionally unsupported.

The column owns ray maps, sea-scatter owns channel coherence/energy labels.
Independent channels are measured incoherently after optical propagation.

## Provenance

- Source: seashells.py, collins.py, waveoptics.py; assemblies.py provenance save compatibility.
- Tests: test_wave_signals_as_arrays.py, test_collins_backend.py, test_collins_wave.py; existing JSON/SEA round-trip tests.
- Public guide: docs/wave-optics-sampling.md.
