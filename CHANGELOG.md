# Changelog

All notable changes to FameGrid Auto Color are documented here.

## 1.1.0 - 2026-08-01

- Replaced hard percentile endpoint stretching with continuous, endpoint-preserving curves.
- Preserved distinct shadow and highlight-tail values instead of flattening them to black or white.
- Capped the effective technical-curve blend at `1.0` to prevent over-strength extrapolation from creating clipping.
- Updated the FameGrid finishing preset to WB `9`, endpoint analysis `8.0`, auto saturation `0.25`, highlights `-0.20`, saturation `0.05`, and vibrance `0.25`.
- Added regression coverage for endpoint clipping and over-strength behavior.
- Added adaptive cast confidence so already-balanced images stay close to the input while major casts still receive full correction.
- Extended skin protection into white-balance analysis so skin-dominant frames are not mistaken for globally warm neutral surfaces.

## 1.0.0 - 2026-07-31

- Initial standalone ComfyUI release.
- Deterministic, per-image auto color curves.
- Robust shadow and highlight endpoint analysis.
- Likely-neutral midtone correction with confidence guards.
- Automatic contrast and conservative saturation normalization.
- Manual brightness, shadows, highlights, saturation, and vibrance controls.
- Optional skin-hue protection.
- Independent processing for every image in a batch.
- Float32 ComfyUI processing with alpha-channel preservation.
