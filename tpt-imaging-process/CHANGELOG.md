# Changelog

All notable changes to `tpt-imaging-process` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate
uses [Semantic Versioning](https://semver.org/) once it reaches 0.1.0.

## [Unreleased]

### Added

- N-dimensional separable convolution, with `gaussian_smooth` for per-axis sigma.
- `mean_filter` and `median_filter` with a radius and a border policy.
- `gradient_magnitude` and `laplacian` returning `f64` images.
- Binary and grayscale morphology: `erode`, `dilate`, `open`, and `close`, with
  box or ball structuring elements.
- `label_components` for connected-component labelling and `fill_holes` for
  hole filling.
- `distance_transform` for distances to the foreground, respecting voxel spacing.
- `threshold` (binary mask), `otsu_threshold` (Otsu's method), and `rescale`
  (linear intensity mapping).
- `pad` for padding an image with a border policy.
