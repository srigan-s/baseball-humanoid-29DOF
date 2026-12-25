# Model provenance

Source: https://github.com/google-deepmind/mujoco_menagerie
Pinned revision: `0b8773ab17a2472e819ac366cd9f73d4df352435`.
Obtained via sparse Git checkout; `unitree_g1/` copied byte-for-byte.
Primary model: `unitree_g1/g1.xml`, included by `scene.xml` (29 DOF, rubber hands).
This is not the articulated-hand, MJX or mjlab variant.
The complete upstream G1 directory is retained, including README, changelog and
BSD-3-Clause LICENSE. Menagerie root LICENSE/README are also retained.
See `vendor_manifest.json` for per-file SHA-256 integrity checks.

The model is authored by its upstream contributors and derived from Unitree's
public description. No private Nimble challenge code or assets are included.
Our original Python adapters and experiments are separate from the vendored files.
Runtime variants are generated from this pinned source; vendor files are never edited.
