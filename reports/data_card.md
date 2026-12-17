# Data Card — TuSimple Lane Line Segmentation Dataset

- **Source / Provenance:** TuSimple Lane Detection (`train_set` + `test_set`, daytime highway dashcam recordings).
- **License / Usage:** Repository code is Apache 2.0; raw image frames are intended for academic research, benchmarking, and prototyping.
- **Raw & Curated Sample Counts:** Scanned `6,408` labeled frames (`3,626` train + `2,782` test); after quality/blur filtering and `pHash` deduplication, `5,582` unique clean frames remained; selected **`5,580`** frames with an exact **1:1:1** lighting/shadow balance (`Shadowed / Partial Shadow: 1,860`, `Normal Lighting: 1,860`, `High Brightness: 1,860`).
- **Quality & Deduplication Summary:** Missing labels (`0`), corrupt frames (`0`), blurry frames (`0`), `pHash` near-duplicates removed (`826`).
- **Privacy Protection:** OpenCV Haar Cascade face/license-plate detection followed by Gaussian Blur anonymization (`11` frames processed, `11` face boxes anonymized).
- **Class Imbalance:** Background `95.77%` | Lane `4.23%` (imbalance ratio `22.6:1`).
- **Mask Generation & Scaling:** Drawn from point coordinates at `1280x720` (`thickness=16px`) and resized to `512x256` (`INTER_LINEAR` for images, `INTER_NEAREST` for binary `{0, 1}` masks).
- **Group-Safe Split:** Sequence-grouped (`group_id`, 60-second timestamp blocks / 600-frame blocks) `70%` Train (`3,908`) / `15%` Validation (`838`) / `15%` Locked Test (`834`), zero group or clip overlap, Manifest SHA-256: `626b332ac34eb190`.
- **Known Limitations:** Primarily covers daytime highway scenarios; night driving, heavy rain/snow, and urban intersections are out of scope.
