# Risk Register — Lane Line Segmentation

| ID | Risk Domain | Risk Description | Likelihood | Impact | Mitigation Control | Residual Risk |
|---|---|---|---:|---:|---|---|
| R01 | Safety / Harm | High false negatives (missed lanes) under strong shadows or faded paint | 3 | 5 | `BCEDiceLoss(pos_weight=4.0)` + `RandomShadow` augmentation + ADAS cost-aware threshold (`0.70`) | Medium |
| R02 | Safety / Harm | Sharp cast-shadow edges falsely detected as lane lines (FP) | 4 | 4 | Multi-scale LBP texture baseline & U-Net-small contextual encoder-decoder | Low |
| R03 | Privacy | Faces or license plates appearing in road frames | 3 | 4 | OpenCV Haar Cascade detection + Gaussian Blur anonymization in preprocessing | Low |
| R04 | Experimental Validity | Frames from the same driving sequence leaking across train/val/test splits | 4 | 5 | 60s-block `group_id` `GroupShuffleSplit` + zero-overlap `assert` checks | Low |
| R05 | Domain Drift | Performance degradation under night, rain, or different camera mounting angles | 4 | 4 | Brightness/blur monitoring, hood crop calibration, and out-of-scope documentation | Medium |
