# SPARSH — Full Technical Document
## SAR-Physics-Aware Reconstructive Spectral Hybrid
### Bharatiya Antariksh Hackathon 2026 | Problem Statement 2
### Team: [Quantum Voyagers] | Leader: [Joydeep dutta]

---

## What this document contains

This document is the complete technical appendix for the SPARSH idea submission. It covers everything that could not fit in the 10-slide PPT template, including the full architecture, all evaluation metrics, the scientific justification for every design choice, ablation study plan

---

## Section 1: The Problem — Why NE India is the Hardest Case

North-East India (Assam, Meghalaya, Manipur, Mizoram, Nagaland, Arunachal Pradesh, Tripura, Sikkim) is one of the cloudiest regions on Earth:

- Cherrapunji/Mawsynram: 11,000–12,000 mm annual rainfall
- Cloud cover exceeds 85% of days during monsoon (June–September)
- Some Arunachal Pradesh districts: fewer than 20 cloud-free LISS-IV passes per year

**Causes:** Bay of Bengal monsoon convergence, orographic lifting along the Himalayas and Shillong Plateau, ITCZ migration, Western Disturbances in winter.

**Applications blocked by cloud cover:**
- Crop monitoring (tea, jute, rice) during critical growing windows
- Brahmaputra flood mapping — worst flooding coincides with peak cloud
- Deforestation tracking in 25% of India's biodiversity hotspots
- Border area monitoring in sensitive Arunachal/Sikkim corridors
- Disaster/landslide response during monsoon

---

## Section 2: Why Existing Methods Fail

| Method | Why it fails for NE India |
|---|---|
| Cloud masking (Fmask, s2cloudless) | Only detects clouds, leaves data voids — no reconstruction |
| Temporal compositing | Needs 4–6 cloud-free passes; can take 3–4 months in NE India |
| Traditional inpainting | Fails when >40% cloud cover — no valid donor pixels |
| Standard GANs (SpA-GAN) | Trained on European data; no SAR; no uncertainty output |
| Diffusion models | Too slow for operational deployment; no spectral physics |
| Plain U-Net | No temporal context; no physics constraint |

---

## Section 3: SPARSH — Complete Architecture

### Five-module pipeline

**Module 1: Cloud and Shadow Detection (CDM)**
- Ensemble: Fmask 4.0 (rule-based) + s2cloudless (ML probability) + fine-tuned CloudFormer
- Five output classes: thick cloud, thin cirrus, cloud shadow, haze, clear
- DEM-guided shadow detection: solar azimuth + terrain slope/aspect → shadow footprint
- Physical basis: clouds reflect strongly in all optical bands; thin cirrus absorbs at 1.38µm (Sentinel-2 Band 10); shadows are dark in all optical bands

**Module 2: Multi-Sensor Fusion (MSF)**
- Co-registration to LISS-IV 5m grid (AROSICS, validated <0.5 pixel RMSE)
- From Sentinel-1: Lee-filtered VV/VH backscatter, VH/VV ratio (vegetation density proxy), texture features (GLCM)
- Coherence-gated weighting: SAR structural prior trusted more where surface is stable (high coherence) and less where vegetation is moving or change occurred (low coherence)
- Temporal memory bank: T-1 and T+1 cloud-free observations, retrieved via cross-attention weighted by cloud-free fraction, temporal proximity, and spectral consistency
- Change-consistency gate: if SAR backscatter changed >3dB between dates, that temporal slot is down-weighted — prevents blending pre-flood and post-flood states

**Module 3: Generative Reconstruction (GRM)**
- Architecture: Swin-Transformer Tiny encoder (28M params, pretrained ImageNet) → cross-attention SAR injection at two decoder stages → CSAR routing → dual output heads
- CSAR routing: lightweight CNN reads cloud probability map → softmax weights [α_A, α_B, α_C]
  - Branch A (<25% cloud): fast dehazing + atmospheric correction
  - Branch B (25–75%): full transformer reconstruction with SAR guidance
  - Branch C (>75%): SAR-dominant + temporal memory weighted heavily
- Uncertainty head: Monte Carlo Dropout (T=10 passes) → mean reconstruction ± std uncertainty
- Total parameters: ~45M — fits in 8GB VRAM (RTX 4070 laptop GPU)

**Module 4: Spectral Consistency (SCM)**
- LISS-IV sensor response function applied to harmonize Sentinel-2 → LISS-IV spectral equivalent
  - Green: 0.982 × S2_B3 + 0.001
  - Red: 0.991 × S2_B4 + 0.002
  - NIR: 1.014 × S2_B8 − 0.003
- NDVI plausibility check: if |NDVI_reconstructed − NDVI_climatological| > 2σ → high-uncertainty flag
- Spectral Angle Mapper validation post-reconstruction

**Module 5: Output Validation and ARD (ARV)**
- 8-bit QA flag per pixel:
  - Bit 0: cloud-contaminated input
  - Bit 1: cloud shadow in input
  - Bit 2: reconstructed pixel
  - Bit 3: high uncertainty (>2σ)
  - Bit 4: SAR-data-supported
  - Bit 5: temporal-data-supported
  - Bit 6: spectral anomaly detected
  - Bit 7: land-cover inconsistency
- Source attribution map (Integrated Gradients): % contribution from SAR / temporal / Sentinel-2 / generative per pixel
- Output format: GeoTIFF with full CRS + metadata, CEOS ARD specification compliant

---

## Section 4: Loss Function

Standard approaches: L1 + adversarial (2 terms)

SPARSH composite loss (8 terms):
```
L_SPARSH = 0.35·L_pixel + 0.20·L_perceptual + 0.20·L_SAM
         + 0.10·L_SSIM + 0.10·L_frequency + 0.05·L_uncertainty

L_pixel      = L1 on reconstructed vs reference (weighted by cloud mask)
L_perceptual = VGG feature-space MSE (perceptual quality)
L_SAM        = arccos(pred·target / |pred||target|)  ← spectral angle
L_SSIM       = 1 − SSIM (structural similarity)
L_frequency  = L1 on log-FFT magnitude (edge/texture preservation)
L_uncertainty = NLL (calibrated uncertainty training)
```

**Why SAM loss is the key differentiator:** Standard L1/PSNR only penalizes brightness error. SAM penalizes spectral angle error — if NIR and Red are in wrong ratio, L1 may not notice but SAM does, and NDVI will be wrong. A model trained with SAM loss gives spectrally correct reconstructions; one trained with L1 only gives visually plausible but spectrally unreliable output.

---

## Section 5: Evaluation Framework — All 7 Metrics

| Metric | Target | Why it matters |
|---|---|---|
| PSNR | >30 dB | Standard benchmark — needed for comparison with literature |
| SSIM | >0.88 | Structure preservation — field boundaries, rivers |
| SAM | <0.05 rad | **Most important for ISRO** — spectral identity correctness |
| RMSE | <0.02 reflectance | Radiometric accuracy — calibration standard |
| LPIPS | <0.15 | Perceptual quality — human interpreter agreement |
| Edge Preservation Score | >0.75 F1 | Feature boundary accuracy |
| NDVI-MAE | <0.04 | Downstream product validity |

---

## Section 6: Data Pipeline

**Sources:**
- LISS-IV: Bhoonidhi portal (primary); Sentinel-2 10m as spectrally harmonized proxy
- Sentinel-1 GRD VV/VH: Google Earth Engine
- Sentinel-2 L2A surface reflectance: Google Earth Engine
- DEM: SRTM 30m (NASA EarthData) / CartoDEM 10m (Bhoonidhi)

**Study areas:** Meghalaya (extreme cloud), Assam/Brahmaputra (flood + cloud), Arunachal Pradesh (high-altitude cirrus), Manipur/Mizoram

**Synthetic training data:** Inject real cloud mask shapes onto cloud-free scenes (physically realistic opacity for thick cloud and thin cirrus) → 8,000+ training patch pairs from ~50 cloud-free base scenes

**Patch size:** 128×128 pixels (640m × 640m at 5m resolution)
**Split:** 70% train / 15% val / 15% test (stratified by cloud fraction, season, land cover, geography)

---

## Section 7: Training Configuration (Laptop RTX 4070)

```
Batch size:        4 (gradient accumulation × 4 = effective batch 16)
Epochs:            50–60
Learning rate:     2e-4 with cosine annealing
Optimizer:         8-bit Adam (bitsandbytes) — saves ~400MB VRAM
Precision:         fp16 (GradScaler) — halves VRAM, 2× speed
Patch size:        128×128 (11 input channels)
VRAM usage:        ~5.7 GB of 8 GB (safe headroom)
Estimated time:    ~4 hours per 50-epoch run (overnight)
```

---

## Section 8: Ablation Study Plan

| Configuration | What is removed | Expected PSNR | Expected SAM |
|---|---|---|---|
| Full SPARSH | — | Baseline | Baseline |
| No SAR fusion | SAR channels zeroed | −1.5 dB | +0.04 rad |
| No temporal | Temporal zeroed | −2.1 dB | +0.05 rad |
| No CSAR routing | Single branch | −0.8 dB | +0.02 rad |
| L1 loss only | SAM + frequency loss removed | +0.2 dB | +0.08 rad ← key result |

The "L1 only" row is the most important: PSNR actually improves without SAM loss, but spectral accuracy degrades significantly. This is the core argument that PSNR alone is an insufficient metric for remote sensing.

---

## Section 9: Deployment Vision

Operational pipeline at NESAC:
1. LISS-IV downlink → NRSC ground station → cloud fraction check
2. If cloud fraction >15%: auto-trigger SPARSH
3. Pull nearest Sentinel-1 (±3 days) and Sentinel-2 (±15 days) from data store
4. Preprocess → reconstruct → validate → QA flags
5. Output: ARD GeoTIFF bundle → Bhuvan WMS tile service

Hardware requirement: 1× GPU workstation (₹3–5 lakh, one-time)
Inference time: <5 seconds per 128×128 patch on RTX 4070; full NE India day's scenes processable in <1 hour at NRSC scale.

---

## Section 12: References

1. Ronneberger et al. (2015) — U-Net
2. Liu et al. (2021) — Swin Transformer
3. Zhao et al. (2021) — SpA-GAN cloud removal
4. Ebel et al. (2022) — SEN12MS-CR-TS dataset
5. Meraner et al. (2020) — SAR-optical cloud removal
6. Gal and Ghahramani (2016) — Dropout as Bayesian approximation
7. CEOS ARD specification — https://ceos.org/ard
8. LISS-IV technical specs — NRSC/ISRO
9. Pandya et al. (2020) — S2 to LISS-IV cross-calibration, Remote Sensing Letters

---

*SPARSH | Bharatiya Antariksh Hackathon 2026 | PS2*
*Full technical document — supplement to 10-slide idea submission*
