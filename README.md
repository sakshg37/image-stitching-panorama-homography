# Image Stitching and Panorama Generation using Homography Estimation

## Summary
This project implements image stitching and panorama generation with PyTorch and Kornia. It combines feature extraction, descriptor matching, homography estimation, RANSAC-style robust alignment, geometric warping, and soft blending to produce stitched outputs from overlapping image sets.
The main implementation is contained in `src/stitching.py`, with `src/task1.py` and `src/task2.py` provided as runnable scripts for reproducing the background stitching and panorama outputs.

## Problem Statement
The goal is to align partially overlapping images and merge them into a single coherent output. For the background-stitching case, the images include moving foreground regions, so the pipeline must preserve the dominant scene while tolerating minor ghosting. For the panorama case, the system builds a wider mosaic from multiple views captured along a shared scene.

## Features
- Background stitching from two images with moving foreground regions
- Multi-image panorama generation
- Feature extraction and matching
- Pairwise overlap score computation
- Homography estimation using DLT/RANSAC-style robust fitting
- Image warping and soft blending

## Methodology
1. Preprocess input images and resize them to a common working resolution.
2. Extract local features and descriptors with SIFT in Kornia.
3. Match descriptors between overlapping images.
4. Estimate homographies with DLT and RANSAC-style filtering for robustness.
5. Warp all aligned images onto a shared canvas.
6. Blend overlapping regions with soft masks to form the final mosaic.
7. Save the stitched output images and the overlap score matrix.

## Output Examples
![Background stitching result](outputs/background_stitching_result.png)
![Panorama result](outputs/panorama_result.png)

## Known Limitations
- Visible blending/ghosting artifacts may remain in dynamic foreground regions.
- Planar homography works best for approximately planar scenes or camera rotation.
- Output shape may be irregular because transformed images are not aggressively cropped.
- Pairwise overlap values are stored as continuous overlap scores for identifying stitchable image pairs.

## Repository Structure
```text
image-stitching-panorama-homography/
├── README.md
├── src/
│   ├── stitching.py
│   ├── task1.py
│   ├── task2.py
│   └── utils.py
├── images/
│   ├── background-stitching/
│   └── panorama/
├── outputs/
│   ├── background_stitching_result.png
│   └── panorama_result.png
├── results/
│   └── panorama_overlap_scores.json
├── docs/
│   └── project_summary.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## How to Run
From the repository root:

```bash
python src/task1.py --input_path images/background-stitching --output_path outputs/background_stitching_result.png
python src/task2.py --input_path images/panorama --output_path outputs/panorama_result.png --json results/panorama_overlap_scores.json
```

To install dependencies:

```bash
pip install -r requirements.txt
```

## Tech Stack
- Python
- PyTorch
- Kornia
- TorchVision
- Matplotlib
- Pillow

## Future Improvements
- Improve seam selection/blending
- Add exposure compensation
- Add automatic cropping
- Add bundle adjustment/global alignment for larger panoramas
- Convert overlap scores to thresholded binary overlap labels if needed

## Attribution
This portfolio repository is adapted from a BSD-3-Clause licensed course starter scaffold provided by SAIR class. The project highlights my implementation of the image stitching and panorama generation pipeline, along with cleaned documentation and reproducible output examples. This repository does not imply endorsement by SAIR class, University at Buffalo, or course staff.

## Author
Saksham Shivansh Gaur

MS Computer Science, University at Buffalo
