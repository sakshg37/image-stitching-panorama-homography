# Project Summary

This project uses local feature matching to find correspondences between overlapping images. Feature descriptors provide a compact way to compare image content across viewpoints, which is useful when the same scene appears with translation, rotation, or partial occlusion.

Homography estimation maps one image plane onto another with a 3x3 projective transform. This is the core alignment step for stitching because it lets the system place each image on a shared canvas before compositing.

RANSAC-style filtering improves robustness by repeatedly fitting candidate homographies from small random correspondence subsets and keeping the model that explains the most matches. This reduces the impact of outliers from poor matches, motion, or repeated textures.

After alignment, the images are warped onto a common canvas and blended together with soft masks. This produces a final mosaic that is visually smoother than a hard cut, although simple blending can still leave seam artifacts or ghosting in dynamic regions.

The approach is strongest for scenes that are close to planar or captured with camera rotation. It is less reliable for strong parallax, large depth changes, or foreground motion that violates the planar homography assumption.
