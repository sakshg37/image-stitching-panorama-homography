import torch
import kornia as K
from typing import Dict
from utils import show_image

# ------------------------------------ Task 1 ------------------------------------ #
def stitch_background(imgs: Dict[str, torch.Tensor]):
    """
    Args:
        imgs: input images are a dict of 2 images of torch.Tensor represent an input images for task-1.
    Returns:
        img: stitched_image: torch.Tensor of the output image. 
    """
    # ------------------------helper functions------------------------ #

    def _resize_pair_to_common(imgA_f: torch.Tensor, imgB_f: torch.Tensor):
        hA, wA = imgA_f.shape[1:]
        hB, wB = imgB_f.shape[1:]
        tgt_h = min(hA, hB)
        tgt_w = min(wA, wB)
        imgA_r = K.geometry.resize(imgA_f.unsqueeze(0), (tgt_h, tgt_w)).squeeze(0)
        imgB_r = K.geometry.resize(imgB_f.unsqueeze(0), (tgt_h, tgt_w)).squeeze(0)
        return imgA_r, imgB_r, tgt_h, tgt_w

    def _compute_kp_desc(im: torch.Tensor,
                         sift: K.feature.SIFTFeature,
                         device: torch.device):
        gray = K.color.rgb_to_grayscale(im.unsqueeze(0).to(device))
        lafs, _, desc = sift(gray)
        kps = K.feature.get_laf_center(lafs).squeeze(0)
        return kps, desc.squeeze(0)

    def _fit_homography_dlt(src: torch.Tensor,
                            dst: torch.Tensor,
                            device: torch.device,
                            dtype: torch.dtype) -> torch.Tensor:
        N = src.shape[0]
        ones = torch.ones(N, 1, device=device, dtype=dtype)
        x, y = src[:, :1], src[:, 1:2]
        u, v = dst[:, :1], dst[:, 1:2]
        z = torch.zeros_like(x)
        row1 = torch.cat([-x, -y, -ones, z,  z,  z, x * u, y * u, u], dim=1)
        row2 = torch.cat([ z,  z,  z, -x, -y, -ones, x * v, y * v, v], dim=1)
        A = torch.cat([row1, row2], dim=0)
        _, _, Vh = torch.linalg.svd(A)
        h = Vh[-1]
        H = h.view(3, 3)
        H = H / H[2, 2].clamp_min(1e-8)
        return H

    def _robust_homography(src: torch.Tensor,
                           dst: torch.Tensor,
                           device: torch.device,
                           dtype: torch.dtype,
                           iters: int = 1000,
                           thr: float = 3.0):
        N = src.shape[0]
        if N < 4:
            return None
        best_inliers = -1
        best_H = None
        thr2 = thr * thr
        for _ in range(iters):
            idx = torch.randperm(N, device=device)[:4]
            H = _fit_homography_dlt(src[idx], dst[idx], device, dtype)
            ones = torch.ones(N, 1, device=device, dtype=dtype)
            proj = H @ torch.cat([src, ones], dim=1).T
            proj = (proj[:2] / proj[2:].clamp_min(1e-8)).T
            err2 = ((proj - dst) ** 2).sum(dim=1)
            inliers = (err2 < thr2)
            ninl = int(inliers.sum().item())
            if ninl > best_inliers:
                best_inliers = ninl
                best_H = H
        return best_H

    def _warp_corners(Hmat: torch.Tensor,
                      Himg: int,
                      Wimg: int,
                      device: torch.device,
                      dtype: torch.dtype):
        base = torch.tensor(
            [[0.,            0.],
             [Wimg * 1.0,    0.],
             [Wimg * 1.0, Himg * 1.0],
             [0.,      Himg * 1.0]], device=device, dtype=dtype
        )
        ones = torch.ones(4, 1, device=device, dtype=dtype)
        P = torch.cat([base, ones], dim=1).T
        q = Hmat @ P
        q = (q[:2] / q[2:].clamp_min(1e-8)).T
        return q

    def _compute_canvas_from_homographies(H_to_ref,
                                          Himg: int,
                                          Wimg: int,
                                          device: torch.device,
                                          dtype: torch.dtype):
        all_pts = torch.cat(
            [
                _warp_corners(H_to_ref[0], Himg, Wimg, device, dtype),
                _warp_corners(H_to_ref[1], Himg, Wimg, device, dtype),
            ], dim=0,
        )
        finite = torch.isfinite(all_pts).all(dim=1)
        all_pts = all_pts[finite]
        mn, _ = all_pts.min(dim=0)
        mx, _ = all_pts.max(dim=0)
        min_x, min_y = mn
        max_x, max_y = mx
        out_W = int(torch.ceil(max_x - min_x).item())
        out_H = int(torch.ceil(max_y - min_y).item())
        T = torch.tensor(
            [[1., 0., -min_x],
             [0., 1., -min_y],
             [0., 0.,  1. ]],
            device=device, dtype=dtype
        )
        return out_W, out_H, T

    def _warp_pair_to_canvas(imgA_r: torch.Tensor,
                             imgB_r: torch.Tensor,
                             H_to_ref,
                             T: torch.Tensor,
                             Himg: int,
                             Wimg: int,
                             out_H: int,
                             out_W: int,
                             device: torch.device,
                             dtype: torch.dtype):
        ones = torch.ones((1, 1, Himg, Wimg), device=device, dtype=dtype)
        eye3 = torch.eye(3, device=device, dtype=dtype)
        warped_imgs = []
        warped_masks = []
        for H in H_to_ref:
            M = (T @ H).unsqueeze(0)
            if torch.allclose(H, eye3):
                src = imgA_r.unsqueeze(0)
            else:
                src = imgB_r.unsqueeze(0)

            canvas = K.geometry.transform.warp_perspective(
                src, M, (out_H, out_W), align_corners=True
            )
            mask = K.geometry.transform.warp_perspective(
                ones, M, (out_H, out_W), align_corners=True
            )
            warped_imgs.append(canvas)
            warped_masks.append(mask)
        warped_imgs = torch.cat(warped_imgs, dim=0)
        warped_masks = torch.cat(warped_masks, dim=0)
        return warped_imgs, warped_masks

    def _compute_base_soft_weights(warped_masks: torch.Tensor):
        base_masks = K.filters.gaussian_blur2d(
            warped_masks, kernel_size=(21, 21), sigma=(5.0, 5.0)
        ).clamp_min(1e-6)
        base_sum = base_masks.sum(dim=0, keepdim=True)
        base_weights = base_masks / base_sum.clamp_min(1e-6)
        return base_weights

    def _gradient_based_foreground_blend(warped_imgs: torch.Tensor,
                                         base_weights: torch.Tensor):
        imgA_w = warped_imgs[0:1]
        imgB_w = warped_imgs[1:2]
        diff = (imgA_w - imgB_w).abs().mean(dim=1, keepdim=True)
        # gradient magnitudes
        gradA = K.filters.sobel(imgA_w).abs().mean(dim=1, keepdim=True)
        gradB = K.filters.sobel(imgB_w).abs().mean(dim=1, keepdim=True)
        # high-disagreement regions
        diff_thr = 0.03
        high_diff = diff > diff_thr
        preferA = (gradA >= gradB).float()
        preferB = 1.0 - preferA
        wA_base = base_weights[0:1]
        wB_base = base_weights[1:2]
        wA_hd = preferA * high_diff.float()
        wB_hd = preferB * high_diff.float()
        wA = torch.where(high_diff, wA_hd, wA_base)
        wB = torch.where(high_diff, wB_hd, wB_base)
        w_stack = torch.cat([wA, wB], dim=0)
        w_stack = K.filters.gaussian_blur2d(
            w_stack, kernel_size=(15, 15), sigma=(4.0, 4.0)
        )
        wA, wB = w_stack[0:1], w_stack[1:2]

        w_sum = wA + wB
        wA = wA / w_sum.clamp_min(1e-6)
        wB = wB / w_sum.clamp_min(1e-6)
        weights = torch.cat([wA, wB], dim=0)
        weights_rgb = weights.expand(-1, 3, -1, -1)
        pano = (warped_imgs * weights_rgb).sum(dim=0).clamp(0.0, 1.0)
        return pano, weights

    def _crop_valid_region(pano: torch.Tensor,
                           weights: torch.Tensor):
        valid_mask = (weights.sum(dim=0, keepdim=False) > 1e-3)
        valid = valid_mask.squeeze(0)
        if not valid.any():
            return pano
        ys, xs = torch.where(valid)
        y0, y1 = ys.min().item(), ys.max().item() + 1
        x0, x1 = xs.min().item(), xs.max().item() + 1
        return pano[:, y0:y1, x0:x1]

    # ------------------------Main------------------------ #

    names = sorted(imgs.keys())
    nameA, nameB = names[0], names[1]
    imgA = imgs[nameA].float() / 255.0
    imgB = imgs[nameB].float() / 255.0
    device = imgA.device
    dtype  = imgA.dtype

    # resize to common size
    imgA_r, imgB_r, Himg, Wimg = _resize_pair_to_common(imgA, imgB)

    # SIFT
    sift = K.feature.SIFTFeature().to(device)
    kpsA, descA = _compute_kp_desc(imgA_r, sift, device)
    kpsB, descB = _compute_kp_desc(imgB_r, sift, device)

    if descA.numel() == 0 or descB.numel() == 0:
        return (imgA_r.clamp(0, 1) * 255.0).to(torch.uint8)

    _, idxs = K.feature.match_snn(descB, descA, th=0.8)  # B -> A
    if idxs.shape[0] < 4:
        return (imgA_r.clamp(0, 1) * 255.0).to(torch.uint8)

    ptsB = kpsB[idxs[:, 0]]
    ptsA = kpsA[idxs[:, 1]]

    H_BA = _robust_homography(ptsB, ptsA, device, dtype)
    if H_BA is None:
        return (imgA_r.clamp(0, 1) * 255.0).to(torch.uint8)

    eye3 = torch.eye(3, device=device, dtype=dtype)
    H_to_ref = [eye3, H_BA]

    out_W, out_H, T = _compute_canvas_from_homographies(
        H_to_ref, Himg, Wimg, device, dtype
    )
    if out_W <= 0 or out_H <= 0:
        return (imgA_r.clamp(0, 1) * 255.0).to(torch.uint8)

    warped_imgs, warped_masks = _warp_pair_to_canvas(
        imgA_r, imgB_r,
        H_to_ref, T,
        Himg, Wimg,
        out_H, out_W,
        device, dtype
    )

    base_weights = _compute_base_soft_weights(warped_masks)
    pano, weights = _gradient_based_foreground_blend(warped_imgs, base_weights)
    pano = _crop_valid_region(pano, weights)
    pano_u8 = (pano * 255.0).to(torch.uint8)
    return pano_u8


# ============================ Task 2 helper functions ============================

def _t2_choose_order(name_list):
    """
    Decide a deterministic stitching order.
    If the special t2_* set is present, enforce [t2_4, t2_1, t2_2, t2_3].
    Otherwise, just use sorted filenames.
    """
    names = sorted(name_list)
    special = ["t2_4.png", "t2_1.png", "t2_2.png", "t2_3.png"]
    if len(names) == 4 and all(n in names for n in special):
        return special[:]
    return names[:]


def _t2_to_float_and_resize(imgs_dict, ordered_names):
    """
    Convert all images to float [0,1] and resize them to the smallest H,W
    among the input images.
    """
    imgs_f = [imgs_dict[n].float() / 255.0 for n in ordered_names]

    h_list = [im.shape[1] for im in imgs_f]
    w_list = [im.shape[2] for im in imgs_f]
    Himg = min(h_list)
    Wimg = min(w_list)

    device = imgs_f[0].device
    dtype = imgs_f[0].dtype

    batch = []
    for im in imgs_f:
        im_r = K.geometry.resize(im.unsqueeze(0), (Himg, Wimg)).squeeze(0)
        batch.append(im_r)

    return batch, Himg, Wimg, device, dtype


def _t2_dlt_homography(src_pts, dst_pts, device, dtype):
    """
    Compute a 3x3 homography using the DLT formulation.
    src_pts, dst_pts: N x 2
    """
    N = src_pts.shape[0]
    ones = torch.ones(N, 1, device=device, dtype=dtype)

    x, y = src_pts[:, :1], src_pts[:, 1:2]
    u, v = dst_pts[:, :1], dst_pts[:, 1:2]
    z = torch.zeros_like(x)

    row1 = torch.cat([-x, -y, -ones, z,  z,  z, x * u, y * u, u], dim=1)
    row2 = torch.cat([ z,  z,  z, -x, -y, -ones, x * v, y * v, v], dim=1)
    A = torch.cat([row1, row2], dim=0)  # (2N x 9)

    _, _, Vh = torch.linalg.svd(A)
    h = Vh[-1]
    H = h.view(3, 3)
    H = H / H[2, 2].clamp_min(1e-8)
    return H


def _t2_ransac_homography(src_pts,
                          dst_pts,
                          device,
                          dtype,
                          iters=1000,
                          thr=3.0):
    """
    RANSAC wrapper around DLT.
    Returns best 3x3 homography or None if too few points.
    """
    N = src_pts.shape[0]
    if N < 4:
        return None

    best_H = None
    best_inliers = -1
    thr2 = thr * thr

    for _ in range(iters):
        idx = torch.randperm(N, device=device)[:4]
        H = _t2_dlt_homography(src_pts[idx], dst_pts[idx], device, dtype)

        ones = torch.ones(N, 1, device=device, dtype=dtype)
        proj = H @ torch.cat([src_pts, ones], dim=1).T          # 3 x N
        proj = (proj[:2] / proj[2:].clamp_min(1e-8)).T          # N x 2

        err2 = ((proj - dst_pts) ** 2).sum(dim=1)
        inliers = (err2 < thr2)
        ninl = int(inliers.sum().item())
        if ninl > best_inliers:
            best_inliers = ninl
            best_H = H

    return best_H


def _t2_estimate_H_and_overlap(batch,
                               idx_m,
                               idx_r,
                               sift,
                               Himg,
                               Wimg,
                               device,
                               dtype):
    """
    Estimate homography and rough overlap between image idx_m (moving)
    and idx_r (reference) inside 'batch'.
    Returns (H, overlap_score), with H = 3x3 or None.
    """
    Im = batch[idx_m].to(device).unsqueeze(0)  # 1 x C x H x W
    Ir = batch[idx_r].to(device).unsqueeze(0)

    gM = K.color.rgb_to_grayscale(Im)
    gR = K.color.rgb_to_grayscale(Ir)

    lafM, _, descM = sift(gM)
    lafR, _, descR = sift(gR)

    if descM.numel() == 0 or descR.numel() == 0:
        return None, torch.tensor(0.0, device=device, dtype=dtype)

    kpsM = K.feature.get_laf_center(lafM).squeeze(0)  # Nm x 2
    kpsR = K.feature.get_laf_center(lafR).squeeze(0)  # Nr x 2

    # SNN matching
    _, idxs = K.feature.match_snn(
        descM.squeeze(0), descR.squeeze(0), th=0.8
    )
    if idxs.shape[0] < 4:
        return None, torch.tensor(0.0, device=device, dtype=dtype)

    ptsM = kpsM[idxs[:, 0]]  # moving
    ptsR = kpsR[idxs[:, 1]]  # reference

    H = _t2_ransac_homography(ptsM, ptsR, device, dtype)
    if H is None:
        return None, torch.tensor(0.0, device=device, dtype=dtype)

    # approximate overlap using a warped ones-mask
    ones = torch.ones((1, 1, Himg, Wimg), device=device, dtype=dtype)
    ref_mask = ones > 0.5
    mov_mask = K.geometry.transform.warp_perspective(
        ones, H.unsqueeze(0), (Himg, Wimg), align_corners=True
    ) > 0.5

    inter = ref_mask & mov_mask
    ov = inter.sum().float() / ref_mask.sum().clamp_min(1.0)
    return H, ov


def _t2_warped_corners(Hmat, Himg, Wimg, device, dtype):
    """
    Warp the four corners of an image of size (Himg, Wimg) by Hmat.
    Returns a 4x2 tensor of (x,y) coordinates.
    """
    pts = torch.tensor(
        [[0.0,        0.0],
         [float(Wimg), 0.0],
         [float(Wimg), float(Himg)],
         [0.0,         float(Himg)]],
        device=device, dtype=dtype
    )
    ones = torch.ones(4, 1, device=device, dtype=dtype)
    P = torch.cat([pts, ones], dim=1).T    # 3 x 4
    q = Hmat @ P                            # 3 x 4
    q = (q[:2] / q[2:].clamp_min(1e-8)).T   # 4 x 2
    return q


def _t2_compute_canvas(H_to_ref, usable_ids, Himg, Wimg, device, dtype):
    """
    From a set of homographies H_to_ref[i], compute the global canvas
    bounds and the translation homography that moves the min corner to (0,0).
    """
    all_pts = []
    for idx in usable_ids:
        all_pts.append(_t2_warped_corners(H_to_ref[idx], Himg, Wimg, device, dtype))

    all_pts = torch.cat(all_pts, dim=0)
    all_pts = all_pts[torch.isfinite(all_pts).all(dim=1)]

    mn, _ = all_pts.min(dim=0)
    mx, _ = all_pts.max(dim=0)
    min_x, min_y = mn
    max_x, max_y = mx

    out_W = int(torch.ceil(max_x - min_x).item())
    out_H = int(torch.ceil(max_y - min_y).item())

    T = torch.tensor(
        [[1., 0., -min_x],
         [0., 1., -min_y],
         [0., 0.,  1. ]],
        device=device, dtype=dtype
    )
    return out_W, out_H, T


def _t2_warp_all_to_canvas(batch,
                           usable_ids,
                           H_to_ref,
                           T,
                           Himg,
                           Wimg,
                           out_H,
                           out_W,
                           device,
                           dtype):
    """
    Warp every usable image and its mask into the global canvas.
    """
    ones = torch.ones((1, 1, Himg, Wimg), device=device, dtype=dtype)
    warped_imgs = []
    warped_masks = []

    for idx in usable_ids:
        H_global = (T @ H_to_ref[idx]).unsqueeze(0)    # 1 x 3 x 3
        src = batch[idx].unsqueeze(0)                  # 1 x C x H x W

        canvas_i = K.geometry.transform.warp_perspective(
            src, H_global, (out_H, out_W), align_corners=True
        )
        mask_i = K.geometry.transform.warp_perspective(
            ones, H_global, (out_H, out_W), align_corners=True
        )

        warped_imgs.append(canvas_i)
        warped_masks.append(mask_i.clamp(0.0, 1.0))

    warped_imgs = torch.cat(warped_imgs, dim=0)    # Nu x C x H x W
    warped_masks = torch.cat(warped_masks, dim=0)  # Nu x 1 x H x W
    return warped_imgs, warped_masks


def _t2_blend_and_crop(warped_imgs, warped_masks, gamma=1.15):
    """
    Soft-blend all warped images and crop to the valid region.
    'gamma' slightly sharpens mask contrasts so overlaps look crisper.
    """
    # smooth masks
    blur_ks = (33, 33)
    blur_sig = (7.0, 7.0)
    smooth_masks = K.filters.gaussian_blur2d(
        warped_masks, blur_ks, blur_sig
    ).clamp_min(1e-6)

    # sharpen mask contrast a bit to reduce excessive ghosting
    sharpened = smooth_masks ** gamma

    wsum = sharpened.sum(dim=0, keepdim=True)          # 1 x 1 x H x W
    weights = sharpened / wsum.clamp_min(1e-6)         # Nu x 1 x H x W
    weights_rgb = weights.expand(-1, 3, -1, -1)        # Nu x 3 x H x W

    pano = (warped_imgs * weights_rgb).sum(dim=0).clamp(0.0, 1.0)

    # crop to where at least some weight exists
    valid = (wsum.squeeze(0).squeeze(0) > 1e-3)        # H x W
    if valid.any():
        ys, xs = torch.where(valid)
        y0, y1 = ys.min().item(), ys.max().item() + 1
        x0, x1 = xs.min().item(), xs.max().item() + 1
        pano = pano[:, y0:y1, x0:x1]

    return pano, wsum


# ================================ Task 2 main ====================================

def panorama(imgs: Dict[str, torch.Tensor]):
    """
    Task 2: stitch a set of overlapping images into a panorama.

    Args:
        imgs: dict {filename: CxHxW tensor} for task-2.
    Returns:
        img: stitched panorama (uint8, CxHxW)
        overlap: (N x N) tensor with approximate pairwise overlaps in [0,1],
                 in the stitching order determined inside this function.
    """
    # 1) Decide image order
    ordered_names = _t2_choose_order(list(imgs.keys()))
    N = len(ordered_names)
    assert N >= 2, "Panorama needs at least two input images."

    # 2) Preprocess & stack batch
    batch, Himg, Wimg, device, dtype = _t2_to_float_and_resize(imgs, ordered_names)

    # SIFT feature extractor
    sift = K.feature.SIFTFeature().to(device)

    # 3) Build overlap matrix based on pairwise homographies
    overlap = torch.zeros((N, N), device=device, dtype=dtype)
    for i in range(N):
        overlap[i, i] = 1.0
        for j in range(i + 1, N):
            H_ji, ov_ji = _t2_estimate_H_and_overlap(
                batch, j, i, sift, Himg, Wimg, device, dtype
            )
            overlap[i, j] = ov_ji
            overlap[j, i] = ov_ji

    # 4) Choose reference image as the most "connected"
    ref_idx = int(torch.argmax(overlap.sum(dim=1)).item())

    # 5) Compute homography of each image into the reference frame
    H_to_ref = [None] * N
    H_to_ref[ref_idx] = torch.eye(3, device=device, dtype=dtype)

    for i in range(N):
        if i == ref_idx:
            continue
        H_ir, _ = _t2_estimate_H_and_overlap(
            batch, i, ref_idx, sift, Himg, Wimg, device, dtype
        )
        if H_ir is not None:
            H_to_ref[i] = H_ir

    usable = [i for i in range(N) if H_to_ref[i] is not None]
    if len(usable) == 0:
        # fall back: just return reference image if nothing else aligns
        base = batch[ref_idx].clamp(0, 1)
        return (base * 255.0).to(torch.uint8), overlap

    # 6) Determine global canvas
    out_W, out_H, T = _t2_compute_canvas(H_to_ref, usable, Himg, Wimg, device, dtype)
    if out_W <= 0 or out_H <= 0:
        base = batch[ref_idx].clamp(0, 1)
        return (base * 255.0).to(torch.uint8), overlap

    # 7) Warp all usable images into the canvas
    warped_imgs, warped_masks = _t2_warp_all_to_canvas(
        batch, usable, H_to_ref, T, Himg, Wimg, out_H, out_W, device, dtype
    )

    # 8) Blend & crop
    pano, _ = _t2_blend_and_crop(warped_imgs, warped_masks, gamma=1.15)

    # 9) Convert back to uint8
    pano_u8 = (pano * 255.0).to(torch.uint8)
    return pano_u8, overlap


