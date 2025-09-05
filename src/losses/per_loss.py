import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PixelBasedEllipseRegressionLoss(nn.Module):
    """
    Implements the Pixel-Based Ellipse Regression (PER) Loss .
    This loss aims to maximize the IoU between the ground-truth and predicted fetal head ellipses
    by approximating the intersection and union areas based on pixel contributions.
    """
    def __init__(self, k=10):
        super(PixelBasedEllipseRegressionLoss, self).__init__()
        self.k = k # Hyper-parameter to adjust sensitivity for the target pixel (Eq. 11 in paper)

    def _calculate_pixel_contribution(self, px, py, cx, cy, major_axis, minor_axis, angle_rad):
        """
        Calculates the contribution of a pixel (px, py) to an ellipse.
        This is a differentiable approximation of whether a pixel is inside the ellipse.
        Based on Eq. 10 and Eq. 11 in the paper.
        Args:
            px, py (torch.Tensor): Pixel coordinates.
            cx, cy (torch.Tensor): Ellipse center coordinates.
            major_axis (torch.Tensor): Length of the major axis.
            minor_axis (torch.Tensor): Length of the minor axis.
            angle_rad (torch.Tensor): Rotation angle of the ellipse in radians.
        Returns:
            torch.Tensor: Pixel contribution value (approaches 1 if inside, 0 if outside).
        """
        # Translate pixel to ellipse's local coordinate system (centered at origin)
        tx = px - cx
        ty = py - cy

        # Rotate pixel coordinates by -angle_rad to align with ellipse's axes
        cos_angle = torch.cos(-angle_rad)
        sin_angle = torch.sin(-angle_rad)
        rotated_tx = tx * cos_angle - ty * sin_angle
        rotated_ty = tx * sin_angle + ty * cos_angle

        # Calculate distances along the ellipse's axes (d_BPD, d_OFD in paper's terms)
        # Here, rotated_tx corresponds to distance along major axis, rotated_ty along minor axis
        # Assuming major_axis is along rotated x-axis and minor_axis along rotated y-axis
        # The paper uses d_OFD and d_BPD, where OFD is major axis and BPD is minor axis.
        # So, rotated_tx corresponds to d_OFD direction, rotated_ty to d_BPD direction.
        
        # The paper's Eq. 6 uses (d_BPD / (OFD/2))^2 + (d_OFD / (OFD/2))^2 < 1.
        # This seems to be a typo, as it should be (d_BPD / (BPD/2))^2 + (d_OFD / (OFD/2))^2 < 1
        # Let's assume the standard ellipse equation (x/a)^2 + (y/b)^2 < 1
        # where a = major_axis/2 and b = minor_axis/2.
        
        # Ensure axes are positive to avoid issues with division
        major_axis_half = major_axis / 2.0 + 1e-6 # Add epsilon for stability
        minor_axis_half = minor_axis / 2.0 + 1e-6

        # Calculate the squared normalized distances
        normalized_dist_sq = (rotated_tx / major_axis_half).pow(2) + \
                             (rotated_ty / minor_axis_half).pow(2)

        # Apply the kernel function (Eq. 11)
        # kernel(a, b) = 1 - 1 / (1 + exp(-k * (a - b)))
        # Here 'a' is normalized_dist_sq, 'b' is 1 (the threshold for inside/outside)
        # So, it's 1 - 1 / (1 + exp(-k * (normalized_dist_sq - 1)))
        # This function approaches 1 when normalized_dist_sq < 1 (inside)
        # and approaches 0 when normalized_dist_sq > 1 (outside)
        
        # The paper's Eq. 10 suggests kernel(d_BPD, BPD) * kernel(d_OFD, OFD)
        # and Eq. 6 (gamma function) is based on (d_BPD/BPD/2)^2 + (d_OFD/OFD/2)^2 < 1
        # This implies a single kernel function applied to the ellipse equation result.
        # Let's use the interpretation that F(p_i,j|H) is a single kernel function
        # applied to the result of the ellipse equation.
        
        # The term (normalized_dist_sq - 1) will be negative inside the ellipse, positive outside.
        # So, exp(-k * (normalized_dist_sq - 1)) will be large for inside, small for outside.
        # 1 / (1 + large) -> close to 0
        # 1 / (1 + small) -> close to 1
        # So, 1 - (1 / (1 + exp(...))) will be close to 1 for inside, close to 0 for outside.
        
        # Ensure the argument to exp is not too large/small to prevent overflow/underflow
        arg = -self.k * (normalized_dist_sq - 1)
        # Clamp to avoid inf/nan from exp(large_number)
        arg = torch.clamp(arg, min=-80.0, max=80.0) # Approx. limits for exp to avoid inf/0
        
        return 1.0 - (1.0 / (1.0 + torch.exp(arg)))

    def forward(self, pred_params, gt_params, image_size):
        """
        Calculates the Pixel-Based Ellipse Regression (PER) Loss.
        Args:
            pred_params (torch.Tensor): Predicted ellipse parameters (B, 3, H_out, W_out).
                                        Channels: (major_axis, minor_axis, angle_rad).
            gt_params (torch.Tensor): Ground truth ellipse parameters (B, 5).
                                      Columns: (center_x, center_y, major_axis, minor_axis, angle_rad).
            image_size (tuple): Original image size (H, W). Used to define the grid for pixel contributions.
        Returns:
            torch.Tensor: Scalar PER loss.
        """
        batch_size, _, H_out, W_out = pred_params.shape
        H_img, W_img = image_size
        
        # Scale factor from output feature map to original image resolution
        # Assuming H_out, W_out are H_img/s, W_img/s where s is output_scale_factor (e.g., 8)
        scale_h = H_img / H_out
        scale_w = W_img / W_out

        total_loss = 0.0
        num_positive_pairs = 0

        # Create a grid of pixel coordinates at the output feature map resolution
        # This grid will be used to calculate pixel contributions for each predicted ellipse.
        # We need to consider pixels in the original image space, so scale the grid.
        grid_y, grid_x = torch.meshgrid(torch.arange(H_out, device=pred_params.device),
                                        torch.arange(W_out, device=pred_params.device), indexing='ij')
        
        # Scale grid coordinates to original image size
        grid_x_scaled = (grid_x * scale_w).unsqueeze(0).unsqueeze(0) # (1, 1, H_out, W_out)
        grid_y_scaled = (grid_y * scale_h).unsqueeze(0).unsqueeze(0) # (1, 1, H_out, W_out)

        # Iterate over each sample in the batch
        for i in range(batch_size):
            gt_cx, gt_cy, gt_major_axis, gt_minor_axis, gt_angle_rad = gt_params[i]

            # The paper states: "A pair (H,H^) is regarded as positive when the IoU
            # between the ground-truth fetal head H^ and the predicted fetal head H is greater than 0.5."
            # This implies we need to find the best matching prediction for each ground truth.
            # For simplicity in this loss, we will assume a single ground truth per image
            # and that the model predicts parameters at each location, and we pick the one
            # closest to the GT center (or the one with highest heatmap score at GT center).
            # For now, let's assume the loss is applied to the predicted ellipse that corresponds
            # to the ground truth. This means we need to know which predicted pixel
            # corresponds to the GT center.

            # In CenterNet-like approaches (which this model resembles), the loss is applied
            # at the specific feature map location corresponding to the downsampled GT center.
            # Let's find the integer coordinates of the GT center on the output feature map.
            gt_cx_scaled_out = torch.floor(gt_cx / scale_w).long()
            gt_cy_scaled_out = torch.floor(gt_cy / scale_h).long()

            # Clamp to ensure coordinates are within bounds
            gt_cx_scaled_out = torch.clamp(gt_cx_scaled_out, 0, W_out - 1)
            gt_cy_scaled_out = torch.clamp(gt_cy_scaled_out, 0, H_out - 1)

            # Extract predicted parameters at the ground truth center location
            # pred_major_axis, pred_minor_axis, pred_angle_rad
            pred_major_axis = pred_params[i, 0, gt_cy_scaled_out, gt_cx_scaled_out]
            pred_minor_axis = pred_params[i, 1, gt_cy_scaled_out, gt_cx_scaled_out]
            pred_angle_rad = pred_params[i, 2, gt_cy_scaled_out, gt_cx_scaled_out]

            # For the predicted ellipse, its center is derived from the heatmap and offset.
            # For loss calculation, we use the ground truth center as the reference for the predicted ellipse.
            # This is because the heatmap and offset losses are handled separately.
            # So, the predicted ellipse for PER loss is centered at GT_CX, GT_CY.
            
            # Calculate pixel contributions for ground truth ellipse
            # gt_pixel_contribs = self._calculate_pixel_contribution(
            #     grid_x_scaled, grid_y_scaled, gt_cx, gt_cy, gt_major_axis, gt_minor_axis, gt_angle_rad
            # )

            # Calculate pixel contributions for predicted ellipse (centered at GT for loss)
            # The paper's formulation implies that the predicted ellipse's center for IoU calculation
            # is the *predicted* center (from heatmap + offset). However, for the PER loss,
            # it's usually applied at the ground-truth center location on the feature map.
            # Let's assume for this loss, the predicted ellipse uses the GT center for its spatial context,
            # but its *shape and orientation* come from the prediction.
            # This is a common simplification in CenterNet-like models.
            
            # The paper's Eq. 12 and 13 use F(p_i,j|H) and F(p_i,j|H_hat).
            # H_hat is the ground truth ellipse. H is the predicted ellipse.
            # For H, we use the predicted major_axis, minor_axis, and angle, but its center
            # is implicitly tied to the ground truth location on the feature map where these
            # parameters are predicted. So we use the ground truth center for the predicted ellipse's
            # spatial context in this calculation.
            
            pred_pixel_contribs = self._calculate_pixel_contribution(
                grid_x_scaled, grid_y_scaled, gt_cx, gt_cy, pred_major_axis, pred_minor_axis, pred_angle_rad
            )
            
            # Calculate ground truth pixel contributions over the same grid
            gt_pixel_contribs = self._calculate_pixel_contribution(
                grid_x_scaled, grid_y_scaled, gt_cx, gt_cy, gt_major_axis, gt_minor_axis, gt_angle_rad
            )

            # Calculate intersection and union areas (Eq. 12 and 13, simplified union Eq. 14)
            # S_H_cap_H_hat = sum(F(p_i,j|H) * F(p_i,j|H_hat))
            intersection_area = (pred_pixel_contribs * gt_pixel_contribs).sum()

            # S_H_cup_H_hat = pi * (major_axis/2 * minor_axis/2) + pi * (gt_major_axis/2 * gt_minor_axis/2) - intersection_area
            # (Eq. 14 in paper for simplified union)
            # Note: The paper's Eq. 14 is a bit unusual. It seems to be
            # Area(H) + Area(H_hat) - Area(Intersection)
            # where Area(H) = pi * (pred_major_axis/2 * pred_minor_axis/2)
            # and Area(H_hat) = pi * (gt_major_axis/2 * gt_minor_axis/2)
            
            # Let's use the more standard definition of union from pixel contributions (Eq. 13)
            # S_H_cup_H_hat = sum(F(p_i,j|H) + F(p_i,j|H_hat) - F(p_i,j|H) * F(p_i,j|H_hat))
            union_area = (pred_pixel_contribs + gt_pixel_contribs - pred_pixel_contribs * gt_pixel_contribs).sum()

            # Calculate IoU
            # Add a small epsilon to denominator to prevent division by zero
            iou = intersection_area / (union_area + 1e-6)

            # PER Loss (Eq. 15): -sum(ln(IoU)) / |N| where N is set of positive pairs
            # The paper defines positive pairs as IoU > 0.5.
            # For simplicity and differentiability, we'll apply the loss for all valid GTs,
            # but you might want to mask based on heatmap confidence later.
            
            # Ensure IoU is positive before taking log. Clamp to a small positive value if needed.
            iou = torch.clamp(iou, min=1e-6) # Ensure IoU is > 0 for log
            
            loss_per_sample = -torch.log(iou)
            total_loss += loss_per_sample
            num_positive_pairs += 1 # Count all valid GTs as positive for now

        if num_positive_pairs == 0:
            return torch.tensor(0.0, device=pred_params.device) # No valid ground truths in batch

        return total_loss / num_positive_pairs

