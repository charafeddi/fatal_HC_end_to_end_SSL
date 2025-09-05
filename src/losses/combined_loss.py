import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FocalLoss(nn.Module):
    # Changed default alpha to 0.5 for softer initial penalty
    def __init__(self, alpha=0.5, alpha_t_weight=0.25, epsilon=1e-8):
        super().__init__()
        self.alpha = alpha # Focusing parameter (gamma)
        self.alpha_t_weight = alpha_t_weight # Balancing parameter (alpha_t for positive class)
        self.epsilon = epsilon # Small constant to prevent log(0) and log(1-0)

    def forward(self, pred, gt):
        """
        pred: (N, 1, H, W) - Predicted heatmap (probabilities, should be in [0, 1] range)
        gt: (N, 1, H, W) - Ground truth heatmap (binary, 0 or 1)
        """
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()

        # Clamping predictions to avoid log(0) and log of very large/small numbers
        pred = torch.clamp(pred, self.epsilon, 1.0 - self.epsilon)

        # Positive loss term: - alpha_t_weight * (1 - pred)^alpha * log(pred)
        pos_loss = - self.alpha_t_weight * (torch.pow(1 - pred, self.alpha)) * torch.log(pred) * pos_inds
        
        # Negative loss term: - (1 - alpha_t_weight) * pred^alpha * log(1 - pred)
        neg_loss = - (1 - self.alpha_t_weight) * (torch.pow(pred, self.alpha)) * torch.log(1 - pred) * neg_inds

        num_pos = pos_inds.float().sum()
        
        # Handle case where num_pos is zero to avoid division by zero
        if num_pos == 0:
            total_loss = neg_loss.sum()
        else:
            total_loss = (pos_loss.sum() + neg_loss.sum()) / num_pos
        
        return total_loss

class PerLoss(nn.Module):
    def __init__(self, k=2.0):
        super().__init__()
        self.k = k # Parameter for the Gaussian kernel in PER loss

    def forward(self, pred_ellipse_params, gt_ellipse_params_raw, image_size):
        """
        Calculates the Pixel-Based Ellipse Regression (PER) loss.
        Applies normalization to ellipse parameters before calculating L1 loss.
        
        pred_ellipse_params: (N, 3) - Predicted (major_axis, minor_axis, angle)
        gt_ellipse_params_raw: (N, 5) - Ground Truth (cx, cy, major_axis, minor_axis, angle)
        image_size: (H, W) - Original image size (e.g., 512, 512)
        """
        img_H, img_W = image_size
        
        # Extract relevant ground truth parameters for comparison
        # gt_ellipse_params_raw: (cx, cy, major_axis, minor_axis, angle)
        gt_major_axis = gt_ellipse_params_raw[:, 2]
        gt_minor_axis = gt_ellipse_params_raw[:, 3]
        gt_angle = gt_ellipse_params_raw[:, 4]

        # Extract predicted parameters
        # pred_ellipse_params: (major_axis, minor_axis, angle)
        pred_major_axis = pred_ellipse_params[:, 0]
        pred_minor_axis = pred_ellipse_params[:, 1]
        pred_angle = pred_ellipse_params[:, 2]

        # Ensure predicted axes are positive (e.g., by taking abs or clamping)
        pred_major_axis = torch.abs(pred_major_axis)
        pred_minor_axis = torch.abs(pred_minor_axis)

        # Normalize ellipse parameters by image dimensions to bring them to a smaller scale
        norm_factor_w = float(img_W) if img_W > 0 else 1.0
        norm_factor_h = float(img_H) if img_H > 0 else 1.0

        # Normalize predicted and ground truth axes
        norm_pred_major_axis = pred_major_axis / norm_factor_w
        norm_pred_minor_axis = pred_minor_axis / norm_factor_h
        
        norm_gt_major_axis = gt_major_axis / norm_factor_w
        norm_gt_minor_axis = gt_minor_axis / norm_factor_h
        
        # Calculate L1 loss on normalized parameters
        loss_major = F.l1_loss(norm_pred_major_axis, norm_gt_major_axis, reduction='mean')
        loss_minor = F.l1_loss(norm_pred_minor_axis, norm_gt_minor_axis, reduction='mean')
        loss_angle = F.l1_loss(pred_angle, gt_angle, reduction='mean') # Angle is already typically in radians [-pi/2, pi/2]

        # Add checks for NaN in individual losses before summing
        if torch.isnan(loss_major):
            print("Warning: NaN in major axis loss! Setting to 0.")
            loss_major = torch.tensor(0.0, device=loss_major.device)
        if torch.isnan(loss_minor):
            print("Warning: NaN in minor axis loss! Setting to 0.")
            loss_minor = torch.tensor(0.0, device=loss_minor.device)
        if torch.isnan(loss_angle):
            print("Warning: NaN in angle loss! Setting to 0.")
            loss_angle = torch.tensor(0.0, device=loss_angle.device)

        return loss_major + loss_minor + loss_angle


class CombinedLoss(nn.Module):
    def __init__(self, heatmap_loss_weight=1.0, offset_loss_weight=1.0,
                 ellipse_loss_weight=1.0, consistency_loss_weight=1.0,
                 focal_loss_alpha=2.0, focal_loss_alpha_t_weight=0.25, per_loss_k=2.0):
        super().__init__()
        self.heatmap_loss_weight = heatmap_loss_weight
        self.offset_loss_weight = offset_loss_weight
        self.ellipse_loss_weight = ellipse_loss_weight
        self.consistency_loss_weight = consistency_loss_weight

        # Pass the new parameter name to FocalLoss
        self.focal_loss = FocalLoss(alpha=focal_loss_alpha, alpha_t_weight=focal_loss_alpha_t_weight)
        self.offset_loss = nn.SmoothL1Loss(reduction='mean')
        self.per_loss = PerLoss(k=per_loss_k) # PER loss for ellipse parameters
        self.consistency_criterion = nn.MSELoss(reduction='mean') # For consistency loss

    def forward(self, student_preds, teacher_preds, gt_data, original_image_size, is_labeled_mask):
        """
        Calculates the combined loss for semi-supervised learning.
        Args:
            student_preds (dict): Dictionary of student model predictions ('heatmap', 'offset', 'ellipse_params').
            teacher_preds (dict): Dictionary of teacher model predictions ('heatmap', 'offset', 'ellipse_params').
            gt_data (dict): Dictionary of ground truth data ('heatmap', 'offset', 'ellipse_params_raw').
            original_image_size (tuple): (H, W) of the original input images.
            is_labeled_mask (torch.Tensor): Boolean mask indicating labeled samples in the batch.
        Returns:
            tuple: (total_loss, components_dict)
        """
        # Separate labeled and unlabeled predictions/data
        labeled_student_preds = {k: v[is_labeled_mask] for k, v in student_preds.items()}
        labeled_gt_data = {k: v[is_labeled_mask] for k, v in gt_data.items()}

        unlabeled_student_preds = {k: v[~is_labeled_mask] for k, v in student_preds.items()}
        unlabeled_teacher_preds = {k: v[~is_labeled_mask] for k, v in teacher_preds.items()}

        # Supervised Losses (only for labeled data)
        heatmap_loss = torch.tensor(0.0, device=student_preds['heatmap'].device)
        offset_loss = torch.tensor(0.0, device=student_preds['heatmap'].device)
        ellipse_loss = torch.tensor(0.0, device=student_preds['heatmap'].device)

        num_labeled_samples = is_labeled_mask.sum().item()
        if num_labeled_samples > 0: # Only calculate if there are labeled samples
            # Heatmap Loss (Focal Loss)
            heatmap_loss = self.focal_loss(labeled_student_preds['heatmap'], labeled_gt_data['heatmap'])

            # Offset Loss (Smooth L1 Loss)
            offset_loss = self.offset_loss(labeled_student_preds['offset'], labeled_gt_data['offset'])

            # Ellipse Loss (PER Loss)
            if labeled_gt_data['ellipse_params_raw'].shape[0] > 0:
                ellipse_loss = self.per_loss(
                    labeled_student_preds['ellipse_params'],
                    labeled_gt_data['ellipse_params_raw'],
                    original_image_size
                )
            else:
                ellipse_loss = torch.tensor(0.0, device=student_preds['heatmap'].device)

        # Consistency Loss (for all data, but applied to unlabeled part if using Mean Teacher)
        consistency_loss = torch.tensor(0.0, device=student_preds['heatmap'].device)
        num_unlabeled_samples = (~is_labeled_mask).sum().item()
        if num_unlabeled_samples > 0: # Only calculate if there are unlabeled samples
            # Consistency loss on heatmap
            consistency_loss_heatmap = self.consistency_criterion(
                unlabeled_student_preds['heatmap'], unlabeled_teacher_preds['heatmap']
            )
            # Consistency loss on offset
            consistency_loss_offset = self.consistency_criterion(
                unlabeled_student_preds['offset'], unlabeled_teacher_preds['offset']
            )
            # Consistency loss on ellipse parameters
            consistency_loss_ellipse = self.consistency_criterion(
                unlabeled_student_preds['ellipse_params'], unlabeled_teacher_preds['ellipse_params']
            )
            consistency_loss = (consistency_loss_heatmap + consistency_loss_offset + consistency_loss_ellipse) / 3.0
        
        # Combine all losses
        total_loss = (self.heatmap_loss_weight * heatmap_loss +
                      self.offset_loss_weight * offset_loss +
                      self.ellipse_loss_weight * ellipse_loss +
                      self.consistency_loss_weight * consistency_loss)

        components = {
            'heatmap_loss': heatmap_loss.item(),
            'offset_loss': offset_loss.item(),
            'ellipse_loss': ellipse_loss.item(),
            'consistency_loss': consistency_loss.item()
        }

        return total_loss, components
