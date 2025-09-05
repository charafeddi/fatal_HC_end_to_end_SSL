import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
import os
import sys
import yaml
from tqdm import tqdm
import numpy as np
import random
import shutil # For saving best models

# Explicitly add the project root to sys.path to ensure modules are found
# This assumes train.py is in src/, and src/ is directly under the project root.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root) # Insert at the beginning for priority

# Import custom modules using absolute paths relative to the project root
from src.models.fetal_hc_model import FetalHCModel
from src.losses.combined_loss import CombinedLoss
from src.data.dataset import LabeledFetalHCDataset, UnlabeledFetalHCDataset, custom_collate_fn # Import custom_collate_fn
from src.data.transforms import get_train_transforms, get_test_transforms
from src.utils.ellipse_utils import generate_gaussian_heatmap, generate_offset_map, calculate_hc_from_ellipse_params

def load_config(config_path):
    """Loads a YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def update_ema_weights(model, ema_model, alpha):
    """
    Updates the weights of the EMA (teacher) model.
    ema_model_weights = alpha * ema_model_weights + (1 - alpha) * model_weights
    """
    for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(model_param.data, alpha=1 - alpha)

class Trainer:
    def __init__(self, model_config_path, train_config_path):
        self.model_config = load_config(model_config_path)
        self.train_config = load_config(train_config_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Initialize Student Model
        self.student_model = FetalHCModel(
            encoder_name=self.model_config['model']['encoder_name'],
            pretrained=self.model_config['model']['pretrained'],
            use_3d_attention=self.model_config['model']['attention']['use_3d_attention'],
            lambda_param=self.model_config['model']['attention']['lambda_param'],
        ).to(self.device)

        # Initialize Teacher Model (EMA of student)
        self.teacher_model = FetalHCModel(
            encoder_name=self.model_config['model']['encoder_name'],
            pretrained=self.model_config['model']['pretrained'],
            use_3d_attention=self.model_config['model']['attention']['use_3d_attention'],
            lambda_param=self.model_config['model']['attention']['lambda_param'],
        ).to(self.device)
        
        # Copy initial weights from student to teacher
        self.teacher_model.load_state_dict(self.student_model.state_dict())
        # Teacher model is not trained via backprop
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        # Optimizer
        if self.train_config['train']['optimizer'] == "SGD":
            self.optimizer = optim.SGD(
                self.student_model.parameters(),
                lr=self.train_config['train']['learning_rate'],
                momentum=self.train_config['train']['momentum'],
                weight_decay=self.train_config['train']['weight_decay']
            )
        elif self.train_config['train']['optimizer'] == "Adam":
            self.optimizer = optim.Adam(
                self.student_model.parameters(),
                lr=self.train_config['train']['learning_rate'],
                weight_decay=self.train_config['train']['weight_decay']
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.train_config['train']['optimizer']}")

        # Learning Rate Scheduler
        if self.train_config['train']['lr_scheduler']['use_scheduler']:
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=self.train_config['train']['lr_scheduler']['step_milestones'],
                gamma=self.train_config['train']['lr_scheduler']['gamma']
            )
        else:
            self.scheduler = None

        # Loss Function
        self.criterion = CombinedLoss(
            heatmap_loss_weight=self.train_config['train']['loss_weights']['heatmap_loss_weight'],
            offset_loss_weight=self.train_config['train']['loss_weights']['offset_loss_weight'],
            ellipse_loss_weight=self.train_config['train']['loss_weights']['ellipse_loss_weight'],
            consistency_loss_weight=1.0, # Placeholder for now, consistency weight often ramps up
            focal_loss_alpha=self.train_config['train']['focal_loss_alpha'],
            focal_loss_alpha_t_weight=self.train_config['train']['focal_loss_alpha_t_weight'], # Pass the new parameter
            per_loss_k=self.model_config['model']['heatmap_head']['heatmap_sigma'] # Reusing sigma for k, adjust if needed
        )

        # Data Loaders
        self.train_labeled_loader, self.train_unlabeled_loader, self.test_loader = self._prepare_data()

        # Output paths
        self.model_save_dir = self.train_config['train']['model_save_dir']
        self.results_dir = self.train_config['train']['results_dir']
        os.makedirs(self.model_save_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        self.early_stopping_patience = self.train_config['train']['early_stopping']['patience']
        self.early_stopping_min_delta = self.train_config['train']['early_stopping']['min_delta']
        self.early_stopping_monitor_metric = self.train_config['train']['early_stopping']['monitor_metric']
        self.early_stopping_mode = self.train_config['train']['early_stopping']['mode']
        self.max_epochs = self.train_config['train']['epochs'] # Max epochs from config

        # Mean Teacher specific parameters
        self.ema_alpha = 0.999 # Common EMA decay rate

    def _prepare_data(self):
        """Prepares datasets and data loaders."""
        train_transforms = get_train_transforms(image_size=(512, 512)) # Assuming default image size 512x512
        test_transforms = get_test_transforms(image_size=(512, 512))

        # Labeled data
        labeled_img_dir = self.train_config['train']['data_paths']['train_labeled_images']
        labeled_mask_dir = self.train_config['train']['data_paths']['train_labeled_masks']
        train_labeled_dataset = LabeledFetalHCDataset(
            image_dir=labeled_img_dir,
            annotation_dir=labeled_mask_dir,
            transform=train_transforms
        )
        train_labeled_loader = DataLoader(
            train_labeled_dataset,
            batch_size=self.train_config['train']['batch_size'] // 2, # Half batch for labeled
            shuffle=True,
            num_workers=os.cpu_count() // 2, # Use half CPU cores for data loading
            pin_memory=True,
            collate_fn=custom_collate_fn # Use custom collate function
        )

        # Unlabeled data
        unlabeled_img_dir = self.train_config['train']['data_paths']['train_unlabeled_images']
        train_unlabeled_dataset = UnlabeledFetalHCDataset(
            image_dir=unlabeled_img_dir,
            transform=train_transforms
        )
        train_unlabeled_loader = DataLoader(
            train_unlabeled_dataset,
            batch_size=self.train_config['train']['batch_size'] // 2, # Half batch for unlabeled
            shuffle=True,
            num_workers=os.cpu_count() // 2,
            pin_memory=True,
            collate_fn=custom_collate_fn # Use custom collate function
        )

        # Test data - Handle case where annotations might not exist for evaluation
        test_img_dir = self.train_config['train']['data_paths']['test_images']
        test_mask_dir = self.train_config['train']['data_paths']['test_masks']
        
        test_dataset = None
        test_loader = None
        try:
            test_dataset = LabeledFetalHCDataset( # Test data is labeled for evaluation
                image_dir=test_img_dir,
                annotation_dir=test_mask_dir,
                transform=test_transforms
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.train_config['train']['batch_size'],
                shuffle=False,
                num_workers=os.cpu_count() // 2,
                pin_memory=True,
                collate_fn=custom_collate_fn # Use custom collate function
            )
        except RuntimeError as e:
            print(f"Warning: Could not load test dataset for evaluation. {e}. "
                  "Proceeding with training but no quantitative evaluation metrics will be computed for the test set.")
            # Create a dummy empty DataLoader if test data cannot be loaded
            test_loader = DataLoader([], collate_fn=custom_collate_fn) # Empty DataLoader with custom collate

        return train_labeled_loader, train_unlabeled_loader, test_loader

    def _generate_gt_targets(self, annotations, image_height, image_width, output_scale_factor):
        """
        Generates ground truth heatmap and offset maps for a batch of annotations.
        Args:
            annotations (list of dict): List of annotation dictionaries for the batch.
            image_height (int): Original image height.
            image_width (int): Original image width.
            output_scale_factor (int): Downsampling factor for heatmap/offset maps.
        Returns:
            dict: Contains 'heatmap', 'offset', and 'ellipse_params_raw' tensors.
        """
        batch_size = len(annotations)
        heatmap_H = image_height // output_scale_factor
        heatmap_W = image_width // output_scale_factor

        gt_heatmaps = torch.zeros((batch_size, 1, heatmap_H, heatmap_W), device=self.device)
        gt_offsets = torch.zeros((batch_size, 2, heatmap_H, heatmap_W), device=self.device)
        gt_ellipse_params_raw = torch.zeros((batch_size, 5), device=self.device) # cx, cy, major, minor, angle

        for i, annot in enumerate(annotations):
            if annot is not None:
                cx, cy = annot['center_x'], annot['center_y']
                major_axis, minor_axis = annot['major_axis'], annot['minor_axis']
                angle_rad = annot['angle']

                # Scale cx, cy to heatmap coordinates before passing to generation functions
                scaled_cx = cx / output_scale_factor
                scaled_cy = cy / output_scale_factor

                # Generate heatmap
                gt_heatmaps[i, 0, :, :] = generate_gaussian_heatmap(
                    torch.tensor(scaled_cx, device=self.device), # Pass scaled_cx
                    torch.tensor(scaled_cy, device=self.device), # Pass scaled_cy
                    heatmap_H, heatmap_W,
                    self.model_config['model']['heatmap_head']['heatmap_sigma']
                )

                # Generate offset map
                gt_offsets[i, :, :, :] = generate_offset_map(
                    torch.tensor(scaled_cx, device=self.device), # Pass scaled_cx
                    torch.tensor(scaled_cy, device=self.device), # Pass scaled_cy
                    heatmap_H, heatmap_W
                )
                
                # Store raw ellipse parameters for PER loss
                gt_ellipse_params_raw[i, 0] = cx
                gt_ellipse_params_raw[i, 1] = cy
                gt_ellipse_params_raw[i, 2] = major_axis
                gt_ellipse_params_raw[i, 3] = minor_axis
                gt_ellipse_params_raw[i, 4] = angle_rad
            else:
                # If annotation is None (e.g., for unlabeled data in a mixed batch),
                # the corresponding GTs remain zero.
                pass

        return {
            'heatmap': gt_heatmaps,
            'offset': gt_offsets,
            'ellipse_params_raw': gt_ellipse_params_raw
        }

    def _train_epoch(self, epoch):
        self.student_model.train()
        self.teacher_model.train() # Teacher is in train mode but doesn't update via gradients
        
        total_loss_sum = 0.0
        heatmap_loss_sum = 0.0
        offset_loss_sum = 0.0
        ellipse_loss_sum = 0.0
        consistency_loss_sum = 0.0
        
        # Create iterators for both labeled and unlabeled data loaders
        labeled_iter = iter(self.train_labeled_loader)
        unlabeled_iter = iter(self.train_unlabeled_loader)

        # Determine the number of batches to iterate over
        # We'll iterate for the maximum number of batches from either loader
        num_batches = max(len(self.train_labeled_loader), len(self.train_unlabeled_loader))

        pbar = tqdm(range(num_batches), desc=f"Epoch {epoch} [Train]", leave=False)
        for batch_idx in pbar:
            self.optimizer.zero_grad()

            # Try to get a batch from labeled data
            try:
                labeled_batch = next(labeled_iter)
                labeled_images = labeled_batch['image'].to(self.device)
                labeled_annotations = labeled_batch['annotations'] # List of dicts
                is_labeled_batch = True
            except StopIteration:
                # If labeled data runs out, use only unlabeled for remaining batches
                labeled_images = None
                labeled_annotations = None
                is_labeled_batch = False

            # Try to get a batch from unlabeled data
            try:
                unlabeled_batch = next(unlabeled_iter)
                unlabeled_images = unlabeled_batch['image'].to(self.device)
                is_unlabeled_batch = True
            except StopIteration:
                # If unlabeled data runs out, use only labeled for remaining batches
                unlabeled_images = None
                is_unlabeled_batch = False

            if not is_labeled_batch and not is_unlabeled_batch:
                # Both iterators exhausted, break
                break

            # Combine images and create a mask for labeled/unlabeled
            current_batch_size = 0
            if labeled_images is not None and unlabeled_images is not None:
                images = torch.cat([labeled_images, unlabeled_images], dim=0)
                # Create a boolean mask: True for labeled, False for unlabeled
                is_labeled_mask = torch.cat([
                    torch.ones(labeled_images.shape[0], dtype=torch.bool),
                    torch.zeros(unlabeled_images.shape[0], dtype=torch.bool)
                ]).to(self.device)
                current_batch_size = images.shape[0]
            elif labeled_images is not None:
                images = labeled_images
                is_labeled_mask = torch.ones(labeled_images.shape[0], dtype=torch.bool).to(self.device)
                current_batch_size = images.shape[0]
            elif unlabeled_images is not None:
                images = unlabeled_images
                is_labeled_mask = torch.zeros(unlabeled_images.shape[0], dtype=torch.bool).to(self.device)
                current_batch_size = images.shape[0]
            else:
                continue # Should not happen if num_batches is calculated correctly

            # --- DEBUG: Print min/max of input image tensor after transforms ---
            print(f"DEBUG: Input image tensor min: {images.min().item():.4f}, max: {images.max().item():.4f}")

            # Student forward pass
            student_preds = self.student_model(images)

            # Teacher forward pass (no_grad as it's EMA)
            with torch.no_grad():
                teacher_preds = self.teacher_model(images)

            # Generate ground truth targets for labeled samples
            input_img_H, input_img_W = images.shape[2], images.shape[3]
            
            combined_annotations = [None] * current_batch_size
            labeled_indices = is_labeled_mask.nonzero(as_tuple=True)[0]
            if is_labeled_batch:
                for idx, original_idx in enumerate(labeled_indices):
                    combined_annotations[original_idx] = labeled_annotations[idx]

            gt_targets = self._generate_gt_targets(
                combined_annotations,
                input_img_H, input_img_W,
                self.model_config['model']['output_scale_factor']
            )

            # Calculate combined loss
            loss, components = self.criterion(
                student_preds,
                teacher_preds,
                gt_targets, # Contains heatmap, offset, ellipse_params_raw
                (input_img_H, input_img_W), # Original image size for PER loss
                is_labeled_mask
            )

            # Check for NaN loss and handle
            if torch.isnan(loss):
                print(f"Warning: NaN loss detected at Epoch {epoch}, Batch {batch_idx}. Skipping this batch.")
                # You might want to log more details or implement a different recovery strategy
                continue # Skip this batch and move to the next

            # Backpropagation
            loss.backward()
            # Add gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), max_norm=1.0) # Clip gradients
            self.optimizer.step()

            # Update teacher weights using EMA
            update_ema_weights(self.student_model, self.teacher_model, self.ema_alpha)

            total_loss_sum += loss.item() * current_batch_size
            heatmap_loss_sum += components['heatmap_loss'] * is_labeled_mask.sum().item() # Only for labeled
            offset_loss_sum += components['offset_loss'] * is_labeled_mask.sum().item() # Only for labeled
            ellipse_loss_sum += components['ellipse_loss'] * is_labeled_mask.sum().item() # Only for labeled
            consistency_loss_sum += components['consistency_loss'] * current_batch_size # For all samples

            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'H': f'{components["heatmap_loss"]:.4f}',
                'O': f'{components["offset_loss"]:.4f}',
                'E': f'{components["ellipse_loss"]:.4f}',
                'C': f'{components["consistency_loss"]:.4f}'
            })
            
        avg_total_loss = total_loss_sum / (num_batches * self.train_config['train']['batch_size']) # Approximate average
        avg_heatmap_loss = heatmap_loss_sum / (is_labeled_mask.sum().item() + 1e-6) # Avoid div by zero
        avg_offset_loss = offset_loss_sum / (is_labeled_mask.sum().item() + 1e-6)
        avg_ellipse_loss = ellipse_loss_sum / (is_labeled_mask.sum().item() + 1e-6)
        avg_consistency_loss = consistency_loss_sum / (num_batches * self.train_config['train']['batch_size'])

        print(f"Epoch {epoch} Train - Total Loss: {avg_total_loss:.4f}, "
              f"H Loss: {avg_heatmap_loss:.4f}, O Loss: {avg_offset_loss:.4f}, "
              f"E Loss: {avg_ellipse_loss:.4f}, C Loss: {avg_consistency_loss:.4f}")
        return avg_total_loss

    def _validate_epoch(self, epoch):
        # Check if test_loader is empty (meaning no labeled test data was found)
        if not self.test_loader or len(self.test_loader.dataset) == 0:
            print(f"Epoch {epoch} Val - No labeled test data available. Skipping quantitative evaluation.")
            return float('inf'), float('inf') # Return infinity for loss and diff to not affect early stopping negatively

        self.student_model.eval() # Evaluate student model
        
        total_val_loss = 0.0
        total_hc_diff = [] # To store absolute differences for HC evaluation
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc=f"Epoch {epoch} [Val]", leave=False)
            for batch_idx, batch in enumerate(pbar):
                images = batch['image'].to(self.device)
                # In validation, batch['annotations'] is a list of single annotation dicts or None.
                # If batch_size=1, then batch['annotations'] will be [annotation_dict] or [None].
                # We need to handle this as a list for _generate_gt_targets.
                annotations_list_for_gt = batch['annotations'] # This is already a list from custom_collate_fn
                
                # Filter out None annotations for evaluation metrics, but still pass to _generate_gt_targets
                # if _generate_gt_targets can handle None (which it does by returning zeros for that entry).
                valid_annotations_in_batch = [a for a in annotations_list_for_gt if a is not None]

                if not valid_annotations_in_batch:
                    # If no valid annotations in this batch, skip evaluation for this batch
                    print(f"Skipping batch {batch_idx} due to no valid annotations during validation.")
                    continue

                # Student forward pass
                student_preds = self.student_model(images) # Use self.student_model for student in eval

                # Generate ground truth targets for validation batch
                input_img_H, input_img_W = images.shape[2], images.shape[3]
                
                # Validation data is fully labeled, so all samples are labeled
                is_labeled_mask = torch.ones(images.shape[0], dtype=torch.bool).to(self.device)
                
                gt_targets = self._generate_gt_targets(
                    annotations_list_for_gt, # Pass the original list (can contain None)
                    input_img_H, input_img_W,
                    self.model_config['model']['output_scale_factor']
                )

                # Calculate supervised loss for validation (no consistency loss here)
                # We pass dummy teacher_preds and all_labeled_mask=True to CombinedLoss
                # to only calculate supervised losses.
                dummy_teacher_preds = {k: torch.zeros_like(v) for k, v in student_preds.items()}
                
                # Only calculate loss for samples that actually have annotations
                # We need to filter labeled_student_preds and labeled_gt_data based on which
                # samples in the batch actually had annotations (not None).
                
                # Create a mask for samples that have valid annotations within the batch
                has_annotation_mask = torch.tensor([a is not None for a in annotations_list_for_gt], dtype=torch.bool, device=self.device)

                if has_annotation_mask.sum() > 0:
                    # Filter predictions and GTs for samples that have annotations
                    preds_for_loss = {k: v[has_annotation_mask] for k, v in student_preds.items()}
                    gts_for_loss = {k: v[has_annotation_mask] for k, v in gt_targets.items()}
                    
                    # Create a dummy is_labeled_mask for CombinedLoss, indicating all *filtered* samples are labeled
                    filtered_is_labeled_mask = torch.ones(preds_for_loss['heatmap'].shape[0], dtype=torch.bool).to(self.device)

                    val_loss, components = self.criterion(
                        preds_for_loss,
                        dummy_teacher_preds, # Teacher preds are not used for supervised val loss
                        gts_for_loss,
                        (input_img_H, input_img_W),
                        filtered_is_labeled_mask # All samples in this filtered set are labeled
                    )
                    total_val_loss += val_loss.item() * preds_for_loss['heatmap'].shape[0]

                    # Calculate HC differences for evaluation metrics ONLY for samples with valid annotations
                    pred_major_axes = preds_for_loss['ellipse_params'][:, 0]
                    pred_minor_axes = preds_for_loss['ellipse_params'][:, 1]
                    gt_major_axes = gts_for_loss['ellipse_params_raw'][:, 2]
                    gt_minor_axes = gts_for_loss['ellipse_params_raw'][:, 3]

                    # Ensure predicted axes are positive (e.g., by taking abs or clamping)
                    pred_major_axes = torch.abs(pred_major_axes)
                    pred_minor_axes = torch.abs(pred_minor_axes)

                    pred_hcs = calculate_hc_from_ellipse_params(pred_major_axes, pred_minor_axes)
                    gt_hcs = calculate_hc_from_ellipse_params(gt_major_axes, gt_minor_axes)
                    
                    # Calculate absolute difference for each sample
                    hc_diffs = torch.abs(pred_hcs - gt_hcs).cpu().numpy()
                    total_hc_diff.extend(hc_diffs)
                    
                    pbar.set_postfix({'Val Loss': f'{val_loss.item():.4f}'})
                else:
                    # If no valid annotations in the batch, val_loss for this batch is 0.0
                    pbar.set_postfix({'Val Loss': 'N/A (no annotations)'})


        # Only calculate average if there were any valid samples for evaluation
        if len(total_hc_diff) > 0:
            avg_val_loss = total_val_loss / len(total_hc_diff) # Use count of evaluated samples
            avg_hc_diff = np.mean(total_hc_diff)
        else:
            avg_val_loss = float('inf')
            avg_hc_diff = float('inf')
        
        print(f"Epoch {epoch} Val - Total Loss: {avg_val_loss:.4f}, Avg HC Diff: {avg_hc_diff:.2f}")
        return avg_val_loss, avg_hc_diff

    def train(self):
        print("Starting training...")
        epoch = 1
        while epoch <= self.max_epochs:
            train_loss = self._train_epoch(epoch)
            val_loss, avg_hc_diff = self._validate_epoch(epoch)

            # Learning rate scheduler step
            if self.scheduler:
                self.scheduler.step()

            # Early Stopping Logic (only if validation data exists and has finite loss)
            if self.test_loader and len(self.test_loader.dataset) > 0 and val_loss != float('inf'):
                monitor_value = val_loss # Default to val_loss
                if self.early_stopping_monitor_metric == "val_hc_diff":
                    monitor_value = avg_hc_diff
                
                # For 'min' mode (e.g., loss, HC diff), we want the value to decrease
                # For 'max' mode (e.g., accuracy, IoU), we want the value to increase
                if self.early_stopping_mode == "min":
                    if monitor_value < self.best_val_loss - self.early_stopping_min_delta:
                        self.best_val_loss = monitor_value
                        self.epochs_no_improve = 0
                        # Save best model
                        best_model_path = os.path.join(self.model_save_dir, 'best_model.pth')
                        torch.save(self.student_model.state_dict(), best_model_path)
                        print(f"Saved best model to {best_model_path} (Epoch {epoch}, {self.early_stopping_monitor_metric}: {monitor_value:.4f})")
                    else:
                        self.epochs_no_improve += 1
                elif self.early_stopping_mode == "max":
                    # For max mode, we want monitor_value > best_val_loss + min_delta
                    if monitor_value > self.best_val_loss + self.early_stopping_min_delta:
                        self.best_val_loss = monitor_value
                        self.epochs_no_improve = 0
                        # Save best model
                        best_model_path = os.path.join(self.model_save_dir, 'best_model.pth')
                        torch.save(self.student_model.state_dict(), best_model_path)
                        print(f"Saved best model to {best_model_path} (Epoch {epoch}, {self.early_stopping_monitor_metric}: {monitor_value:.4f})")
                    else:
                        self.epochs_no_improve += 1

                if self.train_config['train']['early_stopping']['use_early_stopping'] and \
                   self.epochs_no_improve >= self.early_stopping_patience:
                    print(f"Early stopping triggered after {self.early_stopping_patience} epochs "
                          f"without improvement on {self.early_stopping_monitor_metric}.")
                    break # Exit the while loop
            else:
                print(f"Epoch {epoch} - Early stopping not applied due to no labeled test data for monitoring or infinite loss.")
            
            epoch += 1 # Increment epoch for the next iteration of the while loop
        
        print("Training finished.")

if __name__ == '__main__':
    # Define paths to config files
    # Corrected paths to configs using os.path.join with project_root
    model_config_path = os.path.join(project_root, 'configs', 'model_config.yaml')
    train_config_path = os.path.join(project_root, 'configs', 'train_config.yaml')

    # Initialize and start training
    trainer = Trainer(model_config_path, train_config_path)
    trainer.train()
