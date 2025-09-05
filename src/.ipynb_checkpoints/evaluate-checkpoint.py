import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import yaml
import numpy as np
from tqdm import tqdm
import sys

# Add project root to sys.path to ensure modules are found
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import necessary modules from your project structure
from models.fetal_hc_model import FetalHCModel
from data.dataset import LabeledFetalHCDataset, custom_collate_fn
from data.transforms import get_test_transforms
from utils.ellipse_utils import calculate_hc_from_ellipse_params
from utils.visualize import visualize_combined # For visualizing predictions

def load_config(config_path):
    """Loads a YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def evaluate_model():
    """
    Evaluates the trained FetalHCModel on the test dataset.
    Calculates Mean Absolute Head Circumference (HC) Difference and visualizes predictions.
    """
    # Define paths to config files
    model_config_path = os.path.join(project_root, 'configs', 'model_config.yaml')
    train_config_path = os.path.join(project_root, 'configs', 'train_config.yaml')

    # Load configurations
    model_config = load_config(model_config_path)
    train_config = load_config(train_config_path)

    # Set device for training (GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize Model
    model = FetalHCModel(
        encoder_name=model_config['model']['encoder_name'],
        pretrained=model_config['model']['pretrained'],
        use_3d_attention=model_config['model']['attention']['use_3d_attention'],
        lambda_param=model_config['model']['attention']['lambda_param'],
    ).to(device)

    # Load best trained model weights
    best_model_path = os.path.join(train_config['train']['model_save_dir'], 'best_model.pth')
    if os.path.exists(best_model_path):
        print(f"Loading best model weights from {best_model_path}")
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    else:
        print(f"Warning: No best model found at {best_model_path}. "
              "Please ensure you have trained the model and saved 'best_model.pth'. "
              "Evaluation will proceed with current model state (likely untrained).")
        # You might want to exit here if a trained model is strictly required for evaluation.
        # sys.exit("Exiting: No trained model found for evaluation.")

    # Set model to evaluation mode (disables dropout, batchnorm updates)
    model.eval()

    # Prepare Test DataLoader
    test_transforms = get_test_transforms(image_size=(512, 512)) # Assuming input image size 512x512
    test_img_dir = train_config['train']['data_paths']['test_images']
    test_mask_dir = train_config['train']['data_paths']['test_masks']

    try:
        test_dataset = LabeledFetalHCDataset( # Test data is labeled for evaluation
            image_dir=test_img_dir,
            annotation_dir=test_mask_dir,
            transform=test_transforms
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1, # Batch size 1 is common for evaluation to process samples individually
            shuffle=False, # No need to shuffle test data
            num_workers=os.cpu_count() // 2, # Use half CPU cores for data loading
            pin_memory=True,
            collate_fn=custom_collate_fn # Use custom collate function
        )
        if len(test_dataset) == 0:
            print("Error: Test dataset is empty. Cannot perform evaluation. "
                  "Please check your test data paths and ensure annotations exist.")
            return # Exit if no test data
    except RuntimeError as e:
        print(f"Error loading test dataset: {e}. "
              "Please ensure test data paths and formats are correct in train_config.yaml.")
        return # Exit on data loading error

    total_hc_diffs = [] # List to store absolute HC differences
    results_save_dir = os.path.join(train_config['train']['results_dir'], 'sample_predictions')
    os.makedirs(results_save_dir, exist_ok=True) # Create directory for saving visualizations

    print("Starting evaluation...")
    with torch.no_grad(): # Disable gradient calculations for inference
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
            images = batch['image'].to(device)
            original_image = batch['original_image'][0] # Get original image (PIL or numpy)
            image_filename = os.path.basename(batch['image_path'][0]) # Get original filename

            annotations = batch['annotations'][0] # Get the single annotation dict for batch_size=1

            if annotations is None:
                print(f"Skipping evaluation for {image_filename} due to missing ground truth annotations.")
                continue # Skip this sample if no ground truth is available

            # Model Inference
            preds = model(images)
            
            # Extract predicted ellipse parameters.
            # The model predicts a heatmap, offset map, and ellipse parameter map.
            # We typically find the peak of the heatmap to get the predicted center,
            # then use the offset and ellipse parameters at that location.
            
            # For evaluation, let's simplify:
            # 1. Find the peak of the heatmap to get the predicted center (in heatmap scale).
            heatmap = preds['heatmap'].squeeze(0).squeeze(0) # Remove batch and channel dims (1, H, W) -> (H, W)
            max_val, flat_idx = torch.max(heatmap.view(-1), dim=0) # Flatten and find max index
            
            # Convert flat index back to 2D coordinates (cy, cx) in heatmap resolution
            pred_cy_int = flat_idx // heatmap.shape[1]
            pred_cx_int = flat_idx % heatmap.shape[1]

            # 2. Extract the predicted offset values at this peak location.
            # Offset map is (B, 2, H_out, W_out), so we need [0] for batch, [:, cy, cx] for offsets
            pred_offset_x = preds['offset'][0, 0, pred_cy_int, pred_cx_int]
            pred_offset_y = preds['offset'][0, 1, pred_cy_int, pred_cx_int]

            # 3. Calculate the refined predicted center in heatmap scale
            # Predicted center = integer_coord + offset
            pred_cx_refined_scaled_out = pred_cx_int.float() + pred_offset_x
            pred_cy_refined_scaled_out = pred_cy_int.float() + pred_offset_y

            # 4. Scale the refined center back to original image coordinates
            output_scale_factor = model_config['model']['output_scale_factor'] # This should be 1 now
            pred_cx_orig = pred_cx_refined_scaled_out * output_scale_factor
            pred_cy_orig = pred_cy_refined_scaled_out * output_scale_factor

            # 5. Extract predicted ellipse parameters (major_axis, minor_axis, angle)
            # CRITICAL FIX: EllipseHead uses global average pooling, so its output is (B, 3), not (B, 3, H, W).
            # We directly index the batch and parameter dimension.
            pred_major_axis = preds['ellipse_params'][0, 0] # First element of the 3-element vector
            pred_minor_axis = preds['ellipse_params'][0, 1] # Second element
            pred_angle_rad = preds['ellipse_params'][0, 2]  # Third element

            # Ensure predicted axes are positive (important for HC calculation)
            pred_major_axis = torch.abs(pred_major_axis)
            pred_minor_axis = torch.abs(pred_minor_axis)

            # Calculate predicted HC
            pred_hc = calculate_hc_from_ellipse_params(pred_major_axis, pred_minor_axis).item()
            
            # Get Ground Truth HC
            gt_cx, gt_cy = annotations['center_x'], annotations['center_y']
            gt_major_axis, gt_minor_axis = annotations['major_axis'], annotations['minor_axis']
            gt_angle_rad = annotations['angle']
            gt_hc = calculate_hc_from_ellipse_params(
                torch.tensor(gt_major_axis, device=device), torch.tensor(gt_minor_axis, device=device)
            ).item()

            # Calculate absolute HC difference
            hc_diff = abs(pred_hc - gt_hc)
            total_hc_diffs.append(hc_diff)

            # Store parameters in dictionaries for visualization
            pred_ellipse_params_dict = {
                'center_x': pred_cx_orig.item(),
                'center_y': pred_cy_orig.item(),
                'major_axis': pred_major_axis.item(),
                'minor_axis': pred_minor_axis.item(),
                'angle': pred_angle_rad.item()
            }
            gt_ellipse_params_dict = {
                'center_x': gt_cx,
                'center_y': gt_cy,
                'major_axis': gt_major_axis,
                'minor_axis': gt_minor_axis,
                'angle': gt_angle_rad
            }
            
            # --- DEBUG: Print GT ellipse parameters for every sample ---
            print(f"DEBUG_EVAL: Sample {batch_idx} ({image_filename}) - GT Ellipse: cx={gt_cx:.2f}, cy={gt_cy:.2f}, major={gt_major_axis:.2f}, minor={gt_minor_axis:.2f}, angle={gt_angle_rad:.2f}")

            # Construct save paths for combined and heatmap-only visualizations
            base_filename = os.path.splitext(image_filename)[0]
            combined_save_filename = f"pred_gt_{base_filename}.png"
            heatmap_save_filename = f"heatmap_{base_filename}.png"

            full_combined_save_path = os.path.join(results_save_dir, combined_save_filename)
            full_heatmap_save_path = os.path.join(results_save_dir, heatmap_save_filename)

            # Save a few sample visualizations
            if batch_idx % 10 == 0 or batch_idx < 5: # Save first 5 and every 10th
                print(f"\nSaving visualization for {image_filename}")
                visualize_combined(
                    image_tensor=images[0].cpu(), # Pass the first image from the batch (CHW)
                    heatmap_tensor=preds['heatmap'][0].cpu(), # Pass the first heatmap prediction (1, H, W)
                    ellipse_params_pred=pred_ellipse_params_dict,
                    ellipse_params_gt=gt_ellipse_params_dict,
                    title=f"Sample {batch_idx} | Pred HC: {pred_hc:.2f} | GT HC: {gt_hc:.2f} | Diff: {hc_diff:.2f}",
                    save_path=full_combined_save_path, # Pass the save path for combined plot
                    save_heatmap_path=full_heatmap_save_path # Pass the save path for heatmap only
                )


    # Final evaluation metrics
    if total_hc_diffs:
        mean_hc_diff = np.mean(total_hc_diffs)
        std_hc_diff = np.std(total_hc_diffs)
        print(f"\n--- Evaluation Results ---")
        print(f"Total samples evaluated: {len(total_hc_diffs)}")
        print(f"Mean Absolute HC Difference: {mean_hc_diff:.2f} mm")
        print(f"Standard Deviation of HC Difference: {std_hc_diff:.2f} mm")
        print(f"--------------------------")
    else:
        print("\nNo valid samples were evaluated. Please check your test dataset and annotations.")

if __name__ == '__main__':
    evaluate_model()
