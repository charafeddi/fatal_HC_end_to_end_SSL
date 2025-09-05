import torch
import torch.nn as nn
import os
import sys # Import sys
import yaml
import cv2
import numpy as np
from PIL import Image # For image loading if not using cv2 directly for all cases
import matplotlib.pyplot as plt # Import for plt.gcf().savefig

# Explicitly add the project root to sys.path to ensure modules are found
# This assumes predict.py is in src/, and src/ is directly under the project root.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root) # Insert at the beginning for priority

# Import custom modules using absolute paths relative to the project root 
from src.models.fetal_hc_model import FetalHCModel
from src.data.transforms import get_test_transforms # Use test transforms for prediction 
from src.utils.ellipse_utils import calculate_hc_from_ellipse_params
from src.utils.visualize import visualize_combined # For visualizing predictions 

def load_config(config_path):
    """ Loads a YAML configuration file. """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

class Predictor:
    def __init__(self, model_config_path, train_config_path, model_checkpoint_path):
        self.model_config = load_config(model_config_path)
        self.train_config = load_config(train_config_path)
        self.model_checkpoint_path = model_checkpoint_path

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Initialize model and load weights
        self.model = FetalHCModel(
            encoder_name=self.model_config['model']['encoder_name'],
            pretrained=self.model_config['model']['pretrained'],
            use_3d_attention=self.model_config['model']['attention']['use_3d_attention'],
            lambda_param=self.model_config['model']['attention']['lambda_param'],
            # output_scale_factor=self.model_config['model']['output_scale_factor'] # This was removed from FetalHCModel __init__
        ).to(self.device)
        
        # Load state dict
        if os.path.exists(self.model_checkpoint_path):
            self.model.load_state_dict(torch.load(self.model_checkpoint_path, map_location=self.device))
            print(f"Loaded model from {self.model_checkpoint_path}")
        else:
            raise FileNotFoundError(f"Model checkpoint not found at {self.model_checkpoint_path}")

        self.model.eval() # Set model to evaluation mode
        
        # Get test transforms (resize, normalize, to_tensor)
        self.transform = get_test_transforms(image_size=(512, 512)) # Match training/evaluation image size

    def predict_single_image(self, image_path):
        """
        Makes a prediction on a single input image.
        Args:
            image_path (str): Path to the input image file.
        Returns:
            dict: Dictionary containing predicted heatmap, offset, and ellipse parameters.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")

        # Load image (grayscale as per your data)
        # Use PIL for consistent image loading with Dataset, then convert to numpy
        image_pil = Image.open(image_path).convert('RGB') # Load as RGB to match transforms
        image_np = np.array(image_pil)

        # Apply transforms (resize, to_tensor, normalize)
        transformed = self.transform(image=image_np)
        image_tensor = transformed['image'].unsqueeze(0).to(self.device) # Add batch dimension and move to device

        with torch.no_grad():
            preds = self.model(image_tensor)

        # Extract predictions
        heatmap_pred = preds['heatmap'].squeeze(0) # (1, H_out, W_out) -> (H_out, W_out)
        offset_pred = preds['offset'].squeeze(0)   # (2, H_out, W_out)
        ellipse_params_pred_raw = preds['ellipse_params'].squeeze(0) # (3,) -> (major_norm, minor_norm, angle)

        # Post-process predictions to get final ellipse parameters (cx, cy, major, minor, angle)
        # 1. Get peak from heatmap
        max_val, flat_idx = torch.max(heatmap_pred.view(-1), dim=0)
        H_out, W_out = heatmap_pred.shape[0], heatmap_pred.shape[1] # Get actual output dimensions
        pred_cy_int = flat_idx // W_out
        pred_cx_int = flat_idx % W_out

        # 2. Add offset for sub-pixel accuracy
        pred_offset_x = offset_pred[0, pred_cy_int, pred_cx_int]
        pred_offset_y = offset_pred[1, pred_cy_int, pred_cx_int] # FIX: Corrected indexing here

        # Scale factors from feature map resolution to original image resolution (512x512)
        input_image_H, input_image_W = image_tensor.shape[2], image_tensor.shape[3] # This is 512x512

        pred_cx_orig = (pred_cx_int.float() + pred_offset_x) * (input_image_W / W_out)
        pred_cy_orig = (pred_cy_int.float() + pred_offset_y) * (input_image_H / H_out)

        # 3. De-normalize predicted major and minor axes
        pred_major_axis_normalized = ellipse_params_pred_raw[0]
        pred_minor_axis_normalized = ellipse_params_pred_raw[1]
        pred_angle_rad = ellipse_params_pred_raw[2]

        # De-normalization factors should match what was used in PerLoss
        norm_factor_w = float(input_image_W) if input_image_W > 0 else 1.0
        norm_factor_h = float(input_image_H) if input_image_H > 0 else 1.0

        pred_major_axis = torch.abs(pred_major_axis_normalized) * norm_factor_w
        pred_minor_axis = torch.abs(pred_minor_axis_normalized) * norm_factor_h

        # Combine predicted center with de-normalized ellipse parameters
        final_pred_ellipse_params = {
            'center_x': pred_cx_orig.item(),
            'center_y': pred_cy_orig.item(),
            'major_axis': pred_major_axis.item(),
            'minor_axis': pred_minor_axis.item(),
            'angle': pred_angle_rad.item()
        }
        
        # Calculate predicted HC
        predicted_hc = calculate_hc_from_ellipse_params(
            final_pred_ellipse_params['major_axis'], final_pred_ellipse_params['minor_axis']
        ).item()
        
        print(f"Predicted HC: {predicted_hc:.2f} pixels")

        return {
            'original_image_tensor': image_tensor.squeeze(0), # Remove batch dim
            'heatmap_prediction': heatmap_pred,
            'predicted_ellipse_params': final_pred_ellipse_params,
            'predicted_hc': predicted_hc
        }

    def predict_and_visualize(self, image_path, save_output=False, output_dir="predictions"):
        """
        Makes a prediction on a single image and visualizes the result.
        Args:
            image_path (str): Path to the input image file.
            save_output (bool): Whether to save the visualization.
            output_dir (str): Directory to save visualizations if save_output is True.
        """
        try:
            prediction_results = self.predict_single_image(image_path)
            
            # Visualize the prediction
            # The visualize_combined function expects a tensor for image_tensor,
            # so pass prediction_results['original_image_tensor'] directly.
            visualize_combined(
                image_tensor=prediction_results['original_image_tensor'],
                heatmap_tensor=prediction_results['heatmap_prediction'],
                ellipse_params_pred=prediction_results['predicted_ellipse_params'],
                title=f"Prediction for {os.path.basename(image_path)} | HC: {prediction_results['predicted_hc']:.2f}",
                save_path=os.path.join(output_dir, f"prediction_{os.path.basename(image_path).split('.')[0]}.png") if save_output else None,
                save_heatmap_path=os.path.join(output_dir, f"heatmap_{os.path.basename(image_path).split('.')[0]}.png") if save_output else None
            )
            
            if save_output:
                print(f"Prediction visualization saved to {os.path.join(output_dir, f'prediction_{os.path.basename(image_path).split('.')[0]}.png')}")


        except FileNotFoundError as e:
            print(f"Error: {e}")
        except ValueError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")


if __name__ == '__main__':
    # Define paths to config and model checkpoint
    # Corrected paths to configs using os.path.join with project_root
    model_config_path = os.path.join(project_root, 'configs', 'model_config.yaml')
    train_config_path = os.path.join(project_root, 'configs', 'train_config.yaml')
    model_checkpoint_path = os.path.join(project_root, 'models', 'best_model.pth') 

    predictor = Predictor(model_config_path, train_config_path, model_checkpoint_path)

    # Example usage: Predict on a sample image
    # Replace with an actual path to an image in your test_data/images or any new image
    sample_image_path = os.path.join(project_root, 'data', 'test_data', '203_HC.png') # Example path, adjusted for flat structure

    predictor.predict_and_visualize(sample_image_path, save_output=True)

    # You can also use predict_single_image for programmatic access to results
    # results = predictor.predict_single_image(sample_image_path)
    # print(results['predicted_ellipse_params'])
    # print(results['predicted_hc'])
