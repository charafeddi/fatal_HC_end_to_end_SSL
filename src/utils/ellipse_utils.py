import torch
import numpy as np
import math # Import math for radians conversion if needed elsewhere
import matplotlib.pyplot as plt # For debugging visualization
import os # For saving debug plots

def generate_gaussian_heatmap(center_x, center_y, heatmap_H, heatmap_W, sigma=10.0):
    """
    Generates a 2D Gaussian heatmap.
    Args:
        center_x (torch.Tensor or float): X-coordinate of the Gaussian center in heatmap scale.
        center_y (torch.Tensor or float): Y-coordinate of the Gaussian center in heatmap scale.
        heatmap_H (int): Height of the output heatmap.
        heatmap_W (int): Width of the output heatmap.
        sigma (float): Standard deviation of the Gaussian.
    Returns:
        torch.Tensor: A 2D heatmap tensor of shape (heatmap_H, heatmap_W).
    """
    # Create meshgrid for heatmap coordinates
    x = torch.arange(0, heatmap_W, dtype=torch.float32, device=center_x.device)
    y = torch.arange(0, heatmap_H, dtype=torch.float32, device=center_x.device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')

    # Ensure sigma is not zero or too small to avoid division by zero
    epsilon = 1e-6
    sigma_sq = sigma**2 + epsilon

    exponent = -((xx - center_x)**2 + (yy - center_y)**2) / (2 * sigma_sq)
    heatmap = torch.exp(exponent)
    
    # Normalize heatmap to [0, 1]
    # This normalization is important to ensure the peak is 1.0
    heatmap = heatmap / (heatmap.max() + epsilon)

    return heatmap

def generate_offset_map(center_x, center_y, heatmap_H, heatmap_W):
    """
    Generates 2D offset maps (x_offset, y_offset).
    Args:
        center_x (torch.Tensor or float): X-coordinate of the center in heatmap scale.
        center_y (torch.Tensor or float): Y-coordinate of the center in heatmap scale.
        heatmap_H (int): Height of the output offset map.
        heatmap_W (int): Width of the output offset map.
    Returns:
        torch.Tensor: A 2D offset map tensor of shape (2, heatmap_H, heatmap_W).
                      Channel 0 for x-offset, Channel 1 for y-offset.
    """
    # Create meshgrid for heatmap coordinates
    x = torch.arange(0, heatmap_W, dtype=torch.float32, device=center_x.device)
    y = torch.arange(0, heatmap_H, dtype=torch.float32, device=center_x.device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')

    # Calculate fractional part of the scaled center coordinates
    # For each pixel (px, py) in the heatmap, the offset is (scaled_cx - px, scaled_cy - py)
    offset_x = center_x - xx
    offset_y = center_y - yy

    # Stack to get (2, H, W) tensor
    offset_map = torch.stack([offset_x, offset_y], dim=0)

    return offset_map

def calculate_hc_from_ellipse_params(major_axis, minor_axis):
    """
    Calculates Head Circumference (HC) from major and minor axes of an ellipse.
    Uses Ramanujan's approximation.
    Args:
        major_axis (torch.Tensor or float): Length of the major axis.
        minor_axis (torch.Tensor or float): Length of the minor axis.
    Returns:
        torch.Tensor or float: Calculated Head Circumference.
    """
    # Ensure inputs are tensors for consistent operations
    if not isinstance(major_axis, torch.Tensor):
        major_axis = torch.tensor(major_axis, dtype=torch.float32)
    if not isinstance(minor_axis, torch.Tensor):
        minor_axis = torch.tensor(minor_axis, dtype=torch.float32)

    a = major_axis / 2
    b = minor_axis / 2
    
    # Ramanujan's approximation for ellipse circumference
    # Add epsilon to denominator to prevent division by zero if a+b is 0
    h = ((a - b) / (a + b + 1e-6))**2
    
    # Ensure h is not NaN or inf. Use torch.nan_to_num for tensors.
    h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Ensure argument to sqrt is non-negative
    sqrt_arg = torch.clamp(4 - 3 * h, min=0.0)
    
    hc = math.pi * (a + b) * (1 + (3 * h) / (10 + torch.sqrt(sqrt_arg)))
    return hc

def get_ellipse_points(center_x, center_y, major_axis, minor_axis, angle_rad, num_points=100):
    """
    Generates points along the perimeter of an ellipse.
    Args:
        center_x (float): X-coordinate of the ellipse center.
        center_y (float): Y-coordinate of the ellipse center.
        major_axis (float): Length of the major axis.
        minor_axis (float): Length of the minor axis.
        angle_rad (float): Rotation angle of the major axis in radians.
        num_points (int): Number of points to generate.
    Returns:
        np.array: Array of shape (num_points, 2) containing (x, y) coordinates of ellipse points.
    """
    theta = np.linspace(0, 2 * np.pi, num_points)
    
    # Parametric ellipse equations
    x_ellipse = (major_axis / 2) * np.cos(theta)
    y_ellipse = (minor_axis / 2) * np.sin(theta)
    
    # Rotate and translate
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    
    x_rotated = x_ellipse * cos_angle - y_ellipse * sin_angle
    y_rotated = x_ellipse * sin_angle + y_ellipse * cos_angle
    
    x_final = x_rotated + center_x
    y_final = y_rotated + center_y
    
    return np.stack([x_final, y_final], axis=1)

# --- Temporary Debugging Function for GT Heatmap ---
def debug_gt_heatmap_generation(output_dir="results/", filename="debug_gt_heatmap_sample.png"):
    """
    Generates a sample ground truth heatmap and saves it for inspection.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Example parameters for a 512x512 image, with center at (256, 256)
    # and a sigma of 3.0 (matching model_config)
    center_x = torch.tensor(256.0)
    center_y = torch.tensor(256.0)
    heatmap_H = 512
    heatmap_W = 512
    sigma = 15.0 # Match this with your model_config.yaml's heatmap_sigma

    print(f"Generating sample GT heatmap with center ({center_x}, {center_y}), size ({heatmap_H}, {heatmap_W}), sigma={sigma}")
    gt_heatmap = generate_gaussian_heatmap(center_x, center_y, heatmap_H, heatmap_W, sigma=sigma)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    im = ax.imshow(gt_heatmap.cpu().numpy(), cmap='hot') # Use 'hot' or 'jet' for better visibility
    ax.set_title(f"Sample GT Heatmap (Sigma: {sigma:.1f})")
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Confidence')
    
    full_path = os.path.join(output_dir, filename)
    plt.savefig(full_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"Sample GT Heatmap saved to {full_path}")

if __name__ == '__main__':
    # This block will only run if ellipse_utils.py is executed directly
    debug_gt_heatmap_generation()
