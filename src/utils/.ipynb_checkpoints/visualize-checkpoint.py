import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
import os # Import os for path handling
from .ellipse_utils import calculate_hc_from_ellipse_params # Import calculate_hc_from_ellipse_params

def denormalize_image(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Denormalizes a PyTorch image tensor to be displayable (0-255 uint8).
    Assumes image_tensor is (C, H, W) and normalized with given mean/std.
    Args:
        image_tensor (torch.Tensor): Normalized image tensor.
        mean (list): Mean values used for normalization.
        std (list): Standard deviation values used for normalization.
    Returns:
        np.array: Denormalized image in HWC format, uint8, 0-255, BGR channels.
    """
    # Ensure tensor is on CPU and convert to numpy
    image_np = image_tensor.cpu().numpy()

    # Reshape to HWC if it's CHW
    if image_np.shape[0] == 3: # RGB
        image_np = np.transpose(image_np, (1, 2, 0))
    elif image_np.shape[0] == 1: # Grayscale
        # If it's a 1-channel image, convert to 3 channels by repeating
        image_np = np.transpose(image_np, (1, 2, 0)).squeeze(axis=2) # Remove channel dim for grayscale
        image_np = np.stack([image_np, image_np, image_np], axis=-1) # Convert to 3 identical channels
    
    # Denormalize
    mean = np.array(mean).reshape(1, 1, 3)
    std = np.array(std).reshape(1, 1, 3)
    
    image_np = image_np * std + mean

    # Scale to 0-255 and convert to uint8
    image_np = np.clip(image_np * 255.0, 0, 255).astype(np.uint8)
    
    # Convert from RGB (matplotlib default) to BGR (OpenCV default) for drawing functions
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Ensure the array is C-contiguous for OpenCV operations
    return np.ascontiguousarray(image_bgr)

def visualize_heatmap(image_tensor, heatmap_tensor, title="Heatmap Prediction"):
    """
    Visualizes the original image with the predicted heatmap overlaid.
    Args:
        image_tensor (torch.Tensor): Original image tensor (C, H, W).
        heatmap_tensor (torch.Tensor): Predicted heatmap tensor (1, H_out, W_out).
        title (str): Title for the plot.
    """
    # Denormalize and convert image to HWC, uint8, BGR
    image_display = denormalize_image(image_tensor)
    
    # Resize heatmap to original image size for overlay
    heatmap_display = heatmap_tensor.squeeze().cpu().numpy()
    heatmap_display = cv2.resize(heatmap_display, (image_display.shape[1], image_display.shape[0]), 
                                 interpolation=cv2.INTER_LINEAR)
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    # Convert image_display from BGR to RGB for matplotlib.imshow
    ax.imshow(cv2.cvtColor(image_display, cv2.COLOR_BGR2RGB))
    ax.imshow(heatmap_display, cmap='jet', alpha=0.5) # Overlay heatmap with transparency
    ax.set_title(title)
    ax.axis('off')
    plt.colorbar(ax.imshow(heatmap_display, cmap='jet'), ax=ax, label='Confidence') # Add colorbar to the heatmap
    plt.close(fig) # Close the figure to free memory

def visualize_ellipse(image_tensor, ellipse_params, title="Ellipse Prediction", color=(0, 255, 0), thickness=2):
    """
    Visualizes the original image with a predicted ellipse drawn on it.
    Args:
        image_tensor (torch.Tensor): Original image tensor (C, H, W).
        ellipse_params (dict): Dictionary with 'center_x', 'center_y', 'major_axis', 'minor_axis', 'angle'.
        title (str): Title for the plot.
        color (tuple): Color for the ellipse (B, G, R) for OpenCV.
        thickness (int): Line thickness for the ellipse.
    """
    # Denormalize and convert image to HWC, uint8, BGR
    image_display = denormalize_image(image_tensor)
    
    cx = ellipse_params['center_x']
    cy = ellipse_params['center_y']
    major_axis = ellipse_params['major_axis']
    minor_axis = ellipse_params['minor_axis']
    angle_rad = ellipse_params['angle']

    # Check for invalid ellipse parameters before drawing
    if not (major_axis > 0 and minor_axis > 0 and not np.isnan(cx) and not np.isnan(cy)):
        print(f"WARNING: Ellipse parameters are invalid for drawing in visualize_ellipse: major={major_axis}, minor={minor_axis}, cx={cx}, cy={cy}")
        # If parameters are invalid, return the original image display without drawing
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.imshow(cv2.cvtColor(image_display, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title} (No Ellipse Drawn - Invalid Params)")
        ax.axis('off')
        plt.close(fig)
        return

    angle_deg = np.degrees(angle_rad)
    angle_deg = angle_deg % 360
    if angle_deg < 0:
        angle_deg += 360

    # Ensure major_axis is always larger for plotting consistency
    if minor_axis > major_axis:
        major_axis, minor_axis = minor_axis, major_axis
        angle_deg += 90 # Adjust angle by 90 degrees if axes swapped
        angle_deg = angle_deg % 360 # Keep within 0-360

    # Draw ellipse using OpenCV
    cv2.ellipse(image_display, 
                (int(cx), int(cy)), 
                (int(major_axis / 2), int(minor_axis / 2)), # Axes are radii for cv2.ellipse
                angle_deg, 
                0, 360, 
                color, 
                thickness, 
                cv2.LINE_AA)

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    # imshow expects RGB for 3-channel, or grayscale for 2-channel.
    # Since image_display is BGR, convert to RGB for matplotlib.
    ax.imshow(cv2.cvtColor(image_display, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis('off')
    plt.close(fig) # Close the figure to free memory

def visualize_combined(image_tensor, heatmap_tensor, ellipse_params_pred, ellipse_params_gt=None, title="Combined Prediction", save_path=None, save_heatmap_path=None):
    """
    Visualizes the image with heatmap overlay and predicted/ground truth ellipses.
    Args:
        image_tensor (torch.Tensor): Original image tensor (C, H, W).
        heatmap_tensor (torch.Tensor): Predicted heatmap tensor (1, H_out, W_out).
        ellipse_params_pred (dict): Predicted ellipse parameters.
        ellipse_params_gt (dict, optional): Ground truth ellipse parameters.
        title (str): Title for the plot.
        save_path (str, optional): Full path to save the combined figure (e.g., "output/image.png").
                                   If None, the figure is not saved.
        save_heatmap_path (str, optional): Full path to save the heatmap-only figure.
                                            If None, the heatmap is not saved separately.
    """
    # Denormalize and convert image to HWC, uint8, BGR
    image_display = denormalize_image(image_tensor)
    
    # Create a copy for drawing, as cv2 functions draw in-place
    image_for_drawing = image_display.copy()

    # Resize heatmap for overlay
    heatmap_display = heatmap_tensor.squeeze().cpu().numpy()
    heatmap_display = cv2.resize(heatmap_display, (image_for_drawing.shape[1], image_for_drawing.shape[0]), 
                                 interpolation=cv2.INTER_LINEAR)
    
    # --- Save Heatmap Separately (if path provided) ---
    if save_heatmap_path:
        # Create a new figure for the heatmap only
        fig_heatmap, ax_heatmap = plt.subplots(1, 1, figsize=(8, 8))
        # Display heatmap (e.g., grayscale or a colormap)
        ax_heatmap.imshow(heatmap_display, cmap='gray') # 'gray' or 'jet'
        ax_heatmap.set_title(f"Heatmap: {title}")
        ax_heatmap.axis('off')
        plt.colorbar(ax_heatmap.imshow(heatmap_display, cmap='gray'), ax=ax_heatmap, label='Confidence')
        plt.savefig(save_heatmap_path, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig_heatmap) # Close the heatmap figure
        # print(f"Heatmap visualization saved to {save_heatmap_path}") # Removed to reduce console spam


    # --- Combined Visualization ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    # Convert image_for_drawing from BGR to RGB for matplotlib.
    ax.imshow(cv2.cvtColor(image_for_drawing, cv2.COLOR_BGR2RGB))
    ax.imshow(heatmap_display, cmap='jet', alpha=0.5)

    # Draw predicted ellipse (e.g., green)
    if ellipse_params_pred:
        cx_p = float(ellipse_params_pred['center_x'])
        cy_p = float(ellipse_params_pred['center_y'])
        major_p = float(ellipse_params_pred['major_axis'])
        minor_p = float(ellipse_params_pred['minor_axis'])
        angle_p = float(ellipse_params_pred['angle'])

        # --- Debugging print for predicted ellipse ---
        # print(f"DEBUG: Pred Ellipse - cx:{cx_p:.2f}, cy:{cy_p:.2f}, major:{major_p:.2f}, minor:{minor_p:.2f}, angle:{angle_p:.2f}")

        # Check for invalid ellipse parameters before drawing
        if major_p > 0 and minor_p > 0 and not np.isnan(cx_p) and not np.isnan(cy_p) and np.isfinite(cx_p) and np.isfinite(cy_p):
            # Convert angle to degrees and normalize for OpenCV
            angle_deg_p = np.degrees(angle_p)
            angle_deg_p = angle_deg_p % 360
            if angle_deg_p < 0: angle_deg_p += 360
            
            # Ensure major_p is always larger for plotting consistency
            if minor_p > major_p:
                major_p, minor_p = minor_p, major_p
                angle_deg_p += 90
                angle_deg_p = angle_deg_p % 360

            cv2.ellipse(image_for_drawing, # Draw on the copy
                        (int(round(cx_p)), int(round(cy_p))), # Round to nearest integer
                        (int(round(major_p / 2)), int(round(minor_p / 2))), # Radii for cv2.ellipse
                        angle_deg_p, 
                        0, 360, 
                        (0, 255, 0), # Green for predicted (B,G,R)
                        2, 
                        cv2.LINE_AA)
            ax.text(cx_p + 10, cy_p - 10, f"Pred HC: {calculate_hc_from_ellipse_params(major_p, minor_p).item():.2f}", 
                    color='green', fontsize=10, bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        else:
            print(f"WARNING: Predicted ellipse parameters are invalid for drawing: major={major_p}, minor={minor_p}, cx={cx_p}, cy={cy_p}")


    # Draw ground truth ellipse (e.g., red)
    if ellipse_params_gt:
        cx_g = float(ellipse_params_gt['center_x'])
        cy_g = float(ellipse_params_gt['center_y'])
        major_g = float(ellipse_params_gt['major_axis'])
        minor_g = float(ellipse_params_gt['minor_axis'])
        angle_g = float(ellipse_params_gt['angle'])

        # --- Debugging print for ground truth ellipse ---
        # print(f"DEBUG: GT Ellipse - cx:{cx_g:.2f}, cy:{cy_g:.2f}, major:{major_g:.2f}, minor:{minor_g:.2f}, angle:{angle_g:.2f}")

        # Check for invalid ellipse parameters before drawing
        if major_g > 0 and minor_g > 0 and not np.isnan(cx_g) and not np.isnan(cy_g) and np.isfinite(cx_g) and np.isfinite(cy_g):
            # Convert angle to degrees and normalize for OpenCV
            angle_deg_g = np.degrees(angle_g)
            angle_deg_g = angle_deg_g % 360
            if angle_deg_g < 0: angle_deg_g += 360

            # Ensure major_g is always larger for plotting consistency
            if minor_g > major_g:
                major_g, minor_g = minor_g, major_g
                angle_deg_g += 90
                angle_deg_g = angle_deg_g % 360

            cv2.ellipse(image_for_drawing, # Draw on the copy
                        (int(round(cx_g)), int(round(cy_g))), # Round to nearest integer
                        (int(round(major_g / 2)), int(round(minor_g / 2))), # Radii for cv2.ellipse
                        angle_deg_g, 
                        0, 360, 
                        (0, 0, 255), # Red for ground truth (B,G,R)
                        2, 
                        cv2.LINE_AA)
            ax.text(cx_g + 10, cy_g + 10, f"GT HC: {calculate_hc_from_ellipse_params(major_g, minor_g).item():.2f}", 
                    color='red', fontsize=10, bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        else:
            print(f"WARNING: Ground Truth ellipse parameters are invalid for drawing: major={major_g}, minor={minor_g}, cx={cx_g}, cy={cy_g}")


    ax.set_title(title)
    ax.axis('off')
    
    # Save the figure if save_path is provided
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    
    # Always close the figure to free memory, regardless of whether it was saved or shown
    plt.close(fig)
