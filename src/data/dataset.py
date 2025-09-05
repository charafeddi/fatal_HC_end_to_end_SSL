import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import cv2 # For ellipse drawing and mask generation
import math # For math.pi

class LabeledFetalHCDataset(Dataset):
    def __init__(self, image_dir, annotation_dir, transform=None):
        """
        Args:
            image_dir (str): Directory with all the original ultrasound images (e.g., *_UC.png).
            annotation_dir (str): Directory with annotation mask files (e.g., *_HC_Annotation.png).
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir
        self.transform = transform
        
        # Filter for actual ultrasound image files (e.g., ending with _UC.png or just .png/.jpg if no specific suffix)
        # Assuming original images are named like 'ID_UC.png' or simply 'ID.png' and masks are 'ID_HC_Annotation.png'
        # Let's be explicit and look for images that are NOT annotations themselves.
        # A more robust way would be to list all image files and then try to find their corresponding annotation.
        
        # Let's list all potential image files and then pair them with masks
        all_image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        self.samples = []
        for img_name in all_image_files:
            # Try to get the base ID from the image name
            # Example: '203_UC.png' -> '203'
            # Example: '470_HC.png' (if this is an original image, not a mask) -> '470'
            
            # This logic assumes the ultrasound image filename starts with the numeric ID
            # and the mask filename is ID_HC_Annotation.png
            
            base_name_without_ext = os.path.splitext(img_name)[0]
            
            # Heuristic: If the image name itself contains '_HC_Annotation', it's likely a mask, not an original image.
            # We should only process actual ultrasound images.
            if '_hc_annotation' in base_name_without_ext.lower(): # Use .lower() for case-insensitivity
                continue # Skip if the image file itself is an annotation mask

            numeric_id = base_name_without_ext.split('_')[0] # Get 'ID' part

            # Construct the expected annotation mask filename
            annotation_mask_name = numeric_id + '_HC_Annotation.png'
            annotation_path_mask = os.path.join(annotation_dir, annotation_mask_name)

            if os.path.exists(annotation_path_mask):
                self.samples.append({
                    'image_path': os.path.join(image_dir, img_name), # This is the path to the ultrasound image
                    'annotation_path': annotation_path_mask # This is the path to the mask annotation
                })
            else:
                # If no annotation found, skip this image for LabeledFetalHCDataset
                # print(f"Warning: No annotation mask found for {img_name} at {annotation_path_mask}. Skipping.")
                pass 

        if not self.samples:
            raise RuntimeError(f"Found 0 labeled image-annotation pairs in {image_dir} and {annotation_dir}. "
                               "Please check your data paths and file naming conventions (expecting ultrasound images like '[ID]_UC.png' and masks like '[ID]_HC_Annotation.png').")
        
        print(f"Found {len(self.samples)} labeled image-annotation pairs.")

    def __len__(self):
        return len(self.samples)

    def _extract_ellipse_from_mask(self, mask_path):
        """
        Loads a binary mask image and extracts ellipse parameters by finding contours
        and fitting an ellipse.
        Args:
            mask_path (str): Path to the binary mask image (.png).
        Returns:
            dict: Dictionary with 'center_x', 'center_y', 'major_axis', 'minor_axis', 'angle' (radians),
                  or None if no valid ellipse can be extracted.
        """
        try:
            # Load mask as grayscale (assuming it's a binary mask)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"WARNING: Could not load mask image from {mask_path}. Check file existence and permissions.")
                return None
            
            # Ensure mask is binary (0 or 255) and convert to 8-bit for findContours
            # Use a higher threshold to be sure to get the white ellipse
            _, binary_mask = cv2.threshold(mask, 100, 255, cv2.THRESH_BINARY) # Threshold at 100 instead of 127

            # Find contours
            # cv2.findContours can modify the input mask, so use a copy if needed
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                # print(f"WARNING: No contours found in mask {mask_path}. Mask might be empty or all black.")
                return None # No contours found

            # Find the largest contour (assuming it corresponds to the fetal head)
            largest_contour = max(contours, key=cv2.contourArea)

            # A minimum number of points is required to fit an ellipse (at least 5)
            if len(largest_contour) < 5:
                # print(f"WARNING: Contour in mask {mask_path} has less than 5 points. Cannot fit ellipse.")
                return None

            # Fit ellipse to the largest contour
            # ellipse_fit returns ((center_x, center_y), (major_axis, minor_axis), angle_degrees)
            # where axes are diameters and angle is degrees from x-axis.
            ellipse_fit = cv2.fitEllipse(largest_contour)

            # Extract parameters
            center_x, center_y = ellipse_fit[0]
            axis1, axis2 = ellipse_fit[1]
            angle_degrees = ellipse_fit[2] # Angle in degrees

            major_axis = max(axis1, axis2)
            minor_axis = min(axis1, axis2)

            # Convert angle from degrees to radians.
            angle_rad = math.radians(angle_degrees)

            # --- Add validation for extracted parameters ---
            # Check for non-positive or extremely small axes
            if major_axis <= 0 or minor_axis <= 0:
                # print(f"WARNING: Extracted ellipse axes are non-positive in {mask_path}: Major={major_axis}, Minor={minor_axis}")
                return None
            
            # Check for NaN values (though unlikely after int conversion, good practice)
            if np.isnan(center_x) or np.isnan(center_y) or np.isnan(major_axis) or np.isnan(minor_axis) or np.isnan(angle_rad):
                # print(f"WARNING: Extracted ellipse parameters contain NaN in {mask_path}.")
                return None

            # print(f"DEBUG: Successfully extracted ellipse from {mask_path}: cx={center_x:.2f}, cy={center_y:.2f}, major={major_axis:.2f}, minor={minor_axis:.2f}, angle_rad={angle_rad:.2f}")
            
            return {
                'center_x': float(center_x),
                'center_y': float(center_y),
                'major_axis': float(major_axis),
                'minor_axis': float(minor_axis),
                'angle': float(angle_rad)
            }
        except Exception as e:
            print(f"ERROR: Failed to extract ellipse from mask {mask_path}: {e}")
            return None

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample_info = self.samples[idx]
        img_path = sample_info['image_path'] # This is now guaranteed to be the ultrasound image
        annotation_path = sample_info['annotation_path'] # This is the mask path

        # Load original ultrasound image
        image = Image.open(img_path).convert('RGB') # Ensure 3 channels for ResNet
        original_image = image.copy() # Keep a copy of the original PIL image

        # Extract annotations from the mask image
        annotations = self._extract_ellipse_from_mask(annotation_path)
        # annotations will be a dict of ellipse params or None

        sample = {
            'image': image, # This is the PIL image that will be transformed
            'annotations': annotations, # This will be None if no valid ellipse extracted
            'image_path': img_path, # Path to the original ultrasound image
            'original_image': original_image # Add original_image to the sample
        }

        if self.transform:
            # Convert PIL Image to NumPy array (Albumentations expects NumPy)
            image_np = np.array(image)
            transformed = self.transform(image=image_np)
            sample['image'] = transformed['image'] # Update with transformed image tensor
            # Note: ellipse_params are not image data, so they are not passed to Albumentations.
            # They remain in sample['annotations'] as is.

        return sample

class UnlabeledFetalHCDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        """
        Args:
            image_dir (str): Directory with all the unlabeled images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.image_dir = image_dir
        self.transform = transform
        self.image_filenames = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Filter out any annotation masks that might be in the unlabeled_data folder by mistake
        self.image_filenames = [f for f in self.image_filenames if '_Annotation' not in f.lower()]

        if not self.image_filenames:
            raise RuntimeError(f"Found 0 unlabeled images in {image_dir}. "
                               "Please check your data paths.")
        
        print(f"Found {len(self.image_filenames)} unlabeled images.")

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Load image
        image = Image.open(img_path).convert('RGB') # Ensure 3 channels for ResNet
        original_image = image.copy() # Keep a copy of the original PIL image

        sample = {
            'image': image,
            'annotations': None, # Unlabeled data has no annotations
            'image_path': img_path,
            'original_image': original_image # Add original_image to the sample
        }

        if self.transform:
            # Convert PIL Image to NumPy array (Albumentations expects NumPy)
            # And pass as keyword argument 'image'
            image_np = np.array(image)
            transformed = self.transform(image=image_np)
            sample['image'] = transformed['image'] # Update with transformed image tensor

        return sample

def custom_collate_fn(batch):
    """
    Custom collate function to handle samples with potentially missing annotations
    and to correctly batch images and annotations.
    """
    images = []
    annotations = []
    image_paths = []
    original_images = [] # Collect original images

    for sample in batch:
        images.append(sample['image'])
        annotations.append(sample['annotations']) # Keep annotations as a list of dicts/None
        image_paths.append(sample['image_path'])
        original_images.append(sample['original_image']) # Collect original images

    # Stack images into a single tensor
    images_tensor = torch.stack(images, 0)

    # Return a dictionary with all collected batch data
    return {
        'image': images_tensor,
        'annotations': annotations, # This is a list of dicts or None for each sample
        'image_path': image_paths, # This is a list of strings
        'original_image': original_images # This is a list of PIL Images
    }
