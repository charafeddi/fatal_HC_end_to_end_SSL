import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
# ImageNet statistics for normalization (standard for pre-trained models)
# These are for RGB images, but are commonly applied to 3-channel grayscale
# as the backbone expects this distribution.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_train_transforms(image_size=(512, 512)):
    """
    Defines image augmentation and preprocessing transforms for training data.
    Args:
        image_size (tuple): Target size (height, width) for resizing.
    Returns:
        A.Compose: Albumentations composition of transforms.
    """
    return A.Compose([
        A.Resize(image_size[0], image_size[1], interpolation=cv2.INTER_LINEAR), # Resize to target size
        A.HorizontalFlip(p=0.5), # Random horizontal flip
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5), # Random affine transforms
        A.OneOf([ # Apply one of these color augmentations
            A.GaussNoise(p=0.2),
            A.ISONoise(p=0.2),
            A.CLAHE(clip_limit=2, tile_grid_size=(8,8), p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.2),
            A.RandomGamma(p=0.2),
        ], p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0), # Normalize pixel values
        ToTensorV2() # Convert to PyTorch tensor (and scales to 0-1 if not already)
    ])

def get_test_transforms(image_size=(512, 512)):
    """
    Defines image preprocessing transforms for validation/test data.
    Only resizing and normalization are typically applied.
    Args:
        image_size (tuple): Target size (height, width) for resizing.
    Returns:
        A.Compose: Albumentations composition of transforms.
    """
    return A.Compose([
        A.Resize(image_size[0], image_size[1], interpolation=cv2.INTER_LINEAR), # Resize to target size
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0), # Normalize pixel values
        ToTensorV2() # Convert to PyTorch tensor (and scales to 0-1 if not already)
    ])

