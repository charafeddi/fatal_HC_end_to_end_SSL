import torch
import torch.nn as nn

class HeatmapHead(nn.Module):
    """
    Predicts the 2D Gaussian heatmap for the fetal head center.
    The output is a single-channel heatmap with values between 0 and 1.
    """
    def __init__(self, in_channels, out_channels=1):
        super(HeatmapHead, self).__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1),
            nn.Sigmoid() # Output values between 0 and 1 for heatmap
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input feature map from the decoder.
                              Expected shape: (B, C, H_out, W_out)
        Returns:
            torch.Tensor: Predicted heatmap. Shape: (B, 1, H_out, W_out)
        """
        return self.head(x)

class OffsetHead(nn.Module):
    """
    Predicts the pixel-wise offset for the fetal head center.
    The output is a 2-channel map (delta_x, delta_y).
    """
    def __init__(self, in_channels, out_channels=2):
        super(OffsetHead, self).__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
            # No activation here, as offsets can be positive or negative
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input feature map from the decoder.
                              Expected shape: (B, C, H_out, W_out)
        Returns:
            torch.Tensor: Predicted offset map. Shape: (B, 2, H_out, W_out)
        """
        return self.head(x)

class RegressionHead(nn.Module):
    """
    Predicts the ellipse parameters (major_axis, minor_axis, angle) for each potential head center.
    The output is a 3-channel map.
    """
    def __init__(self, in_channels, out_channels=3): # 3 for (major_axis, minor_axis, angle)
        super(RegressionHead, self).__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
            # No activation here, as parameters can be various ranges.
            # Scaling/activation for specific ranges (e.g., positive for axes)
            # will be handled in the main model or post-processing.
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input feature map from the decoder.
                              Expected shape: (B, C, H_out, W_out)
        Returns:
            torch.Tensor: Predicted ellipse parameters map. Shape: (B, 3, H_out, W_out)
                          Channels correspond to (major_axis, minor_axis, angle).
        """
        return self.head(x)

