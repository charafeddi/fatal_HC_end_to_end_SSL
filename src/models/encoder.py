import torch
import torch.nn as nn
import torchvision.models as models

class ResNetEncoder(nn.Module):
    """
    CNN Encoder using ResNet architecture.
    Can load pre-trained weights.
    Assumes input is 3-channel, as handled by ToTensor transform for grayscale images.
    Extracts features from different stages of the ResNet backbone.
    """
    def __init__(self, encoder_name='resnet101', pretrained=True):
        super(ResNetEncoder, self).__init__()

        # Validate encoder_name
        if encoder_name not in ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']:
            raise ValueError(f"Unsupported encoder_name: {encoder_name}. Choose from resnet18, resnet34, resnet50, resnet101, resnet152.")

        # Load the specified ResNet model
        if encoder_name == 'resnet18':
            self.resnet = models.resnet18(pretrained=pretrained)
        elif encoder_name == 'resnet34':
            self.resnet = models.resnet34(pretrained=pretrained)
        elif encoder_name == 'resnet50':
            self.resnet = models.resnet50(pretrained=pretrained)
        elif encoder_name == 'resnet101':
            self.resnet = models.resnet101(pretrained=pretrained)
        elif encoder_name == 'resnet152':
            self.resnet = models.resnet152(pretrained=pretrained)

        # IMPORTANT: The ToTensor transform in src/data/transforms.py is responsible
        # for converting 1-channel grayscale images to 3-channel by repeating the channel.
        # Therefore, the input to this encoder is always expected to be 3 channels,
        # which matches the default input of pre-trained ResNet models.
        # No special adaptation of conv1 is needed here, as the input is already 3-channel.

        # Define the layers to extract features from (conv1-5 as per paper)
        # ResNet structure: conv1, layer1, layer2, layer3, layer4
        self.conv1 = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu,
            self.resnet.maxpool
        )
        self.layer1 = self.resnet.layer1
        self.layer2 = self.resnet.layer2
        self.layer3 = self.resnet.layer3
        self.layer4 = self.resnet.layer4

    def forward(self, x):
        """
        Forward pass through the ResNet encoder.
        Returns a dictionary of feature maps from different stages.
        x is expected to be (B, 3, H, W) after preprocessing.
        """
        c1 = self.conv1(x)      # Output of conv1, bn1, relu, maxpool
        c2 = self.layer1(c1)    # Output of layer1
        c3 = self.layer2(c2)    # Output of layer2
        c4 = self.layer3(c3)    # Output of layer3
        c5 = self.layer4(c4)    # Output of layer4

        # Return feature maps for potential skip connections and heads
        # These are used in the U-shaped architecture for feature fusion.
        return {
            'c1': c1, # Typically 1/4 resolution (after maxpool) - e.g., 64 channels for ResNet101
            'c2': c2, # Typically 1/4 resolution - e.g., 256 channels for ResNet101
            'c3': c3, # Typically 1/8 resolution - e.g., 512 channels for ResNet101
            'c4': c4, # Typically 1/16 resolution - e.g., 1024 channels for ResNet101
            'c5': c5  # Typically 1/32 resolution - e.g., 2048 channels for ResNet101
        }

