import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class HeatmapHead(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        # Initialize bias of the final convolution layer for heatmap
        # This helps to combat extreme class imbalance by giving a prior probability
        # of a pixel being positive (e.g., -2.19 corresponds to sigmoid(x) ~ 0.1)
        if self.conv[-1].bias is not None:
            prior_prob = 0.01 # A small prior probability for the positive class
            bias_value = -torch.log(torch.tensor((1 - prior_prob) / prior_prob))
            nn.init.constant_(self.conv[-1].bias, bias_value)
            print(f"HeatmapHead: Initialized final bias to {bias_value.item():.4f}")
            
    def forward(self, x):
        x = self.conv(x)
        # Apply sigmoid to output probabilities for heatmap, crucial for Focal Loss
        x = torch.sigmoid(x)
        return x

class OffsetHead(nn.Module):
    def __init__(self, in_channels, out_channels=2): # 2 channels for x and y offsets
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.conv(x)

class EllipseHead(nn.Module):
    def __init__(self, in_channels, hidden_dims=[64, 32], out_features=3): # major_axis, minor_axis, angle
        super().__init__()
        # Global Average Pooling to reduce spatial dimensions
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        layers = []
        # Input to the first linear layer will be `in_channels` (after flattening from 1x1)
        input_dim = in_channels
        for h_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            input_dim = h_dim
        
        layers.append(nn.Linear(input_dim, out_features))
        self.fc_layers = nn.Sequential(*layers)

    def forward(self, x):
        x = self.avg_pool(x)
        x = torch.flatten(x, 1) # Flatten to (batch_size, in_channels)
        x = self.fc_layers(x)
        return x

class FetalHCModel(nn.Module):
    def __init__(self, encoder_name='resnet101', pretrained=True, 
                 decoder_channels=[256, 128, 64, 32, 16],
                 use_3d_attention=False, lambda_param=0.001):
        super().__init__()
        
        # Initialize the full Unet model from segmentation_models_pytorch
        # This includes both the encoder and the decoder.
        self.full_unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3, # Input images are now 3-channel RGB
            classes=decoder_channels[-1] # This defines the output channels of the Unet's decoder
                                        # before its default segmentation head. We will use these
                                        # features as input to our custom heads.
        )

        # Custom Heads that will take the output features from self.full_unet
        self.heatmap_head = HeatmapHead(in_channels=decoder_channels[-1])
        self.offset_head = OffsetHead(in_channels=decoder_channels[-1])
        self.ellipse_head = EllipseHead(in_channels=decoder_channels[-1])

        # Attention Module (if used)
        self.use_3d_attention = use_3d_attention
        self.lambda_param = lambda_param # This parameter is passed but needs to be used within the attention_module's logic
        if self.use_3d_attention:
            # This is a placeholder for a custom 3D attention module.
            # It should operate on the features from the Unet's decoder output.
            # For simplicity, if not a complex 3D attention, it can be a simple conv block.
            # The previous TypeError was due to `lambda_param` being a string, which is now fixed in config.
            # Here, we define a simple 2D convolutional block as a stand-in for a more complex attention.
            self.attention_module = nn.Sequential(
                nn.Conv2d(decoder_channels[-1], decoder_channels[-1], kernel_size=3, padding=1),
                nn.BatchNorm2d(decoder_channels[-1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_channels[-1], decoder_channels[-1], kernel_size=1) # Another conv to refine
            )
        else:
            self.attention_module = None

    def forward(self, x):
        # Pass the input through the full Unet model (encoder + decoder)
        features = self.full_unet(x) # This returns the output of the decoder

        # Apply attention to the decoder's output features if enabled
        if self.use_3d_attention and self.attention_module:
            features = self.attention_module(features)

        # Pass the (potentially attended) features to custom heads
        heatmap_pred = self.heatmap_head(features)
        offset_pred = self.offset_head(features)
        ellipse_params_pred = self.ellipse_head(features)

        return {
            'heatmap': heatmap_pred,
            'offset': offset_pred,
            'ellipse_params': ellipse_params_pred
        }
