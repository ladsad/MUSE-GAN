import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return x * out


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class EnhancedResidualBlock(nn.Module):
    def __init__(self, channels, use_attention=True):
        super(EnhancedResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu1 = nn.PReLU()

        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        self.use_attention = use_attention
        if use_attention:
            self.attention = CBAM(channels)

        self.prelu2 = nn.PReLU()

    def forward(self, x):
        residual = x

        out = self.prelu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.use_attention:
            out = self.attention(out)

        out = out + residual
        out = self.prelu2(out)

        return out


class ResidualDenseBlock(nn.Module):
    def __init__(self, channels, growth_rate=32):
        super(ResidualDenseBlock, self).__init__()

        self.conv1 = nn.Conv2d(channels, growth_rate, 3, padding=1)
        self.conv2 = nn.Conv2d(channels + growth_rate, growth_rate, 3, padding=1)
        self.conv3 = nn.Conv2d(channels + 2*growth_rate, growth_rate, 3, padding=1)
        self.conv4 = nn.Conv2d(channels + 3*growth_rate, growth_rate, 3, padding=1)
        self.conv5 = nn.Conv2d(channels + 4*growth_rate, channels, 3, padding=1)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.scale = 0.2

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))

        return x + self.scale * x5


class ImprovedGenerator(nn.Module):
    def __init__(self, input_channels=27, output_channels=3, base_channels=64):
        super(ImprovedGenerator, self).__init__()

        # Initial feature extraction
        self.initial_conv = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 7, padding=3),
            nn.PReLU()
        )

        # Encoder with attention
        self.enc1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.PReLU(),
            EnhancedResidualBlock(base_channels*2, use_attention=True)
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.PReLU(),
            EnhancedResidualBlock(base_channels*4, use_attention=True)
        )

        # Bottleneck with RDB
        self.bottleneck = nn.Sequential(
            ResidualDenseBlock(base_channels*4, growth_rate=64),
            ResidualDenseBlock(base_channels*4, growth_rate=64),
            ResidualDenseBlock(base_channels*4, growth_rate=64),
            CBAM(base_channels*4)
        )

        # Decoder with skip connections
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*4, base_channels*2, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.PReLU()
        )
        self.dec2_refine = EnhancedResidualBlock(base_channels*4, use_attention=True)
        self.dec2_compress = nn.Conv2d(base_channels*4, base_channels*2, 1)

        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*2, base_channels, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.PReLU()
        )
        self.dec1_refine = EnhancedResidualBlock(base_channels*2, use_attention=True)
        self.dec1_compress = nn.Conv2d(base_channels*2, base_channels, 1)

        # Progressive upsampling (4x total: 2x then 2x)
        self.upsample1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels, base_channels//2, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels//2),
            nn.PReLU(),
            nn.Conv2d(base_channels//2, base_channels//2, 3, padding=1),
            nn.BatchNorm2d(base_channels//2),
            nn.PReLU()
        )

        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels//2, base_channels//4, 4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels//4),
            nn.PReLU(),
            nn.Conv2d(base_channels//4, base_channels//4, 3, padding=1),
            nn.BatchNorm2d(base_channels//4),
            nn.PReLU()
        )

        # Final output
        self.output = nn.Sequential(
            nn.Conv2d(base_channels//4, output_channels, 7, padding=3),
            nn.Tanh()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                # Use smaller std for spectral norm compatibility
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Initial features
        x0 = self.initial_conv(x)
        
        # Encoder
        e1 = self.enc1(x0)
        e2 = self.enc2(e1)
        
        # Bottleneck
        b = self.bottleneck(e2)
        
        # Decoder with skip connections
        d2 = self.dec2(b)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2_refine(d2)
        d2 = self.dec2_compress(d2)
        
        d1 = self.dec1(d2)
        d1 = torch.cat([d1, x0], dim=1)
        d1 = self.dec1_refine(d1)
        d1 = self.dec1_compress(d1)
        
        # Progressive upsampling
        u1 = self.upsample1(d1)
        u2 = self.upsample2(u1)
        
        # Output - let tanh naturally bound output
        out = self.output(u2)
        
        # Only handle NaN as safety measure
        if torch.isnan(out).any():
            print("Warning: NaN in generator output")
            out = torch.nan_to_num(out, nan=0.0)
        
        return out


class ImprovedDiscriminator(nn.Module):
    def __init__(self, input_channels=6, base_channels=64):
        super(ImprovedDiscriminator, self).__init__()
        
        # NO INSTANCE NORMALIZATION WITH SPECTRAL NORM
        self.features = nn.Sequential(
            nn.utils.spectral_norm(
                nn.Conv2d(input_channels, base_channels, 4, stride=2, padding=1)
            ),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.utils.spectral_norm(
                nn.Conv2d(base_channels, base_channels*2, 4, stride=2, padding=1)
            ),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.utils.spectral_norm(
                nn.Conv2d(base_channels*2, base_channels*4, 4, stride=2, padding=1)
            ),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.utils.spectral_norm(
                nn.Conv2d(base_channels*4, base_channels*8, 4, stride=2, padding=1)
            ),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.utils.spectral_norm(
                nn.Conv2d(base_channels*8, base_channels*8, 4, stride=1, padding=1)
            ),
            nn.LeakyReLU(0.2, inplace=True),
        )
        
        self.classifier = nn.utils.spectral_norm(
            nn.Conv2d(base_channels*8, 1, 4, stride=1, padding=1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = torch.clamp(x, -2, 2)  # Input clamping is OK
        features = self.features(x)
        output = self.classifier(features)
        
        # Clip logits to safe range for BCEWithLogitsLoss
        # Range [-15, 15] prevents sigmoid overflow
        output = torch.clamp(output, -15, 15)
        return output
