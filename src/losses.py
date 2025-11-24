import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class StableSpectralAngleMapper(nn.Module):
    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, pred, target):
        # Flatten spatial dimensions
        pred_flat = pred.view(pred.size(0), pred.size(1), -1)
        target_flat = target.view(target.size(0), target.size(1), -1)
        
        # Normalize with numerical stability
        pred_norm = F.normalize(pred_flat, p=2, dim=1, eps=self.epsilon)
        target_norm = F.normalize(target_flat, p=2, dim=1, eps=self.epsilon)
        
        # Compute cosine similarity
        cos_sim = torch.sum(pred_norm * target_norm, dim=1)
        
        # Use 1 - cos_sim instead of acos(cos_sim)
        # This is mathematically equivalent for optimization purposes:
        # - When cos_sim = 1 (perfect match), loss = 0
        # - When cos_sim = 0 (perpendicular), loss = 1
        # - When cos_sim = -1 (opposite), loss = 2
        # 
        # Most importantly: gradient is constant -1, always stable!
        loss = 1.0 - cos_sim
        
        return torch.mean(loss)


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(pretrained=True)
        
        # Use multiple layers for multi-scale features
        self.slice1 = nn.Sequential(*list(vgg.features)[:9]) # relu2_2
        self.slice2 = nn.Sequential(*list(vgg.features)[9:18]) # relu3_4
        self.slice3 = nn.Sequential(*list(vgg.features)[18:27]) # relu4_4
        self.slice4 = nn.Sequential(*list(vgg.features)[27:36]) # relu5_4
        
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, pred, target):
        # Scale from [-1,1] to [0,1] for VGG
        pred = (pred + 1) / 2
        target = (target + 1) / 2
        
        # Extract multi-scale features
        pred_f3 = self.slice2(self.slice1(pred))
        pred_f5 = self.slice4(self.slice3(pred_f3))
        target_f3 = self.slice2(self.slice1(target))
        target_f5 = self.slice4(self.slice3(target_f3))
        
        # Combine losses from multiple scales
        loss = F.l1_loss(pred_f3, target_f3) + F.l1_loss(pred_f5, target_f5)
        return loss

class StableCompositeLoss(nn.Module):
    def __init__(self, 
                 lambda_content=1.0,
                 lambda_spectral=0.1,
                 lambda_perceptual=0.1,  # Ignored
                 use_perceptual=False):   # Ignored
        super().__init__()
        
        self.lambda_content = lambda_content
        self.lambda_spectral = lambda_spectral
        # DON'T initialize perceptual loss at all
        self.use_perceptual = False  # Hardcoded to False
        
        # Loss components
        self.adversarial_loss = nn.BCEWithLogitsLoss()
        self.content_loss = nn.L1Loss()
        self.spectral_loss = StableSpectralAngleMapper()
        # NO PerceptualLoss initialization
    
    def forward(self, pred_hr, target_hr, discriminator_output, target_labels, return_components=True):
        # Adversarial loss
        adv_loss = self.adversarial_loss(discriminator_output, target_labels)
        
        # Scale target_hr to match pred_hr range (tanh output is [-1,1])
        target_hr_scaled = target_hr * 2 - 1
        
        # CLAMP both to ensure same range
        pred_hr_safe = torch.clamp(pred_hr, -1, 1)
        target_hr_scaled = torch.clamp(target_hr_scaled, -1, 1)
        
        # Content loss (L1)
        content_loss = self.content_loss(pred_hr_safe, target_hr_scaled)
        
        # Spectral fidelity loss
        spectral_loss = self.spectral_loss(pred_hr_safe, target_hr_scaled)
        
        # NO perceptual loss
        perceptual_loss = torch.tensor(0.0, device=pred_hr.device)
        
        # Combined loss
        total_loss = (
            adv_loss + 
            self.lambda_content * content_loss + 
            self.lambda_spectral * spectral_loss
        )
        
        if return_components:
            return {
                'total': total_loss,
                'adversarial': adv_loss,
                'content': content_loss,
                'spectral': spectral_loss,
                'perceptual': perceptual_loss
            }
        else:
            return total_loss
