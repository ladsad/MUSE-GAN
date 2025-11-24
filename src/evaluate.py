import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
from scipy import linalg
from torchvision import models

class SpectralAngleMapper:
    def __init__(self, epsilon=1e-7):
        self.epsilon = epsilon
    
    def __call__(self, pred, target):
        pred_flat = pred.view(pred.size(0), pred.size(1), -1)
        target_flat = target.view(target.size(0), target.size(1), -1)
        
        dot_product = torch.sum(pred_flat * target_flat, dim=1)
        pred_norm = torch.sqrt(torch.sum(pred_flat ** 2, dim=1) + self.epsilon)
        target_norm = torch.sqrt(torch.sum(target_flat ** 2, dim=1) + self.epsilon)
        
        cos_theta = dot_product / (pred_norm * target_norm + self.epsilon)
        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
        
        angle_rad = torch.acos(cos_theta)
        angle_deg = torch.rad2deg(angle_rad)
        
        return torch.mean(angle_deg).item()

class LPIPSMetric:
    def __init__(self, net='alex', device='cuda'):
        self.device = device
        self.lpips_fn = lpips.LPIPS(net=net).to(device)
        self.lpips_fn.eval()
        for param in self.lpips_fn.parameters():
            param.requires_grad = False
    
    def __call__(self, pred, target):
        # LPIPS expects inputs in range [-1, 1]
        pred_scaled = pred * 2 - 1
        target_scaled = target * 2 - 1
        with torch.no_grad():
            lpips_score = self.lpips_fn(pred_scaled, target_scaled)
        return lpips_score.mean().item()

class InceptionFeatureExtractor(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        inception = models.inception_v3(pretrained=True)
        inception.eval()
        
        self.feature_extractor = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
            nn.AdaptiveAvgPool2d(output_size=(1, 1))
        ).to(device)
        
        self.device = device
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        if x.shape[2] != 299 or x.shape[3] != 299:
            x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        
        features = self.feature_extractor(x)
        return features.squeeze(-1).squeeze(-1)

def calculate_fid(real_features, fake_features):
    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    
    ssdiff = np.sum((mu1 - mu2) ** 2)
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

class FIDMetric:
    def __init__(self, device='cuda'):
        self.device = device
        self.feature_extractor = InceptionFeatureExtractor(device=device)
        self.real_features = []
        self.fake_features = []
    
    def update(self, real_images, fake_images):
        with torch.no_grad():
            real_feat = self.feature_extractor(real_images)
            fake_feat = self.feature_extractor(fake_images)
            
            self.real_features.append(real_feat.cpu().numpy())
            self.fake_features.append(fake_feat.cpu().numpy())
    
    def compute(self):
        real_features = np.concatenate(self.real_features, axis=0)
        fake_features = np.concatenate(self.fake_features, axis=0)
        return calculate_fid(real_features, fake_features)
    
    def reset(self):
        self.real_features = []
        self.fake_features = []

def evaluate_all_metrics(generator, test_loader, device='cuda', 
                        compute_fid=True, lpips_net='alex'):
    """
    Comprehensive evaluation with all 5 metrics.
    """
    generator.eval()
    
    # Initialize metrics
    sam_metric = SpectralAngleMapper()
    lpips_metric = LPIPSMetric(net=lpips_net, device=device)
    fid_metric = FIDMetric(device=device) if compute_fid else None
    
    # Accumulators
    psnr_scores = []
    ssim_scores = []
    sam_scores = []
    lpips_scores = []
    
    print("="*80)
    print("COMPREHENSIVE EVALUATION - ALL METRICS")
    print("="*80)
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Metrics: PSNR, SSIM, SAM, LPIPS{', FID' if compute_fid else ''}")
    print("="*80)
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            lr_input = batch['input'].to(device)
            hr_target = batch['target'].to(device)
            
            # Generate SR image
            sr_output = generator(lr_input)
            
            # Convert from tanh range [-1, 1] to [0, 1]
            sr_output = (sr_output + 1) / 2
            sr_output = torch.clamp(sr_output, 0, 1)
            hr_target = torch.clamp(hr_target, 0, 1)
            
            # Calculate PSNR and SSIM per image
            for i in range(sr_output.size(0)):
                pred_np = sr_output[i].cpu().numpy().transpose(1, 2, 0)
                target_np = hr_target[i].cpu().numpy().transpose(1, 2, 0)
                
                pred_np = np.clip(pred_np, 0, 1)
                target_np = np.clip(target_np, 0, 1)
                
                # PSNR
                psnr_val = psnr(target_np, pred_np, data_range=1.0)
                psnr_scores.append(psnr_val)
                
                # SSIM
                ssim_val = ssim(target_np, pred_np, data_range=1.0,
                               channel_axis=2, multichannel=True)
                ssim_scores.append(ssim_val)
            
            # SAM
            sam_val = sam_metric(sr_output, hr_target)
            sam_scores.append(sam_val)
            
            # LPIPS
            lpips_val = lpips_metric(sr_output, hr_target)
            lpips_scores.append(lpips_val)
            
            # FID (accumulate features)
            if compute_fid and fid_metric is not None:
                fid_metric.update(hr_target, sr_output)
    
    # Calculate statistics
    results = {
        'psnr_mean': np.mean(psnr_scores),
        'psnr_std': np.std(psnr_scores),
        'psnr_min': np.min(psnr_scores),
        'psnr_max': np.max(psnr_scores),
        'psnr_values': psnr_scores,
        'ssim_mean': np.mean(ssim_scores),
        'ssim_std': np.std(ssim_scores),
        'ssim_min': np.min(ssim_scores),
        'ssim_max': np.max(ssim_scores),
        'ssim_values': ssim_scores,
        'sam_mean': np.mean(sam_scores),
        'sam_std': np.std(sam_scores),
        'sam_min': np.min(sam_scores),
        'sam_max': np.max(sam_scores),
        'sam_values': sam_scores,
        'lpips_mean': np.mean(lpips_scores),
        'lpips_std': np.std(lpips_scores),
        'lpips_min': np.min(lpips_scores),
        'lpips_max': np.max(lpips_scores),
        'lpips_values': lpips_scores,
        'num_samples': len(psnr_scores)
    }
    
    # Compute FID
    if compute_fid and fid_metric is not None:
        fid_score = fid_metric.compute()
        results['fid'] = fid_score
    
    # Print results
    print("\\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"Total samples evaluated: {results['num_samples']}")
    print()
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  PIXEL-LEVEL METRICS                                        │")
    print("└─────────────────────────────────────────────────────────────┘")
    print(f"  PSNR:  {results['psnr_mean']:7.4f} ± {results['psnr_std']:6.4f} dB")
    print(f"         Range: [{results['psnr_min']:7.4f}, {results['psnr_max']:7.4f}]")
    print()
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  STRUCTURAL SIMILARITY                                      │")
    print("└─────────────────────────────────────────────────────────────┘")
    print(f"  SSIM:  {results['ssim_mean']:7.4f} ± {results['ssim_std']:6.4f}")
    print(f"         Range: [{results['ssim_min']:7.4f}, {results['ssim_max']:7.4f}]")
    print()
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  SPECTRAL FIDELITY (Critical for Satellite Imagery)        │")
    print("└─────────────────────────────────────────────────────────────┘")
    print(f"  SAM:   {results['sam_mean']:7.4f} ± {results['sam_std']:6.4f} degrees")
    print(f"         Range: [{results['sam_min']:7.4f}, {results['sam_max']:7.4f}]")
    print()
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  PERCEPTUAL QUALITY                                         │")
    print("└─────────────────────────────────────────────────────────────┘")
    print(f"  LPIPS: {results['lpips_mean']:7.4f} ± {results['lpips_std']:6.4f}")
    print(f"         Range: [{results['lpips_min']:7.4f}, {results['lpips_max']:7.4f}]")
    
    if 'fid' in results:
        print()
        print("┌─────────────────────────────────────────────────────────────┐")
        print("│  DISTRIBUTION SIMILARITY (GAN Quality)                      │")
        print("└─────────────────────────────────────────────────────────────┘")
        print(f"  FID:   {results['fid']:7.4f}")
    
    print("="*80)
    
    generator.train()
    
    return results
