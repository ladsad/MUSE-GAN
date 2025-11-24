import torch
import torch.nn.functional as F
import os

def prepare_discriminator_input(hr_image, lr_vision_features):
    # Ensure inputs are in reasonable range
    hr_image = torch.clamp(hr_image, -1, 1)
    lr_vision_features = torch.clamp(lr_vision_features, 0, 1)
    
    # Interpolate to match spatial dimensions
    hr_vision_features = F.interpolate(
        lr_vision_features, 
        size=hr_image.shape[2:],
        mode='bilinear', 
        align_corners=False
    )
    
    # Normalize to same range as hr_image
    hr_vision_features = torch.clamp(hr_vision_features * 2 - 1, -1, 1)
    
    # Concatenate without additional clamping
    discriminator_input = torch.cat([hr_image, hr_vision_features], dim=1)
    
    # Handle any NaN values
    if torch.isnan(discriminator_input).any():
        discriminator_input = torch.nan_to_num(discriminator_input, 0.0)
    
    return discriminator_input

def compute_gradient_penalty(discriminator, real_samples, fake_samples, device):
    # Random weight for interpolation
    alpha = torch.rand(real_samples.size(0), 1, 1, 1, device=device)
    
    # Interpolate between real and fake
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    
    d_interpolates = discriminator(interpolates)
    
    fake = torch.ones(d_interpolates.size(), device=device, requires_grad=False)
    
    # Get gradient w.r.t. interpolates
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    
    return gradient_penalty

def extract_batch_components(batch, device):
    lr_input = batch['input'].to(device)
    hr_target = batch['target'].to(device)

    # Extract vision features (last 3 channels)
    vision_features = lr_input[:, -3:, :, :]

    return lr_input, hr_target, vision_features


def create_labels(batch_size, output_shape, device, label_type='real', smoothing=0.1):
    if label_type == 'real':
        # Label smoothing for real images
        labels = torch.ones(batch_size, 1, output_shape[2], output_shape[3], device=device)
        if smoothing > 0:
            labels = labels * (1.0 - smoothing) + smoothing * 0.5
    else:
        # Add noise to fake labels
        labels = torch.zeros(batch_size, 1, output_shape[2], output_shape[3], device=device)
        if smoothing > 0:
            labels = labels + smoothing * torch.rand_like(labels)

    return labels


class GradientClipping:
    @staticmethod
    def clip_gradients(model, max_norm=1.0):
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        return total_norm.item()


class LossTracker:
    def __init__(self):
        self.losses = {
            'd_loss': [],
            'g_loss': [],
            'adv_loss': [],
            'content_loss': [],
            'spectral_loss': [],
            'perceptual_loss': []
        }

    def update(self, losses_dict):
        for key, value in losses_dict.items():
            if key in self.losses:
                self.losses[key].append(value)

    def get_average(self, window=10):
        averages = {}
        for key, values in self.losses.items():
            if len(values) > 0:
                recent_values = values[-window:]
                averages[key] = sum(recent_values) / len(recent_values)
            else:
                averages[key] = 0.0
        return averages

    def reset(self):
        for key in self.losses:
            self.losses[key] = []

def save_checkpoint(generator, discriminator, gen_optimizer, disc_optimizer, 
                   epoch, checkpoint_dir, filename):
    """
    Save model checkpoint with all training state.
    
    Args:
        generator: Generator model
        discriminator: Discriminator model
        gen_optimizer: Generator optimizer
        disc_optimizer: Discriminator optimizer
        epoch: Current epoch number
        checkpoint_dir: Directory to save checkpoint
        filename: Filename for the checkpoint
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'gen_optimizer_state_dict': gen_optimizer.state_dict(),
        'disc_optimizer_state_dict': disc_optimizer.state_dict(),
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")
