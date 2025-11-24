import os
import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
from src.models import ImprovedGenerator, ImprovedDiscriminator
from src.losses import StableCompositeLoss
from src.utils import (
    prepare_discriminator_input, 
    extract_batch_components, 
    create_labels, 
    save_checkpoint
)
from src.dataset import DataPipelineManager

def train_model(generator, discriminator, train_loader, val_loader, 
                num_epochs=50, learning_rate=0.0002, device='cuda',
                checkpoint_dir='checkpoints', save_interval=5):
    
    # Initialize optimizers
    gen_optimizer = optim.Adam(
        generator.parameters(), 
        lr=learning_rate,       # Use the passed learning_rate
        betas=(0.5, 0.999),
        weight_decay=1e-5
    )
    
    disc_optimizer = optim.Adam(
        discriminator.parameters(), 
        lr=learning_rate,       # Use the passed learning_rate
        betas=(0.5, 0.999),
        weight_decay=1e-5
    )
    
    # Loss function initialization
    criterion = StableCompositeLoss(
        lambda_content=0.3,
        lambda_spectral=0.01,  # Reduced from 0.05
        lambda_perceptual=0.01,
        use_perceptual=False
    ).to(device)


    
    # Learning rate schedulers
    warmup_epochs = 2
    warmup_factor = 0.1  # Start at 10% of target LR
    
    def warmup_lambda(epoch):
        if epoch < warmup_epochs:
            return warmup_factor + (1.0 - warmup_factor) * epoch / warmup_epochs
        return 1.0
    
    gen_warmup_scheduler = optim.lr_scheduler.LambdaLR(
        gen_optimizer, lr_lambda=warmup_lambda
    )
    disc_warmup_scheduler = optim.lr_scheduler.LambdaLR(
        disc_optimizer, lr_lambda=warmup_lambda
    )
    # Add after warmup schedulers (around line 236)
    gen_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        gen_optimizer,
        T_max=num_epochs - warmup_epochs,  # 28 epochs
        eta_min=learning_rate * 0.01        # Minimum LR: 0.000002
    )
    
    disc_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        disc_optimizer,
        T_max=num_epochs - warmup_epochs,
        eta_min=learning_rate * 0.01
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_loss = float('inf')
    
    print("Starting training with stability fixes...")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print("="*80)
    
    for epoch in range(num_epochs):
        generator.train()
        discriminator.train()
        
        epoch_losses = {
            'd_loss': 0.0,
            'g_loss': 0.0,
            'adv_loss': 0.0,
            'content_loss': 0.0,
            'spectral_loss': 0.0
        }
        
        nan_count = 0
        successful_batches = 0
        d_updates = 0
        g_updates = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, batch in enumerate(progress_bar):
            try:
                batch_size = batch['input'].size(0)
                lr_input, hr_target, vision_features = extract_batch_components(batch, device)
                
                # Check for NaN in input data
                if torch.isnan(lr_input).any() or torch.isnan(hr_target).any():
                    print(f"Warning: NaN in input data at batch {batch_idx}, skipping")
                    continue
                
                # Clamp inputs
                lr_input = torch.clamp(lr_input, -10, 10)
                hr_target = torch.clamp(hr_target, 0, 1)
                vision_features = torch.clamp(vision_features, 0, 1)
                
                # =====================
                # Train Discriminator (every 2nd batch)
                # =====================
                if batch_idx % 2 == 0:  # Train D less frequently
                    disc_optimizer.zero_grad()
                    
                    # Real samples
                    real_input = prepare_discriminator_input(hr_target, vision_features)
                    
                    if torch.isnan(real_input).any() or torch.isinf(real_input).any():
                        print(f"Warning: Invalid real_input at batch {batch_idx}, skipping")
                        continue
                    
                    real_output = discriminator(real_input)
                    
                    if torch.isnan(real_output).any() or torch.isinf(real_output).any():
                        print(f"Warning: Invalid real_output at batch {batch_idx}, skipping")
                        nan_count += 1
                        if nan_count > 100:
                            print("Too many NaN errors. Stopping training.")
                            return generator, discriminator
                        continue
                    
                    real_labels = create_labels(batch_size, real_output.shape, device, 'real', smoothing=0.1)
                    
                    # Fake samples
                    with torch.no_grad():
                        fake_hr = generator(lr_input)
                        fake_hr = torch.clamp(fake_hr, -1, 1)
                    
                    fake_input = prepare_discriminator_input(fake_hr, vision_features)
                    
                    if torch.isnan(fake_input).any() or torch.isinf(fake_input).any():
                        print(f"Warning: Invalid fake_input at batch {batch_idx}, skipping")
                        continue
                    
                    fake_output = discriminator(fake_input)
                    
                    if torch.isnan(fake_output).any() or torch.isinf(fake_output).any():
                        print(f"Warning: Invalid fake_output at batch {batch_idx}, skipping")
                        nan_count += 1
                        continue
                    
                    fake_labels = create_labels(batch_size, fake_output.shape, device, 'fake', smoothing=0.1)
                    
                    # Discriminator loss
                    disc_real_loss = nn.BCEWithLogitsLoss()(real_output, real_labels)
                    disc_fake_loss = nn.BCEWithLogitsLoss()(fake_output, fake_labels)
                    disc_loss = (disc_real_loss + disc_fake_loss) / 2
                    
                    if torch.isnan(disc_loss) or torch.isinf(disc_loss):
                        print(f"Warning: NaN/Inf in discriminator loss at batch {batch_idx}, skipping")
                        nan_count += 1
                        continue
                    
                    disc_loss.backward()
                    
                    # Gradient clipping
                    grad_norm_d = torch.nn.utils.clip_grad_norm_(
                        discriminator.parameters(), 
                        max_norm=5.0  # Reduced from 10.0
                    )
                    
                    if torch.isnan(torch.tensor(grad_norm_d)):
                        print(f"Warning: NaN gradients in D at batch {batch_idx}, skipping")
                        disc_optimizer.zero_grad()
                        continue
                    
                    if grad_norm_d > 25.0:  # Reduced threshold from 50.0
                        print(f"Warning: Large gradients in D ({grad_norm_d:.2f})")
                    
                    disc_optimizer.step()
                    d_updates += 1
                    epoch_losses['d_loss'] += disc_loss.item()
                
                # =================
                # Train Generator (every batch)
                # =================
                gen_optimizer.zero_grad()
                
                # Generate fake images
                fake_hr = generator(lr_input)
                fake_hr = torch.clamp(fake_hr, -1, 1)
                
                fake_input = prepare_discriminator_input(fake_hr, vision_features)
                fake_output = discriminator(fake_input)
                
                if torch.isnan(fake_output).any() or torch.isinf(fake_output).any():
                    print(f"Warning: Invalid fake_output in G step at batch {batch_idx}, skipping")
                    continue
                
                # Generator wants discriminator to classify fake as real
                gen_labels = create_labels(batch_size, fake_output.shape, device, 'real', smoothing=0.0)
                
                # Composite loss
                losses = criterion(fake_hr, hr_target, fake_output, gen_labels)
                gen_loss = losses['total']
                
                if torch.isnan(gen_loss) or torch.isinf(gen_loss):
                    print(f"Warning: NaN/Inf in generator loss at batch {batch_idx}, skipping")
                    continue
                
                gen_loss.backward()
                
                # Gradient clipping
                grad_norm_g = torch.nn.utils.clip_grad_norm_(
                    generator.parameters(), 
                    max_norm=10.0  # Increased from 5.0
                )
                
                if torch.isnan(torch.tensor(grad_norm_g)):
                    print(f"Warning: NaN gradients in G at batch {batch_idx}, skipping")
                    gen_optimizer.zero_grad()
                    continue
                
                if grad_norm_g > 50.0:
                    print(f"Warning: Large gradients in G ({grad_norm_g:.2f})")
                
                gen_optimizer.step()
                g_updates += 1
                
                # Update epoch losses
                epoch_losses['g_loss'] += gen_loss.item()
                epoch_losses['adv_loss'] += losses['adversarial'].item()
                epoch_losses['content_loss'] += losses['content'].item()
                epoch_losses['spectral_loss'] += losses['spectral'].item()
                
                successful_batches += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'D': f"{disc_loss.item() if batch_idx % 2 == 0 else 0:.4f}",
                    'G': f"{gen_loss.item():.4f}",
                    'Content': f"{losses['content'].item():.4f}",
                    'NaN': nan_count,
                    'D_upd': d_updates,
                    'G_upd': g_updates
                })
                
            except Exception as e:
                print(f"Error at batch {batch_idx}: {str(e)}")
                continue
        
        if successful_batches == 0:
            print("ERROR: No successful batches in this epoch!")
            return generator, discriminator
        
        # Calculate average losses
        epoch_losses['d_loss'] = epoch_losses['d_loss'] / max(d_updates, 1)
        epoch_losses['g_loss'] = epoch_losses['g_loss'] / g_updates
        epoch_losses['adv_loss'] = epoch_losses['adv_loss'] / g_updates
        epoch_losses['content_loss'] = epoch_losses['content_loss'] / g_updates
        epoch_losses['spectral_loss'] = epoch_losses['spectral_loss'] / g_updates
        
        if epoch < warmup_epochs:
            gen_warmup_scheduler.step()
            disc_warmup_scheduler.step()
        else:
            gen_scheduler.step()
            disc_scheduler.step()
        
        # Print epoch summary
        print(f"\\nEpoch {epoch+1}/{num_epochs}")
        print(f"  Successful batches: {successful_batches}/{len(train_loader)}")
        print(f"  D updates: {d_updates}, G updates: {g_updates}")
        print(f"  NaN batches skipped: {nan_count}")
        print(f"  D Loss: {epoch_losses['d_loss']:.6f}")
        print(f"  G Loss: {epoch_losses['g_loss']:.6f}")
        print(f"    - Adversarial: {epoch_losses['adv_loss']:.6f}")
        print(f"    - Content: {epoch_losses['content_loss']:.6f}")
        print(f"    - Spectral: {epoch_losses['spectral_loss']:.6f}")
        print(f" LR (G): {gen_optimizer.param_groups[0]['lr']:.2e}")
        print(f" LR (D): {disc_optimizer.param_groups[0]['lr']:.2e}")

        
        # Validation
        if (epoch + 1) % save_interval == 0:
            val_loss = validate_model(generator, val_loader, device)
            print(f"  Validation Loss: {val_loss:.6f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(generator, discriminator, gen_optimizer, disc_optimizer,
                              epoch, checkpoint_dir, 'best_model.pth')
                print(f"  Saved best model (val_loss: {best_val_loss:.6f})")
            
            save_checkpoint(generator, discriminator, gen_optimizer, disc_optimizer,
                          epoch, checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        
        print("="*80)
    
    print("Training completed!")
    return generator, discriminator

def validate_model(generator, val_loader, device):
    """
    Validate the generator model on the validation set.
    
    Args:
        generator: The generator model
        val_loader: Validation data loader
        device: Device to run validation on
        
    Returns:
        Average validation loss
    """
    generator.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    # Initialize content loss (L1 loss)
    content_loss_fn = nn.L1Loss()
    
    with torch.no_grad():
        for batch in val_loader:
            try:
                # Extract batch components
                lr_input = batch['input'].to(device)
                hr_target = batch['target'].to(device)
                
                # Generate HR image
                fake_hr = generator(lr_input)
                
                # Scale target_hr to match pred_hr range (tanh output is [-1,1])
                target_hr_scaled = hr_target * 2 - 1
                
                # Clamp both to ensure same range
                fake_hr_clamped = torch.clamp(fake_hr, -1, 1)
                target_hr_scaled = torch.clamp(target_hr_scaled, -1, 1)
                
                # Calculate content loss
                loss = content_loss_fn(fake_hr_clamped, target_hr_scaled)
                
                total_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                print(f"Error in validation batch: {e}")
                continue
    
    generator.train()
    
    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train MUSE-GAN")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to WorldStrat dataset")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory")
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    pipeline = DataPipelineManager(
        main_path=args.dataset_path,
        input_size=160,
        output_size=640,
        batch_size=args.batch_size,
        num_workers=2,
        val_split=0.15,
        test_split=0.10,
        random_seed=42
    )
    
    datasets = pipeline.create_datasets()
    dataloaders = pipeline.create_dataloaders()
    
    generator = ImprovedGenerator(
        input_channels=27,
        output_channels=3,
        base_channels=64
    ).to(device)

    discriminator = ImprovedDiscriminator(
        input_channels=6,
        base_channels=64
    ).to(device)
    
    train_model(
        generator=generator,
        discriminator=discriminator,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=args.epochs,
        learning_rate=args.lr,
        device=device,
        checkpoint_dir=args.checkpoint_dir
    )

if __name__ == "__main__":
    main()
