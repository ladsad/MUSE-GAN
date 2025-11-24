import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats

# Set publication style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

def plot_metric_distributions(results, save_path='./'):
    """Figure 4.5: Metric Distribution Analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Evaluation Metrics Distribution Across Test Set', 
                 fontsize=14, fontweight='bold', y=0.995)
    
    metrics = [
        ('psnr_values', 'PSNR (dB)', '#3498db'),
        ('ssim_values', 'SSIM', '#2ecc71'),
        ('sam_values', 'SAM (degrees)', '#e74c3c'),
        ('lpips_values', 'LPIPS', '#9b59b6')
    ]
    
    for idx, (metric_key, title, color) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        data = results[metric_key]
        
        # Box plot
        bp = ax.boxplot([data], widths=0.6, patch_artist=True,
                        showmeans=True, meanline=True,
                        boxprops=dict(facecolor=color, alpha=0.7),
                        medianprops=dict(color='red', linewidth=2),
                        meanprops=dict(color='blue', linewidth=2, linestyle='--'),
                        whiskerprops=dict(color=color, linewidth=1.5),
                        capprops=dict(color=color, linewidth=1.5))
        
        # Violin plot overlay
        parts = ax.violinplot([data], widths=0.8, 
                              showmeans=False, showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.3)
        
        # Statistics text
        mean_val = np.mean(data)
        std_val = np.std(data)
        median_val = np.median(data)
        
        stats_text = f'Mean: {mean_val:.4f}\\nMedian: {median_val:.4f}\\nStd: {std_val:.4f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_ylabel(title, fontweight='bold')
        ax.set_xticklabels([f'Test Set (n={len(data)})'])
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_title(f'({chr(97+idx)}) {title} Distribution', fontweight='bold', loc='left')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/figure_4_5_metric_distributions.png', bbox_inches='tight')
    plt.savefig(f'{save_path}/figure_4_5_metric_distributions.pdf', bbox_inches='tight')
    print(f"✓ Saved: {save_path}/figure_4_5_metric_distributions.png/.pdf")
    plt.close()


def plot_metric_histograms(results, save_path='./'):
    """Figure 4.6: Metric Histograms"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Distribution Histograms of Evaluation Metrics', 
                 fontsize=14, fontweight='bold', y=0.995)
    
    metrics = [
        ('psnr_values', 'PSNR (dB)', '#3498db'),
        ('ssim_values', 'SSIM', '#2ecc71'),
        ('sam_values', 'SAM (degrees)', '#e74c3c'),
        ('lpips_values', 'LPIPS', '#9b59b6')
    ]
    
    for idx, (metric_key, title, color) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        data = np.array(results[metric_key])
        
        # Histogram
        n, bins, patches = ax.hist(data, bins=30, alpha=0.7, 
                                    color=color, edgecolor='black', linewidth=0.5)
        
        # Add KDE overlay
        from scipy import stats
        if len(np.unique(data)) > 1:  # Only if there's variation
            density = stats.gaussian_kde(data)
            xs = np.linspace(data.min(), data.max(), 200)
            density_values = density(xs)
            ax2 = ax.twinx()
            ax2.plot(xs, density_values, color='darkred', linewidth=2, label='KDE')
            ax2.set_ylabel('Density', fontsize=9)
            ax2.tick_params(labelsize=8)
        
        # Add mean and median lines
        mean_val = np.mean(data)
        median_val = np.median(data)
        ax.axvline(mean_val, color='blue', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_val:.3f}')
        ax.axvline(median_val, color='red', linestyle='-', linewidth=2, 
                   label=f'Median: {median_val:.3f}')
        
        ax.set_xlabel(title, fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title(f'({chr(97+idx)}) {title} Distribution', fontweight='bold', loc='left')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/figure_4_6_metric_histograms.png', bbox_inches='tight')
    plt.savefig(f'{save_path}/figure_4_6_metric_histograms.pdf', bbox_inches='tight')
    print(f"✓ Saved: {save_path}/figure_4_6_metric_histograms.png/.pdf")
    plt.close()


def plot_metric_correlations(results, save_path='./'):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Correlation Analysis Between Evaluation Metrics', fontsize=14, fontweight='bold', y=0.995)
    
    pairs = [
        ('psnr_values', 'ssim_values', 'PSNR (dB)', 'SSIM'),
        ('psnr_values', 'sam_values', 'PSNR (dB)', 'SAM (degrees)'),
        ('psnr_values', 'lpips_values', 'PSNR (dB)', 'LPIPS'),
        ('ssim_values', 'sam_values', 'SSIM', 'SAM (degrees)'),
        ('ssim_values', 'lpips_values', 'SSIM', 'LPIPS'),
        ('sam_values', 'lpips_values', 'SAM (degrees)', 'LPIPS')
    ]
    
    for idx, (metric1_key, metric2_key, label1, label2) in enumerate(pairs):
        ax = axes[idx // 3, idx % 3]
        
        x = np.array(results[metric1_key])
        y = np.array(results[metric2_key])
        
        # Trim both to the shortest length to fix size mismatch
        min_len = min(len(x), len(y))
        x_trim = x[:min_len]
        y_trim = y[:min_len]
        
        scatter = ax.scatter(x_trim, y_trim,
                            alpha=0.5, s=20, c=x_trim,
                            cmap='viridis', edgecolors='black', linewidth=0.5)
        
        # Regression line
        if len(x_trim) > 1:
            z = np.polyfit(x_trim, y_trim, 1)
            p = np.poly1d(z)
            ax.plot(x_trim, p(x_trim), "r--", linewidth=2, alpha=0.8)
        
        # Correlation coefficient
        if len(x_trim) > 1:
            corr = np.corrcoef(x_trim, y_trim)[0, 1]
            ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                    fontsize=10, verticalalignment='top', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        ax.set_xlabel(label1, fontweight='bold')
        ax.set_ylabel(label2, fontweight='bold')
        ax.set_title(f'({chr(97 + idx)}) {label1} vs {label2}', fontweight='bold', loc='left')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/figure_4_7_metric_correlations.png', bbox_inches='tight')
    plt.savefig(f'{save_path}/figure_4_7_metric_correlations.pdf', bbox_inches='tight')
    print(f"✓ Saved: {save_path}/figure_4_7_metric_correlations.png/.pdf")
    plt.close()
