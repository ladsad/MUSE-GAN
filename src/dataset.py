import os
import cv2
import numpy as np
import tifffile as tiff
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from skimage.feature import local_binary_pattern
import albumentations as A
from typing import List, Optional, Dict
import gc

class WorldStratDataset(Dataset):
    """
    Custom Dataset for WorldStrat satellite imagery data.
    Optimized for memory efficiency and Kaggle environments.
    """

    def __init__(
        self,
        main_path: str,
        area_names: List[str],
        input_size: int = 160,
        output_size: int = 640,
        transform: Optional[A.Compose] = None,
        num_temporal_frames: int = 8,
        channels: int = 3,
        dtype: str = 'float16'
    ):
        """
        Initialize the WorldStrat dataset.

        Args:
            main_path: Base path to the dataset
            area_names: List of area names to process
            input_size: Size for input (LR) images
            output_size: Size for output (HR) images  
            transform: Albumentations transform pipeline
            num_temporal_frames: Number of temporal frames per area
            channels: Number of image channels
            dtype: Data type for memory optimization
        """
        self.main_path = main_path
        self.area_names = area_names
        self.input_size = input_size
        self.output_size = output_size
        self.transform = transform
        self.num_temporal_frames = num_temporal_frames
        self.channels = channels
        self.dtype = getattr(np, dtype)

        # Setup paths
        self.hr_dataset = f"{main_path}/hr_dataset/12bit"
        self.lr_dataset = f"{main_path}/lr_dataset"

        print(f"Dataset initialized with {len(area_names)} areas")
        print(f"Input size: {input_size}x{input_size}, Output size: {output_size}x{output_size}")

    def __len__(self) -> int:
        return len(self.area_names)

    def get_lr_image(self, area_name: str, subnum: int) -> np.ndarray:
        """Load and process low-resolution image."""
        target_input_area = f"{self.lr_dataset}/{area_name}/L2A"
        rgb_input_path = f"{target_input_area}/{area_name}-{subnum}-L2A_data.tiff"

        try:
            # Load TIFF and extract RGB channels (bands 4,3,2 -> RGB)
            rgb_input_img = tiff.imread(rgb_input_path)[:, :, 4:1:-1]

            # Resize to target size
            resized_img = cv2.resize(rgb_input_img, (self.input_size, self.input_size))

            # Convert to specified dtype for memory efficiency
            return resized_img.astype(self.dtype)

        except Exception as e:
            print(f"Error loading LR image {rgb_input_path}: {e}")
            # Return zero array as fallback
            return np.zeros((self.input_size, self.input_size, self.channels), dtype=self.dtype)

    def get_hr_image(self, area_name: str) -> np.ndarray:
        """Load and process high-resolution image."""
        target_output_area = f"{self.hr_dataset}/{area_name}"
        rgb_output_path = f"{target_output_area}/{area_name}_rgb.png"

        try:
            # Load HR image and convert BGR to RGB
            rgb_output_img = cv2.imread(rgb_output_path, cv2.IMREAD_UNCHANGED)
            rgb_output_img = cv2.cvtColor(rgb_output_img, cv2.COLOR_BGR2RGB)

            # Resize to target size
            resized_img = cv2.resize(rgb_output_img, (self.output_size, self.output_size))

            # Normalize to [0,1] and convert dtype
            normalized_img = resized_img / 255.0
            return normalized_img.astype(self.dtype)

        except Exception as e:
            print(f"Error loading HR image {rgb_output_path}: {e}")
            # Return zero array as fallback
            return np.zeros((self.output_size, self.output_size, self.channels), dtype=self.dtype)

    def _extract_vision_features(self, ref_img):
        # ref_img: H×W×3 float16 in [0,1]
        gray = (ref_img * 255).astype(np.uint8)
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)

        # 1) Canny edges
        edges = cv2.Canny(gray, 50, 150)
        edges = (edges / 255.0).astype(self.dtype)[..., None]

        # 2) LBP texture
        lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
        lbp = (lbp / (8 + 1)).astype(self.dtype)[..., None]

        # 3) Sobel gradient magnitude
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(sx**2 + sy**2)
        grad = (grad / grad.max()).astype(self.dtype)[..., None]

        return np.concatenate([edges, lbp, grad], axis=2)


    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        area_name = self.area_names[idx]
    
        # Load LR multiple temporal frames
        lr_frames = []
        for i in range(1, self.num_temporal_frames + 1):
            lr_img = self.get_lr_image(area_name, i)
            lr_frames.append(lr_img)
    
        # Stack temporal frames: H×W×(num_frames×channels)
        lr_temporal_stack = np.concatenate(lr_frames, axis=2)
    
        # Extract machine vision features from the first frame
        ref_frame = lr_frames[0]
        vision_feats = self._extract_vision_features(ref_frame)  # H×W×3
    
        # Combine temporal stack and vision features: H×W×(num_frames×3 + 3)
        enhanced_input = np.concatenate([lr_temporal_stack, vision_feats], axis=2)
    
        # Load HR target image
        hr_target = self.get_hr_image(area_name)
    
        # Apply transforms if provided (only to input)
        if self.transform:
            enhanced_input = enhanced_input.astype(np.float32)
            transformed = self.transform(image=enhanced_input)
            enhanced_input = transformed['image'].astype(self.dtype)
    
        # Convert to tensors and rearrange dims
        lr_tensor = torch.from_numpy(enhanced_input).permute(2, 0, 1).float()
        hr_tensor = torch.from_numpy(hr_target).permute(2, 0, 1).float()
    
        return {
            'input': lr_tensor,
            'target': hr_tensor,
            'area_name': area_name
        }

class DataPipelineManager:
    """
    Manages the complete data pipeline for satellite imagery.
    Handles dataset creation, splitting, and DataLoader setup.
    """

    def __init__(
        self,
        main_path: str,
        input_size: int = 160,
        output_size: int = 640,
        batch_size: int = 8,
        num_workers: int = 2,
        val_split: float = 0.15,
        test_split: float = 0.15,
        random_seed: int = 42
    ):
        """
        Initialize the data pipeline manager.

        Args:
            main_path: Path to the main dataset directory
            input_size: Input image size  
            output_size: Output image size
            batch_size: Batch size for DataLoaders
            num_workers: Number of workers for data loading
            val_split: Validation set proportion
            test_split: Test set proportion  
            random_seed: Random seed for reproducibility
        """
        self.main_path = main_path
        self.input_size = input_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.test_split = test_split
        self.random_seed = random_seed

        # Set random seed for reproducibility
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

        self.area_names = None
        self.datasets = {}
        self.dataloaders = {}

        print("Data Pipeline Manager initialized")

    def load_area_names(self, limit: Optional[int] = None) -> List[str]:
        """Load area names from the dataset directory."""
        hr_dataset_path = f"{self.main_path}/hr_dataset/12bit"
        if not os.path.exists(hr_dataset_path):
             # Fallback or error if path doesn't exist (e.g. local run without dataset)
             print(f"Warning: Dataset path {hr_dataset_path} does not exist.")
             return []
             
        area_names = os.listdir(hr_dataset_path)

        if limit:
            area_names = area_names[:limit]

        self.area_names = area_names
        print(f"Loaded {len(area_names)} area names")
        return area_names

    def create_transforms(self):
        train_transform = A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(p=0.1),
        ])
    
        val_transform = A.Compose([])
    
        return {'train': train_transform, 'val': val_transform, 'test': val_transform}


    def split_dataset(self) -> Dict[str, List[str]]:
        """Split area names into train/val/test sets."""
        if self.area_names is None:
            raise ValueError("Area names not loaded. Call load_area_names() first.")
        
        if not self.area_names:
            return {'train': [], 'val': [], 'test': []}

        # First split: separate test set
        train_val_names, test_names = train_test_split(
            self.area_names, 
            test_size=self.test_split,
            random_state=self.random_seed
        )

        # Second split: separate train and validation
        train_names, val_names = train_test_split(
            train_val_names,
            test_size=self.val_split / (1 - self.test_split),
            random_state=self.random_seed
        )

        split_info = {
            'train': train_names,
            'val': val_names,
            'test': test_names
        }

        print(f"Dataset split:")
        print(f"  Train: {len(train_names)} samples")
        print(f"  Validation: {len(val_names)} samples") 
        print(f"  Test: {len(test_names)} samples")

        return split_info

    def create_datasets(self, limit_samples: Optional[int] = None) -> Dict[str, WorldStratDataset]:
        """Create datasets for each split."""
        # Load area names
        self.load_area_names(limit=limit_samples)

        # Split the data
        split_data = self.split_dataset()

        # Create transforms
        transforms = self.create_transforms()

        # Create datasets
        datasets = {}
        for split in ['train', 'val', 'test']:
            datasets[split] = WorldStratDataset(
                main_path=self.main_path,
                area_names=split_data[split],
                input_size=self.input_size,
                output_size=self.output_size,
                transform=transforms[split]
            )

        self.datasets = datasets
        return datasets

    def create_dataloaders(self) -> Dict[str, DataLoader]:
        """Create DataLoaders for each dataset."""
        if not self.datasets:
            raise ValueError("Datasets not created. Call create_datasets() first.")

        dataloaders = {}

        for split, dataset in self.datasets.items():
            # Use shuffle only for training
            shuffle = (split == 'train')
            
            if len(dataset) == 0:
                print(f"Warning: Dataset for {split} is empty. Skipping DataLoader creation.")
                continue

            dataloader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=self.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=(split == 'train')  # Drop last incomplete batch for training
            )

            dataloaders[split] = dataloader

        self.dataloaders = dataloaders

        print("DataLoaders created:")
        for split, dataloader in dataloaders.items():
            print(f"  {split}: {len(dataloader)} batches")

        return dataloaders

    def get_sample_batch(self, split: str = 'train') -> Dict[str, torch.Tensor]:
        """Get a sample batch for inspection."""
        if split not in self.dataloaders:
            raise ValueError(f"DataLoader for {split} not found")

        dataloader = self.dataloaders[split]
        sample_batch = next(iter(dataloader))

        print(f"Sample batch from {split}:")
        print(f"  Input shape: {sample_batch['input'].shape}")
        print(f"  Target shape: {sample_batch['target'].shape}")
        print(f"  Area names: {sample_batch['area_name']}")

        return sample_batch

    def cleanup_memory(self):
        """Clean up memory by removing large objects."""
        if hasattr(self, 'datasets'):
            del self.datasets
        if hasattr(self, 'dataloaders'):
            del self.dataloaders
        gc.collect()
        print("Memory cleaned up")
