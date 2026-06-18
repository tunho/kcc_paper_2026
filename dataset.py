import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(data_dir, batch_size=32, img_size=(224, 224)):
    # Standard data transformations
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Assumes directory structure:
    # data_dir/
    #   train/
    #     O/
    #     X/
    #   val/
    #     O/
    #     X/
    try:
        train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=train_transform)
        val_dataset = datasets.ImageFolder(root=f"{data_dir}/val", transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        class_names = train_dataset.classes
        return train_loader, val_loader, class_names
    except FileNotFoundError:
        print(f"Warning: Directory {data_dir} not found. Please structure your data as {data_dir}/train/O and {data_dir}/train/X")
        return None, None, ["O", "X"]
