import random
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from config import DATA_DIR, IMAGE_SIZE


def image_transforms(image_size=IMAGE_SIZE, train=False):
    operations = [transforms.Resize((image_size, image_size))]
    if train:
        operations += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    operations += [transforms.ToTensor(),
                   transforms.Normalize((0.485, 0.456, 0.406),
                                        (0.229, 0.224, 0.225))]
    return transforms.Compose(operations)


def load_dataset(root=DATA_DIR, download=False):
    return datasets.Caltech101(root=str(root), target_type="category", download=download)


def stratified_split(labels, seed=42):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[int(label)].append(i)
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in sorted(groups):
        indices = groups[label]
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            raise ValueError("Each class needs at least three images.")
        n_train = min(n - 2, max(1, int(n * 0.70)))
        n_val = min(n - n_train - 1, max(1, int(n * 0.15)))
        train.extend(indices[:n_train])
        val.extend(indices[n_train:n_train + n_val])
        test.extend(indices[n_train + n_val:])
    for indices in (train, val, test):
        rng.shuffle(indices)
    return {"train": train, "val": val, "test": test}


class ImageSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        image = self.transform(image.convert("RGB"))
        return image, label


def make_loader(dataset, indices, image_size, batch_size, train=False, workers=0):
    subset = ImageSubset(dataset, indices, image_transforms(image_size, train))
    return DataLoader(subset, batch_size=batch_size, shuffle=train,
                      num_workers=workers, drop_last=False)
