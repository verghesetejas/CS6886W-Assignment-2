from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def make_loaders(data_dir='./data', batch_size=128, num_workers=4, image_size=96):
    mean=(0.4914,0.4822,0.4465); std=(0.2470,0.2435,0.2616)
    train_tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.Resize((image_size,image_size)),transforms.ToTensor(),transforms.Normalize(mean,std)])
    test_tf=transforms.Compose([transforms.Resize((image_size,image_size)),transforms.ToTensor(),transforms.Normalize(mean,std)])
    tr=datasets.CIFAR10(data_dir,train=True,download=True,transform=train_tf)
    te=datasets.CIFAR10(data_dir,train=False,download=True,transform=test_tf)
    return (DataLoader(tr,batch_size=batch_size,shuffle=True,num_workers=num_workers,pin_memory=True),DataLoader(te,batch_size=batch_size,shuffle=False,num_workers=num_workers,pin_memory=True))
