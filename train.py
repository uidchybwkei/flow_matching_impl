from calendar import EPOCH
import torch
import os
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor, Compose, Normalize
from torch.utils.data import DataLoader
from model import MiniUnet
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import StepLR
from rectified_flow import RectifiedFlow


def train(
    base_channels=16,
    epochs=10,
    batch_size=128,
    lr_adjust_epoch=50,
    batch_print_interval=100,
    checkpoint_save_interval=1
):
    
    
    transform = Compose([ToTensor()])
    
    dataset = MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    dataloader = DataLoader(dataset, batch_size, shuffle=True)
    
    model = MiniUnet(base_channels)
    model.to("mps")
    
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
    
    schedluer = StepLR(optimizer, step_size=lr_adjust_epoch, gamma=0.1)
    
    RF = RectifiedFlow()
    
    loss_list = []
    
    os.makedirs('./checkpoints', exist_ok=True)
    
    for epoch in range(epochs):
        for batch, data in enumerate(dataloader):
            x_1, _ = data
            
            t = torch.rand(x_1.size(0)) # 采样 [0, 1] 的时间 t 的标准正态分布
            
            x_t, x_0 = RF.create_flow(x_1, t)
            
            x_t = x_t.to("mps")
            x_1 = x_1.to("mps")
            x_0 = x_0.to("mps")
            t = t.to("mps")
            
            optimizer.zero_grad()
            
            v_pred = model(x_t, t) # MiniUNet 预测的是速度
            
            loss = RF.mse_loss(v_pred, x_1, x_0)
            
            loss.backward()
            optimizer.step()
            
            if batch % batch_print_interval == 0:
                print(f'Epoch: {epoch}, Batch: {batch}, Loss: {loss.item()}')
                
            loss_list.append(loss.item())
            
        schedluer.step()
        
        if epoch % checkpoint_save_interval == 0 or epoch == epochs - 1:
            save_dict = dict(
                model_state_dict=model.state_dict(),
                optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=schedluer.state_dict(),
                epoch=epoch,
                loss_list=loss_list
            )
            torch.save(save_dict, f'./checkpoints/model_epoch_{epoch}.pth')
            

if __name__ == '__main__':
    train(
        base_channels=64, 
        epochs=100,
        batch_size=16,
        lr_adjust_epoch=50,
        checkpoint_save_interval=10
    )

