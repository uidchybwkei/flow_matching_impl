from calendar import EPOCH
import torch
import os
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor, Compose, Normalize
from torch.utils.data import DataLoader
from datasets.reflow_dataset import ReflowDataset
from model import MiniUnet
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import StepLR
from rectified_flow import RectifiedFlow
import yaml

# 1. reflow 是基于上一个权重做训练, 相当于 fine-tune

def train(config: str):
    
    with open(config, 'r') as f:
        config = yaml.safe_load(f)
    
    base_channels = config['base_channels']
    epochs = config['epochs']
    batch_size = config['batch_size']
    lr_adjust_epoch = config['lr_adjust_epoch']
    batch_print_interval = config['batch_print_interval']
    checkpoint_save_interval = config['checkpoint_save_interval']
    save_path = config['save_path']
    use_cfg = config['use_cfg']
    device = config['device']
    
    print(f"Training with config: {config}")
    
    
    transform = Compose([ToTensor()])
    
    dataset = ReflowDataset(
        img_root_path=img_root_path,
        noise_root_path=noise_root_path,
        transform=transform
    )
    dataloader = DataLoader(dataset, batch_size, shuffle=True)
    
    model = MiniUnet(base_channels)
    model.to(device)
    
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
    
    schedluer = StepLR(optimizer, step_size=lr_adjust_epoch, gamma=0.1)
    
    RF = RectifiedFlow()
    
    loss_list = []
    
    os.makedirs(save_path, exist_ok=True)
    
    for epoch in range(epochs):
        for batch, data in enumerate(dataloader):
            x_1 = data['img']
            x_0 = data['noise']
            y = data['label']
            
            t = torch.rand(x_1.size(0)) # 采样 [0, 1] 的时间 t 的标准正态分布
            
            x_t, _ = RF.create_flow(x_1, t, x_0)
            
            x_t = x_t.to(device)
            x_1 = x_1.to(device)
            x_0 = x_0.to(device)
            t = t.to(device)
            
            optimizer.zero_grad()
            
            # 将 batch 复制一份用于 CFG 训练：前一半使用真实标签（conditional），后一半用空标签（-1，unconditional），
            # 让模型同时学习 v(x,t,y) 和 v(x,t,∅)，以便推理时进行 guidance
            if use_cfg:
                x_t = torch.cat([x_t, x_t.clone()], dim=0)
                t = torch.cat([t, t.clone()], dim=0)
                y = torch.cat([y, -torch.ones_like(y)], dim=0)
                x_1 = torch.cat([x_1, x_1.clone()], dim=0)
                x_0 = torch.cat([x_0, x_0.clone()], dim=0)
                
                y = y.to(device)
            else:
                y = None
            
            
            v_pred = model(x_t, t, y) # MiniUNet 预测的是速度
            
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
    train('./config/train_reflow_config.yaml')

