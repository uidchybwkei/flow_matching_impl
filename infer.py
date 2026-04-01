from sympy import xthreaded
import torch
from model import MiniUnet
from rectified_flow import RectifiedFlow
import cv2
import os

def infer(
    checkpoint_path, 
    base_channels=16,
    steps=50,
    num_imgs=5,
    save_path='./results'
):
    
    model = MiniUnet(base_channels=base_channels)
    model.to("mps")
    model.eval()
    
    RF = RectifiedFlow()
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model'])
    
    for i in range(num_imgs):
        print("Generating")
        
        dt = 1.0 / steps
        
        x_t = torch.randn(1, 1, 28, 28).to("mps")
        
        for j in range(steps):
            t = j * dt
            t = torch.tensor([t]).to("mps")
            
            v_pred = model(x_t, t)
            
            x_t = RF.euler(x_t, v_pred, dt)
            
        x_t = x_t[0]
        
        x_t = x_t.clamp(0, 1)
        img = x_t.detach().cpu().numpy()
        img = img[0] * 255
        img = img.astype('uint8')
        
        cv2.imwrite(os.path.join(save_path, f'{i}.png'), img)
        
    
if __name__ == '__main__':
    infer(
        checkpoint_path='./checkpoints/miniunet_80.pth',
        base_channels=64,
        steps=50,
        num_imgs=5,
    )
