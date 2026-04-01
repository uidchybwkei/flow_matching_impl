from sympy import xthreaded
import torch
from model import MiniUnet, device
from rectified_flow import RectifiedFlow
import cv2
import os

def infer(
    checkpoint_path, 
    base_channels=16,
    steps=50,
    num_imgs=5,
    y=None,
    cfg_scale=7.0,
    save_noise_path=None,
    save_path='./results'
):
    
    os.makedirs(save_path, exist_ok=True)
    if y is not True:
        assert len(y.shape) == 1 or len(y.shape) == 2, 'y must be a 1D or 2D tensor'
        assert y.shape[0] == num_imgs or y.shape[0] == 1, 'y must have the same batch size as num_imgs or 1'
        
        if y.shape[0] == 1:
            y = y.repeat(num_imgs, 1).reshape(num_imgs)
        y = y.to(device)
    
    
    model = MiniUnet(base_channels=base_channels)
    model.to(device)
    model.eval()
    
    RF = RectifiedFlow()
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model'])
    
    with torch.no_grad():
        for i in range(num_imgs):
            print("Generating")
        
        dt = 1.0 / steps
        
        x_t = torch.randn(1, 1, 28, 28).to(device)
        noise = x_t.detach().cpu().numpy()
        
        if y is not None:
            y_i = y[i].unsqueeze(0)
        
        for j in range(steps):
            t = j * dt
            t = torch.tensor([t]).to(device)
            
            if y is not None:
                v_pred_uncond = model(x_t, t)
                v_pred_cond = model(x_t, t, y_i)
                
                v_pred = (v_pred_cond - v_pred_uncond) * cfg_scale + v_pred_uncond
            else:
                v_pred = model(x_t, t)
            
            x_t = RF.euler(x_t, v_pred, dt)
            
        x_t = x_t[0]
        
        x_t = x_t.clamp(0, 1)
        img = x_t.detach().cpu().numpy()
        img = img[0] * 255
        img = img.astype('uint8')
        
        cv2.imwrite(os.path.join(save_path, f'{i}.png'), img)
        
        if save_noise_path is not None:
            np.save(os.path.join(save_noise_path, f'{i}.npy'), noise)
        
    
if __name__ == '__main__':
    
    y = []
    for i in range(10):
        y.extend([i] * 5)
    
    y = torch.tensor(y)
    
    infer(
        checkpoint_path='./checkpoints/miniunet_80.pth',
        base_channels=64,
        steps=50,
        num_imgs=50,
        y=y,
        cfg_scale=7.0
    )
