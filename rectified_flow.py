import torch
import torch.nn.functional as F

class RectifiedFlow:
    
    # 迭代公式
    def euler(self, x_t, v, dt):
        """
            x_t: 当前值 [B, C, H, W]
            v: 当前速度 [B, C, H, W]
            dt: 时间步长
        """
        return x_t + v * dt

    def create_flow(self, x_1, t, x_0=None):
        """
            x_1: 原图 [B, C, H, W]
            t: 时间 范围为[0, 1], 维度为 [B]
            x_0: noisy image [B, C, H, W]
        """
        
        if x_0 is None:
            x_0 = torch.randn_like(x_1) # noisy image
        t = t[:, None, None, None]
        
        x_t = (1 - t) * x_0 + t * x_1
        
        return x_t, x_0
    
    def mse_loss(self, v, x_1, x_0):
        """
            v: 速度 (predicted)
            x_1: 原图
            x_0: noisy image
        """
        
        loss = F.mse_loss(x_1 - x_0, v)
        # torch.mean((x_1 - x_0 - v) ** 2) 
        
        return loss