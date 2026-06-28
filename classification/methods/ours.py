import torch
import torch.nn as nn
import os
import json
from methods.base import TTAMethod
from utils.registry import ADAPTATION_REGISTRY
from utils.losses import Entropy, I2TLoss, InterMeanLoss

@ADAPTATION_REGISTRY.register()
class OURS(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        print("🚀 Mamba-TTA Engine: Initialized on MacBook Air")
        
        # Detect Device
        self.device_type = 'cuda' if torch.backends.mps.is_available() else 'cuda'
        
        # Fix for Mac: GradScaler
        self.scaler = torch.amp.GradScaler(self.device_type, init_scale=1000)
        
        # Loss functions
        self.softmax_entropy = Entropy()
        self.i2t_loss = I2TLoss()
        self.inter_mean_loss = InterMeanLoss()

        # Mamba-style state
        self.feature_dim = 512 
        self.register_buffer("h", torch.zeros(num_classes, self.feature_dim))
        self.state_initialized = False
        
        # Results storage
        self.output_dir = "./output"
        os.makedirs(self.output_dir, exist_ok=True)
        self.log_file = os.path.join(self.output_dir, "batch_logs.jsonl")

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        imgs_test = x[0]
        
        # 1. Forward Pass
        logits, _, text_features, img_pre_features, _ = self.model(imgs_test, return_features=True)

        # 2. Mamba Selective Gating Logic
        with torch.no_grad():
            probs = torch.softmax(logits, dim=1)
            entropy = -(probs * torch.log(probs + 1e-6)).sum(1).mean()
            
            # Dynamic Alpha based on noise levels
            dynamic_alpha = torch.clamp(entropy / 2.3, min=0.1, max=0.9)
            
            # State Update
            weights = torch.softmax(logits, dim=1)
            current_protos = torch.matmul(weights.t(), img_pre_features) 

            if not self.state_initialized:
                self.h.copy_(current_protos)
                self.state_initialized = True
            else:
                self.h = (1 - dynamic_alpha) * self.h + dynamic_alpha * current_protos
        
        # 3. Calculate Losses
        loss = self.softmax_entropy(logits).mean(0) - self.i2t_loss(logits, img_pre_features, text_features) - self.inter_mean_loss(logits, img_pre_features)

        # 4. Optimization
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # 5. Heartbeat Print (So you know it's not frozen)
        if torch.rand(1) > 0.95: # Print only 5% of the time to avoid clutter
            print(f"📊 Adapting... Entropy: {entropy.item():.3f} | Alpha: {dynamic_alpha.item():.2f}")

        return logits.detach()

    def collect_params(self):
        params, names = [], []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names

    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm, nn.BatchNorm2d)):
                m.train()
                m.requires_grad_(True)

    def reset(self):
        """Reset model, optimizer, AND prototype memory."""
        super().reset()
        if hasattr(self, 'h'): self.h.zero_()
        self.state_initialized = False
        if hasattr(self.model, 'h'): self.model.h.zero_()
