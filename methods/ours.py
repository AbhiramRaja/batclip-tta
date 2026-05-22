import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from methods.base import TTAMethod
from utils.registry import ADAPTATION_REGISTRY
from utils.losses import Entropy, I2TLoss, InterMeanLoss

@ADAPTATION_REGISTRY.register()
class OURS(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        print("Mamba-TTA Engine v2 — collapse guard + patch entropy")
        self.device_type = "cuda" if torch.cuda.is_available() else "cpu"
        self.scaler = torch.amp.GradScaler(self.device_type, init_scale=1000)
        self.softmax_entropy = Entropy()
        self.i2t_loss        = I2TLoss()
        self.inter_mean_loss = InterMeanLoss()
        self.feature_dim = 512
        self.num_classes  = num_classes
        self.register_buffer("h",        torch.zeros(num_classes, self.feature_dim))
        self.register_buffer("h_anchor", torch.zeros(num_classes, self.feature_dim))
        self.state_initialized = False
        self.anchor_set        = False
        self._text_anchor_set  = False
        self.feature_var_threshold  = 1e-4
        self.collapse_std_threshold = 0.04
        self.max_entropy = torch.log(torch.tensor(float(num_classes)))
        self.patch_entropy_weight = 0.5
        self.output_dir = "./output"
        os.makedirs(self.output_dir, exist_ok=True)
        self._skipped_batches = 0
        self._collapse_resets = 0
        self._total_batches   = 0
        self._gate_fired      = 0

    @torch.no_grad()
    def _feature_var(self, z):
        return F.normalize(z, dim=-1).var(dim=0).mean().item()

    @torch.no_grad()
    def _inter_class_separation(self, n_pairs=64):
        h   = F.normalize(self.h, dim=-1)
        dev = h.device
        a   = torch.randint(0, self.num_classes, (n_pairs,), device=dev)
        b   = torch.randint(0, self.num_classes, (n_pairs,), device=dev)
        return (h[a] * h[b]).sum(dim=-1).std().item()

    @torch.no_grad()
    def _patch_entropy(self, patch_tokens):
        norms = patch_tokens.norm(dim=-1)
        probs = norms / (norms.sum(dim=-1, keepdim=True) + 1e-8)
        return -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

    def init_anchor_from_text(self, text_features):
        with torch.no_grad():
            tf = F.normalize(text_features.to(self.h.device), dim=-1)
            self.h.copy_(tf)
            self.h_anchor.copy_(tf)
            self.anchor_set        = True
            self.state_initialized = True
            self._text_anchor_set  = True
            sep = self._inter_class_separation()
            print(f"  [ANCHOR] Text prototypes loaded — sep={sep:.4f}")

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        imgs_test = x[0]
        self._total_batches += 1
        out = self.model(imgs_test, return_features=True)
        logits           = out[0]
        text_features    = out[2]
        img_pre_features = out[3]
        patch_tokens     = out[4] if len(out) > 4 else None

        with torch.no_grad():
            probs          = torch.softmax(logits, dim=1)
            global_entropy = -(probs * torch.log(probs + 1e-6)).sum(1).mean()

            if patch_tokens is not None:
                p_ent        = self._patch_entropy(patch_tokens)
                gate_entropy = ((1 - self.patch_entropy_weight) * global_entropy
                                + self.patch_entropy_weight * p_ent)
                if abs(p_ent.item() - global_entropy.item()) > 0.1:
                    self._gate_fired += 1
            else:
                gate_entropy = global_entropy
                p_ent        = global_entropy

            fvar = self._feature_var(img_pre_features)
            if fvar < self.feature_var_threshold:
                self._skipped_batches += 1
                if self._skipped_batches % 10 == 1:
                    print(f"  [GATE] Degenerate batch (fvar={fvar:.2e}) skipped #{self._skipped_batches}")
                loss = (self.softmax_entropy(logits).mean(0)
                        - self.i2t_loss(logits, img_pre_features, text_features)
                        - self.inter_mean_loss(logits, img_pre_features))
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                return logits.detach()

            norm_ent      = gate_entropy / self.max_entropy.to(gate_entropy.device)
            dynamic_alpha = torch.clamp(1.0 - norm_ent, min=0.05, max=0.50)
            weights        = torch.softmax(logits, dim=1)
            current_protos = torch.matmul(weights.t(), img_pre_features)
            self.h         = self.h.to(current_protos.device)
            self.h_anchor  = self.h_anchor.to(current_protos.device)

            if not self.state_initialized:
                self.h.copy_(current_protos)
                self.h_anchor.copy_(current_protos)
                self.state_initialized = True
                self.anchor_set        = True
            else:
                a      = dynamic_alpha.item()
                self.h = (1.0 - a) * self.h + a * current_protos
                sep = self._inter_class_separation()
                if sep < self.collapse_std_threshold and self.anchor_set:
                    self._collapse_resets += 1
                    print(f"  [COLLAPSE] sep={sep:.4f} -> anchor revert [#{self._collapse_resets}]")
                    self.h = self.h_anchor.clone().to(self.h.device)

        loss = (self.softmax_entropy(logits).mean(0)
                - self.i2t_loss(logits, img_pre_features, text_features)
                - self.inter_mean_loss(logits, img_pre_features))
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if torch.rand(1) > 0.95:
            print(f"  Batch {self._total_batches:4d} | H_global={global_entropy.item():.3f} | "
                  f"H_patch={p_ent.item():.3f} | alpha={dynamic_alpha.item():.3f} | "
                  f"sep={self._inter_class_separation():.4f} | gate_diff={self._gate_fired}")
        return logits.detach()

    def dump_memory_state(self, tag=""):
        fname = os.path.join(self.output_dir, f"memory_state{'_'+tag if tag else ''}.pt")
        sep = self._inter_class_separation()
        torch.save({"h": self.h.cpu(), "h_anchor": self.h_anchor.cpu(),
                    "separation_std": sep, "skipped": self._skipped_batches,
                    "resets": self._collapse_resets, "total": self._total_batches,
                    "gate_fired": self._gate_fired}, fname)
        print(f"\n{'='*50}\n  Memory -> {fname}")
        print(f"  sep_std    : {sep:.4f}")
        print(f"  skipped    : {self._skipped_batches}/{self._total_batches}")
        print(f"  resets     : {self._collapse_resets}")
        print(f"  gate_fired : {self._gate_fired}")
        print(f"{'='*50}\n")

    def collect_params(self):
        params, names = [], []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for np_, p in m.named_parameters():
                    if np_ in ["weight", "bias"]:
                        params.append(p)
                        names.append(f"{nm}.{np_}")
        return params, names

    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm, nn.BatchNorm2d)):
                m.train()
                m.requires_grad_(True)
