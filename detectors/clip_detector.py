import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from metrics.base_metrics_class import calculate_metrics_for_train

from .base_detector import AbstractDetector
from detectors import DETECTOR
from loss import LOSSFUNC
from transformers import AutoProcessor, CLIPModel, ViTModel, ViTConfig

logger = logging.getLogger(__name__)


class Adapter(nn.Module):
    """
    Pfeiffer-style adapter implementation:
    Input -> Down-proj -> Non-linearity -> Up-proj -> Residual Connection
    """
    def __init__(self, input_dim, bottleneck_dim, dropout=0.1):
        super().__init__()
        self.down_proj = nn.Linear(input_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.up_proj = nn.Linear(bottleneck_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize to identity
        nn.init.xavier_uniform_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        residual = x
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_proj(x)
        return x + residual

class PfeifferAdapterWrapper(nn.Module):
    """
    Wraps a CLIPEncoderLayer to inject a standard Pfeiffer Adapter after the MLP block.
    """
    def __init__(self, original_layer, bottleneck_dim, dropout=0.1):
        super().__init__()
        self.original_layer = original_layer
        input_dim = original_layer.layer_norm1.normalized_shape[0]
        self.adapter_mlp = Adapter(input_dim, bottleneck_dim, dropout)

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False, **kwargs):
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]

        # Block 1: Attention
        residual = hidden_states
        hidden_states = self.original_layer.layer_norm1(hidden_states)
        try:
            attn_outputs = self.original_layer.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                causal_attention_mask=causal_attention_mask,
                output_attentions=output_attentions,
            )
        except TypeError:
            attn_outputs = self.original_layer.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
            )
        if isinstance(attn_outputs, tuple):
            hidden_states = attn_outputs[0]
            attn_weights = attn_outputs[1] if len(attn_outputs) > 1 else None
        else:
            hidden_states = attn_outputs
            attn_weights = None
        hidden_states = residual + hidden_states

        # Block 2: MLP + adapter
        residual = hidden_states
        hidden_states = self.original_layer.layer_norm2(hidden_states)
        hidden_states = self.original_layer.mlp(hidden_states)
        hidden_states = self.adapter_mlp(hidden_states)
        hidden_states = residual + hidden_states

        if output_attentions:
            return (hidden_states, attn_weights)
        return (hidden_states,)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.original_layer, name)

@DETECTOR.register_module(module_name='clip')
class CLIPDetector(AbstractDetector):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_sifer = config.get('use_sifer', False)  # --- SIFER addition ---
        self.backbone = self.build_backbone(config)
        self.head = nn.Linear(1024, 2)  # for CLIP-large-14
        # self.head = nn.Linear(768, 2) # for CLIP-base-16
        self.loss_func = self.build_loss(config)
        # --- SIFER addition ---
        if self.use_sifer:
            hidden_dim = getattr(self.backbone.config, "hidden_size", 1024)
            self.aux_head = nn.Linear(hidden_dim, self.head.out_features)
            self.sifer_alpha_main = config['sifer_alpha_main']
            self.sifer_alpha_aux = config['sifer_alpha_aux']
            self.sifer_alpha_forget = config['sifer_alpha_forget']
            self.sifer_forget_every = config['sifer_forget_every']
            self.sifer_layer = config['sifer_layer']
            self._sifer_step = 0

    def _log_adapter_trainable_ratio(self, model):
        total_params = sum(p.numel() for p in model.parameters())
        if total_params == 0:
            logger.warning("Cannot log Pfeiffer adapter trainable ratio because no parameters were found.")
            return

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ratio = 100 * trainable_params / total_params
        logger.info(
            "Pfeiffer adapter trainable params: %s/%s (%.6f%%)",
            f"{trainable_params:,}",
            f"{total_params:,}",
            ratio,
        )
        
    def apply_pfeiffer_adapter(self, backbone, config):
        peft_params = config.get('peft_params', {})
        peft_type = peft_params.get('type', 'adapter').lower()
        if peft_type != 'adapter':
            raise ValueError("Only peft_params.type='adapter' (Pfeiffer) is supported.")

        reduction_factor = int(peft_params.get('reduction_factor', 16))
        dropout = float(peft_params.get('dropout', 0.1))
        if reduction_factor <= 0:
            raise ValueError("peft_params.reduction_factor must be a positive integer.")

        for i, layer in enumerate(backbone.encoder.layers):
            input_dim = layer.layer_norm1.normalized_shape[0]
            bottleneck_dim = max(1, input_dim // reduction_factor)
            backbone.encoder.layers[i] = PfeifferAdapterWrapper(
                layer,
                bottleneck_dim,
                dropout,
            )

        for name, param in backbone.named_parameters():
            param.requires_grad = "adapter_mlp" in name

        self._log_adapter_trainable_ratio(backbone)
        return backbone

    def build_backbone(self, config):
        model_name = config.get('backbone_model')
        if not model_name:
            raise ValueError('backbone_model must be set in the detector configuration.')
        _, backbone = get_clip_visual(model_name=model_name)

        if config.get('use_peft', False):
            return self.apply_pfeiffer_adapter(backbone, config)

        for param in backbone.parameters():
            param.requires_grad = False

     
        total_params = sum(p.numel() for p in backbone.parameters())
        trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)

        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable ratio: {100 * trainable_params / total_params:.6f}%")

        print("\nTrainable parameters:")
        for name, p in backbone.named_parameters():
            if p.requires_grad:
                print("  ", name, p.shape)
        return backbone
    
    def build_loss(self, config):
        # prepare the loss function
        loss_class = LOSSFUNC[config['loss_func']]
        loss_func = loss_class()
        return loss_func
    
    def features(self, data_dict: dict) -> torch.tensor:
        feat = self.backbone(data_dict['image'])['pooler_output']
        return feat

    def classifier(self, features: torch.tensor) -> torch.tensor:
        return self.head(features)

    # --- SIFER addition ---
    def _sifer_forget_loss(self, logits: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        return -log_probs.mean()

    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        if not self.use_sifer or 'aux' not in pred_dict:
            pred = pred_dict['cls']
            loss = self.loss_func(pred, label)
            return {'overall': loss}

        main_logits = pred_dict['cls']
        aux_logits = pred_dict['aux']
        loss_main = self.loss_func(main_logits, label)
        loss_aux = self.loss_func(aux_logits, label)
        loss_forget = self._sifer_forget_loss(aux_logits)

        overall = self.sifer_alpha_main * loss_main + self.sifer_alpha_aux * loss_aux
        if self.training:
            self._sifer_step += 1
            if self._sifer_step % self.sifer_forget_every == 0:
                overall = overall + self.sifer_alpha_forget * loss_forget

        return {'overall': overall, 'main': loss_main, 'aux': loss_aux, 'forget': loss_forget}
    
    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        # compute metrics for batch data
        auc, eer, acc, ap = calculate_metrics_for_train(label.detach(), pred.detach())
        metric_batch_dict = {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}
        return metric_batch_dict

    def forward(self, data_dict: dict, inference=False) -> dict:
        if self.use_sifer and not inference:
            outputs = self.backbone(data_dict['image'], output_hidden_states=True, return_dict=True)
            features = outputs['pooler_output']
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) == 0:
                # transformers 5.x may surface empty hidden_states with some wrapped layers
                hidden_states = (outputs.last_hidden_state,)
            layer_idx = min(max(self.sifer_layer, 0), len(hidden_states) - 1)
            aux_feat = hidden_states[layer_idx][:, 0, :]  # cls token from the tapped layer
            pred_aux = self.aux_head(aux_feat)
            pred_main = self.classifier(features)
            prob = torch.softmax(pred_main, dim=1)[:, 1]
            pred_dict = {'cls': pred_main, 'aux': pred_aux, 'prob': prob, 'feat': features}
            return pred_dict

        # No SIFER or inference path
        features = self.features(data_dict)
        pred = self.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        pred_dict = {'cls': pred, 'prob': prob, 'feat': features}
        return pred_dict


def get_clip_visual(model_name = "openai/clip-vit-large-patch14"):
    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    return processor, model.vision_model

def get_vit_model(model_name = "openai/clip-vit-large-patch14"):
    #processor = AutoProcessor.from_pretrained(model_name)
    configuration = ViTConfig(
        image_size=224,
    )
    model = ViTModel.from_pretrained(model_name, config=configuration)
    return None, model
