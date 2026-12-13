#!/usr/bin/env python

"""
将ACT用于强化学习的扩展实现。

主要修改：
1. 添加动作标准差输出头，用于构造动作分布
2. 支持在推理时采样latent（如果use_vae=True）
3. 提供sample_action_with_log_prob方法，返回动作和对数概率

使用方法：
    policy = ACTPolicyForRL(config)
    actions, log_probs, means = policy.sample_action_with_log_prob(batch)
"""

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Normal

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACT, ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE


class ACTForRL(ACT):
    """扩展ACT模型以支持强化学习，添加动作分布输出"""
    
    def __init__(self, config: ACTConfig, use_action_std: bool = True, std_init: float = 0.1):
        """
        Args:
            config: ACT配置
            use_action_std: 是否添加可学习的动作标准差头
            std_init: 标准差初始值（如果使用固定标准差）
        """
        super().__init__(config)
        self.use_action_std = use_action_std
        self.std_init = std_init
        
        # 添加动作标准差输出头（用于构造动作分布）
        if self.use_action_std:
            self.action_std_head = nn.Linear(config.dim_model, config.action_feature.shape[0])
            # 初始化标准差头，使其输出接近std_init
            nn.init.constant_(self.action_std_head.weight, 0.0)
            nn.init.constant_(self.action_std_head.bias, -2.0)  # log(std_init) ≈ -2.3 for std_init=0.1
        else:
            # 固定标准差参数（可学习）
            self.fixed_log_std = nn.Parameter(
                torch.full((config.action_feature.shape[0],), -2.0)  # log(0.1)
            )
        
        # 用于在推理时采样latent的标志
        self.sample_latent_in_inference = False
    
    def forward_with_distribution(
        self, 
        batch: dict[str, Tensor],
        sample_latent: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        前向传播，返回动作、均值、标准差和对数概率
        
        Args:
            batch: 输入批次
            sample_latent: 是否在推理时采样latent（如果use_vae=True）
        
        Returns:
            actions: (B, chunk_size, action_dim) 采样的动作
            means: (B, chunk_size, action_dim) 动作均值
            stds: (B, chunk_size, action_dim) 动作标准差
            log_probs: (B, chunk_size) 动作的对数概率
        """
        # 获取batch_size（从任意输入特征中获取）
        if OBS_IMAGES in batch:
            batch_size = batch[OBS_IMAGES][0].shape[0]
        elif OBS_ENV_STATE in batch:
            batch_size = batch[OBS_ENV_STATE].shape[0]
        elif OBS_STATE in batch:
            batch_size = batch[OBS_STATE].shape[0]
        else:
            batch_size = batch[list(batch.keys())[0]].shape[0]
        
        # 准备latent（支持在推理时采样）
        if self.config.use_vae:
            if ACTION in batch and self.training:
                # 训练时：使用VAE编码器获取latent分布参数
                cls_embed = einops.repeat(
                    self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size
                )
                device = batch[ACTION].device
                if self.config.robot_state_feature and OBS_STATE in batch:
                    robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE])
                    robot_state_embed = robot_state_embed.unsqueeze(1)
                    action_embed = self.vae_encoder_action_input_proj(batch[ACTION])
                    vae_encoder_input = torch.cat([cls_embed, robot_state_embed, action_embed], dim=1)
                else:
                    action_embed = self.vae_encoder_action_input_proj(batch[ACTION])
                    vae_encoder_input = torch.cat([cls_embed, action_embed], dim=1)
                
                pos_embed = self.vae_encoder_pos_enc.clone().detach()
                cls_joint_is_pad = torch.full(
                    (batch_size, 2 if self.config.robot_state_feature else 1),
                    False,
                    device=device,
                )
                key_padding_mask = torch.cat(
                    [cls_joint_is_pad, batch["action_is_pad"]], dim=1
                )
                
                cls_token_out = self.vae_encoder(
                    vae_encoder_input.permute(1, 0, 2),
                    pos_embed=pos_embed.permute(1, 0, 2),
                    key_padding_mask=key_padding_mask,
                )[0]
                latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
                mu = latent_pdf_params[:, : self.config.latent_dim]
                log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]
                latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
            elif sample_latent or self.sample_latent_in_inference:
                # 推理时：如果需要采样，从先验分布采样（这里使用单位高斯先验）
                device = batch[OBS_STATE].device if OBS_STATE in batch else batch[list(batch.keys())[0]].device
                mu = torch.zeros([batch_size, self.config.latent_dim], device=device)
                log_sigma_x2 = torch.zeros([batch_size, self.config.latent_dim], device=device)
                latent_sample = torch.randn_like(mu)  # 从标准正态分布采样
            else:
                # 推理时：使用零latent（原始行为）
                device = batch[OBS_STATE].device if OBS_STATE in batch else batch[list(batch.keys())[0]].device
                mu = log_sigma_x2 = None
                latent_sample = torch.zeros(
                    [batch_size, self.config.latent_dim], 
                    dtype=torch.float32,
                    device=device
                )
        else:
            device = batch[OBS_STATE].device if OBS_STATE in batch else batch[list(batch.keys())[0]].device
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros(
                [batch_size, self.config.latent_dim],
                dtype=torch.float32,
                device=device
            )
        
        # 使用父类的方法处理encoder和decoder
        # 这里需要手动调用encoder和decoder
        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        
        if self.config.robot_state_feature and OBS_STATE in batch:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if self.config.env_state_feature and OBS_ENV_STATE in batch:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        
        if self.config.image_features and OBS_IMAGES in batch:
            for img in batch[OBS_IMAGES]:
                cam_features = self.backbone(img)["feature_map"]
                cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
                cam_features = self.encoder_img_feat_input_proj(cam_features)
                cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
                cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
                encoder_in_tokens.extend(list(cam_features))
                encoder_in_pos_embed.extend(list(cam_pos_embed))
        
        encoder_in_tokens = torch.stack(encoder_in_tokens, dim=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, dim=0)
        
        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        decoder_out = decoder_out.transpose(0, 1)  # (B, S, C)
        
        # 获取动作均值和标准差
        means = self.action_head(decoder_out)  # (B, chunk_size, action_dim)
        
        if self.use_action_std:
            log_stds = self.action_std_head(decoder_out)  # (B, chunk_size, action_dim)
            # 限制标准差范围，避免过大或过小
            log_stds = torch.clamp(log_stds, min=-10.0, max=2.0)
            stds = torch.exp(log_stds)
        else:
            stds = torch.exp(self.fixed_log_std).expand_as(means)
        
        # 构造动作分布（使用独立的高斯分布，每个时间步和每个动作维度）
        # 对于每个时间步，使用多变量正态分布
        action_dim = means.shape[-1]
        actions_list = []
        log_probs_list = []
        
        for t in range(self.config.chunk_size):
            mean_t = means[:, t, :]  # (B, action_dim)
            std_t = stds[:, t, :]    # (B, action_dim)
            
            # 创建独立的高斯分布（每个维度独立）
            dist = Normal(mean_t, std_t)
            
            # 采样动作
            action_t = dist.rsample()  # (B, action_dim)
            
            # 应用tanh变换（如果需要）
            # 注意：如果动作空间是[-1, 1]，可以使用tanh
            # action_t = torch.tanh(action_t)
            
            # 计算对数概率
            log_prob_t = dist.log_prob(action_t).sum(dim=-1)  # (B,)
            
            actions_list.append(action_t)
            log_probs_list.append(log_prob_t)
        
        actions = torch.stack(actions_list, dim=1)  # (B, chunk_size, action_dim)
        log_probs = torch.stack(log_probs_list, dim=1)  # (B, chunk_size)
        
        return actions, means, stds, log_probs
    
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        """保持与原始ACT兼容的前向传播"""
        # 如果不需要分布，使用原始方法
        actions, (mu, log_sigma_x2) = super().forward(batch)
        return actions, (mu, log_sigma_x2)


class ACTPolicyForRL(ACTPolicy):
    """扩展ACTPolicy以支持强化学习"""
    
    def __init__(
        self, 
        config: ACTConfig,
        use_action_std: bool = True,
        std_init: float = 0.1,
        sample_latent_in_inference: bool = False,
    ):
        """
        Args:
            config: ACT配置
            use_action_std: 是否使用可学习的动作标准差头
            std_init: 标准差初始值
            sample_latent_in_inference: 是否在推理时采样latent
        """
        # 先初始化父类，但替换model
        super().__init__(config)
        self.use_action_std = use_action_std
        self.sample_latent_in_inference = sample_latent_in_inference
        
        # 替换model为支持RL的版本
        self.model = ACTForRL(config, use_action_std=use_action_std, std_init=std_init)
        self.model.sample_latent_in_inference = sample_latent_in_inference
    
    def sample_action_with_log_prob(
        self, 
        batch: dict[str, Tensor],
        sample_latent: bool | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        采样动作并返回对数概率（用于强化学习）
        
        Args:
            batch: 观察批次
            sample_latent: 是否采样latent（None时使用配置的默认值）
        
        Returns:
            actions: (B, chunk_size, action_dim) 采样的动作
            log_probs: (B, chunk_size) 动作的对数概率
            means: (B, chunk_size, action_dim) 动作均值
        """
        if sample_latent is None:
            sample_latent = self.sample_latent_in_inference
        
        actions, means, stds, log_probs = self.model.forward_with_distribution(
            batch, 
            sample_latent=sample_latent
        )
        
        return actions, log_probs, means
    
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """选择动作（确定性，用于推理）"""
        # 可以选择使用均值或采样
        actions, log_probs, means = self.sample_action_with_log_prob(
            batch, 
            sample_latent=False  # 推理时不采样latent，使用确定性输出
        )
        # 返回第一个动作（chunk的第一个）
        return actions[:, 0, :]  # (B, action_dim)

