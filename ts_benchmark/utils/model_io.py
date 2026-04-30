"""
模型保存和加载工具类
支持PyTorch模型的保存、加载和相关文件管理功能
"""

import os
import torch
import pickle
import json
from typing import Any, Dict, Optional, Union
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelIOManager:
    """
    模型输入输出管理器
    负责处理模型的保存、加载以及相关元数据的管理
    """
    
    def __init__(self):
        """初始化模型I/O管理器"""
        pass
    
    def save_model(self, model: torch.nn.Module, save_path: str, 
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[Any] = None,
                   epoch: Optional[int] = None,
                   loss: Optional[float] = None,
                   metadata: Optional[Dict] = None) -> bool:
        """
        保存模型及相关信息
        
        Args:
            model: PyTorch模型
            save_path: 保存路径
            optimizer: 优化器（可选）
            scheduler: 学习率调度器（可选）
            epoch: 当前训练轮次（可选）
            loss: 当前损失值（可选）
            metadata: 额外的元数据（可选）
            
        Returns:
            bool: 保存是否成功
        """
        try:
            # 创建保存目录
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
                logger.info(f"创建保存目录: {save_dir}")
            
            # 准备保存的数据
            save_data = {
                'model_state_dict': model.state_dict(),
                'save_time': datetime.now().isoformat(),
                'model_class': model.__class__.__name__
            }
            
            # 添加可选组件
            if optimizer is not None:
                save_data['optimizer_state_dict'] = optimizer.state_dict()
                save_data['optimizer_class'] = optimizer.__class__.__name__
                
            if scheduler is not None:
                save_data['scheduler_state_dict'] = scheduler.state_dict()
                save_data['scheduler_class'] = scheduler.__class__.__name__
                
            if epoch is not None:
                save_data['epoch'] = epoch
                
            if loss is not None:
                save_data['loss'] = loss
                
            if metadata is not None:
                save_data['metadata'] = metadata
            
            # 保存模型
            torch.save(save_data, save_path)
           # logger.info(f"模型成功保存到: {save_path}")
            
            # 保存模型信息摘要
            self._save_model_summary(save_path, save_data)
            
            return True
            
        except Exception as e:
            logger.error(f"保存模型失败: {str(e)}")
            return False
    
    def load_model(self, model: torch.nn.Module, load_path: str, 
                   device: Optional[torch.device] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[Any] = None,
                   strict: bool = True) -> torch.nn.Module:
        """
        加载模型及相关信息
        
        Args:
            model: 要加载权重的模型实例
            load_path: 模型文件路径
            device: 目标设备
            optimizer: 优化器（可选，用于恢复训练状态）
            scheduler: 学习率调度器（可选）
            strict: 是否严格匹配模型结构
            
        Returns:
            torch.nn.Module: 加载权重后的模型
        """
        try:
            if not os.path.exists(load_path):
                raise FileNotFoundError(f"模型文件不存在: {load_path}")
            
            # 设置设备
            if device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # 加载模型数据
            checkpoint = torch.load(load_path, map_location=device)#, weights_only = False
            logger.info(f"从 {load_path} 加载模型检查点")
            
            # 加载模型权重
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
                logger.info("模型权重加载完成")
            else:
                # 兼容直接保存state_dict的情况
                model.load_state_dict(checkpoint, strict=strict)
                logger.info("模型权重加载完成（兼容模式）")
            
            # 加载优化器状态
            if optimizer is not None and 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                logger.info("优化器状态加载完成")
            
            # 加载学习率调度器状态
            if scheduler is not None and 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                logger.info("学习率调度器状态加载完成")
            
            # 打印加载信息
            if 'save_time' in checkpoint:
                logger.info(f"模型保存时间: {checkpoint['save_time']}")
            if 'epoch' in checkpoint:
                logger.info(f"训练轮次: {checkpoint['epoch']}")
            if 'loss' in checkpoint:
                logger.info(f"损失值: {checkpoint['loss']}")
            
            return model
            
        except Exception as e:
            logger.error(f"加载模型失败: {str(e)}")
            raise
    
    def load_checkpoint_info(self, load_path: str) -> Dict:
        """
        只加载检查点信息，不加载模型权重
        
        Args:
            load_path: 模型文件路径
            
        Returns:
            Dict: 检查点信息
        """
        try:
            if not os.path.exists(load_path):
                raise FileNotFoundError(f"模型文件不存在: {load_path}")
            
            checkpoint = torch.load(load_path, map_location='cpu')
            
            # 提取元信息
            info = {}
            meta_keys = ['save_time', 'model_class', 'optimizer_class', 
                        'scheduler_class', 'epoch', 'loss', 'metadata']
            
            for key in meta_keys:
                if key in checkpoint:
                    info[key] = checkpoint[key]
            
            return info
            
        except Exception as e:
            logger.error(f"加载检查点信息失败: {str(e)}")
            return {}
    
    def _save_model_summary(self, model_path: str, save_data: Dict) -> None:
        """
        保存模型信息摘要到JSON文件
        
        Args:
            model_path: 模型文件路径
            save_data: 保存的数据
        """
        try:
            summary_path = model_path.replace('.pth', '_summary.json')
            
            summary = {}
            meta_keys = ['save_time', 'model_class', 'optimizer_class', 
                        'scheduler_class', 'epoch', 'loss', 'metadata']
            
            for key in meta_keys:
                if key in save_data:
                    summary[key] = save_data[key]
            
            summary['model_file'] = os.path.basename(model_path)
            summary['model_size_mb'] = round(os.path.getsize(model_path) / (1024 * 1024), 2)
            
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            
         #   logger.info(f"模型摘要保存到: {summary_path}")
            
        except Exception as e:
            logger.warning(f"保存模型摘要失败: {str(e)}")
    
    def save_config(self, config: Any, save_path: str) -> bool:
        """
        保存模型配置
        
        Args:
            config: 配置对象
            save_path: 保存路径
            
        Returns:
            bool: 保存是否成功
        """
        try:
            # 创建保存目录
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
            
            # 如果是对象，转换为字典
            if hasattr(config, '__dict__'):
                config_dict = vars(config)
            else:
                config_dict = config
            
            # 保存配置
            if save_path.endswith('.json'):
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(config_dict, f, ensure_ascii=False, indent=2, default=str)
            else:
                with open(save_path, 'wb') as f:
                    pickle.dump(config_dict, f)
            
            logger.info(f"配置保存到: {save_path}")
            return True
            
        except Exception as e:
            logger.error(f"保存配置失败: {str(e)}")
            return False
    
    def load_config(self, load_path: str) -> Dict:
        """
        加载模型配置
        
        Args:
            load_path: 配置文件路径
            
        Returns:
            Dict: 配置字典
        """
        try:
            if not os.path.exists(load_path):
                raise FileNotFoundError(f"配置文件不存在: {load_path}")
            
            if load_path.endswith('.json'):
                with open(load_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
            else:
                with open(load_path, 'rb') as f:
                    config = pickle.load(f)
            
            logger.info(f"配置加载完成: {load_path}")
            return config
            
        except Exception as e:
            logger.error(f"加载配置失败: {str(e)}")
            return {}
    
    def list_models(self, directory: str) -> list:
        """
        列出目录中的所有模型文件
        
        Args:
            directory: 目录路径
            
        Returns:
            list: 模型文件列表
        """
        try:
            if not os.path.exists(directory):
                return []
            
            model_files = []
            for file in os.listdir(directory):
                if file.endswith(('.pt', '.pth')):
                    model_files.append(os.path.join(directory, file))
            
            return sorted(model_files)
            
        except Exception as e:
            logger.error(f"列出模型文件失败: {str(e)}")
            return []
    
    def get_model_size(self, model_path: str) -> float:
        """
        获取模型文件大小（MB）
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            float: 文件大小（MB）
        """
        try:
            if os.path.exists(model_path):
                size_bytes = os.path.getsize(model_path)
                return round(size_bytes / (1024 * 1024), 2)
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"获取模型大小失败: {str(e)}")
            return 0.0 