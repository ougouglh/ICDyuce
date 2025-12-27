import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoConfig, AdamW, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from tqdm import tqdm
import logging
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import rcParams
import datetime
import shutil
from collections import Counter

# ======================= 1. 基础设置和工具函数 =======================

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置日志同时输出到文件
log_file = './training.log'
file_handler = logging.FileHandler(log_file, encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)


# 设置随机种子
def set_seed(seed):
    """设置随机种子，确保结果可复现"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


# 初始化种子
set_seed(42)

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"使用设备: {device}")


# 获取时间戳，用于文件夹命名
def get_timestamp():
    """获取当前时间戳，用于命名文件夹"""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# 配置中文字体支持
def configure_chinese_font():
    """配置matplotlib使用中文字体"""
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        logger.info("成功配置中文字体支持")
        return True
    except Exception as e:
        logger.warning(f"配置中文字体失败: {str(e)}，图表中文可能无法正确显示")
        return False


# 格式化输入文本
def format_input_text(text):
    """格式化输入文本，确保包含所有必要的段落标记"""
    required_markers = ["[主诉]", "[现病史]", "[既往史]", "[入院诊断]"]
    formatted_text = text

    if not any(marker in text for marker in required_markers):
        parts = text.split("\n")
        if len(parts) >= 4:
            formatted_text = f"[主诉] {parts[0]}\n[现病史] {parts[1]}\n[既往史] {parts[2]}\n[入院诊断] {parts[3]}"
        else:
            for marker in required_markers:
                keyword = marker.strip("[]")
                if keyword in formatted_text and marker not in formatted_text:
                    formatted_text = formatted_text.replace(keyword, marker)

    return formatted_text


# 创建段落位置标记
def create_section_positions(text, input_ids_len):
    """创建段落位置标记，用于段落级注意力机制"""
    section_positions = torch.zeros(input_ids_len, dtype=torch.long)
    input_text = text.lower()
    section_markers = ["[主诉]", "[现病史]", "[既往史]", "[入院诊断]"]
    offset = 0

    for i, marker in enumerate(section_markers):
        marker_pos = input_text.find(marker.lower(), offset)
        if marker_pos != -1:
            token_pos = int(marker_pos / max(1, len(input_text)) * input_ids_len)
            token_pos = min(token_pos, input_ids_len - 1)
            section_positions[token_pos:] = i
            offset = marker_pos + len(marker)

    return section_positions


# ======================= 2. 增强的模型架构 =======================

# 多类型ICD关系图谱模块（增强版）
class EnhancedICDRelationGraph(nn.Module):
    def __init__(self, main_codes, other_codes, icd_data=None):
        super(EnhancedICDRelationGraph, self).__init__()
        self.main_codes = main_codes
        self.other_codes = other_codes

        # 创建直接并发症关系矩阵
        self.direct_relation_matrix = nn.Parameter(
            torch.zeros(len(main_codes), len(other_codes)),
            requires_grad=True
        )

        # 创建ICD层次关系矩阵
        self.hierarchical_relation_matrix = nn.Parameter(
            torch.zeros(len(main_codes), len(other_codes)),
            requires_grad=True
        )

        # 创建语义相似性关系矩阵
        self.semantic_relation_matrix = nn.Parameter(
            torch.zeros(len(main_codes), len(other_codes)),
            requires_grad=True
        )

        # 关系权重
        self.relation_weights = nn.Parameter(
            torch.FloatTensor([0.6, 0.3, 0.1]),  # 初始权重分配
            requires_grad=True
        )

        # 从ICD数据中初始化关系
        if icd_data:
            self._initialize_from_icd_data(icd_data)
        else:
            self._initialize_basic_relations()

    def _initialize_from_icd_data(self, icd_data):
        """初始化多类型关系矩阵"""
        # 1. 初始化直接并发症关系
        direct_relations = torch.zeros_like(self.direct_relation_matrix.data)
        hierarchical_relations = torch.zeros_like(self.hierarchical_relation_matrix.data)
        semantic_relations = torch.zeros_like(self.semantic_relation_matrix.data)
        relation_count = 0

        for main_idx, main_code in enumerate(self.main_codes):
            if main_code in icd_data['编码字典']['主诊断编码']:
                main_entry = icd_data['编码字典']['主诊断编码'][main_code]

                # 处理直接并发症关系
                if isinstance(main_entry, dict) and 'complications' in main_entry:
                    for complication in main_entry['complications']:
                        if ('icd_code' in complication and
                                complication['icd_code'] in self.other_codes and
                                complication.get('risk_factor', 0) >= 0.6):
                            other_idx = self.other_codes.index(complication['icd_code'])
                            weight = complication.get('risk_factor', 0.5)
                            direct_relations[main_idx, other_idx] = weight
                            relation_count += 1

                # 处理ICD编码层次关系 (ICD层次体系中相同章节或类别的编码)
                if isinstance(main_entry, dict) and 'icd_hierarchy' in main_entry:
                    main_chapter = main_entry['icd_hierarchy'].get('chapter', {}).get('code', '')
                    main_block = main_entry['icd_hierarchy'].get('block', {}).get('code', '')

                    # 查找相同章节或区块的其他编码
                    for other_idx, other_code in enumerate(self.other_codes):
                        if other_code in icd_data['编码字典']['其他诊断编码']:
                            other_entry = icd_data['编码字典']['其他诊断编码'][other_code]
                            if isinstance(other_entry, dict) and 'icd_hierarchy' in other_entry:
                                other_chapter = other_entry['icd_hierarchy'].get('chapter', {}).get('code', '')
                                other_block = other_entry['icd_hierarchy'].get('block', {}).get('code', '')

                                # 相同章节加强关系
                                if main_chapter and main_chapter == other_chapter:
                                    hierarchical_relations[main_idx, other_idx] = 0.5
                                    relation_count += 1

                                # 相同区块进一步加强关系
                                if main_block and main_block == other_block:
                                    hierarchical_relations[main_idx, other_idx] = 0.7
                                    relation_count += 1

                # 处理语义相似性关系 (基于common_symptoms的相似度)
                if isinstance(main_entry, dict) and 'common_symptoms' in main_entry:
                    main_symptoms = {item.get('name', ''): item.get('specificity', 0)
                                     for item in main_entry.get('common_symptoms', [])
                                     if isinstance(item, dict)}

                    for other_idx, other_code in enumerate(self.other_codes):
                        if other_code in icd_data['编码字典']['其他诊断编码']:
                            other_entry = icd_data['编码字典']['其他诊断编码'][other_code]
                            if isinstance(other_entry, dict) and 'common_symptoms' in other_entry:
                                other_symptoms = {item.get('name', ''): item.get('specificity', 0)
                                                  for item in other_entry.get('common_symptoms', [])
                                                  if isinstance(item, dict)}

                                # 计算症状相似度
                                common_symptoms = set(main_symptoms.keys()) & set(other_symptoms.keys())
                                if common_symptoms:
                                    # 计算加权相似度
                                    similarity = 0
                                    for symptom in common_symptoms:
                                        main_spec = main_symptoms.get(symptom, 0)
                                        other_spec = other_symptoms.get(symptom, 0)
                                        # 特异性高的共同症状贡献更大的相似度
                                        similarity += (main_spec + other_spec) / 2

                                    # 归一化相似度，除以症状总数
                                    similarity = similarity / max(1, len(common_symptoms))
                                    semantic_relations[main_idx, other_idx] = min(0.9, similarity)
                                    relation_count += 1

        # 归一化关系矩阵
        for matrix in [direct_relations, hierarchical_relations, semantic_relations]:
            matrix_max = matrix.max()
            if matrix_max > 0:
                matrix.div_(matrix_max)

        logger.info(f"从ICD数据初始化了 {relation_count} 个关系")

        # 更新模型参数
        self.direct_relation_matrix.data.copy_(direct_relations)
        self.hierarchical_relation_matrix.data.copy_(hierarchical_relations)
        self.semantic_relation_matrix.data.copy_(semantic_relations)

    def _initialize_basic_relations(self):
        """基本关系初始化 - 简化版，只使用最关键的关系"""
        # 精简的关键编码关系对
        critical_pairs = [
            # 高血压与关键并发症
            ('I10.x00x032', ['E11.900', 'I50.900x018']),
            # 心绞痛与关键并发症
            ('I20.000', ['I25.103']),
            # 心肌梗死与关键并发症
            ('I21.401', ['I25.103']),
            # 心力衰竭与关键并发症
            ('I50.900x018', ['I10.x00x032', 'E11.900'])
        ]

        # 设置关系权重
        relation_count = 0
        # 创建临时关系矩阵
        direct_relations = torch.zeros_like(self.direct_relation_matrix.data)

        for main_code, other_code_list in critical_pairs:
            if main_code in self.main_codes:
                main_idx = self.main_codes.index(main_code)
                for other_code in other_code_list:
                    if other_code in self.other_codes:
                        other_idx = self.other_codes.index(other_code)
                        direct_relations[main_idx, other_idx] = 0.7  # 设置默认权重
                        relation_count += 1

        # 复制到参数中
        self.direct_relation_matrix.data.copy_(direct_relations)
        logger.info(f"初始化了 {relation_count} 个关键基础关系")

    def enhance_predictions(self, main_logits, other_logits):
        """使用多类型关系矩阵增强预测结果"""
        # 获取主诊断概率分布
        main_probs = F.softmax(main_logits, dim=1)  # [batch_size, num_main_labels]

        # 归一化关系权重
        relation_weights = F.softmax(self.relation_weights, dim=0)

        # 计算各类型关系的增强
        direct_boost = torch.matmul(main_probs, self.direct_relation_matrix)
        hierarchical_boost = torch.matmul(main_probs, self.hierarchical_relation_matrix)
        semantic_boost = torch.matmul(main_probs, self.semantic_relation_matrix)

        # 加权融合各类型关系的增强
        composite_boost = (direct_boost * relation_weights[0] +
                           hierarchical_boost * relation_weights[1] +
                           semantic_boost * relation_weights[2])

        # 应用整体增强权重 - 使用可配置的影响因子（默认0.15）
        enhanced_other_logits = other_logits + 0.15 * composite_boost

        return enhanced_other_logits


# 编码重要性加权 - 聚焦稀有类别
class CodeImportanceWeighting(nn.Module):
    def __init__(self, num_main_labels, num_other_labels, main_codes=None, other_codes=None, icd_data=None):
        super(CodeImportanceWeighting, self).__init__()
        self.num_main_labels = num_main_labels
        self.num_other_labels = num_other_labels
        self.main_codes = main_codes
        self.other_codes = other_codes

        # 初始化编码重要性权重
        self.main_importance = nn.Parameter(torch.ones(num_main_labels), requires_grad=True)
        self.other_importance = nn.Parameter(torch.ones(num_other_labels), requires_grad=True)

        # 从ICD数据初始化重要性权重
        if icd_data and main_codes and other_codes:
            self._initialize_importance(icd_data)

    def _initialize_importance(self, icd_data):
        """从ICD数据初始化编码重要性权重"""
        main_importance = torch.ones_like(self.main_importance.data)
        other_importance = torch.ones_like(self.other_importance.data)

        # 根据频率反比例设置权重 - 更关注稀有编码
        for i, code in enumerate(self.main_codes):
            if code in icd_data['编码字典']['主诊断编码']:
                entry = icd_data['编码字典']['主诊断编码'][code]
                if isinstance(entry, dict) and 'frequency' in entry:
                    freq = entry['frequency']
                    if freq > 0:
                        # 频率越低，重要性越高，但设置上限
                        main_importance[i] = min(3.0, 1.0 / (freq + 0.05))

        for i, code in enumerate(self.other_codes):
            if code in icd_data['编码字典']['其他诊断编码']:
                entry = icd_data['编码字典']['其他诊断编码'][code]
                if isinstance(entry, dict) and 'frequency' in entry:
                    freq = entry['frequency']
                    if freq > 0:
                        # 频率越低，重要性越高，但设置上限
                        other_importance[i] = min(3.0, 1.0 / (freq + 0.05))

        # 更新模型参数
        self.main_importance.data.copy_(main_importance)
        self.other_importance.data.copy_(other_importance)

    def apply_importance(self, main_logits, other_logits):
        """应用编码重要性加权"""
        # 正规化重要性权重，保证数值稳定
        main_weights = F.softplus(self.main_importance)
        other_weights = F.softplus(self.other_importance)

        # 应用权重增强
        weighted_main_logits = main_logits * main_weights.unsqueeze(0)
        weighted_other_logits = other_logits * other_weights.unsqueeze(0)

        return weighted_main_logits, weighted_other_logits


# 任务互补性模块 - 增强任务间信息交互
class TaskComplementarityModule(nn.Module):
    def __init__(self, hidden_size, num_main_labels, num_other_labels):
        super(TaskComplementarityModule, self).__init__()
        self.hidden_size = hidden_size

        # 任务共享表示
        self.shared_representation = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU()
        )

        # 主诊断任务特定表示
        self.main_specific = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU()
        )

        # 其他诊断任务特定表示
        self.other_specific = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU()
        )

        # 主诊断向其他诊断的信息传递
        self.main_to_other = nn.Sequential(
            nn.Linear(num_main_labels, hidden_size // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_size // 2),
            nn.Linear(hidden_size // 2, hidden_size)
        )

        # 其他诊断向主诊断的信息传递
        self.other_to_main = nn.Sequential(
            nn.Linear(num_other_labels, hidden_size // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_size // 2),
            nn.Linear(hidden_size // 2, hidden_size)
        )

        # 输出映射
        self.main_output = nn.Linear(hidden_size, num_main_labels)
        self.other_output = nn.Linear(hidden_size, num_other_labels)

    def forward(self, hidden_states, initial_main_logits, initial_other_logits):
        """应用任务互补性增强"""
        # 计算共享表示
        shared_features = self.shared_representation(hidden_states)

        # 计算任务特定表示
        main_features = self.main_specific(hidden_states)
        other_features = self.other_specific(hidden_states)

        # 计算任务交互特征
        main_probs = F.softmax(initial_main_logits, dim=1)
        other_probs = torch.sigmoid(initial_other_logits)

        main_to_other_features = self.main_to_other(main_probs)
        other_to_main_features = self.other_to_main(other_probs)

        # 双向增强特征
        main_enhanced = shared_features + other_to_main_features * 0.3
        other_enhanced = shared_features + main_to_other_features * 0.3

        # 最终预测
        main_logits = self.main_output(main_enhanced)
        other_logits = self.other_output(other_enhanced)

        return main_logits, other_logits


# 平衡损失函数 - 针对不平衡问题
class BalancedLossFunction(nn.Module):
    def __init__(self, num_main_labels, num_other_labels, main_codes=None, other_codes=None, icd_data=None):
        super(BalancedLossFunction, self).__init__()
        self.num_main_labels = num_main_labels
        self.num_other_labels = num_other_labels

        # 初始化标签权重
        self.main_label_weights = torch.ones(num_main_labels)
        self.other_label_weights = torch.ones(num_other_labels)

        # 从ICD数据初始化标签权重
        if icd_data and main_codes and other_codes:
            self._initialize_weights(icd_data, main_codes, other_codes)

    def _initialize_weights(self, icd_data, main_codes, other_codes):
        """初始化标签权重，更关注稀有标签"""
        for i, code in enumerate(main_codes):
            if code in icd_data['编码字典']['主诊断编码']:
                entry = icd_data['编码字典']['主诊断编码'][code]
                if isinstance(entry, dict) and 'frequency' in entry:
                    freq = entry['frequency']
                    if freq > 0:
                        # 频率越低，权重越高
                        self.main_label_weights[i] = 1.0 / np.sqrt(freq + 0.05)

        for i, code in enumerate(other_codes):
            if code in icd_data['编码字典']['其他诊断编码']:
                entry = icd_data['编码字典']['其他诊断编码'][code]
                if isinstance(entry, dict) and 'frequency' in entry:
                    freq = entry['frequency']
                    if freq > 0:
                        # 频率越低，权重越高
                        self.other_label_weights[i] = 1.0 / np.sqrt(freq + 0.05)

    def forward(self, main_logits, other_logits, main_labels, other_labels, batch_weights=None):
        """计算平衡的损失函数"""
        device = main_logits.device

        # 归一化标签权重
        main_weights = self.main_label_weights.to(device)
        other_weights = self.other_label_weights.to(device)

        # 计算主诊断的加权交叉熵损失
        main_loss_fn = nn.CrossEntropyLoss(weight=main_weights)
        main_loss = main_loss_fn(main_logits, main_labels)

        # 计算其他诊断的加权二元交叉熵损失
        # 计算正样本权重
        pos_weights = torch.tensor([other_weights[i] for i in range(self.num_other_labels)],
                                   device=device)

        other_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction='none')
        other_loss = other_loss_fn(other_logits, other_labels)

        # 应用批次样本权重（如果提供）
        if batch_weights is not None:
            other_loss = other_loss * batch_weights.unsqueeze(1)

        # 计算平均损失
        other_loss = other_loss.mean()

        # 针对难样本的焦点损失组件
        gamma = 2.0  # 焦点损失因子
        pt_main = torch.exp(-main_loss)
        focal_main = (1 - pt_main) ** gamma * main_loss

        pt_other = torch.exp(-other_loss)
        focal_other = (1 - pt_other) ** gamma * other_loss

        # 组合损失
        total_loss = focal_main * 1.5 + focal_other * 1.0

        return total_loss, focal_main, focal_other


# 自注意力模块
class SelfAttention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads=8, dropout_prob=0.1):
        super(SelfAttention, self).__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        # 查询、键、值的线性变换
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        # 输出投影
        self.output = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / torch.sqrt(torch.tensor(self.attention_head_size, dtype=torch.float))

        if attention_mask is not None:
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            attention_scores = attention_scores + extended_attention_mask

        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        output = self.output(context_layer)
        output = self.dropout(output)
        output = self.layer_norm(output + residual)

        return output


# 改进的段落级注意力（加权特定段落）
class SectionAttention(nn.Module):
    def __init__(self, hidden_size):
        super(SectionAttention, self).__init__()
        # 可学习的段落权重参数 - 初始值基于医学重要性
        self.section_weights = nn.Parameter(torch.FloatTensor([1.5, 1.8, 1.0, 2.0]))  # 主诉, 现病史, 既往史, 入院诊断
        self.attention = nn.Linear(hidden_size, 1)
        self.section_norm = nn.LayerNorm(hidden_size, eps=1e-12)

        # 段落特定处理
        self.section_transforms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU()
            ) for _ in range(4)  # 4个段落
        ])

    def forward(self, hidden_states, attention_mask, section_positions):
        batch_size, seq_len, hidden_size = hidden_states.size()

        # 对每个段落应用特定变换
        transformed_states = torch.zeros_like(hidden_states)  # 创建新tensor而不是修改原tensor
        for section_idx in range(4):
            # 创建段落掩码
            section_mask = (section_positions == section_idx).float().unsqueeze(-1)
            # 应用段落特定变换
            section_hidden = self.section_transforms[section_idx](hidden_states)
            # 更新当前段落的token，使用加法代替原地操作
            transformed_states = transformed_states + section_hidden * section_mask

        # 对于没有任何段落标记的token，使用原始hidden_states
        no_section_mask = (section_positions < 0).float().unsqueeze(-1)
        transformed_states = transformed_states + hidden_states * no_section_mask

        # 计算注意力分数
        attn_scores = self.attention(transformed_states).squeeze(-1)
        attn_scores = attn_scores.masked_fill((1 - attention_mask).bool(), -1e9)

        # 应用段落权重 - 避免原地操作
        weighted_scores = torch.zeros_like(attn_scores)
        for section_idx in range(4):
            section_mask = (section_positions == section_idx).float()
            weighted_scores = weighted_scores + attn_scores * section_mask * self.section_weights[section_idx]

        # 归一化注意力权重
        attn_probs = F.softmax(weighted_scores, dim=1)

        # 加权求和
        weighted_sum = torch.bmm(attn_probs.unsqueeze(1), transformed_states).squeeze(1)

        return self.section_norm(weighted_sum)


# 改进的关键词注意力模块
class KeywordAttention(nn.Module):
    def __init__(self, hidden_size, dropout_prob=0.1):
        super(KeywordAttention, self).__init__()
        self.keyword_scorer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )
        self.keyword_context = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size)
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states, attention_mask, keyword_positions=None):
        # 计算词的重要性分数
        keyword_scores = self.keyword_scorer(hidden_states).squeeze(-1)
        keyword_scores = keyword_scores.masked_fill((1 - attention_mask).bool(), -1e9)

        # 如果有关键词位置信息，则强化这些位置的注意力权重
        if keyword_positions is not None:
            keyword_boost = keyword_positions.float() * 3.0  # 增大增强系数
            keyword_scores = keyword_scores + keyword_boost

        # 计算注意力权重
        keyword_weights = F.softmax(keyword_scores, dim=1)
        keyword_weights = self.dropout(keyword_weights)

        # 加权求和得到关键词表示
        keyword_context = torch.bmm(keyword_weights.unsqueeze(1), hidden_states).squeeze(1)

        # 强化关键词表示
        enhanced_context = self.keyword_context(keyword_context)

        return self.norm(enhanced_context)


# 知识增强医疗ICD分类器
class KnowledgeEnhancedMedicalICDClassifier(nn.Module):
    def __init__(self, bert_model_path, num_main_labels, num_other_labels, main_codes=None, other_codes=None,
                 icd_data=None, dropout=0.1):
        super(KnowledgeEnhancedMedicalICDClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(bert_model_path)
        self.hidden_size = self.bert.config.hidden_size

        # 注意力机制
        self.self_attention = SelfAttention(self.hidden_size)
        self.section_attention = SectionAttention(self.hidden_size)
        self.keyword_attention = KeywordAttention(self.hidden_size)

        # 知识增强组件
        if main_codes and other_codes:
            self.icd_relation_graph = EnhancedICDRelationGraph(main_codes, other_codes, icd_data)
            self.code_importance = CodeImportanceWeighting(num_main_labels, num_other_labels, main_codes, other_codes,
                                                           icd_data)
            self.task_complementarity = TaskComplementarityModule(self.hidden_size, num_main_labels, num_other_labels)
            self.has_icd_graph = True
        else:
            self.icd_relation_graph = None
            self.code_importance = None
            self.task_complementarity = None
            self.has_icd_graph = False
            logger.warning("未提供ICD编码列表，知识增强组件将不可用")

        # 关键词特征融合
        self.keyword_feature_size = 64  # 关键词特征维度
        self.keyword_projection = nn.Linear(64, self.keyword_feature_size)  # 关键词特征投影

        # 特征融合层
        self.shared_mlp = nn.Sequential(
            nn.Linear(self.hidden_size + self.keyword_feature_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 初级分类器
        self.main_classifier_initial = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, num_main_labels)
        )

        self.other_classifier_initial = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, num_other_labels)
        )

        # 最终分类器（当知识增强不可用时使用）
        self.main_classifier_final = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, num_main_labels)
        )

        self.other_classifier_final = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, num_other_labels)
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None, section_positions=None, keyword_features=None,
                keyword_positions=None):
        # BERT编码
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True
        )

        sequence_output = outputs.last_hidden_state

        # 自注意力机制
        attended_output = self.self_attention(sequence_output, attention_mask)

        # 段落级注意力
        if section_positions is not None:
            section_weighted = self.section_attention(attended_output, attention_mask, section_positions)
        else:
            masked_output = attended_output * attention_mask.unsqueeze(-1)
            section_weighted = torch.sum(masked_output, dim=1) / (torch.sum(attention_mask, dim=1, keepdim=True) + 1e-9)

        # 关键词注意力处理
        if keyword_positions is not None:
            keyword_weighted = self.keyword_attention(attended_output, attention_mask, keyword_positions)
        else:
            # 如果没有关键词位置信息，使用零向量
            batch_size = section_weighted.size(0)
            keyword_weighted = torch.zeros(batch_size, self.hidden_size, device=section_weighted.device)

        # 确保keyword_features有正确的维度
        if keyword_features is not None:
            keyword_features = keyword_features.float()
            # 检查维度并修正
            if keyword_features.dim() == 1:
                keyword_features = keyword_features.unsqueeze(0)  # [feature_dim] -> [1, feature_dim]
            keyword_features_projected = self.keyword_projection(keyword_features)
        else:
            # 如果没有关键词特征，使用零向量
            batch_size = section_weighted.size(0)
            keyword_features_projected = torch.zeros(batch_size, self.keyword_feature_size,
                                                     device=section_weighted.device)

        # 检查section_weighted的维度
        if section_weighted.dim() == 1:
            section_weighted = section_weighted.unsqueeze(0)

        # 特征融合
        combined_features = torch.cat([section_weighted, keyword_features_projected], dim=1)

        # 检查维度匹配
        expected_dim = self.hidden_size + self.keyword_feature_size
        if combined_features.size(1) != expected_dim:
            if combined_features.size(1) > expected_dim:
                combined_features = combined_features[:, :expected_dim]
            else:
                # 填充到预期维度
                padding = torch.zeros(combined_features.size(0), expected_dim - combined_features.size(1),
                                      device=combined_features.device)
                combined_features = torch.cat([combined_features, padding], dim=1)

        # 特征融合
        shared_features = self.shared_mlp(combined_features)

        # 初步预测
        main_logits_initial = self.main_classifier_initial(shared_features)
        other_logits_initial = self.other_classifier_initial(shared_features)

        # 如果有知识增强组件，应用知识增强
        if self.has_icd_graph:
            # 应用编码重要性加权
            weighted_main_logits, weighted_other_logits = self.code_importance.apply_importance(
                main_logits_initial, other_logits_initial
            )

            # 应用ICD关系图谱增强
            other_logits_enhanced = self.icd_relation_graph.enhance_predictions(
                weighted_main_logits, weighted_other_logits
            )

            # 任务互补性增强
            main_logits_final, other_logits_final = self.task_complementarity(
                shared_features, weighted_main_logits, other_logits_enhanced
            )

            return main_logits_final, other_logits_final, attended_output
        else:
            # 没有知识增强组件时使用常规分类器
            main_logits = self.main_classifier_final(shared_features)
            other_logits = self.other_classifier_final(shared_features)

            return main_logits, other_logits, attended_output


# ======================= 3. 数据处理 =======================

# 加载ICD编码数据 - 增强版以支持富编码字典
def load_icd_data(icd_file_path):
    """加载ICD编码数据，返回编码字典和索引映射"""
    with open(icd_file_path, 'r', encoding='utf-8') as f:
        icd_data = json.load(f)

    # 获取编码列表
    main_codes = list(icd_data['编码字典']['主诊断编码'].keys())
    other_codes = list(icd_data['编码字典']['其他诊断编码'].keys())

    # 创建编码到索引的映射
    main_code_to_idx = {code: idx for idx, code in enumerate(main_codes)}
    other_code_to_idx = {code: idx for idx, code in enumerate(other_codes)}

    # 确保每个编码都有完整的结构
    for code in main_codes:
        if not isinstance(icd_data['编码字典']['主诊断编码'][code], dict):
            icd_data['编码字典']['主诊断编码'][code] = {
                "description": "",
                "frequency": 0.5,
                "keywords": [],
                "related_codes": [],
                "common_symptoms": [],  # 新增
                "complications": []  # 新增
            }
        else:
            # 确保所有必要字段都存在
            entry = icd_data['编码字典']['主诊断编码'][code]
            if 'description' not in entry:
                entry['description'] = ""
            if 'frequency' not in entry:
                entry['frequency'] = 0.5
            if 'keywords' not in entry:
                entry['keywords'] = []
            if 'related_codes' not in entry:
                entry['related_codes'] = []
            if 'common_symptoms' not in entry:  # 新增
                entry['common_symptoms'] = []
            if 'complications' not in entry:  # 新增
                entry['complications'] = []

    # 同样处理其他诊断编码
    for code in other_codes:
        if not isinstance(icd_data['编码字典']['其他诊断编码'][code], dict):
            icd_data['编码字典']['其他诊断编码'][code] = {
                "description": "",
                "frequency": 0.5,
                "keywords": [],
                "related_codes": [],
                "common_symptoms": [],  # 新增
                "complications": []  # 新增
            }
        else:
            entry = icd_data['编码字典']['其他诊断编码'][code]
            if 'description' not in entry:
                entry['description'] = ""
            if 'frequency' not in entry:
                entry['frequency'] = 0.5
            if 'keywords' not in entry:
                entry['keywords'] = []
            if 'related_codes' not in entry:
                entry['related_codes'] = []
            if 'common_symptoms' not in entry:  # 新增
                entry['common_symptoms'] = []
            if 'complications' not in entry:  # 新增
                entry['complications'] = []

    logger.info(f"加载了 {len(main_codes)} 个主诊断编码和 {len(other_codes)} 个其他诊断编码")
    return icd_data, main_codes, other_codes, main_code_to_idx, other_code_to_idx


# 加载医疗数据
def load_medical_data(data_file_path):
    """加载医疗数据并进行预处理"""
    with open(data_file_path, 'r', encoding='utf-8') as f:
        medical_data = json.load(f)

    processed_data = []
    for record in medical_data:
        text = f"[主诉] {record.get('主诉', '')}\n[现病史] {record.get('现病史', '')}\n[既往史] {record.get('既往史', '')}\n[入院诊断] {record.get('入院诊断', '')}"
        main_code = record.get('主要诊断编码', '')
        other_codes = record.get('其他诊断编码', '').split('；') if record.get('其他诊断编码') else []

        processed_data.append({
            '文本内容': text,
            '主诊断': main_code,
            '其他诊断': other_codes
        })

    return processed_data


# 改进的医疗数据集类 - 增强版以支持关键词特征
class EnhancedMedicalDataset(Dataset):
    def __init__(self, data, tokenizer, main_code_to_idx, other_code_to_idx, icd_data=None, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.main_code_to_idx = main_code_to_idx
        self.other_code_to_idx = other_code_to_idx
        self.num_other_codes = len(other_code_to_idx)
        self.icd_data = icd_data  # ICD编码数据

        self.section_markers = ["[主诉]", "[现病史]", "[既往史]", "[入院诊断]"]

        # 提取所有可能的症状关键词 - 新增
        self.symptom_keywords = set()
        if icd_data and '编码字典' in icd_data:
            # 从主诊断中提取症状
            for code, entry in icd_data['编码字典']['主诊断编码'].items():
                if isinstance(entry, dict) and 'common_symptoms' in entry:
                    for symptom in entry['common_symptoms']:
                        if isinstance(symptom, dict) and 'name' in symptom:
                            self.symptom_keywords.add(symptom['name'])

            # 从其他诊断中提取症状
            for code, entry in icd_data['编码字典']['其他诊断编码'].items():
                if isinstance(entry, dict) and 'common_symptoms' in entry:
                    for symptom in entry['common_symptoms']:
                        if isinstance(symptom, dict) and 'name' in symptom:
                            self.symptom_keywords.add(symptom['name'])

        logger.info(f"从ICD数据中提取了 {len(self.symptom_keywords)} 个症状关键词")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['文本内容']
        main_diagnosis = item['主诊断']
        other_diagnoses = item['其他诊断']

        # 转换为标签索引
        main_label = self.main_code_to_idx.get(main_diagnosis, 0)
        other_labels = torch.zeros(self.num_other_codes)
        for code in other_diagnoses:
            if code in self.other_code_to_idx:
                other_labels[self.other_code_to_idx[code]] = 1

        # 对文本进行编码
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 创建段落位置标记
        section_positions = torch.zeros_like(encoding['input_ids'][0], dtype=torch.long)
        input_text = text.lower()
        offset = 0

        # 标记段落位置
        for i, marker in enumerate(self.section_markers):
            marker_pos = input_text.find(marker.lower(), offset)
            if marker_pos != -1:
                token_pos = int(marker_pos / len(input_text) * len(section_positions))
                token_pos = min(token_pos, len(section_positions) - 1)
                section_positions[token_pos:] = i
                offset = marker_pos + len(marker)

        # 准备关键词特征和关键词位置标记
        keyword_features = torch.zeros(64)  # 假设最多跟踪64个关键词特征
        keyword_positions = torch.zeros_like(encoding['input_ids'][0], dtype=torch.long)

        # 处理关键词特征
        if self.icd_data is not None:
            # 1. 提取主诊断相关的关键词
            main_keywords = []
            if main_diagnosis in self.icd_data['编码字典']['主诊断编码']:
                main_entry = self.icd_data['编码字典']['主诊断编码'][main_diagnosis]
                # 从keywords字段提取
                if isinstance(main_entry, dict) and 'keywords' in main_entry:
                    main_keywords.extend(main_entry['keywords'])
                # 从common_symptoms字段提取 - 新增
                if isinstance(main_entry, dict) and 'common_symptoms' in main_entry:
                    for symptom in main_entry['common_symptoms']:
                        if isinstance(symptom, dict) and 'name' in symptom:
                            main_keywords.append(symptom['name'])

            # 2. 提取其他诊断相关的关键词
            other_keywords = []
            for code in other_diagnoses:
                if code in self.icd_data['编码字典']['其他诊断编码']:
                    other_entry = self.icd_data['编码字典']['其他诊断编码'][code]
                    # 从keywords字段提取
                    if isinstance(other_entry, dict) and 'keywords' in other_entry:
                        other_keywords.extend(other_entry['keywords'])
                    # 从common_symptoms字段提取 - 新增
                    if isinstance(other_entry, dict) and 'common_symptoms' in other_entry:
                        for symptom in other_entry['common_symptoms']:
                            if isinstance(symptom, dict) and 'name' in symptom:
                                other_keywords.append(symptom['name'])

            # 3. 检查所有症状关键词 - 更全面的关键词检查
            additional_keywords = []
            text_lower = text.lower()
            for symptom in self.symptom_keywords:
                if symptom.lower() in text_lower:
                    additional_keywords.append(symptom)

            # 合并所有关键词
            all_keywords = main_keywords + other_keywords + additional_keywords

            # 为避免重复，创建一个集合
            unique_keywords = set(all_keywords)

            # 计算关键词特征（出现 = 1, 不出现 = 0）
            for i, keyword in enumerate(unique_keywords):
                if i >= 64:  # 限制最多64个关键词特征
                    break
                if keyword.lower() in text_lower:
                    keyword_features[i] = 1

                    # 标记关键词位置
                    keyword_pos = text_lower.find(keyword.lower())
                    while keyword_pos != -1:
                        # 转换字符位置到token位置
                        token_pos = int(keyword_pos / len(text_lower) * len(keyword_positions))
                        token_pos = min(token_pos, len(keyword_positions) - 1)

                        # 标记关键词及其周围的tokens
                        keyword_len = len(keyword)
                        token_end = min(token_pos + int(keyword_len / len(text_lower) * len(keyword_positions)) + 1,
                                        len(keyword_positions))
                        keyword_positions[token_pos:token_end] = 1

                        # 寻找下一个出现位置
                        keyword_pos = text_lower.find(keyword.lower(), keyword_pos + 1)

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding['token_type_ids'].flatten() if 'token_type_ids' in encoding else None,
            'section_positions': section_positions,
            'keyword_features': keyword_features,
            'keyword_positions': keyword_positions,
            'main_label': torch.tensor(main_label, dtype=torch.long),
            'other_labels': other_labels
        }


# ======================= 4. 新的损失和训练函数 =======================

# 知识增强的训练流程
def train_with_kemtl(model, train_dataloader, optimizer, scheduler, device, icd_data=None, main_codes=None,
                     other_codes=None, epochs=5, patience=3, val_dataloader=None):
    """使用KEMTL思想的优化训练流程"""
    model.train()

    # 初始化平衡损失函数
    loss_function = BalancedLossFunction(
        len(main_codes), len(other_codes), main_codes, other_codes, icd_data
    ).to(device)

    # 跟踪难样本
    sample_difficulties = {}

    # 早停机制
    best_val_f1 = 0
    patience_counter = 0
    best_state_dict = None

    # 训练历史记录
    history = {
        "train_loss": [],
        "main_loss": [],
        "other_loss": [],
        "val_main_f1": [],
        "val_other_f1": [],
        "val_combined_f1": []
    }

    for epoch in range(epochs):
        total_loss = 0
        total_main_loss = 0
        total_other_loss = 0

        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch_idx, batch in enumerate(progress_bar):
            # 准备数据
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            section_positions = batch['section_positions'].to(device)
            main_labels = batch['main_label'].to(device)
            other_labels = batch['other_labels'].to(device)

            keyword_features = batch.get('keyword_features', None)
            keyword_positions = batch.get('keyword_positions', None)

            if keyword_features is not None:
                keyword_features = keyword_features.to(device)
            if keyword_positions is not None:
                keyword_positions = keyword_positions.to(device)

            optimizer.zero_grad()

            # 前向传播
            main_logits, other_logits, _ = model(
                input_ids,
                attention_mask,
                token_type_ids,
                section_positions,
                keyword_features,
                keyword_positions
            )

            # 计算样本权重 - 关注难样本
            batch_weights = None
            if batch_idx > 0 and len(sample_difficulties) > 0:  # 从第二批开始应用难样本权重
                batch_weights = torch.ones(input_ids.size(0), device=device)
                for i in range(input_ids.size(0)):
                    sample_id = f"batch_{batch_idx}_{i}"
                    if sample_id in sample_difficulties:
                        # 难样本给予更高权重
                        difficulty = sample_difficulties[sample_id]
                        batch_weights[i] = 1.0 + min(1.0, difficulty)

            # 计算损失
            loss, main_loss, other_loss = loss_function(
                main_logits, other_logits, main_labels, other_labels, batch_weights
            )

            # 记录样本困难度
            with torch.no_grad():
                # 主诊断预测
                main_pred = torch.argmax(main_logits, dim=1)
                main_correct = (main_pred == main_labels).float()

                # 其他诊断预测
                other_pred = (torch.sigmoid(other_logits) > 0.5).float()
                other_correct = (other_pred == other_labels).float()
                other_accuracy = other_correct.mean(dim=1)

                # 计算困难度
                for i in range(input_ids.size(0)):
                    difficulty = (1.0 - main_correct[i]) + (1.0 - other_accuracy[i])
                    sample_id = f"batch_{batch_idx}_{i}"
                    sample_difficulties[sample_id] = difficulty.item()

            # 反向传播和优化
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_main_loss += main_loss.item()
            total_other_loss += other_loss.item()

            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Main': f'{main_loss.item():.4f}',
                'Other': f'{other_loss.item():.4f}'
            })

        # 计算平均损失
        avg_loss = total_loss / len(train_dataloader)
        avg_main_loss = total_main_loss / len(train_dataloader)
        avg_other_loss = total_other_loss / len(train_dataloader)

        # 记录训练历史
        history["train_loss"].append(avg_loss)
        history["main_loss"].append(avg_main_loss)
        history["other_loss"].append(avg_other_loss)

        # 验证
        if val_dataloader:
            val_metrics = evaluate(model, val_dataloader, device, main_codes, other_codes, icd_data)
            val_main_f1 = val_metrics['主诊断F1']
            val_other_f1 = val_metrics['其他诊断F1']
            val_f1 = (val_main_f1 + val_other_f1) / 2

            # 记录验证指标
            history["val_main_f1"].append(val_main_f1)
            history["val_other_f1"].append(val_other_f1)
            history["val_combined_f1"].append(val_f1)

            logger.info(
                f"Epoch {epoch + 1}: Loss={avg_loss:.4f}, Val Main F1={val_main_f1:.4f}, Val Other F1={val_other_f1:.4f}")

            # 检查早停
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                # 保存最佳模型状态
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"早停: {patience} 轮未改善")
                    # 恢复最佳模型
                    if best_state_dict:
                        model.load_state_dict(best_state_dict)
                    break
        else:
            logger.info(f"Epoch {epoch + 1}: Loss={avg_loss:.4f}")

    return avg_loss, avg_main_loss, avg_other_loss, history


# 优化的评估函数
def evaluate(model, eval_dataloader, device, main_codes, other_codes, icd_data=None):
    """评估模型性能"""
    model.eval()
    main_preds = []
    main_true = []
    other_preds = []
    other_true = []

    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="评估中"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            section_positions = batch['section_positions'].to(device)
            main_labels = batch['main_label'].to(device)
            other_labels = batch['other_labels'].to(device)

            # 处理关键词特征
            keyword_features = batch.get('keyword_features', None)
            keyword_positions = batch.get('keyword_positions', None)

            if keyword_features is not None:
                keyword_features = keyword_features.to(device)
            if keyword_positions is not None:
                keyword_positions = keyword_positions.to(device)

            main_logits, other_logits, _ = model(
                input_ids,
                attention_mask,
                token_type_ids,
                section_positions,
                keyword_features,
                keyword_positions
            )

            # 预测主诊断
            main_pred = torch.argmax(main_logits, dim=1)
            main_preds.extend(main_pred.cpu().numpy())
            main_true.extend(main_labels.cpu().numpy())

            # 其他诊断预测 - 批量处理
            batch_other_preds = []

            for i in range(len(main_pred)):
                # 获取主诊断编码用于增强预测
                main_idx = main_pred[i].item()
                if main_idx < len(main_codes):
                    main_code = main_codes[main_idx]

                    # 提取当前样本的其他诊断logits
                    sample_other_logits = other_logits[i:i + 1]

                    # 使用优化的预测函数
                    other_pred_codes = predict_other_diagnoses_kemtl(
                        sample_other_logits,
                        other_codes,
                        main_code,
                        icd_data
                    )

                    # 转换为one-hot形式
                    other_pred = torch.zeros(len(other_codes))
                    for code in other_pred_codes:
                        if code in other_codes:
                            other_pred[other_codes.index(code)] = 1

                    batch_other_preds.append(other_pred.numpy())
                else:
                    # 处理异常情况
                    batch_other_preds.append(np.zeros(len(other_codes)))

            other_preds.extend(batch_other_preds)
            other_true.extend(other_labels.cpu().numpy())

    # 计算主诊断指标
    main_accuracy = accuracy_score(main_true, main_preds)
    main_precision, main_recall, main_f1, _ = precision_recall_fscore_support(
        main_true, main_preds, average='weighted', zero_division=0
    )

    # 计算其他诊断指标 - 同时考虑样本级和全局指标
    other_f1_samples = []
    all_other_true = []
    all_other_pred = []

    for i in range(len(other_true)):
        # 收集所有样本的预测和真实标签，用于计算全局指标
        all_other_true.extend([j for j, val in enumerate(other_true[i]) if val > 0.5])
        all_other_pred.extend([j for j, val in enumerate(other_preds[i]) if val > 0.5])

        # 只对有真实标签的样本计算样本级F1
        if sum(other_true[i]) > 0:
            # 真实标签的索引
            true_indices = [j for j, val in enumerate(other_true[i]) if val > 0.5]
            # 预测标签的索引
            pred_indices = [j for j, val in enumerate(other_preds[i]) if val > 0.5]

            # 手动计算F1以便于调试
            tp = len(set(true_indices) & set(pred_indices))
            precision = tp / max(1, len(pred_indices))
            recall = tp / max(1, len(true_indices))
            f1 = 2 * precision * recall / max(1e-8, precision + recall)

            other_f1_samples.append(f1)

    # 取样本级F1的平均值
    sample_level_f1 = np.mean(other_f1_samples) if other_f1_samples else 0

    # 计算全局F1
    from collections import Counter
    true_counter = Counter(all_other_true)
    pred_counter = Counter(all_other_pred)

    # 计算全局TP, FP, FN
    global_tp = sum((true_counter & pred_counter).values())
    global_precision = global_tp / max(1, sum(pred_counter.values()))
    global_recall = global_tp / max(1, sum(true_counter.values()))
    global_f1 = 2 * global_precision * global_recall / max(1e-8, global_precision + global_recall)

    # 计算类别平衡的F1
    # 根据ICD编码的频率将其分为高频和低频两组
    high_freq_codes = set()
    low_freq_codes = set()

    code_frequencies = Counter(all_other_true)
    median_freq = np.median(list(code_frequencies.values())) if code_frequencies else 0

    for code, freq in code_frequencies.items():
        if freq > median_freq:
            high_freq_codes.add(code)
        else:
            low_freq_codes.add(code)

    # 分别计算高频和低频编码的F1
    high_freq_f1 = calculate_group_f1(all_other_true, all_other_pred, high_freq_codes)
    low_freq_f1 = calculate_group_f1(all_other_true, all_other_pred, low_freq_codes)

    # 类别平衡的F1是高频和低频F1的平均
    balanced_f1 = (high_freq_f1 + low_freq_f1) / 2 if high_freq_codes and low_freq_codes else global_f1

    # 综合F1 (考虑全局F1、样本级F1和类别平衡F1)
    combined_f1 = (global_f1 + sample_level_f1 + balanced_f1) / 3

    # 取这些F1的加权平均，作为最终的其他诊断F1分数
    other_f1 = combined_f1

    # 记录详细指标用于调试
    detailed_metrics = {
        "sample_level_f1": sample_level_f1,
        "global_f1": global_f1,
        "balanced_f1": balanced_f1,
        "combined_f1": combined_f1,
        "high_freq_f1": high_freq_f1,
        "low_freq_f1": low_freq_f1,
        "total_samples": len(other_true),
        "samples_with_labels": len(other_f1_samples),
        "avg_true_per_sample": len(all_other_true) / max(1, len(other_f1_samples)),
        "avg_pred_per_sample": len(all_other_pred) / max(1, len(other_true))
    }
    logger.info(f"其他诊断详细指标: {detailed_metrics}")

    # 制作一些示例输出
    examples = []
    for i in range(min(5, len(main_preds))):
        main_code = main_codes[main_preds[i]]
        other_indices = np.where(other_preds[i] > 0.5)[0]
        other_code_list = [other_codes[idx] for idx in other_indices]

        # 添加描述信息
        main_desc = ""
        if icd_data and main_code in icd_data['编码字典']['主诊断编码']:
            main_entry = icd_data['编码字典']['主诊断编码'][main_code]
            if isinstance(main_entry, dict) and 'description' in main_entry:
                main_desc = f" - {main_entry['description']}"

        other_desc_list = []
        for code in other_code_list:
            desc = ""
            if icd_data and code in icd_data['编码字典']['其他诊断编码']:
                other_entry = icd_data['编码字典']['其他诊断编码'][code]
                if isinstance(other_entry, dict) and 'description' in other_entry:
                    desc = f" - {other_entry['description']}"
            other_desc_list.append(f"{code}{desc}")

        formatted_output = f"[{main_code}{main_desc}|{';'.join(other_desc_list)}]"

        true_main_code = main_codes[main_true[i]]
        true_other_indices = np.where(other_true[i] > 0.5)[0]
        true_other_code_list = [other_codes[idx] for idx in true_other_indices]

        # 同样为真实标签添加描述
        true_main_desc = ""
        if icd_data and true_main_code in icd_data['编码字典']['主诊断编码']:
            true_main_entry = icd_data['编码字典']['主诊断编码'][true_main_code]
            if isinstance(true_main_entry, dict) and 'description' in true_main_entry:
                true_main_desc = f" - {true_main_entry['description']}"

        true_other_desc_list = []
        for code in true_other_code_list:
            desc = ""
            if icd_data and code in icd_data['编码字典']['其他诊断编码']:
                true_other_entry = icd_data['编码字典']['其他诊断编码'][code]
                if isinstance(true_other_entry, dict) and 'description' in true_other_entry:
                    desc = f" - {true_other_entry['description']}"
            true_other_desc_list.append(f"{code}{desc}")

        true_formatted_output = f"[{true_main_code}{true_main_desc}|{';'.join(true_other_desc_list)}]"

        examples.append({
            "预测": formatted_output,
            "真实": true_formatted_output
        })

    return {
        "主诊断准确率": main_accuracy,
        "主诊断F1": main_f1,
        "其他诊断F1": other_f1,
        "样本级F1": sample_level_f1,
        "全局F1": global_f1,
        "类别平衡F1": balanced_f1,
        "示例": examples
    }


# 计算特定组编码的F1
def calculate_group_f1(true_flat, pred_flat, code_group):
    """计算特定组编码的F1分数"""
    if not code_group:
        return 0

    # 筛选属于该组的编码
    group_true = [code for code in true_flat if code in code_group]
    group_pred = [code for code in pred_flat if code in code_group]

    # 计算该组的TP
    group_tp = len(set(group_true) & set(group_pred))
    group_precision = group_tp / max(1, len(group_pred))
    group_recall = group_tp / max(1, len(group_true))

    group_f1 = 2 * group_precision * group_recall / max(1e-8, group_precision + group_recall)
    return group_f1


# 知识增强的其他诊断预测函数
def predict_other_diagnoses_kemtl(other_logits, other_codes, main_code=None, icd_data=None, threshold=0.25):
    """知识增强的其他诊断预测函数，针对不平衡数据和稀有编码进行优化"""
    other_probs = torch.sigmoid(other_logits).cpu().numpy()[0]

    # 获取编码频率信息
    code_frequencies = {}
    if icd_data:
        for i, code in enumerate(other_codes):
            if code in icd_data['编码字典']['其他诊断编码']:
                entry = icd_data['编码字典']['其他诊断编码'][code]
                if isinstance(entry, dict) and 'frequency' in entry:
                    code_frequencies[i] = entry['frequency']

    # 获取与主诊断相关的编码
    related_indices = []
    if icd_data and main_code and main_code in icd_data['编码字典']['主诊断编码']:
        main_entry = icd_data['编码字典']['主诊断编码'][main_code]
        if isinstance(main_entry, dict) and 'complications' in main_entry:
            for complication in main_entry['complications']:
                if 'icd_code' in complication and complication['icd_code'] in other_codes:
                    idx = other_codes.index(complication['icd_code'])
                    related_indices.append(idx)

    # 根据主诊断类型调整基础阈值
    base_threshold = threshold
    if main_code:
        if main_code.startswith('I50'):  # 心功能不全，并发症通常较多
            base_threshold = threshold - 0.03
        elif main_code.startswith('I10'):  # 高血压，并发症也较多
            base_threshold = threshold - 0.02
        elif main_code.startswith('I20'):  # 心绞痛
            base_threshold = threshold
        elif main_code.startswith('I21'):  # 心肌梗死
            base_threshold = threshold + 0.02

    # 计算动态阈值
    sorted_probs = np.sort(other_probs)[::-1]  # 降序排序
    if len(sorted_probs) >= 3:
        # 计算自适应成分
        adaptive_component = sorted_probs[:3].mean() * 0.4

        # 自适应比例根据主诊断类型调整
        if main_code and main_code.startswith('I50'):  # 心功能不全通常有更多并发症
            adaptive_weight = 0.4
        else:
            adaptive_weight = 0.3

        # 混合阈值
        threshold_value = base_threshold * (1 - adaptive_weight) + adaptive_component * adaptive_weight
    else:
        threshold_value = base_threshold

    # 选择候选标签
    candidate_indices = []
    top_indices = np.argsort(other_probs)[::-1]  # 降序

    # 首先考虑概率最高的标签
    for i in range(min(2, len(top_indices))):
        idx = top_indices[i]
        if other_probs[idx] > 0.15 and idx < len(other_codes):
            candidate_indices.append(idx)

    # 考虑稀有但重要的编码
    for idx in top_indices:
        if idx in candidate_indices:
            continue

        prob = other_probs[idx]
        # 获取编码频率，稀有编码使用较低阈值
        freq = code_frequencies.get(idx, 0.5)

        # 计算编码特定阈值
        code_threshold = threshold_value
        if freq < 0.05:  # 非常稀有的编码
            code_threshold = threshold_value * 0.7
        elif freq < 0.1:  # 较稀有的编码
            code_threshold = threshold_value * 0.85

        # 如果是与主诊断相关的编码，进一步降低阈值
        if idx in related_indices:
            code_threshold = code_threshold * 0.9

        # 如果概率超过编码特定阈值，加入候选
        if prob >= code_threshold and idx < len(other_codes):
            candidate_indices.append(idx)
            if len(candidate_indices) >= 5:  # 允许更多预测，但后面会进一步筛选
                break

    # 最终筛选
    final_indices = []

    # 首先加入高置信度预测
    high_confidence = [idx for idx in candidate_indices if other_probs[idx] > threshold_value * 1.2]
    final_indices.extend(high_confidence)

    # 然后考虑与主诊断相关的编码
    related_candidates = [idx for idx in candidate_indices if idx in related_indices and idx not in final_indices]
    final_indices.extend(related_candidates[:2])  # 最多添加2个相关编码

    # 最后考虑其他候选
    remaining = [idx for idx in candidate_indices if idx not in final_indices]

    # 根据主诊断类型确定最终预测数量
    max_predictions = 3  # 默认最多3个
    if main_code:
        if main_code.startswith('I50'):  # 心功能不全通常有更多并发症
            max_predictions = 4
        elif main_code.startswith('I10'):  # 高血压，并发症也较多
            max_predictions = 4

    # 添加剩余候选，保证不超过最大预测数
    remaining_slots = max(0, max_predictions - len(final_indices))
    final_indices.extend(remaining[:remaining_slots])

    # 确保至少有一个预测
    if len(final_indices) == 0 and len(other_probs) > 0:
        final_indices.append(np.argmax(other_probs))

    return [other_codes[idx] for idx in final_indices]


# 提取关键词特征和位置
def extract_keyword_features(text, main_code, icd_data, tokenizer, max_length=512):
    """提取文本中的关键词特征和位置"""
    keyword_features = torch.zeros(64)  # 关键词特征向量

    # 初始化token编码
    encoding = tokenizer(
        text,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    keyword_positions = torch.zeros_like(encoding['input_ids'][0])

    if not icd_data:
        return keyword_features, keyword_positions

    # 收集所有症状关键词
    all_symptoms = set()
    for code_dict in [icd_data['编码字典']['主诊断编码'], icd_data['编码字典']['其他诊断编码']]:
        for code, entry in code_dict.items():
            if isinstance(entry, dict) and 'common_symptoms' in entry:
                for symptom in entry['common_symptoms']:
                    if isinstance(symptom, dict) and 'name' in symptom:
                        all_symptoms.add(symptom['name'])

    # 收集可能的关键词
    all_keywords = []

    # 1. 添加主诊断关键词
    if main_code and main_code in icd_data['编码字典']['主诊断编码']:
        main_entry = icd_data['编码字典']['主诊断编码'][main_code]
        # 从keywords字段提取
        if isinstance(main_entry, dict) and 'keywords' in main_entry:
            all_keywords.extend(main_entry['keywords'])
        # 从common_symptoms字段提取
        if isinstance(main_entry, dict) and 'common_symptoms' in main_entry:
            for symptom in main_entry['common_symptoms']:
                if isinstance(symptom, dict) and 'name' in symptom:
                    all_keywords.append(symptom['name'])

        # 从并发症中提取可能的其他诊断关键词
        if isinstance(main_entry, dict) and 'complications' in main_entry:
            for complication in main_entry['complications']:
                if 'icd_code' in complication and complication['icd_code'] in icd_data['编码字典']['其他诊断编码']:
                    other_code = complication['icd_code']
                    other_entry = icd_data['编码字典']['其他诊断编码'][other_code]
                    if isinstance(other_entry, dict) and 'common_symptoms' in other_entry:
                        for symptom in other_entry['common_symptoms']:
                            if isinstance(symptom, dict) and 'name' in symptom:
                                all_keywords.append(symptom['name'])

    # 2. 检查文本中所有可能的症状关键词
    text_lower = text.lower()
    for symptom in all_symptoms:
        if symptom.lower() in text_lower:
            all_keywords.append(symptom)

    # 为避免重复，创建一个集合
    unique_keywords = list(set(all_keywords))

    # 3. 计算关键词特征
    for i, keyword in enumerate(unique_keywords):
        if i >= 64:  # 最多64个关键词
            break

        if keyword.lower() in text_lower:
            keyword_features[i] = 1

            # 标记关键词位置
            keyword_pos = text_lower.find(keyword.lower())
            while keyword_pos != -1:
                # 转换字符位置到token位置
                token_pos = int(keyword_pos / len(text_lower) * len(keyword_positions))
                token_pos = min(token_pos, len(keyword_positions) - 1)

                # 标记关键词及其周围的tokens
                keyword_len = len(keyword)
                token_end = min(token_pos + int(keyword_len / len(text_lower) * len(keyword_positions)) + 1,
                                len(keyword_positions))
                keyword_positions[token_pos:token_end] = 1

                # 寻找下一个出现位置
                keyword_pos = text_lower.find(keyword.lower(), keyword_pos + 1)

    return keyword_features, keyword_positions


# 预测主诊断
def predict_main_diagnosis(main_logits, main_codes):
    """预测主诊断编码"""
    main_pred = torch.argmax(main_logits, dim=1).item()
    if main_pred >= len(main_codes):
        logger.warning(f"主诊断预测索引 {main_pred} 超出范围，使用默认索引 0")
        main_pred = 0
    return main_codes[main_pred]


# 格式化预测结果
def format_prediction_result(main_code, other_code_list, icd_data=None):
    """格式化预测结果为字符串，包括描述信息"""
    main_desc = ""
    if icd_data and main_code in icd_data['编码字典']['主诊断编码']:
        main_entry = icd_data['编码字典']['主诊断编码'][main_code]
        if isinstance(main_entry, dict) and 'description' in main_entry:
            main_desc = f" - {main_entry['description']}"

    other_code_strings = []
    for code in other_code_list:
        desc = ""
        if icd_data and code in icd_data['编码字典']['其他诊断编码']:
            other_entry = icd_data['编码字典']['其他诊断编码'][code]
            if isinstance(other_entry, dict) and 'description' in other_entry:
                desc = f" - {other_entry['description']}"
        other_code_strings.append(f"{code}{desc}")

    return f"[{main_code}{main_desc}|{';'.join(other_code_strings)}]"


# 使用知识增强模型的预测函数
def predict_with_kemtl(model, tokenizer, text, main_codes, other_codes, device, icd_data=None):
    """使用知识增强模型预测ICD编码"""
    model.eval()

    try:
        # 文本格式化和编码
        formatted_text = format_input_text(text)
        inputs = tokenizer(
            formatted_text,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        section_positions = create_section_positions(formatted_text, inputs['input_ids'].size(1))

        # 提取关键词特征和位置 - 先用None作为主诊断代码，后面会更新
        keyword_features, keyword_positions = extract_keyword_features(
            formatted_text, None, icd_data, tokenizer
        )

        # 数据移至设备
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        token_type_ids = inputs.get('token_type_ids')
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        section_positions = section_positions.to(device)
        keyword_features = keyword_features.to(device)
        keyword_positions = keyword_positions.to(device)

        # 模型推理
        with torch.no_grad():
            main_logits, other_logits, _ = model(
                input_ids,
                attention_mask,
                token_type_ids,
                section_positions,
                keyword_features,
                keyword_positions
            )

            # 预测主诊断
            main_code = predict_main_diagnosis(main_logits, main_codes)

            # 更新关键词特征并再次推理
            if icd_data:
                keyword_features, keyword_positions = extract_keyword_features(
                    formatted_text, main_code, icd_data, tokenizer
                )
                keyword_features = keyword_features.to(device)
                keyword_positions = keyword_positions.to(device)

                # 第二次模型推理 - 使用更新的关键词特征
                main_logits, other_logits, _ = model(
                    input_ids,
                    attention_mask,
                    token_type_ids,
                    section_positions,
                    keyword_features,
                    keyword_positions
                )

            # 使用知识增强的预测函数预测其他诊断
            other_code_list = predict_other_diagnoses_kemtl(
                other_logits,
                other_codes,
                main_code,
                icd_data
            )

        # 格式化输出
        return format_prediction_result(main_code, other_code_list, icd_data)

    except Exception as e:
        logger.error(f"预测错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"预测失败: {str(e)}"


# ======================= 5. 可视化与分析函数 =======================

# 绘制训练曲线
def plot_training_curves(history, output_dir):
    """绘制并保存训练曲线"""
    # 配置中文字体
    configure_chinese_font()

    # 绘制四个指标的图表
    plt.figure(figsize=(20, 15))

    # 1. 训练损失
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], 'b-', linewidth=2, label='总损失')
    if 'main_loss' in history and 'other_loss' in history:
        plt.plot(history['main_loss'], 'r--', linewidth=1.5, label='主诊断损失')
        plt.plot(history['other_loss'], 'g--', linewidth=1.5, label='其他诊断损失')
    plt.title('训练损失曲线', fontsize=16)
    plt.xlabel('训练轮次 (Epoch)', fontsize=14)
    plt.ylabel('损失值', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    # 2. 主诊断F1
    plt.subplot(2, 2, 2)
    if 'val_main_f1' in history:
        plt.plot(history['val_main_f1'], 'r-', linewidth=2, label='验证集F1')
    plt.title('主诊断F1分数', fontsize=16)
    plt.xlabel('训练轮次 (Epoch)', fontsize=14)
    plt.ylabel('F1分数', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1.0)
    plt.legend(fontsize=12)

    # 3. 其他诊断F1
    plt.subplot(2, 2, 3)
    if 'val_other_f1' in history:
        plt.plot(history['val_other_f1'], 'g-', linewidth=2, label='验证集F1')
    plt.title('其他诊断F1分数', fontsize=16)
    plt.xlabel('训练轮次 (Epoch)', fontsize=14)
    plt.ylabel('F1分数', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1.0)
    plt.legend(fontsize=12)

    # 4. 综合F1
    plt.subplot(2, 2, 4)
    if 'val_combined_f1' in history:
        plt.plot(history['val_combined_f1'], 'm-', linewidth=2, label='综合F1')
    plt.title('综合F1分数', fontsize=16)
    plt.xlabel('训练轮次 (Epoch)', fontsize=14)
    plt.ylabel('F1分数', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1.0)
    plt.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300)

    # 额外绘制对比图
    if all(k in history for k in ['val_main_f1', 'val_other_f1', 'val_combined_f1']):
        plt.figure(figsize=(12, 8))
        plt.plot(history['val_main_f1'], 'r-', linewidth=2, label='主诊断F1')
        plt.plot(history['val_other_f1'], 'g-', linewidth=2, label='其他诊断F1')
        plt.plot(history['val_combined_f1'], 'm-', linewidth=2, label='综合F1')
        plt.title('模型F1分数对比', fontsize=16)
        plt.xlabel('训练轮次 (Epoch)', fontsize=14)
        plt.ylabel('F1分数', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.ylim(0, 1.0)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'f1_comparison.png'), dpi=300)

    logger.info(f"训练曲线已保存到 {output_dir}")


# 绘制混淆矩阵
def plot_confusion_matrix(main_true, main_preds, main_codes, icd_data=None, output_dir=None):
    """绘制主诊断混淆矩阵"""
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    # 配置中文字体
    configure_chinese_font()

    # 计算混淆矩阵
    cm = confusion_matrix(main_true, main_preds)

    # 获取标签名称
    labels = []
    for code in main_codes:
        label = code
        if icd_data and code in icd_data['编码字典']['主诊断编码']:
            entry = icd_data['编码字典']['主诊断编码'][code]
            if isinstance(entry, dict) and 'description' in entry:
                # 截取描述的前10个字符
                desc = entry['description'][:10]
                label = f"{code}\n{desc}"
        labels.append(label)

    # 绘制混淆矩阵
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title('主诊断混淆矩阵', fontsize=16)
    plt.xlabel('预测标签', fontsize=14)
    plt.ylabel('真实标签', fontsize=14)
    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
        logger.info(f"混淆矩阵已保存到 {output_dir}")

    return plt.gcf()


# 分析其他诊断预测性能
def analyze_other_diagnosis_performance(other_true, other_preds, other_codes, icd_data=None, output_dir=None):
    """分析其他诊断的预测性能"""
    # 收集所有标签的预测情况
    code_metrics = []

    for i, code in enumerate(other_codes):
        # 提取该编码的真实标签和预测标签
        y_true = [sample[i] for sample in other_true]
        y_pred = [sample[i] for sample in other_preds]

        # 计算TP, FP, FN, TN
        tp = sum(1 for t, p in zip(y_true, y_pred) if t > 0.5 and p > 0.5)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t <= 0.5 and p > 0.5)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t > 0.5 and p <= 0.5)
        tn = sum(1 for t, p in zip(y_true, y_pred) if t <= 0.5 and p <= 0.5)

        # 计算指标
        support = tp + fn  # 真实正例数量

        # 处理分母为0的情况
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # 获取编码信息
        code_info = {"编码": code, "支持度": support}

        if icd_data and code in icd_data['编码字典']['其他诊断编码']:
            entry = icd_data['编码字典']['其他诊断编码'][code]
            if isinstance(entry, dict):
                if 'description' in entry:
                    code_info["描述"] = entry['description']
                if 'frequency' in entry:
                    code_info["频率"] = entry['frequency']

        # 添加性能指标
        code_info.update({
            "精确率": precision,
            "召回率": recall,
            "F1分数": f1,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn
        })

        code_metrics.append(code_info)

    # 按支持度排序
    code_metrics.sort(key=lambda x: x["支持度"], reverse=True)

    # 计算高频和低频编码的平均性能
    if len(code_metrics) > 0:
        # 按支持度将编码分为高频和低频两组
        median_support = sorted([m["支持度"] for m in code_metrics])[len(code_metrics) // 2]
        high_freq = [m for m in code_metrics if m["支持度"] >= median_support and m["支持度"] > 0]
        low_freq = [m for m in code_metrics if m["支持度"] < median_support and m["支持度"] > 0]

        # 计算高频编码的平均性能
        high_freq_avg = {
            "精确率": sum(m["精确率"] for m in high_freq) / max(1, len(high_freq)),
            "召回率": sum(m["召回率"] for m in high_freq) / max(1, len(high_freq)),
            "F1分数": sum(m["F1分数"] for m in high_freq) / max(1, len(high_freq))
        }

        # 计算低频编码的平均性能
        low_freq_avg = {
            "精确率": sum(m["精确率"] for m in low_freq) / max(1, len(low_freq)),
            "召回率": sum(m["召回率"] for m in low_freq) / max(1, len(low_freq)),
            "F1分数": sum(m["F1分数"] for m in low_freq) / max(1, len(low_freq))
        }

        # 计算全部编码的平均性能
        all_freq_avg = {
            "精确率": sum(m["精确率"] for m in code_metrics if m["支持度"] > 0) / max(1, len([m for m in code_metrics if
                                                                                              m["支持度"] > 0])),
            "召回率": sum(m["召回率"] for m in code_metrics if m["支持度"] > 0) / max(1, len([m for m in code_metrics if
                                                                                              m["支持度"] > 0])),
            "F1分数": sum(m["F1分数"] for m in code_metrics if m["支持度"] > 0) / max(1, len([m for m in code_metrics if
                                                                                              m["支持度"] > 0]))
        }

        # 打印结果
        logger.info(
            f"高频编码(>{median_support}个样本)平均性能: 精确率={high_freq_avg['精确率']:.4f}, 召回率={high_freq_avg['召回率']:.4f}, F1={high_freq_avg['F1分数']:.4f}")
        logger.info(
            f"低频编码(<={median_support}个样本)平均性能: 精确率={low_freq_avg['精确率']:.4f}, 召回率={low_freq_avg['召回率']:.4f}, F1={low_freq_avg['F1分数']:.4f}")
        logger.info(
            f"所有编码平均性能: 精确率={all_freq_avg['精确率']:.4f}, 召回率={all_freq_avg['召回率']:.4f}, F1={all_freq_avg['F1分数']:.4f}")

        # 可视化高频和低频编码的性能差异
        if output_dir:
            plt.figure(figsize=(15, 10))

            # 绘制F1分数条形图
            plt.subplot(2, 1, 1)
            metrics = ["精确率", "召回率", "F1分数"]
            high_values = [high_freq_avg[m] for m in metrics]
            low_values = [low_freq_avg[m] for m in metrics]
            all_values = [all_freq_avg[m] for m in metrics]

            x = np.arange(len(metrics))
            width = 0.25

            plt.bar(x - width, high_values, width, label='高频编码')
            plt.bar(x, low_values, width, label='低频编码')
            plt.bar(x + width, all_values, width, label='所有编码')

            plt.title('高频vs低频编码性能对比', fontsize=16)
            plt.ylabel('分数', fontsize=14)
            plt.xticks(x, metrics, fontsize=12)
            plt.ylim(0, 1.0)
            plt.legend(fontsize=12)

            # 绘制支持度vs性能散点图
            plt.subplot(2, 1, 2)
            supports = [m["支持度"] for m in code_metrics if m["支持度"] > 0]
            f1_scores = [m["F1分数"] for m in code_metrics if m["支持度"] > 0]

            plt.scatter(supports, f1_scores, alpha=0.7)
            plt.title('支持度与F1分数关系', fontsize=16)
            plt.xlabel('支持度(样本数)', fontsize=14)
            plt.ylabel('F1分数', fontsize=14)
            plt.xscale('log')
            plt.grid(True, linestyle='--', alpha=0.7)

            # 添加拟合曲线
            if len(supports) > 1:
                from scipy import stats
                slope, intercept, r_value, p_value, std_err = stats.linregress(np.log(supports), f1_scores)
                x_fit = np.linspace(min(supports), max(supports), 100)
                y_fit = slope * np.log(x_fit) + intercept
                plt.plot(x_fit, y_fit, 'r--', linewidth=2, label=f'拟合曲线 (R²={r_value ** 2:.2f})')
                plt.legend(fontsize=12)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'other_diagnosis_performance.png'), dpi=300)
            logger.info(f"其他诊断性能分析图已保存到 {output_dir}")

    return {
        "编码指标": code_metrics,
        "高频性能": high_freq_avg if 'high_freq_avg' in locals() else None,
        "低频性能": low_freq_avg if 'low_freq_avg' in locals() else None,
        "总体性能": all_freq_avg if 'all_freq_avg' in locals() else None
    }


# ======================= 6. 主函数 =======================

def main():
    # 启用PyTorch异常检测
    torch.autograd.set_detect_anomaly(True)

    # 参数设置 - 所有训练参数集中在此处，便于修改
    training_params = {
        # 路径配置
        "local_bert_path": "D:\ku\medbert-kd-chinese",  # 根据实际环境修改
        "icd_file_path": "data/enhanced_ICD-10.json",
        "medical_data_path": "data/clean_data.json",
        "base_output_dir": "./models",

        # 训练配置
        "batch_size": 8,
        "learning_rate": 2e-05,
        "epochs": 25,
        "max_grad_norm": 1.0,
        "warmup_steps": 0.15,  # 使用比例而不是具体步数
        "weight_decay": 0.010795030161238794,
        "early_stopping_patience": 5,  # 早停轮数

        # 检查点配置
        "checkpoint_interval": 5,  # 每隔多少个epoch保存检查点
        "keep_best_only": True,  # 训练结束后是否只保留最佳模型

        # 模型配置
        "model_type": "KnowledgeEnhancedMedicalICDClassifier",
        "bert_type": "MedBERT",
        "use_rich_icd": True,  # 使用富编码字典

        # 损失权重配置
        "main_loss_weight": 1.2,  # 主诊断损失权重
        "other_loss_weight": 1.5  # 其他诊断损失权重
    }

    # 创建带时间戳的运行文件夹
    run_timestamp = get_timestamp()
    model_dir = os.path.join(training_params["base_output_dir"], f"kemtl_model_{run_timestamp}")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # 设置日志
    model_log_file = os.path.join(model_dir, 'training.log')
    model_file_handler = logging.FileHandler(model_log_file, encoding='utf-8')
    model_file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(model_file_handler)

    logger.info(f"开始新的训练运行，使用MedBERT模型: {training_params['local_bert_path']}")
    logger.info(f"模型将保存在: {model_dir}")

    # 记录训练参数
    training_config = {
        **training_params,
        "run_timestamp": run_timestamp
    }

    with open(os.path.join(model_dir, "training_config.json"), 'w', encoding='utf-8') as f:
        json.dump(training_config, f, ensure_ascii=False, indent=4)

    # 加载编码数据
    icd_data, main_codes, other_codes, main_code_to_idx, other_code_to_idx = load_icd_data(
        training_params["icd_file_path"])
    logger.info(f"主诊断编码数量: {len(main_codes)}")
    logger.info(f"其他诊断编码数量: {len(other_codes)}")

    # 加载医疗数据
    medical_data = load_medical_data(training_params["medical_data_path"])
    logger.info(f"加载了 {len(medical_data)} 条医疗记录")

    # 数据集分割
    train_data, temp_data = train_test_split(medical_data, test_size=0.2, random_state=42)
    val_data, test_data = train_test_split(temp_data, test_size=0.6, random_state=42)
    logger.info(f"训练集大小: {len(train_data)}, 验证集大小: {len(val_data)}, 测试集大小: {len(test_data)}")

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(training_params["local_bert_path"], use_fast=False)  # 强制使用非 fast 分词器
    logger.info(f"已加载分词器: {training_params['local_bert_path']}")

    # 创建数据集和数据加载器 - 传递ICD数据以支持关键词特征
    train_dataset = EnhancedMedicalDataset(train_data, tokenizer, main_code_to_idx, other_code_to_idx, icd_data)
    val_dataset = EnhancedMedicalDataset(val_data, tokenizer, main_code_to_idx, other_code_to_idx, icd_data)
    test_dataset = EnhancedMedicalDataset(test_data, tokenizer, main_code_to_idx, other_code_to_idx, icd_data)

    train_dataloader = DataLoader(train_dataset, batch_size=training_params["batch_size"], shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=training_params["batch_size"])
    test_dataloader = DataLoader(test_dataset, batch_size=training_params["batch_size"])

    # 初始化知识增强模型
    model = KnowledgeEnhancedMedicalICDClassifier(
        training_params["local_bert_path"],
        num_main_labels=len(main_codes),
        num_other_labels=len(other_codes),
        main_codes=main_codes,
        other_codes=other_codes,
        icd_data=icd_data
    )
    model.to(device)
    logger.info("初始化知识增强模型: KnowledgeEnhancedMedicalICDClassifier")

    # 分层学习率设置
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']

    bert_params = [
        {
            'params': [p for n, p in param_optimizer if 'bert' in n and not any(nd in n for nd in no_decay)],
            'weight_decay': training_params["weight_decay"],
            'lr': training_params["learning_rate"] / 10.0
        },
        {
            'params': [p for n, p in param_optimizer if 'bert' in n and any(nd in n for nd in no_decay)],
            'weight_decay': 0.0,
            'lr': training_params["learning_rate"] / 10.0
        }
    ]
    custom_params = [
        {
            'params': [p for n, p in param_optimizer if 'bert' not in n and not any(nd in n for nd in no_decay)],
            'weight_decay': training_params["weight_decay"],
            'lr': training_params["learning_rate"]
        },
        {
            'params': [p for n, p in param_optimizer if 'bert' not in n and any(nd in n for nd in no_decay)],
            'weight_decay': 0.0,
            'lr': training_params["learning_rate"]
        }
    ]
    optimizer_grouped_parameters = bert_params + custom_params

    optimizer = AdamW(optimizer_grouped_parameters)
    total_steps = len(train_dataloader) * training_params["epochs"]
    warmup_steps = int(total_steps * training_params["warmup_steps"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    logger.info(f"总训练步数: {total_steps}, 预热步数: {warmup_steps}")

    # 使用KEMTL训练流程
    logger.info("开始KEMTL增强训练...")
    avg_loss, avg_main_loss, avg_other_loss, history = train_with_kemtl(
        model,
        train_dataloader,
        optimizer,
        scheduler,
        device,
        icd_data,
        main_codes,
        other_codes,
        epochs=training_params["epochs"],
        patience=training_params["early_stopping_patience"],
        val_dataloader=val_dataloader
    )

    # 保存训练历史记录
    with open(os.path.join(model_dir, "training_history.json"), 'w', encoding='utf-8') as f:
        history_serializable = {}
        for k, v in history.items():
            if isinstance(v, list) and len(v) > 0 and isinstance(v[0], (int, float)):
                history_serializable[k] = [float(x) for x in v]
            else:
                history_serializable[k] = v
        json.dump(history_serializable, f, ensure_ascii=False, indent=4)

    # 绘制训练曲线
    plot_training_curves(history, model_dir)

    # 在测试集上评估模型
    logger.info("在测试集上评估模型...")
    test_metrics = evaluate(model, test_dataloader, device, main_codes, other_codes, icd_data)

    logger.info(f"测试集主诊断准确率: {test_metrics['主诊断准确率']:.4f}")
    logger.info(f"测试集主诊断F1: {test_metrics['主诊断F1']:.4f}")
    logger.info(f"测试集其他诊断F1: {test_metrics['其他诊断F1']:.4f}")

    # 保存测试结果
    with open(os.path.join(model_dir, "test_results.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "主诊断准确率": float(test_metrics['主诊断准确率']),
            "主诊断F1": float(test_metrics['主诊断F1']),
            "其他诊断F1": float(test_metrics['其他诊断F1']),
            "示例": test_metrics['示例']
        }, f, ensure_ascii=False, indent=4)

    # 保存完整模型
    logger.info("保存完整模型...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            "num_main_labels": len(main_codes),
            "num_other_labels": len(other_codes),
            "main_codes": main_codes,
            "other_codes": other_codes,
            "bert_model_path": training_params["local_bert_path"]
        }
    }, os.path.join(model_dir, "kemtl_model.pt"))

    # 保存tokenizer
    tokenizer.save_pretrained(model_dir)

    # 示例预测
    logger.info("\n预测示例:")
    for i, example in enumerate(test_metrics['示例']):
        logger.info(f"示例 {i + 1}:")
        logger.info(f"预测: {example['预测']}")
        logger.info(f"真实: {example['真实']}")
        logger.info("---")

    # 实际应用示例
    sample_text = "[主诉] 胸闷胸痛10年余，加重伴手脚无力2天\n[现病史] 患者10年前开始出现发作性胸闷、喘，有时伴后背部胀痛\n[既往史] 有高血压病史10年\n[入院诊断] 慢性心功能不全急性加重"
    prediction = predict_with_kemtl(model, tokenizer, sample_text, main_codes, other_codes, device, icd_data)
    logger.info(f"\n示例文本预测结果: {prediction}")

    logger.info(f"知识增强医疗ICD编码模型训练和评估完成! 模型保存在 {model_dir}")


if __name__ == "__main__":
    main()