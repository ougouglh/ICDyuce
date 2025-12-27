import os
import json
import numpy as np
import torch
from transformers import AutoTokenizer
from tqdm import tqdm
import logging
import sys

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# 自定义处理器确保换行符
class CustomStreamHandler(logging.StreamHandler):
    def emit(self, record):
        msg = self.format(record)
        if not msg.endswith("\n"):
            msg += "\n"
        self.stream.write(msg)
        self.stream.flush()


# 使用自定义处理器
console_handler = CustomStreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s\n'))
logger.addHandler(console_handler)

# 尝试导入KEMTL模型类和函数
try:
    from maintwo import (
        KnowledgeEnhancedMedicalICDClassifier,
        create_section_positions,
        format_input_text,
        predict_other_diagnoses_kemtl,
        extract_keyword_features
    )

    logger.info("成功导入KEMTL模型和函数")
except ImportError:
    logger.warning("无法导入KEMTL模型类和函数，将定义本地版本")


    # 在这里定义与KEMTL模型兼容的函数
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

        # 添加主诊断关键词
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

        # 检查文本中所有可能的症状关键词
        text_lower = text.lower()
        for symptom in all_symptoms:
            if symptom.lower() in text_lower:
                all_keywords.append(symptom)

        # 为避免重复，创建一个集合
        unique_keywords = list(set(all_keywords))

        # 计算关键词特征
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


# 加载ICD编码数据
def load_icd_data(icd_file_path):
    with open(icd_file_path, 'r', encoding='utf-8') as f:
        icd_data = json.load(f)

    # 提取编码列表
    main_codes = list(icd_data['编码字典']['主诊断编码'].keys())
    other_codes = list(icd_data['编码字典']['其他诊断编码'].keys())

    # 创建编码到索引的映射
    main_code_to_idx = {code: idx for idx, code in enumerate(main_codes)}
    other_code_to_idx = {code: idx for idx, code in enumerate(other_codes)}

    return icd_data, main_codes, other_codes, main_code_to_idx, other_code_to_idx


# 加载KEMTL模型的辅助函数
def load_kemtl_model(model_path, device, original_bert_path=None):
    """加载KEMTL模型的辅助函数"""
    logger.info(f"正在从 {model_path} 加载KEMTL模型...")

    # 检查是否有kemtl_model.pt文件
    kemtl_model_path = os.path.join(model_path, "kemtl_model.pt")
    if os.path.exists(kemtl_model_path):
        # 直接加载KEMTL模型
        checkpoint = torch.load(kemtl_model_path, map_location=device)
        config = checkpoint.get('config', {})

        num_main_labels = config.get("num_main_labels")
        num_other_labels = config.get("num_other_labels")
        main_codes = config.get("main_codes")
        other_codes = config.get("other_codes")
        bert_model_path = config.get("bert_model_path", original_bert_path)

        logger.info(f"从KEMTL模型文件获取参数: 主诊断={num_main_labels}, 其他诊断={num_other_labels}")

        # 尝试加载ICD数据
        icd_file_path = "data/enhanced_ICD-10.json"
        if os.path.exists(icd_file_path):
            try:
                icd_data, _, _, _, _ = load_icd_data(icd_file_path)
                logger.info("已加载ICD数据用于关系图谱")
            except Exception as e:
                logger.warning(f"加载ICD数据失败: {str(e)}")
                icd_data = None
        else:
            icd_data = None
            logger.warning("找不到ICD数据文件，关系图谱将不可用")

        # 初始化KEMTL模型
        try:
            model = KnowledgeEnhancedMedicalICDClassifier(
                bert_model_path,
                num_main_labels=num_main_labels,
                num_other_labels=num_other_labels,
                main_codes=main_codes,
                other_codes=other_codes,
                icd_data=icd_data
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("成功加载KEMTL模型")
        except (NameError, KeyError) as e:
            logger.error(f"加载KEMTL模型失败: {str(e)}")
            return None, None, None

        model.to(device)
        model.eval()
        return model, main_codes, other_codes

    # 如果没有KEMTL模型文件，尝试使用标准加载流程
    logger.warning("未找到KEMTL模型文件，尝试使用标准加载流程")

    # 首先尝试读取配置文件，作为备份信息源
    config_path = os.path.join(model_path, "config.json")
    main_codes = None
    other_codes = None

    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            saved_config = json.load(f)
            num_main_labels = saved_config.get("num_main_labels")
            num_other_labels = saved_config.get("num_other_labels")
            main_codes = saved_config.get("main_codes")
            other_codes = saved_config.get("other_codes")
            logger.info(f"从配置文件获取标签数量: 主诊断={num_main_labels}, 其他诊断={num_other_labels}")
    else:
        num_main_labels = None
        num_other_labels = None
        logger.warning("找不到配置文件，将尝试从模型检查点获取标签信息")

    # 尝试从训练配置中获取BERT路径
    if original_bert_path is None:
        training_config_path = os.path.join(model_path, "training_config.json")
        if os.path.exists(training_config_path):
            with open(training_config_path, 'r', encoding='utf-8') as f:
                training_config = json.load(f)
                original_bert_path = training_config.get("local_bert_path")
                logger.info(f"从训练配置获取BERT路径: {original_bert_path}")
        else:
            original_bert_path = "medbert-kd-chinese"
            logger.info(f"使用默认BERT路径: {original_bert_path}")

    # 尝试从模型完整文件加载
    complete_model_path = os.path.join(model_path, "model_complete.pt")
    if os.path.exists(complete_model_path):
        checkpoint = torch.load(complete_model_path, map_location=device)

        # 尝试从检查点获取标签数量和编码列表
        num_main_labels = checkpoint.get('num_main_labels', num_main_labels)
        num_other_labels = checkpoint.get('num_other_labels', num_other_labels)
        if main_codes is None:
            main_codes = checkpoint.get('main_codes')
        if other_codes is None:
            other_codes = checkpoint.get('other_codes')

        # 如果仍然没有找到标签数量，返回错误
        if num_main_labels is None or num_other_labels is None:
            logger.error("无法确定模型的标签数量，请检查模型文件和配置")
            return None, None, None

        # 加载ICD数据
        icd_file_path = "data/enhanced_ICD-10.json"
        if os.path.exists(icd_file_path):
            try:
                icd_data, _, _, _, _ = load_icd_data(icd_file_path)
                logger.info("已加载ICD数据用于关系图谱")
            except Exception as e:
                logger.warning(f"加载ICD数据失败: {str(e)}")
                icd_data = None
        else:
            icd_data = None
            logger.warning("找不到ICD数据文件，关系图谱将不可用")

        # 尝试初始化为KEMTL模型，如果失败则回退到普通模型
        try:
            model = KnowledgeEnhancedMedicalICDClassifier(
                original_bert_path,
                num_main_labels=num_main_labels,
                num_other_labels=num_other_labels,
                main_codes=main_codes,
                other_codes=other_codes,
                icd_data=icd_data
            )
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            logger.info("尝试加载为KEMTL模型")
        except (NameError, KeyError) as e:
            logger.warning(f"加载为KEMTL模型失败: {str(e)}，回退到普通模型")
            # 如果KEMTL模型加载失败，尝试导入普通模型
            try:
                from main import EnhancedMedicalICDClassifier
                model = EnhancedMedicalICDClassifier(
                    original_bert_path,
                    num_main_labels=num_main_labels,
                    num_other_labels=num_other_labels,
                    main_codes=main_codes,
                    other_codes=other_codes,
                    icd_data=icd_data
                )
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                logger.info("已从完整模型文件加载为普通模型")
            except (ImportError, NameError) as e:
                logger.error(f"模型加载失败: {str(e)}")
                return None, None, None
    else:
        logger.error("未找到模型文件")
        return None, None, None

    model.to(device)
    model.eval()
    logger.info(f"模型加载完成，主诊断类别数: {num_main_labels}, 其他诊断类别数: {num_other_labels}")
    return model, main_codes, other_codes


# 使用KEMTL模型进行预测
def predict_with_kemtl(model, tokenizer, text, main_codes, other_codes, icd_data, device, threshold=0.25):
    """使用KEMTL模型预测ICD编码"""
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

        # 提取关键词特征和位置 - 先用None作为主诊断代码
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
            main_pred = torch.argmax(main_logits, dim=1).item()
            if main_pred >= len(main_codes):
                logger.warning(f"主诊断预测索引 {main_pred} 超出范围，使用默认索引 0")
                main_pred = 0
            main_code = main_codes[main_pred]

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
                icd_data,
                threshold
            )

        # 格式化为要求的格式：[主诊断编码|其他诊断编码1;其他诊断编码2;…]
        return f"[{main_code}|{';'.join(other_code_list)}]"

    except Exception as e:
        logger.error(f"预测错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"预测失败: {str(e)}"


# 主函数用于执行预测
def main():
    # 直接在这里设置路径，简单直观
    model_path = "models/kemtl_model_20250507_091630"  # 修改为你的实际模型路径
    icd_file_path = "data/enhanced_ICD-10.json"  # ICD编码文件路径
    test_data_path = "data/ICD-Coding-test-B.json"  # 测试数据路径
    output_file_path = "results/0.644kemtl_predictions.json"  # 输出文件路径
    bert_path = "D:/ku/medbert-kd-chinese"  # BERT模型路径
    threshold = 0.25  # 预测阈值

    # 如果需要从命令行参数覆盖设置，可以使用简单的命令行解析
    import sys
    for i, arg in enumerate(sys.argv):
        if arg == "--model-path" and i + 1 < len(sys.argv):
            model_path = sys.argv[i + 1]
        elif arg == "--icd-file" and i + 1 < len(sys.argv):
            icd_file_path = sys.argv[i + 1]
        elif arg == "--test-data" and i + 1 < len(sys.argv):
            test_data_path = sys.argv[i + 1]
        elif arg == "--output-file" and i + 1 < len(sys.argv):
            output_file_path = sys.argv[i + 1]
        elif arg == "--threshold" and i + 1 < len(sys.argv):
            threshold = float(sys.argv[i + 1])

    # 确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")

    # 加载ICD编码数据
    icd_data, main_codes, other_codes, main_code_to_idx, other_code_to_idx = load_icd_data(icd_file_path)
    logger.info(f"加载了 {len(main_codes)} 个主诊断编码和 {len(other_codes)} 个其他诊断编码")

    # 加载KEMTL模型
    model_data = load_kemtl_model(model_path, device, original_bert_path=bert_path)
    if model_data is None:
        logger.error("模型加载失败，退出程序")
        return

    model, loaded_main_codes, loaded_other_codes = model_data

    # 如果模型加载了编码列表，使用加载的列表
    if loaded_main_codes and loaded_other_codes:
        main_codes = loaded_main_codes
        other_codes = loaded_other_codes
        logger.info(f"使用模型加载的编码列表: {len(main_codes)} 个主诊断, {len(other_codes)} 个其他诊断")

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    logger.info("分词器加载完成")

    # 读取测试数据
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    logger.info(f"加载了 {len(test_data)} 条测试记录")

    results = []

    # 逐条预测
    for record in tqdm(test_data, desc="预测中"):
        # 组合四个关键字段
        text = f"[主诉] {record.get('主诉', '')}\n[现病史] {record.get('现病史', '')}\n[既往史] {record.get('既往史', '')}\n[入院诊断] {record.get('入院诊断', '')}"

        # 使用KEMTL模型预测
        prediction = predict_with_kemtl(model, tokenizer, text, main_codes, other_codes, icd_data, device, threshold)

        # 将结果添加到列表
        results.append({
            "病案标识": record["病案标识"],
            "预测结果": prediction
        })

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    # 保存预测结果
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    logger.info(f"预测结果已保存到 {output_file_path}")
    logger.info("示例预测结果:")
    for i in range(min(3, len(results))):
        logger.info(f"{results[i]['病案标识']}: {results[i]['预测结果']}")


if __name__ == "__main__":
    main()