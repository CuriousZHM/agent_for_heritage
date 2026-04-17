"""
Agent 4: 语义关联 Agent (Logic Mapper)
功能：根据 Agent 3 提取的对象类型，去 Agent 2 生成的索引中查找对应的"保护要求"
建立保护对象类型-保护要求的表（jsonl）
"""

import os
import json
import re
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import sys
import os

# 将当前目录的data文件夹添加到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'data'))
from historical_cities import historical_cities


load_dotenv()


# --- 保护要求模型 ---
class ProtectionRequirement(BaseModel):
    """保护要求"""
    object_type: str = Field(description="保护对象类型")
    object_name: Optional[str] = Field(default=None, description="保护对象名称（如果特指某个具体对象）")
    requirement_text: str = Field(description="保护要求内容")
    source_block_id: int = Field(description="来源文本块ID")
    source_article: Optional[str] = Field(default=None, description="来源条款（如第十九条）")


class LogicMappingResult(BaseModel):
    """逻辑映射结果"""
    mappings: List[ProtectionRequirement] = Field(description="保护对象类型与保护要求的映射列表")


# --- Agent 4: 语义关联 Agent ---
class LogicMapperAgent:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MY_CUSTOM_MODEL_NAME"),
            openai_api_key=os.getenv("MY_CUSTOM_API_KEY"),
            base_url=os.getenv("MY_CUSTOM_BASE_URL"),
            temperature=0
        )
        self.parser = PydanticOutputParser(pydantic_object=LogicMappingResult)

    def _build_prompt(self) -> ChatPromptTemplate:
        """构建提示词模板"""
        return ChatPromptTemplate.from_template(
            """你是一个历史文化保护规划专家。你的任务是从以下文本中提取保护要求，并将其与对应的保护对象类型关联。

文本内容：
{raw_content}

保护对象类型列表：
{object_types}

请根据文本内容，识别其中的保护要求，并将其归类到对应的保护对象类型。保护要求通常包括：
- 对建筑的高度、密度、风貌等控制要求
- 对功能业态的限制要求
- 对修缮、改造的规定
- 对环境保护的要求
- 对历史要素的保护要求

{format_instructions}""",
            partial_variables={
                "format_instructions": self.parser.get_format_instructions()
            }
        )

    def map_protection_requirements(self, blocks: List[Any], protection_objects_data: List[Dict]) -> List[ProtectionRequirement]:
        """
        从文本块中提取保护要求，并与保护对象类型建立关联
        
        Args:
            blocks: Agent 2 生成的索引块列表
            protection_objects_data: Agent 3 提取的保护对象数据
        """
        # 收集所有出现的保护对象类型（包括粗分类和细分类）
        all_types = set()
        for item in protection_objects_data:
            # 添加细分类
            for obj in item.get("objects", []):
                all_types.add(obj.get("object_type", ""))
            # 添加粗分类（如果存在）
            if item.get("content_type"):
                all_types.add(item.get("content_type"))
        
        # 过滤掉空类型
        object_types_str = ", ".join([t for t in all_types if t])
        
        all_mappings = []
        
        # 遍历所有文本块，查找保护要求
        for block in blocks:
            block_id = block.block_id
            content = block.raw_content
            article_number = block.analysis.article_number if block.analysis else None
            
            # 只处理可能包含保护要求的块
            # 通常保护要求类内容包含"应当"、"必须"、"禁止"、"要求"等关键词
            if not any(keyword in content for keyword in ["应当", "必须", "禁止", "要求", "不得", "应遵循"]):
                continue
            
            # 使用 LLM 进行语义提取
            chain = self._build_prompt() | self.llm | self.parser
            
            # 传入保护对象类型列表
            chain_input = {
                "raw_content": content,
                "object_types": object_types_str if object_types_str else "通用保护要求"
            }
            
            try:
                result = chain.invoke(chain_input)
                
                # 为每个映射结果添加来源信息
                for mapping in result.mappings:
                    mapping.source_block_id = block_id
                    mapping.source_article = article_number
                    all_mappings.append(mapping)
                
                if result.mappings:
                    print(f"[+] Block {block_id}: 提取到 {len(result.mappings)} 条保护要求")
                    
            except Exception as e:
                print(f"[-] Block {block_id} 保护要求提取失败: {e}")
                # 如果 LLM 解析失败，使用规则方法作为备选
                fallback_mappings = self._rule_based_extraction(content, block_id, article_number)
                all_mappings.extend(fallback_mappings)
        
        return all_mappings

    def _rule_based_extraction(self, content: str, block_id: int, article_number: Optional[str]) -> List[ProtectionRequirement]:
        """
        基于规则的备选提取方法
        当 LLM 解析失败时使用
        """
        mappings = []
        
        # 预定义类型关键词映射
        type_keywords = {
            "历史建筑": ["历史建筑", "传统民居", "老建筑"],
            "历史文化街区": ["历史文化街区", "历史街区", "街区"],
            "文物保护单位": ["文物保护单位", "文保单位", "不可移动文物"],
            "传统村落": ["传统村落", "古村落", "村落"],
            "历史环境要素": ["古井", "古桥", "古树", "环境要素"],
            "非物质文化遗产": ["非物质文化遗产", "非遗", "民俗"],
        }
        
        # 提取包含"应当"、"必须"等的句子
        sentences = re.split(r'[。；]', content)
        
        for sentence in sentences:
            if not any(keyword in sentence for keyword in ["应当", "必须", "禁止", "要求", "不得"]):
                continue
            
            # 匹配句子中的保护对象类型
            matched_types = []
            for obj_type, keywords in type_keywords.items():
                if any(kw in sentence for kw in keywords):
                    matched_types.append(obj_type)
            
            if matched_types:
                for obj_type in matched_types:
                    mapping = ProtectionRequirement(
                        object_type=obj_type,
                        object_name=None,
                        requirement_text=sentence.strip(),
                        source_block_id=block_id,
                        source_article=article_number
                    )
                    mappings.append(mapping)
        
        return mappings

    def save_results(self, mappings: List[ProtectionRequirement], output_path: str = "protection_requirements.jsonl"):
        """保存映射结果到 JSONL 文件"""
        with open(output_path, "w", encoding="utf-8") as f:
            for mapping in mappings:
                # 转换为可序列化的字典
                data = mapping.dict()
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
        
        print(f"\n[✓] 保护要求映射结果已保存至: {output_path}")
        return output_path

    def build_type_requirements_summary(self, mappings: List[ProtectionRequirement]) -> Dict[str, List[str]]:
        """
        构建类型-保护要求汇总表
        用于快速查询某类保护对象的所有保护要求
        """
        summary = {}
        
        for mapping in mappings:
            obj_type = mapping.object_type
            if obj_type not in summary:
                summary[obj_type] = []
            
            # 避免重复
            if mapping.requirement_text not in summary[obj_type]:
                summary[obj_type].append(mapping.requirement_text)
        
        return summary


def test_agent_4():
    """测试 Agent 4"""
    # 导入 Agent 2 和 Agent 3 的数据
    from MetadataIndexer import load_test_data as load_indexed_blocks
    from agent_3_entity_extractor import EntityExtractorAgent
    
    # 加载 Agent 2 的索引数据
    indexed_file = "indexed_results.jsonl"
    blocks = load_indexed_blocks(indexed_file)
    print(f"[*] 已加载 {len(blocks)} 个索引块")
    
    # 加载 Agent 3 的保护对象数据
    objects_file = "protection_objects.jsonl"
    protection_objects_data = []
    try:
        with open(objects_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    protection_objects_data.append(json.loads(line))
        print(f"[*] 已加载 {len(protection_objects_data)} 个保护对象记录")
    except FileNotFoundError:
        print(f"[-] 文件 {objects_file} 不存在，请先运行 Agent 3")
        # 使用 Agent 3 重新提取
        print("[*] 正在运行 Agent 3...")
        agent_3 = EntityExtractorAgent()
        agent_3_results = agent_3.extract_from_blocks(blocks)
        agent_3.save_results(agent_3_results, objects_file)
        
        # 重新加载
        with open(objects_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    protection_objects_data.append(json.loads(line))
        print(f"[*] 已加载 {len(protection_objects_data)} 个保护对象记录")
    
    # 运行 Agent 4
    agent = LogicMapperAgent()
    mappings = agent.map_protection_requirements(blocks, protection_objects_data)
    
    # 保存结果
    output_file = agent.save_results(mappings)
    
    # 输出汇总
    summary = agent.build_type_requirements_summary(mappings)
    print("\n[汇总] 各类型保护要求数量:")
    for obj_type, requirements in summary.items():
        print(f"  - {obj_type}: {len(requirements)} 条")
    
    return output_file


# --- 运行示例 ---
if __name__ == "__main__":
    output = test_agent_4()
    print(f"\n[结果] 输出文件: {output}")