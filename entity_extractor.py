"""
Agent 3: 保护对象提取 Agent (Entity Extractor)
功能：从每个文本块中扫描可能有的保护对象名称和对应的类型
利用 Agent 2 的粗分类（content_type）进行更精确的细分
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

# --- Agent 2 定义的粗分类到细分类的映射 ---
CONTENT_TYPE_MAPPING = {
    # 建筑类保护对象详细名单 → 细分
    "建筑类保护对象详细名单": [
        "历史建筑",
        "传统风貌建筑",
        "传统民居",
        "近现代建筑",
    ],
    # 街区类保护对象详细名单 → 细分
    "街区类保护对象详细名单": [
        "历史文化街区",
        "历史地段",
    ],
    # 文物保护单位详细名单 → 细分
    "文物保护单位详细名单": [
        "全国重点文物保护单位",
        "省级文物保护单位",
        "市级文物保护单位",
        "县区级文物保护单位",
        "未定级不可移动文物",
    ],
    # 村镇类保护对象详细名单 → 细分
    "村镇类保护对象详细名单": [
        "历史文化名镇",
        "历史文化名村",
        "传统村落",
    ],
    # 环境要素详细名单 → 细分
    "环境要素详细名单": [
        "古井",
        "古桥",
        "古树名木",
        "石刻",
        "遗址",
        "水系",
    ],
    # 其他历史文化遗产详细名单 → 细分
    "其他历史文化遗产详细名单": [
        "非物质文化遗产",
        "工业文化遗产",
        "农业文化遗产",
        "水利文化遗产",
        "世界文化遗产",
        "世界自然遗产",
    ],
    # 历史城区详细名单 → 细分
    "历史城区详细名单": [
        "历史城区",
        "古城格局",
        "历史风貌区",
    ],
}

# 获取所有细分类别
ALL_DETAILED_TYPES = []
for types in CONTENT_TYPE_MAPPING.values():
    ALL_DETAILED_TYPES.extend(types)

ALL_DETAILED_TYPES.extend([
    "历史文化名城",
    "历史城区",
    "历史文化街区",
    "历史地段",
    "历史文化名镇",
    "历史文化名村",
    "传统村落",
    "文物保护单位",
    "未定级不可移动文物",
    "历史建筑",
    "传统风貌建筑",
    "历史环境要素",
    "古井",
    "古桥",
    "古树名木",
    "水文化遗产",
    "工业文化遗产",
    "农业文化遗产",
    "灌溉工程遗产",
    "非物质文化遗产",
    "地名文化遗产",
    "革命老区",
    "革命遗址",
    "历史遗址",
    "世界文化遗产",
    "世界自然遗产",
    "国家级风景名胜区",
    "省级风景名胜区",
    "自然保护地",
    "历史街巷",
    "老字号",
    "名人文化",
])


# --- 保护对象模型 ---
class ProtectionObject(BaseModel):
    """单个保护对象"""
    name: Optional[str] = Field(default=None, description="保护对象名称，如果没有则填null")
    object_type: Optional[str] = Field(default=None, description="保护对象类型，如果没有则填null")
    city_name: Optional[str] = Field(default=None, description="所属城市名称（从block元数据注入）")
    protection_period: Optional[str] = Field(default=None, description="保护期限，如2025-2035（从block元数据注入）")


class LineExtractionResult(BaseModel):
    """单行提取结果（LLM输出用，不需要block_id）"""
    objects: List[ProtectionObject] = Field(description="从该行提取到的保护对象列表，可能为空")


class ExtractionResult(BaseModel):
    """最终提取结果（包含block_id）"""
    block_id: int = Field(description="对应的文本块ID")
    objects: List[ProtectionObject] = Field(description="提取到的保护对象列表")


class TableHeaderCheck(BaseModel):
    """检查文本行是否是表头或表名"""
    is_table_header: bool = Field(description="该行是否是表头或表名（如'序号'、'名称'、'类型'等表格列标题，或'附表一：XXX清单'等表名）")


# --- Agent 3: 保护对象提取 Agent ---
class EntityExtractorAgent:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MY_CUSTOM_MODEL_NAME"),
            openai_api_key=os.getenv("MY_CUSTOM_API_KEY"),
            base_url=os.getenv("MY_CUSTOM_BASE_URL"),
            temperature=0
        )
        self.parser = PydanticOutputParser(pydantic_object=ExtractionResult)
        self.line_parser = PydanticOutputParser(pydantic_object=LineExtractionResult)  # 单行提取用
        self.header_check_parser = PydanticOutputParser(pydantic_object=TableHeaderCheck)
        self.content_type_mapping = CONTENT_TYPE_MAPPING
        self.all_types = ALL_DETAILED_TYPES

        # 需要提取的content_type列表（保护对象详细名单类型）
        self.extractable_types = [
            "历史城区详细名单",
            "村镇类保护对象详细名单",
            "街区类保护对象详细名单",
            "文物保护单位详细名单",
            "建筑类保护对象详细名单",
            "环境要素详细名单",
            "其他历史文化遗产详细名单",
        ]

    def _check_is_table_header(self, line: str) -> TableHeaderCheck:
        """检查一行是否是表头或表名
        
        Args:
            line: 文本行
            
        Returns:
            TableHeaderCheck: 检查结果
        """
        check_prompt = ChatPromptTemplate.from_template(
            """请判断以下文本行是否是表格的表头、表名或列标题。
            
判断标准：
- 如果这行是表格的列标题（如"序号"、"名称"、"类型"、"所在位置"、"保护级别"等），则 `is_table_header` = true
- 如果这行是表名/表格标题（如"附表一：历史建筑清单"、"表1 文物保护单位名单"等），则 `is_table_header` = true
- 如果这行是实际的数据行（包含具体的保护对象名称），则 `is_table_header` = false
- 如果这行是描述性文字或段落，则 `is_table_header` = false

## 文本行：
{line}

{format_instructions}""",
            partial_variables={"format_instructions": self.header_check_parser.get_format_instructions()}
        )
        
        chain = check_prompt | self.llm | self.header_check_parser
        
        try:
            result = chain.invoke({"line": line})
            return result
        except Exception as e:
            # 如果解析失败，默认不是表头
            return TableHeaderCheck(is_table_header=False)

    def _is_extractable_type(self, content_type: str) -> bool:
        """检查 content_type 是否属于可提取的保护对象详细名单类型
        
        处理两种特殊情况：
        1. 多个类型用逗号分隔（如 "其他历史文化遗产详细名单，保护要求"）
        2. 完整描述名称（如 "村镇类保护对象详细名单（包括...）"）
        
        Args:
            content_type: content_type 字符串
            
        Returns:
            bool: 是否属于可提取类型
        """
        if not content_type:
            return False
        
        # 提取关键的短类型名称（去掉括号内容和逗号后的部分）
        # 例如："村镇类保护对象详细名单（包括...），保护要求" -> "村镇类保护对象详细名单"
        # 按逗号分割
        parts = content_type.split(',')
        
        for part in parts:
            # 去掉括号内容
            part = re.sub(r'（[^）]*）', '', part)
            part = part.strip()
            
            # 检查是否匹配 extractable_types 中的任意一个
            for extractable in self.extractable_types:
                if extractable in part:
                    return True
        
        return False

    def _split_by_lines(self, text: str) -> List[str]:
        """将文本按行分割，过滤空行和纯标题行
        
        识别并保留带编号的列表项（如 "1. xxx"、"（1）xxx"、"一、xxx" 等）
        """
        lines = text.split('\n')
        result = []
        
        for line in lines:
            stripped = line.strip()
            # 跳过空行
            if not stripped:
                continue
            # 跳过纯标题行（以 # 开头且后面没有实际内容）
            if re.match(r'^#+.*$', stripped):
                continue
            result.append(stripped)
        
        return result
    
    def _should_skip_line(self, line: str) -> bool:
        """预判断该行是否可能包含保护对象，如果是描述性文字则跳过
        
        快速过滤明显不是保护对象列表的行，避免不必要的 LLM 调用。
        
        Returns:
            True: 跳过该行（可能不是保护对象）
            False: 保留该行（需要 LLM 判断）
        """
        line = line.strip()
        
        # 太短的行不太可能是保护对象列表
        if len(line) < 4:
            return True
        
        # 跳过纯数字或纯符号行（如序号）
        if re.match(r'^[\d\.\、\）\]]+$', line):
            return True
        
        # 跳过以 "以下" 开头的描述性段落
        if line.startswith("以下") or line.startswith("包括") or line.startswith("包含"):
            return True
        
        # 跳过"建议申报"等非正式保护对象
        if "建议申报" in line:
            return True
        
        # 跳过没有具体名称的政策性描述
        # 如 "加强历史建筑保护"、"做好文物保护工作" 等
        skip_patterns = [
            r'^加强.*保护',
            r'^做好.*工作',
            r'^完善.*制度',
            r'^建立.*机制',
            r'^落实.*要求',
            r'^推进.*建设',
            r'^开展.*调查',
            r'^编制.*规划',
            r'^制定.*措施',
            r'^保护.*原则',
            r'^保护.*要求',
            r'^保护.*目标',
            r'^保护.*措施',
        ]
        for pattern in skip_patterns:
            if re.match(pattern, line):
                return True
        
        return False


    def _build_prompt(self, content_type: Optional[str] = None, chapter_title: str = "", article_title: str = "", table_context: str = "") -> ChatPromptTemplate:
        """构建提示词模板
        
        Args:
            content_type: Agent 2 提供的粗分类（如"建筑类保护对象详细名单"）
            chapter_title: 章节标题（如"第六章市域历史文化遗产保护"）
            article_title: 条文标题（如"第十九条市域空间整体保护格局"）
            table_context: 表头/表名上下文信息
        """
        # 构建上下文信息
        context_parts = []
        if chapter_title:
            context_parts.append(f"所属章节：{chapter_title}")
        if article_title:
            context_parts.append(f"条文标题：{article_title}")
        context_text = "\n".join(context_parts) if context_parts else "（无明确章节/条文标题信息）"
        
        # 加入表头上下文
        table_context_hint = ""
        if table_context:
            table_context_hint = f"\n\n## 表格上下文（来自表头/表名）\n{table_context}\n\n请结合上述表格的列标题和表名信息来识别保护对象类型。"
        
        # 根据粗分类确定可能的细分类
        if content_type and content_type in self.content_type_mapping:
            # 使用粗分类对应的细分类
            types_hint = f"\n\n建议优先从以下类型中匹配：\n" + ", ".join(self.content_type_mapping[content_type])
        else:
            # 使用所有类型
            types_hint = "参考类型列表：\n" + "\n".join([f"- {t}" for t in self.all_types[:30]])  # 限制数量
        
        return ChatPromptTemplate.from_template(
            """你是一个历史文化保护规划专家。你的任务是从以下文本行中提取保护对象及其类型。注意：保护对象名称必须是具体的需要保护的建筑、文物、街区等实体，比如"北京路历史文化街区"、"故宫博物院"等，不能是抽象的类型，也不能是市政设施、公共空间、风貌格局、活化利用项目等。


            ## 上下文信息
            {context_info}
            {table_context}
            {type_hint}

            ## 提取任务
            请识别以下文本行中的保护对象。如果没有保护对象，输出空数组 []。
            - 保护对象名称
            - 对应的类型（从上述类型中选择，或根据上下文合理命名）

            ## 文本行：
            {raw_content}

            {format_instructions}""",
            partial_variables={
                "context_info": context_text,
                "table_context": table_context_hint,
                "type_hint": types_hint,
                "format_instructions": self.line_parser.get_format_instructions()
            }
        )

    def extract_from_block(self, block: Any) -> ExtractionResult:
        """从单个文本块中提取保护对象（逐行提取）
        
        将文本块按行分割，对每行单独调用 LLM 提取，最后合并结果。
        在提取前会先检测每行是否为表头/表名，如果是则将其作为后续行的上下文信息。
        
        Args:
            block: 完整的 IndexedBlock 对象
        """
        block_id = block.block_id
        content = block.raw_content
        
        # 获取 Agent 2 的语义分析结果
        content_type = None
        chapter_title = ""
        article_title = ""
        city_name = None
        protection_period = None
        
        if hasattr(block, 'analysis') and block.analysis:
            content_type = block.analysis.content_type
            chapter_title = block.analysis.chapter_title or ""
            article_title = block.analysis.article_title or ""
            city_name = block.analysis.city_name or None
            protection_period = block.analysis.protection_period or None
        
        print(f"[*] 处理 Block {block_id}, content_type={content_type}")
        
        # 如果content_type不属于可提取类型，直接跳过提取
        if not self._is_extractable_type(content_type):
            print(f"  [-] content_type [{content_type}] 不属于保护对象详细名单类型，跳过提取")
            return ExtractionResult(block_id=block_id, objects=[])
        
        # 对于extractable_types中的类型，直接进行提取
        print(f"  [✓] 该Block属于保护对象详细名单类型，直接提取")
        
        # 按行分割
        lines = self._split_by_lines(content)
        
        if not lines:
            return ExtractionResult(block_id=block_id, objects=[])
        
        # 逐行提取，追踪表头上下文
        all_objects = []
        table_context = ""  # 追踪当前表格的表头/表名上下文
        table_header_lines = []  # 记录连续的表头行
        skip_current_table = False  # 标记是否跳过当前表格（遇到"建议申报"表头时）
        
        for i, line in enumerate(lines):
            # 首先检查是否是表头或表名（即使在跳过模式也要检测表头）
            try:
                table_check = self._check_is_table_header(line)
                if table_check.is_table_header:
                    # 直接使用原始行去掉空格作为表头上下文
                    line_no_space = line.replace(" ", "").replace("　", "")
                    table_header_lines.append(line_no_space)
                    print(f"  [行 {i+1}] 检测到表头: {line_no_space}")
                    
                    # 检查表头是否包含"建议申报"（去掉空格后比较）
                    if "建议申报" in line_no_space:
                        skip_current_table = True
                        print(f"  [行 {i+1}] 表头包含'建议申报'，跳过当前表格")
                        table_header_lines = []  # 清空表头
                        continue
                    elif skip_current_table:
                        # 如果之前在跳过"建议申报"表格，遇到新表头时：
                        # 只有遇到明确的表名（如"附表X"、"表1"等）才恢复提取
                        # 普通的列标题（如"序号|名称|类型"）不恢复，保持跳过
                        is_table_name = any(kw in line_no_space for kw in ["名录", "表", "附表", "清单", "目录"])
                        if is_table_name:
                            skip_current_table = False
                            print(f"  [行 {i+1}] 遇到新表名（{line_no_space}），恢复提取")
                        else:
                            print(f"  [行 {i+1}] 仍是列标题，保持跳过状态")
                            continue
                    
                    continue  # 表头行不进行提取
                elif table_header_lines:
                    # 之前的行是表头，当前行不是表头
                    # 合并所有表头行作为上下文
                    table_context = " | ".join(table_header_lines)
                    table_header_lines = []  # 清空表头记录
                    print(f"  [表头合并] {table_context}")
            except Exception as e:
                print(f"  [行 {i+1}] 表头检测失败: {e}")
                # 表头检测失败，如果有累积的表头则使用它
                if table_header_lines:
                    table_context = " | ".join(table_header_lines)
                    table_header_lines = []
            
            # 如果当前处于"建议申报"表格中，跳过该行
            if skip_current_table:
                print(f"  [行 {i+1}] 跳过（建议申报表格）: {line[:30]}...")
                continue
            
            # 预过滤：跳过明显不是保护对象列表的行
            if self._should_skip_line(line):
                print(f"  [行 {i+1}] 跳过（预过滤）: {line[:30]}...")
                continue
            
            # 为当前行构建prompt，使用 line_parser（不需要 block_id）
            chain = self._build_prompt(content_type, chapter_title, article_title, table_context) | self.llm | self.line_parser
            
            try:
                result = chain.invoke({"raw_content": line})
                if result.objects:
                    # 过滤掉不完整的保护对象（缺少 name 或 object_type）
                    valid_objects = [obj for obj in result.objects if obj.name and obj.object_type]
                    # 注入城市名和保护期限到每个保护对象
                    for obj in valid_objects:
                        obj.city_name = city_name
                        obj.protection_period = protection_period
                    all_objects.extend(valid_objects)
                    if len(valid_objects) < len(result.objects):
                        print(f"  [行 {i+1}] 过滤掉 {len(result.objects) - len(valid_objects)} 个不完整对象")
                    print(f"  [行 {i+1}] 提取到 {len(valid_objects)} 个保护对象")
            except Exception as e:
                print(f"  [行 {i+1}] 提取失败: {e}")
        
        # 处理循环结束后剩余的表头行（如果block以表头结束）
        if table_header_lines:
            remaining_context = " | ".join(table_header_lines)
            print(f"  [表头残留] {remaining_context}")
            # 检查剩余表头是否包含"建议申报"（去掉空格后比较）
            remaining_no_space = remaining_context.replace(" ", "").replace("　", "")
            if "建议申报" in remaining_no_space:
                # 清空已提取的保护对象
                all_objects = []
                print(f"  [表头残留包含'建议申报']，清除已提取对象")
        
        # 合并结果
        return ExtractionResult(
            block_id=block_id,
            objects=all_objects
        )


    def extract_from_blocks(self, blocks: List[Any]) -> List[ExtractionResult]:
        """从多个文本块中提取保护对象（逐行提取）
        
        Args:
            blocks: IndexedBlock 对象列表
        """
        results = []
        
        for block in blocks:
            result = self.extract_from_block(block)
            results.append(result)
            
            block_id = result.block_id
            
            if result.objects:
                print(f"[+] Block {block_id}: 提取到 {len(result.objects)} 个保护对象")
            else:
                print(f"[-] Block {block_id}: 未提取到保护对象")
        
        return results

    def save_results(self, results: List[ExtractionResult], output_path: str = "protected_objects.jsonl"):
        """保存提取结果到 JSONL 文件（每行一个保护对象）"""
        total_objects = 0
        
        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                # 逐个保护对象输出为一行
                for obj in result.objects:
                    data = {
                        "name": obj.name,
                        "object_type": obj.object_type,
                        "city_name": obj.city_name,
                        "protection_period": obj.protection_period,
                        "block_id": result.block_id
                    }
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
                    total_objects += 1
        
        print(f"\n[✓] 保护对象提取结果已保存至: {output_path}")
        print(f"[总计] 共提取 {total_objects} 个保护对象")
        
        # 输出统计
        type_counts = {}
        for result in results:
            for obj in result.objects:
                obj_type = obj.object_type
                type_counts[obj_type] = type_counts.get(obj_type, 0) + 1
        
        print("\n[统计] 各类型保护对象数量:")
        for obj_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  - {obj_type}: {count} 个")
        
        return output_path


def test_agent_3():
    """测试 Agent 3（逐行提取）"""
    from agent_2_DataIndexer import load_test_data
    
    # 加载已索引的块数据
    indexed_file = "indexed_results copy.jsonl"
    blocks = load_test_data(indexed_file)
    print(f"[*] 已加载 {len(blocks)} 个文本块")
    
    # 运行提取（逐行模式）
    agent = EntityExtractorAgent()
    print(f"[*] 提取模式: 逐行")
    
    # 提取保护对象
    results = agent.extract_from_blocks(blocks)
    
    # 保存结果
    output_file = agent.save_results(results)
    return output_file


# --- 运行示例 ---
if __name__ == "__main__":
    output = test_agent_3()
    print(f"\n[结果] 输出文件: {output}")