"""FAQ 专用切块测试。"""

import json
from pathlib import Path

from knowledge.rag.application.indexing.faq_chunker import (
    FaqChunker,
    extract_trailing_section,
    format_faq_block,
    is_section_title,
    normalize_faq_text,
    split_faq_items,
)


OCR_SAMPLE = (
    "影响VSLAM成本更低可识别更多物体细节"
    "3什么是dToF导航技术 -直接飞行时间测距directTime-of-Flight比传统LDS测距更精准探测距离可达10米"
    "4为什么有些机器人会\"迷路\" -环境光线变化反光表面干扰或传感器故障导致定位丢失"
    "5如何提高扫地机器人的建图精度 -选择配备激光雷达AI算法的机型保持环境光线稳定定期清洁传感器"
)

Q5_WITH_SECTION = (
    "一基础与技术类 导航与路径规划 "
    "5如何提高扫地机器人的建图精度 -选择配备激光雷达AI算法的机型保持环境光线稳定定期清洁传感器"
    "清洁系统"
    "6扫地机器人的吸力单位Pa是什么意思 -帕斯卡Pascal表示真空吸力大小"
)


def test_normalize_inserts_newlines_before_question_numbers():
    text = normalize_faq_text(OCR_SAMPLE)
    assert "\n3" in text
    assert "\n4" in text
    assert "\n5" in text


def test_is_section_title():
    assert is_section_title("清洁系统")
    assert is_section_title("一基础与技术类")
    assert is_section_title("导航与路径规划")
    assert not is_section_title("5. 如何提高建图精度？")


def test_extract_trailing_section():
    clean, title = extract_trailing_section(
        "选择配备激光雷达AI算法的机型保持环境光线稳定定期清洁传感器\n清洁系统"
    )
    assert title == "清洁系统"
    assert "清洁系统" not in clean
    assert "定期清洁传感器" in clean


def test_split_faq_items_one_per_question():
    items = split_faq_items(OCR_SAMPLE)
    assert len(items) >= 3
    assert items[0].content.startswith("3.")
    assert items[1].faq_number == "4"
    assert items[2].faq_number == "5"


def test_format_faq_block_strips_trailing_section():
    item = format_faq_block(
        "5如何提高扫地机器人的建图精度 -选择配备激光雷达AI算法的机型保持环境光线稳定定期清洁传感器清洁系统"
    )
    assert "清洁系统" not in item.content
    assert "建图精度" in item.content


def test_faq_chunker_section_metadata():
    chunker = FaqChunker(chunk_size=800)
    chunks = chunker.chunk(Q5_WITH_SECTION, "doc_test")
    q5 = next(c for c in chunks if c.metadata.get("faq_number") == "5")
    assert "清洁系统" not in q5.content
    assert q5.metadata.get("faq_category") == "一基础与技术类"
    assert q5.metadata.get("faq_section") == "导航与路径规划"

    q6 = next(c for c in chunks if c.metadata.get("faq_number") == "6")
    assert q6.metadata.get("faq_section") == "清洁系统"


def test_faq_chunker_single_question_per_chunk():
    chunker = FaqChunker(chunk_size=800)
    chunks = chunker.chunk(OCR_SAMPLE, "doc_test")
    for chunk in chunks:
        assert chunk.content.lstrip()[0].isdigit()


def test_sanitize_faq_content_removes_dash_question_mark():
    from knowledge.rag.application.indexing.faq_chunker import format_faq_block, sanitize_faq_content

    item = format_faq_block("4 APP无法连接机器人怎么办 -确认手机和机器人连接同一WiFi")
    assert "-？" not in item.content
    assert sanitize_faq_content("1. 问题\n-？\n答案") == "1. 问题\n答案"


OCR_MARKDOWN_SAMPLE = (
    "=== 第 1 页 === #扫地机器人100问 ##一、基础与技术类 "
    "1.**扫地机器人是如何实现自主导航的?** -通过激光雷达(LDS)实现定位。"
    "2.**LDS激光导航和VSLAM视觉导航哪个更好?** -LDS精度更高。"
    "12.**最大越障高度是多少?** -多数机型1.5-2cm。"
)


def test_split_ocr_markdown_faq_items():
    items = split_faq_items(OCR_MARKDOWN_SAMPLE)
    assert len(items) >= 3
    nums = {i.faq_number for i in items}
    assert "1" in nums and "2" in nums and "12" in nums
    q2 = next(i for i in items if i.faq_number == "2")
    assert "LDS" in q2.content
    assert "1.5-2cm" in next(i for i in items if i.faq_number == "12").content


OCR_MARKDOWN_SPACED = (
    "10. **为什么有些机型采用双主刷设计？**\n"
    "-双向旋转，清洁更彻底。\n"
    "11. **扫地机器人能清扫哪些类型的地面？**\n"
    "-瓷砖、木地板。\n"
    "12. **最大越障高度是多少？**\n"
    "-多数机型1.5-2cm，边刷每6-12 个月检查磨损情况，保修约3 年。\n"
    "31. **边刷需要更换吗？**\n"
    "-变形严重时需要更换。\n"
    "32. **如何清理传感器？**\n"
    "-用干燥软布擦拭。\n"
)


def test_split_ocr_markdown_with_space_after_dot():
    """IR/OCR 常见「N. **题干**」：点号后有空格，且答案含「12 个月」不误切。"""
    items = split_faq_items(OCR_MARKDOWN_SPACED, allow_plain_fallback=False)
    nums = [i.faq_number for i in items]
    assert nums == ["10", "11", "12", "31", "32"]
    q12 = next(i for i in items if i.faq_number == "12")
    assert "1.5-2cm" in q12.content
    assert "12 个月" in q12.content
    assert "如何清理传感器" not in q12.content
    assert all(len(i.content) < 400 for i in items)


def test_force_faq_rejects_quantity_false_splits():
    """禁用 plain 回退时，不得把「12 个月」「3 年」当题号。"""
    messy = (
        "边刷每6-12 个月检查磨损情况，变形严重时需要更换。\n"
        "保修通常为3 年。\n"
        "探测距离可达10 米。\n"
    )
    assert split_faq_items(messy, allow_plain_fallback=False) == []


def test_split_faq_items_from_document_ir_regions():
    from knowledge.rag.application.indexing.faq_chunker import (
        split_faq_items_from_document_ir,
    )

    ir = {
        "pages": [
            {
                "page_index": 0,
                "regions": [
                    {
                        "label": "paragraph_title",
                        "content": {
                            "type": "text",
                            "text": "4. **为什么有些机器人会迷路？**",
                        },
                    },
                    {
                        "label": "text",
                        "content": {
                            "type": "text",
                            "text": "-环境光线变化、反光。",
                        },
                    },
                    {
                        "label": "paragraph_title",
                        "content": {
                            "type": "text",
                            "text": "5. **如何提高建图精度？**",
                        },
                    },
                    {
                        "label": "text",
                        "content": {
                            "type": "text",
                            "text": "-保持光线稳定。",
                        },
                    },
                ],
            }
        ]
    }
    items = split_faq_items_from_document_ir(ir)
    assert [i.faq_number for i in items] == ["4", "5"]
    assert "环境光线" in items[0].content


def test_split_robot_100wen_document_when_artifact_present():
    artifact = Path("var/data/rag_offline/pipeline_trace/doc_6d726f4604d9e7eb/chunking_run_start.json")
    if not artifact.exists():
        return
    content = json.loads(artifact.read_text())["payload"]["content"]
    items = split_faq_items(content)
    assert len(items) >= 70
    assert all(i.faq_number for i in items)


def test_faq_split_survives_special_char_cleaning():
    """清洗后仍应能一题一切（回归：special_char 白名单曾损坏导致 0 题）。"""
    from knowledge.rag.components.cleaner.base import SpecialCharCleaner

    text = (
        "### 基础使用类\n"
        "1. **首次使用扫地机器人需要做什么？**\n"
        "- 拆除机身包装，建图后设置区域。\n"
        "2. **开机后机器人不移动怎么办？**\n"
        "- 检查轮子与防撞条后重启。\n"
        "3. **机器人找不到充电座怎么处理？**\n"
        "- 清理充电座周围障碍物。\n"
    )
    cleaned = SpecialCharCleaner(
        preserve_chinese=True, preserve_punctuation=True
    ).clean(text)
    items = split_faq_items(cleaned, allow_plain_fallback=False)
    assert len(items) == 3
    assert items[0].faq_number == "1"
    assert "建图" in items[0].content
