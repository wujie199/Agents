"""七步分块流水线测试。"""

from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig, parse_chunk_pipeline_config
from knowledge.rag.application.chunking.pipeline import SevenStepChunkPipeline
from knowledge.rag.application.chunking.chunker import SevenStepChunker
from contracts.ports.chunker import ChunkStrategy
from knowledge.rag.application.indexing.chunker import create_chunker, parse_chunk_strategy


SAMPLE_MD = """# 安装指南

## 依赖检查

Python 3.11 是指本系统推荐的运行环境。请先安装依赖包。

另外还需要配置数据库连接。例如：使用 SQLite 作为默认存储。

## 启动步骤

运行 `python app.py` 启动服务。该系统会自动加载配置。

| 参数 | 说明 |
|------|------|
| port | 端口号 |
| host | 绑定地址 |
"""


SAMPLE_FAQ = """1、什么是扫地机器人？
扫地机器人是一种自动清洁设备。

2、如何保养滤网？
定期用清水冲洗滤网并晾干。
"""


class TestChunkPipelineConfig:
    def test_parse_from_dict(self):
        cfg = parse_chunk_pipeline_config({"domain": "legal", "target_ideal": 200})
        assert cfg.domain == "legal"
        assert cfg.target_min == 100

    def test_with_domain_faq(self):
        cfg = ChunkPipelineConfig(domain="faq").with_domain("faq")
        assert cfg.target_max == 0


class TestSevenStepPipeline:
    def test_markdown_produces_retrieval_chunks(self):
        cfg = ChunkPipelineConfig(domain="general", enable_parent_child=True)
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(SAMPLE_MD, "doc_test", {"format": "md"})
        assert result.stats["units"] >= 3
        assert len(result.retrieval_chunks) >= 1
        assert all(ch.content.strip() for ch in result.retrieval_chunks)

    def test_table_unit_preserved(self):
        cfg = ChunkPipelineConfig(domain="general")
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(SAMPLE_MD, "doc_table", {"format": "md"})
        table_chunks = [c for c in result.retrieval_chunks if c.unit_type == "table"]
        assert table_chunks or any("port" in c.content for c in result.retrieval_chunks)

    def test_faq_whole_pair(self):
        cfg = ChunkPipelineConfig(domain="faq", preserve_faq_pairs=True)
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(SAMPLE_FAQ, "doc_faq", {"chunk_domain": "faq"})
        assert len(result.retrieval_chunks) >= 2

    def test_construction_pdf_not_forced_faq_under_general(self):
        """施工说明类正文不应因「1. 概述」被当成 FAQ。"""
        from knowledge.rag.application.chunking.step1_structure import is_faq_document

        text = (
            "道路施工图设计说明\n"
            "1.概述\n"
            "1.1.项目区位关系\n"
            "秀山土家族苗族自治县位于重庆市东南部。\n"
            "2.地质构造\n"
            "2.1 勘察概况\n"
            "3.设计标准\n"
        )
        assert not is_faq_document(
            text, {"source_path": "/tmp/道路施工图设计说明.pdf"}
        )
        cfg = ChunkPipelineConfig(domain="general", preserve_faq_pairs=True)
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(
            text,
            "doc_road",
            {"source_path": "/tmp/道路施工图设计说明.pdf", "format": "pdf"},
        )
        assert result.stats.get("domain") == "general"
        assert not any(c.unit_type == "qa" for c in result.retrieval_chunks)

    def test_filename_100wen_forces_faq_and_skips_ir(self):
        """文件名含 100问：强制 faq 域，即使用有 document_ir 也不走 IR 兜底。"""
        ir = {
            "source_name": "扫地机器人100问.pdf",
            "pages": [
                {
                    "page_index": 0,
                    "regions": [
                        {
                            "label": "text",
                            "content": {
                                "type": "text",
                                "text": "1. **什么是扫地机器人？**",
                            },
                        },
                        {
                            "label": "text",
                            "content": {
                                "type": "text",
                                "text": "-自动清洁设备。边刷每6-12 个月检查。",
                            },
                        },
                        {
                            "label": "paragraph_title",
                            "content": {
                                "type": "text",
                                "text": "2. **如何保养滤网？**",
                            },
                        },
                        {
                            "label": "text",
                            "content": {
                                "type": "text",
                                "text": "-定期冲洗。",
                            },
                        },
                    ],
                }
            ],
            "blocks": [
                {
                    "label": "text",
                    "heading_path": "日常维护",
                    "content": {
                        "type": "text",
                        "text": (
                            "1. **什么是扫地机器人？**\n-自动清洁设备。\n\n"
                            "2. **如何保养滤网？**\n-定期冲洗。"
                        ),
                    },
                }
            ],
        }
        cfg = ChunkPipelineConfig(domain="general", preserve_faq_pairs=True)
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(
            "fallback unused",
            "doc_100wen",
            {
                "source_path": "/tmp/data/扫地机器人100问.pdf",
                "document_ir": ir,
                "ingest_backend": "ocr_processor",
            },
        )
        assert result.stats.get("domain") == "faq"
        assert len(result.retrieval_chunks) >= 2
        # 一题一对：不应把两题并进同一 retrieval 超长块
        assert all(c.unit_type == "qa" for c in result.retrieval_chunks)

    def test_all_seven_steps_run(self):
        cfg = ChunkPipelineConfig(domain="general")
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(SAMPLE_MD, "doc_stats", {"format": "md"})
        stats = result.stats
        assert "units" in stats
        assert "confirmed_cuts" in stats
        assert "base_chunks" in stats
        assert "retrieval_chunks" in stats
        assert "repair_tasks" in stats


class TestSevenStepChunker:
    def test_create_chunker_strategy(self):
        assert parse_chunk_strategy("seven_step") == ChunkStrategy.SEVEN_STEP
        chunker = create_chunker(
            ChunkStrategy.SEVEN_STEP,
            pipeline_cfg=ChunkPipelineConfig(domain="general"),
        )
        assert isinstance(chunker, SevenStepChunker)

    def test_chunker_returns_chunks(self):
        chunker = SevenStepChunker(pipeline_cfg=ChunkPipelineConfig(domain="general"))
        chunks = chunker.chunk(SAMPLE_MD, "doc1", {"format": "md", "strategy": "seven_step"})
        assert len(chunks) >= 1
        assert chunks[0].metadata.get("strategy") == "seven_step"
        assert "heading_path" in chunks[0].metadata


class TestDocumentIrBlocksStep1:
    def test_prefer_blocks_and_merge_incomplete(self):
        from knowledge.rag.application.chunking.ir_to_structure import units_from_document_ir

        ir = {
            "source_name": "demo.pdf",
            "blocks": [
                {
                    "label": "paragraph_title",
                    "is_heading": True,
                    "heading_path": "第一章",
                    "content": {"type": "text", "text": "第一章 总则"},
                    "page_index": 0,
                    "block_id": "b0",
                },
                {
                    "label": "text",
                    "heading_path": "第一章",
                    "content": {"type": "text", "text": "本合同适用于甲乙双方"},
                    "page_index": 0,
                    "block_id": "b1",
                },
                {
                    "label": "text",
                    "heading_path": "第一章",
                    "content": {"type": "text", "text": "的权利与义务。"},
                    "page_index": 0,
                    "block_id": "b2",
                },
                {
                    "label": "table",
                    "heading_path": "第一章",
                    "content": {
                        "type": "table",
                        "html": "<table><tr><td>A</td></tr><tr><td>B</td></tr></table>",
                    },
                    "page_index": 1,
                    "block_id": "b3",
                },
            ],
        }
        units = units_from_document_ir(ir, prefer_html_tables=True)
        assert units
        assert any(u.unit_type == "table" for u in units)
        # 标题+首段合并，或未完句合并后应少于 4 个原始块
        assert len(units) <= 3
        joined = "\n".join(u.content for u in units)
        assert "总则" in joined or "合同" in joined

    def test_pipeline_with_document_ir_blocks(self):
        ir = {
            "source_name": "tech.pdf",
            "blocks": [
                {
                    "label": "doc_title",
                    "is_heading": True,
                    "heading_path": "安装",
                    "content": {"type": "text", "text": "安装指南"},
                    "page_index": 0,
                },
                {
                    "label": "text",
                    "heading_path": "安装",
                    "content": {
                        "type": "text",
                        "text": "Python 3.11 是指推荐运行环境。请先安装依赖后启动服务。",
                    },
                    "page_index": 0,
                },
            ],
        }
        cfg = ChunkPipelineConfig(domain="general", enable_parent_child=True)
        pipeline = SevenStepChunkPipeline(cfg)
        result = pipeline.run(
            "fallback",
            "doc_ir",
            {"document_ir": ir, "ingest_backend": "ocr_processor"},
        )
        assert result.stats["units"] >= 1
        assert len(result.retrieval_chunks) >= 1

    def test_large_html_table_splits_by_row_and_char_budget(self):
        from knowledge.rag.application.chunking.ir_to_structure import units_from_document_ir

        rows = "".join(
            f"<tr><td>指标{i}</td><td>{'混凝土强度等级要求描述' * 8}</td></tr>"
            for i in range(40)
        )
        html = (
            "<table><thead><tr><td>序号</td><td>内容</td></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
        ir = {
            "source_name": "road.pdf",
            "blocks": [
                {
                    "label": "table",
                    "heading_path": "6.主要工程数量表",
                    "content": {"type": "table", "html": html},
                    "page_index": 0,
                }
            ],
        }
        units = units_from_document_ir(
            ir,
            max_table_rows=8,
            max_table_chars=800,
            prefer_html_tables=False,
        )
        assert len(units) >= 3
        assert all(u.unit_type in ("table", "table_part") for u in units)
        assert max(len(u.content) for u in units) <= 1600
        # Markdown + 每块重复表头；正文不含 HTML 标签
        for u in units:
            assert "<table" not in u.content.lower()
            assert "序号" in u.content
            assert u.metadata.get("table_html")  # 原 HTML 留 metadata
