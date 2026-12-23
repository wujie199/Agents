from typing import List, Optional
import chromadb
from chromadb.config import Settings
from contracts.ports.storage.vector import VectorPort, VectorRecord, SearchResult
from knowledge.rag.application.retrieval.tag_filter import chroma_safe_metadata


def _normalize_where(filter: Optional[dict]) -> Optional[dict]:
    if not filter:
        return filter
    if len(filter) <= 1:
        return filter
    return {"$and": [{key: value} for key, value in filter.items()]}


class ChromaVectorAdapter:
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None
    ):
        self._persist_directory = persist_directory
        self._host = host
        self._port = port
        self._collections: dict = {}
        self._client = self._make_client()

    def _make_client(self):
        if self._host and self._port:
            return chromadb.HttpClient(host=self._host, port=self._port)
        if self._persist_directory:
            return chromadb.PersistentClient(path=self._persist_directory)
        return chromadb.Client()

    def reopen(self, persist_directory: Optional[str] = None) -> None:
        """重建 PersistentClient 并清空 collection 缓存。

        用于其它进程/客户端写入磁盘后，让本适配器重新从磁盘可见最新向量。
        """
        if persist_directory:
            self._persist_directory = persist_directory
        self._collections.clear()
        self._client = self._make_client()
    
    def _get_collection(self, name: str):
        if name not in self._collections:
            self._collections[name] = self._client.get_or_create_collection(name)
        return self._collections[name]
    
    def upsert(
        self,
        collection: str,
        records: List[VectorRecord]
    ) -> int:
        col = self._get_collection(collection)
        
        ids = [r.id for r in records]
        embeddings = [r.vector for r in records]
        metadatas = [chroma_safe_metadata(r.metadata) for r in records]
        documents = [r.content for r in records]
        
        col.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )
        
        return len(records)
    
    def similarity_search(
        self,
        collection: str,
        query_vector: List[float],
        top_k: int = 10,
        filter: Optional[dict] = None
    ) -> List[SearchResult]:
        col = self._get_collection(collection)
        
        results = col.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=_normalize_where(filter),
        )
        
        search_results = []
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        for i, id in enumerate(ids):
            score = 1 - distances[i] if distances else 0.0
            search_results.append(SearchResult(
                id=id,
                score=score,
                content=documents[i] if documents else None,
                metadata=metadatas[i] if metadatas else None
            ))
        
        return search_results
    
    def delete_by_doc_id(
        self,
        collection: str,
        doc_id: str,
        tenant_id: Optional[str] = None,
    ) -> int:
        col = self._get_collection(collection)

        where = {"doc_id": doc_id}
        if tenant_id:
            where = {"doc_id": doc_id, "tenant_id": tenant_id}
        results = col.get(where=_normalize_where(where))

        if results and results.get("ids"):
            col.delete(ids=results["ids"])
            return len(results["ids"])

        return 0

    def delete_by_filter(self, collection: str, filter: dict) -> int:
        col = self._get_collection(collection)
        results = col.get(where=_normalize_where(filter))
        if results and results.get("ids"):
            col.delete(ids=results["ids"])
            return len(results["ids"])
        return 0
    
    def delete_by_ids(
        self,
        collection: str,
        ids: List[str]
    ) -> int:
        col = self._get_collection(collection)
        col.delete(ids=ids)
        return len(ids)

    def list_ids_by_filter(self, collection: str, filter: dict) -> List[str]:
        col = self._get_collection(collection)
        results = col.get(where=_normalize_where(filter))
        return list(results.get("ids") or [])
    
    def get_index_version(self, collection: str) -> str:
        col = self._get_collection(collection)
        metadata = col.metadata or {}
        return metadata.get("index_version", "v1")
    
    def set_index_version(self, collection: str, version: str) -> None:
        col = self._get_collection(collection)
        col.modify(metadata={"index_version": version})
    
    def get_by_ids(
        self,
        collection: str,
        ids: List[str]
    ) -> List[SearchResult]:
        col = self._get_collection(collection)
        
        results = col.get(ids=ids)
        
        search_results = []
        ids_list = results.get("ids", [])
        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])
        
        for i, id in enumerate(ids_list):
            search_results.append(SearchResult(
                id=id,
                score=1.0,
                content=documents[i] if documents else None,
                metadata=metadatas[i] if metadatas else None
            ))
        
        return search_results
    
    def count(self, collection: str) -> int:
        col = self._get_collection(collection)
        return col.count()

    def count_by_filter(self, collection: str, filter: dict) -> int:
        col = self._get_collection(collection)
        results = col.get(where=_normalize_where(filter))
        return len(results.get("ids") or [])

    def delete_collection(self, collection: str) -> None:
        """删除集合并清缓存（embedding 维度变更时需重建）。"""
        try:
            self._client.delete_collection(collection)
        except Exception:
            pass
        self._collections.pop(collection, None)

    def health(self) -> dict:
        try:
            self._client.heartbeat()
            return {"status": "healthy", "type": "chroma"}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    def warmup(
        self,
        collection: str,
        query_vector: List[float],
        *,
        top_k: int = 1,
    ) -> int:
        """触发 HNSW 段加载；返回命中条数。"""
        return len(
            self.similarity_search(collection, query_vector, top_k=top_k, filter=None)
        )
