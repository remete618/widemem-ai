"""LangChain adapters.

Requires the extra: `pip install "widemem-ai[langchain]"`.
"""

from widemem.integrations.langchain.chat_history import WidememMessageHistory
from widemem.integrations.langchain.retriever import WidememRetriever

__all__ = ["WidememMessageHistory", "WidememRetriever"]
