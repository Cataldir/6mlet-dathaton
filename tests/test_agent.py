"""Testes do agente ReAct e tools."""
import pytest

from src.agent.tools import _stock_lookup, _technical_analysis, get_stock_tools


class TestTools:
    """Testes das tools do agente."""

    def test_get_stock_tools_count(self) -> None:
        """Datathon exige ≥ 3 tools."""
        tools = get_stock_tools()
        assert len(tools) >= 3

    def test_tool_names_unique(self) -> None:
        tools = get_stock_tools()
        names = [t.name for t in tools]
        assert len(names) == len(set(names))

    def test_tools_have_descriptions(self) -> None:
        tools = get_stock_tools()
        for tool in tools:
            assert tool.description
            assert len(tool.description) > 10


class TestStockLookup:
    """Testes do tool stock_lookup (requer rede)."""

    @pytest.mark.skipif(True, reason="Requer acesso à rede")
    def test_valid_ticker(self) -> None:
        result = _stock_lookup("AAPL")
        assert "AAPL" in result
        assert "Preço atual" in result

    def test_invalid_ticker(self) -> None:
        result = _stock_lookup("XXXINVALIDXXX")
        assert "Sem dados" in result or "Erro" in result
