from __future__ import annotations

"""
IB API execution module - placeholder for future implementation.

This module will handle:
- Connection to Interactive Brokers TWS/Gateway
- Order submission for ES futures and SPY
- Position monitoring and reconciliation
- Order status tracking

Requires: ib_insync or ibapi package
"""


class IBExecutor:
    """
    Placeholder for Interactive Brokers execution.
    Will be implemented when transitioning from backtest to live trading.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7497, client_id: int = 1):
        self._host = host
        self._port = port
        self._client_id = client_id
        self._connected = False

    def connect(self) -> None:
        raise NotImplementedError(
            "IB execution not yet implemented. "
            "Install ib_insync and implement connection logic."
        )

    def place_basis_trade(
        self,
        direction: int,
        n_contracts: int,
        n_spy_shares: int,
        es_contract_code: str,
    ) -> dict:
        raise NotImplementedError("IB execution not yet implemented.")

    def close_basis_trade(self) -> dict:
        raise NotImplementedError("IB execution not yet implemented.")

    def get_positions(self) -> list[dict]:
        raise NotImplementedError("IB execution not yet implemented.")

    def disconnect(self) -> None:
        raise NotImplementedError("IB execution not yet implemented.")
