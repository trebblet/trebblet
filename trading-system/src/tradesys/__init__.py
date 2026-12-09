"""tradesys: a hands-free, multi-symbol, multi-strategy trading system.

Layering (imports only ever point downwards):

    cli / engine / backtest
        ops (alerts, watchdog, kill switch, control API)
        reconcile
        execution (OMS, broker adapters)        risk (gatekeeper)
        portfolio (ledger)                      strategies
        data (guard, aggregation, sessions)     regime, indicators
        persistence (journal, store)            config
        core (types, ids, clock, instruments)

Strategies only ever produce :class:`~tradesys.core.types.TradeIntent` objects.
Nothing reaches a broker without an approving
:class:`~tradesys.core.types.RiskDecision` from the risk engine.
"""

__version__ = "0.1.0"
