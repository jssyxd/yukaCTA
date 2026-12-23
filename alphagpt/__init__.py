"""AlphaGPT factor mining for the yukaCTA crypto project.

Modules
-------
``dsl``        AlphaGPT expression DSL: text <-> token bridge + evaluators
``fitness``    the adapter that scores an expression with our own harness
``llm_shim``   OpenAI-compatible shim over the local ``pi`` CLI
``proposer``   LLM / random proposers and the prompt builder
``mine_loop``  the mining loop driver (writes ``alphagpt/runs/<ts>/``)
"""

__all__ = ["dsl", "fitness", "llm_shim", "proposer", "mine_loop"]
