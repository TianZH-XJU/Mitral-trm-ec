"""TRACER: token-level analysis and control for recursive sequence models.

Plug-and-play pieces of the TRACER framework. Nothing here depends on the
rest of this repository; the package only needs ``numpy`` (and ``torch`` for
``tracer.halting``).

Modules
-------
halting      Causal threshold halting with an executed-call audit
             (forward hooks count the rows each cell actually sees).
bootstrap    Group-cluster bootstrap intervals and a non-inferiority test.
transitions  Repair / harm / preserve / unresolved statistics between depths.
latent       Latent trajectory summaries (norm, update, direction, displacement).
stepscale    The five-parameter step-size policy for rescaling a refinement.
data         COGS loading, vocabulary building and exact match.
"""

__version__ = "1.0.0"

__all__ = ["halting", "bootstrap", "transitions", "latent", "stepscale", "data"]
