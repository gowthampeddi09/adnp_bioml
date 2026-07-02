"""
ADNP BioML Platform — Common Package
=====================================
Shared utilities used across all modules: configuration, logging, constants, types.

WHY THIS EXISTS:
Every module in this platform needs access to configuration, logging, and biological
constants. Instead of each module defining its own, we centralize here. This prevents
inconsistencies (e.g., two modules using different amino acid orderings) and makes
the entire system configurable from one place.
"""
