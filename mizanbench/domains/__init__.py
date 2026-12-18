"""Domain modules for MizanBench v1.1+ (UAE Corporate Tax/VAT, UAE Labor Law, Qatar Labor/Finance)."""

from mizanbench.domains._common import Episode, fmt_num, fmt_rational, seed_band
from mizanbench.domains.qatar_labor_finance import generate_qatar_labor_finance
from mizanbench.domains.uae_corporate_tax_vat import generate_uae_corporate_tax_vat
from mizanbench.domains.uae_labor_eosb import generate_uae_labor_eosb

__all__ = [
    "Episode",
    "fmt_num",
    "fmt_rational",
    "generate_qatar_labor_finance",
    "generate_uae_corporate_tax_vat",
    "generate_uae_labor_eosb",
    "seed_band",
]
