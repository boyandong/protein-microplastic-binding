"""Product-first dispatch; historical commands are loaded only on request."""
from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"recommend", "serve", "catalog", "validate-evidence", "--help", "-h"}:
        from .product.cli import main as product_main
        return product_main(args)
    from .cli import main as historical_main
    return historical_main(args)
