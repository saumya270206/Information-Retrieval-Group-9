
"""Claim-only verifier training entry point.

Uses the shared verifier implementation with k=0 evidence passages.
"""

import sys
from train_verifier import main

if __name__ == "__main__":
    # Force claim-only mode.
    sys.argv.extend(["--k", "0"])
    main()
