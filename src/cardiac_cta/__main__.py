import multiprocessing
import sys

from cardiac_cta.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
