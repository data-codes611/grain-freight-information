import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from freight import RESULTS

from .evaluate import evaluate
from .models import train

if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    evaluate(train())
