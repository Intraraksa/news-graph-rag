"""Step 3: the LLM used for graph extraction (AWS Bedrock)."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from botocore.config import Config
from langchain_aws import ChatBedrockConverse
from langchain_core.rate_limiters import InMemoryRateLimiter

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "us.amazon.nova-micro-v1:0"
DEFAULT_REGION = "us-east-1"
DEFAULT_RPM = 60.0
MAX_TOKENS = 2048
# botocore adaptive retries back off on ThrottlingException. botocore counts
# max_attempts as retries, so this is 6 retries / 7 calls in total.
MAX_ATTEMPTS = 6
READ_TIMEOUT_SECONDS = 120
CONNECT_TIMEOUT_SECONDS = 10


@lru_cache(maxsize=1)
def get_extraction_llm() -> ChatBedrockConverse:
    """Build a deterministic, rate-limited Bedrock model for extraction, once.

    Config from the environment:
      - GRAPHRAG_MODEL_ID: extraction model, falls back to BEDROCK_MODEL_ID,
        then DEFAULT_MODEL_ID. Set it to Nova 2 Lite
        (us.amazon.nova-2-lite-v1:0) to use a stronger model for ingestion only.
      - GRAPHRAG_RPM: max requests per minute, defaults to DEFAULT_RPM
      - AWS_DEFAULT_REGION and AWS credentials (read by boto3)

    Separate from the chat model in nodes.py: temperature 0 and no phone prompt.
    Raises ValueError if GRAPHRAG_RPM is not a positive number.
    """
    model_id = (
        os.environ.get("GRAPHRAG_MODEL_ID")
        or os.environ.get("BEDROCK_MODEL_ID")
        or DEFAULT_MODEL_ID
    )
    rpm = float(os.environ.get("GRAPHRAG_RPM") or DEFAULT_RPM)
    if rpm <= 0:
        raise ValueError(f"GRAPHRAG_RPM must be positive, got {rpm}")

    logger.info("Extraction LLM: %s (max %.1f requests/min)", model_id, rpm)
    return ChatBedrockConverse(
        model=model_id,
        region_name=os.environ.get("AWS_DEFAULT_REGION", DEFAULT_REGION),
        temperature=0,
        max_tokens=MAX_TOKENS,
        config=Config(
            retries={"max_attempts": MAX_ATTEMPTS, "mode": "adaptive"},
            read_timeout=READ_TIMEOUT_SECONDS,
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
        ),
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=rpm / 60,
            check_every_n_seconds=0.5,
            max_bucket_size=1,
        ),
    )
