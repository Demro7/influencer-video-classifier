"""
safe_logger.py — Centralised logging sanitiser for redacting tokens and secrets.

This module implements a safe logger wrapper to ensure credentials, tokens,
and signatures are automatically redacted from all outputs.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import List

REDACT_KEYS = [
    'token', 'cookie', 'auth', 'pcloud', 'signature',
    'authorization', 'bearer', 'access_key', 'secret',
    'cdn', 'signed', 'x-amz', 'x-goog'
]

REDACT_PATTERNS = [
    r'Bearer\s+[\w\-\.]+',
    r'token=[^&\s"]+',
    r'signature=[^&\s"]+',
    r'pcloud\.com/[^\s"]+',
    r'[a-zA-Z0-9_\-]{32,}(?=\s|$|")',  # long tokens
]

# Precompile regular expressions for efficiency
COMPILED_PATTERNS = [
    (re.compile(r'Bearer\s+[\w\-\.]+', re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r'token=[^&\s"]+', re.IGNORECASE), "token=[REDACTED]"),
    (re.compile(r'signature=[^&\s"]+', re.IGNORECASE), "signature=[REDACTED]"),
    (re.compile(r'pcloud\.com/[^\s"]+', re.IGNORECASE), "pcloud.com/[REDACTED]"),
    (re.compile(r'[a-zA-Z0-9_\-]{32,}(?=\s|$|")', re.IGNORECASE), "[REDACTED]"),
]

# Precompile key-value redactors
KEY_VALUE_PATTERNS = []
for key in REDACT_KEYS:
    # Matches key (case-insensitive) as word or suffix (e.g. api_token, access-token)
    # followed by : or = and then the secret value.
    # Excludes format specifiers starting with % or containing { } and avoids redacting "Bearer" scheme prefix.
    pattern = re.compile(
        r'([\x27\x22]?(?:\b|_|-)' + re.escape(key) + r'\b[\x27\x22]?\s*[:=]\s*[\x27\x22]?)(?!bearer\b)([^\x27\x22\s,;&%{}]+)([\x27\x22]?)',
        re.IGNORECASE
    )
    KEY_VALUE_PATTERNS.append(pattern)


def sanitize(text: str) -> str:
    """Apply redaction patterns and return the sanitized string."""
    if not isinstance(text, str):
        text = str(text)

    # 1. Apply compiled general patterns
    for pattern, replacement in COMPILED_PATTERNS:
        text = pattern.sub(replacement, text)

    # 2. Apply key-value pair redactions
    for pattern in KEY_VALUE_PATTERNS:
        text = pattern.sub(r'\1[REDACTED]\3', text)

    return text


class SanitizingHandler(logging.StreamHandler):
    """Built-in logging Handler that automatically redacts sensitive data from log records."""

    def __init__(self, stream=None):
        super().__init__(stream or sys.stdout)

    def emit(self, record: logging.LogRecord):
        try:
            # Sanitize the message and arguments in-place
            if isinstance(record.msg, str):
                record.msg = sanitize(record.msg)
            elif record.msg:
                record.msg = sanitize(str(record.msg))

            if record.args:
                record.args = tuple(
                    sanitize(str(arg)) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            super().emit(record)
        except Exception:
            self.handleError(record)


def get_safe_logger(name: str) -> logging.Logger:
    """Return a logging.Logger with the SanitizingHandler built-in and propagation disabled."""
    logger = logging.getLogger(name)
    
    # Avoid adding duplicate SanitizingHandlers
    has_sanitizer = False
    for h in logger.handlers:
        if isinstance(h, SanitizingHandler):
            has_sanitizer = True
            break

    if not has_sanitizer:
        handler = SanitizingHandler(sys.stdout)
        # Use formatting standard to the application
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger
