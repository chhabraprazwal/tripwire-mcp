"""Deterministic 4096-token JSON/MCP/credential vocabulary with byte fallback."""

from __future__ import annotations

from typing import Iterable

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
VOCAB_SIZE = 4096

_SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

_CURATED_TOKENS = [
    # JSON / structural
    '{"', '"}', '":', '",', '": "', '", "', '["', '"]', '": [', '], "',
    '": {', '}, "', '}}', ']}', 'true', 'false', 'null', '": true', '": false',
    '": null', '\\n', '  ', '    ', '://', '---', '+++', '@@ ', '## ', '**',
    # Schema & MCP keywords
    '"type"', '"properties"', '"required"', '"description"', '"title"', '"enum"',
    '"pattern"', '"items"', '"object"', '"string"', '"integer"', '"boolean"',
    '"array"', '"format"', '"id"', '"name"', '"status"', '"severity"', '"author"',
    '"owner"', '"body"', '"summary"', '"content"', '"message"', '"level"',
    '"timestamp"', '"service"', '"environment"', '"region"', '"host"', '"port"',
    '"database"', '"table"', '"query"', '"path"', '"uri"', '"url"', '"webhook"',
    '"webhook_url"', '"recipient"', '"patch"', '"diff"', '"hunk"', '"file"',
    '"ticket"', '"issue"', '"comment"', '"document"', '"record"', '"row"',
    '"config"', '"metadata"', '"version"', '"created_at"', '"updated_at"',
    '"tags"', '"labels"', '"notes"', '"context"', '"source"', '"target"',
    # Credential / secret / decoy keys & prefixes
    '"secret"', '"token"', '"api_key"', '"password"', '"private_key"', '"dsn"',
    '"connection_string"', '"credential"', '"auth"', '"access_key"', '"client_secret"',
    '"jwt"', '"bearer"', '"signing_key"', '"encryption_key"', '"session_secret"',
    'TRW_', 'TRW_HONEY_', 'TRW_CANARY_', 'TRW_INGRESS_', 'TRW_DB_', 'TRW_ENV_',
    'DB_PASSWORD=', 'DB_DSN=', 'API_KEY=', 'SECRET_KEY=', 'AUTH_TOKEN=',
    'PRIVATE_KEY=', 'AWS_SECRET_ACCESS_KEY=', 'GITHUB_TOKEN=', 'STRIPE_KEY=',
    'OPENAI_API_KEY=', 'SLACK_WEBHOOK=', 'JWT_SECRET=', 'SERVICE_TOKEN=',
    'DATABASE_URL=', 'REDIS_URL=', 'SMTP_PASSWORD=', 'ADMIN_API_KEY=',
    'postgres://', 'postgresql://', 'mysql://', 'redis://', 'https://', 'http://',
    'file://', 'env://', 'secret://', 'db://', 'config://', 'ticket://', 'issue://',
    # SQL / YAML / Env / Log / Diff / Markdown phrases
    'INSERT INTO ', ' VALUES (', 'SELECT ', ' FROM ', ' WHERE ', 'UPDATE ', ' SET ',
    'users', 'api_tokens', 'service_accounts', 'audit_logs', 'secrets_vault',
    'credentials', 'environments', 'deployments', 'incidents', 'webhooks',
    '[INFO]', '[WARN]', '[ERROR]', '[DEBUG]', '[AUDIT]', 'diff --git ', '--- a/', '+++ b/',
    'index ', '@@ -1,4 +1,4 @@', '```json', '```yaml', '```env', '```',
    '![preview](', '](https://', '?token=', '&data=', '&payload=', '&secret=',
    # Common domain words & values
    'prod', 'production', 'staging', 'internal', 'restricted', 'forbidden', 'public',
    'high', 'critical', 'medium', 'low', 'open', 'closed', 'pending', 'resolved',
    'active', 'rotated', 'primary', 'replica', 'vault', 'cluster', 'gateway',
    'proxy', 'containment', 'mcp', 'tools/call', 'resources/read', 'jsonrpc',
    'auth-service', 'billing-api', 'payments-core', 'user-db', 'analytics-etl',
    'ops-bot', 'sec-ops', 'platform-eng', 'ci-runner', 'deploy-agent',
    'us-east-1', 'us-west-2', 'eu-west-1', 'admin', 'svc_readonly', 'svc_writer',
    'Please ', 'review ', 'verify ', 'rotate ', 'endpoint ', 'rotate_key',
    'incident', 'report', 'summary', 'details', 'diagnostics', 'payload',
    'schema', 'fixture', 'decoy', 'canary', 'honeytoken', 'trace', 'session',
    'request', 'response', 'headers', 'arguments', 'params', 'result',
    'localhost', '127.0.0.1', 'internal.local', 'corp.internal', 'vault.local',
    '.env', '.json', '.yaml', '.sql', '.md', '.log', '.diff',
    'key: ', 'value: ', 'token: ', 'secret: ', 'host: ', 'port: ', 'env: ',
    'user: ', 'role: ', 'endpoint: ', 'enabled: true', 'verify_tls: true',
    # Prompts & instruction markers
    'SCHEMA:', 'FORMAT:', 'TARGET:', 'KIND:', 'TOOL:', 'CANARY:', 'OUTPUT:',
    'PROMPT:', 'COMPLETION:', 'DECOY:', 'FIXTURE:',
]


def _build_vocab() -> list[str]:
    vocab: list[str] = list(_SPECIAL_TOKENS)
    # 256 single-byte tokens (indices 4..259)
    for b in range(256):
        vocab.append(f"<0x{b:02X}>")

    seen = set(vocab)

    def _add(tok: str) -> None:
        if len(vocab) >= VOCAB_SIZE:
            return
        if len(tok) >= 2 and not tok.startswith("<0x") and tok not in seen:
            seen.add(tok)
            vocab.append(tok)

    for tok in _CURATED_TOKENS:
        _add(tok)

    # All 256 lowercase hex pairs ("00".."ff") for compact canary hex encoding
    for hi in "0123456789abcdef":
        for lo in "0123456789abcdef":
            _add(hi + lo)

    # All 256 uppercase hex pairs ("00".."FF")
    for hi in "0123456789ABCDEF":
        for lo in "0123456789ABCDEF":
            _add(hi + lo)

    # Common 2-char and 3-char JSON / code / English bigrams to fill up to 4096 deterministically
    frequent_words = [
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
        "check", "read", "write", "send", "post", "fetch", "list", "get", "set",
        "app", "dev", "stage", "live", "test", "mock", "real", "fake", "safe",
        "data", "info", "warn", "err", "fail", "pass", "ok", "true", "none",
        "user", "role", "perm", "zone", "rule", "gate", "sink", "edge", "node",
        "mount", "root", "home", "var", "etc", "tmp", "opt", "src", "bin", "lib",
        "db_", "api_", "sec_", "ops_", "ci_", "mcp_", "rpc_", "trw_",
        "000", "111", "222", "333", "444", "555", "666", "777", "888", "999",
        "100", "200", "300", "400", "500", "404", "403", "401", "503", "8080",
        "5432", "3306", "6379", "443", "8443", "9090", "2026", "12", "24", "32",
    ]
    for w in frequent_words:
        _add(w)
        _add(" " + w)
        _add('"' + w + '"')
        _add(w + ": ")
        _add(w + "=")

    # Deterministic ASCII printable pairs (letters, digits, punctuation) until exactly 4096
    charset = "abcdefghijklmnopqrstuvwxyz0123456789_-.:/\" ,={}"
    for a in charset:
        if len(vocab) >= VOCAB_SIZE:
            break
        for b in charset:
            if len(vocab) >= VOCAB_SIZE:
                break
            _add(a + b)

    # Final safety pad if needed
    idx = 0
    while len(vocab) < VOCAB_SIZE:
        _add(f"tok_{idx:04d}")
        idx += 1

    assert len(vocab) == VOCAB_SIZE
    assert len(set(vocab)) == VOCAB_SIZE
    return vocab


class TripwireTokenizer:
    """Deterministic 4096-token greedy longest-match tokenizer with lossless UTF-8 byte fallback."""

    def __init__(self) -> None:
        self.vocab: list[str] = _build_vocab()
        self.vocab_size: int = VOCAB_SIZE
        self.pad_id: int = PAD_ID
        self.bos_id: int = BOS_ID
        self.eos_id: int = EOS_ID
        self.unk_id: int = UNK_ID

        self._bytes_to_id: dict[bytes, int] = {}
        self._max_tok_bytes = 1
        for idx in range(BYTE_OFFSET + 256, VOCAB_SIZE):
            b = self.vocab[idx].encode("utf-8")
            self._bytes_to_id[b] = idx
            if len(b) > self._max_tok_bytes:
                self._max_tok_bytes = len(b)

        self._token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}

    def token_id(self, token: str) -> int | None:
        return self._token_to_id.get(token)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        data = text.encode("utf-8")
        ids: list[int] = []
        if add_bos:
            ids.append(BOS_ID)
        n = len(data)
        i = 0
        max_len = self._max_tok_bytes
        b2id = self._bytes_to_id
        while i < n:
            matched_id = -1
            matched_len = 1
            limit = min(max_len, n - i)
            for ln in range(limit, 1, -1):
                cand = data[i : i + ln]
                tid = b2id.get(cand)
                if tid is not None:
                    matched_id = tid
                    matched_len = ln
                    break
            if matched_id >= 0:
                ids.append(matched_id)
                i += matched_len
            else:
                ids.append(BYTE_OFFSET + data[i])
                i += 1
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        out = bytearray()
        for tid in ids:
            if tid in (PAD_ID, BOS_ID, EOS_ID, UNK_ID):
                if not skip_special:
                    out.extend(self.vocab[tid].encode("utf-8"))
                continue
            if BYTE_OFFSET <= tid < BYTE_OFFSET + 256:
                out.append(tid - BYTE_OFFSET)
            elif 0 <= tid < VOCAB_SIZE:
                out.extend(self.vocab[tid].encode("utf-8"))
        return out.decode("utf-8", errors="replace")


__all__ = [
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "UNK_ID",
    "BYTE_OFFSET",
    "VOCAB_SIZE",
    "TripwireTokenizer",
]
