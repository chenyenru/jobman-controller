"""Low-overhead exact TPU reads with the controller's existing gcloud identity.

No credential files are created or updated. The active account's cached access
 token is reused in memory; GCE credentials refresh only from that same attached
 service account. This module never lists or mutates cloud resources.
"""
from __future__ import annotations

import configparser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from jobman.board_probe import _describe

API_TIMEOUT = 10
METADATA_TIMEOUT = 5
MAX_RESPONSE = 131072


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


RETRY_DELAYS = (2, 4)   # a single 10 s attempt is brittle during a preemption storm (2026-09-22)
_sleep = time.sleep


def _request_json(request, timeout, *, metadata=False):
    handlers = [_NoRedirect()]
    if metadata:
        handlers.append(ProxyHandler({}))
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return _request_json_once(handlers, request, timeout, metadata=metadata)
        except ValueError as exc:
            transient = 'timed out' in str(exc) or 'connection failed' in str(exc)
            if not transient or attempt == len(RETRY_DELAYS):
                raise
            _sleep(RETRY_DELAYS[attempt])


def _request_json_once(handlers, request, timeout, *, metadata=False):
    try:
        with build_opener(*handlers).open(request, timeout=timeout) as response:
            encoded = response.read(MAX_RESPONSE + 1)
        if len(encoded) > MAX_RESPONSE:
            raise ValueError('Cloud identity response exceeded its diagnostic bound')
        value = json.loads(encoded)
        if not isinstance(value, dict):
            raise ValueError('Cloud identity response was not an object')
        return value
    except HTTPError as exc:
        meaning = {401: 'authentication rejected', 403: 'permission denied',
                   404: 'exact resource not found'}.get(exc.code, 'request failed')
        raise ValueError(('Metadata authentication' if metadata else 'Cloud TPU identity lookup')
                         + f' HTTP {exc.code}: {meaning}') from None
    except (TimeoutError, URLError) as exc:
        timed_out = isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError)
        raise ValueError(('Metadata authentication' if metadata else 'Cloud TPU identity lookup')
                         + (f' timed out after {timeout} seconds' if timed_out else ' connection failed')) from None


class ExactTpuReader:
    def __init__(self, *, gcloud_root=None, request_json=None, clock=time.time):
        self.root = Path(gcloud_root or os.environ.get('CLOUDSDK_CONFIG') or Path.home() / '.config/gcloud')
        self.request_json = request_json or _request_json
        self.clock = clock
        self.lock = threading.Lock()
        self.cached = None

    def _configuration(self):
        active = os.environ.get('CLOUDSDK_ACTIVE_CONFIG_NAME') or (self.root / 'active_config').read_text().strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', active):
            raise ValueError('Existing gcloud configuration name is invalid')
        config = configparser.ConfigParser(interpolation=None)
        config.read(self.root / 'configurations' / ('config_' + active))
        if (config.get('auth', 'impersonate_service_account', fallback='')
                or config.get('auth', 'credential_file_override', fallback='')
                or config.get('auth', 'access_token_file', fallback='')
                or any(os.environ.get(name) for name in (
                    'CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT', 'CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE',
                    'CLOUDSDK_AUTH_ACCESS_TOKEN_FILE', 'CLOUDSDK_AUTH_ACCESS_TOKEN'))):
            raise ValueError('Fast cloud reader cannot substitute an overridden gcloud credential identity')
        account = os.environ.get('CLOUDSDK_CORE_ACCOUNT') or config.get('core', 'account', fallback='')
        if not account or len(account) > 320:
            raise ValueError('Existing gcloud account is unavailable')
        return account

    def _row(self, filename, query, account):
        # The controller already owns these credential files. Use a read-only
        # connection and never print credential values or write refresh results.
        with sqlite3.connect((self.root / filename).resolve().as_uri() + '?mode=ro', uri=True, timeout=1) as connection:
            return connection.execute(query, (account,)).fetchone()

    def _token(self):
        with self.lock:
            account = self._configuration()
            now = self.clock()
            if self.cached and self.cached[0] == account and self.cached[2] > now + 30:
                return self.cached[1]
            row = self._row('access_tokens.db',
                            'SELECT access_token, token_expiry FROM access_tokens WHERE account_id=?', account)
            if row:
                try:
                    stamp = datetime.fromisoformat(str(row[1]))
                    expiry = stamp.replace(tzinfo=timezone.utc).timestamp() if stamp.tzinfo is None else stamp.timestamp()
                except (ValueError, OverflowError):
                    expiry = 0
                if isinstance(row[0], str) and row[0] and expiry > now + 30:
                    self.cached = (account, row[0], expiry)
                    return row[0]
            row = self._row('credentials.db', 'SELECT value FROM credentials WHERE account_id=?', account)
            credential = json.loads(row[0]) if row else {}
            if (credential.get('type') != 'gce' or credential.get('service_account_email') != account
                    or not re.fullmatch(r'[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+', account)):
                raise ValueError('Existing gcloud access token expired; matching attached-service-account refresh is unavailable')
            url = ('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/'
                   + quote(account, safe='') + '/token')
            value = self.request_json(Request(url, headers={'Metadata-Flavor': 'Google'}), METADATA_TIMEOUT, metadata=True)
            token, lifetime = value.get('access_token'), value.get('expires_in')
            if (not isinstance(token, str) or not token or value.get('token_type') != 'Bearer'
                    or type(lifetime) not in (int, float) or not 30 < lifetime <= 86400):
                raise ValueError('Metadata returned invalid access-token expiry or type')
            self.cached = (account, token, now + lifetime)
            return token

    def describe(self, identity):
        for key in ('project', 'zone', 'tpu_name'):
            if not isinstance(identity.get(key), str) or not re.fullmatch(r'[A-Za-z0-9_-]+', identity[key]):
                raise ValueError('Cloud TPU identity contains an invalid exact resource component')
        url = ('https://tpu.googleapis.com/v2/projects/' + identity['project'] + '/locations/'
               + identity['zone'] + '/nodes/' + identity['tpu_name'])
        value = self.request_json(Request(url, headers={'Authorization': 'Bearer ' + self._token()}), API_TIMEOUT)
        # Reuse the existing strict project/zone/name/accelerator/topology validator.
        return _describe(lambda *a, **k: SimpleNamespace(returncode=0, stderr='', stdout=json.dumps(value)), identity)
